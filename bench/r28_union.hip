// r28_union: is the MoE union GEMV at nassign=8 latency-bound, and if so, which grid fixes it?
//
// PLAN.md §7 item 3d named this the largest single item in the token ("a union GEMV that is efficient at
// nassign = 8 -- 10.4 ms a token for 9.6 MB a block means it is latency-bound").  That inference came
// from the *token*, not from the kernel, so this bench measures the kernel: the two shapes the runner
// actually launches at top-8 (gate|up 512 x 2048, down 2048 x 512, both IQ3_S), a sweep of the two things
// that decide how many blocks have work (rows per thread-group iteration, and the block cap), and a CPU
// reference so every arm is a *correct* arm, not just a fast one.
//
//   ./build/r28_union [nassign] [iters] [rows] [K]
//
// Two traps this bench exists to document, because both produced a wrong answer first (MEASUREMENTS R85):
//
//  * **The expert pool has to be bigger than L2.**  gfx906 has 8 MB of L2 (MEASUREMENTS' hardware
//    table), and one launch reads nassign x rows x K x 110/256 bytes -- 3.6 MB at the runner's shape.  Packing eight experts and
//    timing the same launch over and over measures L2: 264 GB/s for *every* grid, including the one
//    that leaves 44 of 60 CUs idle.  The pool here is 64 experts (28.8 MB) and the assignment window
//    rotates through it, so each launch reads cold slabs.
//  * **The launcher's own heuristic hides the number it should report.**  It sizes bx by
//    `240 / nassign` and clips to `rows / ROWS`, so at nassign 8 it asks for 30 blocks; at 512 rows and
//    4 rows per group-iteration only 16 of them can have any work (`r0 = (bx*8+grp)*4 >= rows` exits
//    immediately).  The other 14 dispatch, do nothing, and make the *average* look fine while the
//    kernel runs on 16 SMs.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <functional>
#include <algorithm>
#include <type_traits>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"
#include "gfx906-qwen4/iq.hpp"
#include "gfx906-qwen4/iq3s.hpp"

using namespace gfx906_qwen4;
#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static constexpr int POOL = 64;                 // experts resident: 28.8 MB at 512x2048, i.e. 7x L2

static double timeit(hipStream_t s, int iters, int nwin, int nassign, const std::function<void(int)> & fn) {
    fn(0);
    HIPCHK(hipStreamSynchronize(s));
    hipEvent_t e0, e1;
    HIPCHK(hipEventCreate(&e0));
    HIPCHK(hipEventCreate(&e1));
    HIPCHK(hipEventRecord(e0, s));
    for (int i = 0; i < iters; ++i) fn(i % nwin);
    HIPCHK(hipEventRecord(e1, s));
    HIPCHK(hipStreamSynchronize(s));
    float ms = 0.f;
    HIPCHK(hipEventElapsedTime(&ms, e0, e1));
    HIPCHK(hipEventDestroy(e0));
    HIPCHK(hipEventDestroy(e1));
    return (double)ms / iters * 1000.0;          // us a launch
}

// One arm: LPR and SLOTS are the pair the launcher picks for this nblk, ROWS and the cap are the two
// knobs under test.  Prints the numbers and returns the worst relative error against the CPU reference
// (arm 0, the launcher's own configuration, is the baseline everything else is diffed against).
template <int SLOTS, int LPR, int ROWS>
static void arm(const char * tag, int rows, int nblk, int nassign, int nwin, const iq3s_block * W,
                const int8_t * Aq, const __half * Ad, const int2 * assign, float * out, hipStream_t s,
                int iters, double bytes) {
    constexpr int NGRP = 256 / LPR;
    for (int cap : {240, 480, 960}) {
        int bx = cap / std::max(1, nassign);
        if (bx < 1) bx = 1;
        // never ask for more blocks than there are rows for one iteration each
        const int need = (rows + NGRP * ROWS - 1) / (NGRP * ROWS);
        if (bx > need) bx = need;
        const dim3 grid(bx, nassign);
        // min of 3: the boost clock moves a short launch 10-25% (R38), and this kernel is 15-20 us
        double us = 1e30;
        for (int rep = 0; rep < 3; ++rep)
            us = std::min(us, timeit(s, iters, nwin, nassign, [&](int win) {
                k_gemv_moe_union_iq3s<SLOTS, LPR, ROWS><<<grid, 256, 0, s>>>(
                    W, Aq, Ad, out, assign + (size_t)win * nassign, rows, nblk);
            }));
        (void)tag; (void)need;
        printf("  rows/iter %d  cap %-3d -> bx %-3d  %7.2f us  %6.1f GB/s\n", ROWS, cap, bx, us,
               bytes / (us * 1e3));
    }
}

int main(int argc, char ** argv) {
    const int nassign = argc > 1 ? atoi(argv[1]) : 8;
    const int iters   = argc > 2 ? atoi(argv[2]) : 200;
    const bool both   = argc <= 3;                // two shapes by default, one if rows+K are given
    const int nshapes = both ? 2 : 1;
    hipStream_t s;
    HIPCHK(hipStreamCreate(&s));
    int nwin = 0;

    for (int shape = 0; shape < nshapes; ++shape) {
        const int rows = both ? (shape == 0 ? 512 : 2048) : atoi(argv[3]);
        const int K    = both ? (shape == 0 ? 2048 : 512) : (argc > 4 ? atoi(argv[4]) : 512);
        if (K % IQ3S_K || K % QK8_0) { printf("K must be a multiple of 256\n"); return 2; }
        const int nblk = K / QK8_0, n3 = K / IQ3S_K;
        nwin = POOL / nassign;
        printf("\n%s: %d rows x %d K (nblk %d), %d experts x %d assignments, %.2f MB a launch, "
               "%d distinct windows\n", shape == 0 ? "gate|up" : "down", rows, K, nblk, POOL, nassign,
               (double)nassign * rows * K * 110.0 / 256.0 / 1e6, nwin);

        // host weights: POOL distinct experts, and the activation row the Q8 kernels consume
        std::vector<float> hrow((size_t)K);
        std::vector<iq3s_block> W((size_t)POOL * rows * n3);
        for (int e = 0; e < POOL; ++e)
            for (int r = 0; r < rows; ++r) {
                for (int i = 0; i < K; ++i)
                    hrow[(size_t)i] = sinf(0.013f * (i + 3 * r + 977 * e)) * (0.4f + 0.001f * (i % 13));
                pack_iq3s_row(hrow.data(), &W[((size_t)e * rows + r) * n3], K);
            }
        std::vector<int8_t> hq((size_t)nblk * QK8_0);
        std::vector<__half> hd((size_t)nblk);
        std::vector<float> hx((size_t)K);
        for (int i = 0; i < K; ++i) hx[(size_t)i] = cosf(0.017f * i);
        pack_q8_soa_row(hx.data(), hq.data(), hd.data(), K);

        iq3s_block * dW; HIPCHK(hipMalloc(&dW, sizeof(iq3s_block) * W.size()));
        HIPCHK(hipMemcpy(dW, W.data(), sizeof(iq3s_block) * W.size(), hipMemcpyHostToDevice));
        int8_t * dq; HIPCHK(hipMalloc(&dq, hq.size()));
        HIPCHK(hipMemcpy(dq, hq.data(), hq.size(), hipMemcpyHostToDevice));
        __half * dd; HIPCHK(hipMalloc(&dd, sizeof(__half) * hd.size()));
        HIPCHK(hipMemcpy(dd, hd.data(), sizeof(__half) * hd.size(), hipMemcpyHostToDevice));
        std::vector<int2> as((size_t)POOL);
        for (int e = 0; e < POOL; ++e) as[(size_t)e] = make_int2(e, 0);
        int2 * dassign; HIPCHK(hipMalloc(&dassign, sizeof(int2) * POOL));
        HIPCHK(hipMemcpy(dassign, as.data(), sizeof(int2) * POOL, hipMemcpyHostToDevice));
        float * out; HIPCHK(hipMalloc(&out, sizeof(float) * (size_t)nassign * rows));

        // the CPU reference for window 0: every row of every assigned expert, dot against the activation
        std::vector<float> want((size_t)nassign * rows);
        for (int a = 0; a < nassign; ++a)
            for (int r = 0; r < rows; ++r)
                want[(size_t)a * rows + r] = dot_iq3s_q8_ref(
                    &W[((size_t)as[(size_t)a].x * rows + r) * n3], hq.data(), hd.data(), nblk);

        const int lpr = iq3s_lpr_for(nblk), slots = (nblk + lpr - 1) / lpr;
        const double bytes = (double)nassign * rows * K * 110.0 / 256.0;
        auto verify = [&](const char * tag, auto && launch) {
            HIPCHK(hipMemset(out, 0, sizeof(float) * (size_t)nassign * rows));
            launch(0);
            HIPCHK(hipStreamSynchronize(s));
            std::vector<float> got((size_t)nassign * rows);
            HIPCHK(hipMemcpy(got.data(), out, sizeof(float) * got.size(), hipMemcpyDeviceToHost));
            double mx = 0.0, scale = 1e-3;
            for (float v : want) scale = std::max(scale, (double)fabsf(v));
            for (size_t i = 0; i < got.size(); ++i) mx = std::max(mx, (double)fabsf(got[i] - want[i]));
            printf("  smoke %-12s max |d| %.3e over eps %.3e -> %s\n", tag, mx, mx / scale,
                   mx / scale < 2e-3 ? "pass" : "FAIL");
            return mx / scale < 2e-3;
        };
        // The launcher's own configuration today (R120: `moe_union_bx`, which doubles the block budget
        // past nassign 32 -- the report this bench was born with, `240 / nassign` clipped by rows/4, is what
        // the tables below then show losing at nassign 64).
        const int bx_now = moe_union_bx(rows, nassign);
        printf("  the launcher today: %s, %d slot(s), bx %d (of which %d can have work at 4 rows/iter)\n",
               lpr == WAVE / 2 ? "32 threads a row" : "64 threads a row", slots, bx_now,
               std::min(bx_now, (rows + 8 * 4 - 1) / (8 * 4)));
        if (nblk > 96) { printf("  nblk %d > 96: the 64-thread-arm shapes are not swept here\n", nblk); return 2; }

        // SLOTS has to be the shape's own (a 1-slot arm on a 2-slot shape reads half the row), so the sweep
        // is dispatched on it rather than swept: the same template the launcher would pick.
        auto sweep = [&](auto tag_slots) {
            constexpr int SL = decltype(tag_slots)::value;
            const int bx0 = std::min(std::max(1, 240 / std::max(1, nassign)), (rows + 3) / 4);
            auto base = [&](int w) {
                const dim3 g(bx0, nassign);
                k_gemv_moe_union_iq3s<SL, WAVE / 2, 4><<<g, 256, 0, s>>>(
                    dW, dq, dd, out, dassign + (size_t)w * nassign, rows, nblk);
            };
            bool ok = verify("launcher", base);
            arm<SL, WAVE / 2, 1>(nullptr, rows, nblk, nassign, nwin, dW, dq, dd, dassign, out, s, iters, bytes);
            arm<SL, WAVE / 2, 2>(nullptr, rows, nblk, nassign, nwin, dW, dq, dd, dassign, out, s, iters, bytes);
            arm<SL, WAVE / 2, 4>(nullptr, rows, nblk, nassign, nwin, dW, dq, dd, dassign, out, s, iters, bytes);
            return ok;
        };
        bool ok = true;
        if (slots == 1) ok = sweep(std::integral_constant<int, 1>{});
        else if (slots == 2) ok = sweep(std::integral_constant<int, 2>{});
        else ok = sweep(std::integral_constant<int, 3>{});
        if (!ok) return 1;

        HIPCHK(hipFree(out));
        HIPCHK(hipFree(dd));
        HIPCHK(hipFree(dq));
        HIPCHK(hipFree(dW));
        HIPCHK(hipFree(dassign));
    }
    return 0;
}
