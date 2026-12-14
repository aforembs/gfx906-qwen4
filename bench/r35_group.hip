// r35_group: is the MoE union GEMV's re-issue worth a grouped kernel?
//
// R124 closed the *byte* argument for expert grouping (sorting the assignment list changed nothing, at three
// depths and two prompt lengths) and left the other half of it open: every (row, assignment) pair re-reads
// its weight block, so at nassign = 8 x the chunk the same expert's slab is issued once per token that
// picked it.  A grouped kernel -- one block per (row group, *distinct* expert), the weight block in
// registers while it walks the assignments that named that expert -- removes the re-issue, and nothing else.
//
// This bench measures that one change against the shipped kernel, on the runner's own two shapes, with a
// realistic assignment draw (8 experts a token, so 128 assignments name ~101 of 256 experts and 256 name
// ~162 -- the runner's own duplicates):
//
//   ./build/r35_group [nassign] [G] [iters]
//
// Both arms compute the same thing in the same per-row order (each lane its own blocks, then log2(LPR)
// shuffles), so the comparison is against a CPU reference and the two arms are expected to agree bit for bit.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <functional>
#include <string>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"
#include "gfx906-qwen4/iq.hpp"
#include "gfx906-qwen4/iq3s.hpp"

using namespace gfx906_qwen4;
#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static constexpr int POOL = 256;                 // the engine's own expert count

// One CTA per (row block, distinct expert).  `ROWS` rows a lane group an iteration, `SLOTS` blocks a lane (the
// launcher's own pair for this nblk), `G` assignments a weight read -- the only number under test.
template <int SLOTS, int LPR, int ROWS, int G>
__global__ __launch_bounds__(256, 2)
void k_union_grp_iq3s(const iq3s_block * __restrict__ W, const int8_t * __restrict__ Aq,
                      const __half * __restrict__ Ad, float * __restrict__ out,
                      const int2 * __restrict__ assign, const int * __restrict__ gstart,
                      const int * __restrict__ gidx, int rows, int nblk) {
    constexpr int NGRP = 256 / LPR;
    const int ll = (int)(threadIdx.x % LPR);
    const int grp = (int)(threadIdx.x / LPR);
    const int g = (int)blockIdx.y;
    const int a0 = gstart[g], len = gstart[g + 1] - a0;
    const int expert = assign[gidx[a0]].x;

    __shared__ uint32_t grid[IQ3S_GRID];
    __shared__ uint2 sgn[256];
    iq3s_build_tables(grid, sgn, threadIdx.x, blockDim.x);

    // The group's activation, staged once a block: `G` assignments x `SLOTS` blocks x `LPR` lanes is the whole
    // K axis for G tokens, i.e. G x nblk x 32 bytes -- 16 KB at G 8, nblk 64.  It is L2-hot (32 KB a layer),
    // which is why the staging is not priced as DRAM traffic below.
    extern __shared__ int8_t smem[];
    int8_t * s_a = smem;                                    // [(j*SLOTS + s)*LPR + ll] * 32
    __half * s_d = reinterpret_cast<__half *>(smem + (size_t)G * SLOTS * LPR * 32);

    const int super_row = nblk / IQ3S_SUPER;
    const iq3s_block * wbase = W + (size_t)expert * rows * super_row;

    for (int q0 = 0; q0 < len; q0 += G) {
        const int ng = min(G, len - q0);
        for (int i = (int)threadIdx.x; i < ng * SLOTS * LPR; i += (int)blockDim.x) {
            const int j = i / (SLOTS * LPR), s = (i / LPR) % SLOTS, lane = i % LPR;
            const int b = lane + s * LPR;
            const int2 sel = assign[gidx[a0 + q0 + j]];
            const int8_t * ap = Aq + (size_t)sel.y * nblk * QK8_0 + (size_t)b * QK8_0;
            memcpy(s_a + (size_t)i * 32, ap, 32);
            s_d[i] = b < nblk ? Ad[(size_t)sel.y * nblk + b] : __float2half(0.f);
        }
        __syncthreads();

        for (int r0 = (blockIdx.x * NGRP + grp) * ROWS; r0 < rows; r0 += gridDim.x * NGRP * ROWS) {
#pragma unroll 1
            for (int r = 0; r < ROWS; ++r) {
                const int row = r0 + r;
                if (row >= rows) break;
                const iq3s_block * wr = wbase + (size_t)row * super_row;
                int w[SLOTS][8];
                float ws[SLOTS];
#pragma unroll
                for (int s = 0; s < SLOTS; ++s) {
                    const int b = ll + s * LPR;
                    if (b >= nblk) { ws[s] = 0.f; continue; }
                    const iq3s_block & blk = wr[b / IQ3S_SUPER];
                    const int jj = b % IQ3S_SUPER;
                    const int4 * wp = reinterpret_cast<const int4 *>(blk.qs + 8 * jj);
                    const int4 w0 = wp[0], w1 = wp[1];
                    w[s][0] = w0.x; w[s][1] = w0.y; w[s][2] = w0.z; w[s][3] = w0.w;
                    w[s][4] = w1.x; w[s][5] = w1.y; w[s][6] = w1.z; w[s][7] = w1.w;
                    ws[s] = __half2float(blk.d) * iq3s_scale(blk, jj);
                }
#pragma unroll
                for (int j = 0; j < G; ++j) {
                    if (j >= ng) break;
                    float acc = 0.f;
#pragma unroll
                    for (int s = 0; s < SLOTS; ++s) {
                        const int b = ll + s * LPR;
                        if (b >= nblk) continue;
                        const int idx = (j * SLOTS + s) * LPR + ll;
                        const iq3s_block & blk = wr[b / IQ3S_SUPER];
                        const int jj = b % IQ3S_SUPER;
                        const int * a = reinterpret_cast<const int *>(s_a + (size_t)idx * 32);
                        acc += ws[s] * __half2float(s_d[idx]) *
                               (float)dot32_iq3s(blk.qs + 8 * jj, blk.qh[jj], blk.signs + 4 * jj,
                                                 a, grid, sgn);
                    }
                    acc = (LPR == WAVE / 2) ? half_wave_sum(acc)
                        : (LPR == WAVE) ? wave_sum(acc, ll) : lpr_sum<LPR>(acc);
                    if (ll == 0) out[(size_t)gidx[a0 + q0 + j] * rows + row] = acc;
                }
            }
        }
        __syncthreads();
    }
}

static double timeit(hipStream_t s, int iters, int nwin, const std::function<void(int)> & fn) {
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
    return (double)ms / iters * 1000.0;
}

template <int SLOTS, int LPR, int G>
static void grouped_arm(int rows, int nblk, int nassign, int nwin, const iq3s_block * W,
                        const int8_t * Aq, const __half * Ad, const int2 * assign, const int * gstart,
                        const int * gidx, int ng, float * out, hipStream_t s, int iters, double issued,
                        const std::vector<float> & want, std::vector<float> & got, double scale) {
    constexpr int NGRP = 256 / LPR;
    constexpr int ROWS = 2;
    const int bx = (rows + NGRP * ROWS - 1) / (NGRP * ROWS);
    const dim3 grid(bx, ng);
    const size_t lds = (size_t)G * SLOTS * LPR * 32 + (size_t)G * SLOTS * LPR * sizeof(__half);
    const std::function<void(int)> body = [&](int win) {
        k_union_grp_iq3s<SLOTS, LPR, ROWS, G><<<grid, 256, lds, s>>>(
            W, Aq, Ad, out, assign + (size_t)win * (size_t)nassign, gstart, gidx, rows, nblk);
    };
    double us = 1e30;
    for (int rep = 0; rep < 3; ++rep) us = std::min(us, timeit(s, iters, nwin, body));
    // distinct bytes: each expert's slab once, which is what the grouped form reads from DRAM
    printf("  grouped G=%d (%d rows a CTA, %d blocks x %d experts)  %7.2f us  issued %6.1f GB/s  "
           "distinct %6.1f GB/s\n", G, NGRP * ROWS, bx, ng, us, issued / (us * 1e3),
           issued * (double)ng / (double)nassign / (us * 1e3));
    HIPCHK(hipMemset(out, 0, sizeof(float) * (size_t)nassign * rows));
    body(0);
    HIPCHK(hipStreamSynchronize(s));
    HIPCHK(hipMemcpy(got.data(), out, sizeof(float) * got.size(), hipMemcpyDeviceToHost));
    double m2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) m2 = std::max(m2, (double)fabsf(got[i] - want[i]));
    printf("  smoke grouped G=%d max |d| %.3e -> %s\n", G, m2, m2 / scale < 2e-3 ? "pass" : "FAIL");
}

int main(int argc, char ** argv) {
    const int nassign = argc > 1 ? atoi(argv[1]) : 256;
    const int Gmax    = argc > 2 ? atoi(argv[2]) : 8;
    const int iters   = argc > 3 ? atoi(argv[3]) : 200;
    hipStream_t s;
    HIPCHK(hipStreamCreate(&s));
    const int tokens = std::max(1, nassign / 8);

    for (int shape = 0; shape < 2; ++shape) {
        const int rows = shape == 0 ? 512 : 2048;
        const int K    = shape == 0 ? 2048 : 512;
        const int nblk = K / QK8_0, n3 = K / IQ3S_K;
        const int nwin = std::max(1, POOL / std::max(nassign, POOL / 4));

        std::vector<float> hrow((size_t)K);
        std::vector<iq3s_block> W((size_t)POOL * rows * n3);
        for (int e = 0; e < POOL; ++e)
            for (int r = 0; r < rows; ++r) {
                for (int i = 0; i < K; ++i)
                    hrow[(size_t)i] = sinf(0.013f * (i + 3 * r + 977 * e)) * (0.4f + 0.001f * (i % 13));
                pack_iq3s_row(hrow.data(), &W[((size_t)e * rows + r) * n3], K);
            }
        // 32 tokens of activation, each its own row
        std::vector<int8_t> hq((size_t)32 * nblk * QK8_0);
        std::vector<__half> hd((size_t)32 * nblk);
        std::vector<float> hx((size_t)K);
        for (int t = 0; t < 32; ++t) {
            for (int i = 0; i < K; ++i) hx[(size_t)i] = cosf(0.017f * (i + 7 * t));
            pack_q8_soa_row(hx.data(), hq.data() + (size_t)t * nblk * QK8_0, hd.data() + (size_t)t * nblk, K);
        }

        // assignments: `tokens` rows x 8 experts, drawn uniformly so the duplicates are the runner's own
        std::vector<int2> as((size_t)POOL * nassign);
        unsigned seed = 12345u;
        for (int w = 0; w < POOL; ++w)
            for (int a = 0; a < nassign; ++a) {
                seed = seed * 1664525u + 1013904223u;
                const int e = (int)((seed >> 8) % POOL);
                as[(size_t)w * nassign + a] = make_int2(e, a / 8 < 32 ? a / 8 : 31);
            }
        // the group table for window 0, sorted by expert (the same ordering R124's probe used)
        std::vector<int> order((size_t)nassign);
        for (int a = 0; a < nassign; ++a) order[(size_t)a] = a;
        std::stable_sort(order.begin(), order.end(),
                         [&](int x, int y) { return as[(size_t)x].x < as[(size_t)y].x; });
        std::vector<int> gstart, gidx;
        gidx = order;
        for (int a = 0; a < nassign; ++a) {
            if (a == 0 || as[(size_t)order[(size_t)a]].x != as[(size_t)order[(size_t)a - 1]].x) gstart.push_back(a);
        }
        gstart.push_back(nassign);
        const int ng = (int)gstart.size() - 1;

        iq3s_block * dW; HIPCHK(hipMalloc(&dW, sizeof(iq3s_block) * W.size()));
        HIPCHK(hipMemcpy(dW, W.data(), sizeof(iq3s_block) * W.size(), hipMemcpyHostToDevice));
        int8_t * dq; HIPCHK(hipMalloc(&dq, hq.size()));
        HIPCHK(hipMemcpy(dq, hq.data(), hq.size(), hipMemcpyHostToDevice));
        __half * dd; HIPCHK(hipMalloc(&dd, sizeof(__half) * hd.size()));
        HIPCHK(hipMemcpy(dd, hd.data(), sizeof(__half) * hd.size(), hipMemcpyHostToDevice));
        int2 * dassign; HIPCHK(hipMalloc(&dassign, sizeof(int2) * as.size()));
        HIPCHK(hipMemcpy(dassign, as.data(), sizeof(int2) * as.size(), hipMemcpyHostToDevice));
        int * dgstart; HIPCHK(hipMalloc(&dgstart, sizeof(int) * gstart.size()));
        HIPCHK(hipMemcpy(dgstart, gstart.data(), sizeof(int) * gstart.size(), hipMemcpyHostToDevice));
        int * dgidx; HIPCHK(hipMalloc(&dgidx, sizeof(int) * gidx.size()));
        HIPCHK(hipMemcpy(dgidx, gidx.data(), sizeof(int) * gidx.size(), hipMemcpyHostToDevice));
        float * out; HIPCHK(hipMalloc(&out, sizeof(float) * (size_t)nassign * rows));

        const int lpr = iq3s_lpr_for(nblk), slots = (nblk + lpr - 1) / lpr;
        const double issued = (double)nassign * rows * K * 110.0 / 256.0;
        printf("\n%s: %d rows x %d K (nblk %d), %d assignments = %d tokens x 8, %d distinct experts\n"
               "  %.1f MB issued, %.1f MB distinct, launcher: %d lane(s) a row, %d slot(s), bx %d\n",
               shape == 0 ? "gate|up" : "down", rows, K, nblk, nassign, tokens, ng, issued / 1e6,
               issued * ng / nassign / 1e6, lpr, slots, moe_union_bx(rows, nassign, 2));

        // CPU reference for window 0
        std::vector<float> want((size_t)nassign * rows);
        for (int a = 0; a < nassign; ++a)
            for (int r = 0; r < rows; ++r)
                want[(size_t)a * rows + r] = dot_iq3s_q8_ref(
                    &W[((size_t)as[(size_t)a].x * rows + r) * n3],
                    hq.data() + (size_t)as[(size_t)a].y * nblk * QK8_0, hd.data() + (size_t)as[(size_t)a].y * nblk,
                    nblk);

        // the shipped arm, at the runner's own grid
        const dim3 g0(moe_union_bx(rows, nassign, 2), nassign);
        const std::function<void(int)> base = [&](int w) {
            launch_gemv_moe_union_iq3s(dW, dq, dd, out, dassign + (size_t)w * nassign, rows, nblk, nassign, s);
        };
        double usb = 1e30;
        for (int rep = 0; rep < 3; ++rep) usb = std::min(usb, timeit(s, iters, nwin, base));
        printf("  shipped (%d blocks x %d assignments)          %7.2f us  issued %6.1f GB/s\n",
               g0.x, nassign, usb, issued / (usb * 1e3));
        HIPCHK(hipMemset(out, 0, sizeof(float) * (size_t)nassign * rows));
        base(0);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> got((size_t)nassign * rows);
        HIPCHK(hipMemcpy(got.data(), out, sizeof(float) * got.size(), hipMemcpyDeviceToHost));
        double scale = 1e-3, mx = 0.0;
        for (float v : want) scale = std::max(scale, (double)fabsf(v));
        for (size_t i = 0; i < got.size(); ++i) mx = std::max(mx, (double)fabsf(got[i] - want[i]));
        printf("  smoke shipped max |d| %.3e (over eps %.3e) -> %s\n", mx, mx / scale,
               mx / scale < 2e-3 ? "pass" : "FAIL");

        // the grouped arm, at the lane pair the launcher picks for this shape
        auto run_grouped = [&](auto tag) {
            constexpr int G = decltype(tag)::value;
            if (lpr == WAVE / 2) grouped_arm<2, WAVE / 2, G>(rows, nblk, nassign, nwin, dW, dq, dd, dassign,
                                                            dgstart, dgidx, ng, out, s, iters, issued, want,
                                                            got, scale);
            else if (lpr == WAVE / 8) grouped_arm<2, WAVE / 8, G>(rows, nblk, nassign, nwin, dW, dq, dd,
                                                                 dassign, dgstart, dgidx, ng, out, s, iters,
                                                                 issued, want, got, scale);
            else grouped_arm<2, WAVE, G>(rows, nblk, nassign, nwin, dW, dq, dd, dassign, dgstart, dgidx, ng,
                                         out, s, iters, issued, want, got, scale);
        };
        if (Gmax >= 4) run_grouped(std::integral_constant<int, 4>{});
        if (Gmax >= 8) run_grouped(std::integral_constant<int, 8>{});

        HIPCHK(hipFree(out)); HIPCHK(hipFree(dgidx)); HIPCHK(hipFree(dgstart));
        HIPCHK(hipFree(dassign)); HIPCHK(hipFree(dd)); HIPCHK(hipFree(dq)); HIPCHK(hipFree(dW));
    }
    HIPCHK(hipStreamDestroy(s));
    return 0;
}
