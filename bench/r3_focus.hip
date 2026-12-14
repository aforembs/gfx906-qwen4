// R3 focus: one shape, one batch size, N iterations. Small enough to profile.
//
//   ./build/r3_focus <rows> <K> <batch> <iters> [blocks] [threads] [variant]
//
// variant 0 (default) is k_gemv_q8s_batch; 1 is k_gemv_q8s_batch_v2 (scales in
// registers, payload-only LDS); 2 is k_gemv_q8s_batch_v3 (batch-grouped
// reduction, launch_bounds 2 blocks/CU); 3..6 are k_gemv_row_lane with K split
// 1, 2, 4, 8 (one lane per row, no cross-lane reduction); 9 is v5 (no LDS
// staging); 10 is v6 (v3 + packed tail blocks); 11 is v7 (fewer lanes per row,
// shorter reduction); 20..22 are v3 with ROWS 2/4/8.  Variants 60..63 are the v7
// *ablation* arms -- 1 = no cross-lane reduction, 2 = activation from a register
// constant, 4 = weights from a register constant, 7 = all three -- which compute
// the wrong answer on purpose and are there to time the pieces (R8); every other
// variant is checked against a CPU reference
// on one launch before the timing loop starts -- R1's smoke rule, kept here so a
// profiled run cannot silently time a kernel that computes the wrong thing.
// Prints ms/iteration and TFLOP/s, and is otherwise the same SoA batch kernel the
// engine will use, so a profiler run sees the real thing and nothing else.
// the ablation arms cost 4 extra kernel instantiations each, so they are behind a
// flag: only the profiling tool asks for them (R8).
#define GFX906_QWEN4_ABLATION 1
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

int main(int argc, char ** argv) {
    const int rows  = argc > 1 ? atoi(argv[1]) : 6144;
    const int K     = argc > 2 ? atoi(argv[2]) : 2560;
    const int batch = argc > 3 ? atoi(argv[3]) : 8;
    const int iters = argc > 4 ? atoi(argv[4]) : 200;
    const int blocks = argc > 5 ? atoi(argv[5]) : 120;
    const int threads = argc > 6 ? atoi(argv[6]) : 0;   // 0 = launcher picks
    const int variant = argc > 7 ? atoi(argv[7]) : 0;
    const int nblk = K / 32;

    hipStream_t s; HIPCHK(hipStreamCreate(&s));

    // weights
    int8_t * Wq; __half * Wd;
    HIPCHK(hipMalloc(&Wq, (size_t)rows * nblk * 32));
    HIPCHK(hipMalloc(&Wd, (size_t)rows * nblk * sizeof(__half)));
    {
        std::vector<int8_t> q((size_t)rows * nblk * 32);
        std::vector<__half> d((size_t)rows * nblk);
        std::vector<float> row(K);
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < K; ++i) row[i] = std::sin((double)(r * 31 + i) * 0.001) * 0.5f;
            pack_q8_soa_row(row.data(), &q[(size_t)r * nblk * 32], &d[(size_t)r * nblk], K);
        }
        HIPCHK(hipMemcpy(Wq, q.data(), (size_t)rows * nblk * 32, hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(Wd, d.data(), (size_t)rows * nblk * sizeof(__half), hipMemcpyHostToDevice));
    }

    // activations
    int8_t * Aq; __half * Ad;
    HIPCHK(hipMalloc(&Aq, (size_t)batch * nblk * 32));
    HIPCHK(hipMalloc(&Ad, (size_t)batch * nblk * sizeof(__half)));
    {
        std::vector<int8_t> q((size_t)batch * nblk * 32);
        std::vector<__half> d((size_t)batch * nblk);
        std::vector<float> row(K);
        for (int t = 0; t < batch; ++t) {
            for (int i = 0; i < K; ++i) row[i] = std::cos((double)(t * 17 + i) * 0.001) * 0.5f;
            pack_q8_soa_row(row.data(), &q[(size_t)t * nblk * 32], &d[(size_t)t * nblk], K);
        }
        HIPCHK(hipMemcpy(Aq, q.data(), (size_t)batch * nblk * 32, hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(Ad, d.data(), (size_t)batch * nblk * sizeof(__half), hipMemcpyHostToDevice));
    }

    float * out;   HIPCHK(hipMalloc(&out, sizeof(float) * (size_t)batch * rows));
    // v4 split-K scratch + the buffer the reduced result lands in (variant 3..6)
    float * part;  HIPCHK(hipMalloc(&part, sizeof(float) * (size_t)batch * rows * 32));
    float * red;   HIPCHK(hipMalloc(&red, sizeof(float) * (size_t)batch * rows));

    auto launch = [&] {
        if (batch <= 2 && variant == 0) launch_gemv_soa<1, true>(Wq, Wd, Aq, Ad, out, rows, nblk, s);
        else if (variant == 1) launch_gemv_soa_batch_v2(Wq, Wd, Aq, Ad, out, rows, nblk, batch, s,
                                                        blocks, threads);
        else if (variant == 2) launch_gemv_soa_batch_v3(Wq, Wd, Aq, Ad, out, rows, nblk, batch, s, blocks);
        else if (variant == 10) launch_gemv_soa_batch_v6(Wq, Wd, Aq, Ad, out, rows, nblk, batch, s, blocks);
        else if (variant == 11) launch_gemv_soa_batch_v7(Wq, Wd, Aq, Ad, out, rows, nblk, batch, s, blocks);
        else if (variant >= 40 && variant <= 43) {               // v7 with LPR 4/8/16/32
            const int lpr = 4 << (variant - 40);
            launch_gemv_soa_batch_v7(Wq, Wd, Aq, Ad, out, rows, nblk, batch, s, blocks, lpr);
        }
        else if (variant >= 60 && variant <= 63) {               // v7 ablation: 1/2/4/7
            const int abl = variant == 60 ? 1 : variant == 61 ? 2 : variant == 62 ? 4 : 7;
            launch_gemv_soa_batch_v7_abl(Wq, Wd, Aq, Ad, out, rows, nblk, batch, s, abl, blocks);
        }
        else if (variant >= 20 && variant <= 22)                 // v3 with ROWS 2/4/8
            launch_gemv_soa_batch_v3(Wq, Wd, Aq, Ad, out, rows, nblk, batch, s, blocks, 1 << (variant - 20));
        else if (variant == 9) launch_gemv_soa_batch_v5(Wq, Wd, Aq, Ad, out, rows, nblk, batch, s, blocks);
        else if (variant >= 3) {                       // v4: split = 1 << (variant - 3)
            const int sp = 1 << (variant - 3);
            launch_gemv_row_lane(Wq, Wd, Aq, Ad, part, red, rows, nblk, batch, sp, s, 1);
            HIPCHK(hipMemcpyAsync(out, sp > 1 ? red : part,
                                  sizeof(float) * (size_t)batch * rows, hipMemcpyDeviceToDevice, s));
        }
        else launch_gemv_soa_batch(Wq, Wd, Aq, Ad, out, rows, nblk, batch, s, blocks, threads);
    };

    // ---- smoke: one bounded launch, every row against the CPU reference
    // The ablation arms (60..63) compute the wrong answer *by construction* --
    // they drop the reduction, the LDS reads or the weight loads.  They exist to
    // time the pieces, so they skip the check instead of pretending to pass it.
    if (variant >= 60 && variant <= 63) {
        printf("  ablation variant %d: reference check skipped (diagnostic arm)\n", variant);
    } else {
        launch();
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> got((size_t)batch * rows);
        HIPCHK(hipMemcpy(got.data(), out, sizeof(float) * got.size(), hipMemcpyDeviceToHost));
        std::vector<int8_t> wq((size_t)rows * nblk * 32);
        std::vector<__half> wd((size_t)rows * nblk);
        std::vector<int8_t> aq((size_t)batch * nblk * 32);
        std::vector<__half> ad((size_t)batch * nblk);
        HIPCHK(hipMemcpy(wq.data(), Wq, wq.size(), hipMemcpyDeviceToHost));
        HIPCHK(hipMemcpy(wd.data(), Wd, wd.size() * sizeof(__half), hipMemcpyDeviceToHost));
        HIPCHK(hipMemcpy(aq.data(), Aq, aq.size(), hipMemcpyDeviceToHost));
        HIPCHK(hipMemcpy(ad.data(), Ad, ad.size() * sizeof(__half), hipMemcpyDeviceToHost));
        float vmax = 0.f, err = 0.f;
        int worst = -1;
        for (int t = 0; t < batch; ++t)
            for (int r = 0; r < rows; ++r) vmax = fmaxf(vmax, fabsf(got[(size_t)t * rows + r]));
        for (int t = 0; t < batch; ++t) {
            for (int r = 0; r < rows; ++r) {
                const float want = dot_q8_soa_ref(&wq[(size_t)r * nblk * 32], &wd[(size_t)r * nblk],
                                                  &aq[(size_t)t * nblk * 32], &ad[(size_t)t * nblk], nblk);
                const float rel = fabsf(got[(size_t)t * rows + r] - want) / fmaxf(1e-3f, vmax);
                if (rel > err) { err = rel; worst = r; }
            }
        }
        printf("  smoke: variant %d, %d rows x batch %d, max rel err %.1e (worst row %d)%s\n",
               variant, rows, batch, err, worst, err > 2e-3f ? "   !! WRONG" : "");
        if (err > 2e-3f) return 1;
    }

    launch();
    HIPCHK(hipStreamSynchronize(s));
    hipEvent_t a, b; HIPCHK(hipEventCreate(&a)); HIPCHK(hipEventCreate(&b));
    HIPCHK(hipEventRecord(a, s));
    for (int i = 0; i < iters; ++i) launch();
    HIPCHK(hipEventRecord(b, s));
    HIPCHK(hipEventSynchronize(b));
    float ms = 0.f; HIPCHK(hipEventElapsedTime(&ms, a, b));

    const double t = ms / 1000.0 / iters;
    const double macs = (double)rows * K * batch;
    printf("rows %d  K %d  batch %d  iters %d  variant %d\n", rows, K, batch, iters, variant);
    printf("  blocks %d  threads %d\n  %.3f ms/call   %.2f TMAC/s   %.2f TFLOP/s   %.1f us/token\n",
           blocks, threads, t * 1e3, macs / t / 1e12, 2 * macs / t / 1e12, t * 1e6 / batch);
    return 0;
}
