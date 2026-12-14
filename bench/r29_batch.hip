// r29_batch: what does batching buy on this card, shape by shape?
//
// R100 priced the ceiling: 2.79 GB a token (= 2.45 GB of dense weights + 0.34 GB of routed experts)
// at 188 GB/s effective, against a measured stream ceiling of 199-243 GB/s.  Batching changes the
// numerator, not the rate -- B tokens share one pass over the weight, so per-token bytes fall from
// 2.79 GB to 2.45/B + 0.34.  That is arithmetic; whether the *kernel* can deliver it is not, and the
// kernel is `k_gemv_q8s<BATCH>` -- one weight block read, `BATCH` activation rows dotted against it,
// `BATCH` accumulators in registers.  The two things that can go wrong are occupancy (more registers a
// lane, fewer waves in flight) and LDS pressure, and neither is predictable from the datasheet.
//
//   ./build/r29_batch [--passes N]
//
// Shapes are the file's own (M rows over K): the hyper-connection mixer, the router, the shared
// expert's four projections, one attention block's output projection, and the head -- the last is 508
// MB of the 2.45 GB, so it is worth knowing on its own.  The head is skipped for BATCH = 8 at the
// larger passes to keep the bench under a minute; pass `--no-head` to skip it entirely.
//
// Every arm is checked against the single-row result for the *same* activation row: the batched kernel
// keeps one accumulator per token and walks the K blocks in the same order, so the check is exactness,
// not a tolerance.  If that fails, nothing else here means anything.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static void * dalloc_bytes(size_t n) {
    void * p = nullptr;
    HIPCHK(hipMalloc(&p, n));
    return p;
}
static float frand() { return (float)((rand() % 2001) - 1000) / 1000.f; }

struct Shape { const char * name; int M, K; };

// one arm: BATCH tokens, one launch, all M rows
template <int BATCH>
static double run_shape(const Shape & sh, float * Wq, __half * Wd, int8_t * Aq, __half * Ad, float * out,
                        int passes, hipStream_t s, bool check, const std::vector<float> & ref0) {
    const int nblk = sh.K / QK8_0;
    for (int i = 0; i < 3; ++i)                       // warm the clock
        launch_gemv_soa_any<BATCH, true>(Wq, Wd, Aq, Ad, out, sh.M, nblk, s);
    HIPCHK(hipStreamSynchronize(s));
    hipEvent_t e0, e1;
    HIPCHK(hipEventCreate(&e0));
    HIPCHK(hipEventCreate(&e1));
    HIPCHK(hipEventRecord(e0, s));
    for (int p = 0; p < passes; ++p)
        launch_gemv_soa_any<BATCH, true>(Wq, Wd, Aq, Ad, out, sh.M, nblk, s);
    HIPCHK(hipEventRecord(e1, s));
    HIPCHK(hipEventSynchronize(e1));
    HIPCHK(hipGetLastError());            // r29 found a BATCH 8 deep launch that silently did nothing
    float ms = 0.f;
    HIPCHK(hipEventElapsedTime(&ms, e0, e1));
    if (check) {
        std::vector<float> h((size_t)BATCH * sh.M);
        HIPCHK(hipMemcpy(h.data(), out, sizeof(float) * h.size(), hipMemcpyDeviceToHost));
        long bad = 0;
        double worst = 0.0;
        for (int t = 1; t < BATCH; ++t)
            for (int r = 0; r < sh.M; ++r) {
                // the reference is the *first* row's result computed at BATCH = 1 on row 0 -- so this
                // arm checks that row t's arithmetic does not depend on the batch (all rows hold the
                // same packed activation, so they must be identical to row 0).
                const double d = std::fabs((double)h[(size_t)t * sh.M + r] - (double)h[r]);
                worst = std::max(worst, d);
                if (d != 0.0) ++bad;
            }
        if (bad) printf("  !! BATCH %d %s: %ld rows of %d differ from row 0 (worst %.3e)\n", BATCH,
                        sh.name, bad, (int)((size_t)(BATCH - 1) * sh.M), worst);
        if (!ref0.empty()) {
            long bad0 = 0;
            for (int r = 0; r < sh.M; ++r) bad0 += h[(size_t)r] != ref0[(size_t)r];
            if (bad0) printf("  !! BATCH %d %s: %ld rows differ from the BATCH 1 arm\n", BATCH, sh.name, bad0);
        }
    }
    return (double)ms / (double)passes;
}

int main(int argc, char ** argv) {
    int passes = 10;
    bool head = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--passes" && i + 1 < argc) passes = atoi(argv[++i]);
        else if (a == "--no-head") head = false;
        else { printf("usage: %s [--passes N] [--no-head]\n", argv[0]); return 2; }
    }
    hipStream_t s = nullptr;
    HIPCHK(hipStreamCreate(&s));
    printf("r29_batch: weight stream amortised over BATCH activation rows (R103)\n");
    printf("           weight bytes are the model's own shapes; GB/s counts the weight once a launch\n\n");
    std::vector<Shape> shapes = {
        {"hc_ffn_down ", 260, 8192},
        {"hc_ffn_up   ", 256, 256},
        {"shared_gate ", 512, 2048},
        {"sh_down     ", 2048, 512},
        {"attn_wo     ", 2048, 2048},
    };
    if (head) shapes.push_back({"head        ", 248320, 2048});

    srand(7);
    printf("%-13s %8s | %9s %9s %9s %9s | %s\n", "shape", "MxK", "B=1 GB/s", "B=2 GB/s", "B=4 GB/s",
           "B=8 GB/s", "speedup 2/4/8");
    double tot[4] = {0, 0, 0, 0};
    for (const Shape & sh : shapes) {
        const int nblk = sh.K / QK8_0;
        const size_t nq = (size_t)sh.M * nblk * QK8_0;
        int8_t * Wq = (int8_t *)dalloc_bytes(nq);
        __half * Wd = (__half *)dalloc_bytes(sizeof(__half) * (size_t)sh.M * nblk);
        std::vector<int8_t> hq(nq);
        std::vector<__half> hd((size_t)sh.M * nblk);
        for (size_t i = 0; i < nq; ++i) hq[i] = (int8_t)(rand() % 255 - 127);
        for (size_t i = 0; i < hd.size(); ++i) hd[i] = (__half)(frand() * 0.02f + 0.5f);
        HIPCHK(hipMemcpy(Wq, hq.data(), nq, hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(Wd, hd.data(), sizeof(__half) * hd.size(), hipMemcpyHostToDevice));
        // 8 activation rows, packed SoA; rows 1..7 are copies of row 0 so a batched row must match it
        const int MAXB = 8;
        int8_t * Aq = (int8_t *)dalloc_bytes((size_t)MAXB * nblk * QK8_0);
        __half * Ad = (__half *)dalloc_bytes(sizeof(__half) * (size_t)MAXB * nblk);
        std::vector<float> x((size_t)sh.K);
        for (int i = 0; i < sh.K; ++i) x[(size_t)i] = frand();
        HIPCHK(hipMemcpy(Aq, hq.data(), (size_t)nblk * QK8_0, hipMemcpyDeviceToDevice));  // any bytes
        std::vector<int8_t> hq1((size_t)nblk * QK8_0);
        std::vector<__half> hd1((size_t)nblk);
        pack_q8_soa_row(x.data(), hq1.data(), hd1.data(), sh.K);
        for (int t = 0; t < MAXB; ++t) {
            HIPCHK(hipMemcpy(Aq + (size_t)t * nblk * QK8_0, hq1.data(), (size_t)nblk * QK8_0,
                             hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(Ad + (size_t)t * nblk, hd1.data(), sizeof(__half) * (size_t)nblk,
                             hipMemcpyHostToDevice));
        }
        float * out = (float *)dalloc_bytes(sizeof(float) * (size_t)MAXB * sh.M);
        double ms[4];
        std::vector<float> ref0;
        ms[0] = run_shape<1>(sh, (float *)Wq, Wd, Aq, Ad, out, passes, s, true, ref0);
        {
            std::vector<float> h((size_t)sh.M);
            HIPCHK(hipMemcpy(h.data(), out, sizeof(float) * h.size(), hipMemcpyDeviceToHost));
            ref0 = h;
        }
        ms[1] = run_shape<2>(sh, (float *)Wq, Wd, Aq, Ad, out, passes, s, true, ref0);
        ms[2] = run_shape<4>(sh, (float *)Wq, Wd, Aq, Ad, out, passes, s, true, ref0);
        ms[3] = run_shape<8>(sh, (float *)Wq, Wd, Aq, Ad, out, passes, s, true, ref0);
        const double gb = (double)nq / 1e9;
        double gbs[4];
        for (int i = 0; i < 4; ++i) gbs[i] = gb / (ms[i] / 1e3);
        for (int i = 0; i < 4; ++i) tot[i] += ms[i];
        printf("%-13s %4dx%-4d | %9.1f %9.1f %9.1f %9.1f | %.2fx %.2fx %.2fx\n", sh.name, sh.M, sh.K,
               gbs[0], gbs[1], gbs[2], gbs[3],
               gbs[1] * 2 / gbs[0], gbs[2] * 4 / gbs[0], gbs[3] * 8 / gbs[0]);
        HIPCHK(hipFree(Wq));
        HIPCHK(hipFree(Wd));
        HIPCHK(hipFree(Aq));
        HIPCHK(hipFree(Ad));
        HIPCHK(hipFree(out));
    }
    // R103b: the other way to overlap two tokens -- two B=1 launches on two streams.  Batching shares the
    // weight read; streams do not (each reads it again), but two streams of independent GEMVs keep twice
    // the memory-level parallelism in flight, and this engine's GEMVs run at 188 GB/s on a card that
    // measures ~1 TB/s, so the question is whether the *latency* is what limits it.  If two streams beat
    // one launch of BATCH 2, the batch dimension is not needed at all -- the same two tokens can be run
    // through the existing per-token code on two streams.
    {
        const Shape & sh = shapes[shapes.size() > 1 ? 2 : 0];     // shared_gate: K=2048, soa arm
        const int nblk = sh.K / QK8_0;
        const size_t nq = (size_t)sh.M * nblk * QK8_0;
        int8_t * Wq = (int8_t *)dalloc_bytes(nq);
        __half * Wd = (__half *)dalloc_bytes(sizeof(__half) * (size_t)sh.M * nblk);
        int8_t * Aq = (int8_t *)dalloc_bytes((size_t)2 * nblk * QK8_0);
        __half * Ad = (__half *)dalloc_bytes(sizeof(__half) * (size_t)2 * nblk);
        float * out = (float *)dalloc_bytes(sizeof(float) * (size_t)2 * sh.M);
        hipStream_t s2;
        HIPCHK(hipStreamCreate(&s2));
        auto bench = [&](int streams) {
            for (int i = 0; i < 3; ++i) {
                launch_gemv_soa_any<1, true>(Wq, Wd, Aq, Ad, out, sh.M, nblk, s);
                if (streams == 2) launch_gemv_soa_any<1, true>(Wq, Wd, Aq + nblk * QK8_0, Ad + nblk,
                                                               out + sh.M, sh.M, nblk, s2);
            }
            HIPCHK(hipStreamSynchronize(s));
            HIPCHK(hipStreamSynchronize(s2));
            hipEvent_t e0, e1;
            HIPCHK(hipEventCreate(&e0));
            HIPCHK(hipEventCreate(&e1));
            HIPCHK(hipEventRecord(e0, s));
            for (int p = 0; p < passes; ++p) {
                launch_gemv_soa_any<1, true>(Wq, Wd, Aq, Ad, out, sh.M, nblk, s);
                if (streams == 2) launch_gemv_soa_any<1, true>(Wq, Wd, Aq + nblk * QK8_0, Ad + nblk,
                                                               out + sh.M, sh.M, nblk, s2);
            }
            HIPCHK(hipEventRecord(e1, s));
            HIPCHK(hipStreamSynchronize(s2));
            HIPCHK(hipEventSynchronize(e1));
            float ms = 0.f;
            HIPCHK(hipEventElapsedTime(&ms, e0, e1));
            HIPCHK(hipGetLastError());
            return (double)ms / passes;
        };
        const double gb = (double)nq / 1e9;
        const double m1 = bench(1), m2 = bench(2);
        printf("streams: %s 1 stream %.1f GB/s | 2 streams %d GPU-reads in %.3f ms = %.1f GB/s aggregate"
               " (%.2fx per token)\n", sh.name, gb / (m1 / 1e3), 2, m2, 2.0 * gb / (m2 / 1e3),
               (2.0 * gb / m2) / (gb / m1));
        HIPCHK(hipStreamDestroy(s2));
    }

    // the one number that matters: seconds a *token* of this shape mix costs at each batch
    printf("\n(speedup = per-token throughput gain, i.e. GB/s x BATCH / GB/s at BATCH 1)\n");
    printf("total ms for one pass over the table: ");
    for (int i = 0; i < 4; ++i) printf("%.3f ", tot[i]);
    printf("ms\nper-token ms (total / B):           ");
    const int bs[4] = {1, 2, 4, 8};
    for (int i = 0; i < 4; ++i) printf("%.3f ", tot[i] / bs[i]);
    printf("ms\ntok/s:                                ");
    for (int i = 0; i < 4; ++i) printf("%.1f ", 1000.0 * bs[i] / tot[i]);
    printf("\n");
    return 0;
}
