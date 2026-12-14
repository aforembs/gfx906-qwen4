// R1: does int8 V_DOT4 beat fp16 arithmetic on gfx906 for our expert shapes?
//
// Arms per shape (all with the activation staged in LDS, i.e. HBM traffic is the
// weight bytes only):
//   q8 dot4 b=1/b=8  int8 weights x int8 activations, V_DOT4_I32_I8
//   q8 f16acc        int8 weights, convert-then-fma: same bytes, no dot
//   f16              fp16 weights (2x bytes), fp16 fma: a plain engine
// Output is weight bytes/s and TFLOP/s, plus per-token cost extrapolated to the
// full expert workload of each model.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <functional>
#include <algorithm>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static const char * dev_name() {
    static char buf[256] = {0};
    if (!buf[0]) {
        hipDeviceProp_t p; HIPCHK(hipGetDeviceProperties(&p, 0));
        snprintf(buf, sizeof buf, "%s (%s, %d CU, %d MB)", p.name, p.gcnArchName,
                 p.multiProcessorCount, (int)(p.totalGlobalMem >> 20));
    }
    return buf;
}

struct Buf {
    void * p = nullptr; size_t bytes = 0;
};
static Buf alloc(size_t bytes) {
    Buf b; b.bytes = bytes;
    HIPCHK(hipMalloc(&b.p, bytes));
    HIPCHK(hipMemset(b.p, 0, bytes));
    return b;
}

template <typename F>
static double timeit(hipStream_t s, int iters, F && launch) {
    launch();
    HIPCHK(hipStreamSynchronize(s));
    hipEvent_t a, b;
    HIPCHK(hipEventCreate(&a)); HIPCHK(hipEventCreate(&b));
    HIPCHK(hipEventRecord(a, s));
    for (int i = 0; i < iters; ++i) launch();
    HIPCHK(hipEventRecord(b, s));
    HIPCHK(hipEventSynchronize(b));
    float ms = 0.f; HIPCHK(hipEventElapsedTime(&ms, a, b));
    hipEventDestroy(a); hipEventDestroy(b);
    return ms / 1000.0 / iters;
}

// Pack a float row into x4-interleaved q8 groups.
static void pack_q8_x4(const float * src, q8_block_x4 * dst, int K) {
    const int nblk = K / 32, ngrp = nblk / 4;
    std::vector<q8_block> tmp(nblk);
    quantize_q8(src, tmp.data(), K);
    for (int g = 0; g < ngrp; ++g)
        for (int k = 0; k < 4; ++k) {
            dst[g].d[k] = tmp[g * 4 + k].d;
            memcpy(dst[g].qs[k], tmp[g * 4 + k].qs, 32);
        }
}

struct BenchShape { const char * name; int M; int K; };

// Straight int8 reference for one output row, in the q8_block_x4 layout.
static float cpu_gemv_row(const std::vector<q8_block_x4> & wq, const q8_block_x4 * ar,
                          int ngrp, int r) {
    const q8_block_x4 * wr = &wq[(size_t)r * ngrp];
    float want = 0.f;
    for (int g = 0; g < ngrp; ++g)
        for (int k = 0; k < 4; ++k) {
            int32_t is = 0;
            for (int j = 0; j < 32; ++j)
                is += (int32_t)wr[g].qs[k][j] * (int32_t)ar[g].qs[k][j];
            want += (float)__half2float(wr[g].d[k]) * (float)__half2float(ar[g].d[k]) * is;
        }
    return want;
}

int main(int argc, char ** argv) {
    // --smoke: one launch per arm, synchronised, every row verified, no timing.
    // Run this first after touching a kernel: a hang is then a single bounded
    // launch rather than the timing loop's thousands of them.
    const bool smoke = argc > 1 && std::string(argv[1]) == "--smoke";

    hipStream_t s; HIPCHK(hipStreamCreate(&s));
    printf("device: %s%s\n\n", dev_name(), smoke ? "   [smoke]" : "");

    {   // launch floor: an empty kernel, i.e. what every dispatch costs
        const double t = timeit(s, 2000, [&] { launch_noop(s); });
        printf("empty kernel launch  : %6.2f us  (%.0f launches/ms)\n", t * 1e6, 1e-3 / t);
    }

    {   // bandwidth the kernels are judged against
        const size_t bytes = 1ull << 31;
        Buf b = alloc(bytes);
        int * sink = nullptr; HIPCHK(hipMalloc(&sink, 4));
        double t = timeit(s, 10, [&] { launch_stream_read(b.p, bytes, sink, 1024, s); });
        printf("stream read ceiling : %7.1f GB/s (2 GiB in %.1f ms)\n\n", bytes / t / 1e9, t * 1e3);
        hipFree(b.p); hipFree(sink);
    }

    {   // arithmetic ceilings: 60 blocks x 256 threads x iters x 8 ops x 8 chains
        int * sink = nullptr; HIPCHK(hipMalloc(&sink, 4));
        const int iters = 20000, blocks = 240, threads = 256;
        const double lanes = (double)blocks * threads;
        auto probe = [&](const char * name, auto && launch, double macs_per_op) {
            const double t = timeit(s, 3, [&] { launch(); });
            const double macs = lanes * iters * 8.0 * 8.0 * macs_per_op;
            const double lane_cycles = 60.0 * 64.0 * 1.4e9;        // 60 CU, 64 lanes, ~1.4 GHz
            printf("%-22s %6.2f TMAC/s  %5.2f MAC/lane-cycle  %.1f TFLOP/s\n",
                   name, macs / t / 1e12, macs / t / lane_cycles, 2.0 * macs / t / 1e12);
        };
        probe("V_DOT4_I32_I8", [&] { launch_sdot_rate(blocks, iters, sink, s); }, 4.0);
        printf("\n");
        hipFree(sink);
    }

    const BenchShape shapes[] = {
        {"router          512x2560", 512, 2560},
        {"expert gate|up  1280x2560", 1280, 2560},   // Qwen, 2*640 rows
        {"expert down     2560x640 ", 2560, 640},
        {"mini gate|up    2304x2304", 2304, 2304},
        {"mini down       1152x2304", 1152, 2304},
        {"attn q proj    6144x2560", 6144, 2560},
    };

    printf("%-26s %-15s %9s %8s %8s %8s\n", "shape", "arm", "ms/call", "GB/s", "TFLOP/s", "x f16");
    printf("%s\n", std::string(82, '-').c_str());

    for (const BenchShape & sh : shapes) {
        const size_t nval = (size_t)sh.M * sh.K;
        const int nblk = sh.K / 32, ngrp = nblk / 4;
        if (nblk % 4) { printf("%s: K must be a multiple of 128\n", sh.name); continue; }

        // ---- host-side data, then one copy each (never write device memory from
        //      the host: on this card it silently succeeds through the BAR and
        //      gives wrong answers)
        std::vector<float> hw(nval), ha(sh.K);
        for (size_t i = 0; i < nval; ++i) hw[i] = std::sin((double)i * 0.7) * 0.5f;
        for (int i = 0; i < sh.K; ++i) ha[i] = std::cos((double)i * 1.3) * 0.5f;

        std::vector<q8_block_x4> wq((size_t)sh.M * ngrp);
        for (int r = 0; r < sh.M; ++r) pack_q8_x4(&hw[(size_t)r * sh.K], &wq[(size_t)r * ngrp], sh.K);
        std::vector<q8_block_x4> aq((size_t)8 * ngrp);
        for (int t = 0; t < 8; ++t) {
            std::vector<float> row(sh.K);
            for (int i = 0; i < sh.K; ++i) row[i] = ha[(size_t)(t * 37 + i) % sh.K];
            pack_q8_x4(row.data(), &aq[(size_t)t * ngrp], sh.K);
        }
        std::vector<__half> hh(nval);
        for (size_t i = 0; i < nval; ++i) hh[i] = __float2half(hw[i]);
        std::vector<__half> hha(sh.K);      // the activation, not weight row 0
        for (int i = 0; i < sh.K; ++i) hha[i] = __float2half(ha[i]);

        Buf dW   = alloc(wq.size() * sizeof(q8_block_x4));
        Buf dA   = alloc(aq.size() * sizeof(q8_block_x4));
        Buf dWh  = alloc(hh.size() * sizeof(__half));
        Buf dAh  = alloc(sizeof(__half) * sh.K);
        float * out = nullptr; HIPCHK(hipMalloc(&out, sizeof(float) * (size_t)sh.M * 8));
        HIPCHK(hipMemcpy(dW.p, wq.data(), dW.bytes, hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(dA.p, aq.data(), dA.bytes, hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(dWh.p, hh.data(), dWh.bytes, hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(dAh.p, hha.data(), sizeof(__half) * sh.K, hipMemcpyHostToDevice));

        // ---- same numbers repacked into the kernel-native SoA layout
        //      (nblk = sh.K/32 is already in scope from the x4 packing above)
        Buf sWq = alloc((size_t)sh.M * nblk * 32);
        Buf sWd = alloc((size_t)sh.M * nblk * sizeof(__half));
        Buf sAq = alloc((size_t)8 * nblk * 32);
        Buf sAd = alloc((size_t)8 * nblk * sizeof(__half));
        Buf sPart = alloc(sizeof(float) * (size_t)sh.M * 8 * 16);  // KSPLIT * BATCH <= 16 * 8
        {
            std::vector<int8_t> q(sWq.bytes);
            std::vector<__half> d((size_t)sh.M * nblk);
            for (int r = 0; r < sh.M; ++r)
                pack_q8_soa_row(&hw[(size_t)r * sh.K], &q[(size_t)r * nblk * 32],
                                &d[(size_t)r * nblk], sh.K);
            HIPCHK(hipMemcpy(sWq.p, q.data(), sWq.bytes, hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(sWd.p, d.data(), sWd.bytes, hipMemcpyHostToDevice));

            std::vector<int8_t> qa(sAq.bytes);
            std::vector<__half> da((size_t)8 * nblk);
            for (int t = 0; t < 8; ++t) {
                std::vector<float> row(sh.K);
                for (int i = 0; i < sh.K; ++i) row[i] = ha[(size_t)(t * 37 + i) % sh.K];
                pack_q8_soa_row(row.data(), &qa[(size_t)t * nblk * 32], &da[(size_t)t * nblk], sh.K);
            }
            HIPCHK(hipMemcpy(sAq.p, qa.data(), sAq.bytes, hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(sAd.p, da.data(), sAd.bytes, hipMemcpyHostToDevice));
        }

        // ---- verify the int8 arm against a straight CPU recomputation
        launch_gemv<1, true>(dW.p, dA.p, out, sh.M, ngrp, s);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> got(sh.M);
        HIPCHK(hipMemcpy(got.data(), out, sizeof(float) * sh.M, hipMemcpyDeviceToHost));
        float maxrel = 0.f;
        int worst_row = -1;
        float want_max = 0.f;
        for (int r = 0; r < sh.M; ++r) want_max = std::max(want_max, std::fabs(cpu_gemv_row(wq, aq.data(), ngrp, r)));
        const int rows_checked = smoke ? sh.M : 4;
        for (int i = 0; i < rows_checked; ++i) {
            const int r = smoke ? i : (i == 0 ? 0 : i == 1 ? 1 : i == 2 ? sh.M / 2 : sh.M - 1);
            const float want = cpu_gemv_row(wq, aq.data(), ngrp, r);
            // normalise by the vector's peak magnitude: per-row sums cancel to
            // near zero for these test patterns, so a per-row denominator is
            // meaningless
            const float rel = std::fabs(got[r] - want) / std::max(1e-3f, want_max);
            if (rel > maxrel) { maxrel = rel; worst_row = r; }
        }

        if (smoke) {
            // One bounded launch of each remaining arm, then compare.  A wave
            // that never completes shows up here as a ring timeout, not as a
            // silently wedged desktop hours later.
            auto arm = [&](const char * name, auto && launch) {
                launch();
                HIPCHK(hipStreamSynchronize(s));
                std::vector<float> v(sh.M);
                HIPCHK(hipMemcpy(v.data(), out, sizeof(float) * sh.M, hipMemcpyDeviceToHost));
                float d = 0.f;
                float vmax = 0.f;
                for (int r = 0; r < sh.M; ++r) vmax = std::max(vmax, std::fabs(got[r]));
                for (int r = 0; r < sh.M; ++r)
                    d = std::max(d, std::fabs(v[r] - got[r]) / std::max(1e-3f, vmax));
                printf("  %-14s %-34s max rel diff vs dot4 %.1e\n", name, "1 launch ok", d);
                (void)0;
            };
            arm("q8 dot4 b=8", [&] { launch_gemv<8, true>(dW.p, dA.p, out, sh.M, ngrp, s); });
            arm("q8 f16acc b=1", [&] { launch_gemv<1, false>(dW.p, dA.p, out, sh.M, ngrp, s); });
            arm("q8 soa dot4 b=1", [&] { launch_gemv_soa<1, true>(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, s); });
            arm("q8 soa b=1 rows/wave1", [&] { launch_gemv_soa_rows<1, true, 1>(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, s); });
            arm("q8 soa b=1 rows/wave2", [&] { launch_gemv_soa_rows<1, true, 2>(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, s); });
            arm("q8 soa dot4 b=8", [&] { launch_gemv_soa<8, true>(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, s); });
            arm("q8 soa f16acc b=1", [&] { launch_gemv_soa<1, false>(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, s); });
            arm("q8 soa2 dot4 b=1", [&] { launch_gemv_soa2<1, true>(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, s); });
            arm("q8 soa dot4 b=1 split2", [&] { launch_gemv_soa_split<1, true, 2>(sWq.p, sWd.p, sAq.p, sAd.p, (float *)sPart.p, out, sh.M, nblk, s); });
            arm("q8 soa dot4 b=1 split4", [&] { launch_gemv_soa_split<1, true, 4>(sWq.p, sWd.p, sAq.p, sAd.p, (float *)sPart.p, out, sh.M, nblk, s); });
            arm("q8 soa dot4 b=8 split2", [&] { launch_gemv_soa_split<8, true, 2>(sWq.p, sWd.p, sAq.p, sAd.p, (float *)sPart.p, out, sh.M, nblk, s); });
            arm("q8 lds dot4 b=8", [&] { launch_gemv_soa_batch(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, 8, s); });
            arm("q8 lds2 dot4 b=8", [&] { launch_gemv_soa_batch_v2(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, 8, s); });
            arm("q8 lds3 dot4 b=8", [&] { launch_gemv_soa_batch_v3(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, 8, s); });
            arm("q8 lds6 dot4 b=8", [&] { launch_gemv_soa_batch_v6(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, 8, s); });
            arm("q8 lds7 dot4 b=8", [&] { launch_gemv_soa_batch_v7(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, 8, s); });
            arm("q8 lds7 dot4 b=4", [&] { launch_gemv_soa_batch_v7(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, 4, s); });
            arm("q8 rowlane b=8 s1", [&] { launch_gemv_row_lane(sWq.p, sWd.p, sAq.p, sAd.p, (float *)sPart.p, out, sh.M, nblk, 8, 1, s); });
            arm("q8 rowlane b=8 s8", [&] { launch_gemv_row_lane(sWq.p, sWd.p, sAq.p, sAd.p, (float *)sPart.p, out, sh.M, nblk, 8, 8, s); });
            arm("q8 soa2 dot4 b=8", [&] { launch_gemv_soa2<8, true>(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, s); });
            arm("q8 soa2 f16acc b=1", [&] { launch_gemv_soa2<1, false>(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, s); });
            arm("f16 b=1", [&] { launch_gemv_f16(dWh.p, dAh.p, out, sh.M, sh.K, s); });
            printf("  %-14s %d rows verified, max |err|/max|ref| = %.1e (worst row %d: got %.4f want %.4f)\n",
                   "q8 dot4 b=1", sh.M, maxrel, worst_row,
                   worst_row >= 0 ? got[worst_row] : 0.f,
                   worst_row >= 0 ? cpu_gemv_row(wq, aq.data(), ngrp, worst_row) : 0.f);
            hipFree(dW.p); hipFree(dA.p); hipFree(dWh.p); hipFree(dAh.p); hipFree(out);
            hipFree(sWq.p); hipFree(sWd.p); hipFree(sAq.p); hipFree(sAd.p); hipFree(sPart.p); hipFree(sPart.p);
            continue;
        }

        const double bq8 = (double)sh.M * sh.K * 1.0625;      // 34 B per 32 values
        const double bf16 = (double)sh.M * sh.K * 2.0;
        const double fl = 2.0 * sh.M * sh.K;
        const int iters = (int)std::max(20.0, 1.6e9 / bq8);

        const double t1 = timeit(s, iters, [&] { launch_gemv<1, true>(dW.p, dA.p, out, sh.M, ngrp, s); });
        const double t8 = timeit(s, std::max(10, iters / 4), [&] { launch_gemv<8, true>(dW.p, dA.p, out, sh.M, ngrp, s); });
        const double tf = timeit(s, iters, [&] { launch_gemv<1, false>(dW.p, dA.p, out, sh.M, ngrp, s); });
        const double th = timeit(s, iters, [&] { launch_gemv_f16(dWh.p, dAh.p, out, sh.M, sh.K, s); });
        const double s1 = timeit(s, iters, [&] { launch_gemv_soa<1, true>(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, s); });
        const double s1r4 = timeit(s, iters, [&] { launch_gemv_soa_rows<1, true, 4>(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, s); });
        const double s8 = timeit(s, std::max(10, iters / 4), [&] { launch_gemv_soa<8, true>(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, s); });
        const double sf = timeit(s, iters, [&] { launch_gemv_soa<1, false>(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, s); });
        const double u1 = timeit(s, iters, [&] { launch_gemv_soa2<1, true>(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, s); });
        const double u8 = timeit(s, std::max(10, iters / 4), [&] { launch_gemv_soa2<8, true>(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, s); });
        const double uf = timeit(s, iters, [&] { launch_gemv_soa2<1, false>(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, s); });
        const double b8 = timeit(s, std::max(10, iters / 4), [&] { launch_gemv_soa_batch(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, 8, s); });
        const double b8v2 = timeit(s, std::max(10, iters / 4), [&] { launch_gemv_soa_batch_v2(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, 8, s); });
        const double b8v3 = timeit(s, std::max(10, iters / 4), [&] { launch_gemv_soa_batch_v3(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, 8, s); });
        const double b4v3 = timeit(s, std::max(10, iters / 4), [&] { launch_gemv_soa_batch_v3(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, 4, s); });
        const double b8v6 = timeit(s, std::max(10, iters / 4), [&] { launch_gemv_soa_batch_v6(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, 8, s); });
        const double b4v6 = timeit(s, std::max(10, iters / 4), [&] { launch_gemv_soa_batch_v6(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, 4, s); });
        const double b8v7 = timeit(s, std::max(10, iters / 4), [&] { launch_gemv_soa_batch_v7(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, 8, s); });
        const double b4v7 = timeit(s, std::max(10, iters / 4), [&] { launch_gemv_soa_batch_v7(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, 4, s); });
        const double rl1 = timeit(s, std::max(10, iters / 4), [&] { launch_gemv_row_lane(sWq.p, sWd.p, sAq.p, sAd.p, (float *)sPart.p, out, sh.M, nblk, 8, 1, s); });
        const double rl8 = timeit(s, std::max(10, iters / 4), [&] { launch_gemv_row_lane(sWq.p, sWd.p, sAq.p, sAd.p, (float *)sPart.p, out, sh.M, nblk, 8, 8, s); });
        const double b4 = timeit(s, std::max(10, iters / 2), [&] { launch_gemv_soa_batch(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, 4, s); });
        const double k2 = timeit(s, iters, [&] { launch_gemv_soa_split<1, true, 2>(sWq.p, sWd.p, sAq.p, sAd.p, (float *)sPart.p, out, sh.M, nblk, s); });
        const double k4 = timeit(s, iters, [&] { launch_gemv_soa_split<1, true, 4>(sWq.p, sWd.p, sAq.p, sAd.p, (float *)sPart.p, out, sh.M, nblk, s); });
        const double k8 = timeit(s, std::max(10, iters / 4), [&] { launch_gemv_soa_split<8, true, 2>(sWq.p, sWd.p, sAq.p, sAd.p, (float *)sPart.p, out, sh.M, nblk, s); });
        // R37's knob on the register-resident kernel (R38): rows per wave 1/2/4
        const double rw2 = timeit(s, iters, [&] { launch_gemv_soa_rows<1, true, 2>(sWq.p, sWd.p, sAq.p, sAd.p, out, sh.M, nblk, s); });
        const int ks_auto = split_k_for(sh.M);
        const double kauto = ks_auto == 4 ? k4 : ks_auto == 2 ? k2 : s1;
        // launch floor: the same kernel doing 8 rows of work, i.e. ~nothing.
        // At 7 us per call on the small shapes this is a large share of the
        // measured time, so report it instead of pretending it is bandwidth.
        const double lf = timeit(s, iters, [&] { launch_gemv_soa<1, true>(sWq.p, sWd.p, sAq.p, sAd.p, out, 8, nblk, s); });

        auto line = [&](const char * arm, double t, double bytes, double flops) {
            printf("%-26s %-15s %9.3f %8.1f %8.2f %8.2f\n", sh.name, arm, t * 1e3,
                   bytes / t / 1e9, flops / t / 1e12, th / t);
        };
        line("q8 dot4 b=1",  t1, bq8, fl);
        line("q8 dot4 b=8",  t8, bq8, fl * 8);
        line("q8 f16acc b=1", tf, bq8, fl);
        line("f16 b=1",      th, bf16, fl);
        line("q8 soa dot4 b=1",  s1, bq8, fl);
        line("q8 soa dot4 b=1 r4", s1r4, bq8, fl);
        line("q8 soa dot4 b=8",  s8, bq8, fl * 8);
        line("q8 soa f16acc b=1", sf, bq8, fl);
        line("q8 soa2 dot4 b=1", u1, bq8, fl);
        line("q8 soa2 dot4 b=8", u8, bq8, fl * 8);
        line("q8 soa2 f16acc b=1", uf, bq8, fl);
        line("soa b=1 rows/wave2", rw2, bq8, fl);
        line("soa b=1 split2", k2, bq8, fl);
        line("soa b=1 split4", k4, bq8, fl);
        line("soa b=8 split2", k8, bq8, fl * 8);
        line("q8 lds dot4 b=4", b4, bq8, fl * 4);
        line("q8 lds dot4 b=8", b8, bq8, fl * 8);
        line("q8 lds2 dot4 b=8", b8v2, bq8, fl * 8);
        line("q8 lds3 dot4 b=8", b8v3, bq8, fl * 8);
        line("q8 lds3 dot4 b=4", b4v3, bq8, fl * 4);
        line("q8 lds6 dot4 b=8", b8v6, bq8, fl * 8);
        line("q8 lds6 dot4 b=4", b4v6, bq8, fl * 4);
        line("q8 lds7 dot4 b=8", b8v7, bq8, fl * 8);
        line("q8 lds7 dot4 b=4", b4v7, bq8, fl * 4);
        line("q8 rowlane b=8 split1", rl1, bq8, fl * 8);
        line("q8 rowlane b=8 split8", rl8, bq8, fl * 8);
        line("soa b=1 splitK=auto", kauto, bq8, fl);
        printf("%-26s %-15s %9s %8.1f %8s %8s   (%.0f%% of stream ceiling)\n", "", "dot4 b=1 GB/s", "",
               bq8 / t1 / 1e9, "", "", 100.0 * (bq8 / t1 / 1e9) / 818.0);
        printf("%-26s %-15s %9s %8.1f %8s %8s   (%.0f%% of stream ceiling)\n", "", "soa b=1 GB/s", "",
               bq8 / s1 / 1e9, "", "", 100.0 * (bq8 / s1 / 1e9) / 818.0);
        printf("%-26s %-15s %9s %8.1f %8s %8s   (%.0f%% of stream ceiling)\n", "", "soa2 b=1 GB/s", "",
               bq8 / u1 / 1e9, "", "", 100.0 * (bq8 / u1 / 1e9) / 818.0);
        printf("%-26s %-15s %9s %8.1f %8s %8s   (%.0f%% of stream ceiling, chosen split %d)\n", "",
               "splitK auto GB/s", "", bq8 / kauto / 1e9, "", "",
               100.0 * (bq8 / kauto / 1e9) / 818.0, ks_auto);
        printf("%-26s %-15s %9.3f %4.1f%% of soa b=1 %s  -> soa b=1 without launch floor: %.1f GB/s\n",
               "", "launch floor", lf * 1e3, 100.0 * lf / s1, "",
               bq8 / std::max(1e-9, s1 - lf) / 1e9);
        if (maxrel > 2e-3f)
            printf("  !! int8 arm disagrees with the CPU reference, max rel err %.2e (row %d)\n", maxrel, worst_row);
        else
            printf("  ok  int8 arm matches the CPU reference (max rel err %.1e)\n", maxrel);

        hipFree(dW.p); hipFree(dA.p); hipFree(dWh.p); hipFree(dAh.p); hipFree(out);
        hipFree(sWq.p); hipFree(sWd.p); hipFree(sAq.p); hipFree(sAd.p); hipFree(sPart.p);
    }
    return 0;
}
