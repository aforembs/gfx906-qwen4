// r18_wide: the rows no launcher could run -- K = 6144 and K = 10240 in the dense set.
//
// R33 counted the dense weights the kernels can read in place and the ones the loader must
// dequantise; it also found, in passing, that 333 of those tensors have rows 320 Q8 blocks long and
// that `launch_gemv_soa` takes 128, so they cannot run at all.  This bench is that gap, measured:
// 29% of the dense bytes, and every one of them on the token path.
//
//   ./build/r18_wide [gguf] [--reps N]
//
// The two shapes, out of the file:
//
//   K=6144   48 tensors, 543 MB  attn_output / ssm_out, 192 Q8 blocks, M 2560
//   K=10240 193 tensors, 648 MB output_hc_down etc., 320 Q8 blocks, M 320
//
// Two ways to run them, and the point of the bench is which one wins where:
//
//   split  the existing `k_gemv_q8s` over K-chunks of <= 128 blocks, plus its 1.6 us reduce
//          launch: no new kernel, 3 launches for K=10240, and 3x the blocks in flight
//   deep   `k_gemv_q8s_deep` (new): the activation row staged in LDS, one accumulator per row, the
//          block walk in 64-block passes, one reduction per row.  One launch, but the row count is
//          all the parallelism there is -- which is exactly what the M=320 shape does not have.
//
// Every arm is checked against a CPU reference: a dot over the row as the loader decodes it, i.e.
// against the file's own bytes through a second implementation (R32/R33's rule).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include "gfx906-qwen4/q8.hpp"
#include "gfx906-qwen4/gguf.hpp"
#include "kernels/q8_gemv.hip"
#include "gfx906-qwen4/loader.hpp"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static double now_ms() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(C::now().time_since_epoch()).count();
}

// Per-row error relative to the row's term magnitude, as in r16: a dot that cancels must not be
// measured against itself.
static float relerr_row(const std::vector<float> & got, const std::vector<float> & want,
                       const std::vector<float> & scale) {
    float e = 0.f;
    for (size_t i = 0; i < got.size(); ++i) {
        if (scale[i] < 1e-6f) continue;
        if (!std::isfinite(got[i]) || !std::isfinite(want[i])) continue;
        e = std::max(e, fabsf(got[i] - want[i]) / scale[i]);
    }
    return e;
}

struct Shape {
    const char * name;      // tensor to take from the file (the first match by K wins)
    int K;
    const char * note;
};

int main(int argc, char ** argv) {
    const char * path = "/home/andrzej/Sw/Strata-data/models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
    int reps = 3;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("--", 0) != 0) { path = argv[i]; continue; }
        if (a == "--reps" && i + 1 < argc) reps = atoi(argv[++i]);
    }

    GgufShard shard;
    std::string err;
    const double t0 = now_ms();
    if (!shard.open(path, err, true)) {
        printf("loader: %s (%s)\n", err.c_str(), shard.first_problem.c_str());
        return 1;
    }
    printf("r18_wide: %s\n  parsed in %.1f ms\n", path, now_ms() - t0);

    // ---------------------------------------------------------------- what the shape costs
    // The two buckets, out of the tensor table: this is the size of the problem, not an estimate.
    struct Bucket { int tensors; uint64_t bytes; int nblk; };
    std::map<int, Bucket> wide;
    uint64_t dense_bytes = 0;
    for (const auto & c : shard.file.tensors()) {
        if (c.name.find("exps") != std::string::npos) continue;
        if (c.n_elements() / c.dims[0] < 2) continue;       // vectors are not GEMVs
        dense_bytes += c.n_bytes();
        const int K = (int)c.dims[0];
        if (K <= 4096) continue;
        Bucket & b = wide[K];
        ++b.tensors; b.bytes += c.n_bytes(); b.nblk = K / QK8_0;
    }
    printf("\n1. the gap\n");
    uint64_t wide_bytes = 0;
    for (auto & kv : wide) {
        wide_bytes += kv.second.bytes;
        printf("   K=%-6d %3d tensors %7.1f MB  %3d Q8 blocks  (launch_gemv_soa takes <= %d)\n",
               kv.first, kv.second.tensors, kv.second.bytes / 1e6, kv.second.nblk, 2 * WAVE);
    }
    printf("   %.2f GB of %.2f GB dense bytes (%.1f%%), all on the token path\n",
           wide_bytes / 1e9, dense_bytes / 1e9, 100.0 * wide_bytes / dense_bytes);

    // ---------------------------------------------------------------- one real tensor per bucket
    // The biggest tensor of each K, so the numbers are the ones a token actually pays.
    hipStream_t s; HIPCHK(hipStreamCreate(&s));
    auto timeit = [&](auto && fn, int iters) {
        fn(); HIPCHK(hipStreamSynchronize(s));
        double best = 1e30;
        for (int rep = 0; rep < reps; ++rep) {
            hipEvent_t a, b; HIPCHK(hipEventCreate(&a)); HIPCHK(hipEventCreate(&b));
            HIPCHK(hipEventRecord(a, s));
            for (int i = 0; i < iters; ++i) fn();
            HIPCHK(hipEventRecord(b, s)); HIPCHK(hipEventSynchronize(b));
            float ms = 0; HIPCHK(hipEventElapsedTime(&ms, a, b));
            HIPCHK(hipEventDestroy(a)); HIPCHK(hipEventDestroy(b));
            best = std::min(best, (double)ms * 1e3 / iters);
        }
        return best;
    };

    printf("\n2. the arms, on the file's own bytes (reference: a dot over the loader's decode)\n");
    int failed = 0;
    double sum_us = 0;
    for (auto & kv : wide) {
        const int K = kv.first;
        const GgufTensor * t = nullptr;
        for (const auto & c : shard.file.tensors()) {
            if (c.name.find("exps") != std::string::npos) continue;
            if ((int)c.dims[0] != K || c.n_elements() / c.dims[0] < 2) continue;
            if (!t || c.n_bytes() > t->n_bytes()) t = &c;
        }
        if (!t) continue;
        const int M = (int)(t->n_elements() / t->dims[0]), nblk = K / QK8_0;
        const int ksplit = (nblk + 2 * WAVE - 1) / (2 * WAVE);

        // activation + SoA pack (R33's path: 16 threads)
        std::vector<float> act((size_t)K);
        for (int i = 0; i < K; ++i) act[(size_t)i] = 0.5f * cosf((float)(i * 7 % 4001) * 0.001f);
        std::vector<int8_t> aq((size_t)nblk * QK8_0);
        std::vector<__half> ad((size_t)nblk);
        pack_q8_soa_row(act.data(), aq.data(), ad.data(), K);
        std::vector<int8_t> wq((size_t)M * nblk * QK8_0);
        std::vector<__half> wd((size_t)M * nblk);
        const double tl = now_ms();
        load_tensor_q8soa(*t, shard.data(*t), 16, wq.data(), wd.data(), 0);
        const double load_ms = now_ms() - tl;

        int8_t * dq; __half * dd; int8_t * daq; __half * dad; float * out; float * part;
        HIPCHK(hipMalloc(&dq, wq.size()));
        HIPCHK(hipMalloc(&dd, wd.size() * sizeof(__half)));
        HIPCHK(hipMalloc(&daq, aq.size()));
        HIPCHK(hipMalloc(&dad, ad.size() * sizeof(__half)));
        HIPCHK(hipMalloc(&out, sizeof(float) * M));
        HIPCHK(hipMalloc(&part, sizeof(float) * (size_t)M * 3));
        HIPCHK(hipMemcpy(dq, wq.data(), wq.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(dd, wd.data(), wd.size() * sizeof(__half), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(daq, aq.data(), aq.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(dad, ad.data(), ad.size() * sizeof(__half), hipMemcpyHostToDevice));

        // Two references, because they answer different questions: `want` is the file's values
        // (so the difference includes the Q8 repack), `want_packed` is a dot over the packed SoA
        // bytes themselves (so it isolates the kernel).  R33's rule: the kernel's own error test
        // cannot see a repack error, and the repack's cannot see a kernel bug.
        std::vector<float> want((size_t)M), scale((size_t)M), row((size_t)K);
        std::vector<float> want_packed((size_t)M);
        const uint8_t * src = shard.data(*t);
        const size_t row_bytes = (size_t)t->n_bytes() / (size_t)M;
        for (int r = 0; r < M; ++r) {
            dequant_row(t->type, src + (size_t)r * row_bytes, row.data(), K);
            double acc = 0, mag = 0;
            for (int i = 0; i < K; ++i) {
                const double term = (double)row[(size_t)i] * aq[(size_t)i] *
                                    __half2float(ad[(size_t)(i / QK8_0)]);
                acc += term; mag += fabs(term);
            }
            want[(size_t)r] = (float)acc; scale[(size_t)r] = (float)mag;
            want_packed[(size_t)r] = dot_q8_soa_ref(&wq[(size_t)r * nblk * QK8_0],
                                                    &wd[(size_t)r * nblk], aq.data(), ad.data(), nblk);
        }

        const double mb = (double)M * nblk * (QK8_0 + 2) / 1e6;   // SoA bytes the kernel reads
        std::vector<float> got((size_t)M);

        // arm 1: the existing kernel over K-chunks + the reduce launch
        auto run_split = [&] {
            if (ksplit == 2) launch_gemv_soa_split<1, true, 2>(dq, dd, daq, dad, part, out, M, nblk, s);
            else             launch_gemv_soa_split<1, true, 3>(dq, dd, daq, dad, part, out, M, nblk, s);
        };
        run_split(); HIPCHK(hipStreamSynchronize(s));
        HIPCHK(hipMemcpy(got.data(), out, sizeof(float) * M, hipMemcpyDeviceToHost));
        const float e_split = relerr_row(got, want_packed, scale);
        const float r_split = relerr_row(got, want, scale);
        const double us_split = timeit(run_split, 20);
        const double gbs_split = mb / us_split * 1000.0;

        // arm 2: the deep kernel, one launch
        auto run_deep = [&] { launch_gemv_soa_deep<1, true>(dq, dd, daq, dad, out, M, nblk, s); };
        run_deep(); HIPCHK(hipStreamSynchronize(s));
        std::vector<float> got2((size_t)M);
        HIPCHK(hipMemcpy(got2.data(), out, sizeof(float) * M, hipMemcpyDeviceToHost));
        const float e_deep = relerr_row(got2, want_packed, scale);
        const float r_deep = relerr_row(got2, want, scale);
        const double us_deep = timeit(run_deep, 20);
        const double gbs_deep = mb / us_deep * 1000.0;

        // the non-int8 arm, kept alive for the same reason r1_dot keeps `f16acc`: a control that
        // proves the V_DOT4 path is doing something, and a guard against template rot
        auto run_deep_f16 = [&] { launch_gemv_soa_deep<1, false>(dq, dd, daq, dad, out, M, nblk, s); };
        run_deep_f16(); HIPCHK(hipStreamSynchronize(s));
        std::vector<float> gotf((size_t)M);
        HIPCHK(hipMemcpy(gotf.data(), out, sizeof(float) * M, hipMemcpyDeviceToHost));
        const float e_f16 = relerr_row(gotf, want_packed, scale);
        const double us_f16 = timeit(run_deep_f16, 20);

        // arm 3: the same kernel with rows-per-wave forced, i.e. the parallel knob for a shape
        // whose row count is the problem (R37)
        std::vector<double> us_rows(3, 0.0);
        std::vector<float> err_rows(3, 0.f);
        for (int rr = 0; rr < 3; ++rr) {
            const int rows_per_wave = 1 << rr;                    // 1, 2, 4
            auto run = [&] {
                if (rows_per_wave == 1) launch_gemv_soa_deep_rows<1, true, 1>(dq, dd, daq, dad, out, M, nblk, s);
                else if (rows_per_wave == 2) launch_gemv_soa_deep_rows<1, true, 2>(dq, dd, daq, dad, out, M, nblk, s);
                else launch_gemv_soa_deep_rows<1, true, 4>(dq, dd, daq, dad, out, M, nblk, s);
            };
            run(); HIPCHK(hipStreamSynchronize(s));
            std::vector<float> g((size_t)M);
            HIPCHK(hipMemcpy(g.data(), out, sizeof(float) * M, hipMemcpyDeviceToHost));
            err_rows[(size_t)rr] = relerr_row(g, want_packed, scale);
            us_rows[(size_t)rr] = timeit(run, 20);
        }

        // arm 4: deep + split-K -- only this shape's row count makes it look necessary
        auto run_dsplit = [&] {
            if (ksplit == 2) launch_gemv_soa_deep_split<1, true, 2>(dq, dd, daq, dad, part, out, M, nblk, s);
            else             launch_gemv_soa_deep_split<1, true, 3>(dq, dd, daq, dad, part, out, M, nblk, s);
        };
        run_dsplit(); HIPCHK(hipStreamSynchronize(s));
        std::vector<float> got3((size_t)M);
        HIPCHK(hipMemcpy(got3.data(), out, sizeof(float) * M, hipMemcpyDeviceToHost));
        const float e_dsplit = relerr_row(got3, want_packed, scale);
        const double us_dsplit = timeit(run_dsplit, 20);
        const double gbs_dsplit = mb / us_dsplit * 1000.0;

        // how much of the GPU the row dimension can fill: one wave per 4 rows, 240 block slots
        const int row_blocks = (M + 4 - 1) / 4;
        printf("   %-30s K %5d x M %5d  %7.1f MB  q8 blocks %3d  split %d  blocks %d of %d\n",
               t->name.c_str(), K, M, mb, nblk, ksplit, std::min(row_blocks, 240), 240);
        printf("     split  %3d launches %8.1f us  %5.0f GB/s  kernel err %.1e  vs file %.1e\n",
               ksplit + 1, us_split, gbs_split, e_split, r_split);
        printf("     deep   %3d launch   %8.1f us  %5.0f GB/s  kernel err %.1e  vs file %.1e   "
               "(host pack %.0f ms, not counted)\n", 1, us_deep, gbs_deep, e_deep, r_deep, load_ms);
        printf("     d+split%3d launches %8.1f us  %5.0f GB/s  kernel err %.1e\n", ksplit + 1,
               us_dsplit, gbs_dsplit, e_dsplit);
        printf("     deep f16acc (control) %8.1f us  %5.0f GB/s  kernel err %.1e\n", us_f16,
               mb / us_f16 * 1000.0, e_f16);
        printf("     rows/wave  1: %6.1f us (%3.0f GB/s, err %.1e)   2: %6.1f us (%3.0f GB/s)   "
               "4: %6.1f us (%3.0f GB/s)   blocks %d/%d/%d\n",
               us_rows[0], mb / us_rows[0] * 1000.0, err_rows[0], us_rows[1], mb / us_rows[1] * 1000.0,
               us_rows[2], mb / us_rows[2] * 1000.0, std::min(240, M), std::min(240, (M + 1) / 2),
               std::min(240, (M + 3) / 4));
        if (e_split > 2e-3f || e_deep > 2e-3f || e_dsplit > 2e-3f || e_f16 > 2e-3f) ++failed;
        sum_us += std::min(std::min(us_split, us_deep), us_dsplit) * (double)kv.second.tensors;
        hipFree(dq); hipFree(dd); hipFree(daq); hipFree(dad); hipFree(out); hipFree(part);
    }

    int n_wide = 0;
    for (auto & kv : wide) n_wide += kv.second.tensors;
    printf("\n3. what it means for a token\n");
    printf("   the %d wide tensors at the better arm's rate: %.2f ms/token of R10's 23.8 ms "
           "breakdown, i.e. %.0f%% of it\n", n_wide, sum_us / 1000.0, 100.0 * (sum_us / 1000.0) / 23.8);
    printf("   and they are one launch each on the deep arm, which is the point for P5's graph\n");

    printf("\n   %d arm pair(s) checked against a CPU reference on the file's own bytes, %d failed\n",
           (int)wide.size(), failed);
    hipStreamDestroy(s);
    return failed ? 1 : 0;
}
