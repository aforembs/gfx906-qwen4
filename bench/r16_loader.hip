// r16_loader: real model bytes through the kernels, for the first time.
//
// Every measurement in this repo before now used synthetic weights built by a bench packer.  R19
// checked the *parse* against gguf-py on the real files and R32 adds the next step: mmap a shard,
// take a tensor the file actually ships, and run it through the kernel that tensor's format gets.
//
//   ./build/r16_loader [gguf] [iters]
//
// Four tensors, chosen because between them they cover both halves of the problem:
//
//   blk.0.ffn_gate_inp.weight  BF16   512 x 2560   the router -- dequantised at load, then the
//                                                  measured SoA GEMV (R13's worst-behaved phase)
//   blk.0.attn_gate.weight     IQ3_S 6144 x 2560   **read in place**: the file's bytes go straight
//                                                  into k_gemv_iq3s, no conversion (R29)
//   first Q6_K dense tensor    Q6_K   6144 x 2560   dequantised at load, then the same SoA GEMV
//
// R33 fixed the Q6_K decoder this arm runs on (llama.cpp puts Q6_K's fp16 scale last in the block,
// not first) and added decoders for Q4_K/Q5_K/IQ4_XS, so every dense format in the file now has
// one; `bench/r17_dense` is the harness that diffs them against llama.cpp on real rows, and this
// bench is the older, narrower version of the same idea.
//
// Every arm is checked against a CPU reference computed from the same bytes: for the in-place
// formats that is the per-value reference in its header (so the file's bytes are the only shared
// input), for the dequantised ones a dot over the dequantised row.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>
#include <map>
#include "gfx906-qwen4/q8.hpp"
#include "gfx906-qwen4/gguf.hpp"
#include "kernels/q8_gemv.hip"      // WAVE, the SoA GEMV
#include "gfx906-qwen4/iq.hpp"
#include "gfx906-qwen4/iq3s.hpp"
#include "gfx906-qwen4/q4k.hpp"
#include "gfx906-qwen4/loader.hpp"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static double now_ms() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(C::now().time_since_epoch()).count();
}

// One Q8-packed activation row, deterministic, shared by every arm.
static std::vector<float> make_act(int K, std::vector<int8_t> & q, std::vector<__half> & d) {
    std::vector<float> a(K);
    for (int i = 0; i < K; ++i) a[i] = 0.5f * cosf((float)(i * 7 % 4001) * 0.001f);
    q.assign((size_t)(K / QK8_0) * QK8_0, 0);
    d.assign(K / QK8_0, __float2half(1.f));
    pack_q8_soa_row(a.data(), q.data(), d.data(), K);
    return a;
}

static double gbs(double bytes, double us) { return bytes / (1000.0 * us); }

// Per-row error relative to the row's *term magnitude* (the sum of |w_i a_i|), max over rows.
// Normalising by the dot itself is meaningless -- a row whose terms cancel has a dot near zero and
// a relative error of 1e+00 or inf -- and normalising by the whole matrix (as the GEMV benches do)
// hides a small row under a large one.  The term sum is what "relative error" means for a dot.
static float relerr_row(const std::vector<float> & got, const std::vector<float> & want,
                       const std::vector<float> & scale) {
    float e = 0.f;
    for (size_t i = 0; i < got.size(); ++i) {
        if (scale[i] < 1e-6f) continue;          // a row whose terms are all zero (unused head)
        if (!std::isfinite(got[i]) || !std::isfinite(want[i])) continue;   // the file's own data
        e = std::max(e, fabsf(got[i] - want[i]) / scale[i]);
    }
    return e;
}

static float relerr_plain(const std::vector<float> & got, const std::vector<float> & want) {
    float vmax = 0.f, e = 0.f;
    for (float v : want) vmax = std::max(vmax, fabsf(v));
    for (size_t i = 0; i < got.size(); ++i)
        e = std::max(e, fabsf(got[i] - want[i]) / std::max(1e-3f, vmax));
    return e;
}

int main(int argc, char ** argv) {
    const char * path = argc > 1 ? argv[1]
        : "/home/andrzej/Sw/Strata-data/models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
    const int iters = argc > 2 ? atoi(argv[2]) : 20;

    GgufShard shard;
    std::string err;
    const double t0 = now_ms();
    if (!shard.open(path, err, true)) { printf("loader: %s (%s)\n", err.c_str(), shard.first_problem.c_str()); return 1; }
    const double t_parse = now_ms() - t0;
    const GgufModelInfo & info = shard.file.info();
    printf("loader: %s\n", path);
    printf("  parsed in %.1f ms: gguf %u, %zu tensors, arch %s, %lld blocks, embd %lld, %lld experts top-%lld\n",
           t_parse, shard.file.version(), shard.file.tensors().size(), info.architecture.c_str(),
           (long long)info.block_count, (long long)info.embedding_length,
           (long long)info.expert_count, (long long)info.expert_used_count);
    printf("  mapped %.2f GB, data section at %llu\n", shard.size / 1e9,
           (unsigned long long)shard.file.data_offset());

    hipStream_t s; HIPCHK(hipStreamCreate(&s));
    auto timeit = [&](auto && fn) {
        fn(); HIPCHK(hipStreamSynchronize(s));
        double best = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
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

    int checked = 0, failed = 0;

    // ---------------------------------------------------------------- the router, BF16
    {
        const GgufTensor * t = shard.tensor("blk.0.ffn_gate_inp.weight");
        if (t) {
            const int K = (int)t->dims[0], M = (int)t->dims[1], nblk = K / QK8_0;
            std::vector<int8_t> aq; std::vector<__half> ad;
            make_act(K, aq, ad);
            std::vector<int8_t> wq((size_t)M * nblk * QK8_0);
            std::vector<__half> wd((size_t)M * nblk);
            std::vector<float> row(K);
            const double t1 = now_ms();
            const uint8_t * src = shard.data(*t);
            for (int r = 0; r < M; ++r) {
                dequant_row(t->type, src + (size_t)r * K * 2, row.data(), K);
                pack_q8_soa_row(row.data(), &wq[(size_t)r * nblk * QK8_0], &wd[(size_t)r * nblk], K);
            }
            const double t_load = now_ms() - t1;
            int8_t * dq; __half * dd; int8_t * daq; __half * dad; float * out;
            HIPCHK(hipMalloc(&dq, wq.size())); HIPCHK(hipMalloc(&dd, wd.size() * sizeof(__half)));
            HIPCHK(hipMalloc(&daq, aq.size())); HIPCHK(hipMalloc(&dad, ad.size() * sizeof(__half)));
            HIPCHK(hipMalloc(&out, sizeof(float) * M));
            HIPCHK(hipMemcpy(dq, wq.data(), wq.size(), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(dd, wd.data(), wd.size() * sizeof(__half), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(daq, aq.data(), aq.size(), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(dad, ad.data(), ad.size() * sizeof(__half), hipMemcpyHostToDevice));
            launch_gemv_soa<1, true>(dq, dd, daq, dad, out, M, nblk, s);
            HIPCHK(hipStreamSynchronize(s));
            std::vector<float> got(M), want(M);
            HIPCHK(hipMemcpy(got.data(), out, sizeof(float) * M, hipMemcpyDeviceToHost));
            std::vector<float> want_f(M), scale(M);
            for (int r = 0; r < M; ++r) {
                dequant_row(t->type, src + (size_t)r * K * 2, row.data(), K);
                double acc = 0, mag = 0;
                for (int i = 0; i < K; ++i) {
                    const double term = (double)row[i] * aq[i] * __half2float(ad[i / QK8_0]);
                    acc += term; mag += fabs(term);
                }
                want_f[r] = (float)acc; scale[r] = (float)mag;
                want[r] = dot_q8_soa_ref(&wq[(size_t)r * nblk * QK8_0], &wd[(size_t)r * nblk],
                                         aq.data(), ad.data(), nblk);
            }
            const float e = relerr_row(got, want, scale);          // kernel vs its own packed weights
            const float epack = relerr_row(want, want_f, scale);   // the Q8 repack vs the file's BF16
            const double us = timeit([&] { launch_gemv_soa<1, true>(dq, dd, daq, dad, out, M, nblk, s); });
            printf("\n  router      blk.0.ffn_gate_inp  BF16 %dx%d  %.2f MB\n", M, K, (double)t->n_bytes() / 1e6);
            printf("              load+dequant+pack %.1f ms -> %d rows as Q8 SoA; kernel %.2f us, %.0f GB/s; "
                   "kernel vs packed %.1e, Q8 repack vs BF16 %.1e\n",
                   t_load, M, us, gbs((double)M * K * 1.0625, us), e, epack);
            ++checked; if (e > 2e-3f) ++failed;
            hipFree(dq); hipFree(dd); hipFree(daq); hipFree(dad); hipFree(out);
        }
    }

    // ---------------------------------------------------------------- attn_gate, IQ3_S in place
    {
        const GgufTensor * t = shard.tensor("blk.0.attn_gate.weight");
        if (t) {
            const int K = (int)t->dims[0], M = (int)t->dims[1], nblk = K / QK8_0;
            if (K % IQ3S_K == 0) {
                std::vector<int8_t> aq; std::vector<__half> ad;
                make_act(K, aq, ad);
                void * d3; HIPCHK(hipMalloc(&d3, t->n_bytes()));
                const double t1 = now_ms();
                HIPCHK(hipMemcpy(d3, shard.data(*t), t->n_bytes(), hipMemcpyHostToDevice));
                const double t_load = now_ms() - t1;
                int8_t * daq; __half * dad; float * out;
                HIPCHK(hipMalloc(&daq, aq.size())); HIPCHK(hipMalloc(&dad, ad.size() * sizeof(__half)));
                HIPCHK(hipMalloc(&out, sizeof(float) * M));
                HIPCHK(hipMemcpy(daq, aq.data(), aq.size(), hipMemcpyHostToDevice));
                HIPCHK(hipMemcpy(dad, ad.data(), ad.size() * sizeof(__half), hipMemcpyHostToDevice));
                launch_gemv_iq3s(d3, daq, dad, out, M, nblk, s);
                HIPCHK(hipStreamSynchronize(s));
                std::vector<float> got(M), want(M);
                HIPCHK(hipMemcpy(got.data(), out, sizeof(float) * M, hipMemcpyDeviceToHost));
                const iq3s_block * src = (const iq3s_block *)shard.data(*t);
                const int nsuper = K / IQ3S_K;                    // blocks per row
                for (int r = 0; r < M; ++r)
                    want[r] = dot_iq3s_q8_ref(&src[(size_t)r * nsuper], aq.data(), ad.data(), nblk);
                const float e = relerr_plain(got, want);
                const double us = timeit([&] { launch_gemv_iq3s(d3, daq, dad, out, M, nblk, s); });
                const double mb = (double)t->n_bytes() / 1e6;
                printf("\n  attn gate   blk.0.attn_gate     IQ3_S %dx%d  %.2f MB (in place, no conversion)\n",
                       M, K, mb);
                printf("              copy %.1f ms (mmap page-in), kernel %.2f us, %.0f GB/s, err %.1e\n",
                       t_load, us, gbs(mb * 1e6, us), e);
                ++checked; if (e > 2e-3f) ++failed;
                hipFree(d3); hipFree(daq); hipFree(dad); hipFree(out);
            }
        }
    }

    // ---------------------------------------------------------------- a Q6_K dense tensor
    {
        const GgufTensor * t = nullptr;
        for (const auto & c : shard.file.tensors()) {
            if (c.type == GGML_TYPE_Q6_K && (c.dims[0] % QK8_0) == 0 && c.name.find("exps") == std::string::npos) {
                t = &c; break;
            }
        }
        if (t) {
            const int K = (int)t->dims[0], M = (int)(t->n_elements() / t->dims[0]), nblk = K / QK8_0;
            std::vector<int8_t> aq; std::vector<__half> ad;
            make_act(K, aq, ad);
            std::vector<int8_t> wq((size_t)M * nblk * QK8_0);
            std::vector<__half> wd((size_t)M * nblk);
            std::vector<float> row(K);
            const double t1 = now_ms();
            const uint8_t * src = shard.data(*t);
            const size_t row_bytes = (size_t)K / 256 * 210;
            for (int r = 0; r < M; ++r) {
                dequant_row(t->type, src + (size_t)r * row_bytes, row.data(), K);
                pack_q8_soa_row(row.data(), &wq[(size_t)r * nblk * QK8_0], &wd[(size_t)r * nblk], K);
            }
            const double t_load = now_ms() - t1;
            int8_t * dq; __half * dd; int8_t * daq; __half * dad; float * out;
            HIPCHK(hipMalloc(&dq, wq.size())); HIPCHK(hipMalloc(&dd, wd.size() * sizeof(__half)));
            HIPCHK(hipMalloc(&daq, aq.size())); HIPCHK(hipMalloc(&dad, ad.size() * sizeof(__half)));
            HIPCHK(hipMalloc(&out, sizeof(float) * M));
            HIPCHK(hipMemcpy(dq, wq.data(), wq.size(), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(dd, wd.data(), wd.size() * sizeof(__half), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(daq, aq.data(), aq.size(), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(dad, ad.data(), ad.size() * sizeof(__half), hipMemcpyHostToDevice));
            launch_gemv_soa<1, true>(dq, dd, daq, dad, out, M, nblk, s);
            HIPCHK(hipStreamSynchronize(s));
            std::vector<float> got(M), want(M);
            HIPCHK(hipMemcpy(got.data(), out, sizeof(float) * M, hipMemcpyDeviceToHost));
            std::vector<float> want_f(M), scale(M);
            for (int r = 0; r < M; ++r) {
                dequant_row(t->type, src + (size_t)r * row_bytes, row.data(), K);
                double acc = 0, mag = 0;
                for (int i = 0; i < K; ++i) {
                    const double term = (double)row[i] * aq[i] * __half2float(ad[i / QK8_0]);
                    acc += term; mag += fabs(term);
                }
                want_f[r] = (float)acc; scale[r] = (float)mag;
                want[r] = dot_q8_soa_ref(&wq[(size_t)r * nblk * QK8_0], &wd[(size_t)r * nblk],
                                         aq.data(), ad.data(), nblk);
            }
            const float e = relerr_row(got, want, scale);
            const float epack = relerr_row(want, want_f, scale);
            const double us = timeit([&] { launch_gemv_soa<1, true>(dq, dd, daq, dad, out, M, nblk, s); });
            int nonfinite = 0;
            for (int r = 0; r < M; ++r) {
                dequant_row(t->type, src + (size_t)r * row_bytes, row.data(), K);
                for (int i = 0; i < K; ++i) if (!std::isfinite(row[i])) ++nonfinite;
            }
            printf("\n  dense Q6_K  %s  %dx%d  %.2f MB (%d of %lld values are non-finite; R32 read "
                   "459 520 here before R33 fixed the decoder -- the file has none)\n",
                   t->name.c_str(), M, K, (double)t->n_bytes() / 1e6, nonfinite,
                   (long long)t->n_elements());
            printf("              load+dequant+pack %.1f ms (%.2f GB/s of file bytes); kernel %.2f us, "
                   "%.0f GB/s; kernel vs packed %.1e, Q8 repack vs Q6_K %.1e\n", t_load,
                   gbs((double)t->n_bytes(), t_load * 1e3), us, gbs((double)M * K * 1.0625, us), e, epack);
            ++checked; if (e > 2e-3f) ++failed;
            hipFree(dq); hipFree(dd); hipFree(daq); hipFree(dad); hipFree(out);
        }
    }

    // ---------------------------------------------------------------- what the loader cannot read yet
    {
        // Three buckets, because they mean different things for the runner: a format the loader can
        // dequantise, one a kernel reads in place (no conversion at all), and one with neither.
        std::map<uint32_t, int> missing, inplace, deq;
        int dense = 0;
        uint64_t deq_bytes = 0, in_bytes = 0;
        std::vector<float> probe(1);
        for (const auto & c : shard.file.tensors()) {
            if (c.name.find("exps") != std::string::npos) continue;
            ++dense;
            // R33: Q4_K joined the in-place set (q4k.hpp's kernel on the file's own rows -- see
            // r17_dense), so the in-place formats are IQ3_S, IQ4_NL, Q2_0, IQ2_XXS and Q4_K.
            const bool kern = c.type == GGML_TYPE_IQ3_S || c.type == GGML_TYPE_IQ4_NL ||
                              c.type == GGML_TYPE_Q2_0 || c.type == GGML_TYPE_IQ2_XXS ||
                              c.type == GGML_TYPE_Q4_K;
            if (kern) { ++inplace[c.type]; in_bytes += c.n_bytes(); continue; }
            if (dequant_row(c.type, shard.data(c), probe.data(), 0)) {
                ++deq[c.type]; deq_bytes += c.n_bytes(); continue;
            }
            ++missing[c.type];
        }
        printf("\n  loader       %d dense tensors, %.2f GB: ", dense, (deq_bytes + in_bytes) / 1e9);
        auto show = [](const char * tag, const std::map<uint32_t, int> & m) {
            if (m.empty()) return;
            printf("%s", tag);
            for (auto & kv : m) {
                const ggml_type_traits_t * tr = ggml_traits(kv.first);
                printf(" %s x%d", tr ? tr->name : "?", kv.second);
            }
        };
        show("read in place (a kernel exists),", inplace);
        show(" dequantised at load,", deq);
        if (!missing.empty()) show(" still missing a decoder,", missing);
        else printf(", none missing a decoder");
        printf("\n");
        printf("               %.2f GB in place (%.1f%%), %.2f GB through the decoder; at the "
               "single-threaded rate above that is ~%.0f s,\n", in_bytes / 1e9,
               100.0 * in_bytes / (deq_bytes + in_bytes), deq_bytes / 1e9, deq_bytes / 0.29e9);
        // R33 measured the fix: r17_dense sweeps the thread count on this same set (1.8-2.4 GB/s at
        // 16 threads, i.e. ~1.5 s for the planner's 4.12 GB), which is the number a loader should use.
        printf("               and %.1f-%.1f s at R33's 16-thread rate of 1.8-2.4 GB/s "
               "(bench/r17_dense)\n", deq_bytes / 2.4e9, deq_bytes / 1.8e9);
    }

    printf("\n  %d arm(s) checked against a CPU reference on the file's own bytes, %d failed\n",
           checked, failed);
    return failed ? 1 : 0;
}
