// r17_dense: the dense load path -- every decoder the file needs, checked against llama.cpp,
// and the path threaded until it stops getting faster.
//
// R32 left two things open for P1's loader, both named in its own findings:
//
//   * three dense formats had no decoder at all -- Q4_K x45, Q5_K x15, IQ4_XS x67, which is 127
//     of the file's 1079 dense tensors and 1.27 GB of the 4.12 GB dense set;
//   * dequantise+pack ran at 0.27-0.29 GB/s single-threaded, i.e. ~14 s for that set, and the
//     load path -- not the parse (22 ms) -- is the runner's real startup cost.
//
// This bench closes both, and it does the first one the way R32 says it must be done: against a
// second implementation, on the file's own rows, because a decoder's own error test cannot see a
// scale read as the wrong type.
//
//   ./build/r17_dense [gguf] [--rows N] [--budget GB] [--threads 1,2,4,8,16,24,32]
//                     [--abl 0|1|2] [--reps N]
//
//   --rows     real rows per format for the decoder cross-check (default 4)
//   --budget   GB of the dense set to load (default: all of it)
//   --threads  thread counts to sweep for the load path
//   --abl      0 dequantise+pack (the real path), 1 dequantise only, 2 pack only -- R8's rule:
//              ablate before optimizing, or "the load path is slow" is not a diagnosis
//   --reps     passes per thread count, best reported (default 3)
//
// Arms:
//   1. coverage      the 1079 dense tensors, in three buckets: read in place (a kernel exists),
//                    dequantised at load (a decoder exists), or missing one
//   2. decoders      Q4_K / Q5_K / Q6_K / IQ4_XS / Q8_0: loader vs llama.cpp's dequantize_row_*,
//                    and Q4_K's second implementation in include/gfx906-qwen4/q4k.hpp, on real rows
//   3. Q4_K in place the 0.30 GB of Q4_K dense tensors need no conversion at all: the R16 kernel
//                    on the file's bytes, checked against a dot over the loader's own floats
//   4. load path     the whole dense set through dequantise+pack at 1..32 threads, GB/s and the
//                    projected seconds for the planner's 4.12 GB
//
// The reference decoder is llama.cpp's ggml-quants.c, compiled into the bench by the Makefile's
// LLAMACPP block (bench/ggml_ref.c is the shim).  If that tree is absent the bench says so and
// reports the decoder arm as unchecked rather than trusting one implementation.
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
#include "gfx906-qwen4/q4k.hpp"
#include "gfx906-qwen4/loader.hpp"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static double now_ms() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(C::now().time_since_epoch()).count();
}

// llama.cpp's decoders, via bench/ggml_ref.c.  Returns 0 for a format it does not implement (the
// trivial ones: BF16/F32/F16 are bit twiddles, and R32 already ran BF16 through its kernel).
// Weak: a build without the vendored tree (no $(LLAMACPP)) links, and arm 2 then reports itself
// unchecked instead of the bench quietly becoming a one-implementation check.
extern "C" int gfx906_qwen4_ref_dequant(uint32_t type, const void * src, float * out, long long K)
    __attribute__((weak));

static const char * fmt_name(uint32_t type) {
    const ggml_type_traits_t * tr = ggml_traits(type);
    return tr ? tr->name : "?";
}

// A kernel that reads a dense tensor in place (no conversion at load).  Q4_K joined this set in
// R33: q4k.hpp's kernel was written for Mini's expert pack, and the file's 45 Q4_K tensors --
// 0.297 GB of attention projections -- are the same format at a shape it handles.
static bool has_inplace_kernel(uint32_t type) {
    switch (type) {
        case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_NL: case GGML_TYPE_Q2_0:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_Q4_K:
            return true;
        default:
            return false;
    }
}

int main(int argc, char ** argv) {
    const char * path = "/home/andrzej/Sw/Strata-data/models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
    int rows = 4;
    int ablate = 0;                      // 0 both, 1 dequantise only, 2 pack only
    int reps = 3;                        // a single pass is not a measurement (the boost clock moves)
    double budget_gb = 1e9;              // the whole dense set by default
    std::vector<int> thread_sweep = {1, 2, 4, 8, 16, 32};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("--", 0) != 0) { path = argv[i]; continue; }
        if (a == "--rows" && i + 1 < argc) rows = atoi(argv[++i]);
        else if (a == "--abl" && i + 1 < argc) ablate = atoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = atoi(argv[++i]);
        else if (a == "--budget" && i + 1 < argc) budget_gb = atof(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) {
            thread_sweep.clear();
            for (char * tok = strtok(argv[++i], ","); tok; tok = strtok(nullptr, ","))
                thread_sweep.push_back(atoi(tok));
        }
    }

    GgufShard shard;
    std::string err;
    const double t0 = now_ms();
    if (!shard.open(path, err, true)) {
        printf("loader: %s (%s)\n", err.c_str(), shard.first_problem.c_str());
        return 1;
    }
    const double t_parse = now_ms() - t0;
    const GgufModelInfo & info = shard.file.info();
    printf("r17_dense: %s\n", path);
    printf("  parsed in %.1f ms: gguf %u, %zu tensors, arch %s, %lld blocks, embd %lld, %lld experts top-%lld\n",
           t_parse, shard.file.version(), shard.file.tensors().size(), info.architecture.c_str(),
           (long long)info.block_count, (long long)info.embedding_length,
           (long long)info.expert_count, (long long)info.expert_used_count);

    // ---------------------------------------------------------------- 1. coverage
    // Same three buckets as R32, with the decoders R32 was missing.
    std::map<uint32_t, int> inplace_n, deq_n, missing_n;
    std::map<uint32_t, uint64_t> inplace_b, deq_b, missing_b;
    int dense = 0;
    std::vector<const GgufTensor *> deq_tensors;
    for (const auto & c : shard.file.tensors()) {
        if (c.name.find("exps") != std::string::npos) continue;      // the expert tier, priced in R26
        ++dense;
        std::vector<float> probe(1);
        if (has_inplace_kernel(c.type)) {
            ++inplace_n[c.type]; inplace_b[c.type] += c.n_bytes();
        } else if (dequant_row(c.type, shard.data(c), probe.data(), 0)) {
            ++deq_n[c.type]; deq_b[c.type] += c.n_bytes();
            deq_tensors.push_back(&c);
        } else {
            ++missing_n[c.type]; missing_b[c.type] += c.n_bytes();
        }
    }
    uint64_t tot_in = 0, tot_deq = 0, tot_miss = 0;
    for (auto & kv : inplace_b) tot_in += kv.second;
    for (auto & kv : deq_b) tot_deq += kv.second;
    for (auto & kv : missing_b) tot_miss += kv.second;
    printf("\n1. coverage   %d dense tensors, %.2f GB\n", dense, (tot_in + tot_deq + tot_miss) / 1e9);
    auto bucket = [](const char * tag, const std::map<uint32_t, int> & n,
                     const std::map<uint32_t, uint64_t> & b, uint64_t tot) {
        printf("   %-34s", tag);
        if (n.empty()) { printf("--"); }
        for (auto & kv : n) printf("  %s x%d (%.3f GB)", fmt_name(kv.first), kv.second, b.at(kv.first) / 1e9);
        printf("   = %.3f GB\n", tot / 1e9);
    };
    bucket("read in place (kernel exists)", inplace_n, inplace_b, tot_in);
    bucket("dequantised at load (decoder)", deq_n, deq_b, tot_deq);
    bucket("still missing (decoder)", missing_n, missing_b, tot_miss);
    const int cov_fail = missing_n.empty() ? 0 : 1;
    int checked = 0, failed = 0;
    printf("   %.1f%% of the dense bytes need no conversion at all\n", 100.0 * tot_in / (tot_in + tot_deq + tot_miss));

    // ---------------------------------------------------------------- 2. the decoders
    // Per format: the biggest dense tensor of that type, `rows` real rows spread across it, loader
    // vs llama.cpp and (Q4_K) vs q4k.hpp's host twin as well.
    printf("\n2. decoders   loader vs llama.cpp's dequantize_row_*, on the file's own rows\n");
    int ref_checked = 0;
    if (!gfx906_qwen4_ref_dequant) {
        printf("   no reference: build/ggml_quants.o is missing (set LLAMACPP in the Makefile)\n");
    }
    for (uint32_t type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ1_M, GGML_TYPE_Q8_0}) {
        // the biggest tensor of the type, dense first -- IQ1_M only ever ships in the expert packs
        // (blk.1's gate|up on the current file, R73), and the decoder is the same function for both
        const GgufTensor * t = nullptr;
        for (const auto & c : shard.file.tensors()) {
            if (c.type != type || c.name.find("exps") != std::string::npos) continue;
            if (!t || c.n_bytes() > t->n_bytes()) t = &c;
        }
        for (const auto & c : shard.file.tensors()) {
            if (t || c.type != type) continue;
            if (!t || c.n_bytes() > t->n_bytes()) t = &c;
        }
        if (!t) { printf("   %-8s no tensor of this type in this shard\n", fmt_name(type)); continue; }
        if (!gfx906_qwen4_ref_dequant) continue;
        const int K = (int)t->dims[0];
        const int M = (int)(t->n_elements() / t->dims[0]);
        const size_t row_bytes = (size_t)t->n_bytes() / (size_t)M;
        const uint8_t * src = shard.data(*t);
        std::vector<float> got((size_t)K), ref((size_t)K), twin((size_t)K);
        double worst_lc = 0, worst_rel = 0, worst_twin = 0;
        int ref_ok = 1;
        for (int i = 0; i < rows; ++i) {
            const int r = (int)((long long)i * M / rows);
            const uint8_t * row = src + (size_t)r * row_bytes;
            const bool ok = dequant_row(type, row, got.data(), K);
            if (!ok) { ref_ok = 0; break; }
            if (!gfx906_qwen4_ref_dequant(type, row, ref.data(), K)) { ref_ok = 0; break; }
            float mag = 0, e = 0;
            for (int j = 0; j < K; ++j) {
                mag += fabsf(ref[j]);
                e = std::max(e, fabsf(got[j] - ref[j]));
            }
            worst_lc = std::max(worst_lc, (double)e);
            worst_rel = std::max(worst_rel, mag > 0 ? (double)e / (mag / K) : 0.0);
            if (type == GGML_TYPE_Q4_K) {   // the second in-repo implementation, byte layout and all
                dequantize_row_q4k((const q4k_block *)row, twin.data(), K);
                float et = 0;
                for (int j = 0; j < K; ++j) et = std::max(et, fabsf(twin[j] - ref[j]));
                worst_twin = std::max(worst_twin, (double)et);
            }
        }
        if (!ref_ok) { printf("   %-8s %s: no reference / no decoder\n", fmt_name(type), t->name.c_str()); continue; }
        // An exact decoder should be bit-identical: same order of operations, same fp16 scale.  The
        // tolerance is 0 for that reason -- "close" here means a wrong scale power or a sign, which
        // is exactly what R32's Q6_K bug looked like (inf and 0.000 in the same row).
        printf("   %-8s %-28s %5dx%-6d %6.2f MB  rows %d: loader-vs-llama.cpp %.3g "
               "(rel to the row's mean |v| %.3g)", fmt_name(type), t->name.c_str(), M, K,
               (double)t->n_bytes() / 1e6, rows, worst_lc, worst_rel);
        if (type == GGML_TYPE_Q4_K) printf(", q4k.hpp-vs-llama.cpp %.3g", worst_twin);
        printf("%s\n", (worst_lc == 0.0 && worst_twin == 0.0) ? "   [exact]" : "   [CHECK]");
        ++ref_checked;
        if (worst_lc != 0.0 || worst_twin != 0.0) ++failed;
    }

    // ---------------------------------------------------------------- 3. Q4_K read in place
    hipStream_t s; HIPCHK(hipStreamCreate(&s));
    auto timeit = [&](auto && fn, int iters) {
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

    printf("\n3. in place   Q4_K through include/gfx906-qwen4/q4k.hpp's kernel, on the file's bytes\n");
    {
        const GgufTensor * t = nullptr;
        for (const auto & c : shard.file.tensors()) {
            if (c.type != GGML_TYPE_Q4_K || c.name.find("exps") != std::string::npos) continue;
            const int K = (int)c.dims[0];
            if (K % 256 || K / QK8_0 > 3 * WAVE) continue;          // the kernel's own limits
            if (!t || c.n_bytes() > t->n_bytes()) t = &c;
        }
        if (t) {
            const int K = (int)t->dims[0], M = (int)(t->n_elements() / t->dims[0]), nblk = K / QK8_0;
            std::vector<float> act((size_t)K);
            for (int i = 0; i < K; ++i) act[(size_t)i] = 0.5f * cosf((float)(i * 7 % 4001) * 0.001f);
            std::vector<int8_t> aq((size_t)nblk * QK8_0);
            std::vector<__half> ad((size_t)nblk);
            pack_q8_soa_row(act.data(), aq.data(), ad.data(), K);
            void * dW; int8_t * dA; __half * dD; float * out;
            HIPCHK(hipMalloc(&dW, t->n_bytes()));
            HIPCHK(hipMalloc(&dA, aq.size())); HIPCHK(hipMalloc(&dD, ad.size() * sizeof(__half)));
            HIPCHK(hipMalloc(&out, sizeof(float) * M));
            const double tcopy = now_ms();
            HIPCHK(hipMemcpy(dW, shard.data(*t), t->n_bytes(), hipMemcpyHostToDevice));
            const double copy_ms = now_ms() - tcopy;
            HIPCHK(hipMemcpy(dA, aq.data(), aq.size(), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(dD, ad.data(), ad.size() * sizeof(__half), hipMemcpyHostToDevice));
            launch_gemv_q4k(dW, dA, dD, out, M, nblk, s);
            HIPCHK(hipStreamSynchronize(s));
            std::vector<float> got((size_t)M);
            HIPCHK(hipMemcpy(got.data(), out, sizeof(float) * M, hipMemcpyDeviceToHost));
            // reference: the loader's own decode of the row (checked in arm 2) dotted with the
            // activation, per value -- so the kernel's answer is not compared against itself.
            const uint8_t * src = shard.data(*t);
            const size_t row_bytes = (size_t)t->n_bytes() / (size_t)M;
            std::vector<float> row((size_t)K);
            float e = 0, e_scale = 0;
            for (int r = 0; r < M; ++r) {
                dequant_row(t->type, src + (size_t)r * row_bytes, row.data(), K);
                double acc = 0, mag = 0;
                for (int i = 0; i < K; ++i) {
                    const double term = (double)row[(size_t)i] * aq[(size_t)i] * __half2float(ad[(size_t)(i / QK8_0)]);
                    acc += term; mag += fabs(term);
                }
                e = std::max(e, (float)(fabs(got[(size_t)r] - acc) / std::max(1e-6, mag)));
                e_scale = std::max(e_scale, mag > 0 ? (float)(mag / K) : 0.f);
            }
            const double us = timeit([&] { launch_gemv_q4k(dW, dA, dD, out, M, nblk, s); }, 20);
            printf("   %-28s %5dx%-6d %6.2f MB  copy %.1f ms, kernel %.2f us, %.0f GB/s, "
                   "err %.1e of the row's term sum\n", t->name.c_str(), M, K,
                   (double)t->n_bytes() / 1e6, copy_ms, us, (double)t->n_bytes() / (1000.0 * us), e);
            ++checked; if (e > 2e-3f) ++failed;
            hipFree(dW); hipFree(dA); hipFree(dD); hipFree(out);
        } else {
            printf("   no Q4_K dense tensor at a shape the kernel takes\n");
        }
    }

    // ---------------------------------------------------------------- 4. the load path, threaded
    // The whole dense set that needs a decoder, at each thread count: this is the number that
    // decides whether the runner's startup is 14 s or 2 s, and the box's 31 GB/s of RAM across four
    // dies is the ceiling to compare against.
    printf("\n4. load path  dequantise+pack the dense set (%zu of the tensors, %.2f GB)%s\n",
           deq_tensors.size(), (double)tot_deq / 1e9,
           ablate == 1 ? "  [ABLATION: dequantise only]" : ablate == 2 ? "  [ABLATION: pack only]" : "");
    {
        // Sized for the whole set once, reused by every thread count; the budget only limits which
        // tensors are included, so the comparison between thread counts stays on the same bytes.
        std::vector<GgufTensor> use;
        uint64_t src_bytes = 0, packed_bytes = 0;
        std::map<uint32_t, std::pair<int, uint64_t>> skip_shape;   // cannot be a Q8 SoA row
        for (const GgufTensor * t : deq_tensors) {
            if (src_bytes + t->n_bytes() > (uint64_t)(budget_gb * 1e9)) continue;
            const int K = (int)t->dims[0];
            if (K % QK8_0) {                                    // a row must be whole Q8 blocks
                auto & sk = skip_shape[t->type];
                ++sk.first; sk.second += t->n_bytes();
                continue;
            }
            const uint64_t M = t->n_elements() / t->dims[0];
            src_bytes += t->n_bytes();
            packed_bytes += M * (uint64_t)(K / QK8_0) * (QK8_0 + 2);
            use.push_back(*t);
        }
        printf("   %zu tensors, %.2f GB in, %.2f GB out as Q8 SoA (1.0625 B/value)\n", use.size(),
               (double)src_bytes / 1e9, (double)packed_bytes / 1e9);
        for (auto & kv : skip_shape)   // K not a multiple of 32: norm/conv weights, handled by hand
            printf("   not repackable: %s x%d (%.3f GB) -- K is not a whole Q8 block\n",
                   fmt_name(kv.first), kv.second.first, kv.second.second / 1e9);
        {
            int wide = 0; uint64_t wide_b = 0;
            for (const GgufTensor & t : use) {
                if (t.dims[0] / QK8_0 > 2 * WAVE) { ++wide; wide_b += t.n_bytes(); }
            }
            if (wide) printf("   note: %d of them (%.3f GB, K 10240) pack fine but are wider than "
                             "`launch_gemv_soa`'s nblk <= %d -- the runner needs a wider launcher "
                             "for those rows\n", wide, (double)wide_b / 1e9, 2 * WAVE);
        }
        // Warm the pages before the sweep: the first thread count would otherwise pay for faulting
        // the file in from the SSD and every later one would read the page cache, which reads as
        // super-linear scaling that is really just I/O.  One pass over the same bytes, once.
        {
            const double tw = now_ms();
            uint64_t sum = 0;
            for (const GgufTensor & t : use) {
                const uint8_t * p = shard.data(t);
                const size_t n = (size_t)t.n_bytes();
                for (size_t i = 0; i < n; i += 4096) sum += p[i];
            }
            printf("   page-in %.2f GB in %.1f ms (%.2f GB/s of SSD; not part of a load that reads "
                   "a warm file)\n", (double)src_bytes / 1e9, now_ms() - tw,
                   (double)src_bytes / (1e9 * (now_ms() - tw) / 1e3));
            if (!sum) printf("   (warm-up read nothing)\n");
        }
        int8_t * wq = (int8_t *)malloc(packed_bytes);
        __half * wd = (__half *)malloc(packed_bytes / (QK8_0 + 2) * 2);
        if (!wq || !wd) { printf("   cannot allocate %.2f GB of host scratch\n", (double)packed_bytes / 1e9); return 1; }
        printf("   %-7s %-9s %-9s %-8s %-11s %s\n", "threads", "src GB", "secs", "src GB/s", "GB/s/thread",
               "-> whole dense set");
        double best_rate = 0; int best_threads = 0;
        for (int th : thread_sweep) {
            double secs = 1e30;
            for (int rep = 0; rep < reps; ++rep) {
                uint64_t off_q = 0, off_d = 0;
                const double t1 = now_ms();
                for (const GgufTensor & t : use) {
                    const int nblk = (int)t.dims[0] / QK8_0;
                    const uint64_t M = t.n_elements() / t.dims[0];
                    load_tensor_q8soa(t, shard.data(t), th, wq + off_q, wd + off_d, ablate);
                    off_q += M * (uint64_t)nblk * QK8_0;
                    off_d += M * (uint64_t)nblk;
                }
                secs = std::min(secs, (now_ms() - t1) / 1e3);
            }
            const double rate = (double)src_bytes / (1e9 * secs);
            if (rate > best_rate) { best_rate = rate; best_threads = th; }
            printf("   %-7d %-9.2f %-9.2f %-8.2f %-11.3f %.1f s\n", th, (double)src_bytes / 1e9, secs,
                   rate, rate / th, (tot_deq / 1e9) / rate + (tot_in / 1e9) / 13.0);
        }
        // The load path's share of startup, with the in-place bytes at a measured copy rate
        // (R32/R15: 13-14 GB/s host->device on this box).
        printf("   best %.2f GB/s at %d threads -> the planner's 4.12 GB dense set loads in %.1f s "
               "(%.1f s of it decoding, %.1f s copying the in-place %.2f GB)\n",
               best_rate, best_threads, (tot_deq / 1e9) / best_rate + (tot_in / 1e9) / 13.0,
               (tot_deq / 1e9) / best_rate, (tot_in / 1e9) / 13.0, (double)tot_in / 1e9);
        free(wq); free(wd);
    }

    printf("\n   %d decoder(s) checked against a second implementation, %d failed; %d format(s) still "
           "without a decoder\n", ref_checked, failed, (int)missing_n.size());
    hipStreamDestroy(s);
    return (failed || cov_fail) ? 1 : 0;
}
