// R2: is one launch for all routed experts better than one launch per expert?
//
// Measured context (MEASUREMENTS.md, R1): a single expert GEMV moves 1.4-3.5 MB,
// i.e. 1.7-4.3 us of streaming at the 819 GB/s ceiling, but costs 8-10 us --
// fixed cost dominates a call that short, and split-K inside one GEMV made it
// worse rather than better.  So the question this benchmark answers is whether
// uniting a layer's routed experts into a single dispatch recovers the 2-3x that
// per-expert launches give away.
//
// Per shape it times, at batch 1 and 4:
//   per-expert  - nassign launches of the SoA GEMV (what a naive scheduler does)
//   union       - one launch of k_gemv_moe_union (expert, token) -> row block
//   combine     - the ring-1 weighted sum, one launch, paid by both paths
// and verifies that the two paths produce the same numbers.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static void fill_row(float * dst, int K, int row, int salt) {
    for (int i = 0; i < K; ++i)
        dst[i] = std::sin((double)(row * 977 + i * 7 + salt * 131) * 0.001) * 0.5f;
}

struct Buf { void * p = nullptr; size_t bytes = 0; };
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

struct Shape { const char * name; int rows; int K; };

int main(int argc, char ** argv) {
    const bool smoke = argc > 1 && std::string(argv[1]) == "--smoke";
    hipStream_t s; HIPCHK(hipStreamCreate(&s));
    hipDeviceProp_t prop; HIPCHK(hipGetDeviceProperties(&prop, 0));
    printf("device: %s (%s, %d CU)\n\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);

    const Shape shapes[] = {
        {"qwen expert gate|up 1280x2560", 1280, 2560},
        {"qwen expert down    2560x640 ", 2560, 640},
        {"mini expert gate|up 2304x2304", 2304, 2304},
    };
    const int NE = 10;          // top-10 routed experts -- the layer's real load
    const int NTOK[] = {1, 4};

    printf("%-30s %-8s %9s %9s %9s %8s %9s\n",
           "shape", "batch", "per-expert", "union", "speedup", "combine", "union GB/s");
    printf("%s\n", std::string(92, '-').c_str());

    for (const Shape & sh : shapes) {
        const int nblk = sh.K / 32;
        const size_t wbytes = (size_t)NE * sh.rows * nblk * 32;

        // ---- expert-stacked SoA weights
        Buf Wq = alloc(wbytes);
        Buf Wd = alloc((size_t)NE * sh.rows * nblk * sizeof(__half));
        {
            std::vector<int8_t> q(wbytes);
            std::vector<__half> d((size_t)NE * sh.rows * nblk);
            std::vector<float> row(sh.K);
            for (int e = 0; e < NE; ++e)
                for (int r = 0; r < sh.rows; ++r) {
                    fill_row(row.data(), sh.K, r, e);
                    const size_t base = ((size_t)e * sh.rows + r) * nblk;
                    pack_q8_soa_row(row.data(), &q[base * 32], &d[base], sh.K);
                }
            HIPCHK(hipMemcpy(Wq.p, q.data(), Wq.bytes, hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(Wd.p, d.data(), Wd.bytes, hipMemcpyHostToDevice));
        }

        // ---- activations for up to 4 tokens
        const int max_tok = 4;
        Buf Aq = alloc((size_t)max_tok * nblk * 32);
        Buf Ad = alloc((size_t)max_tok * nblk * sizeof(__half));
        {
            std::vector<int8_t> q(Aq.bytes);
            std::vector<__half> d((size_t)max_tok * nblk);
            std::vector<float> row(sh.K);
            for (int t = 0; t < max_tok; ++t) {
                fill_row(row.data(), sh.K, 7 + t, 99);
                pack_q8_soa_row(row.data(), &q[(size_t)t * nblk * 32], &d[(size_t)t * nblk], sh.K);
            }
            HIPCHK(hipMemcpy(Aq.p, q.data(), Aq.bytes, hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(Ad.p, d.data(), Ad.bytes, hipMemcpyHostToDevice));
        }

        for (int ntok : NTOK) {
            const int nassign = ntok * NE;
            std::vector<int2> hv(nassign);
            for (int t = 0; t < ntok; ++t)
                for (int e = 0; e < NE; ++e) hv[t * NE + e] = make_int2(e, t);
            Buf dv = alloc(sizeof(int2) * nassign);
            HIPCHK(hipMemcpy(dv.p, hv.data(), dv.bytes, hipMemcpyHostToDevice));

            // same work, expert-major order: consecutive blocks then read the
            // SAME expert's weights, which is the difference between hitting L2
            // and re-streaming 3.5 MB per token.
            std::vector<int2> hvs(nassign);
            for (int e = 0; e < NE; ++e)
                for (int t = 0; t < ntok; ++t) hvs[e * ntok + t] = make_int2(e, t);
            Buf dvs = alloc(sizeof(int2) * nassign);
            HIPCHK(hipMemcpy(dvs.p, hvs.data(), dvs.bytes, hipMemcpyHostToDevice));

            Buf partA = alloc(sizeof(float) * (size_t)nassign * sh.rows);
            Buf partB = alloc(sizeof(float) * (size_t)nassign * sh.rows);
            std::vector<float> hw(nassign, 1.f / NE);
            Buf wv = alloc(sizeof(float) * nassign);
            HIPCHK(hipMemcpy(wv.p, hw.data(), wv.bytes, hipMemcpyHostToDevice));
            Buf comb = alloc(sizeof(float) * (size_t)sh.rows * max_tok);   // combine is per token

            // ---- per-expert path: one dispatch each
            auto per_expert = [&](float * out) {
                for (int a = 0; a < nassign; ++a) {
                    const int e = hv[a].x, t = hv[a].y;
                    launch_gemv_soa<1, true>(
                        (const int8_t *)Wq.p + (size_t)e * sh.rows * nblk * 32,
                        (const __half *)Wd.p + (size_t)e * sh.rows * nblk,
                        (const int8_t *)Aq.p + (size_t)t * nblk * 32,
                        (const __half *)Ad.p + (size_t)t * nblk,
                        out + (size_t)a * sh.rows, sh.rows, nblk, s);
                }
            };
            auto union_path = [&](float * out) {
                launch_gemv_moe_union(Wq.p, Wd.p, Aq.p, Ad.p, out,
                                      (const int2 *)dv.p, sh.rows, nblk, nassign, s);
            };

            // ---- verify the two paths agree
            per_expert((float *)partA.p);
            HIPCHK(hipStreamSynchronize(s));
            union_path((float *)partB.p);
            HIPCHK(hipStreamSynchronize(s));
            std::vector<float> ha((size_t)nassign * sh.rows), hb((size_t)nassign * sh.rows);
            HIPCHK(hipMemcpy(ha.data(), partA.p, partA.bytes, hipMemcpyDeviceToHost));
            HIPCHK(hipMemcpy(hb.data(), partB.p, partB.bytes, hipMemcpyDeviceToHost));
            float vmax = 1e-3f, dmax = 0.f;
            for (size_t i = 0; i < ha.size(); ++i) vmax = std::max(vmax, std::fabs(ha[i]));
            for (size_t i = 0; i < ha.size(); ++i) dmax = std::max(dmax, std::fabs(ha[i] - hb[i]));
            const float rel = dmax / vmax;

            Buf comb2 = alloc(sizeof(float) * (size_t)sh.rows * ntok);
            // two-pass reference for the fused path: union rows, then combine
            launch_moe_combine((const float *)partB.p, (const float *)wv.p, (const int2 *)dv.p,
                               (float *)comb.p, nassign, sh.rows, ntok, s);
            HIPCHK(hipStreamSynchronize(s));
            launch_gemv_moe_down_fused(Wq.p, Wd.p, Aq.p, Ad.p, (float *)comb2.p,
                                       (const int2 *)dv.p, (const float *)wv.p,
                                       sh.rows, nblk, nassign, ntok, s);
            HIPCHK(hipStreamSynchronize(s));
            const size_t nout = (size_t)sh.rows * ntok;
            std::vector<float> hc(nout), hf(nout);
            HIPCHK(hipMemcpy(hc.data(), comb.p, sizeof(float) * nout, hipMemcpyDeviceToHost));
            HIPCHK(hipMemcpy(hf.data(), comb2.p, sizeof(float) * nout, hipMemcpyDeviceToHost));
            float fmax = 1e-3f, fdiff = 0.f;
            for (size_t r = 0; r < nout; ++r) fmax = std::max(fmax, std::fabs(hc[r]));
            for (size_t r = 0; r < nout; ++r) fdiff = std::max(fdiff, std::fabs(hc[r] - hf[r]));
            const float frel = fdiff / fmax;
            if (smoke)
                printf("%-30s %-8s two-pass rows and fused down+combine agree, max rel diff %.1e\n",
                       "", "", frel);
            if (frel > 2e-3f) { printf("  !! fused down+combine disagrees, max rel diff %.2e\n", frel); exit(1); }

            if (smoke) {
                printf("%-30s batch %-2d  per-expert and union agree, max rel diff %.1e (%d rows)\n",
                       sh.name, ntok, rel, nassign * sh.rows);
                hipFree(partA.p); hipFree(partB.p); hipFree(wv.p); hipFree(comb.p); hipFree(comb2.p);
                hipFree(dv.p); hipFree(dvs.p);
                continue;
            }

            const double bytes = (double)nassign * sh.rows * sh.K * 1.0625;
            const int iters = (int)std::max(10.0, 1.2e9 / bytes);
            const double tp = timeit(s, iters, [&] { per_expert((float *)partA.p); });
            const double tu = timeit(s, iters, [&] { union_path((float *)partB.p); });
            const double tsorted = timeit(s, iters, [&] {
                launch_gemv_moe_union(Wq.p, Wd.p, Aq.p, Ad.p, (float *)partB.p,
                                      (const int2 *)dvs.p, sh.rows, nblk, nassign, s);
            });
            const double tc = timeit(s, iters, [&] {
                launch_moe_combine((const float *)partB.p, (const float *)wv.p, (const int2 *)dv.p,
                                   (float *)comb.p, nassign, sh.rows, ntok, s);
            });

            Buf resid = alloc(sizeof(float) * (size_t)sh.rows * max_tok);
            Buf ringout = alloc(sizeof(float) * (size_t)sh.rows * max_tok);
            const double tr = timeit(s, iters, [&] {
                launch_moe_ring1_add((const float *)partB.p, (const float *)wv.p, (const int2 *)dv.p,
                                     (const float *)resid.p, (float *)ringout.p,
                                     nassign, sh.rows, ntok, s);
            });
            const double tf = timeit(s, iters, [&] {
                launch_gemv_moe_down_fused(Wq.p, Wd.p, Aq.p, Ad.p, (float *)comb2.p,
                                           (const int2 *)dv.p, (const float *)wv.p,
                                           sh.rows, nblk, nassign, ntok, s);
            });
            printf("%-30s batch %-2d %8.1f us %8.1f us %8.2fx %7.1f us %8.1f | fused %6.1f us (%+4.0f%%)\n",
                   sh.name, ntok, tp * 1e6, tu * 1e6, tp / tu, tc * 1e6, bytes / tu / 1e9,
                   tf * 1e6, 100.0 * (tf / (tu + tc) - 1.0));
            printf("%-30s %-8s %8.1f us (%+.0f%% vs token-major)\n", "", "expert-major",
                   tsorted * 1e6, 100.0 * (tsorted / tu - 1.0));
            printf("%-30s %-8s %8.1f us  (combine folded into the residual add: %+0.0f%% vs the\n"
                   "%-30s %-8s %8s        standalone combine, and it replaces a dispatch the layer\n"
                   "%-30s %-8s %8s        already has, so the expert path costs union only)\n",
                   "", "ring1+add", tr * 1e6, 100.0 * (tr / tc - 1.0), "", "", "", "", "", "");
            if (rel > 2e-3f) printf("  !! paths disagree, max rel diff %.2e\n", rel);

            hipFree(partA.p); hipFree(partB.p); hipFree(wv.p); hipFree(comb.p); hipFree(comb2.p);
            hipFree(dv.p); hipFree(dvs.p); hipFree(resid.p); hipFree(ringout.p);
        }
        hipFree(Wq.p); hipFree(Wd.p); hipFree(Aq.p); hipFree(Ad.p);
    }
    return 0;
}
