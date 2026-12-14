// r30_levers: the token's *tail* -- what the ~1000 small launches a step actually cost, and what two
// streams would buy on the dense GEMVs (R106).
//
// R105's profile of a 15.26 ms step says 1980 launches, of which ~1000 are kernels doing 256-2048 floats
// of work: 283 packs (0.98 ms), 84 `hc_norm` (0.65), 125 staging copies (0.78), 80 `hc_post` (0.29), 80
// `moe_swiglu` (0.32), 40 `router_topk` (0.48), 40 `moe_setup` (0.37).  Each is a few microseconds, and
// the question this bench answers is *which kind* of few microseconds: a fixed launch cost (nothing to
// be done but fuse launches), or a launch that cannot fill 60 CUs (nothing to be done but give the GPU
// more than one kernel at a time).  The difference decides the fix, so it is measured two ways:
//
//   one stream, N launches   ->  N x one_launch        (nothing overlaps; cost is per launch)
//   N streams, one each      ->  the parallel floor    (all N run at once: the fusion ceiling)
//
// A kernel whose 4-stream time is ~1x its one-launch time is *occupancy*-limited: fusing four of them
// into one launch that spans the same work is worth 4x, and so is anything else that keeps 60 CUs busy.
// A kernel whose 4-stream time is ~4x is limited by something else -- bytes, or a serial dependency.
//
// Part B does the same for the dense GEMVs, on pairs of *different* shapes from the file, because the
// engine's problem is not batching two tokens (R105 did that) but that a launch of 260x8192 leaves the
// card idle while the next one (2048x2048) waits its turn.  Part C is the same question for the
// hyper-connection kernels, which is where the mixer's four launches a block come from.
//
//   ./build/r30_levers [--passes N]
//
// Every arm is a timing only: this bench answers "how fast", and the arithmetic it runs is the same
// kernel the runner runs, on garbage data.  It changes no code path the engine uses.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <functional>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"      // WAVE, and the GEMV launchers
#include "gfx906-qwen4/quant.hpp"        // needs WAVE from the above
#include "gfx906-qwen4/hc.hpp"
#include "kernels/layer.hip"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static void * dalloc_bytes(size_t n) {
    void * p = nullptr;
    HIPCHK(hipMalloc(&p, n));
    return p;
}
static float frand() { return (float)((rand() % 2001) - 1000) / 1000.f; }

// median of three, in ms, for `body` issued `n` times on the given streams (one launch a stream)
static double time_ms(const std::vector<hipStream_t> & ss, int n, int passes,
                      const std::function<void(int, hipStream_t)> & body) {
    double best = 1e9;
    for (int rep = 0; rep < 3; ++rep) {
        for (hipStream_t s : ss) HIPCHK(hipStreamSynchronize(s));
        hipEvent_t e0, e1;
        HIPCHK(hipEventCreate(&e0));
        HIPCHK(hipEventCreate(&e1));
        HIPCHK(hipEventRecord(e0, ss[0]));
        for (int p = 0; p < passes; ++p)
            for (int i = 0; i < n; ++i) body(i, ss[(size_t)i % ss.size()]);
        HIPCHK(hipEventRecord(e1, ss[0]));
        for (hipStream_t s : ss) HIPCHK(hipStreamSynchronize(s));
        HIPCHK(hipEventSynchronize(e1));
        float ms = 0.f;
        HIPCHK(hipEventElapsedTime(&ms, e0, e1));
        HIPCHK(hipGetLastError());
        best = std::min(best, (double)ms / passes);
        HIPCHK(hipEventDestroy(e0));
        HIPCHK(hipEventDestroy(e1));
    }
    return best;
}

int main(int argc, char ** argv) {
    int passes = 200;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--passes" && i + 1 < argc) passes = atoi(argv[++i]);
        else { printf("usage: %s [--passes N]\n", argv[0]); return 2; }
    }
    std::vector<hipStream_t> one(1, nullptr), four(4, nullptr);
    HIPCHK(hipStreamCreate(&one[0]));
    for (auto & s : four) HIPCHK(hipStreamCreate(&s));

    printf("r30_levers: the small kernels of a step, one launch vs four streams (R106)\n");
    printf("            'one x4' is 4 launches on one stream, '4 streams' is the same work 4 at a time;\n");
    printf("            the ratio one x4 / 4 streams is what fusing them could be worth\n\n");

    // ------------------------------------------------ A. the small kernels, at the engine's sizes
    const int DIM = 8192, NEMBD = 2048;
    float * x = (float *)dalloc_bytes(sizeof(float) * DIM);
    float * y = (float *)dalloc_bytes(sizeof(float) * DIM);
    float * z = (float *)dalloc_bytes(sizeof(float) * DIM);
    float * w = (float *)dalloc_bytes(sizeof(float) * NEMBD);
    int8_t * aq = (int8_t *)dalloc_bytes((size_t)4 * 256 * QK8_0);
    __half * ad = (__half *)dalloc_bytes(sizeof(__half) * (size_t)4 * 256);
    {
        std::vector<float> h((size_t)DIM);
        for (auto & v : h) v = frand();
        HIPCHK(hipMemcpy(x, h.data(), sizeof(float) * h.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(y, h.data(), sizeof(float) * h.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(z, h.data(), sizeof(float) * h.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(w, h.data(), sizeof(float) * NEMBD, hipMemcpyHostToDevice));
    }
    printf("%-26s %9s %9s %9s  %s\n", "kernel (per call)", "1 launch", "one x4", "4 streams", "one x4 / 4 streams");
    auto row = [&](const char * name, const std::function<void(int, hipStream_t)> & body, int n) {
        const double t1 = time_ms(one, 1, passes, [&](int, hipStream_t s) { body(0, s); });
        const double t4 = time_ms(one, n, passes, [&](int i, hipStream_t s) { body(i, s); });
        const double tp = time_ms(four, n, passes, [&](int i, hipStream_t s) { body(i, s); });
        printf("%-26s %8.2fus %8.2fus %8.2fus  %8.2fx\n", name, 1e3 * t1, 1e3 * t4, 1e3 * tp, t4 / tp);
        return t1;
    };
    // the pack, at the three sizes the engine packs (K = nblk * 32): 256 (loh), 2048 (mixed), 8192 (xn)
    row("pack K=256  (loh)", [&](int i, hipStream_t s) {
        launch_quant_q8(x, aq + (size_t)i * 8 * QK8_0, ad + (size_t)i * 8, 8, 1, s);
    }, 4);
    row("pack K=2048 (mixed)", [&](int i, hipStream_t s) {
        launch_quant_q8(x, aq + (size_t)i * 64 * QK8_0, ad + (size_t)i * 64, 64, 1, s);
    }, 4);
    row("pack K=8192 (xn)", [&](int i, hipStream_t s) {
        launch_quant_q8(x, aq + (size_t)i * 256 * QK8_0, ad + (size_t)i * 256, 256, 1, s);
    }, 4);
    row("pack K=2048 x4 (one launch)", [&](int, hipStream_t s) {
        launch_quant_q8(x, aq, ad, 64, 4, s);          // R105's ntok arm: 4 rows, one launch
    }, 1);
    row("hc_norm 2048", [&](int i, hipStream_t s) { launch_hc_norm(x, w, y + i, NEMBD, s); }, 4);
    row("hc_post 2048", [&](int i, hipStream_t s) { launch_hc_post(y, x, w, z + i, NEMBD, s); }, 4);
    row("hc_tail 256", [&](int i, hipStream_t s) { launch_hc_tail(x, y, z + i, 256, 4, s); }, 4);

    // ------------------------------------------------ B. the dense GEMVs, two streams, real pairs
    printf("\n--- dense GEMVs: the engine's shapes, one at a time vs two streams ---\n");
    struct Shape { const char * name; int M, K; };
    const Shape pairs[4][2] = {
        {{"down 260x8192 ", 260, 8192}, {"qkvz 7520x2048", 7520, 2048}},
        {{"up 256x256    ", 256, 256},  {"wo 2048x2048  ", 2048, 2048}},
        {{"sh_gate 512x2048", 512, 2048}, {"sh_down 2048x512", 2048, 512}},
        {{"head 248320x2048", 248320, 2048}, {"down 260x8192 ", 260, 8192}},
    };
    struct Arm { int8_t * q; __half * d; int8_t * aq; __half * ad; float * out; int M, nblk; };
    std::vector<Arm> arms;
    for (auto & pr : pairs)
        for (auto & sh : pr) {
            const int nblk = sh.K / QK8_0;
            Arm a;
            a.q = (int8_t *)dalloc_bytes((size_t)sh.M * nblk * QK8_0);
            a.d = (__half *)dalloc_bytes(sizeof(__half) * (size_t)sh.M * nblk);
            a.aq = (int8_t *)dalloc_bytes((size_t)nblk * QK8_0);
            a.ad = (__half *)dalloc_bytes(sizeof(__half) * (size_t)nblk);
            a.out = (float *)dalloc_bytes(sizeof(float) * (size_t)sh.M);
            a.M = sh.M;
            a.nblk = nblk;
            std::vector<int8_t> hq((size_t)sh.M * nblk * QK8_0, 1);
            std::vector<__half> hd((size_t)sh.M * nblk, (__half)0.5f);
            HIPCHK(hipMemcpy(a.q, hq.data(), hq.size(), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(a.d, hd.data(), sizeof(__half) * hd.size(), hipMemcpyHostToDevice));
            std::vector<float> hv((size_t)sh.K);
            for (auto & v : hv) v = frand();
            std::vector<int8_t> q1((size_t)nblk * QK8_0);
            std::vector<__half> d1((size_t)nblk);
            pack_q8_soa_row(hv.data(), q1.data(), d1.data(), sh.K);
            HIPCHK(hipMemcpy(a.aq, q1.data(), q1.size(), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(a.ad, d1.data(), sizeof(__half) * d1.size(), hipMemcpyHostToDevice));
            arms.push_back(a);
        }
    for (int p = 0; p < 4; ++p) {
        const Arm & a = arms[(size_t)2 * (size_t)p], & b = arms[(size_t)2 * (size_t)p + 1];
        const double gb = ((double)a.M * a.nblk * QK8_0 + (double)b.M * b.nblk * QK8_0) / 1e9;
        const double seq = time_ms(one, 2, passes, [&](int i, hipStream_t s) {
            const Arm & t = i == 0 ? a : b;
            launch_gemv_soa_any<1, true>(t.q, t.d, t.aq, t.ad, t.out, t.M, t.nblk, s);
        });
        std::vector<hipStream_t> two(2);
        HIPCHK(hipStreamCreate(&two[0]));
        HIPCHK(hipStreamCreate(&two[1]));
        const double par = time_ms(two, 2, passes, [&](int i, hipStream_t s) {
            const Arm & t = i == 0 ? a : b;
            launch_gemv_soa_any<1, true>(t.q, t.d, t.aq, t.ad, t.out, t.M, t.nblk, s);
        });
        printf("  %-14s || %-14s  sequential %8.2fus (%6.1f GB/s)  two streams %8.2fus (%6.1f GB/s)"
               "  %5.2fx\n", pairs[p][0].name, pairs[p][1].name, 1e3 * seq, gb / (seq / 1e3), 1e3 * par,
               gb / (par / 1e3), seq / par);
        HIPCHK(hipStreamDestroy(two[0]));
        HIPCHK(hipStreamDestroy(two[1]));
    }

    // ------------------------------------------------ D. which GEMV arm for K=2048 rows (R107)
    // The dense GEMVs run at 233-514 GB/s while the head's own shape reaches 716, and every K=2048
    // projection in the token goes through `k_gemv_q8s` with nblk = 64 -- i.e. exactly ONE 32-byte weight
    // block in flight per lane, because that kernel gives a lane one block and a wave 64.  Two arms that
    // give a lane two are already written and **never dispatched**: `launch_gemv_soa2` (two lanes a block,
    // 32 blocks a pass, 3 slots, 4 rows a wave) and the deep arm (activation staged in LDS, one row a
    // wave).  Same question, three answers, measured on the file's shapes.
    printf("\n--- the K=2048 dense GEMVs: the dispatched arm against the two that are never called ---\n");
    printf("%-15s %11s | %9s %9s %9s | %s\n", "shape", "MxK", "soa GB/s", "soa2 GB/s", "deep GB/s",
           "soa2/soa deep/soa, max|d| vs soa");
    const Shape k2[5] = {{"qkvz        ", 7520, 2048}, {"ssm_out     ", 2048, 2048},
                         {"attn_wo     ", 2048, 2048}, {"sh_gate     ", 512, 2048},
                         {"router      ", 256, 2048}};
    for (const Shape & sh : k2) {
        const int nblk = sh.K / QK8_0;
        const size_t nq = (size_t)sh.M * nblk * QK8_0;
        int8_t * Wq = (int8_t *)dalloc_bytes(nq);
        __half * Wd = (__half *)dalloc_bytes(sizeof(__half) * (size_t)sh.M * nblk);
        std::vector<int8_t> hq(nq, 3);
        std::vector<__half> hd((size_t)sh.M * nblk, (__half)0.5f);
        HIPCHK(hipMemcpy(Wq, hq.data(), nq, hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(Wd, hd.data(), sizeof(__half) * hd.size(), hipMemcpyHostToDevice));
        int8_t * Aq = (int8_t *)dalloc_bytes((size_t)nblk * QK8_0);
        __half * Ad = (__half *)dalloc_bytes(sizeof(__half) * (size_t)nblk);
        std::vector<float> x((size_t)sh.K);
        for (auto & v : x) v = frand();
        std::vector<int8_t> q1((size_t)nblk * QK8_0);
        std::vector<__half> d1((size_t)nblk);
        pack_q8_soa_row(x.data(), q1.data(), d1.data(), sh.K);
        HIPCHK(hipMemcpy(Aq, q1.data(), q1.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(Ad, d1.data(), sizeof(__half) * d1.size(), hipMemcpyHostToDevice));
        std::vector<float> * outs[3];
        float * o[3];
        for (int a = 0; a < 3; ++a) { o[a] = (float *)dalloc_bytes(sizeof(float) * (size_t)sh.M); }
        double ms[3];
        for (int a = 0; a < 3; ++a) {
            const int n = a == 0 ? 1 : (a == 1 ? 1 : 1);
            (void)n;
            ms[a] = time_ms(one, 1, passes / 4 + 1, [&](int, hipStream_t s) {
                if (a == 0) launch_gemv_soa<1, true>(Wq, Wd, Aq, Ad, o[0], sh.M, nblk, s);
                else if (a == 1) launch_gemv_soa2<1, true>(Wq, Wd, Aq, Ad, o[1], sh.M, nblk, s);
                else launch_gemv_soa_deep<1, true>(Wq, Wd, Aq, Ad, o[2], sh.M, nblk, s);
            });
        }
        std::vector<float> h0((size_t)sh.M), h1((size_t)sh.M), h2((size_t)sh.M);
        HIPCHK(hipMemcpy(h0.data(), o[0], sizeof(float) * h0.size(), hipMemcpyDeviceToHost));
        HIPCHK(hipMemcpy(h1.data(), o[1], sizeof(float) * h1.size(), hipMemcpyDeviceToHost));
        HIPCHK(hipMemcpy(h2.data(), o[2], sizeof(float) * h2.size(), hipMemcpyDeviceToHost));
        double dmax = 0.0, dmax2 = 0.0;
        for (size_t i = 0; i < h0.size(); ++i) {
            dmax = std::max(dmax, (double)fabsf(h0[i] - h1[i]));
            dmax2 = std::max(dmax2, (double)fabsf(h0[i] - h2[i]));
        }
        const double gb = (double)nq / 1e9;
        printf("%-15s %5dx%-5d | %9.1f %9.1f %9.1f | %.2fx %.2fx, max|d| %.0e %.0e\n", sh.name, sh.M, sh.K,
               gb / (ms[0] / 1e3), gb / (ms[1] / 1e3), gb / (ms[2] / 1e3), ms[0] / ms[1], ms[0] / ms[2],
               dmax, dmax2);
        (void)outs;
        HIPCHK(hipFree(Wq)); HIPCHK(hipFree(Wd)); HIPCHK(hipFree(Aq)); HIPCHK(hipFree(Ad));
        for (int a = 0; a < 3; ++a) HIPCHK(hipFree(o[a]));
    }

    // ------------------------------------------------ E. prefill: does the tiled arm scale in tokens? (R109)
    // Prefill reads the 1.99 GB of dense weights **once per chunk** instead of once per token, so the whole
    // question is whether one launch can carry many prompt rows against one weight read.  `k_gemv_q8s_deep`
    // is already that shape -- it stages `BATCH` activation rows in LDS and dots each weight block against
    // all of them, one accumulator a token -- and R103's BATCH-8 "collapse" was `launch_gemv_soa_any`'s
    // LDS fallback (8 x 256 blocks x 36 B > 64 KB) launching nothing; for nblk = 64 the budget allows
    // BATCH 28.  So this measures the arm the engine already has, at BATCH 1..16, on the file's shapes.
    printf("\n--- prefill: one launch, BATCH prompt rows against one weight read (deep arm) ---\n"
           "    (us = microseconds PER TOKEN for this projection at that BATCH, so lower is better)\n");
    printf("%-14s %11s | %7s %8s %8s %8s | %s\n", "shape", "MxK", "B=1 us", "B=2 us", "B=4 us", "B=8 us",
           "best per-token speedup");
    struct PF { const char * name; int M, K; };
    const PF pfs[6] = {{"qkvz        ", 7520, 2048}, {"ssm_out     ", 2048, 2048},
                       {"attn_wo     ", 2048, 2048}, {"sh_gate     ", 512, 2048},
                       {"router      ", 256, 2048},  {"head        ", 248320, 2048}};
    for (const PF & sh : pfs) {
        const int nblk = sh.K / QK8_0;
        const size_t nq = (size_t)sh.M * nblk * QK8_0;
        int8_t * Wq = (int8_t *)dalloc_bytes(nq);
        __half * Wd = (__half *)dalloc_bytes(sizeof(__half) * (size_t)sh.M * nblk);
        const int MAXB = 16;
        int8_t * Aq = (int8_t *)dalloc_bytes((size_t)MAXB * nblk * QK8_0);
        __half * Ad = (__half *)dalloc_bytes(sizeof(__half) * MAXB * nblk);
        float * o = (float *)dalloc_bytes(sizeof(float) * (size_t)MAXB * sh.M);
        if ((size_t)MAXB * (size_t)nblk * 36u > 65536u) { printf("%-14s skipped (LDS)\n", sh.name); continue; }
        std::vector<int8_t> hq(nq, 5);
        std::vector<__half> hd((size_t)sh.M * nblk, (__half)0.5f);
        HIPCHK(hipMemcpy(Wq, hq.data(), nq, hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(Wd, hd.data(), sizeof(__half) * hd.size(), hipMemcpyHostToDevice));
        std::vector<float> x((size_t)sh.K);
        for (auto & v : x) v = frand();
        std::vector<int8_t> q1((size_t)nblk * QK8_0);
        std::vector<__half> d1((size_t)nblk);
        pack_q8_soa_row(x.data(), q1.data(), d1.data(), sh.K);
        for (int b = 0; b < MAXB; ++b) {      // every row identical, so the check is exactness, not a tol
            HIPCHK(hipMemcpy(Aq + (size_t)b * nblk * QK8_0, q1.data(), q1.size(), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(Ad + (size_t)b * nblk, d1.data(), sizeof(__half) * d1.size(),
                             hipMemcpyHostToDevice));
        }
        const int bs[4] = {1, 2, 4, 8};
        double ms[4], tps = 0.0;
        int bestB = 1;
        std::vector<float> ref;
        for (int i = 0; i < 4; ++i) {
            const int nb = bs[i];
            auto run = [&](hipStream_t s) {
                switch (nb) {
                    case 1: launch_gemv_soa_deep<1, true>(Wq, Wd, Aq, Ad, o, sh.M, nblk, s); break;
                    case 2: launch_gemv_soa_deep<2, true>(Wq, Wd, Aq, Ad, o, sh.M, nblk, s); break;
                    case 4: launch_gemv_soa_deep<4, true>(Wq, Wd, Aq, Ad, o, sh.M, nblk, s); break;
                    default: launch_gemv_soa_deep<8, true>(Wq, Wd, Aq, Ad, o, sh.M, nblk, s); break;
                }
            };
            ms[i] = time_ms(one, 1, passes / 4 + 1, [&](int, hipStream_t s) { run(s); });
            const double rate = nb / (ms[i] / 1e3);
            if (rate > tps) { tps = rate; bestB = nb; }
            if (i == 0) {
                HIPCHK(hipStreamSynchronize(nullptr));
                ref.resize((size_t)sh.M);
                HIPCHK(hipMemcpy(ref.data(), o, sizeof(float) * ref.size(), hipMemcpyDeviceToHost));
            }
        }
        // exactness against the B=1 arm, over the rows the last arm actually wrote (B = 8)
        const int lastB = 8;
        double dmax = 0.0;
        std::vector<float> h((size_t)lastB * sh.M);
        HIPCHK(hipMemcpy(h.data(), o, sizeof(float) * h.size(), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < h.size(); ++i) dmax = std::max(dmax, (double)fabsf(h[i] - ref[i % sh.M]));
        (void)tps; (void)bestB;
        const double us1 = 1e3 * ms[0], us2 = 1e3 * ms[1] / 2, us4 = 1e3 * ms[2] / 4, us8 = 1e3 * ms[3] / 8;
        const double best = std::min(std::min(us1, us2), std::min(us4, us8));
        printf("%-14s %5dx%-5d | %8.1f %8.1f %8.1f %8.1f | %5.2fx (B=%d), max|d| %.0e\n", sh.name, sh.M, sh.K,
               us1, us2, us4, us8, us1 / best, best == us2 ? 2 : (best == us4 ? 4 : (best == us8 ? 8 : 1)), dmax);
        HIPCHK(hipFree(Wq)); HIPCHK(hipFree(Wd)); HIPCHK(hipFree(Aq)); HIPCHK(hipFree(Ad)); HIPCHK(hipFree(o));
    }

    printf("\na step is 15.26 ms of GPU work in 1980 launches (R105); a kernel that halves under two\n"
           "streams is one that cannot fill 60 CUs, and two streams is what makes that free.\n");
    return 0;
}
