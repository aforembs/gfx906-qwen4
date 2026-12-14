// r24_qsa: the QSA indexer -- the part of a Qwen4 full-attention layer whose cost grows with context.
//
//   ./build/r24_qsa [blocks] [iters]
//
//   blocks = pooled key blocks in the cache (default 65536 = a 256K context at kpool 4);
//            16384 is 64k, 262144 is the 1M tokens the file declares.
//
// The plan's keystone counts the attention kernel's bytes (22.3 MB per token at any context).  This
// bench counts the *scan* that selects them: every full-attention layer scores every pooled block on
// every step, visible or not, and that is proportional to the context.  At 64k / 256k / 1M the scan is
// 4.2 / 16.8 / 67 MB per layer and 42 / 168 / 671 MB per token over 10 layers, against 22.3 MB of
// gathered attention -- so past 256K the indexer is the larger half of "attention", and at 1M it is 30x.
//
// What is measured:
//   1. the score kernel against qsa_score_ref, then its rate and its GB/s at this block count;
//   2. the top-512 selection against qsa_topk_ref, index for index (R84; the reference's order is
//      unordered, but its *set* is not arbitrary -- it is top-k by score with the lowest index winning
//      a tie, and the kernel matches it since the boundary bin is ranked);
//   3. the block -> cell expansion against qsa_expand_ref, 2051 indices;
//   4. the three phases as one sequence, and what they add to a token at this context.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"      // WAVE, xor_bcast
#include "gfx906-qwen4/qsa.hpp"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static float * dalloc(size_t bytes) { void * p = nullptr; HIPCHK(hipMalloc(&p, bytes)); return (float *)p; }

int main(int argc, char ** argv) {
    const int n_pool = argc > 1 ? atoi(argv[1]) : 65536;
    const int iters  = argc > 2 ? atoi(argv[2]) : 200;
    const qsa_shape Q = QSA_QWEN4;
    const int n_top = Q.top_k / Q.kpool;          // 512 blocks
    const int n_sel = Q.n_select();               // 2051 cells

    printf("qsa: %d heads x %d dim, kpool %d, top_k %d cells -> %d blocks, %d selected cells\n",
           Q.n_heads, Q.head_dim, Q.kpool, Q.top_k, n_top, n_sel);
    printf("     %d pooled blocks = a %d-token context; the scan reads %.1f MB per layer, %.1f MB per "
           "token over 10 layers\n", n_pool, n_pool * Q.kpool,
           (double)n_pool * Q.head_dim * 2 / 1e6, 10.0 * n_pool * Q.head_dim * 2 / 1e6);

    // ---- host data: four q heads, one pooled key per block (shared by the heads), a pool map and a tail
    std::vector<float> hq((size_t)Q.n_heads * Q.head_dim);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.3f * sinf((float)(i * 7 % 1013) * 0.01f);
    std::vector<__half> hk((size_t)n_pool * Q.head_dim);
    for (size_t i = 0; i < hk.size(); ++i)
        hk[i] = __float2half(0.2f * cosf((float)(i * 11 % 997) * 0.013f));
    std::vector<int> hpool((size_t)n_pool * Q.kpool), htail(Q.tail);
    for (int b = 0; b < n_pool; ++b)
        for (int m = 0; m < Q.kpool; ++m) hpool[(size_t)b * Q.kpool + m] = b * Q.kpool + m;
    for (int i = 0; i < Q.tail; ++i) htail[i] = n_pool * Q.kpool + i;

    __half * dk = (__half *)dalloc(sizeof(__half) * hk.size());
    float * dq = dalloc(sizeof(float) * hq.size());
    float * dscore = dalloc(sizeof(float) * n_pool);
    int * dtop = (int *)dalloc(sizeof(int) * n_top);
    int * dscr = (int *)dalloc(qsa_topk_scratch_bytes());
    int * dpool = (int *)dalloc(sizeof(int) * hpool.size());
    int * dtail = (int *)dalloc(sizeof(int) * Q.tail);
    int * dsel = (int *)dalloc(sizeof(int) * n_sel);
    HIPCHK(hipMemcpy(dk, hk.data(), sizeof(__half) * hk.size(), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dq, hq.data(), sizeof(float) * hq.size(), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dpool, hpool.data(), sizeof(int) * hpool.size(), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dtail, htail.data(), sizeof(int) * Q.tail, hipMemcpyHostToDevice));

    hipStream_t s; HIPCHK(hipStreamCreate(&s));
    auto timeit = [&](int n, auto && fn) {
        fn(); HIPCHK(hipStreamSynchronize(s));
        hipEvent_t a, b; HIPCHK(hipEventCreate(&a)); HIPCHK(hipEventCreate(&b));
        HIPCHK(hipEventRecord(a, s));
        for (int i = 0; i < n; ++i) fn();
        HIPCHK(hipEventRecord(b, s));
        HIPCHK(hipEventSynchronize(b));
        float ms = 0; HIPCHK(hipEventElapsedTime(&ms, a, b));
        hipEventDestroy(a); hipEventDestroy(b);
        return ms * 1e3 / n;
    };

    int bad = 0;
    // ---- 1. the scan, against the reference
    std::vector<float> want(n_pool);
    qsa_score_ref(hq.data(), hk.data(), want.data(), n_pool, Q);
    launch_qsa_score(dk, dq, dscore, n_pool, s);
    HIPCHK(hipStreamSynchronize(s));
    std::vector<float> got(n_pool);
    HIPCHK(hipMemcpy(got.data(), dscore, sizeof(float) * n_pool, hipMemcpyDeviceToHost));
    {
        float vmax = 0.f, err = 0.f;
        for (int i = 0; i < n_pool; ++i) vmax = fmaxf(vmax, fabsf(want[i]));
        for (int i = 0; i < n_pool; ++i) err = fmaxf(err, fabsf(got[i] - want[i]) / fmaxf(1e-4f, vmax));
        printf("  score        %d blocks vs the CPU reference, max rel err %.1e\n", n_pool, err);
        if (err > 3e-3f) ++bad;
        // how many blocks survive the rectification -- a scan that only ever scores zero would pass the
        // comparison above on empty data, so count what is actually positive
        int nz = 0;
        for (int i = 0; i < n_pool; ++i) nz += want[i] > 0.f;
        printf("               %d of %d blocks score above zero (a rectified sum), mean %.4f, max %.4f\n",
               nz, n_pool, [&] { double t = 0; for (float v : want) t += v; return t / n_pool; }(), vmax);
        if (nz < n_pool / 2) { printf("  the rectification would make this test vacuous\n"); ++bad; }
    }
    // ---- 2. the top-512 selection, as a set
    {
        std::vector<int> wtop(n_top);
        qsa_topk_ref(want.data(), wtop.data(), n_pool, n_top);
        launch_qsa_topk(dscore, n_pool, n_top, dtop, dscr, s);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<int> gtop(n_top);
        HIPCHK(hipMemcpy(gtop.data(), dtop, sizeof(int) * n_top, hipMemcpyDeviceToHost));
        std::sort(gtop.begin(), gtop.end());
        std::vector<int> ws(wtop);
        std::sort(ws.begin(), ws.end());
        int diff = 0;
        for (int i = 0; i < n_top; ++i) diff += (gtop[i] != ws[i]);
        // the score at the boundary is what a tie would break differently; report it
        const float s_lo = ws.empty() ? 0.f : want[ws.front()];
        printf("  top-%d      %d of %d blocks differ from the reference (as a set), boundary score "
               "%.6f...%.6f\n", n_top, diff, n_top, want[ws.back()], s_lo);
        {
            // is our set the same *values*?  count duplicates, and compare the sorted score lists
            std::vector<float> ours, theirs;
            int dup = 0;
            for (int i = 0; i < n_top; ++i) ours.push_back(want[gtop[i]]);
            for (int i = 0; i < n_top; ++i) {
                if (i && gtop[i] == gtop[i - 1]) ++dup;
                theirs.push_back(want[ws[i]]);
            }
            std::sort(ours.begin(), ours.end());
            std::sort(theirs.begin(), theirs.end());
            float d = 0.f;
            for (int i = 0; i < n_top; ++i) d = std::max(d, fabsf(ours[i] - theirs[i]));
            printf("               %d duplicate indices; the sorted score lists differ by at most %.2e "
                   "(one bin is %.2e)\n", dup, d, 1e-5f);
        }
        // What the selection must satisfy: the *indices* are the reference's, all 512 of them.  Until R84
        // this could only be asked as a score multiset, because the boundary bin (hundreds of candidates
        // wide) was taken in atomic-arrival order; the bin is ranked by (score desc, index asc) now, so
        // the set is exact and the tie group at the cut is broken the reference's way too.
        {
            int dup = 0;
            for (int i = 1; i < n_top; ++i) dup += (gtop[i] == gtop[i - 1]);
            std::vector<float> ours, theirs;
            for (int i = 0; i < n_top; ++i) { ours.push_back(want[gtop[i]]); theirs.push_back(want[ws[i]]); }
            std::sort(ours.begin(), ours.end());
            std::sort(theirs.begin(), theirs.end());
            float d = 0.f;
            for (int i = 0; i < n_top; ++i) d = std::max(d, fabsf(ours[i] - theirs[i]));
            const float cut = theirs.front();                 // the smallest selected score
            int tied = 0;
            for (int b = 0; b < n_pool; ++b) tied += (want[b] == cut);
            // how many of the 512 score values appear more than once *in the selection*: any index
            // difference has to live inside one of those groups
            int multi = 0, run = 1;
            for (int i = 1; i < n_top; ++i) {
                if (theirs[i] == theirs[i - 1]) ++run;
                else { if (run > 1) multi += run; run = 1; }
            }
            if (run > 1) multi += run;
            const bool pass = (diff == 0 && d == 0.f && !dup);
            printf("  top-%d      %s: %d of %d ids differ; the selected *scores* are %s; %d duplicate "
                   "indices; %d of the "
                   "512 sit in a repeated score (%d candidates tie at the boundary %.9f)\n",
                   n_top, pass ? "PASS" : "FAIL", diff, n_top,
                   d == 0.f ? "identical to the reference's" : "DIFFERENT", dup, multi, tied, cut);
            if (!pass) ++bad;
        }
        // the emitted order is by atomic arrival, so it is not the reference's -- say so once
        int sorted = 1;
        for (int i = 1; i < n_top; ++i) sorted &= (gtop[i] > gtop[i - 1]);
        printf("               the emitted order is unordered (%s), which is what ggml_top_k returns\n",
               sorted ? "it happens to come out sorted here" : "checked");
    }
    // ---- 3. blocks -> cells
    {
        std::vector<int> wsel(n_sel);
        std::vector<int> wtop(n_top);
        qsa_topk_ref(want.data(), wtop.data(), n_pool, n_top);
        qsa_expand_ref(wtop.data(), n_top, hpool.data(), htail.data(), wsel.data(), Q);
        // the *reference's* block list through the device expand, so the expand is verified
        // independently of the selection above
        HIPCHK(hipMemcpy(dtop, wtop.data(), sizeof(int) * n_top, hipMemcpyHostToDevice));
        launch_qsa_expand(dtop, dpool, dtail, dsel, n_top, s);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<int> gsel(n_sel);
        HIPCHK(hipMemcpy(gsel.data(), dsel, sizeof(int) * n_sel, hipMemcpyDeviceToHost));
        // the set, plus the layout: the cells of one block must be adjacent, in pool order
        std::vector<int> a(gsel), b(wsel);
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        int diff = 0;
        for (int i = 0; i < n_sel; ++i) diff += (a[i] != b[i]);
        int layout_bad = 0;
        for (int t = 0; t < n_top; ++t)
            for (int m = 0; m < Q.kpool; ++m)
                layout_bad += (gsel[(size_t)t * Q.kpool + m] != gsel[(size_t)t * Q.kpool] + m);
        // (the device's block order is the atomic order, so compare each block against its own first cell)
        printf("  expand       %d cells, %d differ as a set, %d blocks not contiguous in pool order; "
               "tail %d..%d\n", n_sel, diff, layout_bad, gsel[n_sel - Q.tail], gsel[n_sel - 1]);
        // and back to the reference's own block order, so the timing below expands a real selection
        launch_qsa_topk(dscore, n_pool, n_top, dtop, dscr, s);
        if (diff || layout_bad) ++bad;
    }
    if (bad) { printf("  %d phase(s) disagree with the reference\n", bad); return 1; }

    // ---- timing
    const double mb_scan = (double)n_pool * Q.head_dim * 2 / 1e6;
    printf("\n  phase        us/layer   MB read    GB/s   note\n");
    struct Row { const char * name; double us; double mb; const char * note; } rows[] = {
        {"score", timeit(iters, [&] { launch_qsa_score(dk, dq, dscore, n_pool, s); }), mb_scan,
         "every pooled block in the context, 4 rectified head dots"},
        {"top-k", timeit(iters, [&] { launch_qsa_topk(dscore, n_pool, n_top, dtop, dscr, s); }),
         4.0 * n_pool * 4 / 1e6, "two histograms, two thresholds, the split emit, the bin ranking"},
        {"expand", timeit(iters, [&] { launch_qsa_expand(dtop, dpool, dtail, dsel, n_top, s); }),
         (double)n_sel * 8 / 1e6, "512 blocks -> 2048 cells + the 3 tail"},
    };
    double tot = 0;
    for (const Row & r : rows) {
        printf("  %-12s %8.2f %9.2f %7.0f   %s\n", r.name, r.us, r.mb, r.mb / (r.us * 1e3) * 1e6, r.note);
        tot += r.us;
    }
    printf("  %-12s %8.2f %9.2f          the indexer, once per full-attention layer\n", "total", tot,
           mb_scan);
    printf("\n  per token at 10 full-attention layers: %.3f ms, %.1f%% of a 9.1 ms token; the gathered "
           "attention it selects is 10 x 22.3 MB = 0.22 GB, i.e. %.0f%% of these bytes\n",
           tot * 10 / 1000.0, 100.0 * tot * 10 / 1000.0 / 9.1,
           100.0 * 0.223 / (10.0 * mb_scan / 1000.0));
    if (n_pool * Q.kpool != 262144) {
        printf("  (this block count is a %d-token context; 256K is 65536 blocks, 1M is 262144)\n",
               n_pool * Q.kpool);
    }
    HIPCHK(hipStreamDestroy(s));
    return 0;
}
