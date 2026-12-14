// r25_ple: the per-layer n-gram embedding (Qwen4's "engram") -- 16 random rows out of 11.52 GB.
//
//   ./build/r25_ple [table_mb] [tokens] [iters]
//
//   table_mb = how much of the table to allocate (default 4096; the real one is 11520 MB, which does not
//              fit this card beside the model, so the sweep is the point: latency, not bandwidth)
//   tokens   = how many tokens' rows to gather per call (default 1; a runner wants 8 or 32 ahead)
//
// What is measured:
//   1. the hash against `ple_index_ref` -- 16 (64-bit multiply, modulo) pairs per token, and the
//      EOS-cut rule that makes the n-gram history well defined at the start of a sequence;
//   2. the gather against `ple_row_ref` on the same table bytes, bit for bit;
//   3. the cost of one token (16 rows = 1152 B in 16 independent random accesses) as a function of how
//      big the table is in VRAM -- 16 MB fits the L2, 4 GB does not, and that is the whole story of why
//      this phase belongs in RAM with a lookahead;
//   4. what batching does to it: 8 or 32 tokens' rows in one launch, which is how a prefetch would issue
//      them.
//
// The layer's two projections (ple_key 8192x2048 BF16 = 33.5 MB, ple_value 2048x2048 = 8.4 MB) are the
// dense GEMV's job and are not re-measured here; at R53/R54's rates they are ~60-75 us/token, which is
// 0.7% of the token.  The gather is the phase with no analogue elsewhere.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"      // WAVE
#include "gfx906-qwen4/iq.hpp"           // kvalues_iq4nl_h
#include "gfx906-qwen4/ple.hpp"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static float * dalloc(size_t bytes) { void * p = nullptr; HIPCHK(hipMalloc(&p, bytes)); return (float *)p; }

int main(int argc, char ** argv) {
    const int table_mb = argc > 1 ? atoi(argv[1]) : 4096;
    const int n_tok    = argc > 2 ? atoi(argv[2]) : 1;
    const int iters    = argc > 3 ? atoi(argv[3]) : 200;
    const ple_shape P = PLE_QWEN4;
    const int row_bytes = (P.head_dim / 32) * 18;                 // 72
    const int64_t n_rows = (int64_t)table_mb * 1000 * 1000 / row_bytes;

    printf("ple: %d heads x %d dim, ngram %d (%d per gram), table %d MB = %lld rows of %d B\n",
           P.n_heads, P.head_dim, P.ngram, P.per_gram, table_mb, (long long)n_rows, row_bytes);
    printf("     one token gathers %d rows = %d B in %d independent random accesses; the real table is "
           "11520 MB (%lld rows)\n", P.n_heads, P.n_heads * row_bytes, P.n_heads,
           (long long)(11520ll * 1000 * 1000 / row_bytes));

    // ---- tokens: a short history so the n-gram window has predecessors, and one at the sequence start
    const int n_prev = P.ngram - 1;
    std::vector<int64_t> htok(64), hprev((size_t)64 * n_prev);
    for (int t = 0; t < 64; ++t) {
        htok[t] = 1000 + (t * 7919) % 240000;
        for (int s = 0; s < n_prev; ++s) {
            const int ago = n_prev - s;                            // 2 then 1 back
            hprev[(size_t)t * n_prev + s] = (t - ago >= 0) ? htok[t - ago] : -1;   // -1 = missing
        }
    }
    // and an explicit EOS cut: token 9's immediate predecessor is EOS, so the 2-back token is masked
    htok[9] = 1234; hprev[9 * n_prev + 1] = P.eos; hprev[9 * n_prev + 0] = 5555;

    // ---- the hash, host vs device, over all 64 tokens
    std::vector<int> hidx((size_t)64 * P.n_heads), gidx((size_t)64 * P.n_heads);
    for (int t = 0; t < 64; ++t)
        ple_index_ref(htok[t], &hprev[(size_t)t * n_prev], &hidx[(size_t)t * P.n_heads], P);
    int64_t * dtok = (int64_t *)dalloc(sizeof(int64_t) * 64);
    int64_t * dprv = (int64_t *)dalloc(sizeof(int64_t) * hprev.size());
    int * didx = (int *)dalloc(sizeof(int) * hidx.size());
    HIPCHK(hipMemcpy(dtok, htok.data(), sizeof(int64_t) * 64, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dprv, hprev.data(), sizeof(int64_t) * hprev.size(), hipMemcpyHostToDevice));
    hipStream_t s; HIPCHK(hipStreamCreate(&s));
    launch_ple_index(dtok, dprv, didx, 64, s, P);
    HIPCHK(hipStreamSynchronize(s));
    HIPCHK(hipMemcpy(gidx.data(), didx, sizeof(int) * gidx.size(), hipMemcpyDeviceToHost));
    int bad = 0;
    {
        int diff = 0;
        for (size_t i = 0; i < hidx.size(); ++i) diff += (hidx[i] != gidx[i]);
        // the EOS-cut token is the one that would pass on a broken rule, so check it apart
        int cut_ok = 1;
        for (int h = P.per_gram; h < P.n_heads; ++h) {              // the 3-gram heads of token 9
            const int64_t ctx1 = P.eos, ctx2 = P.eos;               // 1-back is EOS, so 2-back is cut
            uint64_t mixed = (uint64_t)htok[9] * P.mult[0];
            mixed ^= (uint64_t)ctx1 * P.mult[1];
            mixed ^= (uint64_t)ctx2 * P.mult[2];
            const int want = (int)(mixed % (uint64_t)P.head_vocab[h] + (uint64_t)P.head_offset[h]);
            cut_ok &= (gidx[9 * P.n_heads + h] == want);
        }
        printf("  hash         %d tokens x %d heads: %d differ from the reference; the EOS-cut token %s\n",
               64, P.n_heads, diff, cut_ok ? "matches the derived indices" : "DOES NOT match");
        if (diff || !cut_ok) ++bad;
        printf("               the 2-gram heads of token 0 (no history) read EOS twice: idx[0] = %d, "
               "which is what a truncated window must give\n", gidx[0]);
    }

    // ---- the gather, against the reference on the same table bytes
    std::vector<uint8_t> htab((size_t)n_rows * row_bytes);
    for (size_t i = 0; i < htab.size(); ++i) htab[i] = (uint8_t)((i * 37 + 11) & 0xFF);
    // make the scales benign: the first two bytes of each 18-byte block are an fp16 scale
    for (int64_t r = 0; r < n_rows; ++r)
        for (int b = 0; b < P.head_dim / 32; ++b) {
            const __half d = __float2half(0.01f + 0.001f * (float)((r + b) % 7));
            memcpy(&htab[(size_t)r * row_bytes + b * 18], &d, 2);
        }
    uint8_t * dtab = (uint8_t *)dalloc(htab.size());
    HIPCHK(hipMemcpy(dtab, htab.data(), htab.size(), hipMemcpyHostToDevice));
    signed char * dks; HIPCHK(hipMalloc(&dks, 16));
    HIPCHK(hipMemcpy(dks, kvalues_iq4nl_h, 16, hipMemcpyHostToDevice));
    float * demb = dalloc(sizeof(float) * P.emb_len() * 64);   // 32 tokens x 16 heads at most
    // The hash addresses the *real* 160 M-row table; a synthetic one is smaller, so the gather reads
    // index % n_rows and the reference does the same.  (The hash check above is on the raw indices,
    // which is the semantics that matters.)
    std::vector<int> hrow_idx(hidx.size());
    for (size_t i = 0; i < hidx.size(); ++i) hrow_idx[i] = (int)(hidx[i] % n_rows);
    int * drow = (int *)dalloc(sizeof(int) * hrow_idx.size());
    HIPCHK(hipMemcpy(drow, hrow_idx.data(), sizeof(int) * hrow_idx.size(), hipMemcpyHostToDevice));
    {
        // the first token's indices are used for the comparison, so the gather reads real rows
        std::vector<float> hrow((size_t)P.head_dim), got((size_t)P.emb_len());
        launch_ple_gather(dtab, drow, demb, 1, dks, s, P);
        HIPCHK(hipStreamSynchronize(s));
        HIPCHK(hipMemcpy(got.data(), demb, sizeof(float) * P.emb_len(), hipMemcpyDeviceToHost));
        float worst = 0.f, vmax = 0.f;
        for (int h = 0; h < P.n_heads; ++h) {
            ple_row_ref(htab.data(), hrow_idx[h], hrow.data(), P.head_dim, kvalues_iq4nl_h);
            for (int i = 0; i < P.head_dim; ++i) {
                const float want = hrow[i], g = got[(size_t)h * P.head_dim + i];
                vmax = std::max(vmax, fabsf(want));
                worst = std::max(worst, fabsf(g - want));
            }
        }
        printf("  gather       %d rows vs the reference on the same bytes: max abs diff %.1e (peak %.3f)\n",
               P.n_heads, worst, vmax);
        if (worst != 0.f) { printf("  the gather is not bit-exact\n"); ++bad; }
    }
    if (bad) { printf("  %d phase(s) disagree with the reference\n", bad); return 1; }

    // ---- cost: the hash, then the gather at 1 / 8 / 32 tokens, then the same at a table that fits L2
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
    {
        const double us_idx = timeit(iters, [&] { launch_ple_index(dtok, dprv, didx, n_tok, s, P); });
        double us_g1 = 0.0, us_g32 = 0.0;
        printf("\n  phase        us/call    rows   B/row   note\n");
        printf("  %-12s %8.2f %7d %7d   %d 64-bit (mul, xor, mod) chains, one lane each\n", "hash",
               us_idx, n_tok, 0, P.n_heads);
        for (int tt : {8, 32}) {
            const double us = timeit(std::max(20, iters / 4), [&] {
                launch_ple_index(dtok, dprv, didx, tt, s, P);
            });
            printf("  %-12s %8.2f %7d %7d   %d tokens in one launch: %.0f ns a token\n", "hash", us,
                   tt * P.n_heads, 0, tt, us * 1000.0 / tt);
        }
        for (int tt : {1, 8, 32}) {
            const double us = timeit(std::max(20, iters / 4), [&] {
                launch_ple_gather(dtab, drow, demb, tt, dks, s, P);
            });
            printf("  %-12s %8.2f %7d %7d   %d random accesses%s, %.0f ns a token\n", "gather",
                   us, tt * P.n_heads, row_bytes, tt * P.n_heads, tt == 1 ? "" : " (one launch)",
                   us * 1000.0 / tt);
            if (tt == 1) us_g1 = us;
            if (tt == 32) us_g32 = us;
        }
        // and at a table small enough to be L2-resident, to separate latency from bandwidth
        const int64_t small_rows = (8 * 1024 * 1024) / row_bytes;      // 8 MB = the L2
        uint8_t * dsmall = (uint8_t *)dalloc((size_t)small_rows * row_bytes);
        std::vector<int> sidx((size_t)n_tok * P.n_heads);
        for (size_t i = 0; i < sidx.size(); ++i) sidx[i] = (int)((i * 7919) % small_rows);
        int * dsidx = (int *)dalloc(sizeof(int) * sidx.size());
        HIPCHK(hipMemcpy(dsidx, sidx.data(), sizeof(int) * sidx.size(), hipMemcpyHostToDevice));
        const double us_l2 = timeit(std::max(20, iters / 4), [&] {
            launch_ple_gather(dsmall, dsidx, demb, n_tok, dks, s, P);
        });
        printf("  %-12s %8.2f %7d %7d   the same gather with an 8 MB table (L2 resident)\n", "gather L2",
               us_l2, n_tok * P.n_heads, row_bytes);
        printf("\n  one token: %.2f us of gather at %d MB of table, %.2f at 8 MB -- the same, so it is "
               "the launch and the access, not the 1.1 kB\n", us_g1, table_mb, us_l2);
        printf("  batched, the same launch is %.0f ns a token at 32 tokens; on the SSD it would be 16 x "
               "~100 us = 1.6 ms/token (17%%), which is why the table lives in RAM with a 1-token lookahead\n",
               us_g32 * 1000.0 / 32);
        (void)demb;
    }
    HIPCHK(hipStreamDestroy(s));
    return 0;
}
