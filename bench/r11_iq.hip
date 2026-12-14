// r11_iq: which decode, and which lanes per row, does the expert pack want?
//
// R19 measured that the real model's expert tensors are IQ-family (42.91 GB, 0.354 B/value),
// not Q4_K -- the format R16 benchmarked.  The cheapest IQ format to decode is IQ4_NL: the
// same 0.5625 B/value as Q4_K, but each nibble indexes a 16-entry table instead of being a
// scaled integer.  This bench times it against the same Q8 arm and the same Q4_K arm as R16,
// so the only difference is the decode.
//
// R20 timed one decode arm -- the LDS gather -- which lost to Q4_K by 35-40% on identical
// bytes.  This version times both arms side by side, and both lanes-per-row decompositions:
//
//   iq gather   lut[qs[j]] per value (LDS), float multiply-add      <- R20's arm
//   iq v_perm   V_PERM_B32 on the four table dwords, int8 sdot4      <- new
//   lpr 64      1 row per wave    lpr 32   2 rows per wave, 5-step reduction
//
//   ./build/r11_iq [rows] [K] [iters]
//
// Rows/K default to the expert gate|up shape (2304 x 2304) so the Q4_K number is R16's.
// The shapes worth running are the ones the real file has (R21: the tensors are
// blk.N.ffn_{gate,up}_exps = [2560,640] and ffn_down_exps = [640,2560]):
//   ./build/r11_iq 2304 2304 100     R16/R20 anchor, 72 blocks
//   ./build/r11_iq  640 2560  60     0.47 MB expert gate (or up) as shipped, 80 blocks
//   ./build/r11_iq 2560  640  60     0.92 MB expert down_proj as shipped, **20** blocks
//   ./build/r11_iq 6144 2560  30     R20's shape, 80 blocks
//   ./build/r11_iq 2560 6144  30     R20's "down_proj" -- not a shape in the file, 192 blocks
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <functional>
#include <string>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"      // WAVE, wave_sum, dot8_ilp4, the Q8 arm
#include "gfx906-qwen4/q4k.hpp"
#include "gfx906-qwen4/iq.hpp"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

int main(int argc, char ** argv) {
    const int rows  = argc > 1 ? atoi(argv[1]) : 2304;
    const int K     = argc > 2 ? atoi(argv[2]) : 2304;
    const int iters = argc > 3 ? atoi(argv[3]) : 200;
    if (K % QK8_0) { printf("K must be a multiple of %d\n", QK8_0); return 2; }
    const int nblk = K / QK8_0, nsuper = K / QK_K;
    // Q4_K's super-block is 256 values, so it only has an arm when K is a multiple of 256.
    // The model's expert down_proj is 2560 x 640 (16 blocks of 640 = 20 Q8 blocks, not a
    // multiple of 256) and it ships as IQ4_NL -- so that shape has no Q4_K arm at all.
    const bool have_q4 = (K % QK_K) == 0;
    // the Q8 SoA kernel's SLOTS contract is 128 blocks: above that there is no Q8 arm
    const bool have_q8 = nblk <= 2 * WAVE;
    if ((nblk + iq_lpr_for(nblk) - 1) / iq_lpr_for(nblk) > 3) {
        printf("nblk %d needs more than 3 slots at lpr %d\n", nblk, iq_lpr_for(nblk));
        return 2;
    }
    hipStream_t s; HIPCHK(hipStreamCreate(&s));
    printf("iq: %d rows x %d K, %d iq4_nl blocks (32 values each), %d q4_k super-blocks; "
           "shipped arm lpr %d (%d slots)\n", rows, K, nblk, nsuper, iq_lpr_for(nblk),
           (nblk + iq_lpr_for(nblk) - 1) / iq_lpr_for(nblk));

    // ---- host weights, packed three ways from the same floats
    std::vector<float> hrow(K);
    std::vector<iq4nl_block> hiq((size_t)rows * nblk);
    std::vector<q4k_block> hq4((size_t)rows * std::max(1, nsuper));
    std::vector<int8_t> hq8((size_t)rows * nblk * QK8_0);
    std::vector<__half> hd8((size_t)rows * nblk);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < K; ++i)
            hrow[i] = 0.5f * sinf((float)((r * 31 + i) % 10007) * 0.0013f);
        pack_q8_soa_row(hrow.data(), &hq8[(size_t)r * nblk * QK8_0], &hd8[(size_t)r * nblk], K);
        pack_iq4nl_row(hrow.data(), &hiq[(size_t)r * nblk], K);
        if (have_q4) pack_q4k_rows(hrow.data(), &hq4[(size_t)r * nsuper], nsuper);
    }

    void * diq; HIPCHK(hipMalloc(&diq, hiq.size() * sizeof(iq4nl_block)));
    void * dq4; HIPCHK(hipMalloc(&dq4, have_q4 ? hq4.size() * sizeof(q4k_block) : 16));
    int8_t * dq8; HIPCHK(hipMalloc(&dq8, hq8.size()));
    __half * dd8; HIPCHK(hipMalloc(&dd8, hd8.size() * sizeof(__half)));
    signed char * dks; HIPCHK(hipMalloc(&dks, 16));
    HIPCHK(hipMemcpy(dks, kvalues_iq4nl_h, 16, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(diq, hiq.data(), hiq.size() * sizeof(iq4nl_block), hipMemcpyHostToDevice));
    if (have_q4) HIPCHK(hipMemcpy(dq4, hq4.data(), hq4.size() * sizeof(q4k_block), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dq8, hq8.data(), hq8.size(), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dd8, hd8.data(), hd8.size() * sizeof(__half), hipMemcpyHostToDevice));

    int8_t * aq; __half * ad; float * out;
    HIPCHK(hipMalloc(&aq, (size_t)nblk * QK8_0));
    HIPCHK(hipMalloc(&ad, sizeof(__half) * nblk));
    HIPCHK(hipMalloc(&out, sizeof(float) * rows));
    std::vector<float> xa(K);
    std::vector<int8_t> xq((size_t)nblk * QK8_0);
    std::vector<__half> xd(nblk);
    for (int i = 0; i < K; ++i) xa[i] = 0.5f * cosf((float)(i * 7 % 4001) * 0.001f);
    pack_q8_soa_row(xa.data(), xq.data(), xd.data(), K);
    HIPCHK(hipMemcpy(aq, xq.data(), xq.size(), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(ad, xd.data(), xd.size() * sizeof(__half), hipMemcpyHostToDevice));

    // ---- the arms, as launches the reference check and the timer both use
    auto l_q4  = [&] { launch_gemv_q4k(dq4, aq, ad, out, rows, nblk, s); };
    auto l_q8  = [&] { launch_gemv_soa<1, true>(dq8, dd8, aq, ad, out, rows, nblk, s); };
    // an explicit (decode, lanes-per-row) arm for the GEMV and for the union.  lpr 32 needs
    // ceil(nblk/32) slots, which is 6 at nblk 192 -- not instantiated, so that arm is skipped.
    std::function<void()> gum[2][2], uum[2][2];       // [decode][lpr: 0 = 64, 1 = 32]
    bool have_arm[2] = { true, (nblk + (WAVE / 2) - 1) / (WAVE / 2) <= 3 };
    void * du_iq = nullptr; int2 * assign = nullptr; float * upart = nullptr;
    {
        float * dst = out;
        for (int dec = 0; dec < 2; ++dec)
            for (int l = 0; l < 2; ++l) {
                if (!have_arm[l]) continue;
                constexpr int LPRS[2] = { WAVE, WAVE / 2 };
                const int lpr = LPRS[l], slots = (nblk + lpr - 1) / lpr;
                const int key = slots * 10 + dec;      // slots 1..3
                if (l == 0) {
                    switch (key) {
                        case 10: gum[dec][l] = [&, dst] { launch_gemv_iq4nl_arm<1, 0, WAVE>(diq, aq, ad, dst, rows, nblk, s, dks); }; break;
                        case 11: gum[dec][l] = [&, dst] { launch_gemv_iq4nl_arm<1, 1, WAVE>(diq, aq, ad, dst, rows, nblk, s, dks); }; break;
                        case 20: gum[dec][l] = [&, dst] { launch_gemv_iq4nl_arm<2, 0, WAVE>(diq, aq, ad, dst, rows, nblk, s, dks); }; break;
                        case 21: gum[dec][l] = [&, dst] { launch_gemv_iq4nl_arm<2, 1, WAVE>(diq, aq, ad, dst, rows, nblk, s, dks); }; break;
                        case 30: gum[dec][l] = [&, dst] { launch_gemv_iq4nl_arm<3, 0, WAVE>(diq, aq, ad, dst, rows, nblk, s, dks); }; break;
                        case 31: gum[dec][l] = [&, dst] { launch_gemv_iq4nl_arm<3, 1, WAVE>(diq, aq, ad, dst, rows, nblk, s, dks); }; break;
                        default: break;
                    }
                } else {
                    switch (key) {
                        case 10: gum[dec][l] = [&, dst] { launch_gemv_iq4nl_arm<1, 0, WAVE / 2>(diq, aq, ad, dst, rows, nblk, s, dks); }; break;
                        case 11: gum[dec][l] = [&, dst] { launch_gemv_iq4nl_arm<1, 1, WAVE / 2>(diq, aq, ad, dst, rows, nblk, s, dks); }; break;
                        case 20: gum[dec][l] = [&, dst] { launch_gemv_iq4nl_arm<2, 0, WAVE / 2>(diq, aq, ad, dst, rows, nblk, s, dks); }; break;
                        case 21: gum[dec][l] = [&, dst] { launch_gemv_iq4nl_arm<2, 1, WAVE / 2>(diq, aq, ad, dst, rows, nblk, s, dks); }; break;
                        case 30: gum[dec][l] = [&, dst] { launch_gemv_iq4nl_arm<3, 0, WAVE / 2>(diq, aq, ad, dst, rows, nblk, s, dks); }; break;
                        case 31: gum[dec][l] = [&, dst] { launch_gemv_iq4nl_arm<3, 1, WAVE / 2>(diq, aq, ad, dst, rows, nblk, s, dks); }; break;
                        default: break;
                    }
                }
            }
    }

    // ---- smoke: every row against the CPU reference, every arm, on one launch each
    std::vector<float> got(rows), wiq(rows), wq4(rows), wq8(rows);
    float vmax = 0.f;
    for (int r = 0; r < rows; ++r) {
        wiq[r] = dot_iq4nl_q8_ref(&hiq[(size_t)r * nblk], xq.data(), xd.data(), nblk);
        wq4[r] = dot_q4k_q8_ref(&hq4[(size_t)r * nsuper], xq.data(), xd.data(), nblk);
        wq8[r] = dot_q8_soa_ref(&hq8[(size_t)r * nblk * QK8_0], &hd8[(size_t)r * nblk],
                                xq.data(), xd.data(), nblk);
        vmax = std::max(vmax, fabsf(wq8[r]));
    }
    auto err = [&](auto && launch, const std::vector<float> & want) {
        launch();
        HIPCHK(hipStreamSynchronize(s));
        HIPCHK(hipMemcpy(got.data(), out, sizeof(float) * rows, hipMemcpyDeviceToHost));
        float e = 0.f;
        for (int r = 0; r < rows; ++r)
            e = std::max(e, fabsf(got[r] - want[r]) / std::max(1e-3f, vmax));
        return e;
    };
    float e_iq[2][2], e_q4 = -1.f, e_q8 = -1.f;
    for (int dec = 0; dec < 2; ++dec)
        for (int l = 0; l < 2; ++l)
            e_iq[dec][l] = have_arm[l] ? err(gum[dec][l], wiq) : -1.f;
    auto es = [](float e) { static char b[16]; if (e < 0) return std::string("  (no arm)"); snprintf(b, 16, "%.1e", e); return std::string(b); };
    if (have_q4) e_q4 = err(l_q4, wq4);
    if (have_q8) e_q8 = err(l_q8, wq8);
    printf("  smoke        IQ4_NL gather lpr64 %s lpr32 %s | v_perm lpr64 %s lpr32 %s | Q4_K ",
           es(e_iq[0][0]).c_str(), es(e_iq[0][1]).c_str(), es(e_iq[1][0]).c_str(), es(e_iq[1][1]).c_str());
    if (have_q4) printf("%.1e", e_q4); else printf("n/a");
    printf(" | Q8 ");
    if (have_q8) printf("%.1e\n", e_q8);
    else printf("n/a (the Q8 kernel's SLOTS contract is 128 blocks, this shape is %d)\n", nblk);
    float worst = std::max(std::max(e_iq[0][0], e_iq[1][0]), std::max(e_iq[0][1], e_iq[1][1]));
    if (have_q4) worst = std::max(worst, e_q4);
    if (have_q8) worst = std::max(worst, e_q8);
    if (worst > 2e-3f) return 1;
    // the three packs hold the same numbers up to quantisation: how far apart are the rows?
    float e_iq8 = 0.f, e_iq4 = 0.f;
    for (int r = 0; r < rows; ++r) {
        e_iq8 = std::max(e_iq8, fabsf(wiq[r] - wq8[r]) / std::max(1e-3f, vmax));
        e_iq4 = std::max(e_iq4, fabsf(wiq[r] - wq4[r]) / std::max(1e-3f, vmax));
    }
    printf("  packs        IQ4_NL vs Q8 %.1e, IQ4_NL vs Q4_K %.1e (quantisation difference only)\n",
           e_iq8, e_iq4);

    // ---- time the arms: min of 3, because the boost clock moves a launch 10-25% (R5)
    auto timeit = [&](auto && fn) {
        fn(); HIPCHK(hipStreamSynchronize(s));
        double best = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            hipEvent_t a, b; HIPCHK(hipEventCreate(&a)); HIPCHK(hipEventCreate(&b));
            HIPCHK(hipEventRecord(a, s));
            for (int i = 0; i < iters; ++i) fn();
            HIPCHK(hipEventRecord(b, s));
            HIPCHK(hipEventSynchronize(b));
            float ms = 0; HIPCHK(hipEventElapsedTime(&ms, a, b));
            HIPCHK(hipEventDestroy(a)); HIPCHK(hipEventDestroy(b));
            best = std::min(best, (double)ms * 1e3 / iters);
        }
        return best;
    };
    const double b_iq = (double)rows * K * 18.0 / 32.0, b_q4 = (double)rows * K * 0.5625,
                 b_q8 = (double)rows * K * 1.0625;
    const double t_iq[2][2] = { { timeit(gum[0][0]), have_arm[1] ? timeit(gum[0][1]) : 0.0 },
                                { timeit(gum[1][0]), have_arm[1] ? timeit(gum[1][1]) : 0.0 } };
    const double t_q4 = have_q4 ? timeit(l_q4) : 0.0;
    const double t_q8 = have_q8 ? timeit(l_q8) : 0.0;
    printf("\n  gemv, %d rows x %d K (one expert projection):\n", rows, K);
    printf("  arm                      us/call    MB read    GB/s   vs Q8   vs Q4_K\n");
    auto row = [&](const char * name, double t, double b, bool has_q8, bool has_q4) {
        char q8[16] = "     n/a", q4[16] = "     n/a";
        if (has_q8 && t_q8 > 0) snprintf(q8, sizeof q8, "%7.2fx", t_q8 / t);
        if (has_q4 && t_q4 > 0) snprintf(q4, sizeof q4, "%7.2fx", t_q4 / t);
        printf("  %-24s %8.2f %9.1f %7.1f %8s %8s\n", name, t, b / 1e6, b / (t * 1e3), q8, q4);
    };
    if (have_q8) row("Q8 soa", t_q8, b_q8, false, false);
    else         printf("  %-24s      n/a   (SLOTS contract 128 blocks, shape is %d)\n", "Q8 soa", nblk);
    if (have_q4) row("Q4_K", t_q4, b_q4, have_q8, true);
    else         printf("  %-24s      n/a   (K %d is not a multiple of %d)\n", "Q4_K", K, QK_K);
    row("IQ4_NL gather lpr64", t_iq[0][0], b_iq, have_q8, have_q4);
    if (have_arm[1]) row("IQ4_NL gather lpr32", t_iq[0][1], b_iq, have_q8, have_q4);
    row("IQ4_NL v_perm lpr64", t_iq[1][0], b_iq, have_q8, have_q4);
    if (have_arm[1]) row("IQ4_NL v_perm lpr32", t_iq[1][1], b_iq, have_q8, have_q4);
    printf("  v_perm vs gather %.2fx (lpr64)", t_iq[0][0] / t_iq[1][0]);
    if (have_arm[1]) printf(", %.2fx (lpr32); lpr32 vs lpr64 %.2fx on v_perm",
                            t_iq[0][1] / t_iq[1][1], t_iq[1][0] / t_iq[1][1]);
    printf("\n");

    // ---- the union, which is where the expert path lives (R13: 584-620 GB/s on Q8 SoA,
    // and R19: 91% of Qwen's bytes are routed experts).  Simulate the top-10 of a routing:
    // 10 stacked slots, identity assign, one token.
    const int nassign = 10;
    HIPCHK(hipMalloc(&du_iq, (size_t)nassign * rows * nblk * sizeof(iq4nl_block)));
    void * du4; HIPCHK(hipMalloc(&du4, (size_t)nassign * rows * std::max(1, nsuper) * sizeof(q4k_block)));
    int8_t * du8; HIPCHK(hipMalloc(&du8, (size_t)nassign * rows * nblk * QK8_0));
    __half * dud8; HIPCHK(hipMalloc(&dud8, sizeof(__half) * (size_t)nassign * rows * nblk));
    for (int e = 0; e < nassign; ++e) {
        HIPCHK(hipMemcpy((uint8_t *)du_iq + (size_t)e * rows * nblk * sizeof(iq4nl_block), diq,
                         (size_t)rows * nblk * sizeof(iq4nl_block), hipMemcpyDeviceToDevice));
        if (have_q4) HIPCHK(hipMemcpy((uint8_t *)du4 + (size_t)e * rows * nsuper * sizeof(q4k_block), dq4,
                         (size_t)rows * nsuper * sizeof(q4k_block), hipMemcpyDeviceToDevice));
        HIPCHK(hipMemcpy(du8 + (size_t)e * rows * nblk * QK8_0, dq8, (size_t)rows * nblk * QK8_0,
                         hipMemcpyDeviceToDevice));
        HIPCHK(hipMemcpy(dud8 + (size_t)e * rows * nblk, dd8,
                         sizeof(__half) * (size_t)rows * nblk, hipMemcpyDeviceToDevice));
    }
    HIPCHK(hipMalloc(&assign, sizeof(int2) * nassign));
    {
        std::vector<int2> idn(nassign);
        for (int e = 0; e < nassign; ++e) idn[e] = make_int2(e, 0);
        HIPCHK(hipMemcpy(assign, idn.data(), sizeof(int2) * nassign, hipMemcpyHostToDevice));
    }
    HIPCHK(hipMalloc(&upart, sizeof(float) * (size_t)nassign * rows));
    // union arms: both decodes at the shipped lpr, plus v_perm at the other lpr
    auto mk_union = [&](int dec, int l) {
        const int lpr = l ? WAVE / 2 : WAVE, slots = (nblk + lpr - 1) / lpr;
        const int key = slots * 10 + dec;
        switch (l) {
            case 0:
                switch (key) {
                    case 10: return std::function<void()>([&] { launch_gemv_moe_union_iq4nl_arm<1, 0, WAVE>(du_iq, aq, ad, upart, assign, rows, nblk, nassign, s, dks); });
                    case 11: return std::function<void()>([&] { launch_gemv_moe_union_iq4nl_arm<1, 1, WAVE>(du_iq, aq, ad, upart, assign, rows, nblk, nassign, s, dks); });
                    case 20: return std::function<void()>([&] { launch_gemv_moe_union_iq4nl_arm<2, 0, WAVE>(du_iq, aq, ad, upart, assign, rows, nblk, nassign, s, dks); });
                    case 21: return std::function<void()>([&] { launch_gemv_moe_union_iq4nl_arm<2, 1, WAVE>(du_iq, aq, ad, upart, assign, rows, nblk, nassign, s, dks); });
                    case 30: return std::function<void()>([&] { launch_gemv_moe_union_iq4nl_arm<3, 0, WAVE>(du_iq, aq, ad, upart, assign, rows, nblk, nassign, s, dks); });
                    default: return std::function<void()>([&] { launch_gemv_moe_union_iq4nl_arm<3, 1, WAVE>(du_iq, aq, ad, upart, assign, rows, nblk, nassign, s, dks); });
                }
            default:
                switch (key) {
                    case 10: return std::function<void()>([&] { launch_gemv_moe_union_iq4nl_arm<1, 0, WAVE / 2>(du_iq, aq, ad, upart, assign, rows, nblk, nassign, s, dks); });
                    case 11: return std::function<void()>([&] { launch_gemv_moe_union_iq4nl_arm<1, 1, WAVE / 2>(du_iq, aq, ad, upart, assign, rows, nblk, nassign, s, dks); });
                    case 20: return std::function<void()>([&] { launch_gemv_moe_union_iq4nl_arm<2, 0, WAVE / 2>(du_iq, aq, ad, upart, assign, rows, nblk, nassign, s, dks); });
                    case 21: return std::function<void()>([&] { launch_gemv_moe_union_iq4nl_arm<2, 1, WAVE / 2>(du_iq, aq, ad, upart, assign, rows, nblk, nassign, s, dks); });
                    case 30: return std::function<void()>([&] { launch_gemv_moe_union_iq4nl_arm<3, 0, WAVE / 2>(du_iq, aq, ad, upart, assign, rows, nblk, nassign, s, dks); });
                    default: return std::function<void()>([&] { launch_gemv_moe_union_iq4nl_arm<3, 1, WAVE / 2>(du_iq, aq, ad, upart, assign, rows, nblk, nassign, s, dks); });
                }
        }
    };
    for (int dec = 0; dec < 2; ++dec)
        for (int l = 0; l < 2; ++l)
            if (have_arm[l]) uum[dec][l] = mk_union(dec, l);
    auto u_q4 = [&] { launch_gemv_moe_union_q4k(du4, aq, ad, upart, assign, rows, nblk, nassign, s); };
    auto u_q8 = [&] { launch_gemv_moe_union(du8, dud8, aq, ad, upart, assign, rows, nblk, nassign, s); };
    // union smoke: assignment 0 must reproduce the per-row reference of slot 0
    auto uerr = [&](auto && launch) {
        launch();
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> u(rows);
        HIPCHK(hipMemcpy(u.data(), upart, sizeof(float) * rows, hipMemcpyDeviceToHost));
        float e = 0.f;
        for (int r = 0; r < rows; ++r)
            e = std::max(e, fabsf(u[r] - wiq[r]) / std::max(1e-3f, vmax));
        return e;
    };
    float eu[2][2], euw = 0.f;
    for (int dec = 0; dec < 2; ++dec)
        for (int l = 0; l < 2; ++l) {
            eu[dec][l] = have_arm[l] ? uerr(uum[dec][l]) : -1.f;
            euw = std::max(euw, eu[dec][l]);
        }
    printf("\n  smoke union  gather lpr64 %s lpr32 %s | v_perm lpr64 %s lpr32 %s "
           "(assignment 0, %d rows)\n", es(eu[0][0]).c_str(), es(eu[0][1]).c_str(),
           es(eu[1][0]).c_str(), es(eu[1][1]).c_str(), rows);
    if (euw > 2e-3f) return 1;

    const double ub = (double)nassign * rows * K * 0.5625, ub8 = (double)nassign * rows * K * 1.0625;
    const double tu[2][2] = { { timeit(uum[0][0]), have_arm[1] ? timeit(uum[0][1]) : 0.0 },
                              { timeit(uum[1][0]), have_arm[1] ? timeit(uum[1][1]) : 0.0 } };
    const double tu4 = have_q4 ? timeit(u_q4) : 0.0;
    const double tu8 = have_q8 ? timeit(u_q8) : 0.0;
    printf("\n  union, %d experts x %d rows x %d K (one token, the expert path):\n", nassign, rows, K);
    printf("  arm                      us/call    MB read    GB/s   vs Q8   vs Q4_K\n");
    if (have_q8) row("Q8 soa", tu8, ub8, false, false);
    else         printf("  %-24s      n/a\n", "Q8 soa");
    if (have_q4) row("Q4_K", tu4, ub, have_q8, true);
    else         printf("  %-24s      n/a\n", "Q4_K");
    row("IQ4_NL gather lpr64", tu[0][0], ub, have_q8, have_q4);
    if (have_arm[1]) row("IQ4_NL gather lpr32", tu[0][1], ub, have_q8, have_q4);
    row("IQ4_NL v_perm lpr64", tu[1][0], ub, have_q8, have_q4);
    if (have_arm[1]) row("IQ4_NL v_perm lpr32", tu[1][1], ub, have_q8, have_q4);
    printf("  v_perm vs gather %.2fx (lpr64)", tu[0][0] / tu[1][0]);
    if (have_arm[1]) printf(", %.2fx (lpr32); lpr32 vs lpr64 %.2fx on v_perm",
                            tu[0][1] / tu[1][1], tu[1][0] / tu[1][1]);
    printf("\n");
    printf("\n  %d rows x %d: an expert projection is %.2f MB packed, %.2f MB as Q8 SoA\n",
           rows, K, b_q4 / 1e6, b_q8 / 1e6);
    return 0;
}
