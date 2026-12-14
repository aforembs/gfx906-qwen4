// r13_iq3: what the codebook family costs -- IQ3_XXS against the Q8 repack and IQ4_NL.
//
// R23 left one format question: 64% of the expert bytes are the gate|up tensors, all IQ2/IQ3_S
// family, and its instruction/byte arithmetic predicted 120-160 GB/s for them -- slower in time
// than the Q8 repack, 2.5x fewer bytes for the arena.  IQ3_XXS is the cheapest member of the
// family (a 1 KB grid of 4-value entries, 7 sign bits + parity, 0.3828 B/value), so it is the
// one that decides whether the family is affordable at all.
//
//   ./build/r13_iq3 [rows] [K] [iters]
//
// Rows/K default to the real gate|up shape (640 x 2560, 80 blocks).  K must be a multiple of 256
// because an IQ3_XXS block covers 256 values -- which is also why the model's K=640 down
// projection has no IQ3_XXS arm (it ships IQ4_NL and Q2_0 instead, R21/R23).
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
#include "gfx906-qwen4/iq.hpp"
#include "gfx906-qwen4/iq3xxs.hpp"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

int main(int argc, char ** argv) {
    const int rows  = argc > 1 ? atoi(argv[1]) : 640;
    const int K     = argc > 2 ? atoi(argv[2]) : 2560;
    const int iters = argc > 3 ? atoi(argv[3]) : 60;
    if (K % IQ3XXS_K) { printf("K must be a multiple of %d (IQ3_XXS blocks are 256 values)\n",
                           IQ3XXS_K); return 2; }
    const int nblk = K / QK8_0, n3 = K / IQ3XXS_K;
    hipStream_t s; HIPCHK(hipStreamCreate(&s));
    printf("iq3: %d rows x %d K, %d iq3_xxs blocks (256 values each), %d iq4_nl blocks\n",
           rows, K, n3, nblk);

    // ---- host weights, packed three ways from the same floats
    std::vector<float> hrow(K);
    std::vector<iq3xxs_block> h3((size_t)rows * n3);
    std::vector<iq4nl_block> hiq((size_t)rows * nblk);
    std::vector<int8_t> hq8((size_t)rows * nblk * QK8_0);
    std::vector<__half> hd8((size_t)rows * nblk);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < K; ++i)
            hrow[i] = 0.5f * sinf((float)((r * 31 + i) % 10007) * 0.0013f);
        pack_q8_soa_row(hrow.data(), &hq8[(size_t)r * nblk * QK8_0], &hd8[(size_t)r * nblk], K);
        pack_iq4nl_row(hrow.data(), &hiq[(size_t)r * nblk], K);
        pack_iq3xxs_row(hrow.data(), &h3[(size_t)r * n3], K);
    }

    void * d3; HIPCHK(hipMalloc(&d3, h3.size() * sizeof(iq3xxs_block)));
    void * diq; HIPCHK(hipMalloc(&diq, hiq.size() * sizeof(iq4nl_block)));
    int8_t * dq8; HIPCHK(hipMalloc(&dq8, hq8.size()));
    __half * dd8; HIPCHK(hipMalloc(&dd8, hd8.size() * sizeof(__half)));
    signed char * dks; HIPCHK(hipMalloc(&dks, 16));
    HIPCHK(hipMemcpy(dks, kvalues_iq4nl_h, 16, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(d3, h3.data(), h3.size() * sizeof(iq3xxs_block), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(diq, hiq.data(), hiq.size() * sizeof(iq4nl_block), hipMemcpyHostToDevice));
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

    auto l_q8 = [&] { launch_gemv_soa<1, true>(dq8, dd8, aq, ad, out, rows, nblk, s); };
    auto l_iq = [&] { launch_gemv_iq4nl<1>(diq, aq, ad, out, rows, nblk, s, dks); };
    auto l_3  = [&] { launch_gemv_iq3xxs(d3, aq, ad, out, rows, nblk, s); };

    // ---- smoke: every row against the CPU reference, every arm, one launch each
    std::vector<float> got(rows), w3(rows), wiq(rows), wq8(rows);
    float vmax = 0.f;
    for (int r = 0; r < rows; ++r) {
        w3[r]  = dot_iq3xxs_q8_ref(&h3[(size_t)r * n3], xq.data(), xd.data(), nblk);
        wiq[r] = dot_iq4nl_q8_ref(&hiq[(size_t)r * nblk], xq.data(), xd.data(), nblk);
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
    const float e3 = err(l_3, w3);
    const float e_iq = err(l_iq, wiq);
    const float e8 = err(l_q8, wq8);
    printf("  smoke        IQ3_XXS %.1e   IQ4_NL %.1e   Q8 %.1e   (worst of %d rows, rel. to |row| max)\n",
           e3, e_iq, e8, rows);
    if (e3 > 2e-3f || e_iq > 2e-3f || e8 > 2e-3f) return 1;
    // the three packs hold the same numbers up to quantisation: how far apart are the rows?
    float e38 = 0.f, e3iq = 0.f;
    for (int r = 0; r < rows; ++r) {
        e38  = std::max(e38, fabsf(w3[r] - wq8[r]) / std::max(1e-3f, vmax));
        e3iq = std::max(e3iq, fabsf(w3[r] - wiq[r]) / std::max(1e-3f, vmax));
    }
    printf("  packs        IQ3_XXS vs Q8 %.1e, IQ3_XXS vs IQ4_NL %.1e (quantisation difference only)\n",
           e38, e3iq);

    // ---- time: min of 3, the boost clock moves a launch 10-25% (R5)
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
    const double b3 = (double)rows * K * 98.0 / 256.0, b_iq = (double)rows * K * 18.0 / 32.0,
                 b_q8 = (double)rows * K * 1.0625;
    const double t3 = timeit(l_3), t_iq = timeit(l_iq), t_q8 = timeit(l_q8);
    printf("\n  gemv, %d rows x %d K (one expert projection):\n", rows, K);
    printf("  arm                      us/call    MB read    GB/s   vs Q8   vs IQ4_NL\n");
    auto row = [&](const char * name, double t, double b, bool has_iq) {
        char iq[16] = "     n/a";
        if (has_iq && t_iq > 0) snprintf(iq, sizeof iq, "%7.2fx", t_iq / t);
        printf("  %-24s %8.2f %9.1f %7.1f %7.2fx %10s\n", name, t, b / 1e6, b / (t * 1e3),
               t_q8 / t, iq);
    };
    row("Q8 soa", t_q8, b_q8, false);
    row("IQ4_NL v_perm", t_iq, b_iq, false);
    row("IQ3_XXS grid+signs", t3, b3, true);

    // ---- the union, 10 experts x one token: the shape the expert path actually runs
    const int nassign = 10;
    void * du3; HIPCHK(hipMalloc(&du3, (size_t)nassign * rows * n3 * sizeof(iq3xxs_block)));
    void * du_iq; HIPCHK(hipMalloc(&du_iq, (size_t)nassign * rows * nblk * sizeof(iq4nl_block)));
    int8_t * du8; HIPCHK(hipMalloc(&du8, (size_t)nassign * rows * nblk * QK8_0));
    __half * dud8; HIPCHK(hipMalloc(&dud8, sizeof(__half) * (size_t)nassign * rows * nblk));
    for (int e = 0; e < nassign; ++e) {
        HIPCHK(hipMemcpy((uint8_t *)du3 + (size_t)e * rows * n3 * sizeof(iq3xxs_block), d3,
                         (size_t)rows * n3 * sizeof(iq3xxs_block), hipMemcpyDeviceToDevice));
        HIPCHK(hipMemcpy((uint8_t *)du_iq + (size_t)e * rows * nblk * sizeof(iq4nl_block), diq,
                         (size_t)rows * nblk * sizeof(iq4nl_block), hipMemcpyDeviceToDevice));
        HIPCHK(hipMemcpy(du8 + (size_t)e * rows * nblk * QK8_0, dq8, (size_t)rows * nblk * QK8_0,
                         hipMemcpyDeviceToDevice));
        HIPCHK(hipMemcpy(dud8 + (size_t)e * rows * nblk, dd8,
                         sizeof(__half) * (size_t)rows * nblk, hipMemcpyDeviceToDevice));
    }
    int2 * assign; HIPCHK(hipMalloc(&assign, sizeof(int2) * nassign));
    {
        std::vector<int2> idn(nassign);
        for (int e = 0; e < nassign; ++e) idn[e] = make_int2(e, 0);
        HIPCHK(hipMemcpy(assign, idn.data(), sizeof(int2) * nassign, hipMemcpyHostToDevice));
    }
    float * upart; HIPCHK(hipMalloc(&upart, sizeof(float) * (size_t)nassign * rows));
    auto u3  = [&] { launch_gemv_moe_union_iq3xxs(du3, aq, ad, upart, assign, rows, nblk, nassign, s); };
    auto u_iq = [&] { launch_gemv_moe_union_iq4nl<1>(du_iq, aq, ad, upart, assign, rows, nblk,
                                                     nassign, s, dks); };
    auto u8  = [&] { launch_gemv_moe_union(du8, dud8, aq, ad, upart, assign, rows, nblk, nassign, s); };
    auto uerr = [&](auto && launch, const std::vector<float> & want) {
        launch();
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> u(rows);
        HIPCHK(hipMemcpy(u.data(), upart, sizeof(float) * rows, hipMemcpyDeviceToHost));
        float e = 0.f;
        for (int r = 0; r < rows; ++r)
            e = std::max(e, fabsf(u[r] - want[r]) / std::max(1e-3f, vmax));
        return e;
    };
    const float eu3 = uerr(u3, w3), euiq = uerr(u_iq, wiq);
    printf("\n  smoke union  IQ3_XXS %.1e   IQ4_NL %.1e   (assignment 0, %d rows)\n", eu3, euiq, rows);
    if (eu3 > 2e-3f || euiq > 2e-3f) return 1;

    const double ub = (double)nassign * rows * K * 0.5625, ub3 = (double)nassign * rows * K * 98.0 / 256.0,
                 ub8 = (double)nassign * rows * K * 1.0625;
    const double tu3 = timeit(u3), tuiq = timeit(u_iq), tu8 = timeit(u8);
    printf("\n  union, %d experts x %d rows x %d K (one token, the expert path):\n", nassign, rows, K);
    printf("  arm                      us/call    MB read    GB/s   vs Q8   vs IQ4_NL\n");
    printf("  %-24s %8.2f %9.1f %7.1f %7.2fx %10s\n", "Q8 soa", tu8, ub8 / 1e6, ub8 / (tu8 * 1e3),
           1.0, "n/a");
    printf("  %-24s %8.2f %9.1f %7.1f %7.2fx %10s\n", "IQ4_NL v_perm", tuiq, ub / 1e6,
           ub / (tuiq * 1e3), tu8 / tuiq, "1.00x");
    printf("  %-24s %8.2f %9.1f %7.1f %7.2fx %9.2fx\n", "IQ3_XXS grid+signs", tu3, ub3 / 1e6,
           ub3 / (tu3 * 1e3), tu8 / tu3, tuiq / tu3);
    printf("\n  IQ3_XXS vs Q8: %.2fx the bytes, %.2fx the time; vs IQ4_NL: %.2fx the bytes, %.2fx the time\n",
           b_q8 / b3, tu3 / tu8, b_iq / b3, tu3 / tuiq);
    printf("  %d rows x %d: an expert projection is %.2f MB as IQ3_XXS, %.2f as IQ4_NL, %.2f as Q8\n",
           rows, K, b3 / 1e6, b_iq / 1e6, b_q8 / 1e6);
    return 0;
}
