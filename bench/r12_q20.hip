// r12_q20: the other half of the expert down projection -- Q2_0 against IQ4_NL on the same rows.
//
// The 48 expert down tensors ship in two packs on one shape (2560 rows x 640 K, 20 blocks of 32
// values): 18 IQ4_NL at 0.5625 B/value (R21) and 30 Q2_0 at 0.2812 (R19).  That makes this the
// only clean A/B in the model: same rows, same K, same geometry, only the pack differs.  Q2_0
// carries no codebook and no signs -- value = d*(q-1) with q a 2-bit field -- so its decode is one
// 1 KB table lookup and one V_DOT4 per four values (include/gfx906-qwen4/q20.hpp).
//
//   ./build/r12_q20 [rows] [K] [iters]
//
// Rows/K default to the real down projection (2560 x 640).  The other shape worth running is the
// gate|up one (640 x 2560), where Q2_0 is not the shipped pack but the geometry is.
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
#include "gfx906-qwen4/q20.hpp"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

int main(int argc, char ** argv) {
    const int rows  = argc > 1 ? atoi(argv[1]) : 2560;
    const int K     = argc > 2 ? atoi(argv[2]) : 640;
    const int iters = argc > 3 ? atoi(argv[3]) : 60;
    if (K % QK2_0 || K % QK8_0) { printf("K must be a multiple of %d (Q2_0 blocks are 64 values)\n",
                                        QK2_0); return 2; }
    const int nblk = K / QK8_0, nq20 = K / QK2_0;
    hipStream_t s; HIPCHK(hipStreamCreate(&s));
    printf("q20: %d rows x %d K, %d iq4_nl blocks, %d q2_0 blocks (64 values each)\n",
           rows, K, nblk, nq20);
    if (nblk % Q2_0_PER_Q8) { printf("nblk %d is not a multiple of %d\n", nblk, (int)Q2_0_PER_Q8); return 2; }

    // ---- host weights, packed both ways from the same floats
    std::vector<float> hrow(K);
    std::vector<iq4nl_block> hiq((size_t)rows * nblk);
    std::vector<q20_block> hq20((size_t)rows * nq20);
    std::vector<int8_t> hq8((size_t)rows * nblk * QK8_0);
    std::vector<__half> hd8((size_t)rows * nblk);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < K; ++i)
            hrow[i] = 0.5f * sinf((float)((r * 31 + i) % 10007) * 0.0013f);
        pack_q8_soa_row(hrow.data(), &hq8[(size_t)r * nblk * QK8_0], &hd8[(size_t)r * nblk], K);
        pack_iq4nl_row(hrow.data(), &hiq[(size_t)r * nblk], K);
        pack_q20_row(hrow.data(), &hq20[(size_t)r * nq20], K);
    }

    void * diq; HIPCHK(hipMalloc(&diq, hiq.size() * sizeof(iq4nl_block)));
    void * dq20; HIPCHK(hipMalloc(&dq20, hq20.size() * sizeof(q20_block)));
    int8_t * dq8; HIPCHK(hipMalloc(&dq8, hq8.size()));
    __half * dd8; HIPCHK(hipMalloc(&dd8, hd8.size() * sizeof(__half)));
    signed char * dks; HIPCHK(hipMalloc(&dks, 16));
    HIPCHK(hipMemcpy(dks, kvalues_iq4nl_h, 16, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(diq, hiq.data(), hiq.size() * sizeof(iq4nl_block), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dq20, hq20.data(), hq20.size() * sizeof(q20_block), hipMemcpyHostToDevice));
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

    // ---- the arms
    auto l_q8  = [&] { launch_gemv_soa<1, true>(dq8, dd8, aq, ad, out, rows, nblk, s); };
    auto l_iq  = [&] { launch_gemv_iq4nl<1>(diq, aq, ad, out, rows, nblk, s, dks); };
    auto l_q20 = [&] { launch_gemv_q20(dq20, aq, ad, out, rows, nblk, s); };

    // ---- smoke: every row against the CPU reference, every arm, one launch each
    std::vector<float> got(rows), wiq(rows), wq20(rows), wq8(rows);
    float vmax = 0.f;
    for (int r = 0; r < rows; ++r) {
        wiq[r]  = dot_iq4nl_q8_ref(&hiq[(size_t)r * nblk], xq.data(), xd.data(), nblk);
        wq20[r] = dot_q20_q8_ref(&hq20[(size_t)r * nq20], xq.data(), xd.data(), nblk);
        wq8[r]  = dot_q8_soa_ref(&hq8[(size_t)r * nblk * QK8_0], &hd8[(size_t)r * nblk],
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
    const float e_q20 = err(l_q20, wq20);
    const float e_iq  = err(l_iq, wiq);
    const float e_q8  = err(l_q8, wq8);
    printf("  smoke        Q2_0 %.1e   IQ4_NL %.1e   Q8 %.1e   (worst of %d rows, rel. to |row| max)\n",
           e_q20, e_iq, e_q8, rows);
    if (e_q20 > 2e-3f || e_iq > 2e-3f || e_q8 > 2e-3f) return 1;
    // the three packs hold the same numbers up to quantisation: how far apart are the rows?
    float e20_8 = 0.f, e20_iq = 0.f;
    for (int r = 0; r < rows; ++r) {
        e20_8  = std::max(e20_8, fabsf(wq20[r] - wq8[r]) / std::max(1e-3f, vmax));
        e20_iq = std::max(e20_iq, fabsf(wq20[r] - wiq[r]) / std::max(1e-3f, vmax));
    }
    printf("  packs        Q2_0 vs Q8 %.1e, Q2_0 vs IQ4_NL %.1e (quantisation difference only)\n",
           e20_8, e20_iq);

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
    const double b_iq = (double)rows * K * 18.0 / 32.0, b_q20 = (double)rows * K * 0.28125,
                 b_q8 = (double)rows * K * 1.0625;
    const double t_q20 = timeit(l_q20), t_iq = timeit(l_iq), t_q8 = timeit(l_q8);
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
    row("Q2_0 table", t_q20, b_q20, true);

    // ---- the union, 10 experts x one token: the shape the expert path actually runs
    const int nassign = 10;
    void * du_iq; HIPCHK(hipMalloc(&du_iq, (size_t)nassign * rows * nblk * sizeof(iq4nl_block)));
    void * du20; HIPCHK(hipMalloc(&du20, (size_t)nassign * rows * nq20 * sizeof(q20_block)));
    int8_t * du8; HIPCHK(hipMalloc(&du8, (size_t)nassign * rows * nblk * QK8_0));
    __half * dud8; HIPCHK(hipMalloc(&dud8, sizeof(__half) * (size_t)nassign * rows * nblk));
    for (int e = 0; e < nassign; ++e) {
        HIPCHK(hipMemcpy((uint8_t *)du_iq + (size_t)e * rows * nblk * sizeof(iq4nl_block), diq,
                         (size_t)rows * nblk * sizeof(iq4nl_block), hipMemcpyDeviceToDevice));
        HIPCHK(hipMemcpy((uint8_t *)du20 + (size_t)e * rows * nq20 * sizeof(q20_block), dq20,
                         (size_t)rows * nq20 * sizeof(q20_block), hipMemcpyDeviceToDevice));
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
    auto u_iq  = [&] { launch_gemv_moe_union_iq4nl<1>(du_iq, aq, ad, upart, assign, rows, nblk,
                                                      nassign, s, dks); };
    auto u_q20 = [&] { launch_gemv_moe_union_q20(du20, aq, ad, upart, assign, rows, nblk,
                                                 nassign, s); };
    auto u_q8  = [&] { launch_gemv_moe_union(du8, dud8, aq, ad, upart, assign, rows, nblk, nassign, s); };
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
    const float eu20 = uerr(u_q20, wq20), euiq = uerr(u_iq, wiq);
    printf("\n  smoke union  Q2_0 %.1e   IQ4_NL %.1e   (assignment 0, %d rows)\n", eu20, euiq, rows);
    if (eu20 > 2e-3f || euiq > 2e-3f) return 1;

    const double ub = (double)nassign * rows * K * 0.5625, ub20 = (double)nassign * rows * K * 0.28125,
                 ub8 = (double)nassign * rows * K * 1.0625;
    const double tu20 = timeit(u_q20), tuiq = timeit(u_iq), tu8 = timeit(u_q8);
    printf("\n  union, %d experts x %d rows x %d K (one token, the expert path):\n", nassign, rows, K);
    printf("  arm                      us/call    MB read    GB/s   vs Q8   vs IQ4_NL\n");
    printf("  %-24s %8.2f %9.1f %7.1f %7.2fx %10s\n", "Q8 soa", tu8, ub8 / 1e6, ub8 / (tu8 * 1e3),
           tu8 / tu8, "n/a");
    printf("  %-24s %8.2f %9.1f %7.1f %7.2fx %10s\n", "IQ4_NL v_perm", tuiq, ub / 1e6,
           ub / (tuiq * 1e3), tu8 / tuiq, "1.00x");
    printf("  %-24s %8.2f %9.1f %7.1f %7.2fx %9.2fx\n", "Q2_0 table", tu20, ub20 / 1e6,
           ub20 / (tu20 * 1e3), tu8 / tu20, tuiq / tu20);
    printf("\n  Q2_0 vs IQ4_NL: %.2fx the bytes, %.2fx the time, %.2fx per byte\n",
           b_iq / b_q20, tuiq / tu20, (tuiq / tu20) / (b_iq / b_q20));
    printf("  %d rows x %d: an expert projection is %.2f MB as Q2_0, %.2f as IQ4_NL, %.2f as Q8\n",
           rows, K, b_q20 / 1e6, b_iq / 1e6, b_q8 / 1e6);
    return 0;
}
