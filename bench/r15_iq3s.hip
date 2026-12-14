// r15_iq3s: the whole gate|up family on one shape -- all five shipped packs against Q8.
//
// The shipped gate|up mix is 34% IQ3_S, 21% IQ2_S, 18% IQ2_XS, 14% IQ2_XXS, 14% IQ3_XXS by bytes,
// so R26's tier table had to *model* most of it from two measured members.  Three of the five now
// have kernels: IQ2_XXS (R25), IQ3_XXS (R24) and IQ3_S here.  IQ3_S is the odd one out on paper --
// a 2 KB grid and a 9th index bit, but no parity recovery and one sign read per 8 values -- so it
// is predicted to be the *fastest* of the three despite carrying 12-67% more bytes than the XXS
// forms.  That is the claim being tested.
//
//   ./build/r15_iq3s [rows] [K] [iters]
//
// Rows/K default to the real gate|up shape (640 x 2560, 80 blocks).  K must be a multiple of 256
// because both blocks cover 256 values -- which is also why the model's K=640 down projection has
// no arm here (it ships IQ4_NL and Q2_0 instead, R21/R23).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <functional>
#include <string>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"      // WAVE, wave_sum, dot8_ilp4, the Q8 arm
#include "gfx906-qwen4/iq.hpp"
#include "gfx906-qwen4/iq3xxs.hpp"
#include "gfx906-qwen4/iq2xxs.hpp"
#include "gfx906-qwen4/iq3s.hpp"
#include "gfx906-qwen4/iq2xs.hpp"
#include "gfx906-qwen4/iq2s.hpp"

using namespace gfx906_qwen4;

// R50: device-side repacks for the fix the ablation ladder points at.  The first gives every sub-block a
// real scale nibble pair (the bench packer leaves them zero, which would hide an indexing slip); the
// second splits the 74 B ggml layout into 72 B of index words plus a row-major scale array, so a lane
// fetches its scale byte in the same line as its neighbours instead of a second 64-byte cache line.
static __global__ void k_patch_iq2xs_scales(iq2xs_block * W, int nblk8) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;      // one thread per 256-value block
    if (i >= nblk8) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) W[i].scales[j] = (uint8_t)(0x2D * (i + j) + 0x13);
}

static __global__ void k_repack_iq2xs_soa(const iq2xs_block * __restrict__ W,
                                          iq2xs_q72 * __restrict__ D, uint8_t * __restrict__ S,
                                          int nblk8) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;      // one thread per 256-value block
    if (i >= nblk8) return;
    const iq2xs_block & b = W[i];
    D[i].d = b.d;
    D[i].pad0[0] = D[i].pad0[1] = D[i].pad0[2] = 0;
    const uint32_t * sw = (const uint32_t *)b.qs;
    uint32_t * dw = (uint32_t *)D[i].qs;
#pragma unroll
    for (int w = 0; w < 16; ++w) dw[w] = sw[w];
#pragma unroll
    for (int j = 0; j < 8; ++j) S[(size_t)i * 8 + j] = b.scales[j];
}

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

int main(int argc, char ** argv) {
    const int rows  = argc > 1 ? atoi(argv[1]) : 640;
    const int K     = argc > 2 ? atoi(argv[2]) : 2560;
    const int iters = argc > 3 ? atoi(argv[3]) : 60;
    if (K % IQ3XXS_K || K % IQ2XXS_K || K % IQ3S_K) {
        printf("K must be a multiple of %d (every block here is 256 values)\n", IQ3XXS_K); return 2; }
    const int nblk = K / QK8_0, n3 = K / IQ3XXS_K;
    hipStream_t s; HIPCHK(hipStreamCreate(&s));
    printf("iq3s: %d rows x %d K, %d blocks of 256 values, %d iq4_nl blocks\n", rows, K, n3, nblk);

    // ---- host weights, packed three ways from the same floats
    std::vector<float> hrow(K);
    std::vector<iq3xxs_block> h3((size_t)rows * n3);
    std::vector<iq2xxs_block> h2((size_t)rows * n3);
    std::vector<iq3s_block> hs((size_t)rows * n3);
    std::vector<iq2xs_block> hx((size_t)rows * n3);
    std::vector<iq2s_block> hq((size_t)rows * n3);
    std::vector<iq4nl_block> hiq((size_t)rows * nblk);
    std::vector<int8_t> hq8((size_t)rows * nblk * QK8_0);
    std::vector<__half> hd8((size_t)rows * nblk);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < K; ++i)
            hrow[i] = 0.5f * sinf((float)((r * 31 + i) % 10007) * 0.0013f);
        pack_q8_soa_row(hrow.data(), &hq8[(size_t)r * nblk * QK8_0], &hd8[(size_t)r * nblk], K);
        pack_iq4nl_row(hrow.data(), &hiq[(size_t)r * nblk], K);
        pack_iq3xxs_row(hrow.data(), &h3[(size_t)r * n3], K);
        pack_iq2xxs_row(hrow.data(), &h2[(size_t)r * n3], K);
        pack_iq3s_row(hrow.data(), &hs[(size_t)r * n3], K);
        pack_iq2xs_row(hrow.data(), &hx[(size_t)r * n3], K);
        pack_iq2s_row(hrow.data(), &hq[(size_t)r * n3], K);
    }

    void * d3; HIPCHK(hipMalloc(&d3, h3.size() * sizeof(iq3xxs_block)));
    void * d2; HIPCHK(hipMalloc(&d2, h2.size() * sizeof(iq2xxs_block)));
    void * ds; HIPCHK(hipMalloc(&ds, hs.size() * sizeof(iq3s_block)));
    void * dx; HIPCHK(hipMalloc(&dx, hx.size() * sizeof(iq2xs_block)));
    void * dq2; HIPCHK(hipMalloc(&dq2, hq.size() * sizeof(iq2s_block)));
    void * diq; HIPCHK(hipMalloc(&diq, hiq.size() * sizeof(iq4nl_block)));
    int8_t * dq8; HIPCHK(hipMalloc(&dq8, hq8.size()));
    __half * dd8; HIPCHK(hipMalloc(&dd8, hd8.size() * sizeof(__half)));
    signed char * dks; HIPCHK(hipMalloc(&dks, 16));
    HIPCHK(hipMemcpy(dks, kvalues_iq4nl_h, 16, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(d3, h3.data(), h3.size() * sizeof(iq3xxs_block), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(d2, h2.data(), h2.size() * sizeof(iq2xxs_block), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(ds, hs.data(), hs.size() * sizeof(iq3s_block), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(iq2xs_block), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dq2, hq.data(), hq.size() * sizeof(iq2s_block), hipMemcpyHostToDevice));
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
    auto l_2  = [&] { launch_gemv_iq2xxs(d2, aq, ad, out, rows, nblk, s); };
    auto l_s  = [&] { launch_gemv_iq3s(ds, aq, ad, out, rows, nblk, s); };
    auto l_x  = [&] { launch_gemv_iq2xs(dx, aq, ad, out, rows, nblk, s); };
    auto l_q2 = [&] { launch_gemv_iq2s(dq2, aq, ad, out, rows, nblk, s); };

    // ---- smoke: every row against the CPU reference, every arm, one launch each
    std::vector<float> got(rows), w3(rows), w2(rows), ws(rows), wx(rows), wq2(rows), wiq(rows), wq8(rows);
    float vmax = 0.f;
    for (int r = 0; r < rows; ++r) {
        w3[r]  = dot_iq3xxs_q8_ref(&h3[(size_t)r * n3], xq.data(), xd.data(), nblk);
        w2[r]  = dot_iq2xxs_q8_ref(&h2[(size_t)r * n3], xq.data(), xd.data(), nblk);
        ws[r]  = dot_iq3s_q8_ref(&hs[(size_t)r * n3], xq.data(), xd.data(), nblk);
        wx[r]  = dot_iq2xs_q8_ref(&hx[(size_t)r * n3], xq.data(), xd.data(), nblk);
        wq2[r] = dot_iq2s_q8_ref(&hq[(size_t)r * n3], xq.data(), xd.data(), nblk);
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
    const float es = err(l_s, ws);
    const float ex = err(l_x, wx);
    const float eq2 = err(l_q2, wq2);
    const float e2 = err(l_2, w2);
    const float e3 = err(l_3, w3);
    const float e_iq = err(l_iq, wiq);
    const float e8 = err(l_q8, wq8);
    printf("  smoke        IQ2_S %.1e   IQ2_XS %.1e   IQ3_S %.1e   IQ2_XXS %.1e   IQ3_XXS %.1e   "
           "IQ4_NL %.1e   Q8 %.1e\n", eq2, ex, es, e2, e3, e_iq, e8);
    if (eq2 > 2e-3f || ex > 2e-3f || es > 2e-3f || e2 > 2e-3f || e3 > 2e-3f || e_iq > 2e-3f ||
        e8 > 2e-3f) return 1;
    // the three packs hold the same numbers up to quantisation: how far apart are the rows?
    float e28 = 0.f, e23 = 0.f;
    for (int r = 0; r < rows; ++r) {
        e28 = std::max(e28, fabsf(w2[r] - wq8[r]) / std::max(1e-3f, vmax));
        e23 = std::max(e23, fabsf(w2[r] - w3[r]) / std::max(1e-3f, vmax));
    }
    printf("  packs        IQ2_XXS vs Q8 %.1e, IQ2_XXS vs IQ3_XXS %.1e (quantisation difference only)\n",
           e28, e23);
    (void)0;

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
    const double bs = (double)rows * K * 110.0 / 256.0;
    const double b2 = (double)rows * K * 66.0 / 256.0, b3 = (double)rows * K * 98.0 / 256.0,
                 b_iq = (double)rows * K * 18.0 / 32.0, b_q8 = (double)rows * K * 1.0625;
    const double bxs = (double)rows * K * 74.0 / 256.0, bq2 = (double)rows * K * 82.0 / 256.0;
    const double ts = timeit(l_s), tx = timeit(l_x), tq2 = timeit(l_q2);
    const double t2 = timeit(l_2), t3 = timeit(l_3), t_iq = timeit(l_iq), t_q8 = timeit(l_q8);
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
    row("IQ2_XXS grid+signs", t2, b2, true);
    row("IQ3_S grid+signs", ts, bs, true);
    row("IQ2_XS grid+signs", tx, bxs, true);
    row("IQ2_S grid+signs", tq2, bq2, true);

    // ---- the union, 10 experts x one token: the shape the expert path actually runs
    const int nassign = 10;
    void * du3; HIPCHK(hipMalloc(&du3, (size_t)nassign * rows * n3 * sizeof(iq3xxs_block)));
    void * du2; HIPCHK(hipMalloc(&du2, (size_t)nassign * rows * n3 * sizeof(iq2xxs_block)));
    void * dus; HIPCHK(hipMalloc(&dus, (size_t)nassign * rows * n3 * sizeof(iq3s_block)));
    void * dux; HIPCHK(hipMalloc(&dux, (size_t)nassign * rows * n3 * sizeof(iq2xs_block)));
    void * duq2; HIPCHK(hipMalloc(&duq2, (size_t)nassign * rows * n3 * sizeof(iq2s_block)));
    void * du_iq; HIPCHK(hipMalloc(&du_iq, (size_t)nassign * rows * nblk * sizeof(iq4nl_block)));
    int8_t * du8; HIPCHK(hipMalloc(&du8, (size_t)nassign * rows * nblk * QK8_0));
    __half * dud8; HIPCHK(hipMalloc(&dud8, sizeof(__half) * (size_t)nassign * rows * nblk));
    for (int e = 0; e < nassign; ++e) {
        HIPCHK(hipMemcpy((uint8_t *)du3 + (size_t)e * rows * n3 * sizeof(iq3xxs_block), d3,
                         (size_t)rows * n3 * sizeof(iq3xxs_block), hipMemcpyDeviceToDevice));
        HIPCHK(hipMemcpy((uint8_t *)du2 + (size_t)e * rows * n3 * sizeof(iq2xxs_block), d2,
                         (size_t)rows * n3 * sizeof(iq2xxs_block), hipMemcpyDeviceToDevice));
        HIPCHK(hipMemcpy((uint8_t *)dus + (size_t)e * rows * n3 * sizeof(iq3s_block), ds,
                         (size_t)rows * n3 * sizeof(iq3s_block), hipMemcpyDeviceToDevice));
        HIPCHK(hipMemcpy((uint8_t *)dux + (size_t)e * rows * n3 * sizeof(iq2xs_block), dx,
                         (size_t)rows * n3 * sizeof(iq2xs_block), hipMemcpyDeviceToDevice));
        HIPCHK(hipMemcpy((uint8_t *)duq2 + (size_t)e * rows * n3 * sizeof(iq2s_block), dq2,
                         (size_t)rows * n3 * sizeof(iq2s_block), hipMemcpyDeviceToDevice));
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
    auto u2  = [&] { launch_gemv_moe_union_iq2xxs(du2, aq, ad, upart, assign, rows, nblk, nassign, s); };
    auto us  = [&] { launch_gemv_moe_union_iq3s(dus, aq, ad, upart, assign, rows, nblk, nassign, s); };
    auto ux  = [&] { launch_gemv_moe_union_iq2xs(dux, aq, ad, upart, assign, rows, nblk, nassign, s); };
    auto uq2 = [&] { launch_gemv_moe_union_iq2s(duq2, aq, ad, upart, assign, rows, nblk, nassign, s); };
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
    const float eux = uerr(ux, wx), euq2 = uerr(uq2, wq2);
    const float eus = uerr(us, ws), eu2 = uerr(u2, w2), eu3 = uerr(u3, w3), euiq = uerr(u_iq, wiq);
    printf("\n  smoke union  IQ2_S %.1e   IQ2_XS %.1e   IQ3_S %.1e   IQ2_XXS %.1e   IQ3_XXS %.1e   "
           "IQ4_NL %.1e\n", euq2, eux, eus, eu2, eu3, euiq);
    if (euq2 > 2e-3f || eux > 2e-3f || eus > 2e-3f || eu2 > 2e-3f || eu3 > 2e-3f || euiq > 2e-3f) return 1;

    const double ub = (double)nassign * rows * K * 0.5625, ub3 = (double)nassign * rows * K * 98.0 / 256.0,
                 ub2 = (double)nassign * rows * K * 66.0 / 256.0, ub8 = (double)nassign * rows * K * 1.0625;
    const double ubs = (double)nassign * rows * K * 110.0 / 256.0;
    const double ubxs = (double)nassign * rows * K * 74.0 / 256.0;
    const double ubq2 = (double)nassign * rows * K * 82.0 / 256.0;
    const double tus = timeit(us), tux = timeit(ux), tuq2 = timeit(uq2);
    const double tu2 = timeit(u2), tu3 = timeit(u3), tuiq = timeit(u_iq), tu8 = timeit(u8);
    printf("\n  union, %d experts x %d rows x %d K (one token, the expert path):\n", nassign, rows, K);
    printf("  arm                      us/call    MB read    GB/s   vs Q8   vs IQ4_NL\n");
    printf("  %-24s %8.2f %9.1f %7.1f %7.2fx %10s\n", "Q8 soa", tu8, ub8 / 1e6, ub8 / (tu8 * 1e3),
           1.0, "n/a");
    printf("  %-24s %8.2f %9.1f %7.1f %7.2fx %10s\n", "IQ4_NL v_perm", tuiq, ub / 1e6,
           ub / (tuiq * 1e3), tu8 / tuiq, "1.00x");
    printf("  %-24s %8.2f %9.1f %7.1f %7.2fx %9.2fx\n", "IQ3_XXS grid+signs", tu3, ub3 / 1e6,
           ub3 / (tu3 * 1e3), tu8 / tu3, tuiq / tu3);
    printf("  %-24s %8.2f %9.1f %7.1f %7.2fx %9.2fx\n", "IQ2_XXS grid+signs", tu2, ub2 / 1e6,
           ub2 / (tu2 * 1e3), tu8 / tu2, tuiq / tu2);
    printf("  %-24s %8.2f %9.1f %7.1f %7.2fx %9.2fx\n", "IQ3_S grid+signs", tus, ubs / 1e6,
           ubs / (tus * 1e3), tu8 / tus, tuiq / tus);
    printf("  %-24s %8.2f %9.1f %7.1f %7.2fx %9.2fx\n", "IQ2_XS grid+signs", tux, ubxs / 1e6,
           ubxs / (tux * 1e3), tu8 / tux, tuiq / tux);
    printf("  %-24s %8.2f %9.1f %7.1f %7.2fx %9.2fx\n", "IQ2_S grid+signs", tuq2, ubq2 / 1e6,
           ubq2 / (tuq2 * 1e3), tu8 / tuq2, tuiq / tuq2);
    printf("\n  IQ2_XXS vs IQ3_XXS: %.2fx the bytes, %.2fx the time (%.2fx per byte)\n",
           b3 / b2, tu2 / tu3, (tu2 / tu3) / (b3 / b2));
    printf("  IQ2_XXS vs Q8:      %.2fx the bytes, %.2fx the time\n", b_q8 / b2, tu2 / tu8);
    printf("  IQ3_S  vs Q8:       %.2fx the bytes, %.2fx the time; vs IQ3_XXS %.2fx time / %.2fx bytes\n",
           b_q8 / bs, tus / tu8, tu3 / tus, bs / b3);
    printf("  %d rows x %d: an expert projection is %.2f MB as IQ2_XXS, %.2f as IQ3_XXS, %.2f as Q8\n",
           rows, K, b2 / 1e6, b3 / 1e6, b_q8 / 1e6);

    // ---- R49: R30's open question.  IQ2_XS decodes at 110-116 GB/s, 1.5-1.7x behind IQ2_XXS for
    // less work per byte, and R30 left two candidate causes untested: (1) the 16-bit index+sign
    // words sit at byte offset 2 of a 74-byte block, so they are 2-byte loads at 2-byte-aligned
    // addresses whose alignment flips with the block parity and cannot be widened; (2) the 512-entry
    // grid's LDS gather conflicts.  Both are testable with the engine's own freedom to repack: pad
    // the block to 76 B (qs dword-aligned) or 80 B (qword-aligned), and pad the grid's LDS entries
    // to a 3-dword stride.  Every arm must produce the same bits as the layout the engine uses
    // today, so what changes is the instruction stream and nothing else.
    {
        std::vector<iq2xs_block4> hx4(hx.size());
        std::vector<iq2xs_block8> hx8(hx.size());
        for (size_t i = 0; i < hx.size(); ++i) {           // copy, do not re-pack: same 16-bit words
            hx4[i].d = hx[i].d; hx4[i].pad0 = 0;
            for (int q = 0; q < 32; ++q) hx4[i].qs[q] = hx[i].qs[q];
            for (int q = 0; q < 8; ++q) hx4[i].scales[q] = hx[i].scales[q];
            hx8[i].d = hx[i].d;
            hx8[i].pad0[0] = hx8[i].pad0[1] = hx8[i].pad0[2] = 0;
            for (int q = 0; q < 32; ++q) hx8[i].qs[q] = hx[i].qs[q];
            for (int q = 0; q < 8; ++q) hx8[i].scales[q] = hx[i].scales[q];
        }
        void * dx4, * dx8;
        HIPCHK(hipMalloc(&dx4, hx4.size() * sizeof(iq2xs_block4)));
        HIPCHK(hipMalloc(&dx8, hx8.size() * sizeof(iq2xs_block8)));
        HIPCHK(hipMemcpy(dx4, hx4.data(), hx4.size() * sizeof(iq2xs_block4), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(dx8, hx8.data(), hx8.size() * sizeof(iq2xs_block8), hipMemcpyHostToDevice));
        float * outx; HIPCHK(hipMalloc(&outx, sizeof(float) * rows));
        auto g74 = [&] { launch_gemv_iq2xs(dx,  aq, ad, outx, rows, nblk, s); };
        auto g74b = [&] { launch_gemv_iq2xs<iq2xs_block, 3>(dx, aq, ad, outx, rows, nblk, s); };
        auto g76 = [&] { launch_gemv_iq2xs<iq2xs_block4, 2>(dx4, aq, ad, outx, rows, nblk, s); };
        auto g76b = [&] { launch_gemv_iq2xs<iq2xs_block4, 3>(dx4, aq, ad, outx, rows, nblk, s); };
        auto g80 = [&] { launch_gemv_iq2xs<iq2xs_block8, 2>(dx8, aq, ad, outx, rows, nblk, s); };
        auto g80b = [&] { launch_gemv_iq2xs<iq2xs_block8, 3>(dx8, aq, ad, outx, rows, nblk, s); };
        const char * xn[6] = {"IQ2_XS 74 B word", "IQ2_XS 74 B gs3", "IQ2_XS 76 B dword",
                              "IQ2_XS 76 B dword gs3", "IQ2_XS 80 B qword", "IQ2_XS 80 B qword gs3"};
        const std::function<void()> xg[6] = {g74, g74b, g76, g76b, g80, g80b};
        std::vector<float> ref74(rows);
        g74(); HIPCHK(hipStreamSynchronize(s));
        HIPCHK(hipMemcpy(ref74.data(), outx, sizeof(float) * rows, hipMemcpyDeviceToHost));
        int xbad = 0;
        for (int i = 0; i < 6; ++i) {
            HIPCHK(hipMemset(outx, 0, sizeof(float) * rows));
            xg[i](); HIPCHK(hipStreamSynchronize(s));
            std::vector<float> gotx(rows);
            HIPCHK(hipMemcpy(gotx.data(), outx, sizeof(float) * rows, hipMemcpyDeviceToHost));
            xbad += (memcmp(gotx.data(), ref74.data(), sizeof(float) * rows) != 0);
        }
        printf("\n  R49: the index load and the grid gather (all arms bit-identical to the 74 B arm: "
               "%s)\n", xbad ? "SOME DIFFER" : "yes");
        printf("  arm                      us/call    MB read    GB/s   vs the 74 B arm\n");
        const double bb[6] = {bxs, bxs, bxs * 76.0 / 74.0, bxs * 76.0 / 74.0, bxs * 80.0 / 74.0,
                              bxs * 80.0 / 74.0};
        double xt[6] = {0, 0, 0, 0, 0, 0};
        for (int pass = 0; pass < 5; ++pass) {
            for (int i = 0; i < 6; ++i) {
                const double t = timeit(xg[i]);
                if (pass == 0 || t < xt[i]) xt[i] = t;
            }
        }
        for (int i = 0; i < 6; ++i)
            printf("  %-24s %8.2f %9.1f %7.1f %11.2fx\n", xn[i], xt[i], bb[i] / 1e6,
                   bb[i] / (xt[i] * 1e3), xt[0] / xt[i]);

        // the union, same six arms -- the shape the expert path actually runs
        void * dux4, * dux8;
        HIPCHK(hipMalloc(&dux4, (size_t)nassign * rows * n3 * sizeof(iq2xs_block4)));
        HIPCHK(hipMalloc(&dux8, (size_t)nassign * rows * n3 * sizeof(iq2xs_block8)));
        for (int e = 0; e < nassign; ++e) {
            HIPCHK(hipMemcpy((uint8_t *)dux4 + (size_t)e * rows * n3 * sizeof(iq2xs_block4), dx4,
                             (size_t)rows * n3 * sizeof(iq2xs_block4), hipMemcpyDeviceToDevice));
            HIPCHK(hipMemcpy((uint8_t *)dux8 + (size_t)e * rows * n3 * sizeof(iq2xs_block8), dx8,
                             (size_t)rows * n3 * sizeof(iq2xs_block8), hipMemcpyDeviceToDevice));
        }
        auto u74 = [&] { launch_gemv_moe_union_iq2xs(dux, aq, ad, upart, assign, rows, nblk, nassign,
                                                     s); };
        auto u74b = [&] { launch_gemv_moe_union_iq2xs<iq2xs_block, 3>(dux, aq, ad, upart, assign, rows,
                                                                      nblk, nassign, s); };
        auto u76 = [&] { launch_gemv_moe_union_iq2xs<iq2xs_block4, 2>(dux4, aq, ad, upart, assign,
                                                                      rows, nblk, nassign, s); };
        auto u76b = [&] { launch_gemv_moe_union_iq2xs<iq2xs_block4, 3>(dux4, aq, ad, upart, assign,
                                                                       rows, nblk, nassign, s); };
        auto u80 = [&] { launch_gemv_moe_union_iq2xs<iq2xs_block8, 2>(dux8, aq, ad, upart, assign,
                                                                      rows, nblk, nassign, s); };
        auto u80b = [&] { launch_gemv_moe_union_iq2xs<iq2xs_block8, 3>(dux8, aq, ad, upart, assign,
                                                                       rows, nblk, nassign, s); };
        const std::function<void()> xu[6] = {u74, u74b, u76, u76b, u80, u80b};
        std::vector<float> uref((size_t)nassign * rows);
        u74(); HIPCHK(hipStreamSynchronize(s));
        HIPCHK(hipMemcpy(uref.data(), upart, sizeof(float) * uref.size(), hipMemcpyDeviceToHost));
        int ubad = 0;
        for (int i = 0; i < 6; ++i) {
            HIPCHK(hipMemset(upart, 0, sizeof(float) * uref.size()));
            xu[i](); HIPCHK(hipStreamSynchronize(s));
            std::vector<float> gotu(uref.size());
            HIPCHK(hipMemcpy(gotu.data(), upart, sizeof(float) * gotu.size(), hipMemcpyDeviceToHost));
            ubad += (memcmp(gotu.data(), uref.data(), sizeof(float) * uref.size()) != 0);
        }
        double ut[6] = {0, 0, 0, 0, 0, 0};
        for (int pass = 0; pass < 5; ++pass) {
            for (int i = 0; i < 6; ++i) {
                const double t = timeit(xu[i]);
                if (pass == 0 || t < ut[i]) ut[i] = t;
            }
        }
        const double ubb[6] = {ubxs, ubxs, ubxs * 76.0 / 74.0, ubxs * 76.0 / 74.0,
                               ubxs * 80.0 / 74.0, ubxs * 80.0 / 74.0};
        for (int i = 0; i < 6; ++i)
            printf("  %-24s %8.2f %9.1f %7.1f %11.2fx   (union)\n", xn[i], ut[i], ubb[i] / 1e6,
                   ubb[i] / (ut[i] * 1e3), ut[0] / ut[i]);
        printf("  the union arms are bit-identical to the 74 B arm: %s\n",
               ubad ? "NO -- see above" : "yes");

        // R30's second candidate was not the stride but the *distribution*: "the gather pattern my
        // crude nearest-entry packer produces for the 512-entry grid conflicts in LDS where the others
        // do not".  Two measurements settle it without another kernel: how skewed the packer's index
        // stream actually is, and what the same kernels cost on a uniform-random index stream.
        {
            std::vector<int> hist(iq2xs_GRID, 0);
            long nidx = 0;
            for (size_t i = 0; i < hx.size(); ++i)
                for (int q = 0; q < 32; ++q) { ++hist[hx[i].qs[q] & 511]; ++nidx; }
            int used = 0, top = 0;
            for (int g = 0; g < iq2xs_GRID; ++g) {
                used += hist[g] > 0;
                top = std::max(top, hist[g]);
            }
            printf("  the packer's index stream: %ld reads, %d/%d grid entries used, the hottest one "
                   "%.1f%% of them\n", nidx, used, iq2xs_GRID, 100.0 * top / (double)nidx);
            // the control: the same layouts, filled with uniform-random words.  The numbers are
            // meaningless, the gather pattern is the point -- and it is uniform by construction.
            std::vector<iq2xs_block> hr(hx.size());
            std::vector<iq2xs_block8> hr8(hx.size());
            unsigned st = 12345;
            auto rnd = [&] { st = st * 1103515245u + 12345u; return (st >> 16) & 0xffff; };
            for (size_t i = 0; i < hx.size(); ++i) {
                hr[i].d = hx[i].d; hr8[i].d = hx[i].d;
                hr8[i].pad0[0] = hr8[i].pad0[1] = hr8[i].pad0[2] = 0;
                for (int q = 0; q < 32; ++q) { const uint16_t w = (uint16_t)rnd();
                    hr[i].qs[q] = w; hr8[i].qs[q] = w; }
                for (int q = 0; q < 8; ++q) { hr[i].scales[q] = 0; hr8[i].scales[q] = 0; }
            }
            void * drx, * drx8;
            HIPCHK(hipMalloc(&drx, hr.size() * sizeof(iq2xs_block)));
            HIPCHK(hipMalloc(&drx8, hr8.size() * sizeof(iq2xs_block8)));
            HIPCHK(hipMemcpy(drx, hr.data(), hr.size() * sizeof(iq2xs_block), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(drx8, hr8.data(), hr8.size() * sizeof(iq2xs_block8),
                             hipMemcpyHostToDevice));
            auto r74 = [&] { launch_gemv_iq2xs(drx, aq, ad, outx, rows, nblk, s); };
            auto r80 = [&] { launch_gemv_iq2xs<iq2xs_block8, 2>(drx8, aq, ad, outx, rows, nblk, s); };
            // the union needs one block set per routed expert, like every other union arm here
            void * drxu;
            HIPCHK(hipMalloc(&drxu, (size_t)nassign * rows * n3 * sizeof(iq2xs_block)));
            for (int e = 0; e < nassign; ++e)
                HIPCHK(hipMemcpy((uint8_t *)drxu + (size_t)e * rows * n3 * sizeof(iq2xs_block), drx,
                                 (size_t)rows * n3 * sizeof(iq2xs_block), hipMemcpyDeviceToDevice));
            auto ru74 = [&] { launch_gemv_moe_union_iq2xs(drxu, aq, ad, upart, assign, rows, nblk,
                                                          nassign, s); };
            double tr74 = 0, tr80 = 0, tru74 = 0;
            for (int pass = 0; pass < 5; ++pass) {
                const double a = timeit(r74), b = timeit(r80), c = timeit(ru74);
                if (pass == 0 || a < tr74) tr74 = a;
                if (pass == 0 || b < tr80) tr80 = b;
                if (pass == 0 || c < tru74) tru74 = c;
            }
            printf("  uniform-index control: gemv 74 B %.2f us (the packer's data %.2f), 80 B %.2f "
                   "(%.2f); union 74 B %.2f (%.2f) -- %.2f/%.2f/%.2f of the real-data time\n",
                   tr74, xt[0], tr80, xt[4], tru74, ut[0], tr74 / xt[0], tr80 / xt[4],
                   tru74 / ut[0]);
            // The control that closes it: IQ2_XXS is the same decode with a 256-entry / 2 KB table
            // where IQ2_XS has 512 / 4 KB.  Pad IQ2_XXS's table to 4 KB and 8 KB and see whether *it*
            // falls to IQ2_XS's rate.  Same bytes, same sums, only the LDS footprint moves.
            auto v2 = [&] { launch_gemv_iq2xxs(d2, aq, ad, outx, rows, nblk, s); };
            auto v2b = [&] { launch_gemv_iq2xxs<2>(d2, aq, ad, outx, rows, nblk, s); };
            auto v2c = [&] { launch_gemv_iq2xxs<4>(d2, aq, ad, outx, rows, nblk, s); };
            std::vector<float> vref(rows);
            v2(); HIPCHK(hipStreamSynchronize(s));
            HIPCHK(hipMemcpy(vref.data(), outx, sizeof(float) * rows, hipMemcpyDeviceToHost));
            int vbad = 0;
            const std::function<void()> vvars[2] = {v2b, v2c};
            for (auto & fn : vvars) {
                HIPCHK(hipMemset(outx, 0, sizeof(float) * rows));
                fn(); HIPCHK(hipStreamSynchronize(s));
                std::vector<float> gv(rows);
                HIPCHK(hipMemcpy(gv.data(), outx, sizeof(float) * rows, hipMemcpyDeviceToHost));
                vbad += (memcmp(gv.data(), vref.data(), sizeof(float) * rows) != 0);
            }
            double tv[3] = {0, 0, 0};
            for (int pass = 0; pass < 5; ++pass) {
                const double a = timeit(v2), b = timeit(v2b), c = timeit(v2c);
                if (pass == 0 || a < tv[0]) tv[0] = a;
                if (pass == 0 || b < tv[1]) tv[1] = b;
                if (pass == 0 || c < tv[2]) tv[2] = c;
            }
            auto uv2 = [&] { launch_gemv_moe_union_iq2xxs(du2, aq, ad, upart, assign, rows, nblk,
                                                          nassign, s); };
            auto uv2b = [&] { launch_gemv_moe_union_iq2xxs<2>(du2, aq, ad, upart, assign, rows, nblk,
                                                              nassign, s); };
            double tuv[2] = {0, 0};
            for (int pass = 0; pass < 5; ++pass) {
                const double a = timeit(uv2), b = timeit(uv2b);
                if (pass == 0 || a < tuv[0]) tuv[0] = a;
                if (pass == 0 || b < tuv[1]) tuv[1] = b;
            }
            printf("  IQ2_XXS table-size control (bit-identical: %s): gemv 2 KB %.2f us, 4 KB %.2f "
                   "(%.2fx), 8 KB %.2f (%.2fx)\n", vbad ? "NO" : "yes", tv[0], tv[1], tv[0] / tv[1],
                   tv[2], tv[0] / tv[2]);
            printf("               the union: 2 KB %.2f us, 4 KB %.2f (%.2fx) -- IQ2_XS's union is "
                   "%.2f us at 4 KB\n", tuv[0], tuv[1], tuv[0] / tuv[1], ut[0]);
            hipFree(drx); hipFree(drx8); hipFree(drxu);

            // R50's fix, measured: real scale nibbles, then the split layout, then both compared against
            // the ggml layout bit for bit.
            iq2xs_q72 * dxs = nullptr; uint8_t * dscl = nullptr;
            iq2xs_q72 * dxs8 = nullptr; uint8_t * dscl8 = nullptr;
            const int nb8 = rows * nblk / 8;                    // 256-value blocks in the gemv weights
            const int nb8u = nassign * rows * nblk / 8;         // ... and in the union
            HIPCHK(hipMalloc(&dxs, (size_t)nb8 * sizeof(iq2xs_q72)));
            HIPCHK(hipMalloc(&dscl, (size_t)nb8 * 8));
            HIPCHK(hipMalloc(&dxs8, (size_t)nb8u * sizeof(iq2xs_q72)));
            HIPCHK(hipMalloc(&dscl8, (size_t)nb8u * 8));
            k_patch_iq2xs_scales<<<(rows * nblk / 8 + 255) / 256, 256>>>((iq2xs_block *)dx,
                                                                              rows * nblk / 8);
            k_patch_iq2xs_scales<<<(nb8u + 255) / 256, 256>>>((iq2xs_block *)dux, nb8u);
            k_repack_iq2xs_soa<<<(nb8 + 255) / 256, 256>>>((const iq2xs_block *)dx, dxs, dscl, nb8);
            k_repack_iq2xs_soa<<<(nb8u + 255) / 256, 256>>>((const iq2xs_block *)dux, dxs8, dscl8,
                                                            nb8u);
            HIPCHK(hipDeviceSynchronize());
            launch_gemv_iq2xs<iq2xs_block, 2, 0>(dx, aq, ad, outx, rows, nblk, s);
            HIPCHK(hipDeviceSynchronize());
            std::vector<float> refxs(rows);
            HIPCHK(hipMemcpy(refxs.data(), outx, sizeof(float) * rows, hipMemcpyDeviceToHost));
            launch_gemv_iq2xs<iq2xs_q72, 2, 0, true>(dxs, aq, ad, outx, rows, nblk, s, dscl);
            HIPCHK(hipDeviceSynchronize());
            std::vector<float> gotxs(rows);
            HIPCHK(hipMemcpy(gotxs.data(), outx, sizeof(float) * rows, hipMemcpyDeviceToHost));
            const bool ok_xs_soa = memcmp(refxs.data(), gotxs.data(), sizeof(float) * rows) == 0;
            launch_gemv_moe_union_iq2xs<iq2xs_block, 2, 0>(dux, aq, ad, upart, assign, rows, nblk,
                                                           nassign, s);
            HIPCHK(hipDeviceSynchronize());
            std::vector<float> refu((size_t)nassign * rows);
            HIPCHK(hipMemcpy(refu.data(), upart, sizeof(float) * nassign * rows,
                             hipMemcpyDeviceToHost));
            launch_gemv_moe_union_iq2xs<iq2xs_q72, 2, 0, true>(dxs8, aq, ad, upart, assign, rows, nblk,
                                                               nassign, s, dscl8);
            HIPCHK(hipDeviceSynchronize());
            std::vector<float> gotu((size_t)nassign * rows);
            HIPCHK(hipMemcpy(gotu.data(), upart, sizeof(float) * nassign * rows,
                             hipMemcpyDeviceToHost));
            const bool ok_u_soa = memcmp(refu.data(), gotu.data(),
                                         sizeof(float) * nassign * rows) == 0;
            launch_gemv_iq2xs<iq2xs_block, 2, 0, false, true>(dx, aq, ad, outx, rows, nblk, s);
            HIPCHK(hipDeviceSynchronize());
            HIPCHK(hipMemcpy(gotxs.data(), outx, sizeof(float) * rows, hipMemcpyDeviceToHost));
            const bool ok_split = memcmp(refxs.data(), gotxs.data(), sizeof(float) * rows) == 0;
            launch_gemv_moe_union_iq2xs<iq2xs_block, 2, 0, false, true>(dux, aq, ad, upart, assign,
                                                                       rows, nblk, nassign, s);
            HIPCHK(hipDeviceSynchronize());
            HIPCHK(hipMemcpy(gotu.data(), upart, sizeof(float) * nassign * rows,
                             hipMemcpyDeviceToHost));
            const bool ok_split_u = memcmp(refu.data(), gotu.data(),
                                           sizeof(float) * nassign * rows) == 0;
            int ndiff = 0, first = -1;
            for (int i = 0; i < nassign * rows; ++i)
                if (refu[i] != gotu[i]) { ++ndiff; if (first < 0) first = i; }
            const int fdiff = ndiff;
            printf("\n  R50: scale bytes split out of the block (bit-identical: gemv %s, union %s; "
                   "0.289 -> 0.313 B/value)\n", ok_xs_soa ? "yes" : "NO -- MISMATCH",
                   ok_u_soa ? "yes" : "NO -- MISMATCH");
            printf("  R51: sign table split into x and y arrays (bit-identical: gemv %s, union %s; "
                   "LDS +1 kB; %d of %d partials differ, first at %d = expert %d row %d)\n",
                   ok_split ? "yes" : "NO -- MISMATCH", ok_split_u ? "yes" : "NO -- MISMATCH",
                   fdiff, nassign * rows, first, first / rows, first % rows);
            launch_gemv_iq2xs<iq2xs_block, 2, 256>(dx, aq, ad, outx, rows, nblk, s);
            HIPCHK(hipDeviceSynchronize());
            HIPCHK(hipMemcpy(gotxs.data(), outx, sizeof(float) * rows, hipMemcpyDeviceToHost));
            const bool ok_qw = memcmp(refxs.data(), gotxs.data(), sizeof(float) * rows) == 0;
            launch_gemv_moe_union_iq2xs<iq2xs_block, 2, 256>(dux, aq, ad, upart, assign, rows, nblk,
                                                             nassign, s);
            HIPCHK(hipDeviceSynchronize());
            HIPCHK(hipMemcpy(gotu.data(), upart, sizeof(float) * nassign * rows,
                             hipMemcpyDeviceToHost));
            const bool ok_qw_u = memcmp(refu.data(), gotu.data(),
                                        sizeof(float) * nassign * rows) == 0;
            printf("  R51: one grid entry per LDS.64 instead of two LDS.32 (bit-identical: gemv %s, "
                   "union %s)\n", ok_qw ? "yes" : "NO -- MISMATCH",
                   ok_qw_u ? "yes" : "NO -- MISMATCH");

            // R50: R49 left the gap by elimination -- not the index load, not the gather's
            // distribution, not the grid's footprint.  The ladder below removes one operation at a
            // time from both formats' inner dot and prices what each one costs.  These arms compute
            // the wrong answer on purpose; only their timings are read.
#define XS_A(L) [&] { launch_gemv_iq2xs<iq2xs_block, 2, L>(dx, aq, ad, outx, rows, nblk, s); }
#define XX_A(L) [&] { launch_gemv_iq2xxs<1, L>(d2, aq, ad, outx, rows, nblk, s); }
#define XSU_A(L) [&] { launch_gemv_moe_union_iq2xs<iq2xs_block, 2, L>(dux, aq, ad, upart, assign, \
                                                                      rows, nblk, nassign, s); }
#define XXU_A(L) [&] { launch_gemv_moe_union_iq2xxs<1, L>(du2, aq, ad, upart, assign, rows, nblk, \
                                                          nassign, s); }
            const std::function<void()> xsA[17] = { XS_A(0), XS_A(1), XS_A(2), XS_A(3), XS_A(4),
                                                    XS_A(6), XS_A(7), XS_A(8), XS_A(16),
                                                    [&] { launch_gemv_iq2xs<iq2xs_q72, 2, 0, true>(
                                                        dxs, aq, ad, outx, rows, nblk, s, dscl); },
                                                    XS_A(32), XS_A(64), XS_A(128), XS_A(192),
                                                    XS_A(256),
                                                    [&] { launch_gemv_iq2xs<iq2xs_block, 2, 0, false,
                                                        true>(dx, aq, ad, outx, rows, nblk, s); },
                                                    [&] { launch_gemv_iq2xs<iq2xs_q72, 2, 0, true,
                                                        true>(dxs, aq, ad, outx, rows, nblk, s,
                                                              dscl); } };
            const std::function<void()> xxA[17] = { XX_A(0), XX_A(1), XX_A(2), XX_A(3), XX_A(4),
                                                    XX_A(6), XX_A(7), XX_A(0), XX_A(0), XX_A(0),
                                                    XX_A(32), XX_A(64), XX_A(128), XX_A(192),
                                                    XX_A(256), XX_A(0), XX_A(0) };
            const std::function<void()> xsuA[17] = { XSU_A(0), XSU_A(1), XSU_A(2), XSU_A(3),
                                                     XSU_A(4), XSU_A(6), XSU_A(7), XSU_A(8),
                                                     XSU_A(16),
                                                     [&] { launch_gemv_moe_union_iq2xs<iq2xs_q72, 2, 0,
                                                         true>(dxs8, aq, ad, upart, assign, rows, nblk,
                                                               nassign, s, dscl8); },
                                                     XSU_A(32), XSU_A(64), XSU_A(128), XSU_A(192),
                                                     XSU_A(256),
                                                     [&] { launch_gemv_moe_union_iq2xs<iq2xs_block, 2,
                                                         0, false, true>(dux, aq, ad, upart, assign,
                                                         rows, nblk, nassign, s); },
                                                     [&] { launch_gemv_moe_union_iq2xs<iq2xs_q72, 2, 0,
                                                         true, true>(dxs8, aq, ad, upart, assign, rows,
                                                         nblk, nassign, s, dscl8); } };
            const std::function<void()> xxuA[17] = { XXU_A(0), XXU_A(1), XXU_A(2), XXU_A(3),
                                                     XXU_A(4), XXU_A(6), XXU_A(7), XXU_A(0),
                                                     XXU_A(0), XXU_A(0),
                                                     XXU_A(32), XXU_A(64), XXU_A(128), XXU_A(192),
                                                     XXU_A(256), XXU_A(0), XXU_A(0) };
#undef XS_A
#undef XX_A
#undef XSU_A
#undef XXU_A
            const char * lvl[17] = {"0 the real kernel", "1 no scale at all",
                                   "2 no sign table read", "3 scale + signs",
                                   "4 no V_DOT4 (adds)", "6 no dots, no signs",
                                   "7 loads + unpack only", "8 no scale BYTE load",
                                   "16 byte load, no chain",
                                   "9 scale bytes in a SoA array",
                                   "10 negate ALU gone", "11 sign gather lane-addressed",
                                   "12 grid gather lane-addressed",
                                   "13 both gathers lane-addressed",
                                   "14 grid entry, one LDS.64 (XS)",
                                   "15 SPLIT sign table (the fix)",
                                   "16 SPLIT signs + SoA scales"};
            double axs[17], axx[17], axsU[17], axxU[17];
            for (int i = 0; i < 17; ++i) axs[i] = axx[i] = axsU[i] = axxU[i] = 0.0;
            for (int pass = 0; pass < 4; ++pass) {
                for (int i = 0; i < 17; ++i) {
                    const double a = timeit(xsA[i]), b = timeit(xxA[i]);
                    const double c = timeit(xsuA[i]), d = timeit(xxuA[i]);
                    if (pass == 0 || a < axs[i]) axs[i] = a;
                    if (pass == 0 || b < axx[i]) axx[i] = b;
                    if (pass == 0 || c < axsU[i]) axsU[i] = c;
                    if (pass == 0 || d < axxU[i]) axxU[i] = d;
                }
            }
            printf("\n  R50: the ablation ladder (wrong by design from level 1 up; 0 is the real kernel)\n");
            printf("  level                    gemv XS  gemv XX   union XS  union XX   XS/XX\n");
            for (int i = 0; i < 17; ++i)
                printf("  %-38s %8.2f %8.2f %10.2f %10.2f %8.2fx%s\n", lvl[i], axs[i], axx[i],
                       axsU[i], axxU[i], axsU[i] / axxU[i], i == 9 ? "   <-- the fix; IQ2_XXS is the "
                       "unchanged baseline in this row" : (i >= 7 ? "   (IQ2_XXS has one nibble, "
                       "its scale bytes are already loaded: 8/16 are IQ2_XS only)" : ""));
            printf("  removed by the ladder: XS %.2f of %.2f us in the union (%.0f%%), XX %.2f of "
                   "%.2f (%.0f%%) -- the floor is the loads, the unpack and the loop\\n",
                   axsU[0] - axsU[6], axsU[0], 100.0 * (axsU[0] - axsU[6]) / axsU[0],
                   axxU[0] - axxU[6], axxU[0], 100.0 * (axxU[0] - axxU[6]) / axxU[0]);
        }
        hipFree(dx4); hipFree(dx8); hipFree(outx); hipFree(dux4); hipFree(dux8);
    }
    return 0;

}
