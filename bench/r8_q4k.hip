// r8_q4k: the expert GEMV on the pack Mini actually ships, against the Q8 repack.
//
// R15 showed why this matters: an expert slab is 1.0625 B/value as Q8 SoA and 0.5625 as
// Q4_K, so the repack doubles both the arena (slots) and the tier's movement (17 -> 41 ms
// per token at 0.86 hit).  This bench reads Q4_K in place and times the same rows against
// the Q8 arm, so the size is the only difference between the two.
//
//   ./build/r8_q4k [rows] [K] [iters]
//
// Rows and K default to Mini's expert gate|up shape (2304 x 2304), which is R1's and
// R2's measured shape.  Every row is checked against dot_q4k_q8_ref on one launch
// (R1's smoke rule), and the Q8 arm against dot_q8_soa_ref, before anything is timed.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"      // WAVE, wave_sum, dot8_ilp4, the Q8 arm
#include "gfx906-qwen4/q4k.hpp"          // needs the above

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

int main(int argc, char ** argv) {
    const int rows  = argc > 1 ? atoi(argv[1]) : 2304;
    const int K     = argc > 2 ? atoi(argv[2]) : 2304;
    const int iters = argc > 3 ? atoi(argv[3]) : 200;
    if (K % QK_K) { printf("K must be a multiple of %d\n", QK_K); return 2; }
    const int nblk = K / QK8_0, nsuper = K / QK_K;
    hipStream_t s; HIPCHK(hipStreamCreate(&s));
    printf("q4k: %d rows x %d K, %d sub-blocks, %d super-blocks per row\n", rows, K, nblk, nsuper);

    // ---- host weights, packed both ways from the same floats
    std::vector<float> hrow(K);
    std::vector<q4k_block> hq4((size_t)rows * nsuper);
    std::vector<int8_t> hq8((size_t)rows * nblk * QK8_0);
    std::vector<__half> hd8((size_t)rows * nblk);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < K; ++i)
            hrow[i] = 0.5f * sinf((float)((r * 31 + i) % 10007) * 0.0013f);
        // Q8 SoA: the layout the current kernels read
        pack_q8_soa_row(hrow.data(), &hq8[(size_t)r * nblk * QK8_0], &hd8[(size_t)r * nblk], K);
        // Q4_K: the shared host packer (include/gfx906-qwen4/q4k.hpp).  The bench used to carry a
        // private copy of this loop, which meant R52's fix to the 6-bit scale/min encoding
        // (all twelve scale bytes must be 0xFF, or sub-blocks 4-7 decode with sc=15 instead of
        // 63) reached the benches that call pack_q4k_rows and not this one.
        pack_q4k_rows(hrow.data(), &hq4[(size_t)r * nsuper], nsuper);
    }

    // ---- device
    void * dq4; HIPCHK(hipMalloc(&dq4, hq4.size() * sizeof(q4k_block)));
    int8_t * dq8; HIPCHK(hipMalloc(&dq8, hq8.size()));
    __half * dd8; HIPCHK(hipMalloc(&dd8, hd8.size() * sizeof(__half)));
    HIPCHK(hipMemcpy(dq4, hq4.data(), hq4.size() * sizeof(q4k_block), hipMemcpyHostToDevice));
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

    // ---- smoke: every row against the CPU reference, both arms
    float vmax = 0.f, e4 = 0.f, e8 = 0.f;
    launch_gemv_q4k(dq4, aq, ad, out, rows, nblk, s);
    HIPCHK(hipStreamSynchronize(s));
    std::vector<float> got(rows);
    HIPCHK(hipMemcpy(got.data(), out, sizeof(float) * rows, hipMemcpyDeviceToHost));
    std::vector<float> want4(rows), want8(rows);
    for (int r = 0; r < rows; ++r) {
        want4[r] = dot_q4k_q8_ref(&hq4[(size_t)r * nsuper], xq.data(), xd.data(), nblk);
        want8[r] = dot_q8_soa_ref(&hq8[(size_t)r * nblk * QK8_0], &hd8[(size_t)r * nblk],
                                  xq.data(), xd.data(), nblk);
        vmax = std::max(vmax, fabsf(want8[r]));
        e4 = std::max(e4, fabsf(got[r] - want4[r]) / std::max(1e-3f, vmax));
    }
    launch_gemv_soa<1, true>(dq8, dd8, aq, ad, out, rows, nblk, s);
    HIPCHK(hipStreamSynchronize(s));
    HIPCHK(hipMemcpy(got.data(), out, sizeof(float) * rows, hipMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r)
        e8 = std::max(e8, fabsf(got[r] - want8[r]) / std::max(1e-3f, vmax));
    printf("  smoke        Q4_K vs reference %.1e (worst of %d rows), Q8 vs reference %.1e\n",
           e4, rows, e8);
    if (e4 > 2e-3f || e8 > 2e-3f) return 1;
    // the two packs hold the same numbers up to quantisation: report how far apart
    float e48 = 0.f;
    for (int r = 0; r < rows; ++r) e48 = std::max(e48, fabsf(want4[r] - want8[r]) / std::max(1e-3f, vmax));
    printf("  packs        Q4_K and Q8 rows agree to %.1e (quantisation difference only)\n", e48);

    // ---- the union, which is where the expert path lives (R13: 584-620 GB/s on Q8 SoA)
    // 10 stacked experts (the top-10 of a routing), identity assign so the kernel reads
    // slots 0..9, one token.  Q4_K slab = 2.99 MB, Q8 SoA slab = 5.64 MB per expert.
    const int nassign = 10;
    void * du4; HIPCHK(hipMalloc(&du4, (size_t)nassign * rows * nsuper * sizeof(q4k_block)));
    int8_t * du8; HIPCHK(hipMalloc(&du8, (size_t)nassign * rows * nblk * QK8_0));
    __half * dud8; HIPCHK(hipMalloc(&dud8, sizeof(__half) * (size_t)nassign * rows * nblk));
    for (int e = 0; e < nassign; ++e) {
        HIPCHK(hipMemcpy((uint8_t *)du4 + (size_t)e * rows * nsuper * sizeof(q4k_block), dq4,
                         (size_t)rows * nsuper * sizeof(q4k_block), hipMemcpyDeviceToDevice));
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
    // verify the union's first assignment against the per-row reference
    launch_gemv_moe_union_q4k(du4, aq, ad, upart, assign, rows, nblk, nassign, s);
    HIPCHK(hipStreamSynchronize(s));
    std::vector<float> huge(rows);
    HIPCHK(hipMemcpy(huge.data(), upart, sizeof(float) * rows, hipMemcpyDeviceToHost));
    float eu = 0.f;
    for (int r = 0; r < rows; ++r)
        eu = std::max(eu, fabsf(huge[r] - dot_q4k_q8_ref(&hq4[(size_t)r * nsuper], xq.data(),
                                                        xd.data(), nblk)) / std::max(1e-3f, vmax));
    printf("  smoke union  Q4_K union vs reference %.1e (assignment 0, %d rows)\n", eu, rows);
    if (eu > 2e-3f) return 1;

    // ---- time both
    auto timeit = [&](auto && fn) {
        fn(); HIPCHK(hipStreamSynchronize(s));
        hipEvent_t a, b; HIPCHK(hipEventCreate(&a)); HIPCHK(hipEventCreate(&b));
        HIPCHK(hipEventRecord(a, s));
        for (int i = 0; i < iters; ++i) fn();
        HIPCHK(hipEventRecord(b, s));
        HIPCHK(hipEventSynchronize(b));
        float ms = 0; HIPCHK(hipEventElapsedTime(&ms, a, b));
        hipEventDestroy(a); hipEventDestroy(b);
        return ms * 1e3 / iters;
    };
    const double b4 = (double)rows * K * 0.5625, b8 = (double)rows * K * 1.0625;
    const double t4 = timeit([&] { launch_gemv_q4k(dq4, aq, ad, out, rows, nblk, s); });
    const double t8 = timeit([&] { launch_gemv_soa<1, true>(dq8, dd8, aq, ad, out, rows, nblk, s); });
    printf("\n  arm          us/call    MB read    GB/s   vs Q8\n");
    printf("  Q8 soa      %8.2f %9.1f %7.1f   1.00x\n", t8, b8 / 1e6, b8 / (t8 * 1e3));
    printf("  Q4_K        %8.2f %9.1f %7.1f   %.2fx\n", t4, b4 / 1e6, b4 / (t4 * 1e3), t8 / t4);
    const double tu4 = timeit([&] { launch_gemv_moe_union_q4k(du4, aq, ad, upart, assign, rows,
                                                              nblk, nassign, s); });
    const double tu8 = timeit([&] { launch_gemv_moe_union(du8, dud8, aq, ad, upart, assign, rows,
                                                          nblk, nassign, s); });
    const double ub4 = (double)nassign * rows * K * 0.5625, ub8 = (double)nassign * rows * K * 1.0625;
    printf("\n  union, %d experts x %d rows x %d K (one token, the expert path):\n", nassign, rows, K);
    printf("  arm          us/call    MB read    GB/s   vs Q8\n");
    printf("  Q8 soa      %8.2f %9.1f %7.1f   1.00x\n", tu8, ub8 / 1e6, ub8 / (tu8 * 1e3));
    printf("  Q4_K        %8.2f %9.1f %7.1f   %.2fx\n", tu4, ub4 / 1e6, ub4 / (tu4 * 1e3), tu8 / tu4);
    printf("\n  %d rows x %d: an expert slab is %.2f MB packed, %.2f MB as Q8 SoA\n",
           rows, K, b4 / 1e6, b8 / 1e6);
    return 0;
}
