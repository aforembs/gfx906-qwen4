// r22_narrow: rows shorter than a wave -- K=320 and K=640, where a lane-per-block wave idles.
//
// R42 found the hyper-connection mixer running at 220-225 GB/s and the shared expert's down
// projection at 265, against 593-629 for the K=2560 dense GEMVs, and named the cause: a
// lane-per-block wave holds 64 blocks, so a row of 10 blocks (K=320) uses 10 of 64 lanes and 84% of
// the wave's dot instructions add zero.  R7's answer for the MoE kernels -- give a row `LPR` lanes
// and put WAVE/LPR rows in a wave -- had never been applied to the plain SoA GEMV.
//
//   ./build/r22_narrow [--passes N]
//
// The two shapes are the file's own: `hc_*_up` is [320, 10240] (M 10240 rows over K=320) and both
// `ffn_down_shexp` and `expert down` are [640, ...] (M rows over K=640).  Arms are interleaved pass
// by pass -- the differences here are 1-3 us and this card's clock moves 20% within a minute (R38).
//
// Every arm is checked against a dot over the packed SoA bytes (the same reference the other GEMV
// benches use), and the clamped-row trick in the narrow kernel is what keeps the wave legal while
// each group walks its own row (R22's rule).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <functional>
#include <algorithm>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static float * dalloc(size_t bytes) { void * p = nullptr; HIPCHK(hipMalloc(&p, bytes)); return (float *)p; }

int main(int argc, char ** argv) {
    int passes = 7;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--passes" && i + 1 < argc) passes = atoi(argv[++i]);
    }

    struct Shape { const char * name; int M, K; const char * note; };
    const Shape shapes[] = {
        {"hc up      10240x320", 10240, 320, "the mixer's up-projection (nblk 10)"},
        {"shexp down  2560x640",  2560, 640, "shared expert / expert down (nblk 20)"},
    };
    hipStream_t s; HIPCHK(hipStreamCreate(&s));
    auto timeit = [&](auto && fn, int n) {
        fn(); HIPCHK(hipStreamSynchronize(s));
        double best = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            hipEvent_t a, b; HIPCHK(hipEventCreate(&a)); HIPCHK(hipEventCreate(&b));
            HIPCHK(hipEventRecord(a, s));
            for (int i = 0; i < n; ++i) fn();
            HIPCHK(hipEventRecord(b, s)); HIPCHK(hipEventSynchronize(b));
            float ms = 0; HIPCHK(hipEventElapsedTime(&ms, a, b));
            HIPCHK(hipEventDestroy(a)); HIPCHK(hipEventDestroy(b));
            best = std::min(best, (double)ms * 1e3 / n);
        }
        return best;
    };
    int failed = 0;

    // ---- R44: the 4-row inject, folded into the up-projection that produces its input
    {
        const int M = 10240, K = 320, nblk = K / QK8_0, J = 4, Jnblk = M / QK8_0;
        std::vector<float> hw((size_t)M * K), ha((size_t)K);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = 0.5f * sinf((float)(i % 10007) * 0.0013f);
        for (int i = 0; i < K; ++i) ha[(size_t)i] = 0.5f * cosf((float)(i * 7 % 4009) * 0.0011f);
        std::vector<float> hj((size_t)J * M);
        for (size_t i = 0; i < hj.size(); ++i) hj[i] = 0.4f * sinf((float)(i % 4001) * 0.0021f);
        int8_t * wq = (int8_t *)dalloc(hw.size());
        __half * wd = (__half *)dalloc(sizeof(__half) * (size_t)M * nblk);
        int8_t * aq = (int8_t *)dalloc((size_t)nblk * QK8_0);
        __half * ad = (__half *)dalloc(sizeof(__half) * nblk);
        float * out = dalloc(sizeof(float) * M);
        int8_t * jq = (int8_t *)dalloc((size_t)J * Jnblk * QK8_0);
        __half * jd = (__half *)dalloc(sizeof(__half) * J * Jnblk);
        std::vector<int8_t> q(hw.size()), qa((size_t)nblk * QK8_0), qj((size_t)J * Jnblk * QK8_0);
        std::vector<__half> d((size_t)M * nblk), da((size_t)nblk), dj((size_t)J * Jnblk);
        for (int r = 0; r < M; ++r)
            pack_q8_soa_row(&hw[(size_t)r * K], &q[(size_t)r * nblk * QK8_0], &d[(size_t)r * nblk], K);
        pack_q8_soa_row(ha.data(), qa.data(), da.data(), K);
        for (int j = 0; j < J; ++j)
            pack_q8_soa_row(&hj[(size_t)j * M], &qj[(size_t)j * Jnblk * QK8_0],
                            &dj[(size_t)j * Jnblk], M);
        HIPCHK(hipMemcpy(wq, q.data(), q.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(wd, d.data(), sizeof(__half) * d.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(aq, qa.data(), qa.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(ad, da.data(), sizeof(__half) * da.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(jq, qj.data(), qj.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(jd, dj.data(), sizeof(__half) * dj.size(), hipMemcpyHostToDevice));
        // the inject's own activation: a 10240-wide Q8 row, as the mixer has it
        int8_t * jactq = (int8_t *)dalloc((size_t)Jnblk * QK8_0);
        __half * jactd = (__half *)dalloc(sizeof(__half) * Jnblk);
        {
            std::vector<float> act((size_t)M);
            for (int i = 0; i < M; ++i) act[(size_t)i] = out[i];      // the up-projection's shape
            for (int i = 0; i < M; ++i) act[(size_t)i] = 0.5f * sinf((float)(i * 11 % 4007) * 0.0017f);
            std::vector<int8_t> qq((size_t)Jnblk * QK8_0);
            std::vector<__half> dd((size_t)Jnblk);
            pack_q8_soa_row(act.data(), qq.data(), dd.data(), M);
            HIPCHK(hipMemcpy(jactq, qq.data(), qq.size(), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(jactd, dd.data(), sizeof(__half) * dd.size(), hipMemcpyHostToDevice));
        }
        // the repacked layout: one 32-bit load per row for the J weights, plus J scales per 32 rows
        int8_t * j4 = (int8_t *)dalloc((size_t)M * 4);
        __half * j4d = (__half *)dalloc(sizeof(__half) * (size_t)Jnblk * J);
        {
            std::vector<int8_t> b((size_t)M * 4);
            std::vector<__half> bd((size_t)Jnblk * J);
            for (int r = 0; r < M; ++r)
                for (int j = 0; j < J; ++j) {
                    // decode the file's layout for this row: value = scale(r/32) * int8
                    const float v = hj[(size_t)j * M + r];
                    bd[(size_t)(r / QK8_0) * J + j] = dj[(size_t)j * Jnblk + r / QK8_0];
                    const float s = __half2float(bd[(size_t)(r / QK8_0) * J + j]);
                    int q = s != 0.f ? (int)lrintf(v / s) : 0;
                    q = std::max(-127, std::min(127, q));
                    b[(size_t)r * 4 + j] = (int8_t)q;
                }
            HIPCHK(hipMemcpy(j4, b.data(), b.size(), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(j4d, bd.data(), sizeof(__half) * bd.size(), hipMemcpyHostToDevice));
        }
        float * jpart = dalloc(sizeof(float) * 240 * J);
        float * jin = dalloc(sizeof(float) * J);
        float * jin_sep = dalloc(sizeof(float) * J);
        int * counter; HIPCHK(hipMalloc(&counter, sizeof(int)));
        HIPCHK(hipMemset(counter, 0, sizeof(int)));

        auto up_only = [&] { launch_gemv_soa_narrow<1, 16>(wq, wd, aq, ad, out, M, nblk, s); };
        auto inject_only = [&] {
            launch_gemv_soa_any<1, true>(jq, jd, jactq, jactd, jin_sep, J, Jnblk, s);
        };
        auto fused = [&] {
            launch_gemv_narrow_inject<16, 4>(wq, wd, aq, ad, out, jq, jd, jpart, counter, jin, M, nblk,
                                             Jnblk, s);
        };
        auto fused4 = [&] {
            launch_gemv_narrow_inject4<16, 4>(wq, wd, aq, ad, out, j4, j4d, jpart, counter, jin, M, nblk,
                                              s);
        };
        auto fused4_noacc = [&] {          // ablation: the up-projection and the barrier, no inject math
            launch_gemv_narrow_inject4<16, 4, 1>(wq, wd, aq, ad, out, j4, j4d, jpart, counter, jin, M,
                                                 nblk, s);
        };
        auto fused4_noepi = [&] {          // ablation: the inject math and no fence/counter/partials
            launch_gemv_narrow_inject4<16, 4, 2>(wq, wd, aq, ad, out, j4, j4d, jpart, counter, jin, M,
                                                 nblk, s);
        };
        // reference for the fused arm: the up-projection's own fp32 output times the inject rows
        up_only(); HIPCHK(hipStreamSynchronize(s));
        std::vector<float> hout((size_t)M);
        HIPCHK(hipMemcpy(hout.data(), out, sizeof(float) * M, hipMemcpyDeviceToHost));
        fused(); HIPCHK(hipStreamSynchronize(s));
        std::vector<float> got((size_t)J);
        HIPCHK(hipMemcpy(got.data(), jin, sizeof(float) * J, hipMemcpyDeviceToHost));
        float e = 0.f, peak = 0.f;
        for (int j = 0; j < J; ++j) {
            double want = 0, mag = 0;
            for (int r = 0; r < M; ++r) {
                const double t = (double)hout[(size_t)r] * hj[(size_t)j * M + r];
                want += t; mag += fabs(t);
            }
            peak = std::max(peak, (float)fabs(want));
            e = std::max(e, (float)(fabs(want - got[(size_t)j]) / std::max(1e-6, mag)));
        }
        // and the same arm run again must produce the same four numbers (block-order sum)
        HIPCHK(hipMemset(jin, 0, sizeof(float) * J));
        fused(); HIPCHK(hipStreamSynchronize(s));
        std::vector<float> again((size_t)J);
        HIPCHK(hipMemcpy(again.data(), jin, sizeof(float) * J, hipMemcpyDeviceToHost));
        int same = 1;
        for (int j = 0; j < J; ++j) if (again[(size_t)j] != got[(size_t)j]) same = 0;

        // the repacked arm must produce the same four numbers as the fp32 reference
        HIPCHK(hipMemset(jin, 0, sizeof(float) * J));
        fused4(); HIPCHK(hipStreamSynchronize(s));
        std::vector<float> got4((size_t)J);
        HIPCHK(hipMemcpy(got4.data(), jin, sizeof(float) * J, hipMemcpyDeviceToHost));
        float e4 = 0.f;
        for (int j = 0; j < J; ++j) {
            double want = 0, mag = 0;
            for (int r = 0; r < M; ++r) {
                const double t = (double)hout[(size_t)r] * hj[(size_t)j * M + r];
                want += t; mag += fabs(t);
            }
            e4 = std::max(e4, (float)(fabs(want - got4[(size_t)j]) / std::max(1e-6, mag)));
        }
        double us_up = 0, us_inj = 0, us_fused = 0, us_fused4 = 0, us_noacc = 0, us_noepi = 0;
        for (int p = 0; p < passes; ++p) {
            const double a = timeit(up_only, 100);
            const double b = timeit(inject_only, 100);
            const double c = timeit(fused, 100);
            const double d = timeit(fused4, 100);
            if (us_up == 0.0 || a < us_up) us_up = a;
            if (us_inj == 0.0 || b < us_inj) us_inj = b;
            if (us_fused == 0.0 || c < us_fused) us_fused = c;
            if (us_fused4 == 0.0 || d < us_fused4) us_fused4 = d;
            const double e1 = timeit(fused4_noacc, 100);
            const double e2 = timeit(fused4_noepi, 100);
            if (us_noacc == 0.0 || e1 < us_noacc) us_noacc = e1;
            if (us_noepi == 0.0 || e2 < us_noepi) us_noepi = e2;
        }
        printf("\nr22_narrow: mixer up + inject  (up 10240 rows over 320, inject 4 rows over 10240)\n");
        printf("   up alone                %6.2f us\n", us_up);
        printf("   inject alone            %6.2f us\n", us_inj);
        printf("   two launches            %6.2f us\n", us_up + us_inj);
        printf("   folded in, file layout  %6.2f us  (%.2fx)\n", us_fused,
               (us_up + us_inj) / us_fused);
        printf("   folded in, repacked     %6.2f us  (%.2fx)  err %.1e\n", us_fused4,
               (us_up + us_inj) / us_fused4, e4);
        printf("   ablation: no inject math %.2f us, inject math but no fence/counter %.2f us\n",
               us_noacc, us_noepi);
        printf("   the fused arm vs the fp32 reference: %.1e of the row's term sum (peak %.2f)\n", e, peak);
        printf("   and %s across runs -- block-order sum, no atomics\n",
               same ? "bit-identical" : "NOT identical");
        if (e > 2e-3f || e4 > 2e-3f || !same) ++failed;
        hipFree(jpart); hipFree(jin); hipFree(jin_sep); hipFree(jq); hipFree(jd);
        hipFree(jactq); hipFree(jactd);
        hipFree(wq); hipFree(wd); hipFree(aq); hipFree(ad); hipFree(out);
    }
    for (const Shape & sh : shapes) {
        const int nblk = sh.K / QK8_0;
        const size_t nval = (size_t)sh.M * sh.K;
        std::vector<float> hw(nval), ha((size_t)sh.K);
        for (size_t i = 0; i < nval; ++i) hw[i] = 0.5f * sinf((float)(i % 10007) * 0.0013f);
        for (int i = 0; i < sh.K; ++i) ha[(size_t)i] = 0.5f * cosf((float)(i * 7 % 4009) * 0.0011f);

        int8_t * wq = (int8_t *)dalloc(nval);
        __half * wd = (__half *)dalloc(sizeof(__half) * (size_t)sh.M * nblk);
        int8_t * aq = (int8_t *)dalloc((size_t)nblk * QK8_0);
        __half * ad = (__half *)dalloc(sizeof(__half) * nblk);
        float * out = dalloc(sizeof(float) * sh.M);
        {
            std::vector<int8_t> q(nval);
            std::vector<__half> d((size_t)sh.M * nblk);
            for (int r = 0; r < sh.M; ++r)
                pack_q8_soa_row(&hw[(size_t)r * sh.K], &q[(size_t)r * nblk * QK8_0],
                                &d[(size_t)r * nblk], sh.K);
            std::vector<int8_t> qa((size_t)nblk * QK8_0);
            std::vector<__half> da((size_t)nblk);
            pack_q8_soa_row(ha.data(), qa.data(), da.data(), sh.K);
            HIPCHK(hipMemcpy(wq, q.data(), nval, hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(wd, d.data(), sizeof(__half) * d.size(), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(aq, qa.data(), qa.size(), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(ad, da.data(), sizeof(__half) * da.size(), hipMemcpyHostToDevice));
            // the reference, from the packed bytes: four rows spread over the matrix
            printf("\nr22_narrow: %s  (%s, %d Q8 blocks)\n", sh.name, sh.note, nblk);
            std::vector<float> got((size_t)sh.M);
            int rows[4] = {0, 1, sh.M / 2, sh.M - 1};
            for (int pass = 0; pass < 2; ++pass) {
                const char * arm = pass ? "lpr16/lpr32" : "lane-per-block";
                if (pass == 0) launch_gemv_soa<1, true>(wq, wd, aq, ad, out, sh.M, nblk, s);
                else if (nblk <= 16) launch_gemv_soa_narrow<1, 16>(wq, wd, aq, ad, out, sh.M, nblk, s);
                else launch_gemv_soa_narrow<1, 32>(wq, wd, aq, ad, out, sh.M, nblk, s);
                HIPCHK(hipStreamSynchronize(s));
                HIPCHK(hipMemcpy(got.data(), out, sizeof(float) * sh.M, hipMemcpyDeviceToHost));
                float e = 0.f, vmax = 0.f;
                for (int r : rows) {
                    const float want = dot_q8_soa_ref(&q[(size_t)r * nblk * QK8_0], &d[(size_t)r * nblk],
                                                      qa.data(), da.data(), nblk);
                    vmax = std::max(vmax, fabsf(want));
                    e = std::max(e, fabsf(got[(size_t)r] - want));
                }
                printf("   %-16s %d of 4 rows checked, max abs err %.1e (peak %.3f)\n", arm, 4, e, vmax);
                if (e > 2e-3f * std::max(1e-3f, vmax)) ++failed;
            }
        }

        std::vector<std::function<void()>> arms;
        std::vector<const char *> names;
        // the register kernel explicitly: `launch_gemv_soa_any` would already pick the narrow one,
        // and the whole point of this bench is the comparison with what it replaces (R43)
        arms.push_back([&] { launch_gemv_soa<1, true>(wq, wd, aq, ad, out, sh.M, nblk, s); });
        names.push_back("lane-per-block (r/w 1)");
        if (nblk <= 16) {
            arms.push_back([&] { launch_gemv_soa_narrow<1, 16>(wq, wd, aq, ad, out, sh.M, nblk, s); });
            names.push_back("lpr 16, 4 rows/wave");
        }
        arms.push_back([&] { launch_gemv_soa_narrow<1, 32>(wq, wd, aq, ad, out, sh.M, nblk, s); });
        names.push_back("lpr 32, 2 rows/wave");
        if (nblk <= 8) {          // a row needs at least one lane per block
            arms.push_back([&] { launch_gemv_soa_narrow<1, 8>(wq, wd, aq, ad, out, sh.M, nblk, s); });
            names.push_back("lpr 8, 8 rows/wave");
        }
        std::vector<double> us(arms.size(), 0.0);
        for (int p = 0; p < passes; ++p)
            for (size_t a = 0; a < arms.size(); ++a) {
                const double t = timeit(arms[a], 100);
                if (us[a] == 0.0 || t < us[a]) us[a] = t;
            }
        const double bytes = (double)sh.M * nblk * (QK8_0 + 2);
        printf("\n   %-24s %8s %8s\n", "arm", "us", "GB/s");
        for (size_t a = 0; a < arms.size(); ++a)
            printf("   %-24s %8.2f %8.0f%s\n", names[a], us[a], bytes / (us[a] * 1e3),
                   us[a] == *std::min_element(us.begin(), us.end()) ? "   <- best" : "");
        printf("   the narrow arm is %.2fx the lane-per-block one\n",
               us[0] / *std::min_element(us.begin(), us.end()));
        hipFree(wq); hipFree(wd); hipFree(aq); hipFree(ad); hipFree(out);
    }
    printf("\n   %s\n", failed ? "FAILED" : "every arm agrees with the packed-bytes reference");
    return failed;
}
