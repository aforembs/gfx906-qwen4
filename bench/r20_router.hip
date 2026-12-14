// r20_router: the router and its top-k, measured as one op instead of two rows of a layer table.
//
// In `r6_layer` the pair reads 4.4 + 7.7 us for 306 kB of weights, i.e. 8% of a 175 us layer for a
// twentieth of its bytes, and R13 ranked fusing them first.  Two things follow from that, and this
// bench is the paired measurement both of them need:
//
//   1. the top-k is ten rounds of (max, argmax) over 512 scores in one wave -- twelve dependent
//      exchanges per round.  The index butterfly can be replaced by a ballot + one `ds_bpermute`
//      (the winner's lane is one instruction away), and whether that is worth anything is a
//      measurement, not an argument;
//   2. the two launches could be one: the GEMV's last block to finish already has every logit
//      visible, so it can run the top-k there.  That saves the dispatch and the round trip through
//      global memory, and costs a fence per block -- which is also a measurement.
//
//   ./build/r20_router [nexp] [K] [k] [reps]
//
// Arms are timed in interleaved passes (arm outer, pass inner, min per arm) because this box's
// boost clock moves a launch 10-25%: two arms measured minutes apart are not comparable (R38).
//
// The router tensor is the file's own: `blk.0.ffn_gate_inp.weight` is 512 x 2560 BF16, dequantised
// and packed by the R33 loader; the activation is a Q8 SoA row.  Every arm is checked against a
// sigmoid + full sort on the host.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>
#include "gfx906-qwen4/q8.hpp"
#include "gfx906-qwen4/gguf.hpp"
#include "kernels/q8_gemv.hip"
#include "kernels/layer.hip"
#include "gfx906-qwen4/loader.hpp"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static double now_ms() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(C::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    const char * path = "/home/andrzej/Sw/Strata-data/models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
    int nexp = 512, K = 2560, ktop = 10, passes = 7;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("--", 0) != 0) { path = argv[i]; continue; }
        if (a == "--nexp" && i + 1 < argc) nexp = atoi(argv[++i]);
        else if (a == "--k" && i + 1 < argc) K = atoi(argv[++i]);
        else if (a == "--topk" && i + 1 < argc) ktop = atoi(argv[++i]);
        else if (a == "--passes" && i + 1 < argc) passes = atoi(argv[++i]);
    }

    GgufShard shard;
    std::string err;
    if (!shard.open(path, err, true)) { printf("loader: %s (%s)\n", err.c_str(), shard.first_problem.c_str()); return 1; }
    const GgufTensor * t = shard.tensor("blk.0.ffn_gate_inp.weight");
    if (!t) { printf("no blk.0.ffn_gate_inp.weight in this shard\n"); return 1; }
    const int file_nexp = (int)t->dims[1];
    nexp = std::min(nexp, file_nexp);              // the file's router, sliced to Mini's 128 if asked
    K = (int)t->dims[0];
    const int nblk = K / QK8_0;
    printf("r20_router: %s  %d experts x %d  (%d Q8 blocks), top-%d\n", t->name.c_str(), nexp, K, nblk, ktop);

    // ---- the file's router, dequantised and packed by the R33 load path
    std::vector<int8_t> wq((size_t)nexp * nblk * QK8_0);
    std::vector<__half> wd((size_t)nexp * nblk);
    {   // the first `nexp` rows of the file's router, through the R33 load path
        std::vector<int8_t> allq((size_t)file_nexp * nblk * QK8_0);
        std::vector<__half> alld((size_t)file_nexp * nblk);
        load_tensor_q8soa(*t, shard.data(*t), 16, allq.data(), alld.data(), 0);
        std::copy(allq.begin(), allq.begin() + (size_t)nexp * nblk * QK8_0, wq.begin());
        std::copy(alld.begin(), alld.begin() + (size_t)nexp * nblk, wd.begin());
    }

    std::vector<float> act((size_t)K);
    for (int i = 0; i < K; ++i) act[(size_t)i] = 0.5f * cosf((float)(i * 7 % 4001) * 0.001f);
    std::vector<int8_t> aq((size_t)nblk * QK8_0);
    std::vector<__half> ad((size_t)nblk);
    pack_q8_soa_row(act.data(), aq.data(), ad.data(), K);

    int8_t * dWq; __half * dWd; int8_t * dAq; __half * dAd; float * dlog;
    int2 * dasn; float * drw; int * dcounter;
    HIPCHK(hipMalloc(&dWq, wq.size()));
    HIPCHK(hipMalloc(&dWd, wd.size() * sizeof(__half)));
    HIPCHK(hipMalloc(&dAq, aq.size()));
    HIPCHK(hipMalloc(&dAd, ad.size() * sizeof(__half)));
    HIPCHK(hipMalloc(&dlog, sizeof(float) * nexp));
    HIPCHK(hipMalloc(&dasn, sizeof(int2) * ktop));
    HIPCHK(hipMalloc(&drw, sizeof(float) * ktop));
    HIPCHK(hipMalloc(&dcounter, sizeof(int)));
    HIPCHK(hipMemset(dcounter, 0, sizeof(int)));
    HIPCHK(hipMemcpy(dWq, wq.data(), wq.size(), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dWd, wd.data(), wd.size() * sizeof(__half), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dAq, aq.data(), aq.size(), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dAd, ad.data(), ad.size() * sizeof(__half), hipMemcpyHostToDevice));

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

    // ---- reference: the loader's row dotted with the activation, sigmoid, full sort on the host
    // Two references, as everywhere else here: the packed bytes (what the kernel reads, so this
    // isolates the kernel) and the file's own floats (which includes the Q8 repack).  The top-k must
    // be compared against the *packed* one, or a 1e-2 repack error reorders the experts and the
    // selection looks broken when only the logits moved.
    std::vector<float> row((size_t)K), want_log((size_t)nexp), file_log((size_t)nexp);
    const size_t row_bytes = (size_t)t->n_bytes() / (size_t)nexp;
    for (int r = 0; r < nexp; ++r) {
        dequant_row(t->type, shard.data(*t) + (size_t)r * row_bytes, row.data(), K);
        double acc = 0;
        for (int i = 0; i < K; ++i)
            acc += (double)row[(size_t)i] * aq[(size_t)i] * __half2float(ad[(size_t)(i / QK8_0)]);
        file_log[(size_t)r] = (float)acc;
        want_log[(size_t)r] = dot_q8_soa_ref(&wq[(size_t)r * nblk * QK8_0], &wd[(size_t)r * nblk],
                                             aq.data(), ad.data(), nblk);
    }
    std::vector<float> sg((size_t)nexp);
    for (int i = 0; i < nexp; ++i) sg[(size_t)i] = 1.f / (1.f + expf(-want_log[(size_t)i]));
    std::vector<int> order((size_t)nexp);
    for (int i = 0; i < nexp; ++i) order[(size_t)i] = i;
    std::partial_sort(order.begin(), order.begin() + ktop, order.end(),
                      [&](int a, int b) { return sg[a] != sg[b] ? sg[a] > sg[b] : a < b; });

    struct Arm {
        const char * name;
        std::function<void()> fn;
        double us;
    };
    auto gemv = [&] { launch_gemv_soa<1, true>(dWq, dWd, dAq, dAd, dlog, nexp, nblk, s); };
    std::vector<Arm> arms;
    arms.push_back({"gemv alone", gemv, 0});
    arms.push_back({"gemv + topk (butterfly)", [&] {
                        gemv();
                        launch_router_topk_v<false>(dlog, dasn, drw, nexp, ktop, 1, s); }, 0});
    arms.push_back({"gemv + topk (ballot)", [&] {
                        gemv();
                        launch_router_topk_v<true>(dlog, dasn, drw, nexp, ktop, 1, s); }, 0});
    arms.push_back({"gemv+topk fused (ballot)", [&] {
                        launch_router_gemv_topk(dWq, dWd, dAq, dAd, dlog, dcounter, dasn, drw, nexp,
                                                nblk, nexp, ktop, 1, s); }, 0});
    arms.push_back({"gemv + topk auto", [&] {
                        launch_router(dWq, dWd, dAq, dAd, dlog, dcounter, dasn, drw, nexp, nblk, nexp,
                                      ktop, 1, s); }, 0});
    arms.push_back({"topk alone (butterfly)", [&] {
                        launch_router_topk_v<false>(dlog, dasn, drw, nexp, ktop, 1, s); }, 0});
    arms.push_back({"topk alone (ballot)", [&] {
                        launch_router_topk_v<true>(dlog, dasn, drw, nexp, ktop, 1, s); }, 0});

    // ---- correctness first, then interleaved timing
    HIPCHK(hipMemset(dasn, 0, sizeof(int2) * ktop));
    gemv();
    HIPCHK(hipStreamSynchronize(s));
    std::vector<float> glog((size_t)nexp);
    HIPCHK(hipMemcpy(glog.data(), dlog, sizeof(float) * nexp, hipMemcpyDeviceToHost));
    float lmax = 0.f, lworst = 0.f, fworst = 0.f;
    for (int i = 0; i < nexp; ++i) lmax = std::max(lmax, fabsf(want_log[(size_t)i]));
    const float denom = std::max(1e-3f, lmax);
    for (int i = 0; i < nexp; ++i) {
        lworst = std::max(lworst, fabsf(glog[(size_t)i] - want_log[(size_t)i]) / denom);
        fworst = std::max(fworst, fabsf(glog[(size_t)i] - file_log[(size_t)i]) / denom);
    }
    int failed = 0;
    printf("\n1. correctness  gemv vs the packed bytes %.1e, vs the file's floats %.1e (the Q8 repack)\n",
           lworst, fworst);
    if (lworst > 2e-3f) ++failed;
    for (size_t a = 1; a < arms.size(); ++a) {
        HIPCHK(hipMemset(dasn, 0, sizeof(int2) * ktop));
        arms[a].fn();
        HIPCHK(hipStreamSynchronize(s));
        std::vector<int2> gasn((size_t)ktop);
        std::vector<float> grw((size_t)ktop);
        HIPCHK(hipMemcpy(gasn.data(), dasn, sizeof(int2) * ktop, hipMemcpyDeviceToHost));
        HIPCHK(hipMemcpy(grw.data(), drw, sizeof(float) * ktop, hipMemcpyDeviceToHost));
        int bad = 0;
        float wmax = 0.f;
        for (int r = 0; r < ktop; ++r) {
            if (gasn[(size_t)r].x != order[(size_t)r]) ++bad;
            wmax = std::max(wmax, fabsf(grw[(size_t)r] - sg[(size_t)order[(size_t)r]]));
        }
        printf("   %-26s %d/%d experts differ, max weight err %.1e\n", arms[a].name, bad, ktop, wmax);
        if (bad || wmax > 1e-5f) ++failed;
    }

    // interleaved passes: every arm once per pass, min per arm
    const int iters = 200;
    for (int p = 0; p < passes; ++p) {
        for (Arm & a : arms) {
            const double us = timeit(a.fn, iters);
            if (a.us == 0.0 || us < a.us) a.us = us;
        }
    }

    const double bytes = (double)nexp * nblk * (QK8_0 + 2);
    printf("\n2. timing (%d interleaved passes, best per arm; %d MB of weights)\n", passes, (int)(bytes / 1e6));
    for (const Arm & a : arms)
        printf("   %-26s %6.2f us  %s\n", a.name, a.us,
               bytes > 0 && a.us > 0 ? (std::string(std::to_string((int)std::lround(bytes / (1000.0 * a.us))) + " GB/s")).c_str() : "");
    const double two = arms[1].us, bal = arms[2].us, fus = arms[3].us;
    printf("\n   the two-launch path (butterfly) %.2f us, with the ballot %.2f us (%.2fx), "
           "fused %.2f us (%.2fx)\n", two, bal, two / bal, fus, two / fus);
    printf("   as a share of R6's 175 us layer: %.1f%% two launches, %.1f%% ballot, %.1f%% fused\n",
           100.0 * two / 175.0, 100.0 * bal / 175.0, 100.0 * fus / 175.0);
    printf("\n   %s\n", failed ? "FAILED" : "every arm agrees with the host reference");
    return failed;
}
