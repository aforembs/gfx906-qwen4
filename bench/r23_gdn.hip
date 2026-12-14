// r23_gdn: the gated delta-net step -- P3's largest gap, and the layer 30 of Qwen4's 40 run.
//
//   ./build/r23_gdn [layers] [iters]
//
// Four kernels and one 128x128 fp32 matrix per value head (llama.cpp's
// `ggml_compute_forward_gated_delta_net` is the specification, `qwen4exp.cpp`'s
// `build_layer_attn_linear` lowers to it):
//
//   conv+silu   [3][8192] state, 4 taps              32 kB in, 32 kB out
//   qk norm     L2 per head, 16 q + 16 k heads       16 kB in place
//   step        32 heads x 128x128 fp32              2 MB read, 2 MB written   <- the phase
//   norm+gate   rmsnorm * sigmoid(z) per v head      64 kB in, 16 kB out
//
// What this bench answers, in order:
//
//   1. does each kernel agree with its CPU reference, on the file's own geometry, to float rounding;
//   2. what does the step cost per layer and per token at 30 layers, against the 2 MB it streams;
//   3. where does the cost sit -- the state stream, or the two reductions per row?
//
// The state is the thing to watch: 2 MB per layer x 30 = 63 MB resident, and a decode step moves it
// twice per layer (read + write), which is 126 MB/token -- 17% of the token's bytes but only 1.8% of
// its time if the kernel reaches 750 GB/s, and 5% if it reaches 250.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"      // WAVE, wave_sum, lpr_sum
#include "gfx906-qwen4/gdn.hpp"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static float * dalloc(size_t bytes) { void * p = nullptr; HIPCHK(hipMalloc(&p, bytes)); return (float *)p; }

static void fill(std::vector<float> & v, int seed, float amp) {
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = amp * sinf((float)((i + (size_t)seed * 7919) % 100003) * 0.001f);
}

static float relerr(const std::vector<float> & a, const std::vector<float> & b, float floor_ = 1e-3f) {
    float vmax = 0.f, err = 0.f;
    for (float v : b) vmax = fmaxf(vmax, fabsf(v));
    for (size_t i = 0; i < a.size(); ++i) err = fmaxf(err, fabsf(a[i] - b[i]) / fmaxf(floor_, vmax));
    return err;
}

// The step with one thing deleted at a time (R8/R50's rule: keep the loads, delete one cost).
//   ABL 0  the real kernel -- included so the arm comparison is one code path
//   ABL 1  read + store only: no dots, no rank-1 update, no out
//   ABL 2  everything but the store: the state stream is read only
//   ABL 3  no decay multiply
template <int ABL>
__global__ void k_gdn_step_abl(float * __restrict__ m, const float * __restrict__ qh,
                               const float * __restrict__ kh, const float * __restrict__ vh,
                               const float * __restrict__ g, const float * __restrict__ beta,
                               float * __restrict__ out, int row_chunk, int n_k_heads) {
    constexpr int HEADDIM = 128, LPR = 32, GROUPS = 256 / LPR;
    const int h = blockIdx.y;
    const int lane = (int)(threadIdx.x % LPR);
    const int grp = (int)(threadIdx.x / LPR);
    const int row_base = blockIdx.x * row_chunk;
    __shared__ float sq[HEADDIM], sk[HEADDIM];
    __shared__ float sdecay, sbeta;
    const int hk = h % n_k_heads;
    for (int i = (int)threadIdx.x; i < HEADDIM; i += (int)blockDim.x) {
        sq[i] = qh[(size_t)hk * HEADDIM + i];
        sk[i] = kh[(size_t)hk * HEADDIM + i];
    }
    if (threadIdx.x == 0) { sdecay = __expf(g[h]); sbeta = beta[h]; }
    __syncthreads();
    constexpr int per = HEADDIM / LPR;
    float * mb = m + (size_t)h * HEADDIM * HEADDIM;
    for (int r = 0; r < row_chunk; r += GROUPS) {
        const int row = row_base + r + grp;
        float * p = mb + (size_t)row * HEADDIM + lane * per;
        float x[per];
#pragma unroll
        for (int i = 0; i < per; ++i) x[i] = p[i];
        if (ABL == 4) {                 // read + a *live* store, no reductions: ABL 1's store was
#pragma unroll                          // `p[i] = p[i]`, which the compiler deletes (R50's lesson)
            for (int i = 0; i < per; ++i) p[i] = x[i] + 1.0f;
            continue;
        }
        if (ABL != 1) {
            if (ABL != 3) {
#pragma unroll
                for (int i = 0; i < per; ++i) x[i] *= sdecay;
            }
            float d = 0.f;
#pragma unroll
            for (int i = 0; i < per; ++i) d += x[i] * sk[lane * per + i];
            d = lpr_sum<LPR>(d);
            d = (vh[(size_t)h * HEADDIM + row] - d) * sbeta;
#pragma unroll
            for (int i = 0; i < per; ++i) x[i] += sk[lane * per + i] * d;
            float o = 0.f;
#pragma unroll
            for (int i = 0; i < per; ++i) o += x[i] * sq[lane * per + i];
            o = lpr_sum<LPR>(o);
            if (lane == 0 && ABL != 2) out[(size_t)h * HEADDIM + row] = o / sqrtf((float)HEADDIM);
        }
        if (ABL != 2) {
#pragma unroll
            for (int i = 0; i < per; ++i) p[i] = x[i];
        }
    }
}

template <int ABL>
inline void launch_gdn_step_abl(float * m, const float * qh, const float * kh, const float * vh,
                                const float * g, const float * beta, float * out, int n_v_heads,
                                int n_k_heads, hipStream_t s) {
    dim3 grid(4, n_v_heads);
    k_gdn_step_abl<ABL><<<grid, 256, 0, s>>>(m, qh, kh, vh, g, beta, out, 32, n_k_heads);
}

int main(int argc, char ** argv) {
    const int layers = argc > 1 ? atoi(argv[1]) : 30;
    const int iters  = argc > 2 ? atoi(argv[2]) : 200;
    const gdn_shape G = GDN_QWEN4;
    const int CH = G.conv_channels(), KD = G.key_dim(), D = G.head_dim, NV = G.n_v_heads;
    const int NK = G.n_k_heads, ST = G.state_floats(), CS = G.conv_state_floats();

    printf("gdn: %d v heads / %d k heads x %d dim, conv %d, inner %d, qkvz %d rows\n", NV, NK, D,
           G.conv_k, G.inner, G.qkvz_rows());
    printf("     state %d floats = %.2f MB per layer, conv state %d floats = %.1f kB; %d layers = "
           "%.1f MB resident, %.1f MB/token moved\n", ST, ST * 4.0 / 1e6, CS, CS * 4.0 / 1e3, layers,
           (double)layers * ST * 4 / 1e6, (double)layers * ST * 4 * 2 / 1e6);

    // ---- host data: everything on the geometry the file has
    std::vector<float> hst((size_t)CS), hkern((size_t)G.conv_k * CH), hx(CH);
    std::vector<float> hm((size_t)ST), hq((size_t)KD), hk((size_t)KD), hv((size_t)G.inner);
    std::vector<float> ha(NV), hdt(NV), hbeta(NV), halpha(NV);
    std::vector<float> hz((size_t)G.inner), hw(D);
    fill(hst, 1, 0.5f); fill(hkern, 2, 0.3f); fill(hx, 3, 0.5f);
    fill(hq, 4, 0.5f); fill(hk, 5, 0.5f); fill(hv, 6, 0.5f);
    fill(hm, 7, 0.05f); fill(hz, 8, 1.0f); fill(hw, 9, 1.0f);
    for (int h = 0; h < NV; ++h) {
        ha[h] = -0.02f * (1 + h % 8);          // ssm_a is -exp(A_log): negative
        hdt[h] = 0.1f * sinf(h * 0.7f);
        hbeta[h] = 0.5f * sinf(h * 1.3f);
        halpha[h] = 0.4f * sinf(h * 0.9f);
    }
    for (int i = 0; i < D; ++i) hw[i] = 1.f + 0.1f * sinf(i * 0.11f);

    // ---- device
    float * dst = dalloc(sizeof(float) * CS), * dst_out = dalloc(sizeof(float) * CS);
    float * dkern = dalloc(sizeof(float) * hkern.size()), * dx = dalloc(sizeof(float) * CH);
    float * dqkv = dalloc(sizeof(float) * CH), * dqkv_ref = dalloc(sizeof(float) * CH);
    float * dm = dalloc(sizeof(float) * ST), * dm_ref = dalloc(sizeof(float) * ST);
    float * dout = dalloc(sizeof(float) * G.inner), * dz = dalloc(sizeof(float) * G.inner);
    float * dy = dalloc(sizeof(float) * G.inner), * dw = dalloc(sizeof(float) * D);
    float * dgate = dalloc(sizeof(float) * 64), * dbeta = dalloc(sizeof(float) * 64);
    float * da = dalloc(sizeof(float) * NV), * ddt = dalloc(sizeof(float) * NV);
    float * dbe = dalloc(sizeof(float) * NV), * dal = dalloc(sizeof(float) * NV);
    HIPCHK(hipMemcpy(dst, hst.data(), sizeof(float) * CS, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dkern, hkern.data(), sizeof(float) * hkern.size(), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dx, hx.data(), sizeof(float) * CH, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dm, hm.data(), sizeof(float) * ST, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dm_ref, hm.data(), sizeof(float) * ST, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dz, hz.data(), sizeof(float) * G.inner, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dw, hw.data(), sizeof(float) * D, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(da, ha.data(), sizeof(float) * NV, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(ddt, hdt.data(), sizeof(float) * NV, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dbe, hbeta.data(), sizeof(float) * NV, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dal, halpha.data(), sizeof(float) * NV, hipMemcpyHostToDevice));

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
    // ---- 1. conv + silu, against gdn_conv_ref on the same bytes (state out too)
    {
        std::vector<float> want(CH), wst(CS);
        gdn_conv_ref(hst.data(), wst.data(), hkern.data(), hx.data(), want.data(), CH, G.conv_k);
        launch_gdn_conv(dst, dst_out, dkern, dx, dqkv, CH, G.conv_k, s);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> got(CH), gst(CS);
        HIPCHK(hipMemcpy(got.data(), dqkv, sizeof(float) * CH, hipMemcpyDeviceToHost));
        HIPCHK(hipMemcpy(gst.data(), dst_out, sizeof(float) * CS, hipMemcpyDeviceToHost));
        const float e = relerr(got, want), es = relerr(gst, wst);
        printf("  conv+silu    %d channels, max rel err %.1e (state shift %.1e)\n", CH, e, es);
        if (e > 2e-3f || es != 0.f) { ++bad; }
        HIPCHK(hipMemcpy(dqkv_ref, want.data(), sizeof(float) * CH, hipMemcpyHostToDevice));
    }
    // ---- 2. qk norm, in place, against gdn_qk_norm_ref
    {
        std::vector<float> want = std::vector<float>(hq.begin(), hq.end());
        want.insert(want.end(), hk.begin(), hk.end());
        gdn_qk_norm_ref(want.data(), 2 * NK, D, 1e-6f);
        std::vector<float> in(hq);
        in.insert(in.end(), hk.begin(), hk.end());
        HIPCHK(hipMemcpy(dqkv, in.data(), sizeof(float) * in.size(), hipMemcpyHostToDevice));
        launch_gdn_qk_norm(dqkv, NK, s);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> got(in.size());
        HIPCHK(hipMemcpy(got.data(), dqkv, sizeof(float) * got.size(), hipMemcpyDeviceToHost));
        const float e = relerr(got, want);
        printf("  qk norm      %d q + %d k heads x %d, max rel err %.1e\n", NK, NK, D, e);
        if (e > 2e-3f) ++bad;
        // the step reads the normalised row, as the layer does
        hq.assign(want.begin(), want.begin() + KD);
        hk.assign(want.begin() + KD, want.end());
    }
    // ---- 3. the gate and beta
    std::vector<float> hgate(NV), hbeta_out(NV);
    {
        for (int h = 0; h < NV; ++h) {
            const float a = halpha[h] + hdt[h];
            hgate[h] = ha[h] * logf(1.f + expf(a));
            hbeta_out[h] = 1.f / (1.f + expf(-hbeta[h]));
        }
        launch_gdn_gate_beta(dgate, dbeta, da, ddt, dal, dbe, NV, s);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> gg(64), gb(64);
        HIPCHK(hipMemcpy(gg.data(), dgate, sizeof(float) * NV, hipMemcpyDeviceToHost));
        HIPCHK(hipMemcpy(gb.data(), dbeta, sizeof(float) * NV, hipMemcpyDeviceToHost));
        const float e1 = relerr(std::vector<float>(gg.begin(), gg.begin() + NV), hgate);
        const float e2 = relerr(std::vector<float>(gb.begin(), gb.begin() + NV), hbeta_out);
        printf("  gate/beta    %d heads, max rel err %.1e / %.1e\n", NV, e1, e2);
        if (e1 > 2e-3f || e2 > 2e-3f) ++bad;
    }
    // ---- 4. the delta rule, every head, against gdn_step_ref -- with the head mapping the layer has
    //         (32 v heads over 16 q/k heads: v head h reads q/k head h % 16)
    {
        std::vector<float> want((size_t)G.inner), wm(hm);
        for (int h = 0; h < NV; ++h)
            gdn_step_ref(wm.data() + (size_t)h * D * D, hq.data() + (size_t)(h % NK) * D,
                         hk.data() + (size_t)(h % NK) * D, hv.data() + (size_t)h * D, expf(hgate[h]),
                         hbeta_out[h], want.data() + (size_t)h * D, D);
        // the device side gets the same staging row: q (16 heads) | k (16 heads) | v (32 heads)
        HIPCHK(hipMemcpy(dqkv, hq.data(), sizeof(float) * KD, hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(dqkv + KD, hk.data(), sizeof(float) * KD, hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(dqkv + 2 * KD, hv.data(), sizeof(float) * G.inner, hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(dm_ref, hm.data(), sizeof(float) * ST, hipMemcpyHostToDevice));
        launch_gdn_step(dm_ref, dqkv, dqkv + KD, dqkv + 2 * KD, dgate, dbeta, dout, NV, NK, s);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> got((size_t)G.inner), gst((size_t)ST);
        HIPCHK(hipMemcpy(got.data(), dout, sizeof(float) * G.inner, hipMemcpyDeviceToHost));
        HIPCHK(hipMemcpy(gst.data(), dm_ref, sizeof(float) * ST, hipMemcpyDeviceToHost));
        const float e = relerr(got, want);
        const float es = relerr(gst, wm);
        printf("  delta rule   32 heads x %dx%d, out max rel err %.1e, state %.1e\n", D, D, e, es);
        if (e > 2e-3f || es > 2e-3f) ++bad;
        // and the mapping bug has a signature: a kernel that ignored h % nk would still agree with
        // itself, so the check above is only worth something because heads 16..31 read other vectors
        std::vector<float> half(want.begin(), want.begin() + (size_t)NV / 2 * D);
        printf("  head map     heads 0..15 vs 16..31 differ (q/k head h vs h-16): %.1e\n",
               relerr(std::vector<float>(got.begin() + (size_t)NV / 2 * D, got.end()), half));
    }
    // ---- 5. gated norm
    {
        std::vector<float> want((size_t)G.inner);
        for (int h = 0; h < NV; ++h)
            gdn_norm_gate_ref(&hv[(size_t)h * D], &hz[(size_t)h * D], hw.data(), &want[(size_t)h * D], D,
                              1e-6f);
        HIPCHK(hipMemcpy(dout, hv.data(), sizeof(float) * G.inner, hipMemcpyHostToDevice));
        launch_gdn_norm_gate(dout, dz, dw, dy, NV, s);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> got((size_t)G.inner);
        HIPCHK(hipMemcpy(got.data(), dy, sizeof(float) * G.inner, hipMemcpyDeviceToHost));
        const float e = relerr(got, want);
        printf("  norm+gate    %d heads, max rel err %.1e\n", NV, e);
        if (e > 2e-3f) ++bad;
    }
    if (bad) { printf("  %d phase(s) disagree with the CPU reference\n", bad); return 1; }

    // ---- timing, on the layer's own buffers
    const double mb_state = (double)ST * 4 / 1e6;
    const double mb_layer = (double)layers * ST * 4 * 2 / 1e6;
    printf("\n  phase        us/layer   MB moved    GB/s   note\n");
    struct Row { const char * name; double us; double mb; const char * note; } rows[] = {
        {"conv+silu", timeit(iters, [&] { launch_gdn_conv(dst, dst_out, dkern, dx, dqkv, CH, G.conv_k, s); }),
         2.0 * CS * 4 / 1e6 + 2.0 * CH * 4 / 1e6, "4 taps x 8192 channels + the state shift"},
        {"qk norm", timeit(iters, [&] { launch_gdn_qk_norm(dqkv, NK, s); }),
         2.0 * KD * 4 / 1e6, "16 q + 16 k heads, in place"},
        {"gate/beta", timeit(iters, [&] { launch_gdn_gate_beta(dgate, dbeta, da, ddt, dal, dbe, NV, s); }),
         0, "32 heads, one wave"},
        {"step", timeit(std::max(20, iters / 4), [&] {
            launch_gdn_step(dm, dqkv, dqkv + KD, dqkv + 2 * KD, dgate, dbeta, dout, NV, NK, s); }),
         2.0 * ST * 4 / 1e6, "the 128x128 fp32 state, read and written once"},
        {"norm+gate", timeit(iters, [&] { launch_gdn_norm_gate(dout, dz, dw, dy, NV, s); }),
         2.0 * G.inner * 4 / 1e6, "rmsnorm x sigmoid(z), 32 heads"},
    };
    double tot = 0;
    for (const Row & r : rows) {
        printf("  %-12s %8.2f %9.2f %7.0f   %s\n", r.name, r.us, r.mb, r.mb / (r.us * 1e3) * 1e6, r.note);
        tot += r.us;
    }
    const double step_us = rows[3].us;
    printf("  %-12s %8.2f %9.2f %7.0f   one layer's whole GDN step, 5 launches\n", "total", tot,
           (double)ST * 4 * 2 / 1e6 + 4.2 * CS * 4 / 1e6, 0.0);
    printf("\n  per token at %d GDN layers: %.3f ms (step alone %.3f ms), %.1f MB moved, "
           "state %.1f MB resident\n", layers, tot * layers / 1000.0, step_us * layers / 1000.0,
           mb_layer, (double)layers * ST * 4 / 1e6);

    // ---- where the step's time goes.  R8/R50's rule: every arm keeps the loads, so the arms differ
    // in exactly one thing.  ABL 0 is the real kernel (its output is required to be bit-identical to
    // `k_gdn_step` below); ABL 1 keeps the read and the store but deletes both reductions and the
    // rank-1 update; ABL 2 keeps everything and deletes only the store; ABL 3 deletes only the decay.
    //
    // Each arm runs on its own copy of the state, because the kernel updates it in place -- and the
    // arms are rotated inside one thermal window (R46), because four sequential batches are four
    // samples of the boost clock, not four measurements.
    {
        float * dmul = dalloc(sizeof(float) * ST * 5);
        std::vector<float> hbuf((size_t)ST * 5, hm[0]);
        for (int a = 0; a < 5; ++a)
            std::copy(hm.begin(), hm.end(), hbuf.begin() + (size_t)a * ST);
        HIPCHK(hipMemcpy(dmul, hbuf.data(), sizeof(float) * hbuf.size(), hipMemcpyHostToDevice));
        float * dbase = dalloc(sizeof(float) * ST);
        HIPCHK(hipMemcpy(dbase, hm.data(), sizeof(float) * ST, hipMemcpyHostToDevice));

        // ABL 0 must agree with the shipped kernel, value for value
        launch_gdn_step(dbase, dqkv, dqkv + KD, dqkv + 2 * KD, dgate, dbeta, dout, NV, NK, s);
        launch_gdn_step_abl<0>(dmul, dqkv, dqkv + KD, dqkv + 2 * KD, dgate, dbeta, dout + G.inner, NV, NK, s);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> o1((size_t)G.inner), o0((size_t)G.inner);
        HIPCHK(hipMemcpy(o1.data(), dout, sizeof(float) * G.inner, hipMemcpyDeviceToHost));
        HIPCHK(hipMemcpy(o0.data(), dout + G.inner, sizeof(float) * G.inner, hipMemcpyDeviceToHost));
        std::vector<float> s1((size_t)ST), s0((size_t)ST);
        HIPCHK(hipMemcpy(s1.data(), dbase, sizeof(float) * ST, hipMemcpyDeviceToHost));
        HIPCHK(hipMemcpy(s0.data(), dmul, sizeof(float) * ST, hipMemcpyDeviceToHost));
        const float abl0e = relerr(o0, o1), abl0s = relerr(s0, s1);
        printf("  ablation     arm 0 vs the shipped kernel: out %.1e, state %.1e\n", abl0e, abl0s);
        if (abl0e != 0.f || abl0s != 0.f) { printf("  the ablation copy of the kernel differs\n"); return 1; }

        auto arm = [&](int abl) {
            float * st = dmul + (size_t)abl * ST;
            if (abl == 0) launch_gdn_step_abl<0>(st, dqkv, dqkv + KD, dqkv + 2 * KD, dgate, dbeta, dout, NV, NK, s);
            if (abl == 1) launch_gdn_step_abl<1>(st, dqkv, dqkv + KD, dqkv + 2 * KD, dgate, dbeta, dout, NV, NK, s);
            if (abl == 2) launch_gdn_step_abl<2>(st, dqkv, dqkv + KD, dqkv + 2 * KD, dgate, dbeta, dout, NV, NK, s);
            if (abl == 3) launch_gdn_step_abl<3>(st, dqkv, dqkv + KD, dqkv + 2 * KD, dgate, dbeta, dout, NV, NK, s);
            if (abl == 4) launch_gdn_step_abl<4>(st, dqkv, dqkv + KD, dqkv + 2 * KD, dgate, dbeta, dout, NV, NK, s);
        };
        double best[5] = {1e9, 1e9, 1e9, 1e9, 1e9};
        const int nrep = std::max(5, iters / 8);
        for (int pass = 0; pass < 5; ++pass) {
            for (int a = 0; a < 5; ++a) {
                const double us = timeit(nrep, [&] { arm(a); });
                if (us < best[a]) best[a] = us;
            }
        }
        printf("  ablation     real %.2f us | no reductions/update %.2f | no store %.2f | no decay "
               "%.2f | read+live store %.2f   (rotated, best of 5 x %d)\n", best[0], best[1], best[2],
               best[3], best[4], nrep);
        printf("               the read alone is %.2f MB at %.0f GB/s; with a live store %.0f GB/s "
               "(%.2f MB), so the reductions and the rank-1 update cost %.2f us\n",
               (double)ST * 4 / 1e6, ST * 4 / best[2] / 1e3, 2.0 * ST * 4 / best[4] / 1e3,
               2.0 * ST * 4 / 1e6, best[0] - best[4]);
        printf("               the state stream is %.2f MB read + %.2f MB written; %.0f GB/s at the "
               "real arm\n", (double)ST * 4 / 1e6, (double)ST * 4 / 1e6, 2.0 * ST * 4 / best[0] / 1e3);
        hipFree(dmul); hipFree(dbase);
    }
    // ---- the same step over *30 different states*, because one layer's 2.1 MB fits in the 8 MB L2
    // and the single-state loop above is therefore measuring L2, not HBM.  A token visits 30 layers
    // (63 MB) and comes back to each state only after 63 MB has passed, so every layer's state is
    // cold.  This is the number a projection should use; the one above is the instruction mix.
    //
    // The sweep is over `rows_per_block`, the launch's only tunable: 32 rows = 128 blocks a layer,
    // 16 = 256, 64 = 64 blocks.  Rotated inside one window, best of five, like the ablation.
    {
        float * dwalk = dalloc(sizeof(float) * ST * layers);
        std::vector<float> hbuf((size_t)ST * layers, hm[0]);
        HIPCHK(hipMemcpy(dwalk, hbuf.data(), sizeof(float) * hbuf.size(), hipMemcpyHostToDevice));
        const int rcs[3] = {16, 32, 64};
        double best[3] = {1e9, 1e9, 1e9};
        const int nrep = std::max(3, iters / 32);
        for (int pass = 0; pass < 5; ++pass) {
            for (int a = 0; a < 3; ++a) {
                const double us = timeit(nrep, [&] {
                    for (int L = 0; L < layers; ++L)
                        launch_gdn_step_rc(dwalk + (size_t)L * ST, dqkv, dqkv + KD, dqkv + 2 * KD,
                                           dgate, dbeta, dout, NV, NK, rcs[a], s);
                }) / layers;
                if (us < best[a]) best[a] = us;
            }
        }
        int pick = 0;
        for (int a = 1; a < 3; ++a) if (best[a] < best[pick]) pick = a;
        printf("  step cold    %d rows/block: %.2f us/layer | %d: %.2f | %d: %.2f   (30 states in one "
               "pass, best of 5)\n", rcs[0], best[0], rcs[1], best[1], rcs[2], best[2]);
        printf("               the winner is %d rows (%d blocks a layer), %.0f GB/s on the same %.2f MB "
               "against %.0f warm\n", rcs[pick], 128 / rcs[pick], 2.0 * ST * 4 / best[pick] / 1e3,
               2.0 * ST * 4 / 1e6, 2.0 * ST * 4 / step_us / 1e3);
        const double cold_layer = best[pick] + (tot - step_us);
        printf("               per token: the 30 steps alone %.3f ms; the whole 5-launch layer step "
               "%.3f ms (%.1f%% of a 9.14 ms token)\n", best[pick] * layers / 1000.0,
               cold_layer * layers / 1000.0, 100.0 * cold_layer * layers / 1000.0 / 9.14);
        hipFree(dwalk);
    }
    // ---- the sequence, as a runner issues it: R47 found that adding row times overstates a
    // multi-launch sequence, because consecutive launches overlap their ramps.  The base is the loop
    // above; this is the four tiny kernels *and* the step, timed as one lambda.
    {
        const double seq = timeit(std::max(20, iters / 4), [&] {
            launch_gdn_conv(dst, dst_out, dkern, dx, dqkv, CH, G.conv_k, s);
            launch_gdn_qk_norm(dqkv, NK, s);
            launch_gdn_gate_beta(dgate, dbeta, da, ddt, dal, dbe, NV, s);
            launch_gdn_step(dm, dqkv, dqkv + KD, dqkv + 2 * KD, dgate, dbeta, dout, NV, NK, s);
            launch_gdn_norm_gate(dout, dz, dw, dy, NV, s);
        });
        printf("  sequence     5 launches back to back %.2f us against the table's %.2f (%.2f us of "
               "ramp the rows count twice)\n", seq, tot, tot - seq);
        printf("               per token at %d layers: %.3f ms (%.1f%% of a 9.14 ms token)\n", layers,
               seq * layers / 1000.0, 100.0 * seq * layers / 1000.0 / 9.14);
    }
    printf("\n  at 9.14 ms/token (R53's phase sum) %d GDN layers cost %.1f%% of the token\n", layers,
           100.0 * tot * layers / 1000.0 / 9.14);
    HIPCHK(hipStreamDestroy(s));
    return 0;
}
