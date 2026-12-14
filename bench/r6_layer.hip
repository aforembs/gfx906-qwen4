// r6_layer: one decoder layer's decode path, phase by phase, on model-shaped
// synthetic weights.  This is the P0/P1 breakdown harness: it answers "what does a
// layer cost today and where does it go", which is the only honest way to project
// tok/s before there is a runner.
//
//   ./build/r6_layer [hold] [cells] [layers] [iters] [nsplit] [--ctx 64k|128k|256k]
//   ./build/r6_layer --qwen   ...   (Qwen3.8-Flash-Next's geometry)
//   ./build/r6_layer --qwen4  ...   (Qwen4-35B-A3B's, R52: the file this box runs)
//
//   hold   = hidden size (default 2304, Inkling-2-Mini; 2560 for --qwen, 2048 for --qwen4)
//   cells  = KV cells in the layer (default 1024, Mini's sliding window)
//   layers = how many layer-executions to project onto (default 48: Mini's 24
//            layers with the [6,18) core run 3x)
//   --ctx  = context size; sets the cells of each attention class from
//            include/gfx906-qwen4/ctx.hpp and prints what a token costs in KV at that
//            context for both models (the switchable 64k / 128k / 256k profile)
//
// Phases, in order, each timed separately and each checked against a CPU
// reference on one launch first (R1's smoke rule):
//   norm+quant   k_rmsnorm_q8          H floats -> Q8 SoA activation
//   qkv          k_gemv_q8s_batch_v7   (nq + 2*nkv) * D rows, the measured GEMV
//   attn         k_attn_decode_q8      GQA over `cells`, Q8 K/V
//   out-proj     k_gemv_q8s_batch_v7   H rows over nq*D
//   residual     k_residual_add        H floats
//   sampler      k_argmax              201024 logits
// The MoE/MLP phase is NOT here: those kernels live in q8_gemv.hip and are
// measured by bench/r2_moe.hip on their own shapes.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include "gfx906-qwen4/q8.hpp"
#include "gfx906-qwen4/ctx.hpp"
#include "kernels/q8_gemv.hip"      // WAVE, wave_sum, dot8_ilp4, the GEMV
#include "kernels/layer.hip"        // needs the above
#include "gfx906-qwen4/iq.hpp"           // IQ4_NL (R21) -- needs WAVE from q8_gemv.hip
#include "gfx906-qwen4/iq2xxs.hpp"       // IQ2_XXS (R25)
#include "gfx906-qwen4/q20.hpp"          // Q2_0 (R23)
#include "gfx906-qwen4/iq3s.hpp"         // IQ3_S (R29) -- Qwen4's gate|up pack
#include "gfx906-qwen4/q4k.hpp"          // Q4_K (R16)  -- Qwen4's down pack
#include "gfx906-qwen4/gdn.hpp"          // the gated delta-net step (R54) -- 30 of Qwen4's 40 layers

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static float * dalloc(size_t bytes) { void * p = nullptr; HIPCHK(hipMalloc(&p, bytes)); return (float *)p; }

// How many cell chunks to split attention into.  Measured knees (us and effective
// GB/s at each): T=1024 -> 16 (23.5 us), 8192 -> 64 (90 us, 595 GB/s), 65536 -> 128
// (530 us, 808 GB/s), 262144 -> 512 (1830 us, 935 GB/s of requested bytes, i.e. the
// 3 q heads sharing a kv head are being served out of L2 by then).  The chunk that
// wins grows with the context, so this is a table and not a formula.
static int nsplit_for(int T) {
    if (T <= 4096) return 16;
    if (T <= 16384) return 64;
    if (T <= 131072) return 128;
    return 512;
}

// ------------------------------------------------------------------ CPU models
// rmsnorm + the same quantiser pack_q8_soa_row uses, so the comparison is exact
static void rmsnorm_q8_ref(const float * x, const float * w, int K, float eps,
                           std::vector<float> & xh, std::vector<int8_t> & qs,
                           std::vector<__half> & d) {
    double ss = 0;
    for (int i = 0; i < K; ++i) ss += (double)x[i] * x[i];
    const float inv = 1.f / sqrtf((float)(ss / K) + eps);
    xh.resize(K);
    for (int i = 0; i < K; ++i) xh[i] = x[i] * inv * w[i];
    const int nblk = K / QK8_0;
    qs.assign((size_t)nblk * QK8_0, 0);
    d.assign(nblk, __float2half(0.f));
    pack_q8_soa_row(xh.data(), qs.data(), d.data(), K);
}

// one query token against T cells, GQA, Q8 K/V -- the reference the kernel must match
static void attn_ref(const std::vector<float> & qf, const std::vector<float> & kf,
                     const std::vector<float> & vf, int nq, int nkv, int T, int D,
                     std::vector<float> & out) {
    const float scale = 1.f / sqrtf((float)D);
    out.assign((size_t)nq * D, 0.f);
    std::vector<float> p(T);
    for (int h = 0; h < nq; ++h) {
        const int kv = h / (nq / nkv);
        float mx = -INFINITY;
        for (int c = 0; c < T; ++c) {
            double acc = 0;
            for (int i = 0; i < D; ++i) acc += (double)qf[(size_t)h * D + i] * kf[((size_t)kv * T + c) * D + i];
            p[c] = (float)acc * scale;
            mx = fmaxf(mx, p[c]);
        }
        double sum = 0;
        for (int c = 0; c < T; ++c) { p[c] = expf(p[c] - mx); sum += p[c]; }
        for (int i = 0; i < D; ++i) {
            double acc = 0;
            for (int c = 0; c < T; ++c) acc += (double)p[c] / sum * vf[((size_t)kv * T + c) * D + i];
            out[(size_t)h * D + i] = (float)acc;
        }
    }
}

static float relerr(const std::vector<float> & a, const std::vector<float> & b, float floor_ = 1e-3f) {
    float vmax = 0.f, err = 0.f;
    for (float v : b) vmax = fmaxf(vmax, fabsf(v));
    for (size_t i = 0; i < a.size(); ++i) err = fmaxf(err, fabsf(a[i] - b[i]) / fmaxf(floor_, vmax));
    return err;
}

int main(int argc, char ** argv) {
    // --ctx may appear anywhere; it is pulled out before the positional arguments
    // so the old command lines keep working.
    int ctx_tokens = 0;
    bool qwen = false;
    bool qwen4 = false;
    std::vector<char *> pos;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--qwen") == 0) { qwen = true; }
        else if (std::strcmp(argv[i], "--qwen4") == 0) { qwen4 = true; }
        else if (std::strcmp(argv[i], "--ctx") == 0) {
            if (i + 1 >= argc) { printf("--ctx needs 64k, 128k or 256k\n"); return 2; }
            ctx_tokens = parse_ctx_tokens(argv[++i]);
            if (ctx_tokens < 0) { printf("ctx: %s is not 64k, 128k or 256k\n", argv[i]); return 2; }
        } else {
            pos.push_back(argv[i]);
        }
    }
    argv = pos.data() - 1;                       // keep the positional arithmetic
    argc = (int)pos.size() + 1;
    const int H      = argc > 1 ? atoi(argv[1]) : (qwen4 ? 2048 : 2304);
    int T            = argc > 2 ? atoi(argv[2]) : 1024;
    // at a named context the layer is timed at the cells a *global* layer touches,
    // and the sliding-window and QSA classes are timed separately further down
    const model_kv & self = qwen4 ? MODEL_QWEN4 : qwen ? MODEL_QWEN : MODEL_MINI;
    if (ctx_tokens) T = global_cells(self, ctx_tokens);
    const int layers = argc > 3 ? atoi(argv[3]) : self.layer_slots;
    const int iters  = argc > 4 ? atoi(argv[4]) : 200;
    // The attention blocks the plan cares about.  `--qwen` is Qwen3.8-Flash-Next's block, read out
    // of its own metadata (R41): head_count 24 x key_length 256 = 6144 q rows, head_count_kv 2 x 256
    // = 512 k and v rows, vocab 248320, 512 experts top-10 with 640-wide expert rows, shared expert
    // 640.  `--qwen4` is Qwen4-35B-A3B, read out of the same way (R52): 16 q heads x 256 = 4096 q
    // rows, the same 2 kv heads x 256, 256 experts top-8 with 512-wide rows, shared expert 512,
    // hyper-connections 4 streams of 2048 mixed through a 256-wide low rank.  Without a flag it
    // stays Mini's block (24 q / 8 kv x 128, 128 experts top-8), which is what every layer number
    // in MEASUREMENTS.md up to R40 was taken with.
    const int nq = qwen4 ? 16 : 24;
    const int nkv = qwen4 ? 2 : qwen ? 2 : 8;
    const int D = qwen4 ? 256 : qwen ? 256 : 128;
    const int vocab = qwen4 ? 248320 : qwen ? 248320 : 201024;
    // MoE geometry follows the model shape the bench was given, so the phase is the
    // one that model actually has:
    //   Mini (H 2304): 128 experts, top-8,  moe_intermediate 1152 = H/2
    //                  -> gate|up 2304x2304, down 2304x1152 (R1's measured shapes)
    //   Qwen (H 2560): 512 experts, top-10, moe_intermediate  640 = H/4
    //                  -> gate|up 1280x2560, down 2560x640   (R2's measured shapes)
    //   Qwen4 (H 2048): 256 experts, top-8, moe_intermediate 512 = H/4 (the file's own
    //                  expert_feed_forward_length) -> gate|up 1024x2048, down 2048x512
    const bool mini_shape = !qwen && !qwen4;
    const int nexp = mini_shape ? 128 : qwen4 ? 256 : 512;
    const int ktop = mini_shape ? 8 : qwen4 ? 8 : 10;
    const int moe_inter = mini_shape ? H / 2 : qwen4 ? 512 : 640;
    const int shexp_ff = mini_shape ? H / 2 : qwen4 ? 512 : 640;   // expert_shared_feed_forward_length
    const int moe_rows = 2 * moe_inter, moe_k = H, down_rows = H, down_k = moe_inter;
    const int nblkH = H / QK8_0;                  // blocks per hidden vector
    const int nblkD = D / QK8_0;                  // blocks per head vector
    const int qrows = nq * D, kvrows = 2 * nkv * D;
    const int nblkO = qrows / QK8_0;               // blocks per concatenated head vector

    double r6_extra_us = 0;                       // R42's shared-expert + hyper-connection phases
    double r6_gdn_us = 0;                         // R54's GDN-class phase set (qwen4 only)
    double r6_qkv_gdn_us = 0, r6_qkv_attn_us = 0; // the two layer classes' qkv, kept apart
    double r6_out_proj_us = 0, r6_kv_write_us = 0;
    hipStream_t s; HIPCHK(hipStreamCreate(&s));
    // 64 cells per chunk by default: measured knees are nsplit 16 at T=1024 (23.5 us)
    // and 32-64 at T=8192 (90 us), i.e. chunk sizes below ~64 cells only add blocks.
    int nsplit = argc > 5 ? atoi(argv[5]) : nsplit_for(T);
    // the single-wave and 1-dim-per-lane arms hold all T scores in LDS, so they
    // only exist as comparison points at small contexts
    const bool small_T = T <= 8192;
    if (nsplit < 1) nsplit = 1;
    printf("layer: hidden %d, %d q / %d kv heads x %d dim, %d kv cells, "
           "%d layer-executions, attention split %d ways\n", H, nq, nkv, D, T, layers, nsplit);
    printf("  moe: %d experts, top-%d, gate|up %dx%d, down %dx%d\n", nexp, ktop, moe_rows, moe_k,
           down_rows, down_k);

    // ---- activations
    float * x   = dalloc(sizeof(float) * H);
    float * xn  = dalloc(sizeof(float) * H);       // second buffer (residual target)
    float * nw  = dalloc(sizeof(float) * H);       // rmsnorm weight
    int8_t * aq = (int8_t *)dalloc((size_t)nblkH * QK8_0);
    __half * ad = (__half *)dalloc(sizeof(__half) * nblkH);
    // Qwen4's full-attention layer projects query AND a sigmoid output gate from one matrix
    // (attn_q is 2 * n_head * n_embd_head rows, R52), so the qkv phase carries those rows too and
    // the gate sits after k/v in the layout.  The other two shapes have no output gate.
    const int qgate  = qwen4 ? qrows : 0;
    float * att = dalloc(sizeof(float) * (qrows + 2 * nkv * D + qgate));  // qkv / attention out
    int8_t * atq = (int8_t *)dalloc((size_t)nq * nblkD * QK8_0);   // attention Q (per head)
    __half * atd = (__half *)dalloc(sizeof(__half) * nq * nblkD);
    int8_t * aoq = (int8_t *)dalloc((size_t)nblkO * QK8_0);        // out-proj input (all heads)
    __half * aod = (__half *)dalloc(sizeof(__half) * nblkO);
    float * logits = dalloc(sizeof(float) * vocab);
    int * tok = (int *)dalloc(sizeof(int));
    float * pv = dalloc(sizeof(float) * 64);     // sampler scratch: 60 block winners
    int * pi = (int *)dalloc(sizeof(int) * 64);

    // ---- weights: qkv (qrows + 2*nkv*D rows over H) and out-proj (H rows over qrows)
    const int qkvrows = qrows + kvrows + qgate;
    int8_t * wq = (int8_t *)dalloc((size_t)qkvrows * nblkH * QK8_0);
    __half * wd = (__half *)dalloc(sizeof(__half) * qkvrows * nblkH);
    const int nblkDn = down_k / QK8_0;
    float * router = dalloc(sizeof(float) * nexp);
    int2 * assign = (int2 *)dalloc(sizeof(int2) * ktop);
    float * rw = dalloc(sizeof(float) * ktop);            // router scores
    int * rcounter; HIPCHK(hipMalloc(&rcounter, sizeof(int)));   // fused router's last-block counter
    HIPCHK(hipMemset(rcounter, 0, sizeof(int)));
    // The union kernel indexes expert weights by assign[].x, and only ktop experts
    // are stacked here, so the expert rows get their own identity mapping.  Reusing
    // the router's `assign` (expert ids 0..nexp-1) reads past the stack: at nexp 512
    // that is a page fault, at 128 it silently read garbage.
    int2 * assign_id = (int2 *)dalloc(sizeof(int2) * ktop);
    float * part = dalloc(sizeof(float) * (size_t)ktop * moe_rows);   // union output
    float * partd = dalloc(sizeof(float) * (size_t)ktop * down_rows);
    float * moeout = dalloc(sizeof(float) * H);
    int8_t * rq = (int8_t *)dalloc((size_t)nexp * nblkH * QK8_0);     // router weights
    __half * rd = (__half *)dalloc(sizeof(__half) * nexp * nblkH);
    // 10 stacked experts (the union kernel indexes slots 0..9 via assign[].x)
    // the shipped packs (R25/R26): gate|up as IQ2_XXS, down as IQ4_NL.  The down projection's K
    // is moe_intermediate (1152 at Mini's shape), which is *not* a multiple of 256 -- so no
    // 256-value block format can express it and the 32-value IQ4_NL is the only one of the two
    // that applies.  That is a property of the artifact, not of the kernel.
    const bool iq_ok = (moe_k % IQ2XXS_K) == 0;
    void * e2 = dalloc((size_t)ktop * moe_rows * (moe_k / IQ2XXS_K) * sizeof(iq2xxs_block));
    void * d4 = dalloc((size_t)ktop * down_rows * (down_k / QK4_NL) * sizeof(iq4nl_block));
    signed char * dks; HIPCHK(hipMalloc(&dks, 16));
    HIPCHK(hipMemcpy(dks, kvalues_iq4nl_h, 16, hipMemcpyHostToDevice));
    float * part2 = dalloc(sizeof(float) * (size_t)ktop * moe_rows);
    float * part4 = dalloc(sizeof(float) * (size_t)ktop * down_rows);
    // Q2_0 is the other 32/64-value format that can express this row length (64-value blocks)
    const bool q20_ok = (down_k % QK2_0) == 0 && ((down_k / QK8_0) % Q2_0_PER_Q8) == 0;
    void * d2q = dalloc((size_t)ktop * down_rows * (down_k / QK2_0) * sizeof(q20_block));
    float * part20 = dalloc(sizeof(float) * (size_t)ktop * down_rows);
    // The packs Qwen4-35B-A3B actually ships (R52, read from the GGUF's tensor types): gate|up is
    // IQ3_S (110 B per 256 values) and down is Q4_K (144 B per 256 sub-blocked into eight 32-value
    // lanes).  Both have a union kernel already (R16/R29) and both row lengths are expressible:
    // K 2048 = 8 IQ3_S blocks, K 512 = 2 Q4_K super-blocks = 16 Q8 blocks.
    const bool iq3s_ok = (moe_k % IQ3S_K) == 0 && ((moe_k / QK8_0) % IQ3S_SUPER) == 0 &&
                         (moe_k / QK8_0) <= 3 * WAVE;
    void * e3 = dalloc((size_t)ktop * moe_rows * (moe_k / IQ3S_K) * sizeof(iq3s_block));
    float * part3 = dalloc(sizeof(float) * (size_t)ktop * moe_rows);
    const bool q4k_ok = (down_k % QK_K) == 0 && ((down_k / QK8_0) % 8) == 0 &&
                        (down_k / QK8_0) <= 3 * WAVE;
    void * dkk = dalloc((size_t)ktop * down_rows * (down_k / QK_K) * sizeof(q4k_block));
    float * partk = dalloc(sizeof(float) * (size_t)ktop * down_rows);
    // which arm is the model's own pack: `--qwen4`'s file ships IQ3_S | Q4_K, every other shape
    // here ships IQ2_XXS gate|up and an IQ4_NL (or Q2_0) down (R25/R26/R28)
    const bool ship_iq3s = qwen4 && iq3s_ok, ship_q4k = qwen4 && q4k_ok;
    int8_t * eq = (int8_t *)dalloc((size_t)ktop * moe_rows * nblkH * QK8_0);
    __half * ed = (__half *)dalloc(sizeof(__half) * ktop * moe_rows * nblkH);
    int8_t * dq = (int8_t *)dalloc((size_t)ktop * down_rows * nblkDn * QK8_0);
    __half * dd = (__half *)dalloc(sizeof(__half) * ktop * down_rows * nblkDn);
    int8_t * lq = (int8_t *)dalloc((size_t)vocab * nblkH * QK8_0);   // LM head, vocab x H
    __half * ld = (__half *)dalloc(sizeof(__half) * vocab * nblkH);
    int8_t * oq = (int8_t *)dalloc((size_t)H * nblkO * QK8_0);
    __half * od = (__half *)dalloc(sizeof(__half) * H * nblkO);

    // ---- Q8 KV cache [nkv][T][nblk][32]
    // The KV buffers hold `Tcap` cells, not `T`.  The context plan at the bottom times a
    // Mini-class slot at `global_cells(MODEL_MINI, ctx)` = 262144 cells whatever the layer is
    // timed at, and until R46 it read that many cells out of a buffer allocated for `T`: an
    // out-of-bounds read that only ever printed a number by luck (a 2051-cell buffer against a
    // 262144-cell read is 285 MB past the end, and any change to the allocation order -- R46's
    // scratch -- turns it into a GPU page fault).  Sized for the largest class now, filled with a
    // benign pattern so the tail is the same bytes on every run; the first `T` cells are
    // overwritten with the real pack below, so every check above still runs on real data.
    const int Tcap = T > ctx_tokens ? T : ctx_tokens;
    const int nsmax = nsplit > nsplit_for(Tcap) ? nsplit : nsplit_for(Tcap);
    int8_t * kq = (int8_t *)dalloc((size_t)nkv * Tcap * nblkD * QK8_0);
    __half * kd = (__half *)dalloc(sizeof(__half) * nkv * Tcap * nblkD);
    const size_t nscr = attn_split_scratch(nq, nblkD, nsmax);
    float * pm = dalloc(sizeof(float) * nscr / 64 * 1);
    float * ps = dalloc(sizeof(float) * nscr / 64 * 1);
    float * pacc = dalloc(sizeof(float) * nscr);
    const size_t nscr4 = attn_split4_scratch(nq, nblkD * QK8_0, nsmax);
    float * pacc4 = dalloc(sizeof(float) * nscr4);
    int8_t * vq = (int8_t *)dalloc((size_t)nkv * Tcap * nblkD * QK8_0);
    __half * vd = (__half *)dalloc(sizeof(__half) * nkv * Tcap * nblkD);
    HIPCHK(hipMemset(kq, 0x11, (size_t)nkv * Tcap * nblkD * QK8_0));
    HIPCHK(hipMemset(vq, 0x11, (size_t)nkv * Tcap * nblkD * QK8_0));
    HIPCHK(hipMemset(kd, 0x22, sizeof(__half) * nkv * Tcap * nblkD));
    HIPCHK(hipMemset(vd, 0x22, sizeof(__half) * nkv * Tcap * nblkD));

    std::vector<float> hx(H), hw(H), hxf(H), hatt(nq * D + 2 * nkv * D + (qwen4 ? nq * D : 0)),
                       hlog(vocab);
    std::vector<float> hkf((size_t)nkv * T * D), hvf((size_t)nkv * T * D), hqf((size_t)nq * D);
    auto fill = [](std::vector<float> & v, int seed, float amp) {
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = amp * sinf((float)((i + (size_t)seed * 7919) % 100003) * 0.001f);
    };
    fill(hx, 1, 0.5f); fill(hw, 2, 1.0f); fill(hkf, 3, 0.5f); fill(hvf, 4, 0.5f);
    fill(hqf, 5, 0.5f); fill(hlog, 6, 1.0f);
    for (int i = 0; i < H; ++i) hw[i] = 1.f + 0.1f * hw[i];
    HIPCHK(hipMemcpy(x, hx.data(), sizeof(float) * H, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(nw, hw.data(), sizeof(float) * H, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(logits, hlog.data(), sizeof(float) * vocab, hipMemcpyHostToDevice));

    {   // weights and KV: pack on the host into the SoA layout the kernels read
        std::vector<int8_t> q((size_t)qkvrows * nblkH * QK8_0), o((size_t)H * nblkO * QK8_0);
        std::vector<__half> wds((size_t)qkvrows * nblkH), ods((size_t)H * nblkO);
        std::vector<float> row(std::max(H, qrows));
        for (int r = 0; r < qkvrows; ++r) {
            for (int i = 0; i < H; ++i)
                row[i] = 0.5f * sinf((float)((r * 131 + i * 17) % 10007) * 0.0013f);
            pack_q8_soa_row(row.data(), &q[(size_t)r * nblkH * QK8_0], &wds[(size_t)r * nblkH], H);
        }
        for (int r = 0; r < H; ++r) {
            for (int i = 0; i < qrows; ++i)
                row[i] = 0.5f * cosf((float)((r * 71 + i * 29) % 10009) * 0.0011f);
            pack_q8_soa_row(row.data(), &o[(size_t)r * nblkO * QK8_0], &ods[(size_t)r * nblkO], qrows);
        }
        std::vector<int8_t> qk((size_t)nkv * T * nblkD * QK8_0), qv((size_t)nkv * T * nblkD * QK8_0);
        std::vector<__half> dk((size_t)nkv * T * nblkD), dv((size_t)nkv * T * nblkD);
        for (int e = 0; e < nkv * T; ++e) {
            pack_q8_soa_row(&hkf[(size_t)e * D], &qk[(size_t)e * nblkD * QK8_0], &dk[(size_t)e * nblkD], D);
            pack_q8_soa_row(&hvf[(size_t)e * D], &qv[(size_t)e * nblkD * QK8_0], &dv[(size_t)e * nblkD], D);
        }
        {   // LM head weights: the same 0.5-amplitude pattern, packed SoA
            std::vector<int8_t> l((size_t)vocab * nblkH * QK8_0);
            std::vector<__half> ls((size_t)vocab * nblkH);
            std::vector<float> row2(H);
            for (int r = 0; r < vocab; ++r) {
                for (int i = 0; i < H; ++i)
                    row2[i] = 0.5f * sinf((float)((r * 37 + i * 11) % 10007) * 0.0017f);
                pack_q8_soa_row(row2.data(), &l[(size_t)r * nblkH * QK8_0], &ls[(size_t)r * nblkH], H);
            }
            HIPCHK(hipMemcpy(lq, l.data(), l.size(), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(ld, ls.data(), ls.size() * sizeof(__half), hipMemcpyHostToDevice));
        }
        {   // MoE weights: router (nexp x H), 10 stacked gate|up and down experts
            std::vector<int8_t> rqv((size_t)nexp * nblkH * QK8_0), eqv((size_t)ktop * moe_rows * nblkH * QK8_0),
                               dqv((size_t)ktop * down_rows * nblkDn * QK8_0);
            std::vector<__half> rdv((size_t)nexp * nblkH), edv((size_t)ktop * moe_rows * nblkH),
                                ddv((size_t)ktop * down_rows * nblkDn);
            std::vector<float> row3(H);
            for (int r = 0; r < nexp; ++r) {
                for (int i = 0; i < H; ++i) row3[i] = 0.3f * sinf((float)((r * 53 + i * 7) % 10009) * 0.0019f);
                pack_q8_soa_row(row3.data(), &rqv[(size_t)r * nblkH * QK8_0], &rdv[(size_t)r * nblkH], H);
            }
            for (int e = 0; e < ktop; ++e)
                for (int r = 0; r < moe_rows; ++r) {
                    for (int i = 0; i < H; ++i)
                        row3[i] = 0.4f * sinf((float)(((e * moe_rows + r) * 17 + i * 3) % 10007) * 0.0013f);
                    pack_q8_soa_row(row3.data(), &eqv[((size_t)e * moe_rows + r) * nblkH * QK8_0],
                                    &edv[(size_t)e * moe_rows * nblkH + (size_t)r * nblkH], H);
                    if (iq_ok) {
                        std::vector<iq2xxs_block> tmp(moe_k / IQ2XXS_K);
                        pack_iq2xxs_row(row3.data(), tmp.data(), H);
                        HIPCHK(hipMemcpy((iq2xxs_block *)e2 + ((size_t)e * moe_rows + r) * (moe_k / IQ2XXS_K),
                                         tmp.data(), tmp.size() * sizeof(iq2xxs_block),
                                         hipMemcpyHostToDevice));
                    }
                    if (iq3s_ok) {                 // Qwen4's gate|up pack (R52)
                        std::vector<iq3s_block> tmp3(moe_k / IQ3S_K);
                        pack_iq3s_row(row3.data(), tmp3.data(), H);
                        HIPCHK(hipMemcpy((iq3s_block *)e3 + ((size_t)e * moe_rows + r) * (moe_k / IQ3S_K),
                                         tmp3.data(), tmp3.size() * sizeof(iq3s_block),
                                         hipMemcpyHostToDevice));
                    }
                }
            std::vector<float> row4(down_k);
            for (int e = 0; e < ktop; ++e)
                for (int r = 0; r < down_rows; ++r) {
                    for (int i = 0; i < down_k; ++i)
                        row4[i] = 0.4f * cosf((float)(((e * down_rows + r) * 29 + i * 5) % 10009) * 0.0011f);
                    pack_q8_soa_row(row4.data(), &dqv[((size_t)e * down_rows + r) * nblkDn * QK8_0],
                                    &ddv[(size_t)e * down_rows * nblkDn + (size_t)r * nblkDn], down_k);
                    std::vector<iq4nl_block> tmp4(down_k / QK4_NL);
                    pack_iq4nl_row(row4.data(), tmp4.data(), down_k);
                    HIPCHK(hipMemcpy((iq4nl_block *)d4 + ((size_t)e * down_rows + r) * (down_k / QK4_NL),
                                     tmp4.data(), tmp4.size() * sizeof(iq4nl_block),
                                     hipMemcpyHostToDevice));
                    if (q20_ok) {
                        std::vector<q20_block> tmp20(down_k / QK2_0);
                        pack_q20_row(row4.data(), tmp20.data(), down_k);
                        HIPCHK(hipMemcpy((q20_block *)d2q + ((size_t)e * down_rows + r) * (down_k / QK2_0),
                                         tmp20.data(), tmp20.size() * sizeof(q20_block),
                                         hipMemcpyHostToDevice));
                    }
                    if (q4k_ok) {                  // Qwen4's down pack (R52)
                        std::vector<q4k_block> tmpk(down_k / QK_K);
                        pack_q4k_rows(row4.data(), tmpk.data(), down_k / QK_K);
                        HIPCHK(hipMemcpy((q4k_block *)dkk + ((size_t)e * down_rows + r) * (down_k / QK_K),
                                         tmpk.data(), tmpk.size() * sizeof(q4k_block),
                                         hipMemcpyHostToDevice));
                    }
                }
            HIPCHK(hipMemcpy(rq, rqv.data(), rqv.size(), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(rd, rdv.data(), rdv.size() * sizeof(__half), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(eq, eqv.data(), eqv.size(), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(ed, edv.data(), edv.size() * sizeof(__half), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(dq, dqv.data(), dqv.size(), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(dd, ddv.data(), ddv.size() * sizeof(__half), hipMemcpyHostToDevice));
        }
        HIPCHK(hipMemcpy(wq, q.data(), q.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(wd, wds.data(), wds.size() * sizeof(__half), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(oq, o.data(), o.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(od, ods.data(), ods.size() * sizeof(__half), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(kq, qk.data(), qk.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(kd, dk.data(), dk.size() * sizeof(__half), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(vq, qv.data(), qv.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(vd, dv.data(), dv.size() * sizeof(__half), hipMemcpyHostToDevice));

        // The cache above is host-packed, which a runner cannot do.  R35's write kernel is the
        // path the engine takes, so pin the two together on this bench's own bytes: write cell 0
        // with the kernel and require it to equal the host-packed row byte for byte.  Both writers
        // are pinned (R48 added the vectorised one, whose cost *is* in the phase table now: 6.4 us
        // per cell was 3.4x launch and byte stores, not bandwidth).
        {
            std::vector<float> kc((size_t)nkv * D), vc((size_t)nkv * D);
            for (int h = 0; h < nkv; ++h)
                for (int i = 0; i < D; ++i) {
                    kc[(size_t)h * D + i] = hkf[((size_t)h * T + 0) * D + i];
                    vc[(size_t)h * D + i] = hvf[((size_t)h * T + 0) * D + i];
                }
            float * dkc = dalloc(sizeof(float) * nkv * D), * dvc = dalloc(sizeof(float) * nkv * D);
            int8_t * wq1 = (int8_t *)dalloc((size_t)nkv * nblkD * QK8_0);
            __half * wd1 = (__half *)dalloc(sizeof(__half) * nkv * nblkD);
            int8_t * wv1 = (int8_t *)dalloc((size_t)nkv * nblkD * QK8_0);
            __half * wvd1 = (__half *)dalloc(sizeof(__half) * nkv * nblkD);
            HIPCHK(hipMemset(wq1, 0, (size_t)nkv * nblkD * QK8_0));
            HIPCHK(hipMemset(wv1, 0, (size_t)nkv * nblkD * QK8_0));
            HIPCHK(hipMemcpy(dkc, kc.data(), sizeof(float) * kc.size(), hipMemcpyHostToDevice));
            HIPCHK(hipMemcpy(dvc, vc.data(), sizeof(float) * vc.size(), hipMemcpyHostToDevice));
            launch_kv_write(dkc, dvc, wq1, wd1, wv1, wvd1, nkv, D, 1, 0, s);
            HIPCHK(hipStreamSynchronize(s));
            std::vector<int8_t> gq1((size_t)nkv * nblkD * QK8_0), gv1(gq1.size());
            std::vector<__half> gd1((size_t)nkv * nblkD), gvd1(gd1.size());
            HIPCHK(hipMemcpy(gq1.data(), wq1, gq1.size(), hipMemcpyDeviceToHost));
            HIPCHK(hipMemcpy(gv1.data(), wv1, gv1.size(), hipMemcpyDeviceToHost));
            HIPCHK(hipMemcpy(gd1.data(), wd1, gd1.size() * sizeof(__half), hipMemcpyDeviceToHost));
            HIPCHK(hipMemcpy(gvd1.data(), wvd1, gvd1.size() * sizeof(__half), hipMemcpyDeviceToHost));
            const size_t oq0 = 0, od0 = 0;                 // cell 0 of head 0 in the host arrays
            const int kdiff = memcmp(&gq1[0], &qk[oq0], (size_t)nblkD * QK8_0) ||
                              memcmp(&gv1[0], &qv[oq0], (size_t)nblkD * QK8_0) ||
                              memcmp(&gd1[0], &dk[od0], sizeof(__half) * nblkD) ||
                              memcmp(&gvd1[0], &dv[od0], sizeof(__half) * nblkD);
            printf("  kv write      k_kv_write vs this bench's host-pack, cell 0 head 0: %s\n",
                   kdiff ? "DIFFERS" : "byte-identical");
            if (kdiff) return 1;
            // R48: the vectorised writer, same requirement -- 32 byte stores became two 16-byte
            // stores, and a rounding change would be invisible downstream but ruin reruns.
            HIPCHK(hipMemset(wq1, 0, (size_t)nkv * nblkD * QK8_0));
            HIPCHK(hipMemset(wv1, 0, (size_t)nkv * nblkD * QK8_0));
            HIPCHK(hipMemset(wd1, 0, sizeof(__half) * nkv * nblkD));
            HIPCHK(hipMemset(wvd1, 0, sizeof(__half) * nkv * nblkD));
            launch_kv_write_vec(dkc, dvc, wq1, wd1, wv1, wvd1, nkv, D, 1, 0, s, 32);
            HIPCHK(hipStreamSynchronize(s));
            HIPCHK(hipMemcpy(gq1.data(), wq1, gq1.size(), hipMemcpyDeviceToHost));
            HIPCHK(hipMemcpy(gv1.data(), wv1, gv1.size(), hipMemcpyDeviceToHost));
            HIPCHK(hipMemcpy(gd1.data(), wd1, gd1.size() * sizeof(__half), hipMemcpyDeviceToHost));
            HIPCHK(hipMemcpy(gvd1.data(), wvd1, gvd1.size() * sizeof(__half), hipMemcpyDeviceToHost));
            const int vdiff = memcmp(&gq1[0], &qk[oq0], (size_t)nblkD * QK8_0) ||
                              memcmp(&gv1[0], &qv[oq0], (size_t)nblkD * QK8_0) ||
                              memcmp(&gd1[0], &dk[od0], sizeof(__half) * nblkD) ||
                              memcmp(&gvd1[0], &dv[od0], sizeof(__half) * nblkD);
            printf("  kv write vec  k_kv_write_vec (two 16 B stores) vs the same pack: %s\n",
                   vdiff ? "DIFFERS" : "byte-identical");
            if (vdiff) return 1;
        }
    }

    // ---- smoke: every phase against its CPU model on one launch
    float worst = 0.f;
    {
        launch_rmsnorm_q8(x, nw, aq, ad, 1e-6f, nblkH, 1, s);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<int8_t> gq((size_t)nblkH * QK8_0);
        std::vector<__half> gd(nblkH);
        HIPCHK(hipMemcpy(gq.data(), aq, gq.size(), hipMemcpyDeviceToHost));
        HIPCHK(hipMemcpy(gd.data(), ad, gd.size() * sizeof(__half), hipMemcpyDeviceToHost));
        std::vector<float> xh; std::vector<int8_t> rq; std::vector<__half> rd;
        rmsnorm_q8_ref(hx.data(), hw.data(), H, 1e-6f, xh, rq, rd);
        int qdiff = 0;
        for (size_t i = 0; i < rq.size(); ++i) qdiff += (rq[i] != gq[i]);
        for (int b = 0; b < nblkH; ++b) {
            const float r = __half2float(rd[b]), g = __half2float(gd[b]);
            worst = fmaxf(worst, fabsf(r - g) / fmaxf(1e-6f, fabsf(r)));
        }
        printf("  norm+quant   %d/%zu int8 values differ, max scale rel err %.1e\n",
               qdiff, rq.size(), worst);
        if (qdiff || worst > 2e-3f) return 1;

        // R46: the same quantiser with one block per token and two lanes per Q8 block.  The
        // sum-of-squares is combined in a different order, so inv may differ by an ulp; what has to
        // hold is that the bytes still match the reference and land within a rounding step.
        int8_t * bq; __half * bd;
        HIPCHK(hipMalloc(&bq, (size_t)nblkH * QK8_0));
        HIPCHK(hipMalloc(&bd, nblkH * sizeof(__half)));
        auto run_blk = [&](int th, bool one_barrier) {
            if (one_barrier) {
                if (th == 256) launch_rmsnorm_q8_block<1>(x, nw, bq, bd, 1e-6f, nblkH, 1, s, 256);
                else           launch_rmsnorm_q8_block<1>(x, nw, bq, bd, 1e-6f, nblkH, 1, s, 512);
            } else {
                switch (th) {
                    case 64:  launch_rmsnorm_q8_block<0>(x, nw, bq, bd, 1e-6f, nblkH, 1, s, 64); break;
                    case 128: launch_rmsnorm_q8_block<0>(x, nw, bq, bd, 1e-6f, nblkH, 1, s, 128); break;
                    case 512: launch_rmsnorm_q8_block<0>(x, nw, bq, bd, 1e-6f, nblkH, 1, s, 512); break;
                    default:  launch_rmsnorm_q8_block<0>(x, nw, bq, bd, 1e-6f, nblkH, 1, s, 256); break;
                }
            }
        };
        const std::vector<std::pair<int, bool>> arms{{64, false}, {128, false}, {256, false},
                                                     {512, false}, {256, true}, {512, true}};
        for (auto a : arms) {
            HIPCHK(hipMemset(bq, 0, (size_t)nblkH * QK8_0));
            run_blk(a.first, a.second);
            HIPCHK(hipStreamSynchronize(s));
            std::vector<int8_t> g2((size_t)nblkH * QK8_0);
            std::vector<__half> h2(nblkH);
            HIPCHK(hipMemcpy(g2.data(), bq, g2.size(), hipMemcpyDeviceToHost));
            HIPCHK(hipMemcpy(h2.data(), bd, nblkH * sizeof(__half), hipMemcpyDeviceToHost));
            int d_ref = 0, d_wave = 0;
            float w2 = 0.f;
            for (size_t i = 0; i < rq.size(); ++i) {
                d_ref += (rq[i] != g2[i]);
                d_wave += (gq[i] != g2[i]);
            }
            for (int b = 0; b < nblkH; ++b) {
                const float r = __half2float(rd[b]), g = __half2float(h2[b]);
                w2 = fmaxf(w2, fabsf(r - g) / fmaxf(1e-6f, fabsf(r)));
            }
            printf("  norm+quant blk  threads %3d %s: %d/%zu differ vs ref, %d vs the wave kernel, "
                   "max scale rel err %.1e\n", a.first, a.second ? "1 barrier " : "2 barriers", d_ref,
                   rq.size(), d_wave, w2);
            if (d_ref > (int)rq.size() / 200 || w2 > 2e-3f) return 1;
        }
        // R47: the add and the norm in one launch.  The residual stream and the phase's output come
        // from the host so the reference is exact, and both KEEP arms must reproduce the two-step
        // result -- the fp32 sum and the packed bytes -- byte for byte.
        fill(hxf, 21, 0.5f);
        std::vector<float> hsum(H), xh2;
        for (int i = 0; i < H; ++i) hsum[i] = hxf[i] + hx[i];
        std::vector<int8_t> rq2;
        std::vector<__half> rd2;
        rmsnorm_q8_ref(hsum.data(), hw.data(), H, 1e-6f, xh2, rq2, rd2);
        HIPCHK(hipMemcpy(x, hx.data(), sizeof(float) * H, hipMemcpyHostToDevice));
        for (auto a : std::vector<std::pair<int, int>>{{0, 256}, {1, 256}, {1, 512}, {1, 128}}) {
            HIPCHK(hipMemcpy(xn, hxf.data(), sizeof(float) * H, hipMemcpyHostToDevice));
            HIPCHK(hipMemset(aq, 0, (size_t)nblkH * QK8_0));
            if (a.first == 0) launch_rmsnorm_q8_add_block<0>(xn, x, nw, xn, aq, ad, 1e-6f, nblkH, 1,
                                                            s, a.second);
            else              launch_rmsnorm_q8_add_block<1>(xn, x, nw, xn, aq, ad, 1e-6f, nblkH, 1,
                                                            s, a.second);
            HIPCHK(hipStreamSynchronize(s));
            std::vector<int8_t> g3((size_t)nblkH * QK8_0);
            std::vector<__half> h3(nblkH);
            std::vector<float> s3(H);
            HIPCHK(hipMemcpy(g3.data(), aq, g3.size(), hipMemcpyDeviceToHost));
            HIPCHK(hipMemcpy(h3.data(), ad, nblkH * sizeof(__half), hipMemcpyDeviceToHost));
            HIPCHK(hipMemcpy(s3.data(), xn, sizeof(float) * H, hipMemcpyDeviceToHost));
            int d_ref = 0, d_two = 0, xd = 0;
            float w3 = 0.f;
            for (size_t i = 0; i < rq2.size(); ++i) {
                d_ref += (rq2[i] != g3[i]);
                d_two += (rq[i] != g3[i]);          // vs norm(x) alone: expected to differ
            }
            for (int b = 0; b < nblkH; ++b) {
                const float r = __half2float(rd2[b]), g = __half2float(h3[b]);
                w3 = fmaxf(w3, fabsf(r - g) / fmaxf(1e-6f, fabsf(r)));
            }
            for (int i = 0; i < H; ++i) xd += (memcmp(&s3[i], &hsum[i], sizeof(float)) != 0);
            printf("  norm+q add    keep %d threads %3d: %d/%zu differ vs ref, %d vs norm(x) alone, "
                   "xout %d/%d differ, max scale rel err %.1e\n", a.first, a.second, d_ref,
                   rq2.size(), d_two, xd, H, w3);
            if (d_ref || xd || w3 > 2e-3f) return 1;
        }
        HIPCHK(hipMemcpy(x, hx.data(), sizeof(float) * H, hipMemcpyHostToDevice));
        HIPCHK(hipFree(bq)); HIPCHK(hipFree(bd));
    }
    {
        launch_gemv_soa<1, true>(wq, wd, aq, ad, att, qkvrows, nblkH, s);
        HIPCHK(hipStreamSynchronize(s));
        HIPCHK(hipMemcpy(hatt.data(), att, sizeof(float) * qkvrows, hipMemcpyDeviceToHost));
        std::vector<int8_t> aqv((size_t)nblkH * QK8_0);
        std::vector<__half> adv(nblkH);
        HIPCHK(hipMemcpy(aqv.data(), aq, aqv.size(), hipMemcpyDeviceToHost));
        HIPCHK(hipMemcpy(adv.data(), ad, adv.size() * sizeof(__half), hipMemcpyDeviceToHost));
        std::vector<int8_t> wqv((size_t)qkvrows * nblkH * QK8_0);
        std::vector<__half> wdv((size_t)qkvrows * nblkH);
        HIPCHK(hipMemcpy(wqv.data(), wq, wqv.size(), hipMemcpyDeviceToHost));
        HIPCHK(hipMemcpy(wdv.data(), wd, wdv.size() * sizeof(__half), hipMemcpyDeviceToHost));
        std::vector<float> want(qkvrows);
        float vmax = 0.f, err = 0.f;
        for (int r = 0; r < qkvrows; ++r) {
            want[r] = dot_q8_soa_ref(&wqv[(size_t)r * nblkH * QK8_0], &wdv[(size_t)r * nblkH],
                                     aqv.data(), adv.data(), nblkH);
            vmax = fmaxf(vmax, fabsf(want[r]));
        }
        for (int r = 0; r < qkvrows; ++r) err = fmaxf(err, fabsf(hatt[r] - want[r]) / fmaxf(1e-3f, vmax));
        printf("  qkv gemv     %d rows, max rel err %.1e\n", qkvrows, err);
        if (err > 2e-3f) return 1;
        // pack the q rows for attention (fp32 head vector -> Q8 SoA)
        std::vector<int8_t> sq((size_t)nq * nblkD * QK8_0);
        std::vector<__half> sdv(nq * nblkD);
        for (int h = 0; h < nq; ++h)
            pack_q8_soa_row(&hatt[(size_t)h * D], &sq[(size_t)h * nblkD * QK8_0], &sdv[h * nblkD], D);
        HIPCHK(hipMemcpy(atq, sq.data(), sq.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(atd, sdv.data(), sdv.size() * sizeof(__half), hipMemcpyHostToDevice));
        for (int h = 0; h < nq; ++h) std::copy(&hatt[(size_t)h * D], &hatt[(size_t)h * D] + D, &hqf[(size_t)h * D]);
    }
    {
        std::vector<float> want;
        attn_ref(hqf, hkf, hvf, nq, nkv, T, D, want);
        if (small_T) {           // the LDS-bound arms only exist as references at small T
            launch_attn_decode_q8(atq, atd, kq, kd, vq, vd, att, nq, nkv, T, nblkD, s);
            HIPCHK(hipStreamSynchronize(s));
            std::vector<float> got((size_t)nq * D);
            HIPCHK(hipMemcpy(got.data(), att, sizeof(float) * got.size(), hipMemcpyDeviceToHost));
            printf("  attention    1 wave/head, max rel err %.1e\n", relerr(got, want));
            if (relerr(got, want) > 3e-2f) return 1;     // Q8 V/quantisation noise
            launch_attn_split_q8(atq, atd, kq, kd, vq, vd, att, pm, ps, pacc, nq, nkv, T,
                                 nblkD, nsplit, s);
            HIPCHK(hipStreamSynchronize(s));
            std::vector<float> got2((size_t)nq * D);
            HIPCHK(hipMemcpy(got2.data(), att, sizeof(float) * got2.size(), hipMemcpyDeviceToHost));
            printf("  attention    split %d ways, max rel err %.1e (vs the 1-wave arm %.1e)\n",
                   nsplit, relerr(got2, want), relerr(got2, got));
            if (relerr(got2, want) > 3e-2f) return 1;
        }
        launch_attn_split4_q8(atq, atd, kq, kd, vq, vd, att, pm, ps, pacc4, nq, nkv, T, nblkD,
                              nsplit, s);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> got3((size_t)nq * D);
        HIPCHK(hipMemcpy(got3.data(), att, sizeof(float) * got3.size(), hipMemcpyDeviceToHost));
        printf("  attention    4 dims/lane, split %d ways, max rel err %.1e\n",
               nsplit, relerr(got3, want));
        if (relerr(got3, want) > 3e-2f) return 1;
        launch_attn_split4g_q8(atq, atd, kq, kd, vq, vd, att, pm, ps, pacc4, nq, nkv, T, nblkD,
                               nsplit, s);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> got4((size_t)nq * D);
        HIPCHK(hipMemcpy(got4.data(), att, sizeof(float) * got4.size(), hipMemcpyDeviceToHost));
        printf("  attention    gqa group in one block (%d/%d heads), max rel err %.1e "
               "(vs 4dim %.1e)\n", nq, nkv, relerr(got4, want), relerr(got4, got3));
        if (relerr(got4, want) > 3e-2f) return 1;
        launch_attn_split4q_q8(atq, atd, kq, kd, vq, vd, att, pm, ps, pacc4, nq, nkv, T, nblkD,
                               nsplit, s);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> got5((size_t)nq * D);
        HIPCHK(hipMemcpy(got5.data(), att, sizeof(float) * got5.size(), hipMemcpyDeviceToHost));
        printf("  attention    Q in registers, max rel err %.1e (vs 4dim %.1e)\n",
               relerr(got5, want), relerr(got5, got3));
        if (relerr(got5, want) > 3e-2f) return 1;
    }
    {   // router: GEMV then top-k, against sigmoid + full sort on the host
        launch_gemv_soa<1, true>(rq, rd, aq, ad, router, nexp, nblkH, s);
        launch_router_topk(router, assign, rw, nexp, ktop, 1, s);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> hlog2(nexp);
        std::vector<int2> gasn(ktop);
        std::vector<float> grw(ktop);
        HIPCHK(hipMemcpy(hlog2.data(), router, sizeof(float) * nexp, hipMemcpyDeviceToHost));
        HIPCHK(hipMemcpy(gasn.data(), assign, sizeof(int2) * ktop, hipMemcpyDeviceToHost));
        HIPCHK(hipMemcpy(grw.data(), rw, sizeof(float) * ktop, hipMemcpyDeviceToHost));
        std::vector<int> order(nexp);
        for (int i = 0; i < nexp; ++i) order[i] = i;
        std::vector<float> sg(nexp);
        for (int i = 0; i < nexp; ++i) sg[i] = 1.f / (1.f + expf(-hlog2[i]));
        std::partial_sort(order.begin(), order.begin() + ktop, order.end(),
                          [&](int a, int b) { return sg[a] != sg[b] ? sg[a] > sg[b] : a < b; });
        int bad = 0;
        float wmax = 0.f;
        for (int r = 0; r < ktop; ++r) {
            if (gasn[r].x != order[r]) ++bad;
            wmax = fmaxf(wmax, fabsf(grw[r] - sg[order[r]]));
        }
        printf("  router topk  %d/%d experts differ, max weight err %.1e\n", bad, ktop, wmax);
        if (bad || wmax > 1e-5f) return 1;
        {   // R39: the same selection, fused into the router GEMV's tail (last block to finish)
            std::vector<int2> fasn(ktop);
            std::vector<float> frw(ktop);
            launch_router_gemv_topk(rq, rd, aq, ad, router, rcounter, assign, rw, nexp, nblkH, nexp,
                                    ktop, 1, s);
            HIPCHK(hipStreamSynchronize(s));
            HIPCHK(hipMemcpy(fasn.data(), assign, sizeof(int2) * ktop, hipMemcpyDeviceToHost));
            HIPCHK(hipMemcpy(frw.data(), rw, sizeof(float) * ktop, hipMemcpyDeviceToHost));
            int fbad = 0;
            float fwmax = 0.f;
            for (int r = 0; r < ktop; ++r) {
                if (fasn[r].x != order[r]) ++fbad;
                fwmax = fmaxf(fwmax, fabsf(frw[r] - sg[order[r]]));
            }
            printf("  router fused %d/%d experts differ from the two-launch path, max weight err %.1e\n",
                   fbad, ktop, fwmax);
            if (fbad || fwmax > 1e-5f) return 1;
        }
        // the union kernel takes (expert, token) slots 0..ktop-1; identity for the
        // stacked weights, separate from the router's `assign`
        std::vector<int2> idn(ktop);
        for (int r = 0; r < ktop; ++r) idn[r] = make_int2(r, 0);
        HIPCHK(hipMemcpy(assign_id, idn.data(), sizeof(int2) * ktop, hipMemcpyHostToDevice));
    }
    {   // spike test: a single maximum in a known place isolates the reduce.  Exact
        // ties are only ordered within a block (the cross-block combine is an
        // atomicMax on the value), so the assertion is on the value at the returned
        // index, never on which of two equal maxima wins.
        std::vector<float> spike(vocab, -1.f);
        spike[5] = 10.f;
        float * sp = dalloc(sizeof(float) * vocab);
        HIPCHK(hipMemcpy(sp, spike.data(), sizeof(float) * vocab, hipMemcpyHostToDevice));
        launch_argmax(sp, tok, pv, pi, vocab, s);
        HIPCHK(hipStreamSynchronize(s));
        int g = -1; HIPCHK(hipMemcpy(&g, tok, sizeof(int), hipMemcpyDeviceToHost));
        printf("  sampler      spike argmax %d, reference 5\n", g);
        if (g != 5) return 1;
        spike[5] = -1.f; spike[200000] = 20.f;
        HIPCHK(hipMemcpy(sp, spike.data(), sizeof(float) * vocab, hipMemcpyHostToDevice));
        launch_argmax(sp, tok, pv, pi, vocab, s);
        HIPCHK(hipStreamSynchronize(s));
        HIPCHK(hipMemcpy(&g, tok, sizeof(int), hipMemcpyDeviceToHost));
        printf("  sampler      spike argmax %d, reference 200000\n", g);
        if (g != 200000) return 1;
        hipFree(sp);
    }
    {   // the out-projection's input is the concatenated head vector, so it is packed
        // from what attention actually produced rather than from a synthetic row
        std::vector<float> hout((size_t)qrows);
        HIPCHK(hipMemcpy(hout.data(), att, sizeof(float) * hout.size(), hipMemcpyDeviceToHost));
        std::vector<int8_t> sq((size_t)nblkO * QK8_0);
        std::vector<__half> sdv(nblkO);
        pack_q8_soa_row(hout.data(), sq.data(), sdv.data(), qrows);
        HIPCHK(hipMemcpy(aoq, sq.data(), sq.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(aod, sdv.data(), sdv.size() * sizeof(__half), hipMemcpyHostToDevice));
    }

    {   // the shipped packs against the Q8 repack on the same rows: they hold the same numbers up
        // to quantisation, which is the check this phase never had
        launch_gemv_moe_union(eq, ed, aq, ad, part, assign_id, moe_rows, nblkH, ktop, s);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> a8((size_t)ktop * moe_rows);
        HIPCHK(hipMemcpy(a8.data(), part, sizeof(float) * a8.size(), hipMemcpyDeviceToHost));
        launch_gemv_moe_union(dq, dd, atq, atd, partd, assign_id, down_rows, nblkDn, ktop, s);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> d8((size_t)ktop * down_rows);
        HIPCHK(hipMemcpy(d8.data(), partd, sizeof(float) * d8.size(), hipMemcpyDeviceToHost));
        if (iq_ok) {
            launch_gemv_moe_union_iq2xxs(e2, aq, ad, part2, assign_id, moe_rows, nblkH, ktop, s);
            HIPCHK(hipStreamSynchronize(s));
            std::vector<float> a2((size_t)ktop * moe_rows);
            HIPCHK(hipMemcpy(a2.data(), part2, sizeof(float) * a2.size(), hipMemcpyDeviceToHost));
            printf("  experts up   IQ2_XXS vs the Q8 repack: %.1e (quantisation difference only)\n",
                   relerr(a2, a8));
        } else {
            printf("  experts up   IQ2_XXS skipped: K %d is not a multiple of %d\n", moe_k, IQ2XXS_K);
        }
        if (iq3s_ok) {                 // the pack Qwen4 ships, same check (R52)
            launch_gemv_moe_union_iq3s(e3, aq, ad, part3, assign_id, moe_rows, nblkH, ktop, s);
            HIPCHK(hipStreamSynchronize(s));
            std::vector<float> a3((size_t)ktop * moe_rows);
            HIPCHK(hipMemcpy(a3.data(), part3, sizeof(float) * a3.size(), hipMemcpyDeviceToHost));
            printf("  experts up   IQ3_S vs the Q8 repack: %.1e (quantisation difference only)\n",
                   relerr(a3, a8));
            if (relerr(a3, a8) > 0.5f) return 1;      // a wiring/gross-error gate, not a bit gate
            // ...and to a CPU reference on the same bytes, which a band cannot do: slot 0 row 0,
            // the same synthetic row the packer above saw, dotted by dot_iq3s_q8_ref.
            std::vector<int8_t> haq((size_t)nblkH * QK8_0);
            std::vector<__half> had(nblkH);
            HIPCHK(hipMemcpy(haq.data(), aq, haq.size(), hipMemcpyDeviceToHost));
            HIPCHK(hipMemcpy(had.data(), ad, had.size() * sizeof(__half), hipMemcpyDeviceToHost));
            std::vector<float> hrow(H);
            for (int i = 0; i < H; ++i) hrow[i] = 0.4f * sinf((float)((i * 3) % 10007) * 0.0013f);
            std::vector<iq3s_block> hb(H / IQ3S_K);
            pack_iq3s_row(hrow.data(), hb.data(), H);
            const float want3 = dot_iq3s_q8_ref(hb.data(), haq.data(), had.data(), nblkH);
            const float e3r = fabsf(a3[0] - want3) / fmaxf(1e-3f, fabsf(want3));
            printf("  experts up   IQ3_S slot 0 row 0: kernel %.6f, CPU %.6f (%.1e)\n",
                   a3[0], want3, e3r);
            if (e3r > 2e-3f) return 1;
        }
        launch_gemv_moe_union_iq4nl<1>(d4, atq, atd, part4, assign_id, down_rows, nblkDn, ktop, s, dks);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> d4v((size_t)ktop * down_rows);
        HIPCHK(hipMemcpy(d4v.data(), part4, sizeof(float) * d4v.size(), hipMemcpyDeviceToHost));
        printf("  experts down IQ4_NL vs the Q8 repack: %.1e (quantisation difference only)\n",
               relerr(d4v, d8));
        if (q20_ok) {
            launch_gemv_moe_union_q20(d2q, atq, atd, part20, assign_id, down_rows, nblkDn, ktop, s);
            HIPCHK(hipStreamSynchronize(s));
            std::vector<float> d20((size_t)ktop * down_rows);
            HIPCHK(hipMemcpy(d20.data(), part20, sizeof(float) * d20.size(), hipMemcpyDeviceToHost));
            printf("  experts down Q2_0 vs the Q8 repack: %.1e (quantisation difference only)\n",
                   relerr(d20, d8));
        }
        if (q4k_ok) {                  // the pack Qwen4 ships, same check (R52)
            launch_gemv_moe_union_q4k(dkk, atq, atd, partk, assign_id, down_rows, nblkDn, ktop, s);
            HIPCHK(hipStreamSynchronize(s));
            std::vector<float> dk4((size_t)ktop * down_rows);
            HIPCHK(hipMemcpy(dk4.data(), partk, sizeof(float) * dk4.size(), hipMemcpyDeviceToHost));
            printf("  experts down Q4_K vs the Q8 repack: %.1e (quantisation difference only)\n",
                   relerr(dk4, d8));
            std::vector<int8_t> haq((size_t)nblkDn * QK8_0);
            std::vector<__half> had(nblkDn);
            HIPCHK(hipMemcpy(haq.data(), atq, haq.size(), hipMemcpyDeviceToHost));
            HIPCHK(hipMemcpy(had.data(), atd, had.size() * sizeof(__half), hipMemcpyDeviceToHost));
            std::vector<float> hrow(down_k);
            for (int i = 0; i < down_k; ++i)
                hrow[i] = 0.4f * cosf((float)((i * 5) % 10009) * 0.0011f);
            std::vector<q4k_block> hb(down_k / QK_K);
            pack_q4k_rows(hrow.data(), hb.data(), down_k / QK_K);
            const float wantk = dot_q4k_q8_ref(hb.data(), haq.data(), had.data(), nblkDn);
            const float ekr = fabsf(dk4[0] - wantk) / fmaxf(1e-3f, fabsf(wantk));
            printf("  experts down Q4_K slot 0 row 0: kernel %.6f, CPU %.6f (%.1e)\n",
                   dk4[0], wantk, ekr);
            if (ekr > 2e-3f) return 1;
            // R53: the lanes-per-row arm, on the same bytes.  Its sum order differs (16-lane
            // reduction, four rows per wave), so this is a value check and not a byte check --
            // the same relation R43's narrow GEMV arm is held to.
            if (q4k_ok) {
                std::vector<float> kn((size_t)ktop * down_rows, 0.f);
                HIPCHK(hipMemcpy(partk, kn.data(), sizeof(float) * kn.size(), hipMemcpyHostToDevice));
                launch_gemv_moe_union_q4k_any(dkk, atq, atd, partk, assign_id, down_rows, nblkDn, ktop, s);
                HIPCHK(hipStreamSynchronize(s));
                HIPCHK(hipMemcpy(kn.data(), partk, sizeof(float) * kn.size(), hipMemcpyDeviceToHost));
                const float enr = relerr(kn, dk4);
                const float ekr2 = fabsf(kn[0] - wantk) / fmaxf(1e-3f, fabsf(wantk));
                printf("  experts down Q4_K lpr %d: vs the 64-lane arm %.1e, slot 0 row 0 vs CPU %.1f "
                       "(%.1e)\n", q4k_union_lpr_for(nblkDn), enr, kn[0], ekr2);
                if (enr > 1e-5f || ekr2 > 2e-3f) return 1;
                // and put the 64-lane arm's numbers back, so the phase table below times what it names
                launch_gemv_moe_union_q4k(dkk, atq, atd, partk, assign_id, down_rows, nblkDn, ktop, s);
                HIPCHK(hipStreamSynchronize(s));
            }
        }
    }

    // every line above with a `bytes` column is either in the layer total or explicitly out of
    // it.  Since R25/R26 the expert phase in the total is the *shipped* pack rather than the Q8
    // repack the plan has abandoned: IQ2_XXS for gate|up, and for down the fastest 32/64-value
    // pack the row length allows (Q2_0 when K % 64 == 0, else IQ4_NL) -- the 256-value block
    // formats cannot express a down projection whose K is not a multiple of 256, which both
    // models' moe_intermediate is not (R28).

    // ---- timing, one phase at a time
    auto timeit = [&](int n, auto && fn) {
        fn(); HIPCHK(hipStreamSynchronize(s));
        hipEvent_t a, b; HIPCHK(hipEventCreate(&a)); HIPCHK(hipEventCreate(&b));
        HIPCHK(hipEventRecord(a, s));
        for (int i = 0; i < n; ++i) fn();
        HIPCHK(hipEventRecord(b, s));
        HIPCHK(hipEventSynchronize(b));
        float ms = 0; HIPCHK(hipEventElapsedTime(&ms, a, b));
        hipEventDestroy(a); hipEventDestroy(b);
        return ms * 1e3 / n;                              // us per call
    };

    // Two arms, alternating batches, best-of per arm.  The graph comparison below cannot use
    // `timeit` twice: R40 timed the two arms back to back, and the card's clocks drift over a run
    // -- re-measured that way the same sequence came out 60 us *slower* as a graph in one log and
    // 32 us faster in another, both wrong.  Interleaved batches put both arms in one thermal
    // window, which is what tools/best_of.py does across processes.
    auto timeit_vs = [&](int n, int passes, auto && A, auto && B, double * pa, double * pb) {
        hipEvent_t a, b; HIPCHK(hipEventCreate(&a)); HIPCHK(hipEventCreate(&b));
        A(); B(); HIPCHK(hipStreamSynchronize(s));
        *pa = 0.0; *pb = 0.0;
        for (int p = 0; p < passes; ++p) {
            HIPCHK(hipEventRecord(a, s));
            for (int i = 0; i < n; ++i) A();
            HIPCHK(hipEventRecord(b, s));
            HIPCHK(hipEventSynchronize(b));
            float ms = 0.f; HIPCHK(hipEventElapsedTime(&ms, a, b));
            const double ua = ms * 1e3 / n;
            HIPCHK(hipEventRecord(a, s));
            for (int i = 0; i < n; ++i) B();
            HIPCHK(hipEventRecord(b, s));
            HIPCHK(hipEventSynchronize(b));
            HIPCHK(hipEventElapsedTime(&ms, a, b));
            const double ub = ms * 1e3 / n;
            if (*pa == 0.0 || ua < *pa) *pa = ua;
            if (*pb == 0.0 || ub < *pb) *pb = ub;
        }
        hipEventDestroy(a); hipEventDestroy(b);
    };

    // K and V are read once per *query* head, and nq/nkv query heads share a kv head
    const double kv_bytes = (double)nq * T * 2 * D * 1.0625;
    const double w_bytes  = (double)(qkvrows * H + H * qrows) * 1.0625;
    printf("\n  phase        us/layer   bytes         GB/s   note\n");
    struct Row { const char * name; double us; double bytes; const char * note; } rows[] = {
        {"norm+quant", timeit(iters, [&] { launch_rmsnorm_q8(x, nw, aq, ad, 1e-6f, nblkH, 1, s); }),
         2.0 * H * 4, "one wave per token, 2 passes (the R1 arm, reference)"},
        {"norm+q 128t", timeit(iters, [&] {
            launch_rmsnorm_q8_block(x, nw, aq, ad, 1e-6f, nblkH, 1, s, 128); }),
         2.0 * H * 4, "one block per token, 2 lanes/32 values"},
        {"norm+q 256t", timeit(iters, [&] {
            launch_rmsnorm_q8_block(x, nw, aq, ad, 1e-6f, nblkH, 1, s, 256); }),
         2.0 * H * 4, "4 waves, 16 values/lane (R46, now folded below)"},
        {"norm+q 512t", timeit(iters, [&] {
            launch_rmsnorm_q8_block(x, nw, aq, ad, 1e-6f, nblkH, 1, s, 512); }),
         2.0 * H * 4, "8 waves, 16 values/lane"},
        {"norm+q 256 1b", timeit(iters, [&] {
            launch_rmsnorm_q8_block<1>(x, nw, aq, ad, 1e-6f, nblkH, 1, s, 256); }),
         2.0 * H * 4, "one barrier: every thread reduces the wave partials"},
        {"norm+q 512 1b", timeit(iters, [&] {
            launch_rmsnorm_q8_block<1>(x, nw, aq, ad, 1e-6f, nblkH, 1, s, 512); }),
         2.0 * H * 4, "8 waves, one barrier"},
        {"norm+q add", timeit(iters, [&] {
            launch_rmsnorm_q8_add_block<0>(xn, x, nw, xn, aq, ad, 1e-6f, nblkH, 1, s, 256); }),
         3.0 * H * 4, "R47: add + norm + quant, one launch"},
        {"norm+q addK", timeit(iters, [&] {
            launch_rmsnorm_q8_add_block<1>(xn, x, nw, xn, aq, ad, 1e-6f, nblkH, 1, s, 256); }),
         3.0 * H * 4, "in the total (R47): the sums kept in registers across the barrier"},
        {"norm+q addK512", timeit(iters, [&] {
            launch_rmsnorm_q8_add_block<1>(xn, x, nw, xn, aq, ad, 1e-6f, nblkH, 1, s, 512); }),
         3.0 * H * 4, "8 waves, sums in registers"},
        {"norm+q addK128", timeit(iters, [&] {
            launch_rmsnorm_q8_add_block<1>(xn, x, nw, xn, aq, ad, 1e-6f, nblkH, 1, s, 128); }),
         3.0 * H * 4, "2 waves, 32 values/lane in registers (NB 2)"},
        {"qkv  gemv",  timeit(std::max(20, iters / 4), [&] {
            launch_gemv_soa<1, true>(wq, wd, aq, ad, att, qkvrows, nblkH, s); }),
         (double)qkvrows * H * 1.0625, "v7, batch 1"},
        {"attn wave1", small_T ? timeit(std::max(20, iters / 4), [&] {
            launch_attn_decode_q8(atq, atd, kq, kd, vq, vd, att, nq, nkv, T, nblkD, s); }) : 0.0,
         kv_bytes, small_T ? "Q8 K+V, 1 wave per head-tile" : "skipped: LDS"},
        {"attn 1dim", small_T ? timeit(std::max(20, iters / 4), [&] {
            launch_attn_split_q8(atq, atd, kq, kd, vq, vd, att, pm, ps, pacc, nq, nkv, T, nblkD,
                                 nsplit, s); }) : 0.0,
         kv_bytes, small_T ? "1 dim/lane" : "skipped: LDS"},
        {"attn abl noV", timeit(std::max(20, iters / 4), [&] {
            launch_attn_split4abl_q8(atq, atd, kq, kd, vq, vd, att, pm, ps, pacc4, nq, nkv, T,
                                     nblkD, nsplit, 1, s); })},
        {"attn abl noQK", timeit(std::max(20, iters / 4), [&] {
            launch_attn_split4abl_q8(atq, atd, kq, kd, vq, vd, att, pm, ps, pacc4, nq, nkv, T,
                                     nblkD, nsplit, 2, s); })},
        {"attn abl none", timeit(std::max(20, iters / 4), [&] {
            launch_attn_split4abl_q8(atq, atd, kq, kd, vq, vd, att, pm, ps, pacc4, nq, nkv, T,
                                     nblkD, nsplit, 3, s); })},
        {"attn 4dim qreg", timeit(std::max(20, iters / 4), [&] {
            launch_attn_split4q_q8(atq, atd, kq, kd, vq, vd, att, pm, ps, pacc4, nq, nkv, T, nblkD,
                                   nsplit, s); })},
        {"attn 4dim grp", timeit(std::max(20, iters / 4), [&] {
            launch_attn_split4g_q8(atq, atd, kq, kd, vq, vd, att, pm, ps, pacc4, nq, nkv, T, nblkD,
                                   nsplit, s); })},
        {"attn 4dim", timeit(std::max(20, iters / 4), [&] {
            launch_attn_split4_q8(atq, atd, kq, kd, vq, vd, att, pm, ps, pacc4, nq, nkv, T, nblkD,
                                  nsplit, s); }),
         kv_bytes, "4 dims/lane"},
        {"out proj",   timeit(std::max(20, iters / 4), [&] {
            launch_gemv_soa_any<1, true>(oq, od, aoq, aod, xn, H, nblkO, s); }),
         (double)H * qrows * 1.0625, "soa lane-per-block"},
        {"kv write",   timeit(iters, [&] {
            launch_kv_write_vec(att + qrows, att + qrows + nkv * D, kq, kd, vq, vd, nkv, D, T,
                                T > 1 ? T - 1 : 0, s, 32); }),
         (double)2 * nkv * nblkD * (QK8_0 + (int)sizeof(__half)),
         "the cell this token produces, vectorised (R48)"},
        {"kv write s", timeit(iters, [&] {
            launch_kv_write(att + qrows, att + qrows + nkv * D, kq, kd, vq, vd, nkv, D, T,
                            T > 1 ? T - 1 : 0, s); }),
         (double)2 * nkv * nblkD * (QK8_0 + (int)sizeof(__half)), "R35's writer, 32 byte stores"},
        {"residual",   timeit(iters, [&] { launch_residual_add(xn, x, H, s); }),
         2.0 * H * 4, "one launch (folded into the norm by R47)"},
        {"sampler",    timeit(iters, [&] { launch_argmax(logits, tok, pv, pi, vocab, s); }),
         (double)vocab * 4, "argmax over the vocab"},
        {"router",     timeit(std::max(20, iters / 4), [&] {
            launch_router(rq, rd, aq, ad, router, rcounter, assign, rw, nexp, nblkH, nexp, ktop, 1, s); }),
         (double)nexp * H * 1.0625, "gemv + ballot top-k, one entry point (R39)"},
        {"router gemv", timeit(std::max(20, iters / 4), [&] {
            launch_gemv_soa<1, true>(rq, rd, aq, ad, router, nexp, nblkH, s); }),
         (double)nexp * H * 1.0625, "arm: the GEMV alone"},
        {"router topk", timeit(iters, [&] { launch_router_topk(router, assign, rw, nexp, ktop, 1, s); }),
         0, "arm: sigmoid + butterfly top-k, the old second launch"},
        {"router fused", timeit(iters, [&] {
            launch_router_gemv_topk(rq, rd, aq, ad, router, rcounter, assign, rw, nexp, nblkH, nexp,
                                    ktop, 1, s); }),
         (double)nexp * H * 1.0625, "arm: gemv + top-k in one launch"},
        {"router ballot", timeit(iters, [&] {
            launch_gemv_soa<1, true>(rq, rd, aq, ad, router, nexp, nblkH, s);
            launch_router_topk_v<true>(router, assign, rw, nexp, ktop, 1, s); }),
         (double)nexp * H * 1.0625, "arm: gemv + ballot top-k, two launches"},
        {"experts up iq", iq_ok ? timeit(std::max(20, iters / 4), [&] {
            launch_gemv_moe_union_iq2xxs(e2, aq, ad, part2, assign_id, moe_rows, nblkH, ktop, s); }) : 0.0,
         (double)ktop * moe_rows * moe_k * (98.0 / 256.0), "IQ2_XXS, the shipped pack"},
        {"experts up iq3s", iq3s_ok ? timeit(std::max(20, iters / 4), [&] {
            launch_gemv_moe_union_iq3s(e3, aq, ad, part3, assign_id, moe_rows, nblkH, ktop, s); }) : 0.0,
         iq3s_ok ? (double)ktop * moe_rows * moe_k * (110.0 / 256.0) : 0.0,
         "IQ3_S, the pack Qwen4 ships"},
        // R53: the entry point a runner calls, lanes-per-row chosen from nblk -- 16 lanes for
        // Qwen4's K=512 (16 blocks, four rows in a wave), 64 above
        {"experts dn q4k", q4k_ok ? timeit(std::max(20, iters / 4), [&] {
            launch_gemv_moe_union_q4k_any(dkk, atq, atd, partk, assign_id, down_rows, nblkDn, ktop, s); }) : 0.0,
         q4k_ok ? (double)ktop * down_rows * down_k * (144.0 / 256.0) : 0.0,
         "Q4_K, the pack Qwen4 ships"},
        {"experts dn q4k64", q4k_ok ? timeit(std::max(20, iters / 4), [&] {
            launch_gemv_moe_union_q4k(dkk, atq, atd, partk, assign_id, down_rows, nblkDn, ktop, s); }) : 0.0,
         q4k_ok ? (double)ktop * down_rows * down_k * (144.0 / 256.0) : 0.0,
         "arm: one lane per block, 48 of 64 idle at this K (R52)"},
        {"experts dn q2", q20_ok ? timeit(std::max(20, iters / 4), [&] {
            launch_gemv_moe_union_q20(d2q, atq, atd, part20, assign_id, down_rows, nblkDn, ktop, s); }) : 0.0,
         (double)ktop * down_rows * down_k * (18.0 / 64.0), "Q2_0, the 64-value alternative"},
        {"experts dn iq", timeit(std::max(20, iters / 4), [&] {
            launch_gemv_moe_union_iq4nl<1>(d4, atq, atd, part4, assign_id, down_rows, nblkDn, ktop,
                                          s, dks); }),
         (double)ktop * down_rows * down_k * (18.0 / 32.0), "IQ4_NL, the shipped pack"},
        {"experts up", timeit(std::max(20, iters / 4), [&] {
            launch_gemv_moe_union(eq, ed, aq, ad, part, assign_id, moe_rows, nblkH, ktop, s); }),
         (double)ktop * moe_rows * H * 1.0625, "union over the routed experts"},
        {"experts down", timeit(std::max(20, iters / 4), [&] {
            launch_gemv_moe_union(dq, dd, atq, atd, partd, assign_id, down_rows, nblkDn, ktop, s); }),
         (double)ktop * down_rows * down_k * 1.0625, "union over the routed experts"},
        {"moe combine", timeit(iters, [&] {
            launch_moe_ring1_add(partd, rw, assign_id, x, moeout, ktop, H, 1, s); }),
         2.0 * H * 4, "ring-1 sum folded into the residual add"},
        {"lm head",    timeit(std::max(10, iters / 10), [&] {
            launch_gemv_soa<1, true>(lq, ld, aq, ad, logits, vocab, nblkH, s); }),
         (double)vocab * H * 1.0625, "vocab x H, once per token"},
    };
    // ---- R42: the phases a Qwen layer has that the Mini-shaped table never counted
    //
    // The file's own tensors: one shared expert per layer (gate|up 2x640 rows over 2560, down 2560
    // rows over 640) and the hyper-connection mixer, four streams of 2560 mixed through a 320-wide
    // low rank (hc_*_down 320x10240, hc_*_up 10240x320, hc_*_inject 4x10240) twice per layer -- once
    // around attention, once around the FFN.  That is 19.2 MB of the layer's bytes, and until now
    // the projection did not include it.
    {
        const int shexp_rows = 2 * shexp_ff;                   // gate|up for the shared expert
        const int shexp_k = H;
        const int shexp_dn_rows = H, shexp_dn_k = shexp_ff;
        const int hc = mini_shape ? 0 : 4;                     // hyper_connection.count
        const int hc_dim = mini_shape ? 0 : hc * H;            // hc streams x hidden (10240 / 8192)
        const int hc_lr = mini_shape ? 0 : qwen4 ? 256 : 320;   // hyper_connection.low_rank
        int8_t * swq = (int8_t *)dalloc((size_t)shexp_rows * (shexp_k / QK8_0) * QK8_0);
        __half * swd = (__half *)dalloc(sizeof(__half) * shexp_rows * (shexp_k / QK8_0));
        int8_t * sdq = (int8_t *)dalloc((size_t)shexp_dn_rows * (shexp_dn_k / QK8_0) * QK8_0);
        __half * sdd = (__half *)dalloc(sizeof(__half) * shexp_dn_rows * (shexp_dn_k / QK8_0));
        // the mixer's weights, zeroed: the timing does not read their values, only their bytes
        const size_t hcd_nblk = (size_t)hc_lr * (hc_dim / QK8_0);    // 320 rows over 10240
        const size_t hcu_nblk = (size_t)hc_dim * (hc_lr / QK8_0);    // 10240 rows over 320
        const size_t hci_nblk = (size_t)4 * (hc_dim / QK8_0);        // 4 rows over 10240
        int8_t * hcd = (int8_t *)dalloc(hcd_nblk * QK8_0);
        __half * hcdd = (__half *)dalloc(sizeof(__half) * hcd_nblk);
        int8_t * hcu = (int8_t *)dalloc(hcu_nblk * QK8_0);
        __half * hcud = (__half *)dalloc(sizeof(__half) * hcu_nblk);
        int8_t * hci = (int8_t *)dalloc(hci_nblk * QK8_0);
        __half * hcid = (__half *)dalloc(sizeof(__half) * hci_nblk);
        int8_t * hcq; __half * hcd_act;
        HIPCHK(hipMalloc(&hcq, (size_t)(hc_dim / QK8_0) * QK8_0));
        HIPCHK(hipMalloc(&hcd_act, sizeof(__half) * (hc_dim / QK8_0)));
        HIPCHK(hipMemset(hcq, 0, (size_t)(hc_dim / QK8_0) * QK8_0));
        HIPCHK(hipMemset(hcd_act, 0, sizeof(__half) * (hc_dim / QK8_0)));
        HIPCHK(hipMemset(hcd, 0, hcd_nblk * QK8_0));
        HIPCHK(hipMemset(hcdd, 0, sizeof(__half) * hcd_nblk));
        HIPCHK(hipMemset(hcu, 0, hcu_nblk * QK8_0));
        HIPCHK(hipMemset(hcud, 0, sizeof(__half) * hcu_nblk));
        HIPCHK(hipMemset(hci, 0, hci_nblk * QK8_0));
        HIPCHK(hipMemset(hcid, 0, sizeof(__half) * hci_nblk));

        printf("\n  the rest of a Qwen layer (R42): the shared expert and the hyper-connection mixer\n");
        double extra = 0;
        auto row = [&](const char * name, double us, double bytes, const char * note) {
            printf("  %-12s %8.2f %9.1f kB %6.0f   %s\n", name, us, bytes / 1024.0,
                   bytes / (us * 1e3), note);
            extra += us;
        };
        if (!mini_shape) {
            // one mixer = down to the low rank, back up to hc x hidden, plus the hc-row inject
            auto mixer = [&] {
                launch_gemv_soa_any<1, true>(hcd, hcdd, hcq, hcd_act, part, hc_lr, hc_dim / QK8_0, s);
                launch_gemv_soa_any<1, true>(hcu, hcud, hcq, hcd_act, logits, hc_dim, hc_lr / QK8_0, s);
                launch_gemv_soa_any<1, true>(hci, hcid, hcq, hcd_act, part, 4, hc_dim / QK8_0, s);
            };
            char note[96];
            row("shexp gate|up", timeit(std::max(20, iters / 4), [&] {
                    launch_gemv_soa_any<1, true>(swq, swd, aq, ad, part, shexp_rows, nblkH, s); }),
                (double)shexp_rows * shexp_k * 1.0625,
                (snprintf(note, sizeof note, "shared expert, 2x%d rows over %d", shexp_ff, H), note));
            row("shexp down", timeit(std::max(20, iters / 4), [&] {
                    launch_gemv_soa_any<1, true>(sdq, sdd, aoq, aod, xn, shexp_dn_rows,
                                                 shexp_dn_k / QK8_0, s); }),
                (double)shexp_dn_rows * shexp_dn_k * 1.0625,
                (snprintf(note, sizeof note, "%d rows over %d", shexp_dn_rows, shexp_dn_k), note));
            row("hc mixer attn", timeit(std::max(20, iters / 4), mixer),
                2.0 * (double)hc_lr * hc_dim * 1.0625 + 4.0 * hc_dim * 1.0625,
                (snprintf(note, sizeof note, "down %dx%d + up %dx%d + inject 4x%d", hc_lr, hc_dim,
                          hc_dim, hc_lr, hc_dim), note));
            row("hc mixer ffn", timeit(std::max(20, iters / 4), mixer),
                2.0 * (double)hc_lr * hc_dim * 1.0625 + 4.0 * hc_dim * 1.0625, "the same, around the FFN");
            printf("  %-12s %8.2f            %.1f MB of bytes the projection was not counting\n",
                   "the rest", extra,
                   ((double)shexp_rows * shexp_k + (double)shexp_dn_rows * shexp_dn_k +
                    4.0 * hc_lr * hc_dim + 8.0 * hc_dim) * 1.0625 / 1e6);
        } else {
            printf("  (Mini's geometry: no hyper-connections, shared expert is counted above)\n");
        }
        hipFree(swq); hipFree(swd); hipFree(sdq); hipFree(sdd);
        hipFree(hcd); hipFree(hcu); hipFree(hci); hipFree(hcq); hipFree(hcd_act);
        r6_extra_us = extra;                      // carried into the projection below
    }

    // ---- R54: the GDN-class phases, which the attention layer above does not have and which the
    // projection used to charge as "the same as an attention layer".  A recurrent layer projects its
    // qkvz with one 12288-row GEMV (q 4096 | k 4096 | v 4096 | z 4096 -- the file's attn_qkv_gate),
    // runs the gated delta-net step, and projects back with ssm_out (4096 rows over 4096), which is
    // twice the attention layer's out-projection.
    {
        const gdn_shape G = GDN_QWEN4;
        const int CH = G.conv_channels(), KD = G.key_dim(), GD = G.head_dim, GIN = G.inner;
        int8_t * gwq = (int8_t *)dalloc((size_t)G.qkvz_rows() * nblkH * QK8_0);
        __half * gwd = (__half *)dalloc(sizeof(__half) * G.qkvz_rows() * nblkH);
        int8_t * goq = (int8_t *)dalloc((size_t)H * (GIN / QK8_0) * QK8_0);
        __half * god = (__half *)dalloc(sizeof(__half) * H * (GIN / QK8_0));
        float * gsst = dalloc(sizeof(float) * G.state_floats());
        float * gsst2 = dalloc(sizeof(float) * G.state_floats());
        float * gconv = dalloc(sizeof(float) * G.conv_state_floats());
        float * gconv2 = dalloc(sizeof(float) * G.conv_state_floats());
        float * gkern = dalloc(sizeof(float) * G.conv_k * CH);
        float * gqkv = dalloc(sizeof(float) * CH);
        float * gxq = dalloc(sizeof(float) * G.qkvz_rows());
        float * gz = dalloc(sizeof(float) * GIN);
        float * gout = dalloc(sizeof(float) * GIN);
        float * ggate = dalloc(sizeof(float) * G.n_v_heads);
        float * gbeta = dalloc(sizeof(float) * G.n_v_heads);
        float * gadt = dalloc(sizeof(float) * G.n_v_heads);      // ssm_dt.bias
        float * galpha = dalloc(sizeof(float) * G.n_v_heads);    // the alpha rows of ssm_beta_alpha
        float * gbta = dalloc(sizeof(float) * G.n_v_heads);      // and its beta rows
        float * gnorm = dalloc(sizeof(float) * GD);
        float * gsa = dalloc(sizeof(float) * G.n_v_heads);       // ssm_a = -exp(A_log)
        for (auto * p : {gwq, (int8_t *)goq}) (void)p;
        HIPCHK(hipMemset(gwq, 0, (size_t)G.qkvz_rows() * nblkH * QK8_0));
        HIPCHK(hipMemset(goq, 0, (size_t)H * (GIN / QK8_0) * QK8_0));
        for (float * p : {gsst, gsst2}) HIPCHK(hipMemset(p, 0, sizeof(float) * G.state_floats()));
        for (float * p : {gconv, gconv2}) HIPCHK(hipMemset(p, 0, sizeof(float) * G.conv_state_floats()));
        HIPCHK(hipMemset(gkern, 0, sizeof(float) * (size_t)G.conv_k * CH));
        for (float * p : {gqkv, gxq, gz, gout}) (void)p;
        HIPCHK(hipMemset(gqkv, 0, sizeof(float) * CH));
        HIPCHK(hipMemset(gxq, 0, sizeof(float) * G.qkvz_rows()));
        HIPCHK(hipMemset(gz, 0, sizeof(float) * GIN));
        for (float * p : {ggate, gbeta, gadt, galpha, gbta, gsa})
            HIPCHK(hipMemset(p, 0, sizeof(float) * G.n_v_heads));
        HIPCHK(hipMemset(gnorm, 0, sizeof(float) * GD));

        printf("\n  the GDN-class phases (R54): a recurrent layer's projection and step\n");
        double gdn_extra = 0, qkvz_us = 0;
        auto grow = [&](const char * name, double us, double bytes, const char * note) {
            printf("  %-12s %8.2f %9.1f kB %6.0f   %s\n", name, us, bytes / 1024.0,
                   bytes / (us * 1e3), note);
            gdn_extra += us;
            return us;
        };
        qkvz_us = grow("qkvz gdn", timeit(std::max(20, iters / 4), [&] {
                 launch_gemv_soa_any<1, true>(gwq, gwd, aq, ad, part, G.qkvz_rows(), nblkH, s); }),
             (double)G.qkvz_rows() * H * 1.0625, "12288 rows over 2048: q|k|v|z in one projection");
        grow("ssm out", timeit(std::max(20, iters / 4), [&] {
                 launch_gemv_soa_any<1, true>(goq, god, aoq, aod, xn, H, GIN / QK8_0, s); }),
             (double)H * GIN * 1.0625, "2048 rows over 4096 -- twice the attention layer's out-proj");
        grow("gdn step", timeit(std::max(20, iters / 4), [&] {
                 launch_gdn_step_layer(G, gconv, gconv2, gkern, gxq, gqkv, gsa, gadt, gbta, galpha,
                                       gsst, gout, gz, gnorm, ggate, gbeta, s); }),
             (2.0 * G.state_floats() * 4 + 4.2 * sizeof(float) * CH + 2.0 * GIN * 4) / 1e6 * 1e6,
             "conv, qk norm, gate, 32 x 128x128 fp32, norm+gate");
        printf("  %-12s %8.2f            %.1f MB of state traffic per layer\n", "gdn total",
               gdn_extra, 2.0 * G.state_floats() * 4 / 1e6);
        r6_gdn_us = gdn_extra;             // the GDN layer's own phases, in the mixed projection below
        r6_qkv_gdn_us = qkvz_us;           // the 12288-row projection the attention layer does not have
        r6_qkv_attn_us = 0;                // filled from the phase table below
    }

    // ---- the layer as a graph (R40)
    //
    // PLAN 3.3/3.1.1: the graph is built once and replayed, because "48 layers x ~10 launches is
    // 3 ms/token of pure overhead".  The phase table above times each launch on its own; this
    // measures the *sequence* the runner would issue -- the same 9 launches, once as dispatches and
    // once captured into a HIP graph -- so the difference is the dispatch cost and nothing else.
    {
        auto seq = [&] {
            launch_rmsnorm_q8_add_block<1>(xn, x, nw, xn, aq, ad, 1e-6f, nblkH, 1, s, 256);
            launch_gemv_soa<1, true>(wq, wd, aq, ad, att, qkvrows, nblkH, s);
            launch_attn_split4_q8(atq, atd, kq, kd, vq, vd, att, pm, ps, pacc4, nq, nkv, T, nblkD,
                                  nsplit, s);
            launch_gemv_soa_any<1, true>(oq, od, aoq, aod, xn, H, nblkO, s);
            // R48: the cell this layer produces, written before the next token's attention can read
            // it.  It cannot be deferred across layers while the attention reads its own cell out of
            // the packed cache (that is what the batched arm in r19_kv is for), so it is one launch
            // per layer-execution and it belongs in the sequence.
            launch_kv_write_vec(att + qrows, att + qrows + nkv * D, kq, kd, vq, vd, nkv, D, T,
                                T > 1 ? T - 1 : 0, s, 32);
            // R47: the residual add is the next layer's fused norm; the graph below carries one
            // fewer launch than R40's did.
            launch_router(rq, rd, aq, ad, router, rcounter, assign, rw, nexp, nblkH, nexp, ktop, 1, s);
            if (ship_iq3s)     launch_gemv_moe_union_iq3s(e3, aq, ad, part3, assign_id, moe_rows, nblkH, ktop, s);
            else if (iq_ok)    launch_gemv_moe_union_iq2xxs(e2, aq, ad, part2, assign_id, moe_rows, nblkH, ktop, s);
            if (ship_q4k)      launch_gemv_moe_union_q4k(dkk, atq, atd, partk, assign_id, down_rows, nblkDn, ktop, s);
            else if (q20_ok)   launch_gemv_moe_union_q20(d2q, atq, atd, part20, assign_id, down_rows, nblkDn, ktop, s);
            else               launch_gemv_moe_union_iq4nl<1>(d4, atq, atd, part4, assign_id, down_rows, nblkDn,
                                                              ktop, s, dks);
            launch_moe_ring1_add(partd, rw, assign_id, x, moeout, ktop, H, 1, s);
        };
        const int launches = 8 + (ship_iq3s || iq_ok ? 1 : 0);
        seq();
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> hseq(H);
        HIPCHK(hipMemcpy(hseq.data(), x, sizeof(float) * H, hipMemcpyDeviceToHost));

        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        HIPCHK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
        seq();
        HIPCHK(hipStreamEndCapture(s, &graph));
        HIPCHK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        size_t nodes = 0;
        HIPCHK(hipGraphGetNodes(graph, nullptr, &nodes));
        seq();
        HIPCHK(hipStreamSynchronize(s));
        std::vector<float> hgraph(H);
        HIPCHK(hipMemcpy(hgraph.data(), x, sizeof(float) * H, hipMemcpyDeviceToHost));
        HIPCHK(hipGraphLaunch(exec, s));
        HIPCHK(hipStreamSynchronize(s));
        HIPCHK(hipMemcpy(hgraph.data(), x, sizeof(float) * H, hipMemcpyDeviceToHost));
        float dmax = 0.f, vmax = 0.f;
        for (int i = 0; i < H; ++i) vmax = std::max(vmax, fabsf(hseq[i]));
        for (int i = 0; i < H; ++i) dmax = std::max(dmax, fabsf(hgraph[i] - hseq[i]));
        double us_seq = 0.0, us_graph = 0.0;
        timeit_vs(std::max(10, iters / 4), 5, seq, [&] { hipGraphLaunch(exec, s); }, &us_seq,
                  &us_graph);
        printf("\n  the layer as a graph: %d launches %.2f us, one graph launch %.2f us "
               "(%.1f us saved, %.0fx), %zu nodes, hidden state %.1e apart\n",
               launches, us_seq, us_graph, us_seq - us_graph, us_seq / us_graph, nodes, dmax);
        printf("           that is %.2f ms/token of dispatch at %d slots: %.2f -> %.2f ms/token\n",
               (us_seq - us_graph) * layers / 1000.0, layers, us_seq * layers / 1000.0,
               us_graph * layers / 1000.0);
        if (dmax > 1e-5f) { printf("  graph output differs from the launch sequence\n"); return 1; }
        hipGraphExecDestroy(exec);
        hipGraphDestroy(graph);

        // Where does a graph *start* to matter?  Sixteen of the smallest kernel this layer has
        // (the residual add, ~2.3 us) as 16 dispatches against one graph of 16 nodes: that is the
        // regime PLAN 3.1.1's "1.6 us per dispatch" describes, and the layer above is not in it.
        {
            const int N = 16;
            auto tiny = [&] { for (int i = 0; i < N; ++i) launch_residual_add(xn, x, H, s); };
            hipGraph_t g2 = nullptr;
            hipGraphExec_t e2 = nullptr;
            tiny();
            HIPCHK(hipStreamSynchronize(s));
            HIPCHK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
            tiny();
            HIPCHK(hipStreamEndCapture(s, &g2));
            HIPCHK(hipGraphInstantiate(&e2, g2, nullptr, nullptr, 0));
            double us_tiny = 0.0, us_tiny_g = 0.0;
            timeit_vs(std::max(10, iters / 4), 5, tiny, [&] { hipGraphLaunch(e2, s); }, &us_tiny,
                      &us_tiny_g);
            printf("  the dispatch floor: %d x residual add %.2f us, as one graph %.2f us "
                   "(%.2f us/launch vs %.2f, %.0f%% ) -- the only place a graph pays is a chain of "
                   "kernels this short\n", N, us_tiny, us_tiny_g, us_tiny / N, us_tiny_g / N,
                   100.0 * (us_tiny - us_tiny_g) / us_tiny);
            hipGraphExecDestroy(e2);
            hipGraphDestroy(g2);
        }
    }

    double rows_norm_wave = 0.0, rows_norm_blk = 0.0;   // for the interleaving control below
    double total = 0, head = 0, us_attn = 0;
    for (auto & r : rows) {
        printf("  %-12s %8.2f %9.1f kB %6.0f   %s\n", r.name, r.us, r.bytes / 1024.0,
               r.bytes / (r.us * 1e3), r.note);
        if (r.name == std::string("qkv  gemv")) r6_qkv_attn_us = r.us;
        else if (r.name == std::string("out proj")) r6_out_proj_us = r.us;
        else if (r.name == std::string("kv write")) r6_kv_write_us = r.us;
        if (r.name == std::string("norm+quant")) rows_norm_wave = r.us;
        else if (r.name == std::string("norm+q 256t")) rows_norm_blk = r.us;
        if (r.name == std::string("lm head")) head = r.us;
        else if (r.name == std::string("experts up iq")) { if (!qwen4) total += r.us; }   // shipped
        else if (r.name == std::string("experts up iq3s")) { if (qwen4) total += r.us; } // Qwen4's
        else if (r.name == std::string("experts dn q4k")) { if (qwen4) total += r.us; }  // Qwen4's
        else if (r.name == std::string("experts dn q4k64")) { /* the LPR-64 arm, kept as the reference */ }
        // down: the fastest applicable 32/64-value pack, which is Q2_0 wherever the row length
        // allows it (K % 64 == 0) -- the 256-value block formats cannot express these rows (R28)
        else if (r.name == std::string("experts dn q2")) { if (!qwen4 && q20_ok) total += r.us; }
        else if (r.name == std::string("experts dn iq")) { if (!qwen4 && !q20_ok) total += r.us; }
        else if (r.name == std::string("experts up")) { /* Q8 repack: the reference arm */ }
        else if (r.name == std::string("experts down")) { /* Q8 repack: the reference arm */ }
        else if (r.name == std::string("router gemv") || r.name == std::string("router topk") ||
                 r.name == std::string("router fused") || r.name == std::string("router ballot")) {
            /* router arms: "router" above is the one in the total (R39) */
        }
        else if (r.name == std::string("kv write s")) { /* R35's writer, kept as the reference */ }
        else if (r.name == std::string("norm+q addK")) { total += r.us; }  // R47: add + norm + quant
        else if (r.name == std::string("residual")) { /* folded into the norm above (R47) */ }
        else if (r.name == std::string("norm+q 256t")) { /* the separate norm, kept as the reference */ }
        else if (r.name == std::string("norm+quant")) { /* the wave version, kept as the reference */ }
        else if (strncmp(r.name, "norm+q ", 7) == 0) {
            /* R46 block-per-token variants: the other thread counts, not in the total */
        }
        else if (r.name == std::string("attn 4dim")) { us_attn = r.us; total += r.us; }
        else if (r.name == std::string("attn wave1")) { /* superseded: not in the total */ }
        else if (r.name == std::string("attn 1dim")) { /* superseded by split4 */ }
        else if (r.name == std::string("attn 4dim grp")) { /* an ablation, not in the total */ }
        else if (r.name == std::string("attn 4dim qreg")) { /* an ablation, not in the total */ }
        else if (strncmp(r.name, "attn abl", 8) == 0) { /* an ablation, not in the total */ }
        else total += r.us;
    }
    // R47's fold, measured the way R46 says to measure it: the two arms interleaved into one
    // thermal window.  The rows above time each arm separately, and this layer's total moves
    // +-1.5 us between runs, which is the same size as the saving below -- so the fold is the arm
    // comparison that matters, not the total.
    {
        double us_two = 0.0, us_fold = 0.0;
        timeit_vs(std::max(20, iters / 2), 5,
                  [&] {
                      launch_residual_add(xn, x, H, s);
                      launch_rmsnorm_q8_block(xn, nw, aq, ad, 1e-6f, nblkH, 1, s, 256);
                  },
                  [&] {
                      launch_rmsnorm_q8_add_block<1>(xn, x, nw, xn, aq, ad, 1e-6f, nblkH, 1, s, 256);
                  },
                  &us_two, &us_fold);
        printf("  %-12s %8.2f -> %8.2f us   %.2f us saved (%.2fx), one launch less: the residual "
               "stream is read once instead of three times\n", "the fold:", us_two, us_fold,
               us_two - us_fold, us_two / us_fold);
        // The control for the same effect on R46's split: two launches that follow each other overlap
        // their ramps, so a row table that times each arm alone adds up to more than the sequence
        // costs.  This says by how much, for the smallest pair in the layer.
        double us_wave = 0.0, us_blk = 0.0;
        timeit_vs(std::max(20, iters / 2), 5,
                  [&] { launch_rmsnorm_q8(x, nw, aq, ad, 1e-6f, nblkH, 1, s); },
                  [&] { launch_rmsnorm_q8_block(x, nw, aq, ad, 1e-6f, nblkH, 1, s, 256); },
                  &us_wave, &us_blk);
        printf("           control, the same arms alone in the table above: %.2f and %.2f us; "
               "interleaved: %.2f and %.2f us (%.2fx)\n",
               rows_norm_wave, rows_norm_blk, us_wave, us_blk, us_wave / us_blk);
    }
    printf("  %-12s %8.2f            dense weights per layer stream at %.0f GB/s\n",
           "layer total", total, w_bytes / ((total - us_attn) * 1e3));
    // R53: the one claim in R52's table that was a defect rather than a measurement -- the Q4_K
    // union at K=512, where 48 of 64 lanes were idle.  Interleaved, because the arms differ by a
    // few us and this card's clock moves that much between runs.
    if (q4k_ok) {
        double us64 = 0.0, uslpr = 0.0;
        timeit_vs(std::max(20, iters / 4), 5,
                  [&] { launch_gemv_moe_union_q4k(dkk, atq, atd, partk, assign_id, down_rows, nblkDn,
                                                  ktop, s); },
                  [&] { launch_gemv_moe_union_q4k_any(dkk, atq, atd, partk, assign_id, down_rows,
                                                      nblkDn, ktop, s); },
                  &us64, &uslpr);
        const double mb = (double)ktop * down_rows * down_k * (144.0 / 256.0) / 1e6;
        printf("  %-12s %8.2f -> %8.2f us   %.2fx, %.0f -> %.0f GB/s (lpr %d, %d of %d lanes idle "
               "before)\n", "q4k union:", us64, uslpr, us64 / uslpr, mb / (us64 * 1e3) * 1e6,
               mb / (uslpr * 1e3) * 1e6, q4k_union_lpr_for(nblkDn),
               WAVE - std::min(WAVE, nblkDn), WAVE);
    }
    // ---- the context plan: what a token costs in KV at this context, and what the
    // measured kernels make of it.  Both models are printed because they are the two
    // ends of the design -- Mini streams its 8 global slots, Qwen's indexer holds the
    // per-step working set at 2051 cells whatever the context is.
    //
    // The layer's own cost is split into "everything except attention" plus the
    // measured attention for each class, so each model is projected over its real slot
    // mix instead of assuming all slots are global.  Qwen's 30/36 GDN layers have no
    // attention read at all; their GDN step is not modelled here (P3).
    //
    // The column is priced with `launch_attn_split4_q8` -- the arm the layer total uses and
    // the one R27 measured as the winner.  Until R52 it called the *grouped-head* kernel,
    // which R27 had already rejected (9% slower at 256k), and at Qwen4's 16 q / 2 kv heads
    // over 2051 cells that arm is 54.5 us vs 89.6 -- so every per-model ms/tok line in this
    // table was 35 us per global slot too high, i.e. 0.35 ms/token at 10 slots.
    {
        auto attn_us = [&](int cells) -> double {
            const int ns = nsplit_for(cells);
            return timeit(2, [&] {
                launch_attn_split4_q8(atq, atd, kq, kd, vq, vd, att, pm, ps, pacc4, nq, nkv, cells,
                                      nblkD, ns, s);
            });
        };
        const int ctx = ctx_tokens ? ctx_tokens : T;
        printf("\n  context %s (%d tokens):\n",
               ctx_tokens ? (ctx_tokens == 65536 ? "64k" : ctx_tokens == 131072 ? "128k" :
                             ctx_tokens == 262144 ? "256k" : "custom") : "as given", ctx);
        printf("  %-18s %10s %9s %9s %11s %10s %9s %8s\n", "model", "cells/step", "step KV",
               "resident", "attn us/tok", "ms/tok", "tok/s", "KV floor");   // both KV columns are the
                                                                            // Q8 cell (R45)
        for (const model_kv & m : (const model_kv[]){MODEL_QWEN4, MODEL_QWEN, MODEL_MINI}) {
            const int gc = global_cells(m, ctx);
            const int sc = swa_cells(m, ctx);
            const double a_g = m.global_slots ? attn_us(gc) : 0.0;
            const double a_s = m.swa_slots ? attn_us(sc) : 0.0;
            // per token: dense phases for every layer-execution, plus attention per class
            const double layer_rest = total - us_attn;
            const double attn_tok = m.global_slots * a_g + m.swa_slots * a_s;
            // every layer-execution pays the dense phases; only the global/QSA slots
            // read KV.  Qwen's 36 GDN layers are counted as dense-only here (their GDN
            // step is P3's kernel and is not modelled).
            const double layers_tok = layer_rest * m.layer_slots +
                                      m.global_slots * a_g + m.swa_slots * a_s;
            const double ms = (layers_tok + head) / 1000.0;
            const int cells_step = m.global_slots * gc + m.swa_slots * sc;
            printf("  %-18s %10d %8.3fG %8.3fG %11.1f %10.2f %9.1f %7.1f%%\n", m.name, cells_step,
                   step_kv_bytes(m, ctx, true) / 1e9, resident_kv_bytes(m, ctx, true) / 1e9,
                   attn_tok, ms, 1e3 / ms, 100.0 * (step_kv_bytes(m, ctx, true) / 750e9) / (ms / 1e3));
        }
        // R54: the token as *two* layer classes.  Everything above charges every slot the attention
        // layer's phases; 30 of Qwen4's 40 slots are recurrent and have a different qkv (12288 rows),
        // a different out-projection (4096 rows), no KV write and the GDN step.
        if (r6_gdn_us > 0) {
            // r23_gdn measured the step's state cold (30 states in one pass) at 12.58 us against
            // 9.30 warm: 2.1 MB fits the 8 MB L2, so this bench's loop over one state reads L2 while
            // a runner reads HBM.  The row above is warm, so add the difference.
            const double cold_delta = 3.28;
            const double gdn_phases = r6_gdn_us + cold_delta;
            const double rest_attn = total - us_attn;
            const double shared = rest_attn - r6_qkv_attn_us - r6_out_proj_us - r6_kv_write_us;
            const double gdn_layer  = shared + gdn_phases + r6_extra_us;
            const model_kv & m = MODEL_QWEN4;
            const int n_g = m.layer_slots - m.global_slots;
            // the attention class pays everything the GDN class does except its two different
            // projections and the step, plus the attention read at this ctx's cell count
            const double attn_layer = shared + r6_extra_us + attn_us(global_cells(m, ctx));
            const double ms = (n_g * gdn_layer + m.global_slots * attn_layer) / 1000.0 +
                              head / 1000.0;
            printf("  as two layer classes: %d x %.2f us GDN + %d x %.2f us attention + %.2f ms head "
                   "= %.2f ms/token -> %.1f tok/s\n", n_g, gdn_layer, m.global_slots,
                   attn_layer, head / 1000.0, ms, 1e3 / ms);
            printf("  (the GDN step is %.2f ms of it, %.1f%%; R42's shared-expert + mixer phases are in "
                   "both classes at %.2f us each)\n", gdn_phases * n_g / 1000.0,
                   100.0 * gdn_phases * n_g / 1000.0 / ms, r6_extra_us);
        }
        printf("  (cells/step and step KV are the working set a token must read; resident is that\n"
               "   KV if the whole context stays in VRAM -- all in the Q8 cell this engine writes,\n"
               "   1088 B for both Qwens and 2176 B for Mini, which is half / equal to what the fp16\n"
               "   engine spends (R45); attn us/tok is the measured\n"
               "   4-dims-per-lane kernel over every slot of that class; ms/tok = this bench's\n"
               "   dense + MoE phases at H %d, times that model's slot count, plus its attention\n"
               "   mix -- so it is exact for the model matching H and a lower bound otherwise;\n"
               "   KV floor is step KV at 750 GB/s as a share of ms/tok)\n", H);
    }

    if (!ctx_tokens) {          // with --ctx the per-model plan above is the projection
        const double per_tok = total * layers / 1000.0 + head / 1000.0;
        printf("\n  project: %.3f ms/layer x %d + %.3f ms head = %.2f ms/token -> %.1f tok/s\n"
               "           every phase in the table above (norm, qkv, attention, out-proj, router,\n"
               "           top-k, experts, combine, residual, sampler) at batch 1.  Still missing:\n"
               "           Qwen's GDN step, the engram lookup,\n"
               "           per-layer launch overhead beyond one launch per phase, and batching.\n",
               total / 1000.0, layers, head / 1000.0, per_tok, 1e3 / per_tok);
        if (r6_extra_us > 0) {
            const double full = (total + r6_extra_us) * layers / 1000.0 + head / 1000.0;
            printf("           with R42's shared expert and hyper-connection mixer: %.3f ms/layer "
                   "-> %.2f ms/token -> %.1f tok/s\n",
                   (total + r6_extra_us) / 1000.0, full, 1e3 / full);
        }
        // R54: the token is *two* layer classes, not one.  The table above is an attention layer;
        // 30 of Qwen4's 40 slots are recurrent, and they project q|k|v|z (12288 rows) instead of
        // q|k|v|gate (9216), project back 4096 rows instead of 2048, write no KV, and run the GDN
        // step.  So the projection is per class, which is the first time it has been.
        if (r6_gdn_us > 0) {
            // r23_gdn measured the step's state cold (30 states in one pass) at 12.58 us against
            // 9.30 us warm: the 2.1 MB fits the 8 MB L2, so this bench's loop over one state reads
            // L2 and the runner reads HBM.  The row below is warm, so add the difference.
            const double cold_delta = 3.28;
            const double gdn_phases = r6_gdn_us + cold_delta;
            const double rest_attn = total - us_attn;
            const double shared = rest_attn - r6_qkv_attn_us - r6_out_proj_us - r6_kv_write_us;
            const double attn_layer = rest_attn + us_attn + r6_extra_us;
            const double gdn_layer  = shared + gdn_phases + r6_extra_us;
            const int n_g = 30;
            const double attn_slot = shared + r6_extra_us + us_attn;
            const double ms = ((layers - n_g) * attn_slot + n_g * gdn_layer) / 1000.0 +
                              head / 1000.0;
            printf("           as two layer classes: %d x %.2f us (attention) + %d x %.2f us (GDN, "
                   "state priced cold) = %.3f ms/token -> %.1f tok/s\n",
                   layers - n_g, attn_slot, n_g, gdn_layer, ms, 1e3 / ms);
            printf("           the same token with only the measured phases (no R42, no GDN): %.1f tok/s; "
                   "the GDN step is %.1f%% of it\n",
                   1e3 / (total * layers / 1000.0 + head / 1000.0),
                   100.0 * gdn_phases * n_g / 1000.0 / ms);
        }
    }
    return 0;
}
