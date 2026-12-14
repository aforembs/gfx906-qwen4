// r27_runner -- the engine: resident weights, carried state, a decode loop, and the tok/s number P1
// has been waiting for.
//
// Everything before this is a rung: one kernel, or one block, fed the dump's own input and stopped
// immediately after.  The harness reloads a layer's weights on every call on purpose (a rung that
// reads its own copy cannot be affected by what an earlier rung freed), which is why it cannot
// produce a tok/s figure: ~70 MB a layer is 2.8 GB a token before any arithmetic happens.
//
// This loads every dense tensor once (repacked SoA Q8, the layout the GEMVs want), keeps the forty
// blocks' state resident, and runs the loop the plan describes: embedding -> 40 blocks -> head ->
// sample -> detokenise -> feed the token back.  The routed experts are the one thing it does *not*
// keep resident -- 12.11 GB of slabs beside 2.9 GB of dense does not fit in 16 GB, which is R73's
// residency problem; they are gathered per block from the file's mapping into a staging buffer, and
// the timing says what that costs.  Filling the arena is the next change, not a hidden one.
//
// The four host steps per block are the harness's own arithmetic (the 260-wide mixer tail, the 8-way
// softmax gating, the swiglu, the final combine): ~1 KB each, and they are *host* time.  PLAN P5
// kernelises them; `--profile` shows what they cost so the claim is measured.
//
// Correctness: `--verify GOLDEN` runs the ten-token prompt and compares the logits against the same
// `result_output` golden rung 34 uses, so the engine and the harness have to agree (R32: two
// implementations, or none).  The numbers to reproduce: argmax exact, KL 9.127e-03 nats.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <map>

// the include order is the kernel headers' contract: q8_gemv defines WAVE/wave_sum/dot8_ilp4, and
// layer.hip the router and sampler, before any SoA or MoE header is parsed
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"
#include "kernels/layer.hip"
#include "gfx906-qwen4/gguf.hpp"
#include "gfx906-qwen4/loader.hpp"
#include "gfx906-qwen4/quant.hpp"
#include "gfx906-qwen4/f32.hpp"
#include "gfx906-qwen4/hc.hpp"
#include "gfx906-qwen4/attn.hpp"
#include "gfx906-qwen4/gdn.hpp"
#include "gfx906-qwen4/ple.hpp"
#include "gfx906-qwen4/iq.hpp"
#include "gfx906-qwen4/qsa.hpp"
#include "gfx906-qwen4/iq3s.hpp"
#include "gfx906-qwen4/iq2s.hpp"
#include "gfx906-qwen4/iq3xxs.hpp"
#include "gfx906-qwen4/iq2xxs.hpp"
#include "gfx906-qwen4/iq2xs.hpp"
#include "gfx906-qwen4/iq1m.hpp"
#include "gfx906-qwen4/q4k.hpp"
#include "gfx906-qwen4/ctx.hpp"
#include "gfx906-qwen4/tokenizer.hpp"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(3); } } while (0)

// ---------------------------------------------------------------- the model's shape

static constexpr int NEMBD = 2048, NHC = 4, NEXP = 256;   // hidden, hyper-connection streams, experts
static constexpr int KTOP = 8, FF = 512;                  // routed experts per token, expert width
static constexpr int NBLK = 40;                           // trunk blocks (block 40 is the MTP head)
static constexpr int NQH = 16, NKVH = 2, QD = 256;        // attention heads and head width
static constexpr int ROT = 64;
static constexpr float ROPE_BASE = 1e7f, EPS = 1e-6f;
static constexpr int DIM = NHC * NEMBD;                   // a residual row: 4 streams x 2048
static constexpr int G4 = NQH * QD;                       // 4096: q, and the attention's pre-gate
static constexpr int QNB = QD / QK8_0;                    // 8 Q8 blocks per attention head

static const gdn_shape D = GDN_QWEN4;
static const ple_shape P = PLE_QWEN4;

static GgufShard sh;        // the model
static GgufShard shp;       // the n-gram ("PLE") table: a separate GGUF, mmap'd, never copied to VRAM

static std::string name_of(const char * suffix, int il) {
    char buf[96];
    snprintf(buf, sizeof buf, "blk.%d.%s", il, suffix);
    return buf;
}

// ---------------------------------------------------------------- device helpers

struct DT {
    int8_t * q = nullptr;
    __half * d = nullptr;
    int rows = 0, K = 0, nblk = 0;
};

static void * dalloc_bytes(size_t n) {
    void * p = nullptr;
    if (hipMalloc(&p, n) != hipSuccess || !p) {
        fprintf(stderr, "hipMalloc(%zu B) failed -- see R73 (residency)\n", n);
        exit(3);
    }
    return p;
}
static float * dnew(size_t nfloats) { return (float *)dalloc_bytes(sizeof(float) * nfloats); }
// R100: every host copy goes through **pinned** staging.  Source and destination here are pageable
// vectors, so the driver stages each transfer through a bounce buffer of its own -- measured 6.3 us for
// copies of 1-32 KB, which is 135 of them a token at 4K and 776 above 32K.  One reusable pinned buffer
// (the same trick Strata documents for its expert uploads, R80) turns that into a plain memcpy plus a DMA.
static char * g_stage = nullptr;
static size_t g_stage_sz = 0;
static char * stage_for(size_t bytes) {
    if (g_stage_sz < bytes) {
        if (g_stage) HIPCHK(hipHostFree(g_stage));
        HIPCHK(hipHostMalloc((void **)&g_stage, bytes, hipHostMallocDefault));
        g_stage_sz = bytes;
    }
    return g_stage;
}
static const size_t STAGE_MAX = 8u << 20;      // above this the bounce buffer is the cheaper path

static std::vector<float> down(const float * src, size_t n) {
    std::vector<float> v(n);
    const size_t bytes = sizeof(float) * n;
    if (bytes <= STAGE_MAX) {
        HIPCHK(hipMemcpy(stage_for(bytes), src, bytes, hipMemcpyDeviceToHost));
        memcpy(v.data(), g_stage, bytes);
    } else {
        HIPCHK(hipMemcpy(v.data(), src, bytes, hipMemcpyDeviceToHost));
    }
    return v;
}
static std::vector<uint8_t> down_bytes(const void * src, size_t n) {
    std::vector<uint8_t> v(n);
    if (n <= STAGE_MAX) {
        HIPCHK(hipMemcpy(stage_for(n), src, n, hipMemcpyDeviceToHost));
        memcpy(v.data(), g_stage, n);
    } else {
        HIPCHK(hipMemcpy(v.data(), src, n, hipMemcpyDeviceToHost));
    }
    return v;
}
static void upv(const void * src, void * dst, size_t bytes) {
    if (bytes <= STAGE_MAX) {
        memcpy(stage_for(bytes), src, bytes);
        const hipError_t e = hipMemcpy(dst, g_stage, bytes, hipMemcpyHostToDevice);
        if (e != hipSuccess) {
            fprintf(stderr, "upv(%zu B) src %p dst %p: %s\n", bytes, src, dst, hipGetErrorString(e));
            exit(3);
        }
        return;
    }
    const hipError_t e = hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
    if (e != hipSuccess) {
        fprintf(stderr, "upv(%zu B) src %p dst %p: %s\n", bytes, src, dst, hipGetErrorString(e));
        exit(3);
    }
}

// dense: repack once, on the host, exactly as the harness does per call
static DT stage_dt(const std::string & n) {
    const GgufTensor * t = sh.tensor(n);
    if (!t) { fprintf(stderr, "MISSING %s\n", n.c_str()); exit(2); }
    DT d;
    d.K = (int)t->dims[0];
    d.rows = (int)(t->n_elements() / t->dims[0]);
    d.nblk = d.K / QK8_0;
    std::vector<int8_t> hq((size_t)d.rows * d.nblk * QK8_0);
    std::vector<__half> hd((size_t)d.rows * d.nblk);
    load_tensor_q8soa(*t, sh.data(*t), 16, hq.data(), hd.data());
    // R130: dense weights are stored split into 16 B halves: per row, all nblk lo halves first, then
    // all nblk hi halves.  A lane group reading consecutive K blocks then issues contiguous int4 loads
    // instead of stride-32 B ones; all dense kernels read `wp[blk]` / `wp[nblk + blk]`.
    {
        const size_t row_bytes = (size_t)d.nblk * QK8_0;
        std::vector<int8_t> tmp(row_bytes);
        for (int r = 0; r < d.rows; ++r) {
            int8_t * row = hq.data() + (size_t)r * row_bytes;
            memcpy(tmp.data(), row, row_bytes);
            for (int b = 0; b < d.nblk; ++b) {
                memcpy(row + (size_t)b * 16, tmp.data() + (size_t)b * QK8_0, 16);
                memcpy(row + (size_t)(d.nblk + b) * 16, tmp.data() + (size_t)b * QK8_0 + 16, 16);
            }
        }
    }
    d.q = (int8_t *)dalloc_bytes(hq.size());
    d.d = (__half *)dalloc_bytes(sizeof(__half) * hd.size());
    upv(hq.data(), d.q, hq.size());
    upv(hd.data(), d.d, sizeof(__half) * hd.size());
    return d;
}

static float * stage_f32(const std::string & n, int * nout = nullptr) {
    const GgufTensor * t = sh.tensor(n);
    if (!t) { fprintf(stderr, "MISSING %s\n", n.c_str()); exit(2); }
    std::vector<float> v((size_t)t->n_elements());
    if (!dequant_row(t->type, sh.data(*t), v.data(), (int)v.size())) {
        fprintf(stderr, "cannot dequantise %s\n", n.c_str());
        exit(2);
    }
    float * d = dnew(v.size());
    upv(v.data(), d, sizeof(float) * v.size());
    if (nout) *nout = (int)v.size();
    return d;
}

// one expert tensor as the file ships it: [expert][slab], quantised, untouched.  The union kernels
// read that layout directly (`sel.x * rows * super_row` blocks), so staging is a copy, not a repack.
struct ExpPack {
    uint8_t * w = nullptr;
    size_t slab = 0;
    int n = 0;
    uint32_t type = 0;
    int rows = 0, K = 0;
    std::string name;
};
static ExpPack stage_pack(const std::string & n) {
    const GgufTensor * t = sh.tensor(n);
    if (!t) { fprintf(stderr, "MISSING %s\n", n.c_str()); exit(2); }
    ExpPack p;
    p.type = t->type;
    p.n = (int)t->dims[2];
    p.slab = (size_t)t->n_bytes() / (size_t)t->dims[2];
    p.rows = (int)t->dims[1];
    p.K = (int)t->dims[0];
    p.name = n;
    return p;
}

// ---------------------------------------------------------------- the expert arena
//
// 12.11 GB of expert slabs beside 2.45 GB of dense does not fit in 16 GB, but R73 says 84% of the
// slabs do.  So: rank the experts by how often the router picks them (a profile from a warm run),
// keep the top `nres` of each block in one contiguous arena, and gather only the misses.  The union
// kernels index `sel.x * rows * super_row` into a flat array, which is exactly an arena slot, so
// **no kernel changes** -- `sel.x` is the arena slot instead of the staging slot.
//
// The bookkeeping that makes a split launch correct: a block's eight picks are partitioned into
// resident and missed, and both launches write their outputs *contiguously and in that order*
// (`out + offset*rows`), so the swiglu, the per-slot Q8 rows and the down projection's `sel.y` all
// follow the order [resident..., missed...].  The combine is order-free (it sums every assignment
// whose `sel.y` is the token), so only the weights have to be permuted to match.
struct Arena {
    uint8_t * w = nullptr;              // nres slabs, contiguous
    size_t slab = 0;
    int nres = 0;
    std::vector<int> slot;              // expert -> arena slot, or -1
    std::vector<int> expert;            // slot -> expert
    uint32_t type = 0;
    std::string name;
    bool ok() const { return w != nullptr; }
};
static std::vector<Arena> arena_g, arena_u, arena_d;       // one per block
static std::vector<uint32_t> g_hits;                       // [block * NEXP + expert]: routing counts
static bool g_dump_routing = false;
static bool g_reverse_order = false;
static bool g_margins = false;
// the router's boundary: the gap between the 8th and 9th logits.  A gap smaller than the router's own
// repack error (3.4e-3 relative on the dump, R74) is a pick decided by noise.
static uint64_t g_margin_n = 0, g_m_1e0 = 0, g_m_1e1 = 0, g_m_1e2 = 0, g_m_1e3 = 0;
static double g_margin_min = 1e30;
static std::string g_dump_path;

// the arena is filled from a profile file: one line per block, `<expert> <count>` pairs, no ordering
// assumed.  `tools/` writes it from `--dump-routing`.
static void arena_load_profile(const std::string & path) {
    FILE * f = fopen(path.c_str(), "r");
    if (!f) { fprintf(stderr, "arena: cannot open %s\n", path.c_str()); exit(2); }
    int il;
    long e, c;
    while (fscanf(f, "%d %ld %ld", &il, &e, &c) == 3) {
        if (il < 0 || il >= NBLK || e < 0 || e >= NEXP) continue;
        g_hits[(size_t)il * NEXP + (size_t)e] = (uint32_t)std::max(0L, c);
    }
    fclose(f);
}

// fill one pack's arena for block il with `nres` experts taken in rank order.  `extra` slabs are
// appended *after* the resident ones and are not part of any map yet: the hybrid chain gathers a miss
// into one and only then points the block's map at it (R102), so nothing indexes them until it does.
static void arena_fill(Arena & A, const ExpPack & p, int il, int nres, int extra, hipStream_t s) {
    A.slab = p.slab;
    A.type = p.type;
    A.name = p.name;
    A.nres = std::min(nres, p.n);
    A.slot.assign((size_t)p.n, -1);
    A.expert.clear();
    std::vector<int> order((size_t)p.n);
    for (int i = 0; i < p.n; ++i) order[(size_t)i] = i;
    std::sort(order.begin(), order.end(), [&](int x, int y) {
        const uint32_t hx = g_hits[(size_t)il * NEXP + (size_t)x], hy = g_hits[(size_t)il * NEXP + (size_t)y];
        return hx != hy ? hx > hy : x < y;                 // ties by id, so a profile is reproducible
    });
    A.w = (uint8_t *)dalloc_bytes((size_t)(A.nres + extra) * p.slab);
    const GgufTensor * t = sh.tensor(p.name);
    const uint8_t * base = sh.data(*t);
    for (int i = 0; i < A.nres; ++i) {
        const int e = order[(size_t)i];
        A.slot[(size_t)e] = i;
        A.expert.push_back(e);
        upv(base + (size_t)e * p.slab, A.w + (size_t)i * p.slab, p.slab);
    }
    (void)s;
}

// ---------------------------------------------------------------- a block's weights

struct Block {
    int il = -1;
    bool recurrent = false, attention = false, engram = false;
    DT hc_attn_down, hc_attn_up, hc_ffn_down, hc_ffn_up;
    float * hc_attn_norm = nullptr, * hc_ffn_norm = nullptr;
    DT qkvz, beta_alpha, ssm_out;
    float * conv1d = nullptr, * ssm_norm = nullptr, * ssm_a = nullptr, * ssm_dt = nullptr;
    DT wq, wk, wv, wo;
    float * q_norm = nullptr, * k_norm = nullptr;
    DT router, sh_gate, sh_up, sh_down, sh_coef;
    float * router_f32 = nullptr;              // the file's own F32 row, when it ships one
    int router_rows = 0;
    ExpPack ex_gate, ex_up, ex_down;
    // the engram insert (block 1 only)
    DT ple_key, ple_value;
    float * ple_nk = nullptr, * ple_nq = nullptr, * ple_nc = nullptr, * ple_cw = nullptr;
    int ple_ck = 0;
};
static std::vector<Block> B;

static void stage_block(Block & b, int il) {
    b.il = il;
    b.attention = (il % 4 == 3);
    b.recurrent = !b.attention;
    b.engram = (il == 1);
    b.hc_attn_down = stage_dt(name_of("hc_attn_down_inject.weight", il));
    b.hc_attn_up = stage_dt(name_of("hc_attn_up.weight", il));
    b.hc_ffn_down = stage_dt(name_of("hc_ffn_down_inject.weight", il));
    b.hc_ffn_up = stage_dt(name_of("hc_ffn_up.weight", il));
    b.hc_attn_norm = stage_f32(name_of("hc_attn_norm.weight", il));
    b.hc_ffn_norm = stage_f32(name_of("hc_ffn_norm.weight", il));
    if (b.recurrent) {
        b.qkvz = stage_dt(name_of("attn_qkv_gate.weight", il));
        b.beta_alpha = stage_dt(name_of("ssm_beta_alpha.weight", il));
        b.ssm_out = stage_dt(name_of("ssm_out.weight", il));
        b.conv1d = stage_f32(name_of("ssm_conv1d.weight", il));
        b.ssm_norm = stage_f32(name_of("ssm_norm.weight", il));
        b.ssm_a = stage_f32(name_of("ssm_a", il));
        b.ssm_dt = stage_f32(name_of("ssm_dt.bias", il));
    } else {
        b.wq = stage_dt(name_of("attn_q.weight", il));
        b.wk = stage_dt(name_of("attn_k.weight", il));
        b.wv = stage_dt(name_of("attn_v.weight", il));
        b.wo = stage_dt(name_of("attn_output.weight", il));
        b.q_norm = stage_f32(name_of("attn_q_norm.weight", il));
        b.k_norm = stage_f32(name_of("attn_k_norm.weight", il));
    }
    b.router = stage_dt(name_of("ffn_gate_inp.weight", il));
    // and, untouched, the way the file ships it: F32 weights, which is the arithmetic llama.cpp uses
    // for this matmul (R74/R80).  `--router-q8` falls back to the repacked row for the A/B.
    {
        const GgufTensor * t = sh.tensor(name_of("ffn_gate_inp.weight", il));
        if (t->type == GGML_TYPE_F32) {
            b.router_f32 = dnew((size_t)t->n_elements());
            upv(sh.data(*t), b.router_f32, sizeof(float) * (size_t)t->n_elements());
            b.router_rows = (int)(t->n_elements() / t->dims[0]);
        }
    }
    b.sh_gate = stage_dt(name_of("ffn_gate_shexp.weight", il));
    b.sh_up = stage_dt(name_of("ffn_up_shexp.weight", il));
    b.sh_down = stage_dt(name_of("ffn_down_shexp.weight", il));
    b.sh_coef = stage_dt(name_of("ffn_gate_inp_shexp.weight", il));
    b.ex_gate = stage_pack(name_of("ffn_gate_exps.weight", il));
    b.ex_up = stage_pack(name_of("ffn_up_exps.weight", il));
    b.ex_down = stage_pack(name_of("ffn_down_exps.weight", il));
    if (b.engram) {
        b.ple_key = stage_dt(name_of("ple_key.weight", il));
        b.ple_value = stage_dt(name_of("ple_value.weight", il));
        b.ple_nk = stage_f32(name_of("ple_norm_key.weight", il));
        b.ple_nq = stage_f32(name_of("ple_norm_query.weight", il));
        b.ple_nc = stage_f32(name_of("ple_norm_conv.weight", il));
        const GgufTensor * tc = sh.tensor(name_of("ple_conv1d.weight", il));
        b.ple_ck = (int)tc->dims[0];
        std::vector<float> cw((size_t)tc->n_elements());
        if (!dequant_row(tc->type, sh.data(*tc), cw.data(), (int)cw.size())) {
            fprintf(stderr, "cannot dequantise the PLE conv\n");
            exit(2);
        }
        b.ple_cw = dnew(cw.size());
        upv(cw.data(), b.ple_cw, sizeof(float) * cw.size());
    }
}

// ---------------------------------------------------------------- what a block carries

struct State {
    // the attention blocks (cap = the context this run was sized for)
    int cap = 0;
    int8_t * kq = nullptr, * vq = nullptr;
    __half * kd = nullptr, * vd = nullptr;
    // (the padded KV copies pkq/pvq/pkd/pvd are gone: R115 -- the attention kernel takes the cache's
    // cell stride, so the prefix is never duplicated)
    float * pm = nullptr, * ps = nullptr, * pacc = nullptr;
    // the recurrent blocks: two conv windows (ping-pong per token) and the delta-rule state
    float * cst[2] = {nullptr, nullptr};
    float * ssm = nullptr;
    int cur = 0;
    // the engram's conv history (block 1)
    std::vector<std::vector<float>> ring;
};
static std::vector<State> st;

// the bytes `state_init` will ask for, without asking for them (R105: the batch reserves its state before
// the arena decides how much it can hold)
static size_t state_bytes(const Block & b, int cap) {
    if (b.attention) {
        const size_t ncell = (size_t)NKVH * (size_t)cap * QNB;
        const int ns = cap <= 64 ? 4 : 16;
        const size_t nscr = (size_t)NQH * ns * (QD + 1) + (size_t)NQH * QD;
        return 4 * (ncell * QK8_0 + ncell * sizeof(__half)) + 3 * nscr * sizeof(float);
    }
    return 2 * sizeof(float) * (size_t)D.conv_state_floats() + sizeof(float) * (size_t)D.state_floats();
}

static void state_init(State & S, const Block & b, int cap, hipStream_t s) {
    if (b.attention) {
        S.cap = cap;
        const size_t ncell = (size_t)NKVH * cap * QNB;             // Q8 blocks in the cache
        S.kq = (int8_t *)dalloc_bytes(ncell * QK8_0);
        S.vq = (int8_t *)dalloc_bytes(ncell * QK8_0);
        S.kd = (__half *)dalloc_bytes(ncell * sizeof(__half));
        S.vd = (__half *)dalloc_bytes(ncell * sizeof(__half));
        // R115: the padded KV copies are gone -- the attention kernel reads the cache in place, so the
        // four `[kv][cell][block]` slabs it once duplicated are no longer allocated (that is 2 x ncell x
        // QK8_0 bytes of VRAM a sequence, which the second batch sequence used to need in full).
        // the split attention's per-(head,split) maxima, sums and accumulators: the kernels take the
        // same width the harness gives them (nsplit = 16 above 64 cells, 4 below -- R27)
        const int ns = cap <= 64 ? 4 : 16;
        const size_t nscr = (size_t)NQH * ns * (QD + 1) + (size_t)NQH * QD;
        S.pm = dnew(nscr); S.ps = dnew(nscr); S.pacc = dnew(nscr);
        HIPCHK(hipMemset(S.kq, 0, ncell * QK8_0));
        HIPCHK(hipMemset(S.kd, 0, ncell * sizeof(__half)));
    } else {
        S.cst[0] = dnew(D.conv_state_floats());
        S.cst[1] = dnew(D.conv_state_floats());
        S.ssm = dnew(D.state_floats());
        HIPCHK(hipMemset(S.cst[0], 0, sizeof(float) * D.conv_state_floats()));
        HIPCHK(hipMemset(S.cst[1], 0, sizeof(float) * D.conv_state_floats()));
        HIPCHK(hipMemset(S.ssm, 0, sizeof(float) * D.state_floats()));
    }
}

// ---------------------------------------------------------------- the workspace

static float * g_x, * g_cur, * g_xn, * g_gate, * g_mixed, * g_qkvz, * g_ba, * g_gs, * g_bs, * g_qkv;
static float * g_o, * g_fin, * g_attn, * g_qg, * g_qr, * g_qnr, * g_kf, * g_knr, * g_vf, * g_pre;
static kv_job * g_kvjobs = nullptr;                 // R118: a chunk's cell writes, one job a token
static float * g_raw, * g_logits, * g_egate, * g_eup, * g_edown, * g_moe, * g_she, * g_ffn, * g_xout;
static float * g_attn_gate;                      // R104: the q GEMV's gate half, de-interleaved on the device
static float * g_gated, * g_loh, * g_inj, * g_sw;
static float * g_plekey, * g_pkn, * g_pqn, * g_pg, * g_pcn;   // the engram insert's 8192-wide scratch
static int2 * g_assign, * g_d_as_g, * g_d_as_d, * g_d_as_a, * g_d_as_b;
static float * g_router_act;                    // 2048: the router's unquantised activation
static bool g_router_f32 = false;
static int * g_d_perm;                          // the MoE combine's row permutation
static float * g_edown_sorted;
static float * g_d_wo;
static float * g_rweight;
static float * g_sw8;                         // the eight routed slots' swiglu, on the device
static float * g_sh3;                         // the shared expert's gate|up|coefficient, one copy
static bool g_check_swiglu = false, g_device_swiglu = false;
// R86: `--device-ffn` runs the routed FFN as one chain with no host round trip -- the picks, the
// renormalised weights and the assignment arrays are all built on the device by `launch_moe_setup`.  It
// needs the **whole** expert set resident (a miss would have to be gathered by expert id, and the host is
// the only party that can `pread`), so it is decided once, after the arena is staged.
static bool g_device_ffn = false, g_dev_ffn_ok = false;
// R102: the device **chain** -- `moe_setup`, the unions, the swiglu, the down projection and the combine,
// with no host round trip -- does not need every expert resident any more.  A pick the arena holds is
// read from its slot; a pick it does not is gathered into one of `KTOP` spare slabs and the block's
// expert -> slot map is patched to point at it.  The chain then runs verbatim, in rank order, so the
// resident/missed split (and its permute pass) is gone: `g_dev_chain` means the chain, `g_dev_ffn_ok`
// means it additionally needs no sync at all.
static bool g_dev_chain = false;
// the two mixer tails are the same recipe with no residency requirement (they read and write only device
// buffers), so the flag turns them on wherever it is given (R88)
static bool g_device_mixer = false;
// R95: the residual chain stays on the device.  A block's output is `g_xout`; the next block reads `g_x`,
// and the only thing in between used to be `down(g_xout)` to the host and `upv(x.data(), g_x)` straight
// back -- 8192 floats, twice a block, behind a stream sync.  With this set the handoff is one D2D copy and
// no sync at all; the host vector is materialised only where the host actually reads it (block 1's
// `ple_insert` and `head_forward`, i.e. twice a token).
static bool g_dev_res = false;
// R99: the shared expert is three dense projections and an add -- no arena, no host values.  In the
// fallback (>32K, some experts missing) it was the last host round trip in the block: 4.9 ms of a 24.9 ms
// token at 128K, for work that costs 0.5 ms when the chain is device-side.
static bool g_dev_sh = false;
static bool g_dev_x_valid = false;   // g_x already holds the residual, so the entry upload can be skipped
static std::vector<int *> g_d_slot;            // [block] expert -> arena slot, on the device
static long g_sw_q = 0, g_sw_d = 0, g_sw_nq = 0, g_sw_nd = 0, g_sw_blocks = 0;
static double g_sw_maxd = 0;
static int8_t * g_aq, * g_aq2, * g_daq;       // activation rows, packed on the device
static int8_t * g_shq; static __half * g_shd;  // R111: the shared expert's pack target
static float * g_shg, * g_shu, * g_shc, * g_shs;  // R111: its outputs, per token
static __half * g_ad, * g_ad2, * g_dad;
static uint8_t * g_stage_g, * g_stage_u, * g_stage_d;   // the 8 picked expert slabs, per projection
static float * g_ple_emb;
static signed char * g_ks;                               // IQ4_NL's table (the union kernels take it)
static int * g_tok_out;
static float * g_pv;
static int * g_pi;

static void workspace_init() {
    auto F = [](size_t n) { return dnew(n); };
    g_x = F(DIM); g_cur = F(DIM); g_xn = F(DIM); g_gate = F(DIM); g_mixed = F(NEMBD);
    g_qkvz = F(D.qkvz_rows()); g_ba = F(2 * D.n_v_heads); g_gs = F(D.n_v_heads); g_bs = F(D.n_v_heads);
    g_qkv = F(D.conv_channels()); g_o = F(D.inner); g_fin = F(D.inner); g_attn = F(NEMBD);
    g_qg = F(2 * G4); g_qr = F(G4); g_qnr = F(G4); g_kf = F(NKVH * QD); g_knr = F(NKVH * QD);
    g_vf = F(NKVH * QD); g_pre = F(G4);
    g_raw = F(260); g_attn_gate = F(G4); g_logits = F(NEXP); g_egate = F((size_t)KTOP * FF); g_eup = F((size_t)KTOP * FF);
    g_edown = F((size_t)KTOP * NEMBD); g_moe = F(NEMBD); g_she = F(NEMBD);
    g_ffn = F(NEMBD); g_xout = F(DIM);
    g_gated = F(DIM); g_loh = F(256); g_inj = F(NHC); g_sw = F(FF);
    g_plekey = F(DIM); g_pkn = F(DIM); g_pqn = F(DIM); g_pg = F(DIM); g_pcn = F(DIM);
    g_assign = (int2 *)dalloc_bytes(sizeof(int2) * KTOP);
    g_rweight = F(KTOP);
    // the largest activation row is DIM (8192: the mixer's down projection); slot 1 is the same
    g_aq = (int8_t *)dalloc_bytes((size_t)DIM); g_aq2 = (int8_t *)dalloc_bytes((size_t)DIM);
    g_sw8 = dnew((size_t)KTOP * FF);
    g_sh3 = dnew(2 * FF + 1);
    g_daq = (int8_t *)dalloc_bytes((size_t)KTOP * FF);
    g_ad = (__half *)dalloc_bytes(sizeof(__half) * DIM / QK8_0);
    g_ad2 = (__half *)dalloc_bytes(sizeof(__half) * DIM / QK8_0);
    g_dad = (__half *)dalloc_bytes(sizeof(__half) * (size_t)KTOP * FF / QK8_0);
    // the 8 picked expert slabs, staged per projection: the largest slab in this file is IQ3_S's
    // 450560 B (a Q4_K layer would be 147456, an IQ2_XS 303104), so 8 x 512 KB covers every format
    g_stage_g = (uint8_t *)dalloc_bytes((size_t)KTOP * 512 * 1024);
    g_stage_u = (uint8_t *)dalloc_bytes((size_t)KTOP * 512 * 1024);
    g_stage_d = (uint8_t *)dalloc_bytes((size_t)KTOP * 512 * 1024);
    g_ple_emb = F(P.emb_len());
    g_ks = (signed char *)dalloc_bytes(16);
    HIPCHK(hipMemcpy(g_ks, kvalues_iq4nl_h, 16, hipMemcpyHostToDevice));
    g_d_as_g = (int2 *)dalloc_bytes(sizeof(int2) * KTOP);
    g_d_as_d = (int2 *)dalloc_bytes(sizeof(int2) * KTOP);
    g_d_as_a = (int2 *)dalloc_bytes(sizeof(int2) * KTOP);       // the split launches' assignments
    g_d_as_b = (int2 *)dalloc_bytes(sizeof(int2) * KTOP);
    {
        // one token, so the gate|up assignments are (slot, 0) and the down ones (slot, slot): fixed
        std::vector<int2> ag((size_t)KTOP), ad((size_t)KTOP);
        for (int r = 0; r < KTOP; ++r) { ag[(size_t)r] = make_int2(r, 0); ad[(size_t)r] = make_int2(r, r); }
        upv(ag.data(), g_d_as_g, sizeof(int2) * KTOP);
        upv(ad.data(), g_d_as_d, sizeof(int2) * KTOP);
    }
    g_d_wo = dnew(KTOP);
    g_router_act = dnew(NEMBD);
    g_d_perm = (int *)dalloc_bytes(sizeof(int) * KTOP);
    g_edown_sorted = dnew((size_t)KTOP * NEMBD);
    g_tok_out = (int *)dalloc_bytes(sizeof(int));
    g_pv = F(1024); g_pi = (int *)dalloc_bytes(sizeof(int) * 1024);
}


// ---------------------------------------------------------------- R105: the batch slices
//
// `--batch N` runs N independent sequences through the same block chain and issues each dense projection
// **once for N tokens** -- the only thing batching changes (R103 measured 1.71-1.94x a token on the
// kernel).  Everything else (the MoE's picks, the GDN/attention state kernels, the host arithmetic) stays
// per token, so each token needs its own slice of every activation buffer.  The slices are cut from one
// allocation per buffer and are therefore contiguous, which is exactly the layout the batched GEMV wants
// (`Aq + t*nblk*32`, `out + t*M`).
//
// `bind_slot(t)` points the existing globals at token t's slice, so `ffn_half`, `ple_insert` and
// `head_forward` -- all per-token code, unchanged -- operate on the right buffers without knowing about
// the batch.  The batch launches pass the *slice bases* (`bs[0].x`, i.e. the whole stack) instead.
struct BSlice {
    float *x, *cur, *xn, *gate, *mixed, *qkvz, *ba, *gs, *bs, *qkv, *o, *fin, *attn, *qg, *qr, *qnr;
    float *kf, *knr, *vf, *pre, *gated, *attn_gate, *raw, *rawh, *logits, *egate, *eup, *edown, *edown_sorted;
    float *moe, *she, *ffn, *xout, *loh, *inj, *sw, *sw8, *sh3, *d_wo, *rweight, *plekey, *pkn, *pqn;
    float *shg, *shu, *shc, *shs;                              // R111: the shared expert, batched
    float *pg, *pcn, *ple_emb, *head, *pv, *router_act;
    int *tok_out, *d_perm;
    int2 *assign, *d_as_g, *d_as_d, *d_as_a, *d_as_b;
    // R120: the attention block's per-token scratch when the chunk's attention is one launch.  A prefill
    // chunk shares one `State` (its tokens are one sequence), so `S.pacc` would be the same buffer for
    // every token in the grid; these are the stacks it needs instead -- `NQH*16` and `NQH*16*QD` a token.
    float *att_pm, *att_ps, *att_pacc;
    int8_t *aq, *aq2, *daq, *shq, *woq;
    __half *ad, *ad2, *dad, *shd, *wod;
    uint8_t *sg, *su, *sd;
    bool x_valid;
};
static int g_nb = 1;
static bool g_prefill = false;
static int * g_moe_order = nullptr;
static int * g_moe_off = nullptr;
static int2 * g_moe_gdesc = nullptr;
static int * g_moe_ng = nullptr;
static std::vector<BSlice> bs;
static std::vector<std::vector<State>> stb;      // [token][block]
static std::vector<std::vector<float>> xh_b;     // per-token host residual
static std::vector<float> ffn_half(Block & b, const std::vector<float> & cur, int * topk_out, hipStream_t s);
static DT h_down, h_up, h_out;                   
// the LM head's weights (R105: declared before the slices)
static float * h_norm = nullptr;
static float * g_head = nullptr;                 // 248320 logits, kept on the device for the argmax
static hipStream_t g_s0 = nullptr;

static void slices_init() {
    bs.assign((size_t)g_nb, BSlice());
#define SF(f, len) do { float * q_ = dnew((size_t)g_nb * (size_t)(len)); \
        for (int t_ = 0; t_ < g_nb; ++t_) bs[(size_t)t_].f = q_ + (size_t)t_ * (size_t)(len); } while (0)
#define SI(f, len) do { int8_t * q_ = (int8_t *)dalloc_bytes((size_t)g_nb * (size_t)(len)); \
        for (int t_ = 0; t_ < g_nb; ++t_) bs[(size_t)t_].f = q_ + (size_t)t_ * (size_t)(len); } while (0)
#define SH(f, len) do { __half * q_ = (__half *)dalloc_bytes(sizeof(__half) * (size_t)g_nb * (size_t)(len)); \
        for (int t_ = 0; t_ < g_nb; ++t_) bs[(size_t)t_].f = q_ + (size_t)t_ * (size_t)(len); } while (0)
#define SB(f, len) do { uint8_t * q_ = (uint8_t *)dalloc_bytes((size_t)g_nb * (size_t)(len)); \
        for (int t_ = 0; t_ < g_nb; ++t_) bs[(size_t)t_].f = q_ + (size_t)t_ * (size_t)(len); } while (0)
#define S2(f, len) do { int2 * q_ = (int2 *)dalloc_bytes(sizeof(int2) * (size_t)g_nb * (size_t)(len)); \
        for (int t_ = 0; t_ < g_nb; ++t_) bs[(size_t)t_].f = q_ + (size_t)t_ * (size_t)(len); } while (0)
    SF(x, DIM); SF(cur, DIM); SF(xn, DIM); SF(gate, DIM); SF(mixed, NEMBD);
    SF(qkvz, D.qkvz_rows()); SF(ba, 2 * D.n_v_heads); SF(gs, D.n_v_heads); SF(bs, D.n_v_heads);
    SF(qkv, D.conv_channels()); SF(o, D.inner); SF(fin, D.inner); SF(attn, NEMBD);
    SF(qg, 2 * G4); SF(qr, G4); SF(qnr, G4); SF(kf, NKVH * QD); SF(knr, NKVH * QD); SF(vf, NKVH * QD);
    SF(pre, G4); SF(gated, G4); SF(attn_gate, G4); SF(raw, 260); SF(rawh, 256); SF(logits, NEXP);
    SF(egate, (size_t)KTOP * FF); SF(eup, (size_t)KTOP * FF); SF(edown, (size_t)KTOP * NEMBD);
    SF(edown_sorted, (size_t)KTOP * NEMBD); SF(moe, NEMBD); SF(she, NEMBD); SF(ffn, NEMBD); SF(xout, DIM);
    SF(loh, 256); SF(inj, NHC); SF(sw, FF); SF(sw8, (size_t)KTOP * FF); SF(sh3, 2 * FF + 1);
    SF(shg, FF); SF(shu, FF); SF(shc, 1); SF(shs, FF);          // R111
    SF(d_wo, KTOP); SF(rweight, KTOP); SF(plekey, DIM); SF(pkn, DIM); SF(pqn, DIM); SF(pg, DIM);
    SF(pcn, DIM); SF(ple_emb, P.emb_len()); SF(pv, 1024); SF(router_act, NEMBD);
    {
        // the prefill path's final head writes g_head, not the per-token slices; only --batch needs one
        // logits slice a token (at chunk 256 this is 254 MB saved)
        float * q_ = dnew((size_t)(g_prefill ? 1 : g_nb) * (size_t)h_out.rows);
        for (int t_ = 0; t_ < g_nb; ++t_) bs[(size_t)t_].head = q_ + (size_t)(g_prefill ? 0 : t_) * (size_t)h_out.rows;
    }
    S2(assign, KTOP); S2(d_as_g, KTOP); S2(d_as_d, KTOP); S2(d_as_a, KTOP); S2(d_as_b, KTOP);
    SI(aq, DIM); SI(aq2, DIM); SI(daq, (size_t)KTOP * FF);
    SH(ad, DIM / QK8_0); SH(ad2, DIM / QK8_0); SH(dad, (size_t)KTOP * FF / QK8_0);
    g_kvjobs = (kv_job *)dalloc_bytes(sizeof(kv_job) * (size_t)g_nb);
    SI(shq, FF); SH(shd, FF / QK8_0);      // R111: the shared expert's own pack target, so that packing
                                           // it cannot clobber the `mixed` the router and unions read
    // R117: the attention output's pack target, one slot a token.  `wo` takes G4 = 4096 values a token, the
    // batch slots' `aq` are NEMBD = 2048 wide (the residual), so the chunk's eight packs need their own
    // stacked buffer -- that is what lets `wo` be one launch a chunk instead of one a token.
    SI(woq, G4); SH(wod, G4 / QK8_0);
    if (g_nb > 1) {                       // R120: per-token attention scratch, only a chunk needs it
        SF(att_pm, NQH * 16); SF(att_ps, NQH * 16); SF(att_pacc, (size_t)NQH * 16 * QD);
    }
    {
        // hybrid staging slabs are unused when every expert is resident; at a 256-token chunk their
        // per-token copies alone would be 3 GB
        const size_t slab = (size_t)KTOP * 512 * 1024;
        const size_t nsl = g_dev_ffn_ok ? 1 : (size_t)g_nb;
        uint8_t * qsg = (uint8_t *)dalloc_bytes(slab * nsl);
        uint8_t * qsu = (uint8_t *)dalloc_bytes(slab * nsl);
        uint8_t * qsd = (uint8_t *)dalloc_bytes(slab * nsl);
        for (int t_ = 0; t_ < g_nb; ++t_) {
            const size_t off = g_dev_ffn_ok ? 0 : (size_t)t_ * slab;
            bs[(size_t)t_].sg = qsg + off; bs[(size_t)t_].su = qsu + off; bs[(size_t)t_].sd = qsd + off;
        }
    }
    if (g_nb > 1) {
        if (!g_moe_order) g_moe_order = (int *)dalloc_bytes(sizeof(int) * (size_t)g_nb * KTOP);
        if (!g_moe_off) g_moe_off = (int *)dalloc_bytes(sizeof(int) * (NEXP + 1));
        if (!g_moe_gdesc) g_moe_gdesc = (int2 *)dalloc_bytes(sizeof(int2) * (size_t)g_nb * KTOP);
        if (!g_moe_ng) g_moe_ng = (int *)dalloc_bytes(sizeof(int));
    }
    for (int t_ = 0; t_ < g_nb; ++t_) {
        int * tk = (int *)dalloc_bytes(sizeof(int));
        int * dp = (int *)dalloc_bytes(sizeof(int) * KTOP);
        bs[(size_t)t_].tok_out = tk;
        bs[(size_t)t_].d_perm = dp;
        bs[(size_t)t_].x_valid = false;
    }
#undef SF
#undef SI
#undef SH
#undef SB
#undef S2
}

static void bind_slot(int t) {
    const BSlice & b = bs[(size_t)t];
    g_x = b.x; g_cur = b.cur; g_xn = b.xn; g_gate = b.gate; g_mixed = b.mixed; g_qkvz = b.qkvz;
    g_ba = b.ba; g_gs = b.gs; g_bs = b.bs; g_qkv = b.qkv; g_o = b.o; g_fin = b.fin; g_attn = b.attn;
    g_qg = b.qg; g_qr = b.qr; g_qnr = b.qnr; g_kf = b.kf; g_knr = b.knr; g_vf = b.vf; g_pre = b.pre;
    g_gated = b.gated; g_attn_gate = b.attn_gate; g_raw = b.raw; g_logits = b.logits; g_egate = b.egate;
    g_eup = b.eup; g_edown = b.edown; g_edown_sorted = b.edown_sorted; g_moe = b.moe; g_she = b.she;
    g_ffn = b.ffn; g_xout = b.xout; g_loh = b.loh; g_inj = b.inj; g_sw = b.sw; g_sw8 = b.sw8;
    g_sh3 = b.sh3; g_d_wo = b.d_wo; g_rweight = b.rweight; g_plekey = b.plekey; g_pkn = b.pkn;
    g_pqn = b.pqn; g_pg = b.pg; g_pcn = b.pcn; g_ple_emb = b.ple_emb; g_head = b.head; g_pv = b.pv;
    g_router_act = b.router_act; g_tok_out = b.tok_out; g_d_perm = b.d_perm;
    g_assign = b.assign; g_d_as_g = b.d_as_g; g_d_as_d = b.d_as_d; g_d_as_a = b.d_as_a; g_d_as_b = b.d_as_b;
    g_aq = b.aq; g_aq2 = b.aq2; g_daq = b.daq; g_ad = b.ad; g_ad2 = b.ad2; g_dad = b.dad;
    g_shq = b.shq; g_shd = b.shd;
    g_shg = b.shg; g_shu = b.shu; g_shc = b.shc; g_shs = b.shs;
    g_stage_g = b.sg; g_stage_u = b.su; g_stage_d = b.sd;
    g_dev_x_valid = b.x_valid;
}

// the batched GEMV: one launch, `g_nb` activation rows, `g_nb` output rows
// R109: the *deep* arm is the tiled one -- it stages `BATCH` activation rows in LDS and dots each weight
// block against all of them, one accumulator a token -- and it is **bit-identical** to the single-row arm
// on every shape (`r30_levers` part E, max|d| = 0e+00) while costing 3.1-3.5x less per token at BATCH 4.
// `launch_gemv_soa_any` reaches it only when nblk > 2*WAVE, so a 2048-wide row (nblk = 64) never did.  The
// LDS budget is the contract: BATCH*nblk*36 <= 64 KB, which BATCH 4 satisfies for every row in the model.
// R112: depth.  The budget `BATCH*nblk*36 <= 64 KB` is a *per-shape* limit -- a 2048-wide row (nblk = 64)
// allows 28 rows, an 8192-wide one (nblk = 256) only 7 -- so a chunk of 8 or 16 cannot be one launch for
// every projection.  Rather than a second kernel, a shape that does not fit is split into the largest
// sub-batch that does: the same launches a shorter chunk would have issued, just grouped, and the same
// arithmetic (the deep arm is bit-identical to the single-row one, and splitting a launch does not change
// a row's summation order).
// R116: the depth arm for the chunk paths (16 lanes a row).  `GFX906_QWEN4_EXACT_GEMV` turns it off, which is
// how the two arms are run interleaved and how chunked prefill is still checked bit-for-bit.
static bool g_lpr_gemv = getenv("GFX906_QWEN4_EXACT_GEMV") == nullptr;
// R120: the chunk's attention as one launch (blockIdx.z = token), and the three elementwise steps after it
// as one launch each over the same stacks.  The two knobs are separate so each arms' price is measurable
// on its own -- `GFX906_QWEN4_NO_ATTN_NT` issues the per-token attention pair, `GFX906_QWEN4_NO_STACK_ATTN` the
// per-token Hadamard/gate/pack (both = the pre-R120 code).
static bool g_attn_nt = getenv("GFX906_QWEN4_NO_ATTN_NT") == nullptr;
static bool g_attn_stack = getenv("GFX906_QWEN4_NO_STACK_ATTN") == nullptr;
// R121: depth 8 is the top of the LPR arm's own curve, so a chunk deeper than 8 is split into 8s even when
// the LDS would hold it.  Measured (rocprofv3, 240-token prompt, per prompt token): the chunk-16 dense arm
// costs **4.11 - 3.73 = +0.38 ms a token** more than the chunk-8 one, of which the dense GEMVs are *all* of
// it (-0.28 ms the 2048-wide lpr arm, +0.02 the multi arm, the unions unchanged at 0.98) -- the 16-depth
// launch is 2-2.5x worse per token than two 8s, which is the LDS-at-36-KB/one-block-a-CU effect R116 saw
// from the outside (chunk 16 152 against chunk 8's 181) and which r33_depth's table hid, because it measured
// the head's 248320 rows and not the shapes that end in one pass at 240 blocks.
// `GFX906_QWEN4_NO_SPLIT16` restores the single launch, which is the arm this was measured against.
static bool g_split16 = getenv("GFX906_QWEN4_NO_SPLIT16") == nullptr;
static bool g_hc_split = getenv("GFX906_QWEN4_NO_HC_SPLIT") == nullptr;   // R122
static bool g_tile = getenv("GFX906_QWEN4_NO_TILE") == nullptr;           // R125
static bool g_tile64 = getenv("GFX906_QWEN4_NO_TILE64") == nullptr;       // R131
static bool g_tile32 = getenv("GFX906_QWEN4_TILE16") == nullptr;          // R126: 0 = two launches of 16
static size_t g_split_lds = getenv("GFX906_QWEN4_SPLIT_LDS") ? (size_t)atol(getenv("GFX906_QWEN4_SPLIT_LDS"))
                                                        : 0u;       // 0 = blanket split (the shipped arm)
// R117: a few-row, wide projection (the hyper-connection's 260x8192) cannot fill the card from its rows
// alone -- 260 rows is 9 blocks of 32 -- so it takes a K-split: `gemv_split_for` picks the largest split
// that still fits 3 blocks a CU, which is 8 here (9 KB of LDS, 72 blocks).  Off with the exact arm.
static float * g_part = nullptr;
static size_t g_part_n = 0;
// the smallest chunk depth that takes the 16-lanes-a-row walk; 4 is measured in R116, 8 is the shipped
// default (below it the staged activation already fits LDS three blocks a CU, which is what the deep arm
// needs to beat the exact one -- see r33_depth's table)
static int g_lpr_min = getenv("GFX906_QWEN4_LPR_MIN") ? atoi(getenv("GFX906_QWEN4_LPR_MIN")) : 8;
// R122: a shape log for the dense half, so the profile can be read per *shape* and not per template.  Every
// `gemv_b`/`gemv_multi` call writes one line in launch order (rows, nblk, and how many launches it became),
// and `tools/gemv_join.py` joins those lines with rocprofv3's per-launch durations.  Off by default; a
// file, not stdout, because a prefill run issues tens of thousands of them.
static FILE * g_gemv_log = nullptr;
static void gemv_log_open() {
    const char * p = getenv("GFX906_QWEN4_GEMV_LOG");
    if (!p) return;
    g_gemv_log = fopen(p, "w");
    if (!g_gemv_log) fprintf(stderr, "cannot write %s\n", p);
}

// One line per *launch*, written where the launch happens: the arm a shape takes depends on the LDS budget
// and on g_nb, so logging per `gemv_b` call would not line up with the profile (a depth-16 call is two
// launches, and a shape that misses the LDS splits further).  `tools/gemv_join.py` reads rows/nblk/batch.
template <typename DT>
static void gemv_note(const DT & w, int batch) {
    if (g_gemv_log) fprintf(g_gemv_log, "%d %d %d\n", (int)w.rows, (int)w.nblk, batch);
}

template <int BATCH>
static inline void gemv_batch(const DT & w, const int8_t * aq, const __half * ad, float * out,
                              hipStream_t s) {
    const int nblk = w.nblk;
    if constexpr (BATCH >= 64) {
        if (g_tile64 && g_tile && g_lpr_gemv && w.rows >= 1024 && nblk <= 512) {
            if (BATCH >= 128 && nblk <= 16) {
                for (int t = 0; t < BATCH; t += 128) {
                    gemv_note(w, 128);
                    launch_gemm_q8_tile128(w.q, w.d, aq + (size_t)t * nblk * QK8_0, ad + (size_t)t * nblk,
                                           out + (size_t)t * (size_t)w.rows, w.rows, nblk, s);
                }
            } else {
                for (int t = 0; t < BATCH; t += 64) {
                    gemv_note(w, 64);
                    launch_gemm_q8_tile64(w.q, w.d, aq + (size_t)t * nblk * QK8_0, ad + (size_t)t * nblk,
                                          out + (size_t)t * (size_t)w.rows, w.rows, nblk, s);
                }
            }
            return;
        }
    }
    if constexpr (BATCH >= 64) {
        if (g_hc_split && g_lpr_gemv && w.rows <= 320 && nblk >= 64) {
            const int ks = gemv_split_for(w.rows, nblk, 32);
            if (ks >= 2) {
                const size_t need = (size_t)ks * (size_t)BATCH * (size_t)w.rows;
                if (need > g_part_n) {
                    if (g_part) HIPCHK(hipFree(g_part));
                    g_part = (float *)dalloc_bytes(sizeof(float) * need);
                    g_part_n = need;
                }
                for (int t = 0; t < BATCH; t += 32) gemv_note(w, 32);
                launch_gemv_soa_deep_split_batched(w.q, w.d, aq, ad, g_part, out, w.rows, nblk, BATCH, ks, s);
                return;
            }
        }
    }
    if constexpr (BATCH > 32) {
        for (int t = 0; t < BATCH; t += 32)
            gemv_batch<32>(w, aq + (size_t)t * nblk * QK8_0, ad + (size_t)t * nblk,
                           out + (size_t)t * (size_t)w.rows, s);
        return;
    }
    // R121: a chunk deeper than 8 runs as 8s (see g_split16).  Bit-identical by construction, as every
    // other split here is: a launch boundary does not change a row's summation order.
    // R125: the K-loop tile (R123's bench, now an arm) for the shapes whose grid it can fill.  Two
    // launches of 16 at a depth-32 chunk, one at a depth-16 one; `GFX906_QWEN4_NO_TILE` restores the walk.
    if constexpr (BATCH >= 16) {
        if (g_tile && g_lpr_gemv && g_nb >= 16 && w.rows >= 1024 && nblk <= 512) {
            // R126: a depth-32 chunk takes one launch of 32 tokens with one row a lane group (16 rows a
            // CTA) -- r34_tile measures that 1.2-2.0x over two launches of 16 at 32 rows on every shape
            // the arm takes, and the head unchanged.
            // `GFX906_QWEN4_TILE16` restores R125's two launches of 16 at 32 rows a CTA.
            const bool use32 = BATCH >= 32 && g_tile32;
            if (use32) {
                gemv_note(w, 32);
                launch_gemm_q8_tile<32, 1>(w.q, w.d, aq, ad, out, w.rows, nblk, s);
            } else {
                for (int t = 0; t < BATCH; t += 16) {
                    gemv_note(w, 16);
                    launch_gemm_q8_tile<16>(w.q, w.d, aq + (size_t)t * nblk * QK8_0, ad + (size_t)t * nblk,
                                            out + (size_t)t * (size_t)w.rows, w.rows, nblk, s);
                }
            }
            return;
        }
    }
    // R122: on by default for the chunk arms (depth >= 4).  The 260-row x 8192 shapes are 3 blocks of 240 at
    // depth 4 -- 78 GB/s -- and a K-split of 8 puts 24 blocks on the card: 261-262 -> 265-268 tok/s at both
    // prompt lengths, 6 of 6 interleaved pairs.  Depth 1 (decode) is left on the unsplit arm: the split is a
    // second launch plus a reduce, which at 72 GEMV launches a token is a cost without the win (72.1 -> 71.4).
    if constexpr (BATCH >= 4) {
    if (g_hc_split && g_lpr_gemv && w.rows <= 320 && nblk >= 64) {
        const int ks = gemv_split_for(w.rows, nblk, BATCH);
        if (ks >= 2) {
            const size_t need = (size_t)ks * (size_t)BATCH * (size_t)w.rows;
            if (need > g_part_n) {
                if (g_part) HIPCHK(hipFree(g_part));
                g_part = (float *)dalloc_bytes(sizeof(float) * need);
                g_part_n = need;
            }
            gemv_note(w, BATCH);
            launch_gemv_soa_deep_split_any(w.q, w.d, aq, ad, g_part, out, w.rows, nblk, BATCH, ks, s);
            return;
        }
    }
    }
    // R128: let the split-K run at the chunk's own BATCH (32) instead of splitting to 8 first: the
    // 260-row x 8192 shapes fit KSPLIT16 at BATCH 32 (18 KB LDS), so one kernel + one reduce covers the
    // whole chunk instead of four.
        if constexpr (BATCH > 8) {
        // R122 tested the obvious refinement -- split only the shapes whose staged activation misses the LDS
        // (the narrow ones fit 4.6-9 KB at depth 16) -- and it *loses*: 263 tok/s at chunk 16 with the
        // blanket split, 230-234 with a per-shape threshold at every setting from 8 to 64 KB.  Depth costs
        // the inner loop, not the LDS (see R122), so the split stays blanket; `GFX906_QWEN4_SPLIT_LDS` is kept to
        // reproduce that measurement.
        if (g_split16 && (g_split_lds == 0 || (size_t)BATCH * (size_t)nblk * 36u > g_split_lds)) {
            const size_t off = (size_t)8 * (size_t)nblk;
            gemv_batch<8>(w, aq, ad, out, s);
            gemv_batch<8>(w, aq + off * QK8_0, ad + off, out + (size_t)8 * (size_t)w.rows, s);
            if constexpr (BATCH >= 24) {                  // a 32-token chunk: 4 x 8
                gemv_batch<8>(w, aq + 2 * off * QK8_0, ad + 2 * off, out + (size_t)16 * (size_t)w.rows, s);
                gemv_batch<8>(w, aq + 3 * off * QK8_0, ad + 3 * off, out + (size_t)24 * (size_t)w.rows, s);
            }
            return;
        }
    }
    if (nblk <= 512 && (size_t)BATCH * (size_t)nblk * 36u <= 65536u) {
        // R116: at depth 8 and up the 64-lane reduction is the largest term in the dense half (2.13x on
        // the head, R115), so the chunk arms take the 16-lanes-a-row walk; depth 1/2/4 keep the exact one,
        // which is also what the decode path uses.  `GFX906_QWEN4_EXACT_GEMV` runs both arms off one binary.
        if (BATCH >= g_lpr_min) {
            gemv_note(w, BATCH);
            if (g_lpr_gemv) launch_gemv_soa_lpr<BATCH, true>(w.q, w.d, aq, ad, out, w.rows, nblk, s);
            else launch_gemv_soa_deep<BATCH, true>(w.q, w.d, aq, ad, out, w.rows, nblk, s);
        } else {
            gemv_note(w, BATCH);
            launch_gemv_soa_deep<BATCH, true>(w.q, w.d, aq, ad, out, w.rows, nblk, s);
        }
        return;
    }
    if constexpr (BATCH > 1) {
        constexpr int H = BATCH / 2;                  // the largest sub-batch that fits, recursively
        const size_t off = (size_t)H * (size_t)nblk;
        gemv_batch<H>(w, aq, ad, out, s);
        gemv_batch<H>(w, aq + off * 32, ad + off, out + (size_t)H * (size_t)w.rows, s);
        if constexpr (BATCH % 2) {                    // an odd depth leaves the tail to the 1-row arm
            const size_t l = (size_t)(BATCH - 1) * (size_t)nblk;
            gemv_batch<1>(w, aq + l * 32, ad + l, out + (size_t)(BATCH - 1) * (size_t)w.rows, s);
        }
        return;
    }
    gemv_note(w, 1);
    launch_gemv_soa_any<1, true>(w.q, w.d, aq, ad, out, w.rows, nblk, s);
}

// R109: chunked prefill.  The batch path gives every slot its *own* `State` because its slots are
// independent sequences.  A prefill chunk is not: its slots are consecutive tokens of **one** sequence, so
// they share the block's state and the tokens must be processed in order -- which the `for (int t)` loops
// inside the two block halves already do.  `g_prefill` therefore only redirects the state lookup and moves
// the position to `tpos + t`; the arithmetic of a token is untouched (checked against the sequential run
// by dump, bit for bit when the exact GEMV arm is on, to 1e-3 of a logit with the R116 depth arm).
static std::vector<State> * g_st = nullptr;               // the single-token path's states, one a block
static inline State & slot_state(int il, int t) {
    return g_prefill ? (*g_st)[(size_t)il] : stb[(size_t)t][(size_t)il];
}

// R114: N independent GEMVs off one packed activation in one launch.  All of a group share `nblk` and the
// activation, which is the whole reason they can be merged; the jobs are the block's own projections.
template <int NJOB>
static void gemv_multi_chunk32(const void * wq[NJOB], const void * wd[NJOB],
                               float * oo[NJOB], const int M[NJOB], int nblk,
                               const int8_t * aq, const __half * ad, hipStream_t s) {
    if (g_tile && g_lpr_gemv && nblk <= 512 && [&] {
            int tot = 0; for (int j = 0; j < NJOB; ++j) tot += M[j]; return tot >= 1024; }()) {
        if (g_gemv_log) fprintf(g_gemv_log, "%d %d %d\n", M[0], nblk, 32);
        launch_gemm_q8_tile_multi<32, 1, NJOB>(wq, wd, oo, M, aq, ad, nblk, s);
        return;
    }
    for (int g = 0; g < 4; ++g) {
        const size_t off = (size_t)g * 8 * (size_t)nblk;
        if (g_gemv_log) fprintf(g_gemv_log, "%d %d %d\n", M[0], nblk, 8);
        float * og[NJOB];
        for (int j = 0; j < NJOB; ++j) og[j] = oo[j] + (size_t)g * 8 * (size_t)M[j];
        if (g_lpr_gemv) launch_gemv_soa_lpr_multi<8, true, NJOB>(wq, wd, aq + off * QK8_0, ad + off, og, M, nblk, s);
        else launch_gemv_soa_deep_multi<8, true, NJOB>(wq, wd, aq + off * QK8_0, ad + off, og, M, nblk, s);
    }
}

template <int NJOB>
static void gemv_multi_chunk64(const void * const wq[NJOB], const void * const wd[NJOB],
                               float * const oo[NJOB], const int M[NJOB], int nblk,
                               const int8_t * aq, const __half * ad, int ntok, hipStream_t s) {
    for (int t = 0; t < ntok; t += 64) {
        float * ot[NJOB];
        for (int j = 0; j < NJOB; ++j) ot[j] = oo[j] + (size_t)t * (size_t)M[j];
        if (g_gemv_log) fprintf(g_gemv_log, "%d %d %d\n", M[0], nblk, 64);
        launch_gemm_q8_tile64_multi(wq, wd, ot, M, nblk, NJOB, aq + (size_t)t * nblk * QK8_0,
                                    ad + (size_t)t * nblk, s);
    }
}

template <int NJOB>
static void gemv_multi(const DT * const w[NJOB], const int8_t * aq, const __half * ad,
                       float * const out[NJOB], hipStream_t s) {
    const int nblk = w[0]->nblk;
    const void * wq[NJOB];
    const void * wd[NJOB];
    float * oo[NJOB];
    int M[NJOB];
    for (int j = 0; j < NJOB; ++j) {
        wq[j] = w[j]->q; wd[j] = w[j]->d; M[j] = w[j]->rows; oo[j] = out[j];
        if (w[j]->nblk != nblk) { fprintf(stderr, "gemv_multi: nblk mismatch\n"); abort(); }
    }
    switch (g_nb) {
        case 2:  gemv_note(*w[0], 2); launch_gemv_soa_deep_multi<2, true, NJOB>(wq, wd, aq, ad, oo, M, nblk, s); break;
        case 4:  gemv_note(*w[0], 4); launch_gemv_soa_deep_multi<4, true, NJOB>(wq, wd, aq, ad, oo, M, nblk, s); break;
        case 8:
            gemv_note(*w[0], 8);
            if (g_lpr_gemv) launch_gemv_soa_lpr_multi<8, true, NJOB>(wq, wd, aq, ad, oo, M, nblk, s);
            else launch_gemv_soa_deep_multi<8, true, NJOB>(wq, wd, aq, ad, oo, M, nblk, s);
            break;
        case 16:
            if (g_tile && g_lpr_gemv && nblk <= 512 && [&] {
                    int tot = 0; for (int j = 0; j < NJOB; ++j) tot += M[j]; return tot >= 1024; }()) {
                gemv_note(*w[0], 16);
                launch_gemm_q8_tile_multi<16, 2, NJOB>(wq, wd, oo, M, aq, ad, nblk, s);
                break;
            }
            if (g_split16) {
                // R121: same split as `gemv_batch`'s -- two launches of 8 off the same activation stack.
                const size_t off = (size_t)8 * (size_t)nblk;
                float * o2[NJOB];
                for (int j = 0; j < NJOB; ++j) o2[j] = oo[j] + (size_t)8 * (size_t)M[j];
                gemv_note(*w[0], 8);
                if (g_lpr_gemv) {
                    launch_gemv_soa_lpr_multi<8, true, NJOB>(wq, wd, aq, ad, oo, M, nblk, s);
                    gemv_note(*w[0], 8);
                    launch_gemv_soa_lpr_multi<8, true, NJOB>(wq, wd, aq + off * QK8_0, ad + off, o2, M, nblk, s);
                } else {
                    launch_gemv_soa_deep_multi<8, true, NJOB>(wq, wd, aq, ad, oo, M, nblk, s);
                    gemv_note(*w[0], 8);
                    launch_gemv_soa_deep_multi<8, true, NJOB>(wq, wd, aq + off * QK8_0, ad + off, o2, M, nblk, s);
                }
                break;
            }
            gemv_note(*w[0], 16);
            if (g_lpr_gemv) launch_gemv_soa_lpr_multi<16, true, NJOB>(wq, wd, aq, ad, oo, M, nblk, s);
            else launch_gemv_soa_deep_multi<16, true, NJOB>(wq, wd, aq, ad, oo, M, nblk, s);
            break;
        case 32:
            gemv_multi_chunk32<NJOB>(wq, wd, oo, M, nblk, aq, ad, s);
            break;
        case 64: case 128: case 256: {
            const int nb = g_nb;
            int tot = 0;
            for (int j = 0; j < NJOB; ++j) tot += M[j];
            if (g_tile64 && g_tile && g_lpr_gemv && nblk <= 512 && tot >= 2048) {
                gemv_multi_chunk64<NJOB>(wq, wd, oo, M, nblk, aq, ad, nb, s);
                break;
            }
            for (int t = 0; t < nb; t += 32) {
                float * og[NJOB];
                for (int j = 0; j < NJOB; ++j) og[j] = oo[j] + (size_t)t * (size_t)M[j];
                gemv_multi_chunk32<NJOB>(wq, wd, og, M, nblk,
                                         aq + (size_t)t * nblk * QK8_0, ad + (size_t)t * nblk, s);
            }
            break;
        }
        default: gemv_note(*w[0], 1); launch_gemv_soa_deep_multi<1, true, NJOB>(wq, wd, aq, ad, oo, M, nblk, s); break;
    }
}

static void gemv_b_n(const DT & w, const int8_t * aq, const __half * ad, float * out, int n,
                     hipStream_t s) {
    switch (n) {
        case 2:  gemv_batch<2>(w, aq, ad, out, s); break;
        case 4:  gemv_batch<4>(w, aq, ad, out, s); break;
        case 8:  gemv_batch<8>(w, aq, ad, out, s); break;
        case 16: gemv_batch<16>(w, aq, ad, out, s); break;
        case 32: gemv_batch<32>(w, aq, ad, out, s); break;
        case 64: gemv_batch<64>(w, aq, ad, out, s); break;
        case 128: gemv_batch<128>(w, aq, ad, out, s); break;
        case 256: gemv_batch<256>(w, aq, ad, out, s); break;
        default: gemv_batch<1>(w, aq, ad, out, s); break;
    }
}
static void gemv_b(const DT & w, const int8_t * aq, const __half * ad, float * out, hipStream_t s) {
    gemv_b_n(w, aq, ad, out, g_nb, s);
}
// Exact per-row summation order of the single-token `gemv_dev` (k_gemv_q8s, LPR=WAVE, one block a
// lane then wave_sum), batched over tokens: the deep LPR=WAVE arm has the same dot order.  Used by the
// batched PLE block, which must reproduce the sequential path's arithmetic bit for bit.
static void gemv_b_exact_chunk(const DT & w, const int8_t * aq, const __half * ad, float * out,
                               int n, int ntok, hipStream_t s) {
    const int nblk = w.nblk;
    if (ntok >= 8 && (size_t)8 * (size_t)nblk * 36u <= 65536u) {
        launch_gemv_soa_deep<8, true>(w.q, w.d, aq, ad, out, w.rows, nblk, s);
    } else if (ntok >= 4 && (size_t)4 * (size_t)nblk * 36u <= 65536u) {
        launch_gemv_soa_deep<4, true>(w.q, w.d, aq, ad, out, w.rows, nblk, s);
    } else {
        launch_gemv_soa_deep<2, true>(w.q, w.d, aq, ad, out, w.rows, nblk, s);
    }
    (void)n;
}
static void gemv_b_exact_n(const DT & w, const int8_t * aq, const __half * ad, float * out, int n,
                           hipStream_t s) {
    if (w.nblk == 64) {
        for (int t = 0; t < n; ) {
            const int rem = n - t;
            const int use = rem >= 32 ? 32 : rem >= 16 ? 16 : rem >= 8 ? 8 : rem >= 4 ? 4 : 2;
            const int8_t * aqt = aq + (size_t)t * 64 * QK8_0;
            const __half * adt = ad + (size_t)t * 64;
            float * ot = out + (size_t)t * (size_t)w.rows;
            switch (use) {
                case 32: launch_gemv_q8_exact_batch64<32>(w.q, w.d, aqt, adt, ot, w.rows, s); break;
                case 16: launch_gemv_q8_exact_batch64<16>(w.q, w.d, aqt, adt, ot, w.rows, s); break;
                case 8:  launch_gemv_q8_exact_batch64<8>(w.q, w.d, aqt, adt, ot, w.rows, s); break;
                case 4:  launch_gemv_q8_exact_batch64<4>(w.q, w.d, aqt, adt, ot, w.rows, s); break;
                default: launch_gemv_q8_exact_batch64<2>(w.q, w.d, aqt, adt, ot, w.rows, s); break;
            }
            t += use;
        }
        return;
    }
    for (int t = 0; t < n; ) {
        const int b = std::min(8, n - t);
        const int use = b >= 8 ? 8 : (b >= 4 ? 4 : 2);
        gemv_b_exact_chunk(w, aq + (size_t)t * w.nblk * QK8_0, ad + (size_t)t * w.nblk,
                           out + (size_t)t * (size_t)w.rows, n, use, s);
        t += use;
    }
}

// pack a device activation row into a workspace slot: the device quantiser (R78), no round trip
static void pack_dev(const float * dsrc, int K, int slot, hipStream_t s) {
    int8_t * q = slot ? g_aq2 : g_aq;
    __half * dd = slot ? g_ad2 : g_ad;
    launch_quant_q8(dsrc, q, dd, K / QK8_0, 1, s);
}
static bool g_trace_dev = getenv("GFX906_QWEN4_TRACE_DEV") != nullptr;
static void gemv_dev(const DT & w, const int8_t * aq, const __half * ad, float * out, hipStream_t s) {
    if (g_trace_dev) fprintf(stderr, "gemv_dev rows %d nblk %d @%p main=%p\n", w.rows, w.nblk,
                             __builtin_return_address(0), (void *)(size_t)0);
    launch_gemv_soa_any<1, true>(w.q, w.d, aq, ad, out, w.rows, w.nblk, s);
}

// ---------------------------------------------------------------- host pieces of the block

// the mixer's tail: `raw[260]` -> `lo[256] = silu(raw/hc)` and `inject[hc] = raw[256+h]/hc`.  Host,
// because that is what the harness does and this file has to agree with it (P5 moves it).
static void hc_tail(const std::vector<float> & raw, std::vector<float> & lo, std::vector<float> & inj) {
    lo.resize(256);
    inj.resize(NHC);
    for (int i = 0; i < 256; ++i) {
        const float v = raw[(size_t)i] / (float)NHC;
        lo[(size_t)i] = v / (1.f + expf(-v));
    }
    for (int h = 0; h < NHC; ++h) inj[(size_t)h] = raw[(size_t)256 + (size_t)h] / (float)NHC;
}

// the 8 picked experts, from the file's own bytes into the staging buffer (`sel.x` = slot)
static bool skip_gather = false;
static bool pin_gather = false;                 // read into pinned RAM first, then DMA from it
static double t_gather = 0.0;                   // seconds spent in the expert copies
static uint8_t * g_pin = nullptr;               // one reusable pinned staging buffer (Strata's note)
static size_t g_pin_bytes = 0;

// Strata's AMD note, which this measures: their expert uploads copy from **pinned** host memory through
// one reusable staging buffer, "to avoid repeated pageable-source registrations".  Our source is a
// file-backed mmap, which is the worst case for the driver (every upload pages the file in through a
// bounce buffer).  `--pin-gather` reads the slabs into pinned RAM with pread and DMAs from there, so
// the two costs -- SSD/page-cache read, and the bus -- stop being tangled together.
static void gather(const ExpPack & p, const std::vector<int> & who, uint8_t * dst) {
    if (skip_gather) return;
    const auto t0 = std::chrono::steady_clock::now();
    const GgufTensor * t = sh.tensor(p.name);
    if (!pin_gather) {
        const uint8_t * base = sh.data(*t);
        for (size_t a = 0; a < who.size(); ++a)
            upv(base + (size_t)who[a] * p.slab, dst + a * p.slab, p.slab);
    } else {
        const size_t need = p.slab * who.size();
        if (g_pin_bytes < need) { g_pin_bytes = need; g_pin = (uint8_t *)realloc(g_pin, need); }
        const off_t file_off = (off_t)(sh.file.data_offset() + t->offset);
        for (size_t a = 0; a < who.size(); ++a) {
            uint8_t * slot = g_pin + a * p.slab;
            if (pread(sh.fd, slot, p.slab, file_off + (off_t)((size_t)who[a] * p.slab)) != (ssize_t)p.slab) {
                fprintf(stderr, "pread %s expert %d failed\n", p.name.c_str(), who[a]);
                exit(3);
            }
        }
        HIPCHK(hipMemcpyAsync(dst, g_pin, need, hipMemcpyHostToDevice));
        HIPCHK(hipStreamSynchronize(nullptr));
    }
    t_gather += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// R102: one expert's slab straight from the file image into `dst`'s slot `slot0` -- the same copy
// `gather` makes, but targeted at an arena slot rather than a staging buffer, so a miss costs one upload
// and no second D2D pass.
static void gather_to(const ExpPack & p, int expert, uint8_t * dst, int slot0) {
    const GgufTensor * t = sh.tensor(p.name);
    const uint8_t * base = sh.data(*t);
    upv(base + (size_t)expert * p.slab, dst + (size_t)slot0 * p.slab, p.slab);
}

// R124 (probe, not shipped arithmetic): does the expert read dedup if the *assignment list is sorted by
// slot*?  Adjacent `blockIdx.y` values then share an expert, so its row slab is read once from DRAM and the
// rest of its readers hit L2 -- the dedup a grouped kernel gets by keeping the block in registers, but with
// no per-format kernel.  This sorts `as_g`/`as_d` in place, which is **wrong output** (a block then writes
// another assignment's row), so it is only for `--profile`/rocprof timings: `GFX906_QWEN4_SORT_DBG=1`.
__global__ void k_sort_dbg(int2 * __restrict__ as, int A) {
    __shared__ int cnt[257];
    __shared__ int2 src[512];
    for (int i = threadIdx.x; i <= 256; i += blockDim.x) cnt[i] = 0;
    for (int i = threadIdx.x; i < A; i += blockDim.x) src[i] = as[i];
    __syncthreads();
    for (int i = threadIdx.x; i < A; i += blockDim.x) atomicAdd(&cnt[src[i].x], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int r = 0;
        for (int e = 0; e <= 256; ++e) { const int c = cnt[e]; cnt[e] = r; r += c; }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < A; i += blockDim.x) {
        const int pos = atomicAdd(&cnt[src[i].x], 1);
        as[pos] = src[i];
    }
}
static bool g_sort_dbg = getenv("GFX906_QWEN4_SORT_DBG") != nullptr;
static bool g_moe_group = getenv("GFX906_QWEN4_NO_MOE_GROUP") == nullptr;

// R129: sort assignment *indices* by arena slot (without touching the original assignment arrays, so
// every output still lands on its own row).  One block, two passes over the assignments and a 256-bin
// prefix sum in shared memory; written for the chunk's A up to 2048.
__global__ void k_moe_group(const int2 * __restrict__ assign, int * __restrict__ order,
                            int * __restrict__ off, int2 * __restrict__ gdesc,
                            int * __restrict__ ngroups, int nassign, int nslot, int G) {
    __shared__ int cnt[256];
    __shared__ int cur[256];
    const int tid = threadIdx.x;
    if (tid < 256) cnt[tid] = 0;
    __syncthreads();
    for (int a = tid; a < nassign; a += blockDim.x) atomicAdd(&cnt[assign[a].x], 1);
    __syncthreads();
    if (tid == 0) {
        int r = 0;
        for (int s = 0; s < nslot; ++s) { const int c = cnt[s]; off[s] = r; cur[s] = r; r += c; }
        off[nslot] = r;
    }
    __syncthreads();
    for (int a = tid; a < nassign; a += blockDim.x) {
        const int pos = atomicAdd(&cur[assign[a].x], 1);
        order[pos] = a;
    }
    __syncthreads();
    // R129/R131: list (slot, first assignment position) for every group of up to G assignments, so the
    // launch's grid.y is a work list and a hot expert's many picks are spread over many CTAs instead of
    // serialised inside one CTA.  R131: build the list in parallel (8-step shared scan over the 256
    // slots); the old single-thread write loop cost 62 us a call at chunk 256.
    __shared__ int cnt_g[256];
    __shared__ int scan_g[256];
    if (tid < 256) {
        const int len = off[tid + 1] - off[tid];
        cnt_g[tid] = (len + G - 1) / G;
        scan_g[tid] = cnt_g[tid];
    }
    __syncthreads();
    for (int d = 1; d < 256; d <<= 1) {
        int v = scan_g[tid];
        if (tid >= d) v += scan_g[tid - d];
        __syncthreads();
        scan_g[tid] = v;
        __syncthreads();
    }
    if (tid == 255) ngroups[0] = scan_g[255];
    if (tid < 256) {
        const int base = tid == 0 ? 0 : scan_g[tid - 1];
        const int p0 = off[tid];
        const int nc = cnt_g[tid];
        for (int j = 0; j < nc; ++j) gdesc[base + j] = make_int2(tid, p0 + j * G);
    }
}
static void launch_moe_group(const int2 * assign, int * order, int * off, int2 * gdesc,
                             int * ngroups, int nassign, int nslot, int G, hipStream_t s) {
    k_moe_group<<<1, 256, 0, s>>>(assign, order, off, gdesc, ngroups, nassign, nslot, G);
}

// the union dispatch, exactly the harness's (one kernel per source format: R32)
static void moe_union(uint32_t type, const void * W, const void * Aq, const void * Ad, float * out,
                      const int2 * assign, int rows, int nblk, int nassign, hipStream_t s,
                      const signed char * ks, const char * what, const int * order = nullptr,
                      const int * off = nullptr, const int2 * gdesc = nullptr,
                      const int * ngroups = nullptr) {
    switch (type) {
        case GGML_TYPE_IQ3_S:
            if (order && off && gdesc && ngroups && g_moe_group)
                launch_gemv_moe_group_iq3s(W, Aq, Ad, out, assign, order, off, gdesc, ngroups,
                                           rows, nblk, nassign, s);
            else
                launch_gemv_moe_union_iq3s(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
            break;
        case GGML_TYPE_IQ2_S:
            if (order && off && gdesc && ngroups && g_moe_group)
                launch_gemv_moe_group_iq2s(W, Aq, Ad, out, assign, order, off, gdesc, ngroups,
                                           rows, nblk, nassign, s);
            else launch_gemv_moe_union_iq2s(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
            break;
        case GGML_TYPE_IQ3_XXS:
            if (order && off && gdesc && ngroups && g_moe_group)
                launch_gemv_moe_group_iq3xxs(W, Aq, Ad, out, assign, order, off, gdesc, ngroups,
                                             rows, nblk, nassign, s);
            else launch_gemv_moe_union_iq3xxs(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
            break;
        case GGML_TYPE_IQ2_XXS:
            if (order && off && gdesc && ngroups && g_moe_group)
                launch_gemv_moe_group_iq2xxs(W, Aq, Ad, out, assign, order, off, gdesc, ngroups,
                                             rows, nblk, nassign, s);
            else launch_gemv_moe_union_iq2xxs(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
            break;
        case GGML_TYPE_IQ2_XS:
            if (order && off && gdesc && ngroups && g_moe_group)
                launch_gemv_moe_group_iq2xs(W, Aq, Ad, out, assign, order, off, gdesc, ngroups,
                                            rows, nblk, nassign, s);
            else launch_gemv_moe_union_iq2xs(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
            break;
        case GGML_TYPE_IQ4_XS:   launch_gemv_moe_union_iq4xs(W, Aq, Ad, out, assign, rows, nblk, nassign, s, ks); break;
        case GGML_TYPE_IQ1_M:    launch_gemv_moe_union_iq1m(W, Aq, Ad, out, assign, rows, nblk, nassign, s); break;
        case GGML_TYPE_Q4_K:     launch_gemv_moe_union_q4k_any(W, Aq, Ad, out, assign, rows, nblk, nassign, s); break;
        default:
            fprintf(stderr, "  %s: no expert union for %s\n", what, ggml_traits(type)->name);
            exit(2);
    }
}

// ---------------------------------------------------------------- --trace's comparison hook

// Set by `--trace` for the first prompt token only: comparing a block's internals against the
// layer-0 dump says which of its five steps is wrong, which a residual cannot.
static int trace_block = -1;
static const std::map<std::string, std::vector<float>> * trace_golden = nullptr;
static int trace_token = -1;

// The traced path needs the values on the host; the *untraced* path must not pay a stream sync for a
// comparison that will not happen.  Every `sync; if (trace) compare` pair in the block loops became one
// of these, which is 280 of the runner's ~400 syncs a token (R82).
static void trace_cmp(const char * name, const std::vector<float> & mine, int tok);

static void trace_cmp_dev(const char * name, const float * d, size_t n, int tok, hipStream_t s) {
    if (trace_block < 0 || !trace_golden) return;
    HIPCHK(hipStreamSynchronize(s));
    trace_cmp(name, down(d, n), tok);
}

static void trace_cmp(const char * name, const std::vector<float> & mine, int tok) {
    if (!trace_golden) return;
    auto it = trace_golden->find(name);
    if (it == trace_golden->end()) return;
    const std::vector<float> & g = it->second;
    // the goldens are **token-major**: `tok()` in r26 slices `v.begin() + t * per_token`, so token t
    // starts at t * dim (golden_extract.py already transposed the dump's [dim][tokens])
    const size_t dim = mine.size();
    double mx = 0.0, scale = 1e-30;
    for (size_t i = 0; i < dim; ++i) {
        const float w = g[(size_t)tok * dim + i];
        mx = std::max(mx, (double)fabsf(mine[i] - w));
        scale = std::max(scale, (double)fabsf(w));
    }
    // both numbers, because the harness reports `over eps` (normalised by max|want|) and an absolute
    // difference on a 50-wide tensor is not the same measurement
    printf("      %-20s max |d| %.3e   over eps %.3e\n", name, mx, mx / scale);
}

// ---------------------------------------------------------------- per-stage time
//
// Wall time per region, GPU and host together, because with ~200 host round trips a token the two are
// not separable by counting kernels.  Recording 5 events a block costs ~0.5 ms a token, which is why it
// is behind `--profile`.
static const char * const PH_NAME[8] = {"gdn", "attn", "ffn mixer", "ffn routed", "head", "ffn router", " ffn shared", ""};
// host wall clock, not hipEvents: a hipEvent pair measures the *stream's* time between two queue
// positions and therefore hides the host stalls between them, which is the whole thing being measured
// here (R82: the events said 3.4 ms of a 46.8 ms token, i.e. 93% of the token was host).
static std::chrono::steady_clock::time_point g_ph_t[8];
static double g_ph_acc[8];
static int g_ph_n[8];
static bool g_ph_used[8];
static bool g_ph_on = false;
static hipStream_t g_ph_s = nullptr;

// The block spans (0/1) enclose the four FFN spans, so reporting both as measured double-counts the FFN
// and can print more time in spans than the token took (R85: 59.4 ms of spans in a 38 ms token).  The
// block spans are therefore reported *exclusive*: what is left after the FFN sub-spans are taken out.
static constexpr int PH_FFN[4] = {2, 5, 3, 6};             // mixer, router, routed, shared
static double g_ph_ffn = 0;                                 // running sum of those four
static double g_ph_ffn0[8];                                 // ... as it stood when span i opened

static void ph_init() {}
static inline void ph_begin(int i) {
    if (g_ph_on) { g_ph_used[i] = true; g_ph_t[i] = std::chrono::steady_clock::now(); g_ph_ffn0[i] = g_ph_ffn; }
}
static inline void ph_end(int i) {
    if (!g_ph_on) return;
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g_ph_t[i]).count();
    if (i == 0 || i == 1) ms -= g_ph_ffn - g_ph_ffn0[i];    // exclusive of the FFN it encloses
    g_ph_acc[i] += ms;
    for (int k : PH_FFN) if (k == i) g_ph_ffn += ms;
}
static void ph_report() {
    if (!g_ph_on) return;
    double tot = 0;
    for (int i = 0; i < 8; ++i) { ++g_ph_n[i]; tot += g_ph_acc[i]; }
    printf("      stages:");
    for (int i = 0; i < 8; ++i) if (g_ph_used[i] && PH_NAME[i][0])
        printf(" %s %.1f", PH_NAME[i], g_ph_acc[i]);
    printf(" | in spans %.1f ms\n", tot);
    for (int i = 0; i < 8; ++i) { g_ph_acc[i] = 0; g_ph_n[i] = 0; }
    g_ph_ffn = 0;
}

// ---------------------------------------------------------------- the routed swiglu
//
// The eight slots' swiglu, on the device.  This looks like a trivial kernel and is one -- the reason it
// exists is R82: the host version needed two 16 KB device-to-host copies, 4096 `expf` on the CPU (which
// was also competing with other work), eight `pack_q8_soa_row` calls and two host-to-device copies, and
// cost **0.30 ms a block, 12.1 ms a token**.  `launch_quant_q8` is R78's device quantiser, byte-exact
// against `pack_q8_soa_row`, so only the swiglu is new here.
__global__ void k_moe_swiglu(const float * __restrict__ g, const float * __restrict__ u,
                             float * __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = g[i];
    out[i] = (x / (1.f + expf(-x))) * u[i];
}

// The host definition, on the same bytes (R32).  The two `expf`s are allowed to differ in the last bit;
// what the check below binds them to is the Q8 bytes, because that is what the GEMV consumes.
static std::vector<float> swiglu_ref(const std::vector<float> & g, const std::vector<float> & u) {
    std::vector<float> o(g.size());
    for (size_t i = 0; i < g.size(); ++i) o[i] = (g[i] / (1.f + expf(-g[i]))) * u[i];
    return o;
}

// ---------------------------------------------------------------- the MoE combine's order
//
// `k_moe_combine` sums the eight per-expert rows in *assignment* order, and an fp32 sum of eight terms
// depends on that order.  Which order the assignments arrive in depends on the arena (resident first,
// then missed), so without this the engine's logits would depend on how much of the expert set happens
// to be resident -- measured: the same eight experts reversed move the ten-token KL from 9.127e-03 to
// 7.450e-03 (`--order-reverse`, R80).  Sorting the eight by expert id and permuting the rows into that
// order before the combine makes the output independent of the tiering, which is what a prefix cache,
// an arena resize and `--deterministic` all need.
__global__ void k_permute_rows(const float * __restrict__ in, float * __restrict__ out,
                               const int * __restrict__ perm, int rows, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n) return;
    const int r = i / n, j = i - r * n;
    out[i] = in[(size_t)perm[r] * n + j];
}

static void permute_rows(const float * in, float * out, const std::vector<int> & perm, int rows, int n,
                         hipStream_t s) {
    upv(perm.data(), g_d_perm, sizeof(int) * perm.size());
    const int total = rows * n;
    k_permute_rows<<<(total + 255) / 256, 256, 0, s>>>(in, out, g_d_perm, rows, n);
}

// ---------------------------------------------------------------- the engram insert (block 1)

// `hidden` is this block's residual (4 streams), `emb` the 2048 gathered n-gram values.  Returns the
// new residual on the host -- the harness's own five steps, one round trip of 8 KB each way.
static std::vector<float> ple_insert(Block & b, State & S, const std::vector<float> & hidden,
                                    const std::vector<float> & emb, hipStream_t s) {
    upv(hidden.data(), g_x, sizeof(float) * hidden.size());
    upv(emb.data(), g_ple_emb, sizeof(float) * emb.size());
    pack_dev(g_ple_emb, NEMBD, 0, s);
    gemv_dev(b.ple_key, g_aq, g_ad, g_plekey, s);        // 8192 rows: one key per stream element
    gemv_dev(b.ple_value, g_aq, g_ad, g_attn, s);        // 2048 rows: the shared value
    launch_hc_norm(g_plekey, b.ple_nk, g_pkn, NEMBD, s, EPS);
    launch_hc_norm(g_x, b.ple_nq, g_pqn, NEMBD, s, EPS);
    HIPCHK(hipStreamSynchronize(s));
    const auto keyn = down(g_pkn, DIM), qn = down(g_pqn, DIM), val = down(g_attn, NEMBD);
    std::vector<float> gate((size_t)NHC), gated((size_t)DIM);
    for (int h = 0; h < NHC; ++h) {
        double acc = 0.0;
        for (int i = 0; i < NEMBD; ++i)
            acc += (double)keyn[(size_t)h * NEMBD + i] * qn[(size_t)h * NEMBD + i];
        // s = key.q / sqrt(n_embd), then a per-stream signed-sqrt gate (build_ple)
        const float sv = (float)(acc / sqrt((double)NEMBD));
        const float mag = sqrtf(std::max(fabsf(sv), 1e-6f));
        gate[(size_t)h] = 1.f / (1.f + expf(-(sv < 0 ? -mag : mag)));
        for (int i = 0; i < NEMBD; ++i)
            gated[(size_t)h * NEMBD + i] = val[(size_t)i] * gate[(size_t)h];
    }
    upv(gated.data(), g_pg, sizeof(float) * gated.size());
    launch_hc_norm(g_pg, b.ple_nc, g_pcn, NEMBD, s, EPS);
    HIPCHK(hipStreamSynchronize(s));
    const auto nrm = down(g_pcn, DIM);
    // the dilated depthwise conv over the history the ring holds (host: `hist` is 8 tokens)
    const int K = b.ple_ck, dil = P.dilation, hist = (K - 1) * dil;
    // R117: the conv's weights are dequantised *once* and kept, not once a token.  It is a host-side
    // dequantisation of DIM*K floats out of the GGUF, per token, at block 1 -- the single most repeated
    // piece of host work in a prefill chunk.  The tensor is a load-time constant, so this is the same
    // bytes every time.
    static std::vector<float> cw_cache;
    static bool cw_ready = false;
    if (!cw_ready) {
        cw_cache.assign((size_t)DIM * (size_t)K, 0.f);
        const GgufTensor * tc = sh.tensor(name_of("ple_conv1d.weight", b.il));
        if (!dequant_row(tc->type, sh.data(*tc), cw_cache.data(), (int)cw_cache.size())) {
            fprintf(stderr, "cannot dequantise the PLE conv\n");
            exit(2);
        }
        cw_ready = true;
    }
    const std::vector<float> & cw = cw_cache;
    S.ring.push_back(nrm);
    while ((int)S.ring.size() > hist + 1) S.ring.erase(S.ring.begin());
    const int last = (int)S.ring.size() - 1;
    std::vector<float> conv((size_t)DIM, 0.f);
    for (int c = 0; c < DIM; ++c) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
            const int j = last - (K - 1 - k) * dil;
            if (j >= 0) acc += (double)cw[(size_t)c * K + (size_t)k] * S.ring[(size_t)j][(size_t)c];
        }
        const float a = (float)acc;
        conv[(size_t)c] = a / (1.f + expf(-a));
    }
    std::vector<float> res((size_t)DIM);
    for (size_t i = 0; i < (size_t)DIM; ++i) res[i] = hidden[i] + gated[i] + conv[i];
    return res;
}

// R131: device side of the prefill PLE stage.  The gate is a dot of two 2048-float streams per token;
// one thread per (token, stream) walks the exact double accumulation order the host used, so the only
// difference is the device `expf` vs the host's last bit (checked by --verify).  The gated value and
// the conv+silu+residual add then stay on the device: no 8 MB key/q stacks round trip, and the two
// million host `expf`s per 256-token chunk disappear.
__global__ void k_ple_gate_scale(const float * __restrict__ keyn, const float * __restrict__ qn,
                                 const float * __restrict__ val, float * __restrict__ gated, int n) {
    const int t = (int)blockIdx.x;
    if (t >= n) return;
    __shared__ float gate[NHC];
    if (threadIdx.x < NHC) {
        const int h = (int)threadIdx.x;
        const float * kt = keyn + (size_t)t * DIM + (size_t)h * NEMBD;
        const float * qt = qn + (size_t)t * DIM + (size_t)h * NEMBD;
        double acc = 0.0;
        for (int i = 0; i < NEMBD; ++i) acc += (double)kt[i] * (double)qt[i];
        const float sv = (float)(acc / sqrt((double)NEMBD));
        const float mag = sqrtf(fmaxf(fabsf(sv), 1e-6f));
        gate[h] = 1.f / (1.f + expf(-(sv < 0 ? -mag : mag)));
    }
    __syncthreads();
    const float * vt = val + (size_t)t * NEMBD;
    float * gt = gated + (size_t)t * DIM;
    for (int i = (int)threadIdx.x; i < NEMBD; i += (int)blockDim.x) {
        const float v = vt[i];
#pragma unroll
        for (int h = 0; h < NHC; ++h) gt[(size_t)h * NEMBD + i] = v * gate[h];
    }
}

template <int NE>
__global__ void k_ple_conv_add(const float * __restrict__ seq, const float * __restrict__ cw,
                               const float * __restrict__ hidden, const float * __restrict__ gated,
                               float * __restrict__ out, int n, int prev_n, int K, int dil) {
    const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n * NE) return;
    const int t = idx / NE, c = idx - t * NE;
    const int total = prev_n + t + 1;
    double acc = 0.0;
    for (int kk = 0; kk < K; ++kk) {
        const int j = total - 1 - (K - 1 - kk) * dil;
        if (j >= 0) acc += (double)cw[(size_t)kk * NE + c] * (double)seq[(size_t)j * NE + c];
    }
    const float a = (float)acc;
    const float conv = a / (1.f + expf(-a));
    out[(size_t)t * NE + c] = hidden[(size_t)t * NE + c] + gated[(size_t)t * NE + c] + conv;
}

static void ple_insert_chunk_dev(Block & b, State & S, float * hidden_d,
                                 const std::vector<std::vector<float>> & emb, int n, hipStream_t s) {
    const size_t per = (size_t)5 * DIM + 2 * NEMBD;
    static float * buf = nullptr;
    static size_t cap = 0;
    if ((size_t)n * per > cap) {
        cap = (size_t)n * per;
        if (buf) hipFree(buf);
        buf = dnew(cap);
    }
    float * emb_d = buf;
    float * key_d = emb_d + (size_t)n * NEMBD;
    float * val_d = key_d + (size_t)n * DIM;
    float * keyn_d = val_d + (size_t)n * NEMBD;
    float * qn_d = keyn_d + (size_t)n * DIM;
    float * gated_d = qn_d + (size_t)n * DIM;

    std::vector<float> emb_flat((size_t)n * NEMBD);
    for (int t = 0; t < n; ++t)
        memcpy(emb_flat.data() + (size_t)t * NEMBD, emb[(size_t)t].data(), sizeof(float) * NEMBD);
    upv(emb_flat.data(), emb_d, sizeof(float) * emb_flat.size());
    launch_quant_q8(emb_d, bs[0].aq, bs[0].ad, NEMBD / QK8_0, n, s);
    gemv_b_exact_n(b.ple_key, bs[0].aq, bs[0].ad, key_d, n, s);
    gemv_b_exact_n(b.ple_value, bs[0].aq, bs[0].ad, val_d, n, s);
    launch_hc_norm(key_d, b.ple_nk, keyn_d, NEMBD, s, EPS, n);
    launch_hc_norm(hidden_d, b.ple_nq, qn_d, NEMBD, s, EPS, n);

    // device sequence = prior ring tokens + this chunk's pcn (written by the gated norm below)
    const int K = b.ple_ck, dil = P.dilation, hist = (K - 1) * dil;
    const int prev_n = (int)S.ring.size();
    static float * seq_buf = nullptr;
    static size_t seq_cap = 0;
    const size_t seq_need = (size_t)(prev_n + n) * DIM;
    if (seq_need > seq_cap) {
        seq_cap = seq_need + (size_t)(hist + 1) * DIM;
        if (seq_buf) hipFree(seq_buf);
        seq_buf = dnew(seq_cap);
    }
    for (int j = 0; j < prev_n; ++j)
        upv(S.ring[(size_t)j].data(), seq_buf + (size_t)j * DIM, sizeof(float) * DIM);
    float * pcn_d = seq_buf + (size_t)prev_n * DIM;

    k_ple_gate_scale<<<n, 128, 0, s>>>(keyn_d, qn_d, val_d, gated_d, n);
    launch_hc_norm(gated_d, b.ple_nc, pcn_d, NEMBD, s, EPS, n);

    // conv weights are a load-time constant: dequantise once, transpose to [k][channel] for coalescing
    static float * cw_d = nullptr;
    if (!cw_d) {
        std::vector<float> cw((size_t)DIM * (size_t)K, 0.f);
        const GgufTensor * tc = sh.tensor(name_of("ple_conv1d.weight", b.il));
        if (!dequant_row(tc->type, sh.data(*tc), cw.data(), (int)cw.size())) {
            fprintf(stderr, "cannot dequantise the PLE conv\n");
            exit(2);
        }
        std::vector<float> cwt((size_t)DIM * (size_t)K);
        for (int c = 0; c < DIM; ++c)
            for (int k = 0; k < K; ++k) cwt[(size_t)k * DIM + c] = cw[(size_t)c * K + k];
        cw_d = dnew(cwt.size());
        upv(cwt.data(), cw_d, sizeof(float) * cwt.size());
    }

    // key/query norms read hidden_d; the conv add reads hidden_d and writes it in place (same element)
    k_ple_conv_add<DIM><<<(n * DIM + 255) / 256, 256, 0, s>>>(seq_buf, cw_d, hidden_d, gated_d,
                                                              hidden_d, n, prev_n, K, dil);
    HIPCHK(hipStreamSynchronize(s));
    const int total = prev_n + n;
    const int keep = std::min(hist + 1, total);
    std::vector<float> tail((size_t)keep * DIM);
    HIPCHK(hipMemcpy(tail.data(), seq_buf + (size_t)(total - keep) * DIM,
                     sizeof(float) * tail.size(), hipMemcpyDeviceToHost));
    std::vector<std::vector<float>> nr;
    nr.reserve((size_t)keep);
    for (int idx = 0; idx < keep; ++idx)
        nr.emplace_back(tail.begin() + (size_t)idx * DIM, tail.begin() + (size_t)(idx + 1) * DIM);
    S.ring.swap(nr);
}

// R131: the PLE block for a prefill chunk.  The per-token host `ple_insert` above does a stream sync
// per projection and per norm (3 GEMVs/norms + 5 copies per prompt token); at a 256-token chunk that is
// 256 round trips and 3x256 tiny hc_norm grids.  This runs the two projections, both key/query norms and
// the gated norm as batched launches over the whole chunk, copies the three host-read stacks back once,
// keeps the exact scalar gate/conv arithmetic per token (same double sums, same order), and returns the
// stack to the caller, which uploads it in one copy.  n == 1 falls back to the per-token path.
static std::vector<float> ple_insert_chunk(Block & b, State & S, const std::vector<float> & hidden,
                                           const std::vector<std::vector<float>> & emb, int n,
                                           hipStream_t s) {
    const size_t per = (size_t)5 * DIM + 2 * NEMBD;
    static float * buf = nullptr;
    static size_t cap = 0;
    if ((size_t)n * per > cap) {
        cap = (size_t)n * per;
        if (buf) hipFree(buf);
        buf = dnew(cap);
    }
    float * emb_d = buf;
    float * key_d = emb_d + (size_t)n * NEMBD;
    float * val_d = key_d + (size_t)n * DIM;
    float * keyn_d = val_d + (size_t)n * NEMBD;
    float * qn_d = keyn_d + (size_t)n * DIM;
    float * gated_d = qn_d + (size_t)n * DIM;
    float * pcn_d = gated_d + (size_t)n * DIM;

    std::vector<float> emb_flat((size_t)n * NEMBD);
    for (int t = 0; t < n; ++t)
        memcpy(emb_flat.data() + (size_t)t * NEMBD, emb[(size_t)t].data(),
               sizeof(float) * NEMBD);
    upv(emb_flat.data(), emb_d, sizeof(float) * emb_flat.size());
    launch_quant_q8(emb_d, bs[0].aq, bs[0].ad, NEMBD / QK8_0, n, s);
    gemv_b_exact_n(b.ple_key, bs[0].aq, bs[0].ad, key_d, n, s);
    gemv_b_exact_n(b.ple_value, bs[0].aq, bs[0].ad, val_d, n, s);
    launch_hc_norm(key_d, b.ple_nk, keyn_d, NEMBD, s, EPS, n);
    launch_hc_norm(bs[0].x, b.ple_nq, qn_d, NEMBD, s, EPS, n);
    HIPCHK(hipStreamSynchronize(s));

    std::vector<float> keyn((size_t)n * DIM), qn((size_t)n * DIM), val((size_t)n * NEMBD);
    HIPCHK(hipMemcpy(keyn.data(), keyn_d, sizeof(float) * keyn.size(), hipMemcpyDeviceToHost));
    HIPCHK(hipMemcpy(qn.data(), qn_d, sizeof(float) * qn.size(), hipMemcpyDeviceToHost));
    HIPCHK(hipMemcpy(val.data(), val_d, sizeof(float) * val.size(), hipMemcpyDeviceToHost));

    std::vector<float> gated((size_t)n * DIM);
    {
        const int nth = std::min(n, (int)std::max(1u, std::thread::hardware_concurrency()));
        std::vector<std::thread> th;
        for (int k = 0; k < nth; ++k)
            th.emplace_back([&, k]() {
                for (int t = k; t < n; t += nth) {
                    const float * kt = keyn.data() + (size_t)t * DIM;
                    const float * qt = qn.data() + (size_t)t * DIM;
                    const float * vt = val.data() + (size_t)t * NEMBD;
                    float gate[NHC];
                    for (int h = 0; h < NHC; ++h) {
                        double acc = 0.0;
                        for (int i = 0; i < NEMBD; ++i)
                            acc += (double)kt[(size_t)h * NEMBD + i] * qt[(size_t)h * NEMBD + i];
                        const float sv = (float)(acc / sqrt((double)NEMBD));
                        const float mag = sqrtf(std::max(fabsf(sv), 1e-6f));
                        gate[h] = 1.f / (1.f + expf(-(sv < 0 ? -mag : mag)));
                    }
                    for (int h = 0; h < NHC; ++h)
                        for (int i = 0; i < NEMBD; ++i)
                            gated[(size_t)t * DIM + (size_t)h * NEMBD + i] = vt[i] * gate[h];
                }
            });
        for (auto & x : th) x.join();
    }
    upv(gated.data(), gated_d, sizeof(float) * gated.size());
    launch_hc_norm(gated_d, b.ple_nc, pcn_d, NEMBD, s, EPS, n);
    HIPCHK(hipStreamSynchronize(s));
    std::vector<float> pcn((size_t)n * DIM);
    HIPCHK(hipMemcpy(pcn.data(), pcn_d, sizeof(float) * pcn.size(), hipMemcpyDeviceToHost));

    // same cached dequantised conv weights and per-token ring/conv arithmetic as `ple_insert`
    static std::vector<float> cw_cache;
    static bool cw_ready = false;
    if (!cw_ready) {
        const int K = b.ple_ck;
        cw_cache.assign((size_t)DIM * (size_t)K, 0.f);
        const GgufTensor * tc = sh.tensor(name_of("ple_conv1d.weight", b.il));
        if (!dequant_row(tc->type, sh.data(*tc), cw_cache.data(), (int)cw_cache.size())) {
            fprintf(stderr, "cannot dequantise the PLE conv\n");
            exit(2);
        }
        cw_ready = true;
    }
    const int K = b.ple_ck, dil = P.dilation, hist = (K - 1) * dil;
    std::vector<float> out((size_t)n * DIM);
    const int prev_n = (int)S.ring.size();
    std::vector<const float *> seq((size_t)prev_n + n);
    for (int j = 0; j < prev_n; ++j) seq[(size_t)j] = S.ring[(size_t)j].data();
    for (int t = 0; t < n; ++t) seq[(size_t)prev_n + t] = pcn.data() + (size_t)t * DIM;
    {
        const int nth = std::min(n, (int)std::max(1u, std::thread::hardware_concurrency()));
        std::vector<std::thread> th;
        for (int k = 0; k < nth; ++k)
            th.emplace_back([&, k]() {
                for (int t = k; t < n; t += nth) {
                    const int total = prev_n + t + 1;
                    const float * ht = hidden.data() + (size_t)t * DIM;
                    const float * gt = gated.data() + (size_t)t * DIM;
                    float * ot = out.data() + (size_t)t * DIM;
                    for (int c = 0; c < DIM; ++c) {
                        double acc = 0.0;
                        for (int kk = 0; kk < K; ++kk) {
                            const int idx = total - 1 - (K - 1 - kk) * dil;
                            if (idx >= 0)
                                acc += (double)cw_cache[(size_t)c * K + (size_t)kk] * seq[(size_t)idx][(size_t)c];
                        }
                        const float a = (float)acc;
                        const float conv = a / (1.f + expf(-a));
                        ot[c] = ht[c] + gt[c] + conv;
                    }
                }
            });
        for (auto & x : th) x.join();
    }
    {
        const int total = prev_n + n;
        const int keep = std::min(hist + 1, total);
        std::vector<std::vector<float>> nr;
        nr.reserve((size_t)keep);
        for (int idx = total - keep; idx < total; ++idx) {
            const float * p = seq[(size_t)idx];
            nr.emplace_back(p, p + DIM);
        }
        S.ring.swap(nr);
    }
    return out;
}

// ---------------------------------------------------------------- the ffn half (every block)

// R102: before the device chain runs, the picks the arena does not hold are gathered into the spare
// slabs at [nres, nres + KTOP) and the block's map is patched.  The host needs the picks either way --
// that is the one sync the hybrid pays, and it is the price of running the chain with no host arithmetic
// at all.  Spares are cleared first: a slot reused by this token's miss must not still be claimed by the
// expert it held for the last one (that is exactly the silent wrong-slab read this design has to avoid).
static long g_hy_miss = 0, g_hy_slots = 0;
static void hybrid_gather(Block & b, hipStream_t s) {
    int2 as[KTOP];
    HIPCHK(hipMemcpy(as, g_assign, sizeof(int2) * KTOP, hipMemcpyDeviceToHost));
    const size_t il = (size_t)b.il;
    Arena & G = arena_g[il], & U = arena_u[il], & D = arena_d[il];
    bool dirty = false;
    for (int e = 0; e < NEXP; ++e)
        if (G.slot[(size_t)e] >= G.nres) {
            G.slot[(size_t)e] = -1; U.slot[(size_t)e] = -1; D.slot[(size_t)e] = -1;
            dirty = true;
        }
    int sp = G.nres;
    for (int r = 0; r < KTOP; ++r) {
        const int e = as[r].x;
        if (G.slot[(size_t)e] >= 0) continue;              // resident, or already gathered this token
        gather_to(b.ex_gate, e, G.w, sp);
        gather_to(b.ex_up, e, U.w, sp);
        gather_to(b.ex_down, e, D.w, sp);
        G.slot[(size_t)e] = sp; U.slot[(size_t)e] = sp; D.slot[(size_t)e] = sp;
        ++sp; ++g_hy_miss;
        dirty = true;
    }
    ++g_hy_slots;
    if (dirty) upv(G.slot.data(), g_d_slot[il], sizeof(int) * NEXP);
}

// From the block's residual (host, `cur` in the harness's naming) to its output residual.
// R111: the routed half of the FFN, on the device, for **one** token -- extracted verbatim from
// `ffn_half` so that the batched half below can call it per token.  It reads the bound token's
// `g_logits`/`g_aq`/`g_ad` and writes `g_moe`; every buffer it touches is a per-slot slice, so calling it
// in a loop is the same arithmetic the single-token path runs.
static void ffn_moe_device(Block & b, hipStream_t s) {
    const int DN = FF / QK8_0;                    // the routed experts' down-projection blocks
    if (!g_dev_ffn_ok) hybrid_gather(b, s);                    // R102: only the misses are uploaded
    launch_moe_setup(g_logits, g_assign, g_d_slot[(size_t)b.il], g_d_as_a, g_d_as_b, g_d_wo, NEXP,
                     KTOP, s);
    if (g_sort_dbg) {                                        // R124 probe: sort by slot, wrong output
        k_sort_dbg<<<1, 256, 0, s>>>(g_d_as_a, KTOP * g_nb);
        k_sort_dbg<<<1, 256, 0, s>>>(g_d_as_b, KTOP * g_nb);
    }
    moe_union(b.ex_gate.type, arena_g[(size_t)b.il].w, g_aq, g_ad, g_egate, g_d_as_a, FF,
              NEMBD / QK8_0, KTOP, s, g_ks, b.ex_gate.name.c_str());
    moe_union(b.ex_up.type, arena_u[(size_t)b.il].w, g_aq, g_ad, g_eup, g_d_as_a, FF,
              NEMBD / QK8_0, KTOP, s, g_ks, b.ex_up.name.c_str());
    k_moe_swiglu<<<(KTOP * FF + 255) / 256, 256, 0, s>>>(g_egate, g_eup, g_sw8, KTOP * FF);
    launch_quant_q8(g_sw8, g_daq, g_dad, DN, KTOP, s);
    moe_union(b.ex_down.type, arena_d[(size_t)b.il].w, g_daq, g_dad, g_edown, g_d_as_b, NEMBD, DN,
              KTOP, s, g_ks, b.ex_down.name.c_str());
    // the assignments are in rank order and every expert is resident, so the rows are already the
    // reference's summation order: no permute pass, which the host path needs only because it
    // splits its launches into [resident..., missed...].
    // the combine's assign is the *gate|up* one: it selects each token's contributions by `sel.y`, and
    // the down assignments carry the rank there (that is what the union reads its activation row with)
    launch_moe_combine(g_edown, g_d_wo, g_d_as_a, g_moe, KTOP, NEMBD, 1, s);
    ph_end(3);

}

static std::vector<float> ffn_half(Block & b, const std::vector<float> & cur, int * topk_out,
                                   hipStream_t s) {
    const bool dev_chain = g_dev_chain;
    ph_begin(2);
    if (!g_dev_res) upv(cur.data(), g_cur, sizeof(float) * cur.size());
    launch_hc_norm(g_cur, b.hc_ffn_norm, g_xn, NEMBD, s, EPS);
    pack_dev(g_xn, DIM, 0, s);                       // the mixer's down projection reads all 8192
    gemv_dev(b.hc_ffn_down, g_aq, g_ad, g_raw, s);          // 260 rows
    if (g_device_mixer) {
        // R88: the tail is six lines of host math, but it is behind a sync and two copies and the block
        // does it twice.  On the device the mixer is five launches with no round trip.
        launch_hc_tail(g_raw, g_loh, g_inj, 256, NHC, s);
    } else {
        HIPCHK(hipStreamSynchronize(s));
        const auto rawh = down(g_raw, 260);
        std::vector<float> lo, inj;
        hc_tail(rawh, lo, inj);
        upv(inj.data(), g_inj, sizeof(float) * inj.size());
        upv(lo.data(), g_loh, sizeof(float) * lo.size());
    }
    pack_dev(g_loh, 256, 0, s);
    gemv_dev(b.hc_ffn_up, g_aq, g_ad, g_gate, s);
    launch_hc_pre(g_xn, g_gate, g_mixed, NEMBD, s);
    // The router: 256 logits on the device, the ballot top-k on the device (R39).
    //
    // `--router-f32` runs it the way llama.cpp does for an F32 weight -- F32 weights, unquantised
    // activation -- and measures +18% on the router's own logits, +6% on the worst logit of the whole
    // model and 0.2% on the KL (R81).  It is *off by default* because the harness's router is Q8: two
    // implementations of one arithmetic is the rule here (R32), and a runner that quietly computes a
    // different router would make the two numbers incomparable for a gain the chain cannot see.  Move
    // both or neither.
    ph_end(2);
    ph_begin(5);
    pack_dev(g_mixed, NEMBD, 0, s);                          // one pack, four projections below
    if (b.router_f32 && g_router_f32)
        launch_gemv_f32(b.router_f32, g_mixed, g_logits, b.router_rows, NEMBD, s);   // no round trip
    else
        gemv_dev(b.router, g_aq, g_ad, g_logits, s);
    launch_router_topk(g_logits, g_assign, g_rweight, NEXP, KTOP, 1, s);
    if (!g_dev_ffn_ok) HIPCHK(hipStreamSynchronize(s));       // the host reads the picks below
    ph_end(5);
    ph_begin(3);
    const int DN = FF / QK8_0;
    // R86: the device chain.  Everything the three unions and the combine need is written on the device
    // by `launch_moe_setup`, from the router's own logits and picks -- so there is **no sync** in this
    // path at all: the first host round trip after it is the shared expert's, below.
    if (dev_chain) {
        ffn_moe_device(b, s);
        ph_end(3);
    }
    std::vector<int> who;                          // the picks, host path only (the trace prints them)
    if (!dev_chain) {
        std::vector<int2> as((size_t)KTOP);
        HIPCHK(hipMemcpy(as.data(), g_assign, sizeof(int2) * KTOP, hipMemcpyDeviceToHost));
        who.resize((size_t)KTOP);
        for (int r = 0; r < KTOP; ++r) who[(size_t)r] = as[(size_t)r].x;
        // `--order-reverse`: the same eight experts and the same weights, in the opposite summation order.
        // Nothing mathematical changes, so any movement in the logits is fp rounding -- this is the probe
        // that separates "the arena's bookkeeping is wrong" from "an fp32 sum of eight terms is
        // order-dependent", and the answer is that it is the latter (R80).
        if (g_reverse_order) std::reverse(who.begin(), who.end());
        if (topk_out) std::copy(who.begin(), who.end(), topk_out);
        if (trace_block >= 0) trace_cmp("ffn_moe_logits-0", down(g_logits, NEXP), trace_token);
        const auto lg = down(g_logits, NEXP);
        double mx = lg[0];
        for (float v : lg) mx = std::max(mx, (double)v);
        std::vector<double> p((size_t)NEXP);
        double sum = 0.0;
        for (int i = 0; i < NEXP; ++i) { p[(size_t)i] = exp((double)lg[(size_t)i] - mx); sum += p[(size_t)i]; }
        if (g_margins) {
            std::vector<float> lg_s = lg;
            std::partial_sort(lg_s.begin(), lg_s.begin() + KTOP + 1, lg_s.end(), std::greater<float>());
            const double gap = (double)lg_s[(size_t)(KTOP - 1)] - (double)lg_s[(size_t)KTOP];
            ++g_margin_n;
            g_m_1e0 += gap < 1.0;
            g_m_1e1 += gap < 1e-1;
            g_m_1e2 += gap < 1e-2;
            g_m_1e3 += gap < 1e-3;
            g_margin_min = std::min(g_margin_min, gap);
        }
        double s8 = 0.0;
        for (int r = 0; r < KTOP; ++r) s8 += p[(size_t)who[(size_t)r]] / sum;
        std::vector<float> w8((size_t)KTOP);
        for (int r = 0; r < KTOP; ++r)
            w8[(size_t)r] = (float)((p[(size_t)who[(size_t)r]] / sum) / s8);
        // the routed experts, split by residency: the arena serves what it holds and the misses are
        // gathered.  Both launches write their outputs in the order [resident..., missed...], which is the
        // order the swiglu, the down projection's `sel.y` and the combine weights below all use.
        if (g_dump_routing)
            for (int r = 0; r < KTOP; ++r) ++g_hits[(size_t)b.il * NEXP + (size_t)who[(size_t)r]];
        const int64_t order_key = (int64_t)b.il;
        (void)order_key;
        std::vector<int> res_r, mis_r;
        for (int r = 0; r < KTOP; ++r) {
            const bool in = arena_g[(size_t)b.il].ok() && arena_g[(size_t)b.il].slot[(size_t)who[(size_t)r]] >= 0;
            (in ? res_r : mis_r).push_back(r);
        }
        const int nres_r = (int)res_r.size(), nmis_r = (int)mis_r.size();
        // the assignment arrays: (arena slot, activation slot) and (staging slot, activation slot)
        std::vector<int2> as_g_re((size_t)std::max(1, nres_r)), as_g_mi((size_t)std::max(1, nmis_r));
        std::vector<int2> as_d_re((size_t)std::max(1, nres_r)), as_d_mi((size_t)std::max(1, nmis_r));
        for (int i = 0; i < nres_r; ++i) {
            const int sl = arena_g[(size_t)b.il].slot[(size_t)who[(size_t)res_r[(size_t)i]]];
            as_g_re[(size_t)i] = make_int2(sl, 0);
            as_d_re[(size_t)i] = make_int2(arena_d[(size_t)b.il].slot[(size_t)who[(size_t)res_r[(size_t)i]]], i);
        }
        for (int i = 0; i < nmis_r; ++i) {
            as_g_mi[(size_t)i] = make_int2(i, 0);
            as_d_mi[(size_t)i] = make_int2(i, nres_r + i);
        }
        int2 * dg = g_d_as_g;                            // the combine's: every assignment, one token
        if (nres_r) {
            upv(as_g_re.data(), g_d_as_a, sizeof(int2) * (size_t)nres_r);
            upv(as_d_re.data(), g_d_as_b, sizeof(int2) * (size_t)nres_r);
            moe_union(b.ex_gate.type, arena_g[(size_t)b.il].w, g_aq, g_ad, g_egate, g_d_as_a, FF,
                      NEMBD / QK8_0, nres_r, s, g_ks, b.ex_gate.name.c_str());
            moe_union(b.ex_up.type, arena_u[(size_t)b.il].w, g_aq, g_ad, g_eup, g_d_as_a, FF,
                      NEMBD / QK8_0, nres_r, s, g_ks, b.ex_up.name.c_str());
        }
        if (nmis_r) {
            std::vector<int> who_m;
            for (int r : mis_r) who_m.push_back(who[(size_t)r]);
            gather(b.ex_gate, who_m, g_stage_g);
            gather(b.ex_up, who_m, g_stage_u);
            upv(as_g_mi.data(), g_d_as_a, sizeof(int2) * (size_t)nmis_r);
            moe_union(b.ex_gate.type, g_stage_g, g_aq, g_ad, g_egate + (size_t)nres_r * FF, g_d_as_a, FF,
                      NEMBD / QK8_0, nmis_r, s, g_ks, b.ex_gate.name.c_str());
            moe_union(b.ex_up.type, g_stage_u, g_aq, g_ad, g_eup + (size_t)nres_r * FF, g_d_as_a, FF,
                      NEMBD / QK8_0, nmis_r, s, g_ks, b.ex_up.name.c_str());
        }
        // The host only needs the gate|up rows for the host swiglu, a trace dump, or the swiglu check.  The
        // device arm reads them on the device, so fetching them there is two 16 KB round trips for nothing
        // (R85: 1.5 ms of sync + 1.4 ms of copy a token).
        const bool want_host_rows = !g_device_swiglu || trace_block >= 0 || g_check_swiglu;
        if (want_host_rows) HIPCHK(hipStreamSynchronize(s));
        const std::vector<float> gh = want_host_rows ? down(g_egate, (size_t)KTOP * FF) : std::vector<float>();
        const std::vector<float> uh = want_host_rows ? down(g_eup, (size_t)KTOP * FF) : std::vector<float>();
        if (trace_block >= 0) {
            trace_cmp("ffn_moe_gate-0", gh, trace_token);
            trace_cmp("ffn_moe_up-0", uh, trace_token);
            trace_cmp("ffn_moe_weights-0", w8, trace_token);
        }
        // the eight slots' swiglu and their Q8 rows, on the device: one kernel and one quantise launch
        // replace 4 copies, 4096 host `expf` and 8 host packs (R82)
        if (!g_device_swiglu) {
            // The host path is the default because it is the harness's arithmetic (R32) and because it is
            // the one that reproduces rung 34's KL -- see R83: the device path below is faster, is the same
            // formula, and differs in **one Q8 byte out of 1,802,240**, which moves the ten-token KL from
            // 9.127e-03 to 1.387e-02.  One byte is not a rounding detail at this precision; it is a pick.
            std::vector<int8_t> dq((size_t)KTOP * DN * QK8_0);
            std::vector<__half> dqd((size_t)KTOP * DN);
            for (int a = 0; a < KTOP; ++a) {
                std::vector<float> sw((size_t)FF);
                for (int i = 0; i < FF; ++i) {
                    const float g = gh[(size_t)a * FF + i];
                    sw[(size_t)i] = (g / (1.f + expf(-g))) * uh[(size_t)a * FF + i];
                }
                pack_q8_soa_row(sw.data(), &dq[(size_t)a * DN * QK8_0], &dqd[(size_t)a * DN], FF);
            }
            upv(dq.data(), g_daq, dq.size());
            upv(dqd.data(), g_dad, sizeof(__half) * dqd.size());
        } else {
            k_moe_swiglu<<<(KTOP * FF + 255) / 256, 256, 0, s>>>(g_egate, g_eup, g_sw8, KTOP * FF);
            launch_quant_q8(g_sw8, g_daq, g_dad, DN, KTOP, s);
        }
        if (g_check_swiglu) {
            // The device path's bytes against the host path's, over *every* block and token.  The two
            // `expf`s are not the same function to the last bit (worst |d| 3e-08 of 5.7), so a value sitting
            // on a Q8 rounding boundary can land either side of it.  One block agreeing says nothing: 0/4096
            // there, while 40 blocks x 11 tokens is where the pick that moves the KL lives (R83).
            HIPCHK(hipStreamSynchronize(s));
            const auto dqd_d = down_bytes(g_dad, sizeof(__half) * (size_t)KTOP * DN);
            const auto dq_d = down_bytes(g_daq, (size_t)KTOP * DN * QK8_0);
            const auto hsw = swiglu_ref(gh, uh);
            std::vector<int8_t> hq((size_t)KTOP * DN * QK8_0);
            std::vector<__half> hd((size_t)KTOP * DN);
            for (int a = 0; a < KTOP; ++a)
                pack_q8_soa_row(hsw.data() + (size_t)a * FF, &hq[(size_t)a * DN * QK8_0],
                                &hd[(size_t)a * DN], FF);
            long qdiff = 0, ddiff = 0;
            for (size_t i2 = 0; i2 < hq.size(); ++i2) qdiff += (int8_t)dq_d[i2] != hq[i2];
            for (size_t i2 = 0; i2 < hd.size(); ++i2)
                ddiff += memcmp(&dqd_d[2 * i2], &hd[i2], sizeof(__half)) != 0;
            g_sw_q += qdiff; g_sw_d += ddiff; g_sw_nq += (long)hq.size(); g_sw_nd += (long)hd.size();
            ++g_sw_blocks;
        }
        if (nres_r) {
            upv(as_d_re.data(), g_d_as_b, sizeof(int2) * (size_t)nres_r);
            moe_union(b.ex_down.type, arena_d[(size_t)b.il].w, g_daq, g_dad, g_edown, g_d_as_b, NEMBD, DN,
                      nres_r, s, g_ks, b.ex_down.name.c_str());
        }
        if (nmis_r) {
            std::vector<int> who_m;
            for (int r : mis_r) who_m.push_back(who[(size_t)r]);
            gather(b.ex_down, who_m, g_stage_d);
            upv(as_d_mi.data(), g_d_as_b, sizeof(int2) * (size_t)nmis_r);
            moe_union(b.ex_down.type, g_stage_d, g_daq, g_dad, g_edown + (size_t)nres_r * NEMBD, g_d_as_b,
                      NEMBD, DN, nmis_r, s, g_ks, b.ex_down.name.c_str());
        }
        // The combine, in the **router's own rank order** (descending probability), which is the order the
        // reference sums in -- llama.cpp's `ffn_moe_argsort-0` golden is exactly that ranking, so matching
        // it is what keeps this engine's arithmetic the reference's.  The two launches wrote
        // [resident..., missed...], so the rows are permuted back here; without that the order (and the
        // logits) would depend on what the arena happens to hold -- measured, see R80: the same eight
        // experts in three different orders report KL 7.45e-03, 9.13e-03 and 1.22e-02.
        std::vector<int> slot_of((size_t)KTOP);        // rank -> the assignment slot that carries it
        for (int i = 0; i < nres_r; ++i) slot_of[(size_t)res_r[(size_t)i]] = i;
        for (int i = 0; i < nmis_r; ++i) slot_of[(size_t)mis_r[(size_t)i]] = nres_r + i;
        std::vector<int> perm((size_t)KTOP);           // rank i comes from slot slot_of[i]
        for (int i = 0; i < KTOP; ++i) perm[(size_t)i] = slot_of[(size_t)i];
        permute_rows(g_edown, g_edown_sorted, perm, KTOP, NEMBD, s);
        float * dwo = g_d_wo;
        upv(w8.data(), dwo, sizeof(float) * KTOP);     // w8 is already in rank order
        launch_moe_combine(g_edown_sorted, dwo, dg, g_moe, KTOP, NEMBD, 1, s);
        ph_end(3);
    }
    ph_begin(6);
    // R87: with the routed half on the device, the shared expert's host side is the last thing standing
    // between the block and one sync -- three projections, a swiglu, a pack, a gemv and the add, all of
    // which are device work.  `sig` is the only scalar and the add kernel computes it.
    if (g_dev_sh) {
        gemv_dev(b.sh_gate, g_aq, g_ad, g_sh3, s);
        gemv_dev(b.sh_up, g_aq, g_ad, g_sh3 + FF, s);
        gemv_dev(b.sh_coef, g_aq, g_ad, g_sh3 + 2 * FF, s);
        k_moe_swiglu<<<(FF + 255) / 256, 256, 0, s>>>(g_sh3, g_sh3 + FF, g_sw8, FF);
        pack_dev(g_sw8, FF, 0, s);
        gemv_dev(b.sh_down, g_aq, g_ad, g_she, s);
        launch_ffn_shared(g_moe, g_she, g_sh3 + 2 * FF, g_ffn, NEMBD, s);
    }
    if (!g_dev_sh) {
        // the shared expert, on the same packed `mixed` (the pack above is still the one in g_aq: nothing
        // between there and here writes it)
        // the three projections land in one buffer and come back in one copy: three blocking 512-float
        // device-to-host copies were 3 x 21 us of pure set-up for 6 kB (R82)
        gemv_dev(b.sh_gate, g_aq, g_ad, g_sh3, s);
        gemv_dev(b.sh_up, g_aq, g_ad, g_sh3 + FF, s);
        gemv_dev(b.sh_coef, g_aq, g_ad, g_sh3 + 2 * FF, s);
        HIPCHK(hipStreamSynchronize(s));
        const auto sh3 = down(g_sh3, 2 * FF + 1);
        const std::vector<float> sgh(sh3.begin(), sh3.begin() + FF);
        const std::vector<float> suh(sh3.begin() + FF, sh3.begin() + 2 * FF);
        const float sgv = sh3[2 * FF];
        std::vector<float> sw((size_t)FF);
        for (int i = 0; i < FF; ++i)
            sw[(size_t)i] = (sgh[(size_t)i] / (1.f + expf(-sgh[(size_t)i]))) * suh[(size_t)i];
        upv(sw.data(), g_sw, sizeof(float) * sw.size());
        pack_dev(g_sw, FF, 0, s);
        gemv_dev(b.sh_down, g_aq, g_ad, g_she, s);
        HIPCHK(hipStreamSynchronize(s));
        const float sig = 1.f / (1.f + expf(-sgv));
        const auto moeh = down(g_moe, NEMBD), sheh = down(g_she, NEMBD);
        if (trace_block >= 0) trace_cmp("ffn_moe_down-0", down(g_edown, (size_t)KTOP * NEMBD), trace_token);
        std::vector<float> ffn((size_t)NEMBD);
        for (int i = 0; i < NEMBD; ++i) ffn[(size_t)i] = moeh[(size_t)i] + sheh[(size_t)i] * sig;
        upv(ffn.data(), g_ffn, sizeof(float) * ffn.size());
        if (trace_block >= 0) {
            trace_cmp("ffn_shexp-0", sheh, trace_token);
            trace_cmp("ffn_moe_out-0", moeh, trace_token);
            trace_cmp("ffn_swiglu-0", sw, trace_token);
            trace_cmp("ffn_out-0", ffn, trace_token);
            printf("      topk: ours");
            for (int r = 0; r < KTOP; ++r) printf(" %d", who[(size_t)r]);
            printf("\n");
        }
        // the second combine: the residual this block hands on
    }
    launch_hc_post(g_ffn, g_cur, g_inj, g_xout, NEMBD, s);
    ph_end(6);
    if (g_dev_res) {
        // the next block reads `g_x`, so that is where the handoff goes (the 40-block chain is then one
        // stream with no sync between blocks)
        HIPCHK(hipMemcpyAsync(g_x, g_xout, sizeof(float) * DIM, hipMemcpyDeviceToDevice, s));
        g_dev_x_valid = true;
        return std::vector<float>();
    }
    HIPCHK(hipStreamSynchronize(s));
    return down(g_xout, DIM);
}

// R113: the routed experts for the whole chunk.  The single-token chain issues eight launches a token
// (setup, two unions, swiglu, pack, union, combine) and every one of them reads a *full expert* per token;
// with the assignments stacked, one launch serves `g_nb` tokens, so an expert's weights are read once for
// every token of the chunk that picked it -- R106-C measured the union going from 213 GB/s at nassign 8 to
// 356 at 32.  The order is unchanged: assignments are rank-major within a token (`as_g.y` is the token,
// which is its row in the stacked activation; `as_d.y` is the assignment index, which is its row in the
// stacked swiglu) and the combine sums them in that order, so it is the same arithmetic with fewer launches
// reading it.  Requires every expert resident (`g_dev_ffn_ok`): the hybrid case gathers per token and keeps
// its chain.
static void ffn_moe_chunk(Block & b, hipStream_t s) {
    const int DN = FF / QK8_0, n = g_nb, A = n * KTOP;
    launch_moe_setup(bs[0].logits, bs[0].assign, g_d_slot[(size_t)b.il], bs[0].d_as_a, bs[0].d_as_b,
                     bs[0].d_wo, NEXP, KTOP, s, n);
    const int * order = nullptr, * off = nullptr, * ngroups = nullptr;
    const int2 * gdesc = nullptr;
    if (g_moe_group && g_dev_ffn_ok && n >= 2) {
        const int G = gfx906_qwen4::moe_group_g;
        launch_moe_group(bs[0].d_as_a, g_moe_order, g_moe_off, g_moe_gdesc, g_moe_ng, A, NEXP, G, s);
        const int nact = A < NEXP ? A : NEXP;
        gfx906_qwen4::moe_group_ng_max = (A + (G - 1) * nact) / G;
        order = g_moe_order; off = g_moe_off; gdesc = g_moe_gdesc; ngroups = g_moe_ng;
    }
    moe_union(b.ex_gate.type, arena_g[(size_t)b.il].w, bs[0].aq, bs[0].ad, bs[0].egate, bs[0].d_as_a,
              FF, NEMBD / QK8_0, A, s, g_ks, b.ex_gate.name.c_str(), order, off, gdesc, ngroups);
    moe_union(b.ex_up.type, arena_u[(size_t)b.il].w, bs[0].aq, bs[0].ad, bs[0].eup, bs[0].d_as_a,
              FF, NEMBD / QK8_0, A, s, g_ks, b.ex_up.name.c_str(), order, off, gdesc, ngroups);
    k_moe_swiglu<<<(A * FF + 255) / 256, 256, 0, s>>>(bs[0].egate, bs[0].eup, bs[0].sw8, A * FF);
    launch_quant_q8(bs[0].sw8, bs[0].daq, bs[0].dad, DN, A, s);
    moe_union(b.ex_down.type, arena_d[(size_t)b.il].w, bs[0].daq, bs[0].dad, bs[0].edown, bs[0].d_as_b,
              NEMBD, DN, A, s, g_ks, b.ex_down.name.c_str(), order, off, gdesc, ngroups);
    launch_moe_combine(bs[0].edown, bs[0].d_wo, bs[0].d_as_a, bs[0].moe, A, NEMBD, n, s);
}

// R111: the FFN half, batched over the pass's tokens.  Ten of its launches share one weight read across
// the slots -- the FFN mixer's down and up, the router, the shared expert's three projections and its down
// -- and three of its packs read the stack instead of a token.  The routed experts cannot be shared (every
// token picks its own eight), so `ffn_moe_device` still runs per token: that is the whole of
// `--device-ffn`'s chain, unchanged, and the same arithmetic, since a batched GEMV reproduces the
// single-row one bit for bit (R109).
static void ffn_half_b(Block & b, hipStream_t s) {
    launch_hc_norm(bs[0].cur, b.hc_ffn_norm, bs[0].xn, NEMBD, s, EPS, g_nb);
    launch_quant_q8(bs[0].xn, bs[0].aq, bs[0].ad, DIM / QK8_0, g_nb, s);
    gemv_b(b.hc_ffn_down, bs[0].aq, bs[0].ad, bs[0].raw, s);     // 260 rows: the mixers' rows
    launch_hc_tail(bs[0].raw, bs[0].loh, bs[0].inj, 256, NHC, s, g_nb);
    launch_quant_q8(bs[0].loh, bs[0].aq, bs[0].ad, 256 / QK8_0, g_nb, s);
    gemv_b(b.hc_ffn_up, bs[0].aq, bs[0].ad, bs[0].gate, s);      // 8192 rows
    launch_hc_pre(bs[0].xn, bs[0].gate, bs[0].mixed, NEMBD, s, 0.25f, g_nb);
    launch_quant_q8(bs[0].mixed, bs[0].aq, bs[0].ad, NEMBD / QK8_0, g_nb, s);
    {
        const DT * wj[4] = {&b.router, &b.sh_gate, &b.sh_up, &b.sh_coef};
        float * oj[4] = {bs[0].logits, bs[0].shg, bs[0].shu, bs[0].shc};
        gemv_multi<4>(wj, bs[0].aq, bs[0].ad, oj, s);              // R114
    }
    // the shared expert: three projections off the one packed `mixed`, one swiglu over the stack, one
    // pack, one down.  Separate outputs a token, not `ffn_half`'s gate|up|coef block, and its own packed
    // buffer, because a batched GEMV strides its rows by the tensor's row count and the pack that feeds
    // the shared expert's down projection must not land on the `mixed` the unions read.
    k_moe_swiglu<<<(g_nb * FF + 255) / 256, 256, 0, s>>>(bs[0].shg, bs[0].shu, bs[0].shs, g_nb * FF);
    launch_quant_q8(bs[0].shs, bs[0].shq, bs[0].shd, FF / QK8_0, g_nb, s);
    gemv_b(b.sh_down, bs[0].shq, bs[0].shd, bs[0].she, s);
    launch_router_topk(bs[0].logits, bs[0].assign, bs[0].rweight, NEXP, KTOP, g_nb, s);
    if (g_dev_ffn_ok) {                               // R113: the whole chunk's experts in one group
        ffn_moe_chunk(b, s);
        launch_ffn_shared(bs[0].moe, bs[0].she, bs[0].shc, bs[0].ffn, NEMBD, s, g_nb);
        launch_hc_post(bs[0].ffn, bs[0].cur, bs[0].inj, bs[0].xout, NEMBD, s, g_nb);
        // R119: the handoff is one contiguous copy, not one a token.  `x` and `xout` are stacks of `g_nb`
        // slices with the same stride, and nothing runs between the tokens here, so a single copy of the
        // whole range is the same bytes in the same order -- and 8 copies of 8 KB are 8 launches at the
        // 3.7 us floor (44 a token across the blocks, 0.17 ms).
        HIPCHK(hipMemcpyAsync(bs[0].x, bs[0].xout, sizeof(float) * (size_t)g_nb * DIM,
                              hipMemcpyDeviceToDevice, s));
        for (int t = 0; t < g_nb; ++t) bs[(size_t)t].x_valid = true;
        g_dev_x_valid = true;
        return;
    }
    for (int t = 0; t < g_nb; ++t) {
        bind_slot(t);
        // R111's layout trap: a stack pack writes its rows at `t*nblk*32` bytes, *not* at `t*(slice)`.
        // `aq` is DIM bytes a token (the longest row it ever holds) while a packed `mixed` row is NEMBD
        // bytes, so token 1's row lands inside token 0's slice.  The chain reads `g_aq`/`g_ad`, so those
        // are pointed at the row the pack actually wrote -- token 0 agrees either way, which is how this
        // hid: every batch arm's first token was right and its second was not.
        g_aq = bs[0].aq + (size_t)t * (size_t)(NEMBD / QK8_0) * QK8_0;
        g_ad = bs[0].ad + (size_t)t * (size_t)(NEMBD / QK8_0);
        // the ballot top-k is per token and per block (it reads that token's 256 logits), and the chain
        // below consumes `g_assign`/`g_rweight` -- leaving it out is silent, because the buffers still hold
        // the *previous* token's picks.
        launch_router_topk(g_logits, g_assign, g_rweight, NEXP, KTOP, 1, s);
        if (!g_dev_ffn_ok) HIPCHK(hipStreamSynchronize(s));      // the host reads the picks below
        ffn_moe_device(b, s);                                    // per token: its own eight experts
        launch_ffn_shared(g_moe, g_she, bs[(size_t)t].shc, g_ffn, NEMBD, s);
    }
    launch_hc_post(bs[0].ffn, bs[0].cur, bs[0].inj, bs[0].xout, NEMBD, s, g_nb);
    // the handoff is per slot: `bs[t].x` is the next block's residual for token t (a single copy to a bound
    // `g_x` would leave every earlier token carrying the previous block's residual).  R119: the slices are
    // contiguous, so it is one copy of the whole stack.
    HIPCHK(hipMemcpyAsync(bs[0].x, bs[0].xout, sizeof(float) * (size_t)g_nb * DIM,
                          hipMemcpyDeviceToDevice, s));
    for (int t = 0; t < g_nb; ++t) bs[(size_t)t].x_valid = true;
    g_dev_x_valid = true;
}

// ---------------------------------------------------------------- the recurrent block (30 of 40)

static std::vector<float> gdn_block(Block & b, State & S, const std::vector<float> & xin, int t,
                                    hipStream_t s) {
    if (!(g_dev_res && g_dev_x_valid)) upv(xin.data(), g_x, sizeof(float) * xin.size());
    launch_hc_norm(g_x, b.hc_attn_norm, g_xn, NEMBD, s, EPS);
    pack_dev(g_xn, DIM, 0, s);                       // the mixer's down projection reads all 8192
    trace_cmp_dev("hc_norm-0", g_xn, DIM, trace_token, s);
    gemv_dev(b.hc_attn_down, g_aq, g_ad, g_raw, s);
    if (g_device_mixer) {
        // R88: the tail is six lines of host math, but it is behind a sync and two copies and the block
        // does it twice.  On the device the mixer is five launches with no round trip.
        launch_hc_tail(g_raw, g_loh, g_inj, 256, NHC, s);
    } else {
        HIPCHK(hipStreamSynchronize(s));
        const auto rawh = down(g_raw, 260);
        std::vector<float> lo, inj;
        hc_tail(rawh, lo, inj);
        upv(inj.data(), g_inj, sizeof(float) * inj.size());
        upv(lo.data(), g_loh, sizeof(float) * lo.size());
    }
    pack_dev(g_loh, 256, 0, s);
    gemv_dev(b.hc_attn_up, g_aq, g_ad, g_gate, s);
    launch_hc_pre(g_xn, g_gate, g_mixed, NEMBD, s);
    pack_dev(g_mixed, NEMBD, 0, s);                  // one pack, the two projections below
    trace_cmp_dev("hc_mixed-0", g_mixed, NEMBD, trace_token, s);
    gemv_dev(b.qkvz, g_aq, g_ad, g_qkvz, s);
    gemv_dev(b.beta_alpha, g_aq, g_ad, g_ba, s);
    // R104: the sync was unconditional and only the trace reads these rows on the host -- 30 blocks a token
    // paid ~10 us each for a comparison that is not compiled out of the path.
    if (trace_block >= 0) {
        HIPCHK(hipStreamSynchronize(s));
        trace_cmp("linear_attn_qkvz-0", down(g_qkvz, D.qkvz_rows()), trace_block);
    }
    launch_gdn_conv(S.cst[S.cur], S.cst[1 - S.cur], b.conv1d, g_qkvz, g_qkv, D.conv_channels(), D.conv_k, s);
    launch_gdn_qk_norm(g_qkv, D.n_k_heads, s);
    launch_gdn_gate_beta(g_gs, g_bs, b.ssm_a, b.ssm_dt, g_ba + D.n_v_heads, g_ba, D.n_v_heads, s);
    launch_gdn_step(S.ssm, g_qkv, g_qkv + D.key_dim(), g_qkv + 2 * D.key_dim(), g_gs, g_bs, g_o,
                    D.n_v_heads, D.n_k_heads, s);
    launch_gdn_norm_gate(g_o, g_qkvz + D.z_offset(), b.ssm_norm, g_fin, D.n_v_heads, s);
    pack_dev(g_fin, D.inner, 0, s);
    trace_cmp_dev("final_output-0", g_fin, D.inner, trace_token, s);
    gemv_dev(b.ssm_out, g_aq, g_ad, g_attn, s);
    trace_cmp_dev("linear_attn_out-0", g_attn, NEMBD, trace_token, s);
    launch_hc_post(g_attn, g_x, g_inj, g_cur, NEMBD, s);
    if (!g_dev_res) HIPCHK(hipStreamSynchronize(s));
    S.cur = 1 - S.cur;
    // in the device arm `g_cur` is where the next step reads it, so the host vector is only materialised
    // when something on the host wants it (trace, which disables this path anyway)
    const auto cur = g_dev_res ? std::vector<float>() : down(g_cur, DIM);
    if (trace_block >= 0) trace_cmp("hc_combine-0", cur, trace_token);
    return ffn_half(b, cur, nullptr, s);
}

// ---------------------------------------------------------------- the attention block (10 of 40)

static std::vector<float> attn_block(Block & b, State & S, const std::vector<float> & xin, int t,
                                     hipStream_t s, int * topk_out) {
    if (!(g_dev_res && g_dev_x_valid)) upv(xin.data(), g_x, sizeof(float) * xin.size());
    launch_hc_norm(g_x, b.hc_attn_norm, g_xn, NEMBD, s, EPS);
    pack_dev(g_xn, DIM, 0, s);
    gemv_dev(b.hc_attn_down, g_aq, g_ad, g_raw, s);
    if (g_device_mixer) {
        // R88: the tail is six lines of host math, but it is behind a sync and two copies and the block
        // does it twice.  On the device the mixer is five launches with no round trip.
        launch_hc_tail(g_raw, g_loh, g_inj, 256, NHC, s);
    } else {
        HIPCHK(hipStreamSynchronize(s));
        const auto rawh = down(g_raw, 260);
        std::vector<float> lo, inj;
        hc_tail(rawh, lo, inj);
        upv(inj.data(), g_inj, sizeof(float) * inj.size());
        upv(lo.data(), g_loh, sizeof(float) * lo.size());
    }
    pack_dev(g_loh, 256, 0, s);
    gemv_dev(b.hc_attn_up, g_aq, g_ad, g_gate, s);
    launch_hc_pre(g_xn, g_gate, g_mixed, NEMBD, s);
    pack_dev(g_mixed, NEMBD, 0, s);
    gemv_dev(b.wq, g_aq, g_ad, g_qg, s);            // 2 x G4: q and its gate, interleaved per head
    gemv_dev(b.wk, g_aq, g_ad, g_kf, s);
    gemv_dev(b.wv, g_aq, g_ad, g_vf, s);
    // R104: the split is a kernel, not a 64 KB round trip -- no sync, no copy, no host loop
    launch_qg_split(g_qg, g_qr, g_attn_gate, G4, QD, s);
    launch_head_rmsnorm(g_qr, b.q_norm, g_qnr, NQH, QD, 1, s);
    launch_rope_neox(g_qnr, NQH, QD, ROT, 1, t, ROPE_BASE, s);
    launch_head_rmsnorm(g_kf, b.k_norm, g_knr, NKVH, QD, 1, s);
    launch_rope_neox(g_knr, NKVH, QD, ROT, 1, t, ROPE_BASE, s);
    launch_hadamard64(g_knr, NKVH * QD, s);          // the cell's rotation (R75/R76)
    launch_hadamard64(g_vf, NKVH * QD, s);
    {   // the cell -- R104: one job by value, so no allocation, no upload and no sync around it
        kv_job job{g_knr, g_vf, S.kq, S.kd, S.vq, S.vd, t};
        launch_kv_write_job1(job, NKVH, QD, S.cap, s, 128);
    }
    {   // the query over the cells written so far.  R115: the kernel reads the cache with its own cell
        // stride (`S.cap`) instead of a compacted copy, so the four `hipMemcpy2DAsync` of the whole prefix
        // that used to be here -- O(pos) device traffic and four launches a token per attention layer -- are
        // gone.  The cells, their values and their order are the same, so this is bit-identical.
        // the query leaves in the same basis the cells hold.  R116: the rotation and the pack are on the
        // device now -- they were a D2H copy, a host double-precision butterfly, a host pack and two H2D
        // copies, all behind a `hipStreamSynchronize`, once per token per attention layer.  The kernel's
        // fp32 butterfly agrees with the host reference to 4.8e-07 (R76), so this arm is checked by KL.
        launch_hadamard64(g_qnr, G4, s);
        launch_quant_q8(g_qnr, g_aq2, g_ad2, G4 / QK8_0, 1, s);
        // the split count is chosen from the cells this query actually reads, not from the cache's
        // capacity: at ten cells the 4-way split reproduces the harness's KL to the digit (9.127e-03)
        // and 16 splits -- 16 partial sums, most of them nearly empty, each rounded into ps/pacc --
        // cost 20% of the whole model's KL (1.095e-02).  R79.
        const int nsplit = (t + 1) <= 64 ? 4 : 16;
        launch_attn_split4g_q8(g_aq2, g_ad2, S.kq, S.kd, S.vq, S.vd, g_pre, S.pm, S.ps, S.pacc,
                               NQH, NKVH, t + 1, QNB, nsplit, s, S.cap);
        launch_hadamard64(g_pre, G4, s);             // back out of the rotated basis
    }
    // R116: the output gate is the q GEMV's second half, on the device, so the whole attention block is
    // issued on the stream with no round trip and no sync (it had one sync and five copies a token).
    launch_attn_gate(g_pre, g_attn_gate, g_gated, G4, s);
    pack_dev(g_gated, G4, 0, s);
    gemv_dev(b.wo, g_aq, g_ad, g_attn, s);           // hc_post reads g_attn on the same stream: no sync
    launch_hc_post(g_attn, g_x, g_inj, g_cur, NEMBD, s);
    if (!g_dev_res) HIPCHK(hipStreamSynchronize(s));
    const auto cur = g_dev_res ? std::vector<float>() : down(g_cur, DIM);
    return ffn_half(b, cur, topk_out, s);
}

// (the LM head's weights are declared above, with the batch slices, so `slices_init` can size them)

// ---------------------------------------------------------------- R105: the batched block halves
//
// Each half is the single-token function cut at its dense projections: the prologue (norm, mixer tail,
// hc_pre) runs per token, the projection runs **once for all N tokens**, and the state kernels run per
// token again.  With N = 1 the launch sequence is the one the single-token path issues, in the same order,
// so this path is not a second arithmetic -- it is the same arithmetic with the GEMV's activation rows
// stacked.
static void batch_prolog(Block & b, int il, const float * norm, hipStream_t s) {
    for (int t = 0; t < g_nb; ++t) {                  // the uploads are host-side, so they stay a loop
        if (!(g_dev_res && bs[(size_t)t].x_valid)) {
            bind_slot(t);
            upv(xh_b[(size_t)t].data(), g_x, sizeof(float) * DIM);
        }
    }
    // R112: the hyper-connection family is one launch a chunk, `grid.y` the token.
    launch_hc_norm(bs[0].x, norm, bs[0].xn, NEMBD, s, EPS, g_nb);
    launch_quant_q8(bs[0].xn, bs[0].aq, bs[0].ad, DIM / QK8_0, g_nb, s);
    gemv_b(b.hc_attn_down, bs[0].aq, bs[0].ad, bs[0].raw, s);
    launch_hc_tail(bs[0].raw, bs[0].loh, bs[0].inj, 256, NHC, s, g_nb);
    launch_quant_q8(bs[0].loh, bs[0].aq, bs[0].ad, 256 / QK8_0, g_nb, s);
    gemv_b(b.hc_attn_up, bs[0].aq, bs[0].ad, bs[0].gate, s);      // 8192 rows: stride DIM
    launch_hc_pre(bs[0].xn, bs[0].gate, bs[0].mixed, NEMBD, s, 0.25f, g_nb);
    launch_quant_q8(bs[0].mixed, bs[0].aq, bs[0].ad, NEMBD / QK8_0, g_nb, s);
    (void)il;
}

// the GDN block, batched (30 of 40)
static void gdn_block_b(Block & b, int il, hipStream_t s) {
    ph_begin(0);
    batch_prolog(b, il, b.hc_attn_norm, s);
    {
        const DT * wj[2] = {&b.qkvz, &b.beta_alpha};
        float * oj[2] = {bs[0].qkvz, bs[0].ba};
        gemv_multi<2>(wj, bs[0].aq, bs[0].ad, oj, s);              // R114: one launch, two read streams
    }
    // R116: three of the five state kernels are per-token but *independent*, so they are one launch a
    // chunk with `grid.y` = the token (their rows are per-token slices of one allocation).  The conv and
    // the step stay per token: they carry the block's state, and in a prefill chunk every token updates
    // the *same* state, so their order is the recurrence.  gate/beta reads nothing the conv writes, so it
    // moves above the conv; the norm and the gated norm move between the two loops.
    launch_gdn_gate_beta(bs[0].gs, bs[0].bs, b.ssm_a, b.ssm_dt, bs[0].ba + D.n_v_heads, bs[0].ba,
                         D.n_v_heads, s, g_nb, 2 * D.n_v_heads);
    for (int t = 0; t < g_nb; ++t)
        if (t == 0 || !g_prefill) {
            bind_slot(t);
            trace_cmp_dev("linear_attn_qkvz-0", g_qkvz, D.qkvz_rows(), 0, s);
        }
    if (g_prefill) {
        // R118: a prefill chunk is one sequence, so every token advances the *same* conv ring and the order
        // is the recurrence -- the kernel walks the chunk with the ring in registers (one launch, not eight).
        State & S = slot_state(il, 0);
        launch_gdn_conv_nt(S.cst[S.cur], S.cst[1 - S.cur], b.conv1d, bs[0].qkvz, bs[0].qkv,
                           D.conv_channels(), D.conv_k, g_nb, D.qkvz_rows(), D.conv_channels(), s);
        S.cur = 1 - S.cur;
    } else {
        for (int t = 0; t < g_nb; ++t) {
            bind_slot(t);
            State & S = slot_state(il, t);
            launch_gdn_conv(S.cst[S.cur], S.cst[1 - S.cur], b.conv1d, g_qkvz, g_qkv, D.conv_channels(),
                            D.conv_k, s);
            S.cur = 1 - S.cur;
        }
    }
    launch_gdn_qk_norm(bs[0].qkv, D.n_k_heads, s, 1e-6f, g_nb, D.conv_channels());
    if (g_prefill) {
        // R118: one launch for the chunk's delta rule, the state row in registers across its tokens
        State & S = slot_state(il, 0);
        launch_gdn_step_nt(S.ssm, bs[0].qkv, bs[0].qkv + D.key_dim(), bs[0].qkv + 2 * D.key_dim(),
                           bs[0].gs, bs[0].bs, bs[0].o, D.n_v_heads, D.n_k_heads, g_nb,
                           D.conv_channels(), D.conv_channels(), D.n_v_heads, D.inner, 32, s);
    } else {
        for (int t = 0; t < g_nb; ++t) {
            bind_slot(t);
            State & S = slot_state(il, t);
            launch_gdn_step(S.ssm, g_qkv, g_qkv + D.key_dim(), g_qkv + 2 * D.key_dim(), g_gs, g_bs, g_o,
                            D.n_v_heads, D.n_k_heads, s);
        }
    }
    launch_gdn_norm_gate(bs[0].o, bs[0].qkvz + D.z_offset(), b.ssm_norm, bs[0].fin, D.n_v_heads, s,
                         1e-6f, g_nb, D.inner, D.qkvz_rows());
    trace_cmp_dev("final_output-0", bs[0].fin, D.inner, 0, s);
    launch_quant_q8(bs[0].fin, bs[0].aq, bs[0].ad, D.inner / QK8_0, g_nb, s);
    gemv_b(b.ssm_out, bs[0].aq, bs[0].ad, bs[0].attn, s);
    ph_end(0);
    launch_hc_post(bs[0].attn, bs[0].x, bs[0].inj, bs[0].cur, NEMBD, s, g_nb);
    // R111: the FFN half is batched when the device chain runs (its dense half shares one weight read);
    // otherwise it is `ffn_half` a token, exactly as before.
    if (g_dev_chain && !(b.router_f32 && g_router_f32)) {
        ffn_half_b(b, s);
    } else {
        for (int t = 0; t < g_nb; ++t) {
            bind_slot(t);
            ffn_half(b, std::vector<float>(), nullptr, s);
            bs[(size_t)t].x_valid = g_dev_x_valid;
        }
    }
}

// the attention block, batched (10 of 40): the projections are batched, the cell and the query stay per
// token -- they are state, and the state of token t is not token t' state
static void attn_block_b(Block & b, int il, int tpos, hipStream_t s) {
    ph_begin(1);
    batch_prolog(b, il, b.hc_attn_norm, s);
    {
        const DT * wj[3] = {&b.wq, &b.wk, &b.wv};
        float * oj[3] = {bs[0].qg, bs[0].kf, bs[0].vf};
        gemv_multi<3>(wj, bs[0].aq, bs[0].ad, oj, s);              // R114
    }
    // R118: everything in the attention block that does not read the previous token's cell is one launch
    // for the chunk now.  The per-token loop below held eleven launches a token that were `grid.y`-shaped
    // all along: the q/gate de-interleave, two norms, two ropes, four Hadamards, the q8 pack and the cell
    // write.  What stays per token is the *attention* itself (token t reads a prefix of length pos+1) and
    // the output gate, which needs that token's `pre`.
    const int pstep = g_prefill ? 1 : 0;
    launch_qg_split(bs[0].qg, bs[0].qr, bs[0].attn_gate, G4, QD, s, g_nb, G4, G4);
    launch_head_rmsnorm(bs[0].qr, b.q_norm, bs[0].qnr, NQH, QD, g_nb, s);
    launch_rope_neox(bs[0].qnr, NQH, QD, ROT, g_nb, tpos, ROPE_BASE, s, pstep);
    launch_head_rmsnorm(bs[0].kf, b.k_norm, bs[0].knr, NKVH, QD, g_nb, s);
    launch_rope_neox(bs[0].knr, NKVH, QD, ROT, g_nb, tpos, ROPE_BASE, s, pstep);
    launch_hadamard64(bs[0].knr, g_nb * NKVH * QD, s);      // the stacks are contiguous, so 8 tokens is
    launch_hadamard64(bs[0].vf, g_nb * NKVH * QD, s);       // one call over 8x the values
    launch_hadamard64(bs[0].qnr, g_nb * G4, s);
    launch_quant_q8(bs[0].qnr, bs[0].woq, bs[0].wod, G4 / QK8_0, g_nb, s);   // the chunk's q8 queries
    {
        // the cell writes: one job a token, all in one launch.  Every slot shares `cap` in both paths
        // (the batch allocates one capacity for the run), and the per-token pointers are in the job.
        if (g_nb == 1) {
            // one token: no job array to upload (an H2D copy a token a layer is what R116 removed)
            State & St = slot_state(il, 0);
            kv_job job{bs[0].knr, bs[0].vf, St.kq, St.kd, St.vq, St.vd, tpos};
            launch_kv_write_job1(job, NKVH, QD, St.cap, s, 128);
        } else {
            std::vector<kv_job> jobs((size_t)g_nb);
            for (int t = 0; t < g_nb; ++t) {
                State & St = slot_state(il, t);
                jobs[(size_t)t] = kv_job{bs[(size_t)t].knr, bs[(size_t)t].vf, St.kq, St.kd, St.vq,
                                         St.vd, g_prefill ? tpos + t : tpos};
            }
            upv(jobs.data(), g_kvjobs, sizeof(kv_job) * (size_t)g_nb);
            launch_kv_write_jobs_vec(g_kvjobs, g_nb, NKVH, QD, slot_state(il, 0).cap, s, 128);
        }
    }
    // R120: the chunk's attention is one launch (`blockIdx.z` = the token) and the three elementwise steps
    // after it are one launch each over the same stacks -- each token writes its own `pre`/`attn_gate`/
    // `gated`/`woq` slice, so nothing collides and the arithmetic per token is unchanged.  The per-token
    // pair is kept as the arm this is measured against (`GFX906_QWEN4_NO_ATTN_NT`), and for the batch path,
    // whose slots are independent sequences with their own `State` (so the per-token scratch is already
    // there, but their positions are all the same and the chunk kernel's `T0 + z` does not hold).
    if (g_prefill && g_nb > 1 && g_attn_nt) {
        State & S0 = slot_state(il, 0);
        launch_attn_split4g_q8_nt(bs[0].woq, bs[0].wod, S0.kq, S0.kd, S0.vq, S0.vd, bs[0].pre,
                                  bs[0].att_pm, bs[0].att_ps, bs[0].att_pacc, NQH, NKVH, tpos + 1,
                                  g_nb, QNB, s, S0.cap);
    } else {
        for (int t = 0; t < g_nb; ++t) {
            bind_slot(t);
            State & S = slot_state(il, t);
            const int pos = g_prefill ? tpos + t : tpos;      // a chunk's slot t is prompt position tpos + t
            const int nsplit = (pos + 1) <= 64 ? 4 : 16;
            launch_attn_split4g_q8(bs[(size_t)t].woq, bs[(size_t)t].wod, S.kq, S.kd, S.vq, S.vd, g_pre,
                                   S.pm, S.ps, S.pacc, NQH, NKVH, pos + 1, QNB, nsplit, s, S.cap);
        }
    }
    if (g_attn_stack && g_nb > 1) {
        launch_hadamard64(bs[0].pre, g_nb * G4, s);
        launch_attn_gate(bs[0].pre, bs[0].attn_gate, bs[0].gated, g_nb * G4, s);   // R116: device gate
        launch_quant_q8(bs[0].gated, bs[0].woq, bs[0].wod, G4 / QK8_0, g_nb, s);
    } else {
        for (int t = 0; t < g_nb; ++t) {
            bind_slot(t);
            launch_hadamard64(g_pre, G4, s);
            launch_attn_gate(g_pre, bs[(size_t)t].attn_gate, g_gated, G4, s);
            launch_quant_q8(g_gated, bs[(size_t)t].woq, bs[(size_t)t].wod, G4 / QK8_0, 1, s);
        }
    }
    gemv_b(b.wo, bs[0].woq, bs[0].wod, bs[0].attn, s);
    launch_hc_post(bs[0].attn, bs[0].x, bs[0].inj, bs[0].cur, NEMBD, s, g_nb);
    if (g_dev_chain && !(b.router_f32 && g_router_f32)) {
        ffn_half_b(b, s);
    } else {
        for (int t = 0; t < g_nb; ++t) {
            bind_slot(t);
            ffn_half(b, std::vector<float>(), nullptr, s);
            bs[(size_t)t].x_valid = g_dev_x_valid;
        }
    }
    ph_end(1);
}

static void head_forward(const std::vector<float> & x, hipStream_t s) {
    upv(x.data(), g_x, sizeof(float) * x.size());
    launch_hc_norm(g_x, h_norm, g_xn, NEMBD, s, EPS);
    pack_dev(g_xn, DIM, 0, s);
    gemv_dev(h_down, g_aq, g_ad, g_raw, s);                    // 256 rows
    HIPCHK(hipStreamSynchronize(s));
    const auto rawh = down(g_raw, 256);
    std::vector<float> loh((size_t)256);
    for (int i = 0; i < 256; ++i) {
        const float v = rawh[(size_t)i] / (float)NHC;
        loh[(size_t)i] = v / (1.f + expf(-v));
    }
    upv(loh.data(), g_loh, sizeof(float) * loh.size());
    pack_dev(g_loh, 256, 0, s);
    gemv_dev(h_up, g_aq, g_ad, g_gate, s);                     // 8192 rows
    launch_hc_pre(g_xn, g_gate, g_mixed, NEMBD, s);
    pack_dev(g_mixed, NEMBD, 0, s);
    gemv_dev(h_out, g_aq, g_ad, g_head, s);                    // 248320 rows
    HIPCHK(hipStreamSynchronize(s));
}

// R105: the head, batched.  Its output projection is 508 MB -- a fifth of the dense set -- and every
// token reads all of it, so this is the largest single weight the batch shares.
static void head_forward_b(hipStream_t s) {
    for (int t = 0; t < g_nb; ++t) {
        bind_slot(t);
        upv(xh_b[(size_t)t].data(), g_x, sizeof(float) * DIM);
        launch_hc_norm(g_x, h_norm, g_xn, NEMBD, s, EPS);
        launch_quant_q8(g_xn, g_aq, g_ad, DIM / QK8_0, 1, s);
    }
    // the head's mixer down is 256 rows (no injects: the head has no hyper-connection tail), so it gets its
    // own 256-float slice a token -- sharing `raw` (260) would put token 1's row at the wrong offset.
    gemv_b(h_down, bs[0].aq, bs[0].ad, bs[0].rawh, s);
    for (int t = 0; t < g_nb; ++t) {
        bind_slot(t);
        // the host tail, not `launch_hc_tail`: the head's is the harness's host `expf` (R83's rule)
        const auto rawh = down(bs[(size_t)t].rawh, 256);
        std::vector<float> loh((size_t)256);
        for (int i = 0; i < 256; ++i) {
            const float v = rawh[(size_t)i] / (float)NHC;
            loh[(size_t)i] = v / (1.f + expf(-v));
        }
        upv(loh.data(), g_loh, sizeof(float) * loh.size());
    }
    // the 256-row pack as one stack: a batched GEMV strides activations by nblk*32 (256 here), not by the
    // slice length, so the per-token `pack_dev` would put token 1's row at the wrong offset (R105)
    launch_quant_q8(bs[0].loh, bs[0].aq, bs[0].ad, 256 / QK8_0, g_nb, s);
    gemv_b(h_up, bs[0].aq, bs[0].ad, bs[0].gate, s);           // 8192 rows
    for (int t = 0; t < g_nb; ++t) {
        bind_slot(t);
        launch_hc_pre(g_xn, g_gate, g_mixed, NEMBD, s);
    }
    launch_quant_q8(bs[0].mixed, bs[0].aq, bs[0].ad, NEMBD / QK8_0, g_nb, s);
    gemv_b(h_out, bs[0].aq, bs[0].ad, bs[0].head, s);          // 248320 rows, once for all the batch
    HIPCHK(hipStreamSynchronize(s));
}

// ---------------------------------------------------------------- the engram row for a token

// 16 rows of the n-gram table, gathered from the SSD-backed mapping by the file's own hash.  2176 B a
// token: PLAN §3.8 keeps the table out of VRAM and out of pinned RAM, so this is a page-cache read
// (110 ns warm, 1.6 ms for a cold row) and nothing else.
static std::vector<float> ple_row(int64_t tok, const std::vector<int64_t> & prev) {
    int idx[16];
    // `ple_index_ref` wants prev **oldest-first**: pv[0] is the token ngram-1 positions back and
    // pv[ngram-2] the one just before this token (ple.hpp's own comment on the parameter).  A slot the
    // sequence does not have yet is -1, which the hash turns into the EOS cut -- the same thing it does
    // for a real EOS in the window.  Getting this wrong is invisible from token 2 on (both slots are
    // then real) and wrong by 1.2 on `ple_embd` at token 1, which is how it was found.
    int64_t pv[4] = {-1, -1, -1, -1};
    for (int i = 0; i < P.ngram - 1; ++i) {
        const size_t back = (size_t)(P.ngram - 1 - i);       // how many positions back this slot is
        if (prev.size() < back) continue;
        pv[i] = prev[prev.size() - back];
    }
    ple_index_ref(tok, pv, idx, P);
    const GgufTensor * t = shp.tensor("per_layer_token_embd.weight");
    const uint8_t * base = shp.data(*t);
    const int rb = ple_row_bytes(t->type, P.head_dim);
    std::vector<float> emb((size_t)P.emb_len());
    for (int h = 0; h < P.n_heads; ++h) {
        if (t->type == GGML_TYPE_Q8_0)
            ple_row_ref_q8(base, idx[h], &emb[(size_t)h * P.head_dim], P.head_dim);
        else {
            std::vector<float> tmp((size_t)P.head_dim);
            ple_row_ref(base, idx[h], tmp.data(), P.head_dim, nullptr);   // IQ4_NL is not this file
            std::copy(tmp.begin(), tmp.end(), emb.begin() + (size_t)h * P.head_dim);
        }
    }
    (void)rb;
    return emb;
}

// ---------------------------------------------------------------- the residual for one token

static std::vector<float> embed_row(int32_t tok) {
    const GgufTensor * t = sh.tensor("token_embd.weight");
    const uint8_t * base = sh.data(*t);
    std::vector<float> x((size_t)DIM);
    // the residual carries the same embedding in all four streams (build_hc's input)
    std::vector<float> row((size_t)NEMBD);
    if (t->type == GGML_TYPE_BF16) {
        const uint16_t * p = reinterpret_cast<const uint16_t *>(base + (size_t)tok * NEMBD * 2);
        for (int i = 0; i < NEMBD; ++i) row[(size_t)i] = bf16_to_float(p[i]);
    } else {
        if (!dequant_row(t->type, base + (size_t)tok * t->n_bytes() / t->dims[1], row.data(), NEMBD)) {
            fprintf(stderr, "cannot dequantise the embedding\n");
            exit(2);
        }
    }
    for (int h = 0; h < NHC; ++h)
        std::copy(row.begin(), row.end(), x.begin() + (size_t)h * NEMBD);
    return x;
}

// ---------------------------------------------------------------- main

static std::map<std::string, std::vector<float>> load_golden(const char * path) {
    std::map<std::string, std::vector<float>> g;
    FILE * f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    static std::vector<char> buf(1 << 25);
    while (fgets(buf.data(), (int)buf.size(), f)) {
        char * p = buf.data();
        char * sp = strchr(p, ' ');
        if (!sp) continue;
        *sp = 0;
        std::string name(p);
        char * q = sp + 1;
        while (*q && *q != ' ') ++q;                  // the shape field
        std::vector<float> v;
        for (char * c = q + 1; *c; ) {
            char * e = nullptr;
            const float d = strtof(c, &e);
            if (e == c) break;
            v.push_back(d);
            c = e;
        }
        g[name] = std::move(v);
    }
    fclose(f);
    return g;
}

// Temperature / top-p on the host.  It costs the 1 MB logits copy a token, which is why greedy is
// the default and the argmax stays on the device; a device-side top-p/top-k sampler is PLAN P5's
// business, not this file's.
static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static float frand() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (float)((rng_state >> 40) / (double)(1ull << 24));
}

static int verify_report(const std::string & path, const std::vector<float> & lg);

static int sample_host(const std::vector<float> & logits, float temp, float top_p, uint64_t & rng) {
    const double mx = *std::max_element(logits.begin(), logits.end());
    std::vector<std::pair<float, int>> p;
    p.reserve(logits.size());
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        const double e = exp(((double)logits[i] - mx) / (double)temp);
        p.emplace_back((float)e, (int)i);
        sum += e;
    }
    if (top_p > 0.f && top_p < 1.f) {
        std::sort(p.begin(), p.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        double acc = 0.0;
        size_t k = 0;
        for (; k < p.size(); ++k) {
            acc += p[k].first / sum;
            if (acc >= (double)top_p) { ++k; break; }
        }
        p.resize(std::min(k, p.size()));
    }
    double tot = 0.0;
    for (const auto & v : p) tot += v.first;
    // walk the (sorted or not) distribution once
    double r = frand() * tot;
    for (const auto & v : p) {
        r -= v.first;
        if (r <= 0.0) return v.second;
    }
    return p.empty() ? 0 : p.back().second;
}

int main(int argc, char ** argv) {
    // R117: the shallow expert `down` (nblk 8) takes 8 lanes a row instead of 32, where 24 of them address
    // blocks that do not exist.  Both arms are in the KL band (1.257e-02 vs 8.997e-03 against the golden,
    // argmax 198 in both); this knob is how they are run against each other.
    if (getenv("GFX906_QWEN4_NO_LPR8")) gfx906_qwen4::iq3s_lpr8 = false;
    if (getenv("GFX906_QWEN4_UNION_CAP")) gfx906_qwen4::moe_union_cap = atoi(getenv("GFX906_QWEN4_UNION_CAP"));
    if (getenv("GFX906_QWEN4_GROUP_BX")) gfx906_qwen4::moe_group_bx = atoi(getenv("GFX906_QWEN4_GROUP_BX"));
    if (getenv("GFX906_QWEN4_GROUP_G")) gfx906_qwen4::moe_group_g = atoi(getenv("GFX906_QWEN4_GROUP_G"));
    if (getenv("GFX906_QWEN4_GDN_RPG")) gfx906_qwen4::gdn_step_rpg = atoi(getenv("GFX906_QWEN4_GDN_RPG"));
    if (getenv("GFX906_QWEN4_GDN_LPR")) gfx906_qwen4::gdn_step_lpr = atoi(getenv("GFX906_QWEN4_GDN_LPR"));
    if (getenv("GFX906_QWEN4_GDN_NT")) gfx906_qwen4::gdn_step_nt = atoi(getenv("GFX906_QWEN4_GDN_NT"));
    if (argc < 3) {
        printf("usage: r27_runner MODEL.gguf NGRAM.gguf [--prompt TEXT] [--ids 1,2,3] [--tokens N]\n"
               "                  [--ctx N] [--verify GOLDEN.txt] [--profile] [--temp T]\n"
               "                  [--arena FILE] [--arena-slabs N] [--device-swiglu] [--device-ffn]\n"
               "                  [--dump-logits FILE.bin]\n");
        return 2;
    }
    std::string prompt = "The quick brown fox jumps over the lazy dog.";
    std::string ids_arg, verify;
    int ntokens = 32, ctx = 4096;
    bool profile = false, trace = false, no_gather = false, pin_gather = false;
    std::string arena_file, dump_routing;
    int arena_slabs = -1;                   // -1: as many as fit after the dense set and a headroom
    int batch_n = 1;                        // R105: independent sequences stepped together
    int pre_n = 0;                          // R109: chunked prefill -- prompt tokens per pass
    std::string trace_file, logits_file;
    float temp = 0.f, top_p = 0.9f;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char * what) -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", what); exit(2); }
            return argv[++i];
        };
        if (a == "--prompt") prompt = next("--prompt");
        else if (a == "--ids") ids_arg = next("--ids");
        else if (a == "--tokens") ntokens = atoi(next("--tokens").c_str());
        else if (a == "--ctx") ctx = atoi(next("--ctx").c_str());
        else if (a == "--verify") verify = next("--verify");
        else if (a == "--profile") profile = true;
        // the experts' H2D gather, priced on its own: the arithmetic is then wrong (stale slabs), so
        // this is a timer, not a mode
        else if (a == "--no-gather") no_gather = true;
        else if (a == "--pin-gather") pin_gather = true;
        else if (a == "--dump-routing") dump_routing = next("--dump-routing");
        else if (a == "--arena") arena_file = next("--arena");
        else if (a == "--arena-slabs") arena_slabs = atoi(next("--arena-slabs").c_str());
        else if (a == "--batch") batch_n = atoi(next("--batch").c_str());
        else if (a == "--prefill-chunk") pre_n = atoi(next("--prefill-chunk").c_str());
        else if (a == "--order-reverse") g_reverse_order = true;
        else if (a == "--margins") g_margins = true;
        else if (a == "--router-f32") g_router_f32 = true;
        else if (a == "--check-swiglu") g_check_swiglu = true;
        else if (a == "--device-swiglu") g_device_swiglu = true;
        else if (a == "--device-ffn") g_device_ffn = true;
        else if (a == "--dump-logits") logits_file = next("--dump-logits");
        else if (a == "--trace") { trace_file = next("--trace"); trace = true; }
        else if (a == "--temp") temp = (float)atof(next("--temp").c_str());
        else if (a == "--top-p") top_p = (float)atof(next("--top-p").c_str());
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }

    skip_gather = no_gather;          // --no-gather is a timer, not a mode: see gather()
    std::string err;
    // verbose, and the vocab: the runner tokenises
    if (!sh.open(argv[1], err, true, true)) { fprintf(stderr, "model: %s\n", err.c_str()); return 1; }
    if (!shp.open(argv[2], err, false)) { fprintf(stderr, "ngram: %s\n", err.c_str()); return 1; }
    hipStream_t s;
    HIPCHK(hipStreamCreate(&s));
    gemv_log_open();                      // R122: GFX906_QWEN4_GEMV_LOG=<file>, joined with the profile by tools/gemv_join.py
    if (pin_gather) {
        // 8 slabs of the largest format (IQ3_S down is 450560 B) -- one buffer, reused, pinned
        g_pin_bytes = (size_t)KTOP * 512 * 1024;
        if (hipHostMalloc(&g_pin, g_pin_bytes, hipHostMallocDefault) != hipSuccess) {
            fprintf(stderr, "hipHostMalloc(%zu) failed\n", g_pin_bytes);
            return 3;
        }
    }

    if (getenv("GFX906_QWEN4_CHECK_QUANT")) {
        // R32: the device quantiser against the host's, on a real activation row, byte for byte
        std::vector<float> v((size_t)NEMBD);
        for (int i = 0; i < NEMBD; ++i) v[(size_t)i] = sinf(i * 0.37f) * (0.1f + 0.003f * (i % 17));
        std::vector<int8_t> hq((size_t)NEMBD);
        std::vector<__half> hd((size_t)NEMBD / QK8_0);
        pack_q8_soa_row(v.data(), hq.data(), hd.data(), NEMBD);
        float * dv = dnew(v.size());
        upv(v.data(), dv, sizeof(float) * v.size());
        int8_t * dq = (int8_t *)dalloc_bytes((size_t)NEMBD);
        __half * dd = (__half *)dalloc_bytes(sizeof(__half) * hd.size());
        launch_quant_q8(dv, dq, dd, NEMBD / QK8_0, 1, s);
        HIPCHK(hipStreamSynchronize(s));
        std::vector<int8_t> gq((size_t)NEMBD);
        std::vector<__half> gd(hd.size());
        HIPCHK(hipMemcpy(gq.data(), dq, gq.size(), hipMemcpyDeviceToHost));
        HIPCHK(hipMemcpy(gd.data(), dd, sizeof(__half) * gd.size(), hipMemcpyDeviceToHost));
        int bad = 0;
        for (size_t i = 0; i < hq.size(); ++i) bad += (hq[i] != gq[i]);
        int bads = 0;
        for (size_t i = 0; i < hd.size(); ++i)
            bads += (__half2float(hd[i]) != __half2float(gd[i]));
        printf("quant_q8 vs pack_q8_soa_row: %d/%zu bytes differ, %d/%zu scales differ\n", bad, hq.size(),
               bads, hd.size());
    }

    // ---- the tokenizer
    Tokenizer tok;
    if (!tok.load(sh.file.vocab(), err, true)) { fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 1; }
    std::vector<int32_t> ids;
    if (!ids_arg.empty()) {
        std::string cur;
        for (char c : ids_arg + ",") {
            if (c == ',') { if (!cur.empty()) ids.push_back(atoi(cur.c_str())); cur.clear(); }
            else cur += c;
        }
    } else {
        tok.encode(prompt, ids);
    }
    printf("prompt: %zu token(s):", ids.size());
    for (int32_t id : ids) printf(" %d", id);
    printf("\n  \"%s\"\n", tok.decode(ids).c_str());

    // ---- the weights
    const auto t_stage0 = std::chrono::steady_clock::now();
    B.resize(NBLK);
    for (int il = 0; il < NBLK; ++il) stage_block(B[(size_t)il], il);
    h_down = stage_dt("output_hc_down.weight");
    h_up = stage_dt("output_hc_up.weight");
    h_out = stage_dt("output.weight");
    h_norm = stage_f32("output_hc_norm.weight");
    g_head = dnew((size_t)h_out.rows);
    if (batch_n != 1 && batch_n != 2 && batch_n != 4) {   // the GEMV's BATCH template parameter
        fprintf(stderr, "--batch %d: only 1, 2 or 4 (the batched GEMV is templated on BATCH)\n", batch_n);
        return 2;
    }
    g_nb = batch_n;
    workspace_init();
    st.resize(NBLK);
    for (int il = 0; il < NBLK; ++il) state_init(st[(size_t)il], B[(size_t)il], ctx, s);
    HIPCHK(hipStreamSynchronize(s));
    const double t_stage = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_stage0).count();
    {
        size_t dense = 0;
        for (const Block & b : B) {
            for (const DT * d : {&b.hc_attn_down, &b.hc_attn_up, &b.hc_ffn_down, &b.hc_ffn_up, &b.qkvz,
                                 &b.beta_alpha, &b.ssm_out, &b.wq, &b.wk, &b.wv, &b.wo, &b.router,
                                 &b.sh_gate, &b.sh_up, &b.sh_down, &b.sh_coef, &b.ple_key, &b.ple_value})
                if (d->q) dense += (size_t)d->rows * d->nblk * (QK8_0 + 2);
        }
        dense += (size_t)h_down.rows * h_down.nblk * 34 + (size_t)h_up.rows * h_up.nblk * 34 +
                 (size_t)h_out.rows * h_out.nblk * 34;
        printf("\nstaged %d blocks in %.1f s: dense %.2f GB resident, ctx %d (KV %.2f GB), experts gathered "
               "per block from the file\n", NBLK, t_stage, dense / 1e9, ctx,
               (double)10 * ctx * kv_cell_q8_bytes(NKVH, QD) / 1e9);
    }

    // ---- `--trace`: block by block against the dumps, so a wrong number names its block
    std::map<int, std::map<std::string, std::vector<float>>> trace_g;
    if (trace) trace_g[0] = load_golden(trace_file.c_str());

    g_ph_s = s;
    ph_init();
    g_ph_on = profile;
    // ---- the expert arena: as many slabs per block as fit beside the dense set
    arena_g.resize(NBLK); arena_u.resize(NBLK); arena_d.resize(NBLK);
    g_hits.assign((size_t)NBLK * NEXP, 0u);
    g_dump_routing = !dump_routing.empty();
    g_dump_path = dump_routing;
    if (!arena_file.empty()) {
        arena_load_profile(arena_file);
        size_t free_b = 0, total_b = 0;
        HIPCHK(hipMemGetInfo(&free_b, &total_b));
        // one expert of one block costs all three packs; the dense set, the KV cache and the workspace
        // are already allocated, so what is left is the arena's, minus a headroom for the pieces that
        // still allocate per call (the sampler's logits, the trace)
        size_t headroom = (size_t)1024 * 1024 * 1024;
        if (batch_n > 1) {                       // the batch's own KV caches, reserved before the arena
            size_t st_b = 0;
            for (int il = 0; il < NBLK; ++il) st_b += state_bytes(B[(size_t)il], ctx);
            headroom += st_b * (size_t)batch_n;
        }
        const size_t budget = free_b > headroom ? free_b - headroom : 0;
        size_t per_slab = 0;
        for (int il = 0; il < NBLK; ++il)
            per_slab += B[(size_t)il].ex_gate.slab + B[(size_t)il].ex_up.slab + B[(size_t)il].ex_down.slab;
        int nres = arena_slabs >= 0 ? arena_slabs : (int)std::min<size_t>(NEXP, budget / std::max<size_t>(1, per_slab));
        // R102: when the arena cannot hold everything, the hybrid chain wants KTOP spare slabs a block to
        // gather a miss into.  They come out of the same budget, so the total stays what fits -- residency
        // drops by KTOP experts a block, which at 128K is 216 -> 208 and is the price of the chain.
        const bool spare_ok = g_device_ffn && !trace && dump_routing.empty() && !g_margins &&
                              !g_check_swiglu && !g_reverse_order && !getenv("GFX906_QWEN4_FFN_HOST");
        const int spare = (spare_ok && nres < NEXP) ? KTOP : 0;
        if (spare) nres = std::max(0, nres - spare);
        printf("arena: %.0f MB free, %zu B a slab across the 40 blocks -> %d of %d experts per block "
               "(%.1f%%)\n", free_b / 1e6, per_slab, nres, NEXP,
               100.0 * nres / NEXP);
        for (int il = 0; il < NBLK; ++il) {
            arena_fill(arena_g[(size_t)il], B[(size_t)il].ex_gate, il, nres, spare, s);
            arena_fill(arena_u[(size_t)il], B[(size_t)il].ex_up, il, nres, spare, s);
            arena_fill(arena_d[(size_t)il], B[(size_t)il].ex_down, il, nres, spare, s);
        }
        HIPCHK(hipStreamSynchronize(s));
        printf("arena: staged %d blocks x %d experts\n", NBLK, nres);
        // R86: the device FFN needs every expert resident, and it needs the block's expert -> slot map on
        // the device (the union kernels index `sel.x * rows`, and a slot is not an expert id once the
        // arena is ranked by the profile).
        bool all_resident = true;
        for (int il = 0; il < NBLK; ++il)
            if (arena_g[(size_t)il].nres < NEXP || arena_u[(size_t)il].nres < NEXP ||
                arena_d[(size_t)il].nres < NEXP)
                all_resident = false;
        // `why` is why the chain cannot run on the device *at all*; residency only decides whether it
        // needs the one sync a block that the hybrid pays (R102).
        const char * why = nullptr;
        if (!g_device_ffn) why = "--device-ffn not given";
        else if (arena_file.empty()) why = "no arena";
        else if (trace) why = "--trace reads the picks";
        else if (!dump_routing.empty()) why = "--dump-routing reads the picks";
        else if (g_margins) why = "--margins reads all 256 logits";
        else if (g_check_swiglu) why = "--check-swiglu reads the gate|up rows";
        else if (g_reverse_order) why = "--order-reverse reverses the host's picks";
        else if (getenv("GFX906_QWEN4_FFN_HOST")) why = "GFX906_QWEN4_FFN_HOST";
        g_dev_chain = g_device_ffn && why == nullptr;
        g_dev_ffn_ok = g_dev_chain && all_resident;
        g_device_mixer = g_device_ffn;                 // no residency requirement: see the declaration
        // R96: the residual handoff needs no arena -- only a host vector to keep off the bus -- so it is
        // gated on the flag and on `--trace` (which reads `cur` on the host), not on full residency.  Above
        // 32K the MoE half falls back but the residual still stays on the device.
        g_dev_res = g_device_ffn && !trace;
        g_dev_sh = g_device_ffn && !trace;
        if (g_device_ffn)
            printf("device ffn: %s\n",
                   g_dev_ffn_ok ? "on -- the routed path has no host round trip"
                   : g_dev_chain ? "on with hybrid residency -- one sync a block, misses gathered into "
                                   "spare slots, no host arithmetic"
                                 : (std::string("off -- ") + (why ? why : "")).c_str());
        if (g_dev_chain) {
            g_d_slot.resize(NBLK, nullptr);
            for (int il = 0; il < NBLK; ++il) {
                HIPCHK(hipMalloc(&g_d_slot[(size_t)il], sizeof(int) * NEXP));
                upv(arena_g[(size_t)il].slot.data(), g_d_slot[(size_t)il], sizeof(int) * NEXP);
            }
            g_device_swiglu = true;                 // the chain's swiglu is the device one by construction
            if (!g_dev_ffn_ok) printf("hybrid residency: %d resident + %d spare slabs a block\n", nres, spare);
        }
    }

    g_device_mixer = g_device_ffn;                     // the mixer tails need no arena (R88)

    // ---- R105: `--batch N` runs N sequences through the same chain, with the dense projections issued
    // once for all N.  It is its own loop, so the single-token path below is untouched; token 0's logits
    // are the check that the two agree.
    if (g_nb > 1 || getenv("GFX906_QWEN4_BATCH_PATH")) {   // the env form runs the batch code with N = 1 (a bisect)
        if (!g_device_ffn) { fprintf(stderr, "--batch needs --device-ffn\n"); return 2; }
        g_dev_res = true;                          // the batch path's residual handoff is device-side
        slices_init();
        stb.assign((size_t)g_nb, std::vector<State>(NBLK));
        for (int tt = 0; tt < g_nb; ++tt)
            for (int il = 0; il < NBLK; ++il) state_init(stb[(size_t)tt][(size_t)il], B[(size_t)il], ctx, s);
        HIPCHK(hipStreamSynchronize(s));
        xh_b.assign((size_t)g_nb, std::vector<float>());
        printf("batch: %d sequence(s), %d blocks each, one stream; projections issued once for all %d\n",
               g_nb, NBLK, g_nb);
        std::vector<std::vector<int64_t>> histb((size_t)g_nb);
        std::vector<std::vector<float>> embb((size_t)g_nb);
        std::vector<int32_t> nextb((size_t)g_nb, -1);
        std::vector<int> prod_b((size_t)g_nb, 0);
        std::vector<std::vector<int32_t>> outs((size_t)g_nb);
        std::vector<float> verify_logits;
        FILE * lf = nullptr;
        if (!logits_file.empty()) {
            lf = fopen((logits_file + ".t0").c_str(), "wb");
            if (!lf) { fprintf(stderr, "cannot write %s.t0\n", logits_file.c_str()); return 2; }
        }
        const auto tb0 = std::chrono::steady_clock::now();
        double t_dec = 0.0;
        for (int idx = 0;; ++idx) {
            const bool from_prompt = idx < (int)ids.size();
            if (!from_prompt && nextb[0] < 0) break;
            if (trace && idx == 0 && !trace_g.empty()) { trace_block = 0; trace_golden = &trace_g[0]; }
            else if (trace) trace_block = -1;
            for (int tt = 0; tt < g_nb; ++tt) {
                const int32_t tokid = from_prompt ? ids[(size_t)idx] : nextb[(size_t)tt];
                bind_slot(tt);
                if (from_prompt) xh_b[(size_t)tt] = embed_row(tokid);
                bs[(size_t)tt].x_valid = false;
                embb[(size_t)tt] = ple_row(tokid, histb[(size_t)tt]);
                histb[(size_t)tt].push_back(tokid);
            }
            const auto ts = std::chrono::steady_clock::now();
            for (int il = 0; il < NBLK; ++il) {
                if (il == 1) {
                    for (int tt = 0; tt < g_nb; ++tt) {
                        bind_slot(tt);
                        if (g_dev_res) xh_b[(size_t)tt] = down(g_x, DIM);   // ple_insert reads it on the host
                        xh_b[(size_t)tt] = ple_insert(B[1], stb[(size_t)tt][1], xh_b[(size_t)tt],
                                                      embb[(size_t)tt], s);
                        bs[(size_t)tt].x_valid = false;
                    }
                }
                            if (B[(size_t)il].attention) attn_block_b(B[(size_t)il], il, idx, s);
                else                         gdn_block_b(B[(size_t)il], il, s);
            }
            for (int tt = 0; tt < g_nb; ++tt) { if (g_dev_res) xh_b[(size_t)tt] = down(g_x, DIM); }
            head_forward_b(s);                                  // one read of the 508 MB head for all
            for (int tt = 0; tt < g_nb; ++tt) {
                bind_slot(tt);
                if (tt == 0 && lf) {
                    std::vector<float> row((size_t)h_out.rows);
                    HIPCHK(hipMemcpy(row.data(), g_head, sizeof(float) * row.size(), hipMemcpyDeviceToHost));
                    fwrite(row.data(), sizeof(float), row.size(), lf);
                }
                if (tt == 0 && !verify.empty() && from_prompt && idx == (int)ids.size() - 1) {
                    verify_logits.resize((size_t)h_out.rows);
                    HIPCHK(hipMemcpy(verify_logits.data(), g_head, sizeof(float) * verify_logits.size(),
                                     hipMemcpyDeviceToHost));
                }
                if (temp <= 0.f) {
                    launch_argmax(g_head, g_tok_out, g_pv, g_pi, h_out.rows, s);
                    HIPCHK(hipStreamSynchronize(s));
                    int arg = 0;
                    HIPCHK(hipMemcpy(&arg, g_tok_out, sizeof(int), hipMemcpyDeviceToHost));
                    nextb[(size_t)tt] = (int32_t)arg;
                } else {
                    nextb[(size_t)tt] = (int32_t)sample_host(down(g_head, (size_t)h_out.rows), temp, top_p,
                                                             rng_state);
                }
                if (!from_prompt) { outs[(size_t)tt].push_back(nextb[(size_t)tt]); ++prod_b[(size_t)tt]; }
            }
            if (!from_prompt) t_dec += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
            if (!from_prompt && prod_b[0] >= ntokens) break;
        }
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
        if (lf) fclose(lf);
        printf("\n%d sequence(s) x %d token(s) in %.3f s of decode: **%.1f tok/s aggregate** "
               "(%.1f per sequence, %.1f ms a token a sequence), ctx %d\n", g_nb, prod_b[0], t_dec,
               prod_b[0] * (double)g_nb / t_dec, prod_b[0] / t_dec, 1e3 * t_dec / prod_b[0], ctx);
        int agree = 1;
        for (int tt = 1; tt < g_nb; ++tt) if (outs[(size_t)tt] != outs[0]) agree = 0;
        printf("  sequences agree: %s\n", agree ? "yes (same prompt, greedy -- bit-identical logits)" : "NO");

        if (!verify.empty()) {
            if (verify_logits.empty()) { fprintf(stderr, "no prompt logits captured\n"); return 2; }
            const int rc = verify_report(verify, verify_logits);
            if (!agree && rc == 0) return 1;
            if (rc) return rc;
        }
        printf("  text: %s\n", tok.decode(outs[0]).c_str());
        for (int tt = 0; tt < g_nb; ++tt) bind_slot(tt);
        return 0;
    }

    // ---- the loop
    //
    // One token at a time: embed -> block 1's engram insert -> 40 blocks -> head -> argmax -> feed it
    // back.  The prompt's tokens are the first `ids.size()` steps; after that every step produces.
    std::vector<int64_t> hist;                 // every token so far, for the engram's window
    std::vector<float> x, verify_logits;
    int32_t next_token = -1;
    int produced = 0;
    std::vector<int32_t> out_ids;
    std::vector<double> per_token;
    double t_prefill = 0.0, t_decode = 0.0;
    // ---- R109: chunked prefill.  The prompt is walked through the **block** loop in chunks of `pre_n`
    // tokens: for each block the chunk's projections are one launch (`gemv_b` at BATCH = pre_n, i.e. the
    // deep tiled arm, 3.1-3.5x a token and bit-identical per R109's kernel measurements), and the
    // per-token state work runs in token order against the block's *shared* state -- which is what makes
    // this a prefill of one sequence rather than a batch of independent ones.  The single-token loop then
    // carries on from the last prompt position, decoding from the state the chunks left behind.
    int idx0 = 0;
    if (pre_n > 1) {
        if (!g_device_ffn) { fprintf(stderr, "--prefill-chunk needs --device-ffn\n"); return 2; }
        if (ids.size() < 2) { fprintf(stderr, "--prefill-chunk needs a prompt of at least 2 tokens\n"); return 2; }
        if (pre_n != 2 && pre_n != 4 && pre_n != 8 && pre_n != 16 && pre_n != 32 &&
            pre_n != 64 && pre_n != 128 && pre_n != 256) {
            fprintf(stderr, "--prefill-chunk %d: 2, 4, 8, 16, 32, 64, 128 or 256\n", pre_n);
            return 2;
        }
        g_dev_res = true;
        g_nb = pre_n;
        g_prefill = true;
        g_st = &st;
        slices_init();
        xh_b.assign((size_t)pre_n, std::vector<float>());
        std::vector<std::vector<float>> emb((size_t)pre_n);
        const auto tp0 = std::chrono::steady_clock::now();
        const bool phase_t = getenv("GFX906_QWEN4_PHASE") != nullptr;
        double ph_prep = 0, ph_ple = 0, ph_run = 0, ph_ple1 = 0;
        auto now_s = []() { return std::chrono::steady_clock::now(); };
        int last_n = 1;                                   // the last chunk's token count, for the head
        for (int base = 0; base < (int)ids.size(); base += g_nb) {
            auto p0 = now_s();
            if (phase_t) HIPCHK(hipStreamSynchronize(s));
            // `gemv_b` is templated on BATCH = 1, 2, 4, 8, 16 and the chunk's *packs* stride by `g_nb`, so a
            // chunk size has to be one of those -- a 6-token remnant would silently run the 1-row arm over
            // six rows' activations.  A leftover is taken as the largest supported piece, and the loop
            // advances by **what it consumed**.  (R109 advanced by `pre_n`, which dropped the prompt's
            // remaining tokens whenever `ids.size() % pre_n` was not 0, 2 or 4: the state came out one or two
            // positions short and the only symptom was a wrong first decoded token -- invisible for every
            // prompt length that happened to divide, which is all the earlier tests used.)
            const int rem = (int)ids.size() - base;
            int n = std::min<int>(pre_n, rem);
            if (n != 2 && n != 4 && n != 8 && n != 16 && n != 32 && n != 64 && n != 128 && n != 256)
                n = n >= 128 ? 128 : n >= 64 ? 64 : n >= 32 ? 32 : n >= 16 ? 16 : n >= 8 ? 8 : n >= 4 ? 4 : n >= 2 ? 2 : 1;
            g_nb = n;
            last_n = n;
            xh_b.assign((size_t)pre_n, std::vector<float>());
            {
                for (int t = 0; t < n; ++t) {
                    bind_slot(t);
                    bs[(size_t)t].x_valid = false;
                }
                const size_t h0 = hist.size();
                const int nth = std::min(n, (int)std::max(1u, std::thread::hardware_concurrency()));
                std::vector<std::thread> th;
                for (int k = 0; k < nth; ++k)
                    th.emplace_back([&, k]() {
                        for (int t = k; t < n; t += nth) {
                            const int64_t tok = ids[(size_t)base + t];
                            const size_t avail = std::min<size_t>(2, h0 + (size_t)t);
                            std::vector<int64_t> tail;
                            tail.reserve(avail);
                            for (size_t j = avail; j > 0; --j) {
                                const size_t back = j;
                                if ((size_t)t >= back)
                                    tail.push_back(ids[(size_t)base + t - (int)back]);
                                else
                                    tail.push_back(hist[h0 - (back - (size_t)t)]);
                            }
                            xh_b[(size_t)t] = embed_row(tok);
                            emb[(size_t)t] = ple_row(tok, tail);
                        }
                    });
                for (auto & x : th) x.join();
                for (int t = 0; t < n; ++t) hist.push_back(ids[(size_t)base + t]);
            }
            if (phase_t) { HIPCHK(hipStreamSynchronize(s)); ph_prep += std::chrono::duration<double>(now_s() - p0).count(); }
            auto p1 = now_s();
            for (int il = 0; il < NBLK; ++il) {
                auto p2 = now_s();
                if (il == 1) {
                    if (g_dev_res && n >= 2) {
                        ple_insert_chunk_dev(B[1], st[1], bs[0].x, emb, n, s);
                        if (phase_t) HIPCHK(hipStreamSynchronize(s));
                        for (int t = 0; t < n; ++t) bs[(size_t)t].x_valid = true;
                        g_dev_x_valid = true;
                    } else {
                        for (int t = 0; t < n; ++t) {
                            bind_slot(t);
                            if (g_dev_res) xh_b[(size_t)t] = down(g_x, DIM);   // ple_insert reads it on the host
                            xh_b[(size_t)t] = ple_insert(B[1], st[1], xh_b[(size_t)t], emb[(size_t)t], s);
                            bs[(size_t)t].x_valid = false;
                        }
                    }
                    if (phase_t) ph_ple1 += std::chrono::duration<double>(now_s() - p2).count();
                }
                if (B[(size_t)il].attention) attn_block_b(B[(size_t)il], il, base, s);
                else                         gdn_block_b(B[(size_t)il], il, s);
                if (phase_t) ph_ple += std::chrono::duration<double>(now_s() - p2).count();
            }
            if (phase_t) { HIPCHK(hipStreamSynchronize(s)); ph_run += std::chrono::duration<double>(now_s() - p1).count(); }
        }
        if (phase_t) fprintf(stderr, "PHASE prep=%.1fms total=%.1fms ple1=%.1fms\n", ph_prep*1e3, ph_run*1e3, ph_ple1*1e3);
        g_prefill = false;
        t_prefill = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        bind_slot((size_t)(last_n - 1));                     // the last *processed* slot of the last chunk
        x = down(g_x, DIM);                                  // the last prompt token's residual
        head_forward(x, s);
        if (!verify.empty()) {
            verify_logits.resize((size_t)h_out.rows);
            HIPCHK(hipMemcpy(verify_logits.data(), g_head, sizeof(float) * verify_logits.size(),
                             hipMemcpyDeviceToHost));
        }
        int32_t a0 = 0;
        launch_argmax(g_head, g_tok_out, g_pv, g_pi, h_out.rows, s);
        HIPCHK(hipStreamSynchronize(s));
        HIPCHK(hipMemcpy(&a0, g_tok_out, sizeof(int), hipMemcpyDeviceToHost));
        next_token = a0;
        idx0 = (int)ids.size();
        printf("prefill: %zu prompt token(s) in %.3f s = **%.0f tok/s** (chunks of %d, one shared state)\n",
               ids.size(), t_prefill, (double)ids.size() / t_prefill, pre_n);
    }
    for (int idx = idx0;; ++idx) {
        const bool from_prompt = idx < (int)ids.size();
        if (!from_prompt && next_token < 0) break;
        const int32_t tokid = from_prompt ? ids[(size_t)idx] : next_token;
        if (from_prompt) x = embed_row(tokid);
        g_dev_x_valid = false;           // a new token starts from its own embedding, not g_x (R95)
        const std::vector<float> emb = ple_row(tokid, hist);      // 2176 B off the SSD, once a token
        if (trace && idx == 0) { trace_block = 0; trace_golden = &trace_g[0]; trace_token = idx; }
        else trace_block = -1;
        if (trace && from_prompt) {
            // the embedding and the engram row against the dump: a wrong gather looks exactly like a
            // wrong block, and one page of the file is cheaper to check than forty blocks
            const auto it = trace_g.begin()->second;
            auto cmp = [&](const char * name, const std::vector<float> & mine, size_t owner_off,
                           size_t stride) {
                auto g = it.find(name);
                if (g == it.end()) return;
                double mx = 0.0;
                for (size_t i = 0; i < owner_off; ++i)
                    mx = std::max(mx, (double)fabsf(mine[i] - g->second[idx * stride + i]));
                printf("  trace %-16s token %d max |d| %.3e\n", name, idx, mx);
            };
            cmp("model.input_embed", x, (size_t)NEMBD, (size_t)NEMBD);
            cmp("ple_embd", emb, (size_t)P.emb_len(), (size_t)P.emb_len());
        }
        hist.push_back(tokid);
        const auto t_step = std::chrono::steady_clock::now();
        for (int il = 0; il < NBLK; ++il) {
            if (il == 1) {
                if (g_dev_res) x = down(g_x, DIM);          // ple_insert reads it on the host
                x = ple_insert(B[1], st[1], x, emb, s);
                g_dev_x_valid = false;      // ple_insert returns a *host* vector; block 1 must upload it
            }
            ph_begin(B[(size_t)il].attention ? 1 : 0);
            if (B[(size_t)il].attention) x = attn_block(B[(size_t)il], st[(size_t)il], x, idx, s, nullptr);
            else x = gdn_block(B[(size_t)il], st[(size_t)il], x, idx, s);
            ph_end(B[(size_t)il].attention ? 1 : 0);
            if (trace && from_prompt && idx == 0 && il == trace_block) {
                trace_cmp("l_last-0", x, trace_token);
            }
        }
        ph_begin(4);
        if (g_dev_res) x = down(g_x, DIM);                  // the head reads its input on the host
        head_forward(x, s);
        ph_end(4);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_step).count();
        if (from_prompt) t_prefill += dt; else t_decode += dt;
        if (profile) { per_token.push_back(dt); ph_report(); }
        if (!verify.empty() && from_prompt && idx == (int)ids.size() - 1) {
            verify_logits.resize((size_t)h_out.rows);
            HIPCHK(hipMemcpy(verify_logits.data(), g_head, sizeof(float) * verify_logits.size(),
                             hipMemcpyDeviceToHost));
        }
        if (!logits_file.empty()) {
            // R89: the whole logit row per position, so two arms can be compared position by position
            // instead of at the one column a llama.cpp dump carries
            static FILE * lf = nullptr;
            static FILE * df = nullptr;
            if (!lf) {
                lf = fopen(logits_file.c_str(), "wb");
                df = fopen((logits_file + ".txt").c_str(), "w");
                if (!lf || !df) { fprintf(stderr, "cannot write %s\n", logits_file.c_str()); return 2; }
            }
            std::vector<float> row((size_t)h_out.rows);
            HIPCHK(hipMemcpy(row.data(), g_head, sizeof(float) * row.size(), hipMemcpyDeviceToHost));
            fwrite(row.data(), sizeof(float), row.size(), lf);
            fprintf(df, "%d %d\n", idx, (int)tokid);
            fflush(df);
        }
        int arg = 0;
        if (temp <= 0.f) {
            // greedy: the argmax is a kernel, so no 1 MB of logits crosses the bus at all
            launch_argmax(g_head, g_tok_out, g_pv, g_pi, h_out.rows, s);
            HIPCHK(hipStreamSynchronize(s));
            HIPCHK(hipMemcpy(&arg, g_tok_out, sizeof(int), hipMemcpyDeviceToHost));
        } else {
            arg = sample_host(down(g_head, (size_t)h_out.rows), temp, top_p, rng_state);
        }
        if (!from_prompt) {
            out_ids.push_back((int32_t)arg);
            ++produced;
            if (produced >= ntokens) break;
        }
        next_token = (int32_t)arg;
    }
    const double rate = produced > 0 ? produced / t_decode : 0.0;
    printf("\n%d token(s) in %.3f s of decode: **%.1f tok/s** (greedy, ctx %d)\n",
           produced, t_decode, rate, ctx);
    printf("  prefill %zu token(s) took %.3f s (%.0f tok/s), %s\n", ids.size(), t_prefill,
           ids.size() / (t_prefill + 1e-9),
          temp > 0 ? "sampled on the host (temperature/top-p)" : "greedy");
    if (profile && per_token.size() > 2) {
        std::vector<double> v(per_token.begin() + (long)ids.size(), per_token.end());
        std::sort(v.begin(), v.end());
        printf("  per-token: median %.2f ms, p90 %.2f ms, min %.2f, max %.2f (n=%zu)\n",
               v[v.size() / 2] * 1e3, v[(size_t)(v.size() * 0.9)] * 1e3, v[0] * 1e3, v.back() * 1e3, v.size());
    }
    if (g_dump_routing) {
        FILE * f = fopen(g_dump_path.c_str(), "w");
        if (!f) { fprintf(stderr, "cannot write %s\n", g_dump_path.c_str()); return 2; }
        for (int il = 0; il < NBLK; ++il)
            for (int e = 0; e < NEXP; ++e) {
                const uint32_t c = g_hits[(size_t)il * NEXP + (size_t)e];
                if (c) fprintf(f, "%d %d %u\n", il, e, c);
            }
        fclose(f);
        printf("  routing profile written to %s (%d rows)\n", g_dump_path.c_str(), NBLK);
    }
    if (g_margins && g_margin_n) {
        printf("  router boundary (8th vs 9th logit, %llu decisions): <1.0 %5.1f%%  <0.1 %5.1f%%  "
               "<0.01 %5.1f%%  <0.001 %5.1f%%  min %.2e\n",
               (unsigned long long)g_margin_n, 100.0 * g_m_1e0 / g_margin_n, 100.0 * g_m_1e1 / g_margin_n,
               100.0 * g_m_1e2 / g_margin_n, 100.0 * g_m_1e3 / g_margin_n, g_margin_min);
    }
    if (g_check_swiglu && g_sw_blocks)
        printf("  swiglu: device vs host, %ld blocks: %ld/%ld Q8 bytes and %ld/%ld scales differ, worst "
               "value |d| %.2e\n", g_sw_blocks, g_sw_q, g_sw_nq, g_sw_d, g_sw_nd, g_sw_maxd);
    printf("\ntext: %s\n", tok.decode(out_ids).c_str());
    if (no_gather) printf("  [--no-gather: the expert gather was skipped, the text above is stale]\n");
    printf("  expert gather: %.1f ms a token (%.0f%% of the step); the eight a block read %.2f GB a "
           "token from %s\n",
           1e3 * t_gather / std::max(1, produced + (int)ids.size()),
           100.0 * t_gather / (t_decode + t_prefill + 1e-9),
           40.0 * KTOP * (303104.0 + 303104.0 + 450560.0) / 1e9,
           arena_g[0].ok() ? "the arena (VRAM) where resident, the file where not" : "the file, PCIe");

    // ---- the correctness gate: the same golden rung 34 compares against
    if (!verify.empty()) {
        if (verify_logits.empty()) { fprintf(stderr, "no prompt logits captured\n"); return 2; }
        return verify_report(verify, verify_logits);
    }
    return 0;
}

static int verify_report(const std::string & vpath, const std::vector<float> & lg) {
    {
        auto G = load_golden(vpath.c_str());
        auto it = G.find("result_output");
        if (it == G.end()) { fprintf(stderr, "%s has no result_output\n", vpath.c_str()); return 2; }
        const auto want = it->second;
        // re-run the prompt (the loop above already advanced the caches, so this is a fresh context
        // only for the prompt's own last position: the check is that OUR ten-token chain's logits are
        // the harness's, and the loop that produced them was the runner's)
        double dmax = 0.0;
        for (size_t i = 0; i < lg.size() && i < want.size(); ++i)
            dmax = std::max(dmax, (double)fabsf(lg[i] - want[i]));
        auto logsoftmax = [](const std::vector<float> & v) {
            const double mx = *std::max_element(v.begin(), v.end());
            std::vector<double> e(v.size());
            double sum = 0.0;
            for (size_t i = 0; i < v.size(); ++i) { e[i] = exp((double)v[i] - mx); sum += e[i]; }
            for (double & y : e) y = log(y / sum);
            return e;
        };
        const auto lr = logsoftmax(want), lo = logsoftmax(lg);
        double kl = 0.0;
        for (size_t i = 0; i < lr.size(); ++i) kl += exp(lr[i]) * (lr[i] - lo[i]);
        const int ar = (int)(std::max_element(want.begin(), want.end()) - want.begin());
        const int ao = (int)(std::max_element(lg.begin(), lg.end()) - lg.begin());
        printf("\nverify (last position): argmax ours %d / ref %d, max |dlogit| %.3e, "
               "KL %.3e nats\n", ao, ar, dmax, kl);
        printf("  the harness's numbers were: argmax exact, KL 9.127e-03 nats (R76)\n");
        return (ao == ar && kl < 1.2e-2) ? 0 : 1;
    }
    return 0;
}
