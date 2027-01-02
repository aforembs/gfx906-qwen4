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
#include <cctype>
#include <climits>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <memory>
#include <atomic>
#include <csignal>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <dirent.h>
#include <errno.h>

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
#include "gfx906-qwen4/chat.hpp"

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
    // R150: the spare slots are a small LRU cache of recently missed experts, not scratch that is
    // cleared every token.  spare_expert[i] owns arena slot nres+i (-1 = empty); only arena_g's
    // metadata is used, the three packs keep their slot maps in lockstep.
    std::vector<int> spare_expert;
    std::vector<uint64_t> spare_age;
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
    A.spare_expert.assign((size_t)extra, -1);
    A.spare_age.assign((size_t)extra, 0);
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
    DT iq, ik;                                 // R135: QSA indexer q/k projections
    float * iq_norm = nullptr, * ik_norm = nullptr;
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
    b.attention = (il % 4 == 3) || (il == NBLK);   // block 40 is the full-attention MTP layer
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
        b.iq = stage_dt(name_of("indexer.q_proj.weight", il));
        b.ik = stage_dt(name_of("indexer.k_proj.weight", il));
        b.iq_norm = stage_f32(name_of("indexer.q_norm.weight", il));
        b.ik_norm = stage_f32(name_of("indexer.k_norm.weight", il));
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
    __half * ik_pool = nullptr;                    // R135: pooled indexer keys (128 halves a block)
    float * ik_ring = nullptr;                     // last 4 raw indexer keys, slot = pos & 3
    bool kv_host = false;                          // R154: kq/kd/vq/vd are pinned host memory
    // R154: direct-mapped hot block cache for host KV (only when kv_host); see hot_gather below.
    int hot_nb = 0;
    int * hot_tag = nullptr;
    int8_t * hot_kq = nullptr, * hot_vq = nullptr;
    __half * hot_kd = nullptr, * hot_vd = nullptr;
    // R154: VRAM mirror of the first min(cap,2048) cells so dense attention never reads host KV.
    int mir_cap = 0;
    int8_t * mir_kq = nullptr, * mir_vq = nullptr;
    __half * mir_kd = nullptr, * mir_vd = nullptr;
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
// R146: MTP head (block 40) + its nextn projection tensors.  The draft context has its own small
// attention cache (cap 64) and is reset per draft round; the trunk State is copied before verify.
static Block Bmtp;
static DT mtp_eh, mtp_hcdown, mtp_hcup;
static float * mtp_enorm = nullptr, * mtp_hnorm = nullptr, * mtp_hcnorm = nullptr;
static std::vector<float> mtp_enorm_h, mtp_hnorm_h;
static float * mtp_in_d = nullptr, * mtp_x_d = nullptr;
static int8_t * mtp_aq = nullptr;
static __half * mtp_ad = nullptr;
static std::vector<State> st_bak, mtp_state;
static int mtp_k = 0;
// R155: how many leading tokens are represented in mtp_state[NBLK]'s KV/indexer state (a snapshot
// can only carry the block-40 trailer when this equals the saved token count).
static int g_mtp_state_tokens = -1;
// R155: opt-in batched multi-sequence MTP verify in the server (extra per-pool recurrent backups).
static bool g_mtp_batch = getenv("GFX906_QWEN4_MTP_BATCH") != nullptr;
// R147: fast MTP verify rollback.  The verify chunk captures each GDN block's per-token inputs
// (qkvz, gate, beta) and the block-1 PLE ring per token; on a draft mismatch the GDN recurrence is
// replayed for the accepted prefix from the pre-verify state instead of re-running the 40-block
// trunk.  Attention KV cells of accepted tokens are already correct and stale cells past the prefix
// are overwritten before they are read.
static bool g_gdn_capture = false, g_verify_captured = false;
static float * g_cap_qkvz = nullptr, * g_cap_gs = nullptr, * g_cap_bs = nullptr;
// R155: capture rows for one verify pass (single-seq D<=4; server multi-seq verify total <= CAP_ROWS)
static constexpr int CAP_ROWS = 16, CAP_SEQ = 4;
static float * g_rep_qkv = nullptr, * g_rep_o = nullptr;
// R149: trunk attention indexer capture/rollback and Bmtp draft indexer replay.
static float * g_cap_ik = nullptr;        // [NBLK][4][128] raw trunk indexer keys
static float * g_cap_ring = nullptr;      // [NBLK][4][128] pre-verify ik_ring
static __half * g_cap_pool = nullptr;     // [NBLK][2][128] pre-verify pool entries
static float * g_rep_ik_raw = nullptr;    // [4][128] Bmtp accepted raw keys for replay
static std::vector<std::vector<std::vector<float>>> g_ring_hist;

// R154: host-resident KV tier for long contexts.  The QSA indexer only reads its 2051 selected cells
// per step (22.3 MB over 10 layers), so the full KV arrays can live in pinned host memory while the
// pooled indexer keys and GDN recurrence stay in VRAM.  That frees 2.85 GB per 256K slot for the
// expert arena and makes 128K/256K batch/server pools fit.  Device kernels access the pinned arrays
// directly (mapped host memory); auto-on at ctx >= 131072, overridable with GFX906_QWEN4_HOST_KV.
static bool g_host_kv = false;
// the bytes `state_init` will ask for, without asking for them (R105: the batch reserves its state before
// the arena decides how much it can hold)
static size_t state_bytes(const Block & b, int cap) {
    if (b.attention) {
        const size_t ncell = (size_t)NKVH * (size_t)cap * QNB;
        const int ns = cap <= 64 ? 4 : 16;
        const size_t nscr = (size_t)NQH * ns * (QD + 1) + (size_t)NQH * QD;
        const size_t npool = (size_t)(cap / 4 + 1) * 128;
        // R150: kq+vq is 2*ncell*QK8_0 and kd+vd is 2*ncell*__half (ncell already carries NKVH).
        // The old `4 * (...)` double-counted every KV state, which over-reserved server/batch pools.
        return 2 * (ncell * QK8_0 + ncell * sizeof(__half)) + 3 * nscr * sizeof(float) +
               npool * sizeof(__half) + 4 * 128 * sizeof(float);
    }
    return 2 * sizeof(float) * (size_t)D.conv_state_floats() + sizeof(float) * (size_t)D.state_floats();
}
static void * kv_alloc(size_t nbytes) {
    if (!g_host_kv) return dalloc_bytes(nbytes);
    void * p = nullptr;
    if (hipHostMalloc(&p, nbytes, hipHostMallocMapped) != hipSuccess || !p) {
        fprintf(stderr, "hipHostMalloc(%zu B) for host KV failed (R154)\n", nbytes);
        exit(3);
    }
    return p;
}
static int hot_cache_blocks(int cap) {
    const int want = std::min(4096, std::max(64, cap / 4));
    int nb = 1;
    while (nb * 2 <= want) nb *= 2;
    return nb;
}
static size_t hot_cache_bytes(int cap) {
    const size_t nb = (size_t)hot_cache_blocks(cap);
    const size_t per = (size_t)NKVH * 4 * (QNB * QK8_0 + QNB * sizeof(__half)) * 2;
    return nb * (per + sizeof(int));
}
static size_t state_vram_bytes(const Block & b, int cap, bool allow_hot = true) {
    if (b.attention && g_host_kv) {
        const int ns = cap <= 64 ? 4 : 16;
        const size_t nscr = (size_t)NQH * ns * (QD + 1) + (size_t)NQH * QD;
        const size_t npool = (size_t)(cap / 4 + 1) * 128;
        const size_t nmir = (size_t)std::min(cap, 2048);
        const size_t mir = (allow_hot && cap > 2048)
            ? 2 * ((size_t)NKVH * nmir * QNB * QK8_0 + (size_t)NKVH * nmir * QNB * sizeof(__half))
            : 0;
        return 3 * nscr * sizeof(float) + npool * sizeof(__half) + 4 * 128 * sizeof(float) +
               (allow_hot ? hot_cache_bytes(cap) : 0) + mir;
    }
    return state_bytes(b, cap);
}

static void state_init(State & S, const Block & b, int cap, hipStream_t s, bool allow_hot = true) {
    if (b.attention) {
        S.cap = cap;
        S.hot_nb = 0;
        if (g_host_kv && allow_hot) {
            S.hot_nb = hot_cache_blocks(cap);
            const size_t nb = (size_t)S.hot_nb;
            const size_t kb = (size_t)NKVH * 4 * QNB * QK8_0;
            const size_t db = (size_t)NKVH * 4 * QNB * sizeof(__half);
            S.hot_tag = (int *)dalloc_bytes(nb * sizeof(int));
            S.hot_kq = (int8_t *)dalloc_bytes(nb * kb);
            S.hot_vq = (int8_t *)dalloc_bytes(nb * kb);
            S.hot_kd = (__half *)dalloc_bytes(nb * db);
            S.hot_vd = (__half *)dalloc_bytes(nb * db);
            HIPCHK(hipMemset(S.hot_tag, 0xff, nb * sizeof(int)));
            if (cap > 2048) {
                S.mir_cap = 2048;
                const size_t mn = (size_t)NKVH * (size_t)S.mir_cap * QNB;
                S.mir_kq = (int8_t *)dalloc_bytes(mn * QK8_0);
                S.mir_vq = (int8_t *)dalloc_bytes(mn * QK8_0);
                S.mir_kd = (__half *)dalloc_bytes(mn * sizeof(__half));
                S.mir_vd = (__half *)dalloc_bytes(mn * sizeof(__half));
                HIPCHK(hipMemset(S.mir_kq, 0, mn * QK8_0));
                HIPCHK(hipMemset(S.mir_vq, 0, mn * QK8_0));
                HIPCHK(hipMemset(S.mir_kd, 0, mn * sizeof(__half)));
                HIPCHK(hipMemset(S.mir_vd, 0, mn * sizeof(__half)));
            }
        }
        const size_t ncell = (size_t)NKVH * cap * QNB;             // Q8 blocks in the cache
        S.kv_host = g_host_kv;
        S.kq = (int8_t *)kv_alloc(ncell * QK8_0);
        S.vq = (int8_t *)kv_alloc(ncell * QK8_0);
        S.kd = (__half *)kv_alloc(ncell * sizeof(__half));
        S.vd = (__half *)kv_alloc(ncell * sizeof(__half));
        // R115: the padded KV copies are gone -- the attention kernel reads the cache in place, so the
        // four `[kv][cell][block]` slabs it once duplicated are no longer allocated (that is 2 x ncell x
        // QK8_0 bytes of VRAM a sequence, which the second batch sequence used to need in full).
        // the split attention's per-(head,split) maxima, sums and accumulators: the kernels take the
        // same width the harness gives them (nsplit = 16 above 64 cells, 4 below -- R27)
        const int ns = cap <= 64 ? 4 : 16;
        const size_t nscr = (size_t)NQH * ns * (QD + 1) + (size_t)NQH * QD;
        S.pm = dnew(nscr); S.ps = dnew(nscr); S.pacc = dnew(nscr);
        if (S.kv_host) {
            memset(S.kq, 0, ncell * QK8_0); memset(S.vq, 0, ncell * QK8_0);
            memset(S.kd, 0, ncell * sizeof(__half)); memset(S.vd, 0, ncell * sizeof(__half));
        } else {
            HIPCHK(hipMemset(S.kq, 0, ncell * QK8_0));
            HIPCHK(hipMemset(S.kd, 0, ncell * sizeof(__half)));
        }
        const size_t npool = (size_t)(cap / 4 + 1) * 128;
        S.ik_pool = (__half *)dalloc_bytes(npool * sizeof(__half));
        S.ik_ring = dnew(4 * 128);
        HIPCHK(hipMemset(S.ik_pool, 0, npool * sizeof(__half)));
        HIPCHK(hipMemset(S.ik_ring, 0, sizeof(float) * 4 * 128));
    } else {
        S.cst[0] = dnew(D.conv_state_floats());
        S.cst[1] = dnew(D.conv_state_floats());
        S.ssm = dnew(D.state_floats());
        HIPCHK(hipMemset(S.cst[0], 0, sizeof(float) * D.conv_state_floats()));
        HIPCHK(hipMemset(S.cst[1], 0, sizeof(float) * D.conv_state_floats()));
        HIPCHK(hipMemset(S.ssm, 0, sizeof(float) * D.state_floats()));
    }
}

// Clear a State vector back to a fresh sequence (same zeros as state_init, no reallocation).
static void state_zero_st(std::vector<State> & states, hipStream_t s) {
    bool any_host = false;
    for (const State & S : states) any_host |= S.kv_host;
    if (any_host) HIPCHK(hipStreamSynchronize(s));
    for (int il = 0; il < NBLK; ++il) {
        State & S = states[(size_t)il];
        S.cur = 0;
        S.ring.clear();
        if (B[(size_t)il].attention) {
            const size_t ncell = (size_t)NKVH * (size_t)S.cap * QNB;
            if (S.kv_host) {
                memset(S.kq, 0, ncell * QK8_0); memset(S.vq, 0, ncell * QK8_0);
                memset(S.kd, 0, ncell * sizeof(__half)); memset(S.vd, 0, ncell * sizeof(__half));
            } else {
                hipMemsetAsync(S.kq, 0, ncell * QK8_0, s);
                hipMemsetAsync(S.kd, 0, ncell * sizeof(__half), s);
            }
            if (S.hot_nb) HIPCHK(hipMemset(S.hot_tag, 0xff, (size_t)S.hot_nb * sizeof(int)));
            if (S.mir_cap) {
                const size_t mn = (size_t)NKVH * (size_t)S.mir_cap * QNB;
                hipMemsetAsync(S.mir_kq, 0, mn * QK8_0, s);
                hipMemsetAsync(S.mir_vq, 0, mn * QK8_0, s);
                hipMemsetAsync(S.mir_kd, 0, mn * sizeof(__half), s);
                hipMemsetAsync(S.mir_vd, 0, mn * sizeof(__half), s);
            }
            const size_t npool = (size_t)(S.cap / 4 + 1) * 128;
            hipMemsetAsync(S.ik_pool, 0, npool * sizeof(__half), s);
            hipMemsetAsync(S.ik_ring, 0, sizeof(float) * 4 * 128, s);
        } else {
            hipMemsetAsync(S.cst[0], 0, sizeof(float) * D.conv_state_floats(), s);
            hipMemsetAsync(S.cst[1], 0, sizeof(float) * D.conv_state_floats(), s);
            hipMemsetAsync(S.ssm, 0, sizeof(float) * D.state_floats(), s);
        }
    }
    HIPCHK(hipStreamSynchronize(s));
}
static void state_zero(hipStream_t s) { state_zero_st(st, s); }

static void state_copy(State & d, const State & s, const Block & b, hipStream_t st) {
    if (b.attention) {
        const size_t ncell = (size_t)NKVH * (size_t)s.cap * QNB;
        if (d.kv_host || s.kv_host) HIPCHK(hipStreamSynchronize(st));
        auto cp = [&](void * dp, const void * sp, size_t n) {
            if (d.kv_host && s.kv_host) memcpy(dp, sp, n);
            else if (d.kv_host) HIPCHK(hipMemcpy(dp, sp, n, hipMemcpyDeviceToHost));
            else if (s.kv_host) HIPCHK(hipMemcpy(dp, sp, n, hipMemcpyHostToDevice));
            else HIPCHK(hipMemcpyAsync(dp, sp, n, hipMemcpyDeviceToDevice, st));
        };
        cp(d.kq, s.kq, ncell * QK8_0); cp(d.vq, s.vq, ncell * QK8_0);
        cp(d.kd, s.kd, ncell * sizeof(__half)); cp(d.vd, s.vd, ncell * sizeof(__half));
        d.kv_host = s.kv_host;
        const size_t npool = (size_t)(s.cap / 4 + 1) * 128;
        HIPCHK(hipMemcpyAsync(d.ik_pool, s.ik_pool, npool * sizeof(__half), hipMemcpyDeviceToDevice, st));
        HIPCHK(hipMemcpyAsync(d.ik_ring, s.ik_ring, (size_t)4 * 128 * sizeof(float), hipMemcpyDeviceToDevice, st));
    } else {
        HIPCHK(hipMemcpyAsync(d.cst[0], s.cst[0], sizeof(float) * D.conv_state_floats(), hipMemcpyDeviceToDevice, st));
        HIPCHK(hipMemcpyAsync(d.cst[1], s.cst[1], sizeof(float) * D.conv_state_floats(), hipMemcpyDeviceToDevice, st));
        HIPCHK(hipMemcpyAsync(d.ssm, s.ssm, sizeof(float) * D.state_floats(), hipMemcpyDeviceToDevice, st));
    }
    if (d.hot_nb) HIPCHK(hipMemset(d.hot_tag, 0xff, (size_t)d.hot_nb * sizeof(int)));
    if (d.mir_cap && s.mir_cap == d.mir_cap) {
        const size_t mn = (size_t)NKVH * (size_t)d.mir_cap * QNB;
        HIPCHK(hipMemcpyAsync(d.mir_kq, s.mir_kq, mn * QK8_0, hipMemcpyDeviceToDevice, st));
        HIPCHK(hipMemcpyAsync(d.mir_vq, s.mir_vq, mn * QK8_0, hipMemcpyDeviceToDevice, st));
        HIPCHK(hipMemcpyAsync(d.mir_kd, s.mir_kd, mn * sizeof(__half), hipMemcpyDeviceToDevice, st));
        HIPCHK(hipMemcpyAsync(d.mir_vd, s.mir_vd, mn * sizeof(__half), hipMemcpyDeviceToDevice, st));
    }
    d.cur = s.cur;
    d.ring = s.ring;
}
static void state_copy_all(std::vector<State> & d, const std::vector<State> & s, hipStream_t st) {
    for (int il = 0; il < NBLK; ++il) state_copy(d[(size_t)il], s[(size_t)il], B[(size_t)il], st);
    HIPCHK(hipStreamSynchronize(st));
}
// R148: MTP rollback only needs the GDN recurrent state; attention KV cells for the accepted prefix
// are already correct, and cells past the accepted prefix are overwritten before they are read.
static void state_copy_recurrent(std::vector<State> & d, const std::vector<State> & s,
                                 hipStream_t st) {
    for (int il = 0; il < NBLK; ++il)
        if (!B[(size_t)il].attention) state_copy(d[(size_t)il], s[(size_t)il], B[(size_t)il], st);
    HIPCHK(hipStreamSynchronize(st));
}
static void state_zero_one(State & S, const Block & b, hipStream_t s) {
    if (b.attention) {
        const size_t ncell = (size_t)NKVH * (size_t)S.cap * QNB;
        if (S.kv_host) {
            HIPCHK(hipStreamSynchronize(s));
            memset(S.kq, 0, ncell * QK8_0); memset(S.vq, 0, ncell * QK8_0);
            memset(S.kd, 0, ncell * sizeof(__half)); memset(S.vd, 0, ncell * sizeof(__half));
        } else {
            hipMemsetAsync(S.kq, 0, ncell * QK8_0, s);
            hipMemsetAsync(S.vq, 0, ncell * QK8_0, s);
            hipMemsetAsync(S.kd, 0, ncell * sizeof(__half), s);
            hipMemsetAsync(S.vd, 0, ncell * sizeof(__half), s);
        }
        if (S.hot_nb) HIPCHK(hipMemset(S.hot_tag, 0xff, (size_t)S.hot_nb * sizeof(int)));
        if (S.mir_cap) {
            const size_t mn = (size_t)NKVH * (size_t)S.mir_cap * QNB;
            hipMemsetAsync(S.mir_kq, 0, mn * QK8_0, s);
            hipMemsetAsync(S.mir_vq, 0, mn * QK8_0, s);
            hipMemsetAsync(S.mir_kd, 0, mn * sizeof(__half), s);
            hipMemsetAsync(S.mir_vd, 0, mn * sizeof(__half), s);
        }
        const size_t npool = (size_t)(S.cap / 4 + 1) * 128;
        hipMemsetAsync(S.ik_pool, 0, npool * sizeof(__half), s);
        hipMemsetAsync(S.ik_ring, 0, (size_t)4 * 128 * sizeof(float), s);
    } else {
        hipMemsetAsync(S.cst[0], 0, sizeof(float) * D.conv_state_floats(), s);
        hipMemsetAsync(S.cst[1], 0, sizeof(float) * D.conv_state_floats(), s);
        hipMemsetAsync(S.ssm, 0, sizeof(float) * D.state_floats(), s);
    }
    S.cur = 0;
    S.ring.clear();
}
static bool g_idx_on = false;

// ---------------------------------------------------------------- exact prefix-state cache
//
// R140: a session checkpoint.  Multi-turn coding runs resend the same growing prefix; saving the
// attention KV/Q8 cells, the GDN recurrence state, the indexer pool/ring and block 1's PLE conv ring
// lets the next run prefill only the suffix.  The file is tied to the context size (the KV cache's
// cell stride depends on `ctx`); token IDs are checked against the new prompt before anything is
// restored, and a non-prefix load is a clean miss (fresh prefill).  Greedy continuation is exact:
// the saved logits come from the saved residual, not recomputed from token IDs.
static constexpr char STATE_MAGIC[8] = {'Q','4','S','C','A','C','H','1'};
static constexpr uint32_t STATE_VERSION = 1;

static void cache_wr(FILE * f, const void * p, size_t n) {
    if (n && fwrite(p, 1, n, f) != n) { fprintf(stderr, "state cache: write failed\n"); exit(2); }
}
static void cache_wu32(FILE * f, uint32_t v) { cache_wr(f, &v, sizeof v); }
static bool cache_rr(FILE * f, void * p, size_t n) { return n == 0 || fread(p, 1, n, f) == n; }
static bool cache_ru32(FILE * f, uint32_t & v) { return cache_rr(f, &v, sizeof v); }

static void save_state_fp(FILE * f, int ctx, int pre_n_chunk,
                          const std::vector<int32_t> & toks,
                          const std::vector<float> & last_x, std::vector<State> & states,
                          hipStream_t s) {
    HIPCHK(hipStreamSynchronize(s));
    cache_wr(f, STATE_MAGIC, 8);
    cache_wu32(f, STATE_VERSION);
    cache_wu32(f, (uint32_t)ctx);
    cache_wu32(f, (uint32_t)NBLK);
    cache_wu32(f, (uint32_t)DIM);
    cache_wu32(f, (uint32_t)toks.size());
    cache_wu32(f, (uint32_t)(g_idx_on ? 1 : 0));
    cache_wu32(f, (uint32_t)pre_n_chunk);
    if (!toks.empty()) cache_wr(f, toks.data(), sizeof(int32_t) * toks.size());
    if (last_x.size() != (size_t)DIM) {
        fprintf(stderr, "state cache: internal error, last residual is %zu floats\n", last_x.size());
        exit(2);
    }
    cache_wr(f, last_x.data(), sizeof(float) * (size_t)DIM);
    const int N = (int)toks.size();
    const size_t nblk = QNB;
    const size_t cbytes = (size_t)N * nblk * QK8_0;
    const size_t dbytes = (size_t)N * nblk * sizeof(__half);
    std::vector<uint8_t> buf;
    auto put_dev = [&](const void * dp, size_t nbytes, bool host_src = false) {
        if (!nbytes) return;
        if (host_src) { cache_wr(f, dp, nbytes); return; }
        buf.resize(nbytes);
        HIPCHK(hipMemcpy(buf.data(), dp, nbytes, hipMemcpyDeviceToHost));
        cache_wr(f, buf.data(), nbytes);
    };
    for (int il = 0; il < NBLK; ++il) {
        State & S = states[(size_t)il];
        const bool at = B[(size_t)il].attention;
        cache_wu32(f, at ? 1u : 0u);
        cache_wu32(f, (uint32_t)S.cur);
        if (at) {
            const size_t cap = (size_t)S.cap;
            for (int kv = 0; kv < NKVH; ++kv) {
                put_dev(S.kq + ((size_t)kv * cap) * nblk * QK8_0, cbytes, S.kv_host);
                put_dev(S.vq + ((size_t)kv * cap) * nblk * QK8_0, cbytes, S.kv_host);
                put_dev(S.kd + ((size_t)kv * cap) * nblk, dbytes, S.kv_host);
                put_dev(S.vd + ((size_t)kv * cap) * nblk, dbytes, S.kv_host);
            }
            const size_t npool = (size_t)(N / 4) * 128;
            put_dev(S.ik_pool, npool * sizeof(__half));
            put_dev(S.ik_ring, (size_t)4 * 128 * sizeof(float));
        } else {
            put_dev(S.cst[0], (size_t)D.conv_state_floats() * sizeof(float));
            put_dev(S.cst[1], (size_t)D.conv_state_floats() * sizeof(float));
            put_dev(S.ssm, (size_t)D.state_floats() * sizeof(float));
        }
        cache_wu32(f, (uint32_t)S.ring.size());
        for (const auto & r : S.ring) {
            cache_wu32(f, (uint32_t)r.size());
            if (!r.empty()) cache_wr(f, r.data(), sizeof(float) * r.size());
        }
    }
    if (mtp_k > 0 && (int)mtp_state.size() > NBLK && g_mtp_state_tokens == N) {
        State & S = mtp_state[(size_t)NBLK];
        cache_wu32(f, 0x4d34304bu);                   // "M40K"
        cache_wu32(f, 1u);                            // an attention state
        cache_wu32(f, (uint32_t)S.cur);
        const size_t cap = (size_t)S.cap;
        for (int kv = 0; kv < NKVH; ++kv) {
            put_dev(S.kq + ((size_t)kv * cap) * nblk * QK8_0, cbytes, S.kv_host);
            put_dev(S.vq + ((size_t)kv * cap) * nblk * QK8_0, cbytes, S.kv_host);
            put_dev(S.kd + ((size_t)kv * cap) * nblk, dbytes, S.kv_host);
            put_dev(S.vd + ((size_t)kv * cap) * nblk, dbytes, S.kv_host);
        }
        const size_t npool = (size_t)(N / 4) * 128;
        put_dev(S.ik_pool, npool * sizeof(__half));
        put_dev(S.ik_ring, (size_t)4 * 128 * sizeof(float));
        cache_wu32(f, 0u);                            // no engram ring
    }
}
static void save_state_file(const char * path, int ctx, int pre_n_chunk,
                            const std::vector<int32_t> & toks,
                            const std::vector<float> & last_x, hipStream_t s) {
    FILE * f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "state cache: cannot write %s\n", path); exit(2); }
    save_state_fp(f, ctx, pre_n_chunk, toks, last_x, st, s);
    if (fclose(f) != 0) { fprintf(stderr, "state cache: close failed for %s\n", path); exit(2); }
}
static void serialize_state_st(int ctx, int pre_n_chunk, const std::vector<int32_t> & toks,
                               const std::vector<float> & last_x, std::vector<State> & states,
                               std::vector<uint8_t> & out, hipStream_t s,
                               State * mtpS = nullptr, int mtp_valid = -1) {
    HIPCHK(hipStreamSynchronize(s));
    out.clear();
    auto wr = [&](const void * p, size_t n) {
        if (!n) return;
        size_t pos = out.size();
        out.resize(pos + n);
        memcpy(out.data() + pos, p, n);
    };
    auto wu32 = [&](uint32_t v) { wr(&v, 4); };
    const int N = (int)toks.size();
    const size_t nblk = QNB;
    const size_t cbytes = (size_t)N * nblk * QK8_0;
    const size_t dbytes = (size_t)N * nblk * sizeof(__half);
    const size_t gdn_bytes = (2 * (size_t)D.conv_state_floats() + (size_t)D.state_floats()) * sizeof(float);
    size_t total = 8 + 7 * 4 + (size_t)N * 4 + (size_t)DIM * 4;
    State * mtp_src = mtpS;
    if (!mtp_src && mtp_k > 0 && (int)mtp_state.size() > NBLK) mtp_src = &mtp_state[(size_t)NBLK];
    const int mtp_valid_n = mtpS ? mtp_valid : g_mtp_state_tokens;
    const bool put_mtp = mtp_src && mtp_valid_n == N;
    if (put_mtp) total += 4 + 8 + (size_t)NKVH * (2 * cbytes + 2 * dbytes) +
                           (size_t)(N / 4) * 128 * sizeof(__half) + (size_t)4 * 128 * sizeof(float) + 4;
    for (int il = 0; il < NBLK; ++il) {
        total += 8;
        if (B[(size_t)il].attention) {
            total += (size_t)NKVH * (2 * cbytes + 2 * dbytes);
            total += (size_t)(N / 4) * 128 * sizeof(__half);
            total += (size_t)4 * 128 * sizeof(float);
        } else {
            total += gdn_bytes;
        }
        const State & S = states[(size_t)il];
        total += 4;
        for (const auto & r : S.ring) total += 4 + r.size() * sizeof(float);
    }
    out.clear();
    out.reserve(total);
    auto put_dev = [&](const void * dp, size_t n, bool host_src = false) {
        if (!n) return;
        size_t pos = out.size();
        out.resize(pos + n);
        if (host_src) memcpy(out.data() + pos, dp, n);
        else HIPCHK(hipMemcpyAsync(out.data() + pos, dp, n, hipMemcpyDeviceToHost, s));
    };
    wr(STATE_MAGIC, 8);
    wu32(STATE_VERSION);
    wu32((uint32_t)ctx);
    wu32((uint32_t)NBLK);
    wu32((uint32_t)DIM);
    wu32((uint32_t)toks.size());
    wu32((uint32_t)(g_idx_on ? 1 : 0));
    wu32((uint32_t)pre_n_chunk);
    if (!toks.empty()) wr(toks.data(), sizeof(int32_t) * toks.size());
    if (last_x.size() != (size_t)DIM) {
        fprintf(stderr, "state cache: internal error, last residual is %zu floats\n", last_x.size());
        exit(2);
    }
    wr(last_x.data(), sizeof(float) * (size_t)DIM);
    for (int il = 0; il < NBLK; ++il) {
        State & S = states[(size_t)il];
        const bool at = B[(size_t)il].attention;
        wu32(at ? 1u : 0u);
        wu32((uint32_t)S.cur);
        if (at) {
            const size_t cap = (size_t)S.cap;
            for (int kv = 0; kv < NKVH; ++kv) {
                put_dev(S.kq + ((size_t)kv * cap) * nblk * QK8_0, cbytes, S.kv_host);
                put_dev(S.vq + ((size_t)kv * cap) * nblk * QK8_0, cbytes, S.kv_host);
                put_dev(S.kd + ((size_t)kv * cap) * nblk, dbytes, S.kv_host);
                put_dev(S.vd + ((size_t)kv * cap) * nblk, dbytes, S.kv_host);
            }
            const size_t npool = (size_t)(N / 4) * 128;
            put_dev(S.ik_pool, npool * sizeof(__half));
            put_dev(S.ik_ring, (size_t)4 * 128 * sizeof(float));
        } else {
            put_dev(S.cst[0], (size_t)D.conv_state_floats() * sizeof(float));
            put_dev(S.cst[1], (size_t)D.conv_state_floats() * sizeof(float));
            put_dev(S.ssm, (size_t)D.state_floats() * sizeof(float));
        }
        wu32((uint32_t)S.ring.size());
        for (const auto & r : S.ring) {
            wu32((uint32_t)r.size());
            if (!r.empty()) wr(r.data(), sizeof(float) * r.size());
        }
    }
    if (put_mtp) {
        State & S = *mtp_src;
        wu32(0x4d34304bu);
        wu32(1u);
        wu32((uint32_t)S.cur);
        const size_t cap = (size_t)S.cap;
        for (int kv = 0; kv < NKVH; ++kv) {
            put_dev(S.kq + ((size_t)kv * cap) * nblk * QK8_0, cbytes, S.kv_host);
            put_dev(S.vq + ((size_t)kv * cap) * nblk * QK8_0, cbytes, S.kv_host);
            put_dev(S.kd + ((size_t)kv * cap) * nblk, dbytes, S.kv_host);
            put_dev(S.vd + ((size_t)kv * cap) * nblk, dbytes, S.kv_host);
        }
        const size_t npool = (size_t)(N / 4) * 128;
        put_dev(S.ik_pool, npool * sizeof(__half));
        put_dev(S.ik_ring, (size_t)4 * 128 * sizeof(float));
        wu32(0u);
    }
    HIPCHK(hipStreamSynchronize(s));
    if (out.size() != total) {
        fprintf(stderr, "state cache: internal size mismatch (%zu != %zu)\n", out.size(), total);
        exit(2);
    }
}
static void serialize_state(int ctx, int pre_n_chunk, const std::vector<int32_t> & toks,
                            const std::vector<float> & last_x, std::vector<uint8_t> & out,
                            hipStream_t s) {
    serialize_state_st(ctx, pre_n_chunk, toks, last_x, st, out, s);
}

// Returns true when the file held a matching prefix and its state was restored.  A valid file whose
// token list is not a prefix of `prompt` is a miss (returns false, no device state touched).
static bool load_state_fp(FILE * f, const char * path, int ctx, int pre_n_chunk,
                          const std::vector<int32_t> & prompt,
                          std::vector<int32_t> & cached_toks, std::vector<float> & cached_x,
                          std::vector<State> & states, hipStream_t s, bool verbose,
                          State * mtpS = nullptr) {
    char magic[8];
    uint32_t ver = 0, fctx = 0, fnblk = 0, fdim = 0, nt = 0, fidx = 0, fpre = 0;
    if (!cache_rr(f, magic, 8) || memcmp(magic, STATE_MAGIC, 8) != 0 ||
        !cache_ru32(f, ver) || !cache_ru32(f, fctx) || !cache_ru32(f, fnblk) ||
        !cache_ru32(f, fdim) || !cache_ru32(f, nt) || !cache_ru32(f, fidx) ||
        !cache_ru32(f, fpre)) {
        fprintf(stderr, "state cache: bad header in %s\n", path); exit(2);
    }
    if (ver != STATE_VERSION || (int)fctx != ctx || fnblk != (uint32_t)NBLK || fdim != (uint32_t)DIM ||
        (int)fpre != pre_n_chunk) {
        if (verbose) fprintf(stderr, "state cache: %s is ctx %u / nblk %u / dim %u / chunk %u, this run is ctx %d / "
                        "chunk %d\n", path, fctx, fnblk, fdim, fpre, ctx, pre_n_chunk);
        return false;
    }
    if (nt > (uint32_t)ctx || nt > (uint32_t)prompt.size()) { return false; }
    std::vector<int32_t> toks((size_t)nt);
    if (nt && !cache_rr(f, toks.data(), sizeof(int32_t) * (size_t)nt)) {
        fprintf(stderr, "state cache: truncated token list in %s\n", path); exit(2);
    }
    bool prefix = true;
    for (uint32_t i = 0; i < nt; ++i)
        if (toks[(size_t)i] != prompt[(size_t)i]) { prefix = false; break; }
    if (!prefix) {
        if (verbose) printf("state cache: %s miss (tokens are not a prefix of this prompt); starting fresh\n", path);
        return false;
    }
    if (g_idx_on && !fidx) {
        if (verbose) printf("state cache: %s miss (saved without the indexer state); starting fresh\n", path);
        return false;
    }
    cached_x.resize((size_t)DIM);
    if (!cache_rr(f, cached_x.data(), sizeof(float) * (size_t)DIM)) {
        fprintf(stderr, "state cache: truncated residual in %s\n", path); exit(2);
    }
    HIPCHK(hipStreamSynchronize(s));
    std::vector<uint8_t> buf;
    auto get_dev = [&](void * dp, size_t nbytes, bool host_dst = false) -> bool {
        if (!nbytes) return true;
        if (host_dst) {
            if (!cache_rr(f, dp, nbytes)) return false;
            return true;
        }
        buf.resize(nbytes);
        if (!cache_rr(f, buf.data(), nbytes)) return false;
        HIPCHK(hipMemcpy(dp, buf.data(), nbytes, hipMemcpyHostToDevice));
        return true;
    };
    const int N = (int)nt;
    const size_t nblk = QNB;
    const size_t cbytes = (size_t)N * nblk * QK8_0;
    const size_t dbytes = (size_t)N * nblk * sizeof(__half);
    bool ok = true;
    for (int il = 0; il < NBLK && ok; ++il) {
        State & S = states[(size_t)il];
        uint32_t kind = 0, cur = 0;
        if (!cache_ru32(f, kind) || !cache_ru32(f, cur) || ((kind != 0) != B[(size_t)il].attention)) {
            ok = false; break;
        }
        S.cur = (int)cur;
        if (kind) {
            const size_t cap = (size_t)S.cap;
            for (int kv = 0; kv < NKVH && ok; ++kv) {
                ok = get_dev(S.kq + ((size_t)kv * cap) * nblk * QK8_0, cbytes, S.kv_host) &&
                     get_dev(S.vq + ((size_t)kv * cap) * nblk * QK8_0, cbytes, S.kv_host) &&
                     get_dev(S.kd + ((size_t)kv * cap) * nblk, dbytes, S.kv_host) &&
                     get_dev(S.vd + ((size_t)kv * cap) * nblk, dbytes, S.kv_host);
            }
            const size_t npool = (size_t)(N / 4) * 128;
            ok = ok && get_dev(S.ik_pool, npool * sizeof(__half)) &&
                 get_dev(S.ik_ring, (size_t)4 * 128 * sizeof(float));
            if (ok && S.hot_nb) HIPCHK(hipMemset(S.hot_tag, 0xff, (size_t)S.hot_nb * sizeof(int)));
            if (ok && S.mir_cap) {
                const int nm = std::min(N, S.mir_cap);
                if (nm > 0) {
                    for (int kv = 0; kv < NKVH; ++kv) {
                        HIPCHK(hipMemcpy(S.mir_kq + ((size_t)kv * S.mir_cap) * nblk * QK8_0,
                                         S.kq + ((size_t)kv * (size_t)S.cap) * nblk * QK8_0,
                                         (size_t)nm * nblk * QK8_0, hipMemcpyHostToDevice));
                        HIPCHK(hipMemcpy(S.mir_vq + ((size_t)kv * S.mir_cap) * nblk * QK8_0,
                                         S.vq + ((size_t)kv * (size_t)S.cap) * nblk * QK8_0,
                                         (size_t)nm * nblk * QK8_0, hipMemcpyHostToDevice));
                        HIPCHK(hipMemcpy(S.mir_kd + ((size_t)kv * S.mir_cap) * nblk,
                                         S.kd + ((size_t)kv * (size_t)S.cap) * nblk,
                                         (size_t)nm * nblk * sizeof(__half), hipMemcpyHostToDevice));
                        HIPCHK(hipMemcpy(S.mir_vd + ((size_t)kv * S.mir_cap) * nblk,
                                         S.vd + ((size_t)kv * (size_t)S.cap) * nblk,
                                         (size_t)nm * nblk * sizeof(__half), hipMemcpyHostToDevice));
                    }
                }
            }
        } else {
            ok = get_dev(S.cst[0], (size_t)D.conv_state_floats() * sizeof(float)) &&
                 get_dev(S.cst[1], (size_t)D.conv_state_floats() * sizeof(float)) &&
                 get_dev(S.ssm, (size_t)D.state_floats() * sizeof(float));
        }
        uint32_t nr = 0;
        ok = ok && cache_ru32(f, nr);
        if (ok) S.ring.assign(nr, {});
        for (uint32_t j = 0; j < nr && ok; ++j) {
            uint32_t len = 0;
            ok = cache_ru32(f, len);
            if (!ok) break;
            S.ring[j].resize(len);
            if (len) ok = cache_rr(f, S.ring[j].data(), sizeof(float) * len);
        }
    }
    if (!ok) { fprintf(stderr, "state cache: truncated state in %s\n", path); exit(2); }
    State * mtp_dst = mtpS;
    const bool mtp_required = (mtpS != nullptr);
    if (!mtp_dst && mtp_k > 0 && (int)mtp_state.size() > NBLK) mtp_dst = &mtp_state[(size_t)NBLK];
    if (mtp_dst) {
        // R155: an MTP run needs the block-40 KV/indexer state to resume exactly; a file saved without
        // it is a clean miss (a rebuild from scratch, never a half-restored draft state).
        uint32_t mg = 0, kind = 0, cur = 0;
        if (!cache_ru32(f, mg) || mg != 0x4d34304bu ||
            !cache_ru32(f, kind) || kind != 1u || !cache_ru32(f, cur)) {
            if (verbose) printf("state cache: %s has no block-40 state; starting fresh\n", path);
            if (mtp_required || mtp_dst == &mtp_state[(size_t)NBLK]) return false;
            mtp_dst = nullptr;
        }
        if (!mtp_dst) goto mtp_done;
        {
        State & S = *mtp_dst;
        if ((int)S.cap != ctx) return false;
        S.cur = (int)cur;
        const size_t cap = (size_t)S.cap;
        for (int kv = 0; kv < NKVH && ok; ++kv) {
            ok = get_dev(S.kq + ((size_t)kv * cap) * nblk * QK8_0, cbytes, S.kv_host) &&
                 get_dev(S.vq + ((size_t)kv * cap) * nblk * QK8_0, cbytes, S.kv_host) &&
                 get_dev(S.kd + ((size_t)kv * cap) * nblk, dbytes, S.kv_host) &&
                 get_dev(S.vd + ((size_t)kv * cap) * nblk, dbytes, S.kv_host);
        }
        const size_t npool = (size_t)(N / 4) * 128;
        ok = ok && get_dev(S.ik_pool, npool * sizeof(__half)) &&
             get_dev(S.ik_ring, (size_t)4 * 128 * sizeof(float));
        uint32_t nr = 0;
        ok = ok && cache_ru32(f, nr);
        if (!ok) { fprintf(stderr, "state cache: truncated block-40 state in %s\n", path); exit(2); }
        S.ring.assign(nr, {});
        for (uint32_t j = 0; j < nr && ok; ++j) {
            uint32_t len = 0;
            ok = cache_ru32(f, len);
            if (!ok) break;
            S.ring[j].resize(len);
            if (len) ok = cache_rr(f, S.ring[j].data(), sizeof(float) * len);
        }
        if (!ok) { fprintf(stderr, "state cache: truncated block-40 state in %s\n", path); exit(2); }
        if (mtp_dst == &mtp_state[(size_t)NBLK]) g_mtp_state_tokens = N;
        }
    }
mtp_done:
    HIPCHK(hipStreamSynchronize(s));
    cached_toks.swap(toks);
    return true;
}

static bool load_state_file(const char * path, int ctx, int pre_n_chunk,
                            const std::vector<int32_t> & prompt,
                            std::vector<int32_t> & cached_toks, std::vector<float> & cached_x,
                            hipStream_t s) {
    FILE * f = fopen(path, "rb");
    if (!f) {
        printf("state cache: %s not found; starting fresh\n", path);
        return false;
    }
    bool hit = load_state_fp(f, path, ctx, pre_n_chunk, prompt, cached_toks, cached_x, st, s, true);
    fclose(f);
    return hit;
}
static bool deserialize_state(const std::vector<uint8_t> & bytes, int ctx, int pre_n_chunk,
                              const std::vector<int32_t> & prompt,
                              std::vector<int32_t> & cached_toks, std::vector<float> & cached_x,
                              hipStream_t s) {
    if (bytes.empty()) return false;
    FILE * f = fmemopen((void *)bytes.data(), bytes.size(), "rb");
    if (!f) return false;
    bool hit = load_state_fp(f, "<memory>", ctx, pre_n_chunk, prompt, cached_toks, cached_x, st, s, false);
    fclose(f);
    return hit;
}
static bool deserialize_state_st(const std::vector<uint8_t> & bytes, int ctx, int pre_n_chunk,
                                 const std::vector<int32_t> & prompt,
                                 std::vector<int32_t> & cached_toks, std::vector<float> & cached_x,
                                 std::vector<State> & states, hipStream_t s,
                                 State * mtpS = nullptr) {
    if (bytes.empty()) return false;
    FILE * f = fmemopen((void *)bytes.data(), bytes.size(), "rb");
    if (!f) return false;
    bool hit = load_state_fp(f, "<memory>", ctx, pre_n_chunk, prompt, cached_toks, cached_x,
                             states, s, false, mtpS);
    fclose(f);
    return hit;
}

// ---------------------------------------------------------------- the workspace

// R135: QSA indexer scratch.  `g_idx_score` is [chunk tokens][max pooled blocks]; the rest is at most
// 256 tokens of selection lists or one pool block of 128 floats.
static float * g_iq = nullptr, * g_iqn = nullptr, * g_ik = nullptr;
static int * g_itop = nullptr, * g_isel = nullptr;
// R154: compact VRAM selection buffers and identity list for the host-KV hot cache path.
static int * g_hot_ident = nullptr;
static int8_t * g_hot_kq = nullptr, * g_hot_vq = nullptr;
static __half * g_hot_kd = nullptr, * g_hot_vd = nullptr;
static float * g_idx_ptmp = nullptr, * g_idx_ptmp2 = nullptr, * g_idx_score = nullptr;
static int * g_idx_topk_scratch = nullptr;
static int g_idx_max_pool = 0;
// R155: single-token decode topology.  The fused single-block top-k is one CU and costs ~680 us a layer at
// 256K pools; the multi-block top-k + 512-index sort gives the identical ascending list in ~63 us.  Keep
// the fused kernel for prefill chunks (one block per token fills the card) and tiny pools.
static inline void launch_qsa_topk_any(const float * score, int * top, int T0, int max_pool, int ntok,
                                       hipStream_t s, int max_npool) {
    const int n_pool = (T0 + 1) / 4;
    if (ntok == 1 && n_pool >= 512 && g_idx_topk_scratch) {
        launch_qsa_topk_sorted(score, n_pool, 512, top, g_idx_topk_scratch, s);
    } else {
        launch_qsa_topk_fused(score, top, T0, max_pool, ntok, s, max_npool);
    }
}

static float * g_x, * g_cur, * g_xn, * g_gate, * g_mixed, * g_qkvz, * g_ba, * g_gs, * g_bs, * g_qkv;
static float * g_o, * g_fin, * g_attn, * g_qg, * g_qr, * g_qnr, * g_kf, * g_knr, * g_vf, * g_pre;
static kv_job * g_kvjobs = nullptr;                 // R118: a chunk's cell writes, one job a token
static kv_job * g_kvjobs_m = nullptr;               // R154: mirror copies of the sub-2048 prefix cells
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
static int * g_tok_out, * g_hc_ctr;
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
    g_iq = F(512); g_iqn = F(512); g_ik = F(128);
    g_itop = (int *)dalloc_bytes(sizeof(int) * 512);
    g_isel = (int *)dalloc_bytes(sizeof(int) * 2051);
    if (g_host_kv) {
        const int nsel = 2051;
        g_hot_ident = (int *)dalloc_bytes(sizeof(int) * (size_t)nsel);
        std::vector<int> hident((size_t)nsel);
        for (int i = 0; i < nsel; ++i) hident[(size_t)i] = i;
        upv(hident.data(), g_hot_ident, sizeof(int) * (size_t)nsel);
        const size_t kvc = (size_t)NKVH * (size_t)nsel * QNB * QK8_0;
        const size_t kdc = (size_t)NKVH * (size_t)nsel * QNB * sizeof(__half);
        g_hot_kq = (int8_t *)dalloc_bytes(kvc);
        g_hot_vq = (int8_t *)dalloc_bytes(kvc);
        g_hot_kd = (__half *)dalloc_bytes(kdc);
        g_hot_vd = (__half *)dalloc_bytes(kdc);
    }
    g_idx_ptmp = F(64 * 128); g_idx_ptmp2 = F(64 * 128);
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
    int *tok_out, *d_perm, *hc_ctr;
    int2 *assign, *d_as_g, *d_as_d, *d_as_a, *d_as_b;
    // R120: the attention block's per-token scratch when the chunk's attention is one launch.  A prefill
    // chunk shares one `State` (its tokens are one sequence), so `S.pacc` would be the same buffer for
    // every token in the grid; these are the stacks it needs instead -- `NQH*16` and `NQH*16*QD` a token.
    float *att_pm, *att_ps, *att_pacc;
    float *iq, *iqn, *ik;                     // R135: indexer q / normed-rotated q / raw k stacks
    int *itop, *isel;
    int8_t *aq, *aq2, *daq, *shq, *woq;
    __half *ad, *ad2, *dad, *shd, *wod;
    uint8_t *sg, *su, *sd;
    bool x_valid;
};
static int g_nb = 1;
static bool g_prefill = false;
// R143: multi-sequence chunked prefill/decode.  A chunk mixes tokens from up to 4 sequences; slots
// are grouped contiguously per sequence, and every per-token state lookup/position comes from these
// maps instead of the single-sequence `g_prefill` shim.
static bool g_mchunk = false;
static int g_slot_seq[256];
static int g_slot_pos[256];
static int g_seq_off[4], g_seq_n[4];
static int g_num_seq = 0;
static std::vector<State> * g_mst[4] = {nullptr, nullptr, nullptr, nullptr};
static int * g_moe_order = nullptr;
static int * g_moe_off = nullptr;
static int2 * g_moe_gdesc = nullptr;
static int * g_moe_ng = nullptr;
static int * g_moe_order8 = nullptr, * g_moe_off8 = nullptr, * g_moe_ng8 = nullptr;
static int2 * g_moe_gdesc8 = nullptr;
static int group_g_for_type(uint32_t type) {
    switch (type) {
        case GGML_TYPE_IQ3_S:   return gfx906_qwen4::moe_group_g_iq3s;
        case GGML_TYPE_IQ2_S:   return gfx906_qwen4::moe_group_g_iq2s;
        case GGML_TYPE_IQ2_XXS: return gfx906_qwen4::moe_group_g_iq2xxs;
        case GGML_TYPE_IQ2_XS:  return gfx906_qwen4::moe_group_g_iq2xs;
        case GGML_TYPE_IQ3_XXS: return gfx906_qwen4::moe_group_g_iq3xxs;
        default:                return 4;
    }
}
static std::vector<BSlice> bs;
static std::vector<std::vector<State>> stb;      // [token][block]
static std::vector<std::vector<float>> xh_b;     // per-token host residual
static std::vector<float> ffn_half(Block & b, const std::vector<float> & cur, int * topk_out, hipStream_t s,
                                   const float * post_out = nullptr);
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
#define SINT(f, len) do { int * q_ = (int *)dalloc_bytes(sizeof(int) * (size_t)g_nb * (size_t)(len)); \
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
    SF(iq, 512); SF(iqn, 512); SF(ik, 128); SINT(itop, 512); SINT(isel, 2051);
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
    g_kvjobs_m = (kv_job *)dalloc_bytes(sizeof(kv_job) * (size_t)g_nb);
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
        // R137: hybrid staging slabs are only read by the host FFN path (`!g_dev_chain`); the device
        // chain gathers misses into the arena's spare slabs and processes its per-token calls serially,
        // so a 256-token chunk no longer needs a 3 GB per-token copy there.  That allocation was what
        // stopped `--prefill-chunk 256` from fitting beside a hybrid arena at 128K/256K (R136).
        const size_t slab = (size_t)KTOP * 512 * 1024;
        const size_t nsl = (g_dev_ffn_ok || g_dev_chain) ? 1 : (size_t)g_nb;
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
        if (!g_moe_order8) g_moe_order8 = (int *)dalloc_bytes(sizeof(int) * (size_t)g_nb * KTOP);
        if (!g_moe_off8) g_moe_off8 = (int *)dalloc_bytes(sizeof(int) * (NEXP + 1));
        if (!g_moe_gdesc8) g_moe_gdesc8 = (int2 *)dalloc_bytes(sizeof(int2) * (size_t)g_nb * KTOP);
        if (!g_moe_ng8) g_moe_ng8 = (int *)dalloc_bytes(sizeof(int));
    }
    for (int t_ = 0; t_ < g_nb; ++t_) {
        int * tk = (int *)dalloc_bytes(sizeof(int));
        int * dp = (int *)dalloc_bytes(sizeof(int) * KTOP);
        int * hc = (int *)dalloc_bytes(sizeof(int));
        HIPCHK(hipMemset(hc, 0, sizeof(int)));
        bs[(size_t)t_].tok_out = tk;
        bs[(size_t)t_].d_perm = dp;
        bs[(size_t)t_].hc_ctr = hc;
        bs[(size_t)t_].x_valid = false;
    }
#undef SF
#undef SI
#undef SH
#undef SB
#undef S2
#undef SINT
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
    g_iq = b.iq; g_iqn = b.iqn; g_ik = b.ik; g_itop = b.itop; g_isel = b.isel;
    g_router_act = b.router_act; g_tok_out = b.tok_out; g_d_perm = b.d_perm; g_hc_ctr = b.hc_ctr;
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
// R147: MTP verification must reproduce the single-token greedy arithmetic bit for bit.  K-split
// reductions (hc_split, depth >= 4) and grouped MoE kernels re-associate the sum, so the verify chunk
// turns them off and uses the same per-row order as decode.
static bool g_exact_chunk = false;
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
        if (!g_exact_chunk && g_hc_split && g_lpr_gemv && w.rows <= 320 && nblk >= 64) {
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
    if (!g_exact_chunk && g_hc_split && g_lpr_gemv && w.rows <= 320 && nblk >= 64) {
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
    if (g_mchunk) return (*g_mst[g_slot_seq[t]])[(size_t)il];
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

// R158: the single-token version of gemv_multi.  It must not switch on the global `g_nb`: after
// `--prefill-chunk 64` the prefill loop can leave `g_nb` at the last chunk's size (2, 4, ...), and the
// batch arm would read uninitialised activation rows.  BATCH 1 with the deep LPR=WAVE kernel is
// bit-identical to `gemv_dev` (R108/R114) so this is only a launch fusion, not an arithmetic change.
template <int NJOB>
static void gemv_multi1(const DT * const w[NJOB], const int8_t * aq, const __half * ad,
                        float * const out[NJOB], hipStream_t s) {
    const int nblk = w[0]->nblk;
    const void * wq[NJOB];
    const void * wd[NJOB];
    float * oo[NJOB];
    int M[NJOB];
    for (int j = 0; j < NJOB; ++j) {
        wq[j] = w[j]->q; wd[j] = w[j]->d; M[j] = w[j]->rows; oo[j] = out[j];
        if (w[j]->nblk != nblk) { fprintf(stderr, "gemv_multi1: nblk mismatch\n"); abort(); }
    }
    gemv_note(*w[0], 1);
    launch_gemv_soa_deep_multi<1, true, NJOB>(wq, wd, aq, ad, oo, M, nblk, s);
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
            const int use = rem >= 32 ? 32 : rem >= 16 ? 16 : rem >= 8 ? 8 :
                            rem >= 4 ? 4 : rem >= 2 ? 2 : 1;
            const int8_t * aqt = aq + (size_t)t * 64 * QK8_0;
            const __half * adt = ad + (size_t)t * 64;
            float * ot = out + (size_t)t * (size_t)w.rows;
            switch (use) {
                case 32: launch_gemv_q8_exact_batch64<32>(w.q, w.d, aqt, adt, ot, w.rows, s); break;
                case 16: launch_gemv_q8_exact_batch64<16>(w.q, w.d, aqt, adt, ot, w.rows, s); break;
                case 8:  launch_gemv_q8_exact_batch64<8>(w.q, w.d, aqt, adt, ot, w.rows, s); break;
                case 4:  launch_gemv_q8_exact_batch64<4>(w.q, w.d, aqt, adt, ot, w.rows, s); break;
                case 2:  launch_gemv_q8_exact_batch64<2>(w.q, w.d, aqt, adt, ot, w.rows, s); break;
                default: launch_gemv_q8_exact_batch64<1>(w.q, w.d, aqt, adt, ot, w.rows, s); break;
            }
            t += use;
        }
        return;
    }
    for (int t = 0; t < n; ) {
        const int rem = n - t;
        const int use = rem >= 8 ? 8 : (rem >= 4 ? 4 : (rem >= 2 ? 2 : 1));
        const int8_t * aqt = aq + (size_t)t * w.nblk * QK8_0;
        const __half * adt = ad + (size_t)t * w.nblk;
        float * ot = out + (size_t)t * (size_t)w.rows;
        if (use == 1) launch_gemv_soa_deep<1, true>(w.q, w.d, aqt, adt, ot, (int)w.rows, w.nblk, s);
        else gemv_b_exact_chunk(w, aqt, adt, ot, n, use, s);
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
    gemv_note(w, 1);                                  // R158: decode path was invisible to GFX906_QWEN4_GEMV_LOG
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
            if (order && off && gdesc && ngroups && g_moe_group && group_g_for_type(type) == 8)
                launch_gemv_moe_group_iq3s(W, Aq, Ad, out, assign, g_moe_order8, g_moe_off8,
                                           g_moe_gdesc8, g_moe_ng8, rows, nblk, nassign, s);
            else if (order && off && gdesc && ngroups && g_moe_group)
                launch_gemv_moe_group_iq3s(W, Aq, Ad, out, assign, order, off, gdesc, ngroups,
                                           rows, nblk, nassign, s);
            else launch_gemv_moe_union_iq3s(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
            break;
        case GGML_TYPE_IQ2_S:
            if (order && off && gdesc && ngroups && g_moe_group && group_g_for_type(type) == 8)
                launch_gemv_moe_group_iq2s(W, Aq, Ad, out, assign, g_moe_order8, g_moe_off8,
                                           g_moe_gdesc8, g_moe_ng8, rows, nblk, nassign, s);
            else if (order && off && gdesc && ngroups && g_moe_group)
                launch_gemv_moe_group_iq2s(W, Aq, Ad, out, assign, order, off, gdesc, ngroups,
                                           rows, nblk, nassign, s);
            else launch_gemv_moe_union_iq2s(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
            break;
        case GGML_TYPE_IQ3_XXS:
            if (order && off && gdesc && ngroups && g_moe_group && group_g_for_type(type) == 8)
                launch_gemv_moe_group_iq3xxs(W, Aq, Ad, out, assign, g_moe_order8, g_moe_off8,
                                           g_moe_gdesc8, g_moe_ng8, rows, nblk, nassign, s);
            else if (order && off && gdesc && ngroups && g_moe_group)
                launch_gemv_moe_group_iq3xxs(W, Aq, Ad, out, assign, order, off, gdesc, ngroups,
                                           rows, nblk, nassign, s);
            else launch_gemv_moe_union_iq3xxs(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
            break;
        case GGML_TYPE_IQ2_XXS:
            if (order && off && gdesc && ngroups && g_moe_group && group_g_for_type(type) == 8)
                launch_gemv_moe_group_iq2xxs(W, Aq, Ad, out, assign, g_moe_order8, g_moe_off8,
                                           g_moe_gdesc8, g_moe_ng8, rows, nblk, nassign, s);
            else if (order && off && gdesc && ngroups && g_moe_group)
                launch_gemv_moe_group_iq2xxs(W, Aq, Ad, out, assign, order, off, gdesc, ngroups,
                                           rows, nblk, nassign, s);
            else launch_gemv_moe_union_iq2xxs(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
            break;
        case GGML_TYPE_IQ2_XS:
            if (order && off && gdesc && ngroups && g_moe_group && group_g_for_type(type) == 8)
                launch_gemv_moe_group_iq2xs(W, Aq, Ad, out, assign, g_moe_order8, g_moe_off8,
                                           g_moe_gdesc8, g_moe_ng8, rows, nblk, nassign, s);
            else if (order && off && gdesc && ngroups && g_moe_group)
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

// R158: fused swiglu + Q8 SoA quantiser.  Two 256-thread blocks per row (FF = 512 = 16 Q8 blocks): each
// wave64 handles its two 32-value blocks (half-wave max via xor16..1), each lane one value with the same
// `x/(1+expf(-x))*u` and amax/127 + lrintf arithmetic as k_moe_swiglu + k_quant_q8_soa.  Replaces the
// two launches in every routed/shared device path; output bytes match the two-kernel sequence.
__global__ void k_moe_swiglu_quant(const float * __restrict__ g, const float * __restrict__ u,
                                   int8_t * __restrict__ qs, __half * __restrict__ d,
                                   int rows, int nblk) {
    // R159: one 64-thread wave per block, each half-wave one 32-value Q8 block, 8 blocks a row
    // (16 Q8 blocks in FF=512) -- 64 blocks for the 8 routed experts instead of 16, same arithmetic.
    const int row = (int)(blockIdx.x >> 3);
    const int pair = (int)(blockIdx.x & 7);
    const int lane = (int)threadIdx.x % WAVE;
    const int blk = pair * 2 + (lane >> 5);
    const int el = lane & 31;
    if (row >= rows || blk >= nblk) return;
    const int off = blk * QK8_0 + el;
    const int32_t base = row * nblk * QK8_0;
    const float x = g[base + off];
    const float v = (x / (1.f + expf(-x))) * u[base + off];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
    const float dd = amax / 127.f;
    const float rcp = dd != 0.f ? 1.f / dd : 0.f;
    qs[base + off] = (int8_t)lrintf(v * rcp);
    if (el == 0) d[(size_t)row * (size_t)nblk + blk] = __float2half(dd);
}
static inline void launch_moe_swiglu_quant(const float * g, const float * u, int8_t * qs, __half * d,
                                           int rows, int nblk, hipStream_t s) {
    k_moe_swiglu_quant<<<rows * 8, 64, 0, s>>>(g, u, qs, d, rows, nblk);
}

// R158: fused hc_pre + Q8 quantiser for `mixed` (NEMBD=2048, 64 blocks).  One 1024-thread block a token:
// 2 mixed values a thread, then 32 wave64s (two 32-value blocks a wave, half-wave max via xor16..1)
// quantise the 64 blocks with the same amax/127 + lrintf arithmetic as k_quant_q8_soa.
__global__ void k_hc_pre_quant(const float * __restrict__ x, const float * __restrict__ gate,
                               float * __restrict__ mixed, int n_embd, float scale,
                               int8_t * __restrict__ qs, __half * __restrict__ d, int nblk) {
    const int t = (int)blockIdx.y;
    const int sb = (int)blockIdx.x;                 // R159: 16 blocks a token, 128 mixed values each
    const int chunk = n_embd / 16;
    __shared__ float sm[128];
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    const int dim = 4 * n_embd;
    const float * xp = x + (size_t)t * dim;
    const float * gp = gate + (size_t)t * dim;
    float * mp = mixed + (size_t)t * n_embd;
    const int base = sb * chunk;
    for (int j = tid; j < chunk; j += nt) {
        const int i = base + j;
        const float v0 = xp[i] / (1.f + __expf(-gp[i]));
        const float v1 = xp[n_embd + i] / (1.f + __expf(-gp[n_embd + i]));
        const float v2 = xp[2 * n_embd + i] / (1.f + __expf(-gp[2 * n_embd + i]));
        const float v3 = xp[3 * n_embd + i] / (1.f + __expf(-gp[3 * n_embd + i]));
        const float v = scale * ((v0 + v1) + (v2 + v3));
        sm[j] = v;
        mp[i] = v;
    }
    __syncthreads();
    const int wave = tid / WAVE;
    const int lane = tid % WAVE;
    const int half = lane >> 5;
    const int el = lane & 31;
    const int nwave = nt / WAVE;
    const int nb = chunk / QK8_0;
    const int blkbase = sb * nb;
    int8_t * qr = qs + (size_t)t * (size_t)nblk * QK8_0;
    __half * dr = d + (size_t)t * (size_t)nblk;
    for (int b = wave * 2 + half; b < nb; b += nwave * 2) {
        const int off = b * QK8_0 + el;
        const float v = sm[off];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
        const float dd = amax / 127.f;
        const float rcp = dd != 0.f ? 1.f / dd : 0.f;
        qr[(size_t)(blkbase + b) * QK8_0 + el] = (int8_t)lrintf(v * rcp);
        if (el == 0) dr[blkbase + b] = __float2half(dd);
    }
}
static inline void launch_hc_pre_quant(const float * x, const float * gate, float * mixed, int n_embd,
                                       float scale, int8_t * qs, __half * d, int ntok, hipStream_t s) {
    k_hc_pre_quant<<<dim3(16, ntok), 128, 0, s>>>(x, gate, mixed, n_embd, scale, qs, d, n_embd / QK8_0);
}

// R160: fused hc_up (8192 x 256 Q8, nblk 8) + hc_pre_quant.  64 blocks, one per mixed Q8 block
// (32 mixed values = 4 streams x 32 rows of the up projection).  Each block first computes its 128
// up-projection rows with the exact narrow<LPR=16> lane layout and dot8_ilp4 + lpr_sum order, keeps
// them in shared `gate_s`, then does the 32 hc_pre sigmoid sums and the Q8 pack.  The packed mixed row
// goes to a non-overlapping tail of the activation buffer (qs + 4096 / d + 64) so all blocks can read
// the lo pack at offset 0 without a barrier.
__global__ void k_hc_up_pre_quant(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                                  const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                                  const float * __restrict__ xn, float * __restrict__ mixed,
                                  int n_embd, float scale, int8_t * __restrict__ qs,
                                  __half * __restrict__ d, int nblk) {
    __shared__ float gate_s[128];
    const int tid = (int)threadIdx.x;
    const int base = (int)blockIdx.x * 32;
    const int grp = tid >> 3, me = tid & 7;
    const bool ok = me < nblk;
    int4 a0 = make_int4(0, 0, 0, 0), a1 = a0;
    float as = 0.f;
    if (ok) {
        const int4 * ap = reinterpret_cast<const int4 *>(Aq) + 2 * me;
        a0 = ap[0]; a1 = ap[1];
        as = __half2float(Ad[me]);
    }
    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    {
        // R162: 1024 threads -> one row a group (rid 0..127) instead of two serial rows; same
        // 8-lane row layout and lpr_sum<8> order, bit-identical, doubles wave occupancy.
        const int rid = grp;
        const int row = (rid >> 5) * n_embd + base + (rid & 31);
        float acc = 0.f;
        if (ok) {
            const int4 * wp = reinterpret_cast<const int4 *>(Wq + (size_t)row * nblk * 32);
            const int4 w0 = wp[me], w1 = wp[nblk + me];
            const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const float wscale = __half2float(Wd[(size_t)row * nblk + me]);
            acc = wscale * as * (float)dot8_ilp4(w, a);
        }
        const float v = lpr_sum<8>(acc);
        if (me == 0) gate_s[rid] = v;
    }
    __syncthreads();
    if (tid < 32) {
        const int i = base + tid;
        const float v0 = xn[i] / (1.f + __expf(-gate_s[tid]));
        const float v1 = xn[n_embd + i] / (1.f + __expf(-gate_s[32 + tid]));
        const float v2 = xn[2 * n_embd + i] / (1.f + __expf(-gate_s[64 + tid]));
        const float v3 = xn[3 * n_embd + i] / (1.f + __expf(-gate_s[96 + tid]));
        const float v = scale * ((v0 + v1) + (v2 + v3));
        mixed[i] = v;
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
        const float dd = amax / 127.f;
        const float rcp = dd != 0.f ? 1.f / dd : 0.f;
        const int blk = (int)blockIdx.x;
        qs[(size_t)blk * QK8_0 + tid] = (int8_t)lrintf(v * rcp);
        if (tid == 0) d[blk] = __float2half(dd);
    }
}
static inline void launch_hc_up_pre_quant(const DT & W, const int8_t * Aq, const __half * Ad,
                                          const float * xn, float * mixed, int n_embd, float scale,
                                          int8_t * qs, __half * d, hipStream_t s) {
    k_hc_up_pre_quant<<<64, 1024, 0, s>>>(W.q, W.d, Aq, Ad, xn, mixed, n_embd, scale, qs, d,
                                          W.nblk);
}

// R158: fused hc_tail + Q8 quantiser for `loh` (256 values, 8 blocks).  One 256-thread block a token:
// 256 lo values in parallel, then 4 wave64s x two 32-value blocks = 8 blocks (half-wave max xor16..1).
__global__ void k_hc_tail_quant(const float * __restrict__ raw, float * __restrict__ lo,
                                float * __restrict__ inj, int n, int nhc,
                                int8_t * __restrict__ qs, __half * __restrict__ d) {
    const int t = (int)blockIdx.x;
    __shared__ float sm[256];
    const int tid = (int)threadIdx.x;
    const float * rp = raw + (size_t)t * (size_t)(n + nhc);
    float * lp = lo + (size_t)t * (size_t)n;
    float * ip = inj + (size_t)t * (size_t)nhc;
    for (int i = tid; i < n; i += (int)blockDim.x) {
        const float v = rp[i] / (float)nhc;
        const float lo_v = v / (1.f + expf(-v));
        sm[i] = lo_v;
        lp[i] = lo_v;
    }
    if (tid < nhc) ip[tid] = rp[n + tid] / (float)nhc;
    __syncthreads();
    const int wave = tid / WAVE;
    const int lane = tid % WAVE;
    const int half = lane >> 5;
    const int el = lane & 31;
    const int nblk = n / QK8_0;
    const int blk = wave * 2 + half;
    if (blk >= nblk) return;
    const int off = blk * QK8_0 + el;
    const float v = sm[off];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
    const float dd = amax / 127.f;
    const float rcp = dd != 0.f ? 1.f / dd : 0.f;
    int8_t * qr = qs + (size_t)t * (size_t)nblk * QK8_0;
    __half * dr = d + (size_t)t * (size_t)nblk;
    qr[off] = (int8_t)lrintf(v * rcp);
    if (el == 0) dr[blk] = __float2half(dd);
}
static inline void launch_hc_tail_quant(const float * raw, float * lo, float * inj, int n, int nhc,
                                        int8_t * qs, __half * d, int ntok, hipStream_t s) {
    k_hc_tail_quant<<<ntok, 256, 0, s>>>(raw, lo, inj, n, nhc, qs, d);
}
// R159: hc_attn_down / hc_ffn_down (260 x 8192 Q8) GEMV fused with the hc_tail sigmoid+Q8 pack in the
// last block's epilogue.  Grid 65 blocks x 4 rows = 260 rows; each block stages the 256-block SoA
// activation in shared (same as k_gemv_q8s_deep<1,true,1,1,64>), loads its four weight blocks first
// (same order, same dot8_seq + scale arithmetic), writes raw[], then the last block runs exactly
// k_hc_tail_quant's 256-value sigmoid and 8-block Q8 pack (reusing the shared staging buffer).  The
// separate tail kernel (0.31 ms/token, 80 launches) disappears; `lo` and `inj` bytes are unchanged.
__global__ void k_hc_down_tail_quant(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                                     const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                                     float * __restrict__ raw, float * __restrict__ lo,
                                     float * __restrict__ inj, int8_t * __restrict__ qs,
                                     __half * __restrict__ d, int * __restrict__ ctr, int rows,
                                     int nblk) {
    __shared__ int4 s_alo[256];
    __shared__ int4 s_ahi[256];
    __shared__ float s_d[256];
    __shared__ int is_last;
    const int tid = (int)threadIdx.x;
    const int wave = tid / WAVE;
    const int lane = tid % WAVE;
    if (tid < nblk) {
        const int4 * ap = reinterpret_cast<const int4 *>(Aq) + 2 * tid;
        s_alo[tid] = ap[0];
        s_ahi[tid] = ap[1];
        s_d[tid] = __half2float(Ad[tid]);
    }
    __syncthreads();
    const int nwave = (int)(blockDim.x / WAVE);
    const int row = (int)blockIdx.x * nwave + wave;
    if (row < rows) {
        const int8_t * wrow = Wq + (size_t)row * (size_t)nblk * QK8_0;
        const __half * drow = Wd + (size_t)row * (size_t)nblk;
        const int4 * wp = reinterpret_cast<const int4 *>(wrow);
        int4 pw0[4], pw1[4];
        float pws[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int blk = lane + k * WAVE;
            pw0[k] = wp[blk];
            pw1[k] = wp[nblk + blk];
            pws[k] = __half2float(drow[blk]);
        }
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = lane + k * WAVE;
            const int w[8] = {pw0[k].x, pw0[k].y, pw0[k].z, pw0[k].w,
                              pw1[k].x, pw1[k].y, pw1[k].z, pw1[k].w};
            const int4 a0 = s_alo[i], a1 = s_ahi[i];
            const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            acc += pws[k] * s_d[i] * (float)dot8_seq(w, a);
        }
#pragma unroll
        for (int off = WAVE / 2; off > 0; off >>= 1) acc += xor_bcast(acc, off);
        if (lane == 0) raw[row] = acc;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int done = atomicAdd(ctr, 1);
        is_last = (done == (int)gridDim.x - 1);
        if (is_last) *ctr = 0;
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    float * sm = s_d;
    for (int i = tid; i < 256; i += 256) {
        const float v = raw[i] / 4.f;
        const float lo_v = v / (1.f + expf(-v));
        sm[i] = lo_v;
        lo[i] = lo_v;
    }
    if (tid < 4) inj[tid] = raw[256 + tid] / 4.f;
    __syncthreads();
    const int half = lane >> 5;
    const int el = lane & 31;
    const int blk = wave * 2 + half;
    if (blk >= 8) return;
    const float v = sm[blk * QK8_0 + el];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
    const float dd = amax / 127.f;
    const float rcp = dd != 0.f ? 1.f / dd : 0.f;
    qs[blk * QK8_0 + el] = (int8_t)lrintf(v * rcp);
    if (el == 0) d[blk] = __float2half(dd);
}
static inline void launch_hc_down_tail_quant(const DT & W, const int8_t * Aq, const __half * Ad,
                                             float * raw, float * lo, float * inj, int8_t * qs,
                                             __half * d, int * ctr, hipStream_t s) {
    // R162: 65 blocks x 4 waves = 260 rows (was 52 x 320): fills all 60 CUs once, no partial
    // waves, and keeps the 256-thread staging/tail epilogue unchanged.  Cold-window interleaved
    // microbench 52x320 ~19.0 us -> 65x256 ~17.5 us; bit-identical arithmetic.
    k_hc_down_tail_quant<<<65, 256, 0, s>>>(W.q, W.d, Aq, Ad, raw, lo, inj, qs, d, ctr, W.rows,
                                            W.nblk);
}

// R158: fused MoE combine + shared-expert add (+ optionally the hyper-connection post add).
// Same rank-order sum as k_moe_combine_rank<8>, same `moe + shared * sigmoid(coef)` as k_ffn_shared, and
// when `xout` is given the same `residual + block_out * 2*sigmoid(inject[h])` per stream as k_hc_post.
__global__ void k_moe_combine_shared(const float * __restrict__ part, const float * __restrict__ weight,
                                     const float * __restrict__ shared, const float * __restrict__ coef,
                                     const float * __restrict__ residual, const float * __restrict__ inject,
                                     float * __restrict__ out_ffn, float * __restrict__ out_xout,
                                     int rows, int ntok) {
    const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int t = (int)blockIdx.y;
    if (i >= rows || t >= ntok) return;
    const int base = t * 8;
    float acc = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r)
        acc += weight[base + r] * part[(size_t)(base + r) * rows + i];
    const float s = 1.f / (1.f + expf(-coef[t]));
    const float fv = acc + shared[(size_t)t * rows + i] * s;
    out_ffn[(size_t)t * rows + i] = fv;
    if (out_xout) {
        const int dim = 4 * rows;
        for (int h = 0; h < 4; ++h) {
            const float w = 2.f / (1.f + __expf(-inject[(size_t)t * 4 + h]));
            const size_t idx = (size_t)t * dim + (size_t)h * rows + i;
            out_xout[idx] = residual[idx] + fv * w;
        }
    }
}
static inline void launch_moe_combine_shared(const float * part, const float * weight,
                                             const float * shared, const float * coef,
                                             const float * residual, const float * inject,
                                             float * out_ffn, float * out_xout, int rows, int ntok,
                                             hipStream_t s) {
    const int threads = 128;
    k_moe_combine_shared<<<dim3((rows + threads - 1) / threads, ntok), threads, 0, s>>>(
        part, weight, shared, coef, residual, inject, out_ffn, out_xout, rows, ntok);
}

// R158: fused hc_norm + Q8 pack for the mixer's 8192-value `xn` (4 streams x 2048, 256 Q8 blocks).
// One 256-thread block per stream per token (same grid as k_hc_norm): the block reproduces the stream's
// RMSNorm reduction, stages its 2048 values in 8 KB shared, then its 4 wave64s quantise the 64 stream-local
// Q8 blocks (half-wave max is the exact max over the 32 values, same amax/127 + lrintf arithmetic).
__global__ void k_hc_norm_quant(const float * __restrict__ x, const float * __restrict__ w,
                                float * __restrict__ out, int n_embd, float eps,
                                int8_t * __restrict__ qs, __half * __restrict__ d, int nblk) {
    const int t = (int)blockIdx.y;
    // R159: 4 quant blocks per stream (16 blocks/token) instead of one; every subblock recomputes the
    // same stream RMSNorm reduction (same 256-thread mapping) and writes only its 512 values/16 Q8
    // blocks, so the bytes are unchanged and the norm is computed on 4 CUs in parallel.
    const int hs = (int)blockIdx.x;
    const int h = hs >> 2;
    const int sb = hs & 3;
    __shared__ float sm[512];
    __shared__ float red[32];
    const int tid = (int)threadIdx.x;
    const int lane = tid % WAVE;
    const int nw = (int)(blockDim.x / WAVE);
    const float * src = x + (size_t)t * (size_t)(4 * n_embd) + (size_t)h * n_embd;
    const float * wp = w + (size_t)h * n_embd;
    float * dst = out + (size_t)t * (size_t)(4 * n_embd) + (size_t)h * n_embd;
    float v[8];
    float ssum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = src[tid + k * 256];
        ssum += v[k] * v[k];
    }
    ssum = wave_sum(ssum, lane);
    if (lane == 0) red[tid / WAVE] = ssum;
    __syncthreads();
    if (tid < WAVE) {
        float q = (tid < nw) ? red[tid] : 0.f;
        q = wave_sum(q, tid);
        if (tid == 0) red[0] = q;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / (float)n_embd + eps);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        const int k = sb * 2 + kk;
        const int idx = tid + k * 256;
        const float o = v[k] * inv * wp[idx];
        dst[idx] = o;
        sm[tid + kk * 256] = o;
    }
    __syncthreads();
    const int wave = tid / WAVE;
    const int wlane = tid % WAVE;
    const int half = wlane >> 5;
    const int el = wlane & 31;
    const int nblk_chunk = 512 / QK8_0;                     // 16
    const int blkbase = h * (n_embd / QK8_0) + sb * nblk_chunk;
    int8_t * qr = qs + (size_t)t * (size_t)nblk * QK8_0;
    __half * dr = d + (size_t)t * (size_t)nblk;
    for (int b = wave * 2 + half; b < nblk_chunk; b += nw * 2) {
        const int off = b * QK8_0 + el;
        const float val = sm[off];
        float amax = fabsf(val);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
        const float dd = amax / 127.f;
        const float rcp = dd != 0.f ? 1.f / dd : 0.f;
        qr[(size_t)(blkbase + b) * QK8_0 + el] = (int8_t)lrintf(val * rcp);
        if (el == 0) dr[blkbase + b] = __float2half(dd);
    }
}
static inline void launch_hc_norm_quant(const float * x, const float * w, float * out, int n_embd,
                                        hipStream_t s, float eps, int8_t * qs, __half * d, int ntok) {
    k_hc_norm_quant<<<dim3(16, ntok), 256, 0, s>>>(x, w, out, n_embd, eps, qs, d, (4 * n_embd) / QK8_0);
}

// R158: fused hc_post + the FFN half's hc_norm + Q8 pack.  One 256-thread block per stream (like
// k_hc_norm): computes `cur = residual + block_out * 2*sigmoid(inject[h])` for the stream's 2048 values,
// writes both `cur` (still needed as the FFN half's residual) and shared, then does the RMSNorm and the
// same wave64 Q8 pack as k_hc_norm_quant.  Replaces two launches per block and the `cur` reload.
__global__ void k_hc_post_norm_quant(const float * __restrict__ block_out,
                                     const float * __restrict__ residual,
                                     const float * __restrict__ inject, float * __restrict__ cur,
                                     const float * __restrict__ w, float * __restrict__ xn,
                                     int n_embd, float eps, int8_t * __restrict__ qs, __half * __restrict__ d,
                                     int nblk) {
    const int t = (int)blockIdx.y;
    const int hs = (int)blockIdx.x;
    const int h = hs >> 2;
    const int sb = hs & 3;
    __shared__ float sm[512];
    __shared__ float red[32];
    const int tid = (int)threadIdx.x;
    const int lane = tid % WAVE;
    const int nw = (int)(blockDim.x / WAVE);
    const int dim = 4 * n_embd;
    const float * bo = block_out + (size_t)t * n_embd;
    const float * rp = residual + (size_t)t * dim + (size_t)h * n_embd;
    float * cp = cur + (size_t)t * dim + (size_t)h * n_embd;
    const float wv = 2.f / (1.f + __expf(-inject[(size_t)t * 4 + h]));
    const float * wp = w + (size_t)h * n_embd;
    float v[8];
    float ssum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = tid + k * 256;
        const float cv = rp[idx] + bo[idx] * wv;
        if ((k >> 1) == sb) cp[idx] = cv;
        v[k] = cv;
        ssum += cv * cv;
    }
    ssum = wave_sum(ssum, lane);
    if (lane == 0) red[tid / WAVE] = ssum;
    __syncthreads();
    if (tid < WAVE) {
        float q = (tid < nw) ? red[tid] : 0.f;
        q = wave_sum(q, tid);
        if (tid == 0) red[0] = q;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / (float)n_embd + eps);
    float * xp = xn + (size_t)t * dim + (size_t)h * n_embd;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        const int k = sb * 2 + kk;
        const int idx = tid + k * 256;
        const float o = v[k] * inv * wp[idx];
        xp[idx] = o;
        sm[tid + kk * 256] = o;
    }
    __syncthreads();
    const int wave = tid / WAVE;
    const int wlane = tid % WAVE;
    const int half = wlane >> 5;
    const int el = wlane & 31;
    const int nblk_chunk = 512 / QK8_0;
    const int blkbase = h * (n_embd / QK8_0) + sb * nblk_chunk;
    int8_t * qr = qs + (size_t)t * (size_t)nblk * QK8_0;
    __half * dr = d + (size_t)t * (size_t)nblk;
    for (int b = wave * 2 + half; b < nblk_chunk; b += nw * 2) {
        const int off = b * QK8_0 + el;
        const float val = sm[off];
        float amax = fabsf(val);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
        const float dd = amax / 127.f;
        const float rcp = dd != 0.f ? 1.f / dd : 0.f;
        qr[(size_t)(blkbase + b) * QK8_0 + el] = (int8_t)lrintf(val * rcp);
        if (el == 0) dr[blkbase + b] = __float2half(dd);
    }
}
static inline void launch_hc_post_norm_quant(const float * block_out, const float * residual,
                                             const float * inject, float * cur, const float * w,
                                             float * xn, int n_embd, hipStream_t s, float eps,
                                             int8_t * qs, __half * d, int ntok) {
    k_hc_post_norm_quant<<<dim3(16, ntok), 256, 0, s>>>(
        block_out, residual, inject, cur, w, xn, n_embd, eps, qs, d, (4 * n_embd) / QK8_0);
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

// R161: bit-exact port of glibc's expf (the decode host path's libm expf) for the fast single-token
// PLE kernels.  glibc 2.44's expf is a double-precision 32-entry table + cubic polynomial with
// specific FMA/rounding steps; `expf()` on the device differs in ~6% of results by 1 ulp, which
// changes the PLE conv/gate bits and, through the 40-block network, the logits.  Inputs outside the
// normal branch (|x| >= 2^44 / specials) are never reached by PLE and fall back to the device expf.
__device__ inline double gexp_bitsd(uint64_t u) {
    union { uint64_t u; double d; } v;
    v.u = u;
    return v.d;
}
__device__ __constant__ uint64_t kGExpTab[32] = {
    0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
    0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
    0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL,
    0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
    0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
    0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
    0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL};
__device__ inline float g_expf(float x) {
    const uint32_t xb = __float_as_uint(x);
    if (((xb >> 20) & 0x7ffu) > 0x42au) return expf(x);
    const double InvLn2N = gexp_bitsd(0x40471547652b82feULL);
    const double Shift = gexp_bitsd(0x4338000000000000ULL);
    const double c3 = gexp_bitsd(0x3ebc6af84b912394ULL);
    const double c2 = gexp_bitsd(0x3f2ebfce50fac4f3ULL);
    const double c1 = gexp_bitsd(0x3f962e42ff0c52d6ULL);
    const double xd = (double)x;
    const double z = fma(InvLn2N, xd, Shift);
    const double n = z - Shift;
    const double r = fma(InvLn2N, xd, -n);
    union { double d; uint64_t u; } zv;
    zv.d = z;
    const double scale = gexp_bitsd((zv.u << 47) + kGExpTab[zv.u & 31u]);
    const double p = fma(c3, r, c2);
    const double q = fma(r, c1, 1.0);
    const double r2 = r * r;
    const double poly = fma(p, r2, q);
    return (float)(poly * scale);
}

// R161: the single-token PLE gate + scale.  The four 2048-term double dots are strictly sequential
// (bit-identical to k_ple_gate_scale), but four blocks (one stream each) let the memory loads of the
// 2048 terms run coalesced through shared memory while each stream's double accumulation chain stays
// in order.  Same 256-thread/sigmoid math, then applies the gate to the value stream in place.
__global__ void k_ple_gate_scale_fast(const float * __restrict__ keyn, const float * __restrict__ qn,
                                      const float * __restrict__ val, float * __restrict__ gated) {
    const int h = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    __shared__ float sk[256], sq[256], sgate;
    const float * kt = keyn + (size_t)h * NEMBD;
    const float * qt = qn + (size_t)h * NEMBD;
    double acc = 0.0;
    for (int base = 0; base < NEMBD; base += 256) {
        sk[tid] = kt[base + tid];
        sq[tid] = qt[base + tid];
        __syncthreads();
        if (tid == 0) {
#pragma unroll 8
            for (int j = 0; j < 256; ++j) acc += (double)sk[j] * (double)sq[j];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float sv = (float)(acc / sqrt((double)NEMBD));
        const float mag = sqrtf(fmaxf(fabsf(sv), 1e-6f));
        sgate = 1.f / (1.f + g_expf(-(sv < 0 ? -mag : mag)));
    }
    __syncthreads();
    const float gate = sgate;
    float * gt = gated + (size_t)h * NEMBD;
    for (int i = tid; i < NEMBD; i += 256) gt[i] = val[i] * gate;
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
                                 const std::vector<std::vector<float>> & emb, int n, hipStream_t s,
                                 int emb_off = 0) {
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
        memcpy(emb_flat.data() + (size_t)t * NEMBD, emb[(size_t)(emb_off + t)].data(), sizeof(float) * NEMBD);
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


// R161: single-token device PLE with a persistent circular device ring.  Same arithmetic as the
// host `ple_insert` + the R131 device chunk path (pack -> ple projections -> norms -> gate -> norm ->
// conv+silu+residual), but no host round trip or stream sync per token and the 10-row conv ring
// stays on the device instead of being copied down/up every step.
static float * g_ple_ring_d = nullptr;
static float * g_ple_cw_d = nullptr;
static bool g_ple_ring_ready = false;
static int g_ple_ring_filled = 0, g_ple_ring_last = 0;
__global__ void k_ple_conv_add_ring(const float * __restrict__ ring, const float * __restrict__ cw,
                                    const float * __restrict__ hidden, const float * __restrict__ gated,
                                    float * __restrict__ out, int filled, int cur_slot, int K, int dil,
                                    int cap) {
    const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= DIM) return;
    const int c = idx;
    double acc = 0.0;
    for (int kk = 0; kk < K; ++kk) {
        const int age = (K - 1 - kk) * dil;
        if (age >= filled) continue;
        int slot = (cur_slot - age) % cap;
        if (slot < 0) slot += cap;
        acc += (double)cw[(size_t)kk * DIM + c] * (double)ring[(size_t)slot * DIM + c];
    }
    const float a = (float)acc;
    const float conv = a / (1.f + g_expf(-a));
    out[idx] = hidden[idx] + gated[idx] + conv;
}
static void ple_insert_dev1(Block & b, State & S, float * hidden_d, const float * emb_dev, hipStream_t s) {
    const int K = b.ple_ck, dil = P.dilation, hist = (K - 1) * dil, cap = hist + 1;
    if (!g_ple_ring_d) HIPCHK(hipMalloc(&g_ple_ring_d, sizeof(float) * (size_t)cap * DIM));
    if (!g_ple_ring_ready) {
        int n = (int)S.ring.size();
        if (n > cap) n = cap;
        const int start = (int)S.ring.size() - n;
        for (int j = 0; j < n; ++j)
            HIPCHK(hipMemcpy(g_ple_ring_d + (size_t)j * DIM, S.ring[(size_t)(start + j)].data(),
                             sizeof(float) * DIM, hipMemcpyHostToDevice));
        g_ple_ring_filled = n;
        g_ple_ring_last = n - 1;
        g_ple_ring_ready = true;
    }
    const int cur_slot = (g_ple_ring_filled < cap) ? g_ple_ring_filled
                                                   : ((g_ple_ring_last + 1) % cap);
    pack_dev(emb_dev, NEMBD, 0, s);
    {
        const DT * wj[2] = {&b.ple_key, &b.ple_value};
        float * oj[2] = {g_plekey, g_attn};
        gemv_multi1<2>(wj, g_aq, g_ad, oj, s);
    }
    launch_hc_norm(g_plekey, b.ple_nk, g_pkn, NEMBD, s, EPS);
    launch_hc_norm(hidden_d, b.ple_nq, g_pqn, NEMBD, s, EPS);
    k_ple_gate_scale_fast<<<NHC, 256, 0, s>>>(g_pkn, g_pqn, g_attn, g_pg);
    launch_hc_norm(g_pg, b.ple_nc, g_ple_ring_d + (size_t)cur_slot * DIM, NEMBD, s, EPS);
    if (!g_ple_cw_d) {
        std::vector<float> cw((size_t)DIM * (size_t)K, 0.f);
        const GgufTensor * tc = sh.tensor(name_of("ple_conv1d.weight", b.il));
        if (!dequant_row(tc->type, sh.data(*tc), cw.data(), (int)cw.size())) {
            fprintf(stderr, "cannot dequantise the PLE conv\n");
            exit(2);
        }
        std::vector<float> cwt((size_t)DIM * (size_t)K);
        for (int c = 0; c < DIM; ++c)
            for (int kk = 0; kk < K; ++kk) cwt[(size_t)kk * DIM + c] = cw[(size_t)c * K + kk];
        g_ple_cw_d = dnew(cwt.size());
        upv(cwt.data(), g_ple_cw_d, sizeof(float) * cwt.size());
    }
    const int filled_new = (g_ple_ring_filled < cap) ? g_ple_ring_filled + 1 : cap;
    k_ple_conv_add_ring<<<(DIM + 255) / 256, 256, 0, s>>>(g_ple_ring_d, g_ple_cw_d, hidden_d, g_pg,
                                                          hidden_d, filled_new, cur_slot, K, dil, cap);
    g_ple_ring_filled = filled_new;
    g_ple_ring_last = cur_slot;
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
static long g_hy_miss = 0, g_hy_slots = 0, g_hy_hit = 0;
static uint64_t g_hy_tick = 0;
static void hybrid_gather(Block & b, hipStream_t s) {
    int2 as[KTOP];
    HIPCHK(hipMemcpy(as, g_assign, sizeof(int2) * KTOP, hipMemcpyDeviceToHost));
    const size_t il = (size_t)b.il;
    Arena & G = arena_g[il], & U = arena_u[il], & D = arena_d[il];
    bool dirty = false;
    for (int r = 0; r < KTOP; ++r) {
        const int e = as[r].x;
        const int sl = G.slot[(size_t)e];
        if (sl >= 0) {                                     // resident, or cached from an earlier token
            if (sl >= G.nres) {
                const size_t si = (size_t)(sl - G.nres);
                if (si < G.spare_age.size()) G.spare_age[si] = ++g_hy_tick;
                ++g_hy_hit;
            }
            continue;
        }
        if (G.spare_expert.empty()) {                      // defensive: no spare cache configured
            gather_to(b.ex_gate, e, G.w, G.nres);
            gather_to(b.ex_up, e, U.w, G.nres);
            gather_to(b.ex_down, e, D.w, G.nres);
            G.slot[(size_t)e] = G.nres; U.slot[(size_t)e] = G.nres; D.slot[(size_t)e] = G.nres;
            ++g_hy_miss; ++g_hy_slots;
            dirty = true;
            continue;
        }
        int pick = -1;
        uint64_t best = UINT64_MAX;
        for (size_t i = 0; i < G.spare_expert.size(); ++i) {
            if (G.spare_expert[i] < 0) { pick = (int)i; break; }
            if (G.spare_age[i] < best) { best = G.spare_age[i]; pick = (int)i; }
        }
        if (pick < 0) pick = 0;
        const int sp = G.nres + pick;
        const int old = G.spare_expert[(size_t)pick];
        if (old >= 0) {
            G.slot[(size_t)old] = -1; U.slot[(size_t)old] = -1; D.slot[(size_t)old] = -1;
        }
        gather_to(b.ex_gate, e, G.w, sp);
        gather_to(b.ex_up, e, U.w, sp);
        gather_to(b.ex_down, e, D.w, sp);
        G.slot[(size_t)e] = sp; U.slot[(size_t)e] = sp; D.slot[(size_t)e] = sp;
        G.spare_expert[(size_t)pick] = e;
        G.spare_age[(size_t)pick] = ++g_hy_tick;
        ++g_hy_miss;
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
static void ffn_moe_device(Block & b, hipStream_t s, const float * shared = nullptr,
                           const float * coef = nullptr, const float * residual = nullptr,
                           const float * inject = nullptr, float * xout = nullptr,
                           bool setup_done = false, const int8_t * mixed_q = nullptr,
                           const __half * mixed_d = nullptr) {
    const int DN = FF / QK8_0;                    // the routed experts' down-projection blocks
    if (!g_dev_ffn_ok) hybrid_gather(b, s);                    // R102: only the misses are uploaded
    if (!setup_done)
        launch_moe_setup(g_logits, g_assign, g_d_slot[(size_t)b.il], g_d_as_a, g_d_as_b, g_d_wo, NEXP,
                         KTOP, s);
    if (g_sort_dbg) {                                        // R124 probe: sort by slot, wrong output
        k_sort_dbg<<<1, 256, 0, s>>>(g_d_as_a, KTOP * g_nb);
        k_sort_dbg<<<1, 256, 0, s>>>(g_d_as_b, KTOP * g_nb);
    }
    const int8_t * mq = mixed_q ? mixed_q : g_aq;
    const __half * md = mixed_d ? mixed_d : g_ad;
    moe_union(b.ex_gate.type, arena_g[(size_t)b.il].w, mq, md, g_egate, g_d_as_a, FF,
              NEMBD / QK8_0, KTOP, s, g_ks, b.ex_gate.name.c_str());
    moe_union(b.ex_up.type, arena_u[(size_t)b.il].w, mq, md, g_eup, g_d_as_a, FF,
              NEMBD / QK8_0, KTOP, s, g_ks, b.ex_up.name.c_str());
    launch_moe_swiglu_quant(g_egate, g_eup, g_daq, g_dad, KTOP, DN, s);
    moe_union(b.ex_down.type, arena_d[(size_t)b.il].w, g_daq, g_dad, g_edown, g_d_as_b, NEMBD, DN,
              KTOP, s, g_ks, b.ex_down.name.c_str());
    // the assignments are in rank order and every expert is resident, so the rows are already the
    // reference's summation order: no permute pass, which the host path needs only because it
    // splits its launches into [resident..., missed...].
    // the combine's assign is the *gate|up* one: it selects each token's contributions by `sel.y`, and
    // the down assignments carry the rank there (that is what the union reads its activation row with)
    if (shared)
        launch_moe_combine_shared(g_edown, g_d_wo, shared, coef, residual, inject, g_ffn, xout,
                                  NEMBD, 1, s);
    else
        launch_moe_combine(g_edown, g_d_wo, g_d_as_a, g_moe, KTOP, NEMBD, 1, s);
    ph_end(3);

}

static std::vector<float> ffn_half(Block & b, const std::vector<float> & cur, int * topk_out,
                                   hipStream_t s, const float * post_out) {
    const bool dev_chain = g_dev_chain;
    // R161: in the device-residual chain the FFN's post-add can write the next block's input
    // directly into `g_x` (its residual is `g_cur`, never `g_x`), removing the D2D copy.
    float * xdst = g_dev_res ? g_x : g_xout;
    ph_begin(2);
    if (post_out && g_dev_res) {
        launch_hc_post_norm_quant(post_out, g_x, g_inj, g_cur, b.hc_ffn_norm, g_xn, NEMBD, s, EPS,
                                  g_aq, g_ad, 1);
    } else {
        if (!g_dev_res) upv(cur.data(), g_cur, sizeof(float) * cur.size());
        launch_hc_norm_quant(g_cur, b.hc_ffn_norm, g_xn, NEMBD, s, EPS, g_aq, g_ad, 1);
    }
    if (g_device_mixer && b.hc_ffn_down.rows == 260 && b.hc_ffn_down.nblk == 256) {
        // R159: hc_down GEMV + hc_tail + Q8 pack, one launch (65 blocks, last block does the tail).
        launch_hc_down_tail_quant(b.hc_ffn_down, g_aq, g_ad, g_raw, g_loh, g_inj, g_aq, g_ad,
                                  g_hc_ctr, s);
    } else {
        gemv_dev(b.hc_ffn_down, g_aq, g_ad, g_raw, s);          // 260 rows
        if (g_device_mixer) {
            // R158: hc_tail + Q8 pack fused (the quantiser reads shared lo instead of global).
            launch_hc_tail_quant(g_raw, g_loh, g_inj, 256, NHC, g_aq, g_ad, 1, s);
        } else {
            HIPCHK(hipStreamSynchronize(s));
            const auto rawh = down(g_raw, 260);
            std::vector<float> lo, inj;
            hc_tail(rawh, lo, inj);
            upv(inj.data(), g_inj, sizeof(float) * inj.size());
            upv(lo.data(), g_loh, sizeof(float) * lo.size());
            pack_dev(g_loh, 256, 0, s);
        }
    }
    const int8_t * aqm = g_aq;
    const __half * adm = g_ad;
    if (g_nb == 1 && g_device_mixer && b.hc_ffn_up.rows == DIM && b.hc_ffn_up.nblk == 8) {
        launch_hc_up_pre_quant(b.hc_ffn_up, g_aq, g_ad, g_xn, g_mixed, NEMBD, 0.25f,
                               g_aq + 4096, g_ad + 64, s);
        aqm = g_aq + 4096; adm = g_ad + 64;
    } else {
        gemv_dev(b.hc_ffn_up, g_aq, g_ad, g_gate, s);
        launch_hc_pre_quant(g_xn, g_gate, g_mixed, NEMBD, 0.25f, g_aq, g_ad, 1, s);
    }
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
    // R158: hc_pre + mixed pack were fused above.  The router and the shared expert's three projections
    // all read the same packed mixed row, so one gemv_multi launch replaces four (three when the router
    // is the --router-f32 arm).
    const bool r32 = b.router_f32 && g_router_f32;
    if (!r32) {
        const DT * wj[4] = {&b.router, &b.sh_gate, &b.sh_up, &b.sh_coef};
        float * oj[4] = {g_logits, g_sh3, g_sh3 + FF, g_sh3 + 2 * FF};
        gemv_multi1<4>(wj, aqm, adm, oj, s);
    } else {
        const DT * wj[3] = {&b.sh_gate, &b.sh_up, &b.sh_coef};
        float * oj[3] = {g_sh3, g_sh3 + FF, g_sh3 + 2 * FF};
        gemv_multi1<3>(wj, aqm, adm, oj, s);
        launch_gemv_f32(b.router_f32, g_mixed, g_logits, b.router_rows, NEMBD, s);   // no round trip
    }
    const bool fused_topk_setup = dev_chain && g_dev_ffn_ok;
    const bool fused_sh = fused_topk_setup && g_dev_sh;
    const bool fused_shd = fused_sh && g_nb == 1 && b.sh_down.rows == NEMBD &&
                           b.sh_down.nblk <= 16;
    if (fused_topk_setup && fused_sh)
        launch_router_topk_setup(g_logits, g_assign, g_rweight, g_d_slot[(size_t)b.il], g_d_as_a,
                                 g_d_as_b, g_d_wo, NEXP, KTOP, s, g_sh3, g_sh3 + FF, g_aq2, g_ad2,
                                 FF / QK8_0,
                                 fused_shd ? b.sh_down.q : nullptr,
                                 fused_shd ? b.sh_down.d : nullptr,
                                 g_aq2, g_ad2, g_she, b.sh_down.rows, b.sh_down.nblk);
    else if (fused_topk_setup)
        launch_router_topk_setup(g_logits, g_assign, g_rweight, g_d_slot[(size_t)b.il], g_d_as_a,
                                 g_d_as_b, g_d_wo, NEXP, KTOP, s);
    else
        launch_router_topk(g_logits, g_assign, g_rweight, NEXP, KTOP, 1, s);
    if (!g_dev_ffn_ok) HIPCHK(hipStreamSynchronize(s));       // the host reads the picks below
    ph_end(5);
    ph_begin(3);
    const int DN = FF / QK8_0;
    // R86: the device chain.  Everything the three unions and the combine need is written on the device
    // by `launch_moe_setup`, from the router's own logits and picks -- so there is **no sync** in this
    // path at all: the first host round trip after it is the shared expert's, below.
    bool post_fused = false;
    if (dev_chain) {
        if (g_dev_sh) {
            if (!fused_sh)
                launch_moe_swiglu_quant(g_sh3, g_sh3 + FF, g_aq2, g_ad2, 1, FF / QK8_0, s);
            if (!fused_shd) gemv_dev(b.sh_down, g_aq2, g_ad2, g_she, s);
            ffn_moe_device(b, s, g_she, g_sh3 + 2 * FF, g_cur, g_inj, xdst, fused_topk_setup,
                           aqm, adm);
            post_fused = true;
        } else {
            ffn_moe_device(b, s, nullptr, nullptr, nullptr, nullptr, nullptr, fused_topk_setup,
                           aqm, adm);
        }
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
            moe_union(b.ex_gate.type, arena_g[(size_t)b.il].w, aqm, adm, g_egate, g_d_as_a, FF,
                      NEMBD / QK8_0, nres_r, s, g_ks, b.ex_gate.name.c_str());
            moe_union(b.ex_up.type, arena_u[(size_t)b.il].w, aqm, adm, g_eup, g_d_as_a, FF,
                      NEMBD / QK8_0, nres_r, s, g_ks, b.ex_up.name.c_str());
        }
        if (nmis_r) {
            std::vector<int> who_m;
            for (int r : mis_r) who_m.push_back(who[(size_t)r]);
            gather(b.ex_gate, who_m, g_stage_g);
            gather(b.ex_up, who_m, g_stage_u);
            upv(as_g_mi.data(), g_d_as_a, sizeof(int2) * (size_t)nmis_r);
            moe_union(b.ex_gate.type, g_stage_g, aqm, adm, g_egate + (size_t)nres_r * FF, g_d_as_a, FF,
                      NEMBD / QK8_0, nmis_r, s, g_ks, b.ex_gate.name.c_str());
            moe_union(b.ex_up.type, g_stage_u, aqm, adm, g_eup + (size_t)nres_r * FF, g_d_as_a, FF,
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
            launch_moe_swiglu_quant(g_egate, g_eup, g_daq, g_dad, KTOP, DN, s);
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
    if (g_dev_sh && !post_fused) {
        launch_moe_swiglu_quant(g_sh3, g_sh3 + FF, g_aq, g_ad, 1, FF / QK8_0, s);
        gemv_dev(b.sh_down, g_aq, g_ad, g_she, s);
        launch_ffn_shared(g_moe, g_she, g_sh3 + 2 * FF, g_ffn, NEMBD, s);
    }
    if (!g_dev_sh) {
        // the shared expert, on the same packed `mixed` (the pack above is still the one in g_aq: nothing
        // between there and here writes it)
        // the three projections are already in g_sh3 (R158 gemv_multi above); one copy back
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
    if (!post_fused) launch_hc_post(g_ffn, g_cur, g_inj, xdst, NEMBD, s);
    ph_end(6);
    if (g_dev_res) {
        // R161: post-add already wrote the next block's residual into `g_x`; no handoff copy.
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
static void ffn_moe_chunk(Block & b, hipStream_t s, int tb = 0, int ng = -1,
                          const float * shared = nullptr, const float * coef = nullptr,
                          float * ffn_out = nullptr, const float * residual = nullptr,
                          const float * inject = nullptr, float * xout = nullptr) {
    const int n = ng < 0 ? g_nb : ng;
    const int DN = FF / QK8_0, A = n * KTOP;
    BSlice & ST = bs[(size_t)tb];
    const BSlice & S0 = bs[0];
    launch_moe_setup(ST.logits, ST.assign, g_d_slot[(size_t)b.il], ST.d_as_a, ST.d_as_b,
                     ST.d_wo, NEXP, KTOP, s, n);
    const int * order = nullptr, * off = nullptr, * ngroups = nullptr;
    const int2 * gdesc = nullptr;
    if (g_moe_group && g_dev_ffn_ok && tb == 0 && n == g_nb && n >= 2 && !g_exact_chunk) {
        bool need4 = false, need8 = false;
        const uint32_t tys[3] = {b.ex_gate.type, b.ex_up.type, b.ex_down.type};
        for (int t = 0; t < 3; ++t) {
            if (group_g_for_type(tys[t]) == 8) need8 = true; else need4 = true;
        }
        const int nact = A < NEXP ? A : NEXP;
        if (need4) {
            launch_moe_group(ST.d_as_a, g_moe_order, g_moe_off, g_moe_gdesc, g_moe_ng, A, NEXP, 4, s);
            gfx906_qwen4::moe_group_ng_max = (A + 3 * nact) / 4;
        }
        if (need8) {
            launch_moe_group(ST.d_as_a, g_moe_order8, g_moe_off8, g_moe_gdesc8, g_moe_ng8, A, NEXP, 8, s);
            gfx906_qwen4::moe_group_ng_max8 = (A + 7 * nact) / 8;
        }
        order = g_moe_order; off = g_moe_off; gdesc = g_moe_gdesc; ngroups = g_moe_ng;
    }
    // The stacked dense pack writes row t at `t * NEMBD` bytes from the base of `bs[0].aq`/`ad`
    // (not at `bs[t].aq`, whose slice is DIM bytes -- R111's layout trap).  A subset starting at tb
    // therefore offsets the activation bases by tb rows; all per-token output slices are contiguous.
    const int8_t * aq_sub = S0.aq + (size_t)tb * NEMBD;
    const __half * ad_sub = S0.ad + (size_t)tb * (NEMBD / QK8_0);
    if (order) {
        moe_union(b.ex_gate.type, arena_g[(size_t)b.il].w, aq_sub, ad_sub, ST.egate, ST.d_as_a,
                  FF, NEMBD / QK8_0, A, s, g_ks, b.ex_gate.name.c_str(), order, off, gdesc, ngroups);
        moe_union(b.ex_up.type, arena_u[(size_t)b.il].w, aq_sub, ad_sub, ST.eup, ST.d_as_a,
                  FF, NEMBD / QK8_0, A, s, g_ks, b.ex_up.name.c_str(), order, off, gdesc, ngroups);
    } else {
        moe_union(b.ex_gate.type, arena_g[(size_t)b.il].w, aq_sub, ad_sub, ST.egate, ST.d_as_a,
                  FF, NEMBD / QK8_0, A, s, g_ks, b.ex_gate.name.c_str());
        moe_union(b.ex_up.type, arena_u[(size_t)b.il].w, aq_sub, ad_sub, ST.eup, ST.d_as_a,
                  FF, NEMBD / QK8_0, A, s, g_ks, b.ex_up.name.c_str());
    }
    launch_moe_swiglu_quant(ST.egate, ST.eup, ST.daq, ST.dad, A, DN, s);
    if (order) {
        moe_union(b.ex_down.type, arena_d[(size_t)b.il].w, ST.daq, ST.dad, ST.edown, ST.d_as_b,
                  NEMBD, DN, A, s, g_ks, b.ex_down.name.c_str(), order, off, gdesc, ngroups);
    } else {
        moe_union(b.ex_down.type, arena_d[(size_t)b.il].w, ST.daq, ST.dad, ST.edown, ST.d_as_b,
                  NEMBD, DN, A, s, g_ks, b.ex_down.name.c_str());
    }
    if (shared)
        launch_moe_combine_shared(ST.edown, ST.d_wo, shared, coef, residual, inject, ffn_out, xout,
                                  NEMBD, n, s);
    else
        launch_moe_combine(ST.edown, ST.d_wo, ST.d_as_a, ST.moe, A, NEMBD, n, s);
}

// R111: the FFN half, batched over the pass's tokens.  Ten of its launches share one weight read across
// the slots -- the FFN mixer's down and up, the router, the shared expert's three projections and its down
// -- and three of its packs read the stack instead of a token.  The routed experts cannot be shared (every
// token picks its own eight), so `ffn_moe_device` still runs per token: that is the whole of
// `--device-ffn`'s chain, unchanged, and the same arithmetic, since a batched GEMV reproduces the
// single-row one bit for bit (R109).
static void ffn_half_b(Block & b, hipStream_t s) {
    launch_hc_norm_quant(bs[0].cur, b.hc_ffn_norm, bs[0].xn, NEMBD, s, EPS, bs[0].aq, bs[0].ad, g_nb);
    gemv_b(b.hc_ffn_down, bs[0].aq, bs[0].ad, bs[0].raw, s);     // 260 rows: the mixers' rows
    launch_hc_tail_quant(bs[0].raw, bs[0].loh, bs[0].inj, 256, NHC, bs[0].aq, bs[0].ad, g_nb, s);
    gemv_b(b.hc_ffn_up, bs[0].aq, bs[0].ad, bs[0].gate, s);      // 8192 rows
    launch_hc_pre_quant(bs[0].xn, bs[0].gate, bs[0].mixed, NEMBD, 0.25f, bs[0].aq, bs[0].ad, g_nb, s);
    {
        const DT * wj[4] = {&b.router, &b.sh_gate, &b.sh_up, &b.sh_coef};
        float * oj[4] = {bs[0].logits, bs[0].shg, bs[0].shu, bs[0].shc};
        gemv_multi<4>(wj, bs[0].aq, bs[0].ad, oj, s);              // R114
    }
    // the shared expert: three projections off the one packed `mixed`, one swiglu over the stack, one
    // pack, one down.  Separate outputs a token, not `ffn_half`'s gate|up|coef block, and its own packed
    // buffer, because a batched GEMV strides its rows by the tensor's row count and the pack that feeds
    // the shared expert's down projection must not land on the `mixed` the unions read.
    launch_moe_swiglu_quant(bs[0].shg, bs[0].shu, bs[0].shq, bs[0].shd, g_nb, FF / QK8_0, s);
    gemv_b(b.sh_down, bs[0].shq, bs[0].shd, bs[0].she, s);
    launch_router_topk(bs[0].logits, bs[0].assign, bs[0].rweight, NEXP, KTOP, g_nb, s);
    if (g_dev_ffn_ok) {                               // R113: the whole chunk's experts in one group
        ffn_moe_chunk(b, s, 0, -1, bs[0].she, bs[0].shc, bs[0].ffn, bs[0].cur, bs[0].inj, bs[0].xout);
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
    if (!g_dev_ffn_ok) {
        // R150: hybrid prefill/batch groups consecutive tokens by the set of non-resident experts
        // they touch (up to the block's spare-cache capacity, KTOP).  The router top-k above already
        // computed every token's picks in one launch; one host read + one map update serves the
        // whole group, and the group runs through the same chunk-MoE kernels as a resident chunk
        // with no per-token host round trip.  Groups whose needed experts are already in the spare
        // cache need neither a gather nor a sync; only a group that brings in a new expert waits
        // for the previous group's kernels before overwriting a spare slot.
        const int n = g_nb;
        const size_t il = (size_t)b.il;
        Arena & G = arena_g[il], & U = arena_u[il], & D = arena_d[il];
        HIPCHK(hipStreamSynchronize(s));
        std::vector<int2> all_as((size_t)n * KTOP);
        if (n > 0)
            HIPCHK(hipMemcpy(all_as.data(), bs[0].assign, sizeof(int2) * all_as.size(),
                             hipMemcpyDeviceToHost));
        const int nsp = (int)G.spare_expert.size();
        int tb = 0;
        while (tb < n) {
            std::vector<char> in_group(NEXP, 0);
            std::vector<int> need;
            int te = tb;
            for (; te < n; ++te) {
                std::vector<int> add;
                for (int r = 0; r < KTOP; ++r) {
                    const int e = all_as[(size_t)te * KTOP + (size_t)r].x;
                    const int sl = G.slot[(size_t)e];
                    if (sl >= 0 && sl < G.nres) continue;          // resident
                    if (in_group[(size_t)e]) continue;
                    add.push_back(e);
                }
                if ((int)(need.size() + add.size()) > nsp) break;
                for (int e : add) { in_group[(size_t)e] = 1; need.push_back(e); }
            }
            if (te == tb) {
                // A token has at most KTOP non-resident picks and nsp == KTOP when hybrid is on.
                // Keep a defensive single-token path rather than spinning if an arena has 0 spares.
                if (nsp == 0) break;
                for (int r = 0; r < KTOP; ++r) {
                    const int e = all_as[(size_t)tb * KTOP + (size_t)r].x;
                    if (!in_group[(size_t)e]) { in_group[(size_t)e] = 1; need.push_back(e); }
                }
                te = tb + 1;
            }
            int need_missing = 0;
            for (int e : need) if (G.slot[(size_t)e] < 0) ++need_missing;
            if (need_missing > 0) {
                HIPCHK(hipStreamSynchronize(s));
                std::vector<int> victims;
                for (int i = 0; i < nsp; ++i)
                    if (G.spare_expert[(size_t)i] >= 0 &&
                        !in_group[(size_t)G.spare_expert[(size_t)i]])
                        victims.push_back(i);
                std::sort(victims.begin(), victims.end(), [&](int a, int c) {
                    return G.spare_age[(size_t)a] < G.spare_age[(size_t)c];
                });
                size_t vi = 0;
                for (int e : need) {
                    const int sl = G.slot[(size_t)e];
                    if (sl >= G.nres) {
                        G.spare_age[(size_t)(sl - G.nres)] = ++g_hy_tick;
                        continue;
                    }
                    if (sl >= 0) continue;
                    int pick = -1;
                    for (int i = 0; i < nsp; ++i)
                        if (G.spare_expert[(size_t)i] < 0) { pick = i; break; }
                    if (pick < 0) {
                        while (vi < victims.size()) {
                            const int cand = victims[vi++];
                            if (G.spare_expert[(size_t)cand] >= 0 &&
                                !in_group[(size_t)G.spare_expert[(size_t)cand]]) { pick = cand; break; }
                        }
                    }
                    if (pick < 0) {
                        fprintf(stderr, "hybrid: no spare slot for expert %d (group of %d)\n", e, te - tb);
                        exit(3);
                    }
                    const int sp = G.nres + pick;
                    const int old = G.spare_expert[(size_t)pick];
                    if (old >= 0) {
                        G.slot[(size_t)old] = -1; U.slot[(size_t)old] = -1; D.slot[(size_t)old] = -1;
                    }
                    gather_to(b.ex_gate, e, G.w, sp);
                    gather_to(b.ex_up, e, U.w, sp);
                    gather_to(b.ex_down, e, D.w, sp);
                    G.slot[(size_t)e] = sp; U.slot[(size_t)e] = sp; D.slot[(size_t)e] = sp;
                    G.spare_expert[(size_t)pick] = e;
                    G.spare_age[(size_t)pick] = ++g_hy_tick;
                    ++g_hy_miss;
                }
                upv(G.slot.data(), g_d_slot[il], sizeof(int) * NEXP);
            }
            const int gn = te - tb;
            g_hy_slots += gn;
            ffn_moe_chunk(b, s, tb, gn, bs[(size_t)tb].she, bs[(size_t)tb].shc,
                          bs[(size_t)tb].ffn, nullptr, nullptr, nullptr);
            tb = te;
        }
        if (n > 0) bind_slot(n - 1);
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

// ---------------------------------------------------------------- R159 fused tail packs
// GDN gated RMSNorm + Q8 pack: the launch_gdn_norm_gate<128> wave mapping (one wave64 per value head,
// two values per lane) also quantises the head's four 32-value blocks (lanes 0..15 / 16..31 / ...)
// with the same amax/127 + lrintf arithmetic as launch_quant_q8.  Removes the separate quant launch.
template <int HEADDIM>
__global__ void k_gdn_norm_gate_quant(const float * __restrict__ o, const float * __restrict__ z,
                                      const float * __restrict__ w, float * __restrict__ y, float eps,
                                      int ostride, int zstride, int nblk, int8_t * __restrict__ qs,
                                      __half * __restrict__ d) {
    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    constexpr int PER = HEADDIM / WAVE;
    const size_t base = (size_t)h * HEADDIM;
    const float * op = o + (size_t)t * (size_t)ostride;
    float * yp = y + (size_t)t * (size_t)ostride;
    const float * zp = z + (size_t)t * (size_t)zstride;
    float a[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) a[i] = op[base + lane * PER + i];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) s += a[i] * a[i];
    s = wave_sum(s, lane);
    const float rms = sqrtf(s / (float)HEADDIM + eps);
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int j = lane * PER + i;
        const float v = (a[i] / rms) * w[j] * (1.f / (1.f + __expf(-zp[base + j])));
        yp[base + j] = v;
        a[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
    const float dd = amax / 127.f;
    const float rcp = dd != 0.f ? 1.f / dd : 0.f;
    const int blk = h * (HEADDIM / QK8_0) + lane / 16;
    int8_t * qr = qs + (size_t)t * (size_t)nblk * QK8_0;
    __half * dr = d + (size_t)t * (size_t)nblk;
    const int offblk = (lane % 16) * PER;
#pragma unroll
    for (int i = 0; i < PER; ++i) qr[(size_t)blk * QK8_0 + offblk + i] = (int8_t)lrintf(a[i] * rcp);
    if (lane % 16 == 0) dr[blk] = __float2half(dd);
}
static inline void launch_gdn_norm_gate_quant(const float * o, const float * z, const float * w,
                                              float * y, int n_v_heads, hipStream_t s, float eps,
                                              int ntok, int ostride, int zstride, int8_t * qs,
                                              __half * d) {
    const int nblk = (n_v_heads * 128) / QK8_0;
    k_gdn_norm_gate_quant<128><<<dim3(n_v_heads, ntok), WAVE, 0, s>>>(
        o, z, w, y, eps, ostride, zstride, nblk, qs, d);
}

// attn output gate + Q8 pack: one 64-thread block per 64 values (two 32-value Q8 blocks, one a half
// wave); same `pre/(1+expf(-gate))` and same amax/127 + lrintf bytes as k_attn_gate + k_quant_q8_soa.
__global__ void k_attn_gate_quant(const float * __restrict__ pre, const float * __restrict__ gate,
                                  float * __restrict__ out, int8_t * __restrict__ qs,
                                  __half * __restrict__ d, int n, int nblk) {
    const int t = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    const int i = (int)blockIdx.x * 64 + lane;
    const float v = i < n ? pre[(size_t)t * n + i] * (1.f / (1.f + __expf(-gate[(size_t)t * n + i]))) : 0.f;
    if (i < n) out[(size_t)t * n + i] = v;
    const int half = lane >> 5;
    const int el = lane & 31;
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
    const float dd = amax / 127.f;
    const float rcp = dd != 0.f ? 1.f / dd : 0.f;
    const int blk = (int)blockIdx.x * 2 + half;
    if (blk >= nblk) return;
    qs[(size_t)t * nblk * QK8_0 + (size_t)blk * QK8_0 + el] = (int8_t)lrintf(v * rcp);
    if (el == 0) d[(size_t)t * nblk + blk] = __float2half(dd);
}
static inline void launch_attn_gate_quant(const float * pre, const float * gate, float * out,
                                          int8_t * qs, __half * d, int n, int ntok, hipStream_t s) {
    k_attn_gate_quant<<<dim3((n + 63) / 64, ntok), 64, 0, s>>>(pre, gate, out, qs, d, n, n / QK8_0);
}

// R160: fuse attn qg de-interleave + q head RMSNorm/rope (single-token path).  Same one-wave-per-head
// layout and arithmetic as k_qg_split followed by k_head_rmsnorm_rope, with the gate half written to
// attn_gate and the rotated q written to qnr; `qr` is not needed by the caller.
template <int D>
__global__ void k_attn_qg_qnorm_rope(const float * __restrict__ qg, const float * __restrict__ w,
                                     float * __restrict__ out, float * __restrict__ gate,
                                     int n_heads, int t, float freq_base, int n_dims, float eps) {
    const int h = (int)blockIdx.x;
    if (h >= n_heads) return;
    const int lane = (int)threadIdx.x % WAVE;
    constexpr int KK = D / WAVE;
    const float * src0 = qg + (size_t)h * 2 * D;
    const float * gsrc = src0 + D;
    float * dst = out + (size_t)h * D;
    float * gout = gate + (size_t)h * D;
    float v[KK];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const float xv = src0[lane + k * WAVE];
        v[k] = xv;
        s += xv * xv;
        gout[lane + k * WAVE] = gsrc[lane + k * WAVE];
    }
    s = wave_sum(s, lane);
    const float inv = rsqrtf(s / (float)D + eps);
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int i = lane + k * WAVE;
        v[k] = src0[i] * inv * w[i];
    }
    const float partner = __shfl_xor(v[0], 32);
    const int half = n_dims / 2;
    if (lane < half && n_dims == 64) {
        const float theta_scale = powf(freq_base, -2.0f / (float)n_dims);
        float theta = (float)t;
        for (int i = 0; i < lane; ++i) theta *= theta_scale;
        const float c = cosf(theta), sn = sinf(theta);
        const float x0 = v[0], x1 = partner;
        dst[lane] = x0 * c - x1 * sn;
        dst[lane + half] = x0 * sn + x1 * c;
    }
#pragma unroll
    for (int k = 1; k < KK; ++k) dst[lane + k * WAVE] = v[k];
}
static inline void launch_attn_qg_qnorm_rope(const float * qg, const float * w, float * out,
                                             float * gate, int n_heads, int D, int t,
                                             float freq_base, int n_dims, float eps,
                                             hipStream_t s) {
    if (D == QD)
        k_attn_qg_qnorm_rope<QD><<<n_heads, WAVE, 0, s>>>(qg, w, out, gate, n_heads, t,
                                                         freq_base, n_dims, eps);
    else
        abort();
}

// R161: qg de-interleave + q RMSNorm/rope + the query Hadamard64/Q8 pack in one wave-per-head
// block.  Same per-head 4x64 values as k_attn_qg_qnorm_rope, then the four sibling butterflies and
// half-wave Q8 packs that launch_hadamard64_quant used to run as a separate 64-block launch.
__global__ void k_attn_qg_qnorm_rope_had(const float * __restrict__ qg, const float * __restrict__ w,
                                         float * __restrict__ qnr, float * __restrict__ gate,
                                         int8_t * __restrict__ qs, __half * __restrict__ d,
                                         int n_heads, int t, float freq_base, int n_dims,
                                         float eps) {
    const int h = (int)blockIdx.x;
    if (h >= n_heads) return;
    const int lane = (int)threadIdx.x % WAVE;
    constexpr int D = QD;
    constexpr int KK = D / WAVE;
    const float * src0 = qg + (size_t)h * 2 * D;
    const float * gsrc = src0 + D;
    float * dst = qnr + (size_t)h * D;
    float * gout = gate + (size_t)h * D;
    float v[KK];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int i = lane + k * WAVE;
        const float xv = src0[i];
        v[k] = xv;
        s += xv * xv;
        gout[i] = gsrc[i];
    }
    s = wave_sum(s, lane);
    const float inv = rsqrtf(s / (float)D + eps);
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int i = lane + k * WAVE;
        v[k] = src0[i] * inv * w[i];
    }
    float rot;
    const float partner = __shfl_xor(v[0], 32);
    if (n_dims == 64) {
        const int local = lane & 31;
        const float theta_scale = powf(freq_base, -2.0f / (float)n_dims);
        float theta = (float)t;
        for (int i = 0; i < local; ++i) theta *= theta_scale;
        const float c = cosf(theta), sn = sinf(theta);
        if (lane < 32) rot = v[0] * c - partner * sn;
        else rot = partner * sn + v[0] * c;
    } else {
        rot = v[0];
    }
    const int half = lane >> 5;
    const int el = lane & 31;
    float vals[KK];
    vals[0] = rot;
#pragma unroll
    for (int k = 1; k < KK; ++k) vals[k] = v[k];
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        float y = vals[k];
#pragma unroll
        for (int sh = 1; sh < 64; sh *= 2) {
            const float o = __shfl_xor(y, sh);
            y = (lane & sh) ? (o - y) : (y + o);
        }
        const float val = y * 0.125f;
        dst[lane + k * 64] = val;
        float amax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
        const float dd = amax / 127.f;
        const float rcp = dd != 0.f ? 1.f / dd : 0.f;
        const int blk = (h * 4 + k) * 2 + half;
        qs[(size_t)blk * QK8_0 + el] = (int8_t)lrintf(val * rcp);
        if (el == 0) d[blk] = __float2half(dd);
    }
}

// R160: fuse the post-attention Hadamard64 with the output gate + Q8 pack.  Same block-per-64-values
// grid and the exact k_hadamard64 butterfly, then k_attn_gate_quant's sigmoid product and half-wave
// quantisation; writes `pre` in place as before.
__global__ void k_attn_post_gate_quant(float * __restrict__ pre, const float * __restrict__ gate,
                                       float * __restrict__ out, int8_t * __restrict__ qs,
                                       __half * __restrict__ d, int n, int nblk) {
    const int lane = (int)threadIdx.x;
    const int bi = (int)blockIdx.x;
    const size_t idx = (size_t)bi * 64 + lane;
    float y = pre[idx];
#pragma unroll
    for (int s = 1; s < 64; s *= 2) {
        const float o = __shfl_xor(y, s);
        y = (lane & s) ? (o - y) : (y + o);
    }
    const float val = y * 0.125f;
    pre[idx] = val;
    const float v = val * (1.f / (1.f + __expf(-gate[idx])));
    out[idx] = v;
    const int half = lane >> 5;
    const int el = lane & 31;
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
    const float dd = amax / 127.f;
    const float rcp = dd != 0.f ? 1.f / dd : 0.f;
    const int blk = bi * 2 + half;
    if (blk >= nblk) return;
    qs[(size_t)blk * QK8_0 + el] = (int8_t)lrintf(v * rcp);
    if (el == 0) d[blk] = __float2half(dd);
}
static inline void launch_attn_post_gate_quant(float * pre, const float * gate, float * out,
                                               int8_t * qs, __half * d, int n, hipStream_t s) {
    k_attn_post_gate_quant<<<n / 64, 64, 0, s>>>(pre, gate, out, qs, d, n, n / QK8_0);
}

// R161: single-token selected-attention combine4_nt + post-attention Hadamard/gate/Q8 pack fused.
// One 64-thread block per 64-value chunk (four blocks per query head).  Each lane owns one value:
// the 16-split softmax combine is the same per-value sequential sum as k_attn_combine4_nt (the M/S
// weights are recomputed identically in every block), then the same 64-lane Hadamard butterfly and
// half-wave Q8 pack as k_attn_post_gate_quant.  Avoids the 16-block combine launch and its global
// pre round trip.
__global__ void k_attn_combine_post_gate_quant(const float * __restrict__ pm,
                                               const float * __restrict__ ps,
                                               const float * __restrict__ pacc,
                                               const float * __restrict__ gate,
                                               float * __restrict__ pre,
                                               float * __restrict__ out,
                                               int8_t * __restrict__ qs,
                                               __half * __restrict__ d,
                                               int n, int nblk, int nsplit) {
    const int lane = (int)threadIdx.x;
    const int bi = (int)blockIdx.x;
    const int ncell = 256;
    const int head = bi / (ncell / 64);
    const int chunk = bi - head * (ncell / 64);
    const int dim = chunk * 64 + lane;
    const int idx = bi * 64 + lane;
    float M = -INFINITY;
    for (int q = 0; q < nsplit; ++q) M = fmaxf(M, pm[head * nsplit + q]);
    float S = 0.f, a = 0.f;
    for (int q = 0; q < nsplit; ++q) {
        const float w = __expf(pm[head * nsplit + q] - M);
        S += ps[head * nsplit + q] * w;
        a += pacc[(size_t)(head * nsplit + q) * ncell + dim] * w;
    }
    float y = a / S;
    (void)chunk;
    // Hadamard64 butterfly (same as k_attn_post_gate_quant)
#pragma unroll
    for (int s = 1; s < 64; s *= 2) {
        const float o = __shfl_xor(y, s);
        y = (lane & s) ? (o - y) : (y + o);
    }
    const float val = y * 0.125f;
    pre[idx] = val;
    const float v = val * (1.f / (1.f + __expf(-gate[idx])));
    out[idx] = v;
    const int half = lane >> 5;
    const int el = lane & 31;
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
    const float dd = amax / 127.f;
    const float rcp = dd != 0.f ? 1.f / dd : 0.f;
    const int blk = bi * 2 + half;
    if (blk >= nblk) return;
    qs[(size_t)blk * QK8_0 + el] = (int8_t)lrintf(v * rcp);
    if (el == 0) d[blk] = __float2half(dd);
}

// R160: two independent Hadamard64 buffers in one launch (k and v cell rotations).
__global__ void k_hadamard64_pair(float * __restrict__ a, float * __restrict__ b, int nb) {
    const int lane = (int)threadIdx.x;
    const int bi = (int)blockIdx.x;
    float * v = (bi < nb ? a : b) + (size_t)(bi < nb ? bi : bi - nb) * 64;
    float y = v[lane];
#pragma unroll
    for (int s = 1; s < 64; s *= 2) {
        const float o = __shfl_xor(y, s);
        y = (lane & s) ? (o - y) : (y + o);
    }
    v[lane] = y * 0.125f;
}
static inline void launch_hadamard64_pair(float * a, float * b, int nb, hipStream_t s) {
    k_hadamard64_pair<<<2 * nb, 64, 0, s>>>(a, b, nb);
}

// R161: single-token attention K side fusion.  One launch does the K RMSNorm+NEOX rope, the
// Hadamard64 rotation of K and V, and the main KV cell Q8 write.  Grid = 2*nkv*D/64 = 16 blocks of
// one wave (one per 64-value Hadamard chunk); K blocks recompute the head RMSNorm (same wave_sum
// order as k_head_rmsnorm_rope), rotate chunk 0 with the same rope arithmetic, both K/V chunks run
// the sibling butterfly, write the rotated values back to knr/vf for the optional mirror write, and
// the two 32-value half waves pack the Q8 blocks with the same amax/127 + lrintf arithmetic as
// kv_pack_block (fmax over the same 32 values).  The mirror kv_write_job1 (only t < mir_cap) still
// reads the rotated buffers unchanged.
__global__ void k_attn_kv_rotate_write(const float * __restrict__ kf, const float * __restrict__ kw,
                                       float * __restrict__ knr, float * __restrict__ vf,
                                       int8_t * __restrict__ kq, __half * __restrict__ kd,
                                       int8_t * __restrict__ vq, __half * __restrict__ vd,
                                       int nkv, int D, int T, int cell, float freq_base, float eps,
                                       int n_dims, int pos) {
    const int lane = (int)threadIdx.x;
    const int bi = (int)blockIdx.x;
    const int chunks_per_head = D / 64;
    const int nk_chunks = nkv * chunks_per_head;
    const bool is_v = bi >= nk_chunks;
    const int cb = is_v ? bi - nk_chunks : bi;
    const int head = cb / chunks_per_head;
    const int chunk = cb - head * chunks_per_head;
    const int off = head * D + chunk * 64;
    const float * src = (is_v ? vf : kf) + off;
    float val = src[lane];
    if (!is_v) {
        // RMSNorm of the whole head (D = 256 = 4*64), same wave64 partial tree as head_rmsnorm_rope
        const float * hp = kf + (size_t)head * D;
        constexpr int KK = 4;
        float v[KK];
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < KK; ++k) {
            const float xv = hp[lane + k * 64];
            v[k] = xv;
            ss += xv * xv;
        }
        ss = wave_sum(ss, lane);
        const float inv = rsqrtf(ss / (float)D + eps);
#pragma unroll
        for (int k = 0; k < KK; ++k) {
            const int i = lane + k * 64;
            v[k] = hp[i] * inv * kw[i];
        }
        if (chunk == 0) {
            const float partner = __shfl_xor(v[0], 32);
            const int half = n_dims / 2;
            if (n_dims == 64) {
                const int local = lane & 31;
                const float theta_scale = powf(freq_base, -2.0f / (float)n_dims);
                float theta = (float)pos;
                for (int i = 0; i < local; ++i) theta *= theta_scale;
                const float c = cosf(theta), sn = sinf(theta);
                const float x0 = (lane < 32) ? v[0] : partner;
                const float x1 = (lane < 32) ? partner : v[0];
                val = (lane < 32) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
            } else {
                val = v[0];
            }
            (void)half;
        } else {
            val = v[chunk];
        }
    }
    // Hadamard64 butterfly (same order and 0.125 scale as k_hadamard64_pair)
    float y = val;
#pragma unroll
    for (int s = 1; s < 64; s *= 2) {
        const float o = __shfl_xor(y, s);
        y = (lane & s) ? (o - y) : (y + o);
    }
    val = y * 0.125f;
    float * dst_f = (is_v ? vf : knr) + off;
    dst_f[lane] = val;
    // half-wave Q8 pack (same 32-value amax and rounding as kv_pack_block / kv_write_job1)
    const int h = lane >> 5;
    const int el = lane & 31;
    float amax = fabsf(val);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
    const float dd = amax / 127.f;
    const float rcp = dd != 0.f ? 1.f / dd : 0.f;
    const int nblk = D / QK8_0;
    const int blk = chunk * 2 + h;
    int8_t * qdst = (is_v ? vq : kq) + ((size_t)head * T + cell) * nblk * QK8_0 + blk * QK8_0;
    __half * ddst = (is_v ? vd : kd) + ((size_t)head * T + cell) * nblk + blk;
    qdst[el] = (int8_t)lrintf(val * rcp);
    if (el == 0) *ddst = __float2half(dd);
}
static inline void launch_attn_kv_rotate_write(const float * kf, const float * kw, float * knr,
                                               float * vf, int8_t * kq, __half * kd, int8_t * vq,
                                               __half * vd, int nkv, int D, int T, int cell,
                                               float freq_base, float eps, int n_dims, int pos,
                                               hipStream_t s) {
    const int blocks = 2 * nkv * (D / 64);
    k_attn_kv_rotate_write<<<blocks, 64, 0, s>>>(kf, kw, knr, vf, kq, kd, vq, vd, nkv, D, T, cell,
                                                 freq_base, eps, n_dims, pos);
}

// Hadamard64 + Q8 pack: the same wave64 butterfly, then the two 32-value blocks it produced are
// quantised by the two half waves; the input is still written back in place exactly as before.
__global__ void k_hadamard64_quant(float * __restrict__ x, int8_t * __restrict__ qs,
                                   __half * __restrict__ d) {
    const int lane = (int)threadIdx.x;
    float * v = x + (size_t)blockIdx.x * 64;
    float y = v[lane];
#pragma unroll
    for (int s = 1; s < 64; s *= 2) {
        const float o = __shfl_xor(y, s);
        y = (lane & s) ? (o - y) : (y + o);
    }
    const float val = y * 0.125f;
    v[lane] = val;
    const int half = lane >> 5;
    const int el = lane & 31;
    float amax = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
    const float dd = amax / 127.f;
    const float rcp = dd != 0.f ? 1.f / dd : 0.f;
    const int blk = (int)blockIdx.x * 2 + half;
    qs[(size_t)blk * QK8_0 + el] = (int8_t)lrintf(val * rcp);
    if (el == 0) d[blk] = __float2half(dd);
}
static inline void launch_hadamard64_quant(float * x, int8_t * qs, __half * d, int n_values,
                                           hipStream_t s) {
    k_hadamard64_quant<<<n_values / 64, 64, 0, s>>>(x, qs, d);
}

// R159: head RMSNorm + the partial NEOX rope (ROT=64 -> first 64 dims, 32 pairs) in one wave per
// (token, head).  Norm sum, rsqrtf, `src*inv*w`, theta recurrence and rotation arithmetic are exactly
// k_head_rmsnorm then k_rope_neox; the pair (j, j+32) is exchanged with one `__shfl_xor(..., 32)` so
// no intermediate global write of the 64 rotated values is needed.
__global__ void k_head_rmsnorm_rope(const float * __restrict__ x, const float * __restrict__ w,
                                    float * __restrict__ out, int n_heads, int D, int ntokens,
                                    int pos0, float freq_base, int pos_step, float eps, int n_dims) {
    const int t = (int)blockIdx.x / n_heads;
    if (t >= ntokens) return;
    const int h = (int)blockIdx.x % n_heads;
    const int lane = (int)threadIdx.x % WAVE;
    const int KK = D / WAVE;
    const float * src = x + ((size_t)t * n_heads + h) * D;
    float * dst = out + ((size_t)t * n_heads + h) * D;
    float v[KK];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const float xv = src[lane + k * WAVE];
        s += xv * xv;
    }
    s = wave_sum(s, lane);
    const float inv = rsqrtf(s / (float)D + eps);
#pragma unroll
    for (int k = 0; k < KK; ++k) {
        const int i = lane + k * WAVE;
        v[k] = src[i] * inv * w[i];
    }
    const float partner = __shfl_xor(v[0], 32);
    const int half = n_dims / 2;
    if (lane < half && n_dims == 64) {
        const float theta_scale = powf(freq_base, -2.0f / (float)n_dims);
        float theta = (float)(pos0 + pos_step * t);
        for (int i = 0; i < lane; ++i) theta *= theta_scale;
        const float c = cosf(theta), sn = sinf(theta);
        const float x0 = v[0], x1 = partner;
        dst[lane] = x0 * c - x1 * sn;
        dst[lane + half] = x0 * sn + x1 * c;
    }
#pragma unroll
    for (int k = 1; k < KK; ++k) dst[lane + k * WAVE] = v[k];
}
static inline void launch_head_rmsnorm_rope(const float * x, const float * w, float * out,
                                            int n_heads, int D, int ntokens, int pos0,
                                            float freq_base, hipStream_t s, int pos_step = 1,
                                            float eps = 1e-6f, int n_dims = 64) {
    k_head_rmsnorm_rope<<<n_heads * ntokens, WAVE, 0, s>>>(x, w, out, n_heads, D, ntokens, pos0,
                                                           freq_base, pos_step, eps, n_dims);
}

// R159: GDN conv1d+silu, the q/k L2 norms (q/k blocks each cover exactly two 128-wide heads) and the
// gate/beta recurrence scalars (one extra block) in a single grid of 33 blocks.  The conv block's
// shared copy of its 256 outputs lets the two q/k heads normalise with exactly k_gdn_qk_norm's
// wave_sum order, and the extra block runs k_gdn_gate_beta's 32-thread formulas unchanged.
__global__ void k_gdn_conv_qk_gate(const float * __restrict__ st, float * __restrict__ st_out,
                                   const float * __restrict__ kern, const float * __restrict__ x,
                                   float * __restrict__ y, int channels, int ck, int n_k_heads,
                                   float * __restrict__ gate, float * __restrict__ beta,
                                   const float * __restrict__ ssm_a, const float * __restrict__ ssm_dt,
                                   const float * __restrict__ alpha, const float * __restrict__ beta_in,
                                   int n_v_heads, float eps) {
    __shared__ float sy[256];
    const int tid = (int)threadIdx.x;
    const int conv_blocks = (channels + 255) / 256;
    if ((int)blockIdx.x == conv_blocks) {
        if (tid < n_v_heads) {
            const float a = alpha[tid] + ssm_dt[tid];
            const float sp = a > 20.f ? a : __logf(1.f + __expf(a));
            gate[tid] = ssm_a[tid] * sp;
            beta[tid] = 1.f / (1.f + __expf(-beta_in[tid]));
        }
        return;
    }
    const int c = (int)blockIdx.x * (int)blockDim.x + tid;
    if (c < channels) {
        float acc = 0.f;
        for (int t = 0; t < ck - 1; ++t) acc += kern[c * ck + t] * st[t * channels + c];
        acc += kern[c * ck + ck - 1] * x[c];
        const float val = acc / (1.f + __expf(-acc));
        y[c] = val;
        sy[tid] = val;
        for (int t = 0; t + 2 < ck; ++t) st_out[t * channels + c] = st[(t + 1) * channels + c];
        st_out[(ck - 2) * channels + c] = x[c];
    }
    __syncthreads();
    const int wave = tid / WAVE;
    if ((int)blockIdx.x < n_k_heads && wave < 2) {
        const int h = (int)blockIdx.x * 2 + wave;
        const int lane = tid % WAVE;
        float * p = y + (size_t)h * 128;
        const float a0 = sy[wave * 128 + lane * 2];
        const float a1 = sy[wave * 128 + lane * 2 + 1];
        float s = a0 * a0 + a1 * a1;
        s = wave_sum(s, lane);
        const float inv = 1.f / sqrtf(s + eps);
        p[lane * 2] = a0 * inv;
        p[lane * 2 + 1] = a1 * inv;
    }
}

// ---------------------------------------------------------------- the recurrent block (30 of 40)

static std::vector<float> gdn_block(Block & b, State & S, const std::vector<float> & xin, int t,
                                    hipStream_t s) {
    if (!(g_dev_res && g_dev_x_valid)) upv(xin.data(), g_x, sizeof(float) * xin.size());
    launch_hc_norm_quant(g_x, b.hc_attn_norm, g_xn, NEMBD, s, EPS, g_aq, g_ad, 1);
    trace_cmp_dev("hc_norm-0", g_xn, DIM, trace_token, s);
    if (g_device_mixer && b.hc_attn_down.rows == 260 && b.hc_attn_down.nblk == 256) {
        launch_hc_down_tail_quant(b.hc_attn_down, g_aq, g_ad, g_raw, g_loh, g_inj, g_aq, g_ad,
                                  g_hc_ctr, s);
    } else {
        gemv_dev(b.hc_attn_down, g_aq, g_ad, g_raw, s);
        if (g_device_mixer) {
            // R158: hc_tail + Q8 pack fused (the quantiser reads shared lo instead of global).
            launch_hc_tail_quant(g_raw, g_loh, g_inj, 256, NHC, g_aq, g_ad, 1, s);
        } else {
            HIPCHK(hipStreamSynchronize(s));
            const auto rawh = down(g_raw, 260);
            std::vector<float> lo, inj;
            hc_tail(rawh, lo, inj);
            upv(inj.data(), g_inj, sizeof(float) * inj.size());
            upv(lo.data(), g_loh, sizeof(float) * lo.size());
            pack_dev(g_loh, 256, 0, s);
        }
    }
    const int8_t * aqm = g_aq;
    const __half * adm = g_ad;
    if (g_nb == 1 && g_device_mixer && b.hc_attn_up.rows == DIM && b.hc_attn_up.nblk == 8) {
        launch_hc_up_pre_quant(b.hc_attn_up, g_aq, g_ad, g_xn, g_mixed, NEMBD, 0.25f,
                               g_aq + 4096, g_ad + 64, s);
        aqm = g_aq + 4096; adm = g_ad + 64;
    } else {
        gemv_dev(b.hc_attn_up, g_aq, g_ad, g_gate, s);
        launch_hc_pre_quant(g_xn, g_gate, g_mixed, NEMBD, 0.25f, g_aq, g_ad, 1, s);
    }
    trace_cmp_dev("hc_mixed-0", g_mixed, NEMBD, trace_token, s);
    {
        const DT * wj[2] = {&b.qkvz, &b.beta_alpha};
        float * oj[2] = {g_qkvz, g_ba};
        gemv_multi1<2>(wj, aqm, adm, oj, s);
    }
    // R104: the sync was unconditional and only the trace reads these rows on the host -- 30 blocks a token
    // paid ~10 us each for a comparison that is not compiled out of the path.
    if (trace_block >= 0) {
        HIPCHK(hipStreamSynchronize(s));
        trace_cmp("linear_attn_qkvz-0", down(g_qkvz, D.qkvz_rows()), trace_block);
    }
    k_gdn_conv_qk_gate<<<(D.conv_channels() + 255) / 256 + 1, 256, 0, s>>>(
        S.cst[S.cur], S.cst[1 - S.cur], b.conv1d, g_qkvz, g_qkv, D.conv_channels(), D.conv_k,
        D.n_k_heads, g_gs, g_bs, b.ssm_a, b.ssm_dt, g_ba + D.n_v_heads, g_ba, D.n_v_heads, 1e-6f);
    launch_gdn_step(S.ssm, g_qkv, g_qkv + D.key_dim(), g_qkv + 2 * D.key_dim(), g_gs, g_bs, g_o,
                    D.n_v_heads, D.n_k_heads, s);
    launch_gdn_norm_gate_quant(g_o, g_qkvz + D.z_offset(), b.ssm_norm, g_fin, D.n_v_heads, s, 1e-6f,
                               1, D.inner, D.qkvz_rows(), g_aq, g_ad);
    trace_cmp_dev("final_output-0", g_fin, D.inner, trace_token, s);
    gemv_dev(b.ssm_out, g_aq, g_ad, g_attn, s);
    trace_cmp_dev("linear_attn_out-0", g_attn, NEMBD, trace_token, s);
    if (g_dev_res) {
        S.cur = 1 - S.cur;
        return ffn_half(b, std::vector<float>(), nullptr, s, g_attn);
    }
    launch_hc_post(g_attn, g_x, g_inj, g_cur, NEMBD, s);
    HIPCHK(hipStreamSynchronize(s));
    S.cur = 1 - S.cur;
    const auto cur = down(g_cur, DIM);
    if (trace_block >= 0) trace_cmp("hc_combine-0", cur, trace_token);
    return ffn_half(b, cur, nullptr, s);
}

// ---------------------------------------------------------------- R135: QSA indexer plumbing
// The indexer's k projection is small (128 rows) and its pooled key is the mean of four raw keys,
// RMSNormed and rotated to the first member's position.  Keeping raw keys only in a 4-slot ring (slot
// = pos & 3) is enough: complete blocks are pooled as soon as the fourth member arrives, and the tail
// cells are read from the ordinary KV cache by the gathered attention kernel.
__global__ void k_idx_pool_avg4(const float * __restrict__ raw, float * __restrict__ out, int n_new) {
    const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= n_new * 128) return;
    const int b = i / 128, d = i % 128;
    const float * r = raw + (size_t)(4 * b) * 128 + d;
    out[i] = (r[0] + r[128] + r[256] + r[384]) * 0.25f;
}
__global__ void k_idx_ring_put(float * __restrict__ ring, const float * __restrict__ raw, int n,
                               int tpos) {
    const int d = (int)threadIdx.x;
    if (d >= 128) return;
    // Only the last occurrence of each residue matters; for a chunk of >= 4 tokens the last four cover
    // every slot (the older slots are either already overwritten by the same block or stale).
    const int t0 = n > 4 ? n - 4 : 0;
    for (int t = t0; t < n; ++t) {
        const int s = (tpos + t) & 3;
        ring[s * 128 + d] = raw[(size_t)t * 128 + d];
    }
}
__global__ void k_f32_to_half_cvt(const float * __restrict__ src, __half * __restrict__ dst, int n) {
    const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// R154 debug: measure how much the QSA top-512 block set repeats between steps (for a hot-KV cache).
static bool g_qsa_stats = getenv("GFX906_QWEN4_QSA_STATS") != nullptr;
static std::vector<std::vector<int>> g_qsa_prev;
static uint64_t g_qsa_hit = 0, g_qsa_tot = 0, g_qsa_calls = 0;
static void qsa_stats_record(int key, const int * top_dev, hipStream_t s) {
    if (!g_qsa_stats) return;
    if ((int)g_qsa_prev.size() <= key) g_qsa_prev.resize((size_t)key + 1);
    std::vector<int> cur(512);
    HIPCHK(hipMemcpy(cur.data(), top_dev, sizeof(int) * 512, hipMemcpyDeviceToHost));
    auto & prev = g_qsa_prev[(size_t)key];
    if (prev.size() == 512) {
        std::vector<int> a = prev, b = cur;
        std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
        int h = 0;
        for (int i = 0, j = 0; i < 512 && j < 512;) {
            if (a[i] == b[j]) { ++h; ++i; ++j; } else if (a[i] < b[j]) ++i; else ++j;
        }
        g_qsa_hit += (uint64_t)h; g_qsa_tot += 512; ++g_qsa_calls;
    }
    prev = std::move(cur);
}
struct QsaStatsPrinter { ~QsaStatsPrinter() {
    if (g_qsa_stats && g_qsa_tot)
        fprintf(stderr, "qsa stats: %llu/%llu blocks repeat vs previous step (%.1f%%, %llu calls)\n",
                (unsigned long long)g_qsa_hit, (unsigned long long)g_qsa_tot,
                100.0 * (double)g_qsa_hit / (double)g_qsa_tot, (unsigned long long)g_qsa_calls);
} };
static QsaStatsPrinter g_qsa_stats_printer;

// R154: hot-block cache gather for host KV.  The 4-cell blocks selected by the indexer are copied into
// a compact VRAM selection buffer; repeated blocks are served from a per-State direct-mapped VRAM cache
// (a block is tagged, and a per-slot atomic exchange serialises colliding selected blocks).  The
// compact path serves single-token decode and QSA prefill chunks (the chunk loops per token over its
// gathered top-k); non-QSA dense attention reads the VRAM mirror of cells < 2048.
// One 64-thread block per selected 4-cell block; blocks 512..514 handle the unpooled tail cells.
__global__ void k_kv_hot_gather(const int * __restrict__ top, int pos,
                                const int8_t * __restrict__ skq, const __half * __restrict__ skd,
                                const int8_t * __restrict__ svq, const __half * __restrict__ svd,
                                int src_stride,
                                int * __restrict__ tag,
                                int8_t * __restrict__ ckq, __half * __restrict__ ckd,
                                int8_t * __restrict__ cvq, __half * __restrict__ cvd,
                                int nb,
                                int8_t * __restrict__ dkq, __half * __restrict__ dkd,
                                int8_t * __restrict__ dvq, __half * __restrict__ dvd,
                                int nblk, int nsel_stride) {
    const int kqb = nblk * QK8_0;
    const int kdb = nblk * (int)sizeof(__half);
    const int bi = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    const int n_tail = (pos + 1) & 3;
    if (bi < 512) {
        const int b = top[bi];
        __shared__ int sh_old, sh_slot;
        if (t == 0) {
            const int slot = b & (nb - 1);
            int old;
            while (true) {
                old = atomicExch(&tag[slot], -2);
                if (old != -2) break;
            }
            sh_old = old; sh_slot = slot;
        }
        __syncthreads();
        const int slot = sh_slot;
        const bool hit = (sh_old == b);
        const int ci0 = bi * 4;
        for (int idx = t; idx < 128; idx += 64) {
            const int cellIdx = idx >> 4;
            const int w = idx & 15;
            const int kv = cellIdx >> 2, m = cellIdx & 3;
            const int cell = b * 4 + m;
            const size_t hbytes = ((size_t)kv * src_stride + cell) * kqb + (size_t)w * 16;
            const size_t cbytes = (((size_t)slot * NKVH + kv) * 4 + m) * kqb + (size_t)w * 16;
            const size_t dbytes = ((size_t)kv * nsel_stride + ci0 + m) * kqb + (size_t)w * 16;
            if (hit) {
                const int4 x = *reinterpret_cast<const int4 *>((const uint8_t *)ckq + cbytes);
                *reinterpret_cast<int4 *>((uint8_t *)dkq + dbytes) = x;
                const int4 y = *reinterpret_cast<const int4 *>((const uint8_t *)cvq + cbytes);
                *reinterpret_cast<int4 *>((uint8_t *)dvq + dbytes) = y;
            } else {
                const int4 x = *reinterpret_cast<const int4 *>((const uint8_t *)skq + hbytes);
                *reinterpret_cast<int4 *>((uint8_t *)dkq + dbytes) = x;
                *reinterpret_cast<int4 *>((uint8_t *)ckq + cbytes) = x;
                const int4 y = *reinterpret_cast<const int4 *>((const uint8_t *)svq + hbytes);
                *reinterpret_cast<int4 *>((uint8_t *)dvq + dbytes) = y;
                *reinterpret_cast<int4 *>((uint8_t *)cvq + cbytes) = y;
            }
        }
        if (t < 8) {
            const int cellIdx = t;
            const int kv = cellIdx >> 2, m = cellIdx & 3;
            const int cell = b * 4 + m;
            const size_t hbytes = ((size_t)kv * src_stride + cell) * kdb;
            const size_t cbytes = (((size_t)slot * NKVH + kv) * 4 + m) * kdb;
            const size_t dbytes = ((size_t)kv * nsel_stride + ci0 + m) * kdb;
            if (hit) {
                const int4 x = *reinterpret_cast<const int4 *>((const uint8_t *)ckd + cbytes);
                *reinterpret_cast<int4 *>((uint8_t *)dkd + dbytes) = x;
                const int4 y = *reinterpret_cast<const int4 *>((const uint8_t *)cvd + cbytes);
                *reinterpret_cast<int4 *>((uint8_t *)dvd + dbytes) = y;
            } else {
                const int4 x = *reinterpret_cast<const int4 *>((const uint8_t *)skd + hbytes);
                *reinterpret_cast<int4 *>((uint8_t *)dkd + dbytes) = x;
                *reinterpret_cast<int4 *>((uint8_t *)ckd + cbytes) = x;
                const int4 y = *reinterpret_cast<const int4 *>((const uint8_t *)svd + hbytes);
                *reinterpret_cast<int4 *>((uint8_t *)dvd + dbytes) = y;
                *reinterpret_cast<int4 *>((uint8_t *)cvd + cbytes) = y;
            }
        }
        __syncthreads();
        if (t == 0) {
            __threadfence();
            tag[slot] = hit ? sh_old : b;
        }
    } else if (bi < 512 + n_tail) {
        const int ti = bi - 512;
        const int cell = pos - n_tail + 1 + ti;
        const int ci = 2048 + ti;
        // tail kq/vq: 2 kv x 16 int4 = 32 each
        if (t < 32) {
            const int kv = t >> 4, w = t & 15;
            const size_t hbytes = ((size_t)kv * src_stride + cell) * kqb + (size_t)w * 16;
            const size_t dbytes = ((size_t)kv * nsel_stride + ci) * kqb + (size_t)w * 16;
            *reinterpret_cast<int4 *>((uint8_t *)dkq + dbytes) =
                *reinterpret_cast<const int4 *>((const uint8_t *)skq + hbytes);
            *reinterpret_cast<int4 *>((uint8_t *)dvq + dbytes) =
                *reinterpret_cast<const int4 *>((const uint8_t *)svq + hbytes);
        }
        if (t < 4) {
            const int kv = t >> 1;
            const int is_v = t & 1;
            const size_t hbytes = ((size_t)kv * src_stride + cell) * kdb;
            const size_t dbytes = ((size_t)kv * nsel_stride + ci) * kdb;
            const int4 x = *reinterpret_cast<const int4 *>(
                (const uint8_t *)(is_v ? svd : skd) + hbytes);
            *reinterpret_cast<int4 *>((uint8_t *)(is_v ? dvd : dkd) + dbytes) = x;
        }
    }
}

static void hot_gather(State & S, const int * top_dev, int pos, hipStream_t s) {
    if (!S.hot_nb) return;
    k_kv_hot_gather<<<515, 64, 0, s>>>(top_dev, pos, S.kq, S.kd, S.vq, S.vd, S.cap,
                                       S.hot_tag, S.hot_kq, S.hot_kd, S.hot_vq, S.hot_vd,
                                       S.hot_nb, g_hot_kq, g_hot_kd, g_hot_vq, g_hot_vd, QNB, 2051);
}

static void idx_update_prefill(Block & b, State & S, const float * raw, int n, int tpos,
                               hipStream_t s) {
    k_idx_ring_put<<<1, 128, 0, s>>>(S.ik_ring, raw, n, tpos);
    if (n >= 4 && (n & 3) == 0 && (tpos & 3) == 0) {
        const int nb = n / 4, b0 = tpos / 4;
        const int grid = (nb * 128 + 255) / 256;
        k_idx_pool_avg4<<<grid, 256, 0, s>>>(raw, g_idx_ptmp, nb);
        launch_head_rmsnorm_rope(g_idx_ptmp, b.ik_norm, g_idx_ptmp2, 1, 128, nb, tpos, ROPE_BASE,
                                 s, 4, 1e-6f, ROT);
        k_f32_to_half_cvt<<<grid, 256, 0, s>>>(g_idx_ptmp2, S.ik_pool + (size_t)b0 * 128, nb * 128);
    }
}
static void idx_update_one(Block & b, State & S, const float * raw, int pos, hipStream_t s) {
    k_idx_ring_put<<<1, 128, 0, s>>>(S.ik_ring, raw, 1, pos);
    if (pos >= 3 && (pos & 3) == 3) {
        k_idx_pool_avg4<<<1, 256, 0, s>>>(S.ik_ring, g_idx_ptmp, 1);
        launch_head_rmsnorm_rope(g_idx_ptmp, b.ik_norm, g_idx_ptmp2, 1, 128, 1, pos - 3,
                                 ROPE_BASE, s, 4, 1e-6f, ROT);
        k_f32_to_half_cvt<<<1, 256, 0, s>>>(g_idx_ptmp2, S.ik_pool + (size_t)(pos / 4) * 128, 128);
    }
}

// ---------------------------------------------------------------- the attention block (10 of 40)

static std::vector<float> attn_block(Block & b, State & S, const std::vector<float> & xin, int t,
                                     hipStream_t s, int * topk_out) {
    if (!(g_dev_res && g_dev_x_valid)) upv(xin.data(), g_x, sizeof(float) * xin.size());
    launch_hc_norm_quant(g_x, b.hc_attn_norm, g_xn, NEMBD, s, EPS, g_aq, g_ad, 1);
    if (g_device_mixer && b.hc_attn_down.rows == 260 && b.hc_attn_down.nblk == 256) {
        launch_hc_down_tail_quant(b.hc_attn_down, g_aq, g_ad, g_raw, g_loh, g_inj, g_aq, g_ad,
                                  g_hc_ctr, s);
    } else {
        gemv_dev(b.hc_attn_down, g_aq, g_ad, g_raw, s);
        if (g_device_mixer) {
            // R158: hc_tail + Q8 pack fused (the quantiser reads shared lo instead of global).
            launch_hc_tail_quant(g_raw, g_loh, g_inj, 256, NHC, g_aq, g_ad, 1, s);
        } else {
            HIPCHK(hipStreamSynchronize(s));
            const auto rawh = down(g_raw, 260);
            std::vector<float> lo, inj;
            hc_tail(rawh, lo, inj);
            upv(inj.data(), g_inj, sizeof(float) * inj.size());
            upv(lo.data(), g_loh, sizeof(float) * lo.size());
            pack_dev(g_loh, 256, 0, s);
        }
    }
    const int8_t * aqm = g_aq;
    const __half * adm = g_ad;
    if (g_nb == 1 && g_device_mixer && b.hc_attn_up.rows == DIM && b.hc_attn_up.nblk == 8) {
        launch_hc_up_pre_quant(b.hc_attn_up, g_aq, g_ad, g_xn, g_mixed, NEMBD, 0.25f,
                               g_aq + 4096, g_ad + 64, s);
        aqm = g_aq + 4096; adm = g_ad + 64;
    } else {
        gemv_dev(b.hc_attn_up, g_aq, g_ad, g_gate, s);
        launch_hc_pre_quant(g_xn, g_gate, g_mixed, NEMBD, 0.25f, g_aq, g_ad, 1, s);
    }
    if (g_idx_on) {
        const DT * wj[5] = {&b.wq, &b.wk, &b.wv, &b.iq, &b.ik};
        float * oj[5] = {g_qg, g_kf, g_vf, g_iq, g_ik};
        gemv_multi1<5>(wj, aqm, adm, oj, s);
        launch_head_rmsnorm_rope(g_iq, b.iq_norm, g_iqn, 4, 128, 1, t, ROPE_BASE, s, 1, 1e-6f, ROT);
        idx_update_one(b, S, g_ik, t, s);
    } else {
        const DT * wj[3] = {&b.wq, &b.wk, &b.wv};
        float * oj[3] = {g_qg, g_kf, g_vf};
        gemv_multi1<3>(wj, aqm, adm, oj, s);
    }
    // R104: the split is a kernel, not a 64 KB round trip -- no sync, no copy, no host loop
    k_attn_qg_qnorm_rope_had<<<NQH, WAVE, 0, s>>>(g_qg, b.q_norm, g_qnr, g_attn_gate, g_aq2, g_ad2,
                                                  NQH, t, ROPE_BASE, ROT, 1e-6f);
    if (QD == 256 && NKVH == 2 && ROT == 64) {
        launch_attn_kv_rotate_write(g_kf, b.k_norm, g_knr, g_vf, S.kq, S.kd, S.vq, S.vd, NKVH, QD,
                                    S.cap, t, ROPE_BASE, 1e-6f, ROT, t, s);
        if (S.mir_cap && t < S.mir_cap) {
            kv_job mjob{g_knr, g_vf, S.mir_kq, S.mir_kd, S.mir_vq, S.mir_vd, t};
            launch_kv_write_job1(mjob, NKVH, QD, S.mir_cap, s, 128);
        }
    } else {
        launch_head_rmsnorm_rope(g_kf, b.k_norm, g_knr, NKVH, QD, 1, t, ROPE_BASE, s, 1, 1e-6f, ROT);
        launch_hadamard64_pair(g_knr, g_vf, (NKVH * QD) / 64, s);   // the cell's rotation (R75/R76)
        kv_job job{g_knr, g_vf, S.kq, S.kd, S.vq, S.vd, t};
        launch_kv_write_job1(job, NKVH, QD, S.cap, s, 128);
        if (S.mir_cap && t < S.mir_cap) {
            kv_job mjob{g_knr, g_vf, S.mir_kq, S.mir_kd, S.mir_vq, S.mir_vd, t};
            launch_kv_write_job1(mjob, NKVH, QD, S.mir_cap, s, 128);
        }
    }
    {   // the query over the cells written so far.  R115: the kernel reads the cache with its own cell
        // stride (`S.cap`) instead of a compacted copy, so the four `hipMemcpy2DAsync` of the whole prefix
        // that used to be here -- O(pos) device traffic and four launches a token per attention layer -- are
        // gone.  The cells, their values and their order are the same, so this is bit-identical.
        // the query leaves in the same basis the cells hold.  R116: the rotation and the pack are on the
        // device now -- they were a D2H copy, a host double-precision butterfly, a host pack and two H2D
        // copies, all behind a `hipStreamSynchronize`, once per token per attention layer.  The kernel's
        // fp32 butterfly agrees with the host reference to 4.8e-07 (R76), so this arm is checked by KL.
        // R161: the query Hadamard64 + Q8 pack is fused into k_attn_qg_qnorm_rope_had above.
        // the split count is chosen from the cells this query actually reads, not from the cache's
        // capacity: at ten cells the 4-way split reproduces the harness's KL to the digit (9.127e-03)
        // and 16 splits -- 16 partial sums, most of them nearly empty, each rounded into ps/pacc --
        // cost 20% of the whole model's KL (1.095e-02).  R79.
        if (g_idx_on && t >= 2048) {
            launch_qsa_score_nt(S.ik_pool, g_iqn, g_idx_score, t, g_idx_max_pool, 1, s);
            launch_qsa_topk_any(g_idx_score, g_itop, t, g_idx_max_pool, 1, s, g_idx_max_pool);
            qsa_stats_record(4 * NBLK + (int)(&b - B.data()), g_itop, s);
            if (S.kv_host && S.hot_nb) {
                hot_gather(S, g_itop, t, s);
                launch_attn_split4g_q8_nt_sel(g_aq2, g_ad2, g_hot_kq, g_hot_kd, g_hot_vq, g_hot_vd,
                                              g_pre, S.pm, S.ps, S.pacc, g_hot_ident, 2051, NQH,
                                              NKVH, t, 1, QNB, s, 2051, false);
            } else {
                launch_qsa_expand_pos(g_itop, g_isel, t, 2051, 1, 2051, s);
                launch_attn_split4g_q8_nt_sel(g_aq2, g_ad2, S.kq, S.kd, S.vq, S.vd, g_pre, S.pm, S.ps,
                                              S.pacc, g_isel, 2051, NQH, NKVH, t, 1, QNB, s, S.cap,
                                              false);
            }
        } else {
            const int nsplit = (t + 1) <= 64 ? 4 : 16;
            if (S.mir_cap && t < S.mir_cap)
                launch_attn_split4g_q8(g_aq2, g_ad2, S.mir_kq, S.mir_kd, S.mir_vq, S.mir_vd,
                                       g_pre, S.pm, S.ps, S.pacc, NQH, NKVH, t + 1, QNB, nsplit,
                                       s, S.mir_cap);
            else
                launch_attn_split4g_q8(g_aq2, g_ad2, S.kq, S.kd, S.vq, S.vd, g_pre, S.pm, S.ps,
                                       S.pacc, NQH, NKVH, t + 1, QNB, nsplit, s, S.cap);
        }
    }
    // R116: the output gate is the q GEMV's second half, on the device, so the whole attention block is
    // issued on the stream with no round trip and no sync (it had one sync and five copies a token).
    // R161: the selected-attention path folds combine4_nt into the Hadamard/gate/Q8 pack.
    if (g_idx_on && t >= 2048)
        k_attn_combine_post_gate_quant<<<G4 / 64, 64, 0, s>>>(S.pm, S.ps, S.pacc, g_attn_gate,
                                                             g_pre, g_gated, g_aq, g_ad, G4,
                                                             G4 / QK8_0, 16);
    else
        launch_attn_post_gate_quant(g_pre, g_attn_gate, g_gated, g_aq, g_ad, G4, s);
    gemv_dev(b.wo, g_aq, g_ad, g_attn, s);           // hc_post reads g_attn on the same stream: no sync
    if (g_dev_res) return ffn_half(b, std::vector<float>(), topk_out, s, g_attn);
    launch_hc_post(g_attn, g_x, g_inj, g_cur, NEMBD, s);
    HIPCHK(hipStreamSynchronize(s));
    const auto cur = down(g_cur, DIM);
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
    launch_hc_norm_quant(bs[0].x, norm, bs[0].xn, NEMBD, s, EPS, bs[0].aq, bs[0].ad, g_nb);
    gemv_b(b.hc_attn_down, bs[0].aq, bs[0].ad, bs[0].raw, s);
    launch_hc_tail_quant(bs[0].raw, bs[0].loh, bs[0].inj, 256, NHC, bs[0].aq, bs[0].ad, g_nb, s);
    gemv_b(b.hc_attn_up, bs[0].aq, bs[0].ad, bs[0].gate, s);      // 8192 rows: stride DIM
    launch_hc_pre_quant(bs[0].xn, bs[0].gate, bs[0].mixed, NEMBD, 0.25f, bs[0].aq, bs[0].ad, g_nb, s);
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
    if (g_gdn_capture) {
        HIPCHK(hipMemcpyAsync(g_cap_qkvz + ((size_t)il * CAP_ROWS) * (size_t)D.qkvz_rows(), bs[0].qkvz,
                              sizeof(float) * (size_t)g_nb * (size_t)D.qkvz_rows(),
                              hipMemcpyDeviceToDevice, s));
        HIPCHK(hipMemcpyAsync(g_cap_gs + ((size_t)il * CAP_ROWS) * (size_t)D.n_v_heads, bs[0].gs,
                              sizeof(float) * (size_t)g_nb * (size_t)D.n_v_heads,
                              hipMemcpyDeviceToDevice, s));
        HIPCHK(hipMemcpyAsync(g_cap_bs + ((size_t)il * CAP_ROWS) * (size_t)D.n_v_heads, bs[0].bs,
                              sizeof(float) * (size_t)g_nb * (size_t)D.n_v_heads,
                              hipMemcpyDeviceToDevice, s));
    }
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
    } else if (g_mchunk) {
        for (int sq = 0; sq < g_num_seq; ++sq) {
            const int off = g_seq_off[sq], k = g_seq_n[sq];
            if (!k) continue;
            State & S = (*g_mst[sq])[(size_t)il];
            if (k >= 2) {
                launch_gdn_conv_nt(S.cst[S.cur], S.cst[1 - S.cur], b.conv1d, bs[off].qkvz,
                                   bs[off].qkv, D.conv_channels(), D.conv_k, k, D.qkvz_rows(),
                                   D.conv_channels(), s);
                S.cur = 1 - S.cur;
            } else {
                launch_gdn_conv(S.cst[S.cur], S.cst[1 - S.cur], b.conv1d, bs[off].qkvz,
                                bs[off].qkv, D.conv_channels(), D.conv_k, s);
                S.cur = 1 - S.cur;
            }
        }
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
    } else if (g_mchunk) {
        for (int sq = 0; sq < g_num_seq; ++sq) {
            const int off = g_seq_off[sq], k = g_seq_n[sq];
            if (!k) continue;
            State & S = (*g_mst[sq])[(size_t)il];
            if (k >= 2) {
                launch_gdn_step_nt(S.ssm, bs[off].qkv, bs[off].qkv + D.key_dim(),
                                   bs[off].qkv + 2 * D.key_dim(), bs[off].gs, bs[off].bs,
                                   bs[off].o, D.n_v_heads, D.n_k_heads, k, D.conv_channels(),
                                   D.conv_channels(), D.n_v_heads, D.inner, 32, s);
            } else {
                launch_gdn_step(S.ssm, bs[off].qkv, bs[off].qkv + D.key_dim(),
                                bs[off].qkv + 2 * D.key_dim(), bs[off].gs, bs[off].bs, bs[off].o,
                                D.n_v_heads, D.n_k_heads, s);
            }
        }
    } else {
        for (int t = 0; t < g_nb; ++t) {
            bind_slot(t);
            State & S = slot_state(il, t);
            launch_gdn_step(S.ssm, g_qkv, g_qkv + D.key_dim(), g_qkv + 2 * D.key_dim(), g_gs, g_bs, g_o,
                            D.n_v_heads, D.n_k_heads, s);
        }
    }
    launch_gdn_norm_gate_quant(bs[0].o, bs[0].qkvz + D.z_offset(), b.ssm_norm, bs[0].fin,
                               D.n_v_heads, s, 1e-6f, g_nb, D.inner, D.qkvz_rows(), bs[0].aq,
                               bs[0].ad);
    trace_cmp_dev("final_output-0", bs[0].fin, D.inner, 0, s);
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
    const int pstep = g_prefill ? 1 : 0;
    if (g_idx_on) {
        // The indexer's q/k projections share the attention activation (and K = 2048, nblk 64), so they
        // fold into the same multi-job GEMV: five jobs, one activation read and one launch per chunk.
        const DT * wj[5] = {&b.wq, &b.wk, &b.wv, &b.iq, &b.ik};
        float * oj[5] = {bs[0].qg, bs[0].kf, bs[0].vf, bs[0].iq, bs[0].ik};
        gemv_multi<5>(wj, bs[0].aq, bs[0].ad, oj, s);
        if (g_gdn_capture && il < NBLK) {
            HIPCHK(hipMemcpyAsync(g_cap_ik + ((size_t)il * CAP_ROWS) * 128, bs[0].ik,
                                  sizeof(float) * (size_t)g_nb * 128,
                                  hipMemcpyDeviceToDevice, s));
        }
        launch_head_rmsnorm(bs[0].iq, b.iq_norm, bs[0].iqn, 4, 128, g_nb, s);
        if (g_mchunk) {
            for (int sq = 0; sq < g_num_seq; ++sq) {
                const int off = g_seq_off[sq], k = g_seq_n[sq];
                if (!k) continue;
                const int pos0 = g_slot_pos[off];
                launch_rope_neox(bs[(size_t)off].iqn, 4, 128, ROT, k, pos0, ROPE_BASE, s, 1);
                State & S = (*g_mst[sq])[(size_t)il];
                if (k >= 4 && (pos0 & 3) == 0 && (k & 3) == 0)
                    idx_update_prefill(b, S, bs[(size_t)off].ik, k, pos0, s);
                else
                    for (int i = 0; i < k; ++i)
                        idx_update_one(b, S, bs[(size_t)off].ik + (size_t)i * 128, pos0 + i, s);
            }
        } else {
            launch_rope_neox(bs[0].iqn, 4, 128, ROT, g_nb, tpos, ROPE_BASE, s, pstep);
            if (g_prefill) {
                if (g_nb == 1) idx_update_one(b, slot_state(il, 0), bs[0].ik, tpos, s);
                else idx_update_prefill(b, slot_state(il, 0), bs[0].ik, g_nb, tpos, s);
            } else {
                for (int t = 0; t < g_nb; ++t)
                    idx_update_one(b, slot_state(il, t), bs[(size_t)t].ik, tpos, s);
            }
        }
    } else {
        const DT * wj[3] = {&b.wq, &b.wk, &b.wv};
        float * oj[3] = {bs[0].qg, bs[0].kf, bs[0].vf};
        gemv_multi<3>(wj, bs[0].aq, bs[0].ad, oj, s);              // R114
    }
    // R118: everything in the attention block that does not read the previous token's cell is one launch
    // for the chunk now.  The per-token loop below held eleven launches a token that were `grid.y`-shaped
    // all along: the q/gate de-interleave, two norms, two ropes, four Hadamards, the q8 pack and the cell
    // write.  What stays per token is the *attention* itself (token t reads a prefix of length pos+1) and
    // the output gate, which needs that token's `pre`.
    launch_qg_split(bs[0].qg, bs[0].qr, bs[0].attn_gate, G4, QD, s, g_nb, G4, G4);
    launch_head_rmsnorm(bs[0].qr, b.q_norm, bs[0].qnr, NQH, QD, g_nb, s);
    if (g_mchunk) {
        for (int sq = 0; sq < g_num_seq; ++sq) {
            const int off = g_seq_off[sq], k = g_seq_n[sq];
            if (k) launch_rope_neox(bs[(size_t)off].qnr, NQH, QD, ROT, k, g_slot_pos[off], ROPE_BASE, s, 1);
        }
    } else {
        launch_rope_neox(bs[0].qnr, NQH, QD, ROT, g_nb, tpos, ROPE_BASE, s, pstep);
    }
    launch_head_rmsnorm(bs[0].kf, b.k_norm, bs[0].knr, NKVH, QD, g_nb, s);
    if (g_mchunk) {
        for (int sq = 0; sq < g_num_seq; ++sq) {
            const int off = g_seq_off[sq], k = g_seq_n[sq];
            if (k) launch_rope_neox(bs[(size_t)off].knr, NKVH, QD, ROT, k, g_slot_pos[off], ROPE_BASE, s, 1);
        }
    } else {
        launch_rope_neox(bs[0].knr, NKVH, QD, ROT, g_nb, tpos, ROPE_BASE, s, pstep);
    }
    launch_hadamard64(bs[0].knr, g_nb * NKVH * QD, s);      // the stacks are contiguous, so 8 tokens is
    launch_hadamard64(bs[0].vf, g_nb * NKVH * QD, s);       // one call over 8x the values
    launch_hadamard64_quant(bs[0].qnr, bs[0].woq, bs[0].wod, g_nb * G4, s);
    {
        // the cell writes: one job a token, all in one launch.  Every slot shares `cap` in both paths
        // (the batch allocates one capacity for the run), and the per-token pointers are in the job.
        if (g_nb == 1) {
            // one token: no job array to upload (an H2D copy a token a layer is what R116 removed)
            State & St = slot_state(il, 0);
            const int pos1 = g_mchunk ? g_slot_pos[0] : tpos;
            kv_job job{bs[0].knr, bs[0].vf, St.kq, St.kd, St.vq, St.vd, pos1};
            launch_kv_write_job1(job, NKVH, QD, St.cap, s, 128);
            if (St.mir_cap && pos1 < St.mir_cap) {
                kv_job mjob{bs[0].knr, bs[0].vf, St.mir_kq, St.mir_kd, St.mir_vq, St.mir_vd, pos1};
                launch_kv_write_job1(mjob, NKVH, QD, St.mir_cap, s, 128);
            }
        } else {
            std::vector<kv_job> jobs((size_t)g_nb);
            std::vector<kv_job> mjobs;
            const int mcap0 = slot_state(il, 0).mir_cap;
            for (int t = 0; t < g_nb; ++t) {
                State & St = slot_state(il, t);
                const int p = g_mchunk ? g_slot_pos[t] : (g_prefill ? tpos + t : tpos);
                jobs[(size_t)t] = kv_job{bs[(size_t)t].knr, bs[(size_t)t].vf, St.kq, St.kd, St.vq,
                                         St.vd, p};
                if (St.mir_cap && p >= 0 && p < St.mir_cap)
                    mjobs.push_back(kv_job{bs[(size_t)t].knr, bs[(size_t)t].vf, St.mir_kq,
                                           St.mir_kd, St.mir_vq, St.mir_vd, p});
            }
            upv(jobs.data(), g_kvjobs, sizeof(kv_job) * (size_t)g_nb);
            launch_kv_write_jobs_vec(g_kvjobs, g_nb, NKVH, QD, slot_state(il, 0).cap, s, 128);
            if (!mjobs.empty()) {
                upv(mjobs.data(), g_kvjobs_m, sizeof(kv_job) * mjobs.size());
                launch_kv_write_jobs_vec(g_kvjobs_m, (int)mjobs.size(), NKVH, QD, mcap0, s, 128);
            }
        }
    }
    // R120: the chunk's attention is one launch (`blockIdx.z` = the token) and the three elementwise steps
    // after it are one launch each over the same stacks -- each token writes its own `pre`/`attn_gate`/
    // `gated`/`woq` slice, so nothing collides and the arithmetic per token is unchanged.  The per-token
    // pair is kept as the arm this is measured against (`GFX906_QWEN4_NO_ATTN_NT`), and for the batch path,
    // whose slots are independent sequences with their own `State` (so the per-token scratch is already
    // there, but their positions are all the same and the chunk kernel's `T0 + z` does not hold).
    if (g_mchunk) {
        for (int sq = 0; sq < g_num_seq; ++sq) {
            const int off = g_seq_off[sq], k = g_seq_n[sq];
            if (!k) continue;
            State & S = (*g_mst[sq])[(size_t)il];
            const int pos0 = g_slot_pos[off];
            const bool uniform = !(g_idx_on && pos0 < 2048 && pos0 + k > 2048);
            if (k >= 2 && g_attn_nt && uniform) {
                if (g_idx_on && pos0 >= 2048) {
                    launch_qsa_score_nt(S.ik_pool, bs[(size_t)off].iqn, g_idx_score, pos0,
                                        g_idx_max_pool, k, s);
                    launch_qsa_topk_any(g_idx_score, bs[(size_t)off].itop, pos0, g_idx_max_pool, k, s,
                                          g_idx_max_pool);
                    if (S.kv_host && S.hot_nb) {
                        for (int i = 0; i < k; ++i) {
                            const int tz = pos0 + i;
                            hot_gather(S, bs[(size_t)off].itop + (size_t)i * 512, tz, s);
                            launch_attn_split4g_q8_nt_sel(bs[(size_t)(off + i)].woq,
                                                          bs[(size_t)(off + i)].wod,
                                                          g_hot_kq, g_hot_kd, g_hot_vq, g_hot_vd,
                                                          bs[(size_t)(off + i)].pre, S.pm, S.ps,
                                                          S.pacc, g_hot_ident, 2051, NQH, NKVH, tz,
                                                          1, QNB, s, 2051);
                        }
                    } else {
                        launch_qsa_expand_pos(bs[(size_t)off].itop, bs[(size_t)off].isel, pos0, 2051, k,
                                              2051, s);
                        launch_attn_split4g_q8_nt_sel(bs[(size_t)off].woq, bs[(size_t)off].wod,
                                                      S.kq, S.kd, S.vq, S.vd, bs[(size_t)off].pre,
                                                      bs[(size_t)off].att_pm, bs[(size_t)off].att_ps,
                                                      bs[(size_t)off].att_pacc, bs[(size_t)off].isel,
                                                      2051, NQH, NKVH, pos0, k, QNB, s, S.cap);
                    }
                } else {
                    if (S.mir_cap && pos0 + k <= S.mir_cap)
                        launch_attn_split4g_q8_nt(bs[(size_t)off].woq, bs[(size_t)off].wod,
                                                  S.mir_kq, S.mir_kd, S.mir_vq, S.mir_vd,
                                                  bs[(size_t)off].pre, bs[(size_t)off].att_pm,
                                                  bs[(size_t)off].att_ps, bs[(size_t)off].att_pacc,
                                                  NQH, NKVH, pos0 + 1, k, QNB, s, S.mir_cap);
                    else
                        launch_attn_split4g_q8_nt(bs[(size_t)off].woq, bs[(size_t)off].wod, S.kq, S.kd,
                                                  S.vq, S.vd, bs[(size_t)off].pre,
                                                  bs[(size_t)off].att_pm, bs[(size_t)off].att_ps,
                                                  bs[(size_t)off].att_pacc, NQH, NKVH, pos0 + 1, k,
                                                  QNB, s, S.cap);
                }
            } else {
                for (int i = 0; i < k; ++i) {
                    const int t = off + i;
                    const int pos = g_slot_pos[t];
                    if (g_idx_on && pos >= 2048) {
                        launch_qsa_score_nt(S.ik_pool, bs[(size_t)t].iqn, g_idx_score, pos,
                                            g_idx_max_pool, 1, s);
                        launch_qsa_topk_any(g_idx_score, bs[(size_t)t].itop, pos, g_idx_max_pool, 1,
                                              s, g_idx_max_pool);
                        qsa_stats_record((g_mchunk ? g_slot_seq[t] : 0) * NBLK + il,
                                         bs[(size_t)t].itop, s);
                        if (S.kv_host && S.hot_nb) {
                            hot_gather(S, bs[(size_t)t].itop, pos, s);
                            launch_attn_split4g_q8_nt_sel(bs[(size_t)t].woq, bs[(size_t)t].wod,
                                                          g_hot_kq, g_hot_kd, g_hot_vq, g_hot_vd,
                                                          bs[(size_t)t].pre, S.pm, S.ps, S.pacc,
                                                          g_hot_ident, 2051, NQH, NKVH, pos, 1, QNB,
                                                          s, 2051);
                        } else {
                            launch_qsa_expand_pos(bs[(size_t)t].itop, bs[(size_t)t].isel, pos, 2051, 1,
                                                  2051, s);
                            launch_attn_split4g_q8_nt_sel(bs[(size_t)t].woq, bs[(size_t)t].wod, S.kq,
                                                          S.kd, S.vq, S.vd, bs[(size_t)t].pre, S.pm,
                                                          S.ps, S.pacc, bs[(size_t)t].isel, 2051, NQH,
                                                          NKVH, pos, 1, QNB, s, S.cap);
                        }
                    } else {
                        const int nsplit = (pos + 1) <= 64 ? 4 : 16;
                        if (S.mir_cap && pos < S.mir_cap)
                            launch_attn_split4g_q8(bs[(size_t)t].woq, bs[(size_t)t].wod, S.mir_kq,
                                                   S.mir_kd, S.mir_vq, S.mir_vd, bs[(size_t)t].pre,
                                                   S.pm, S.ps, S.pacc, NQH, NKVH, pos + 1, QNB, nsplit,
                                                   s, S.mir_cap);
                        else
                            launch_attn_split4g_q8(bs[(size_t)t].woq, bs[(size_t)t].wod, S.kq, S.kd,
                                                   S.vq, S.vd, bs[(size_t)t].pre, S.pm, S.ps, S.pacc,
                                                   NQH, NKVH, pos + 1, QNB, nsplit, s, S.cap);
                    }
                }
            }
        }
    } else if (g_prefill && g_nb > 1 && g_attn_nt) {
        State & S0 = slot_state(il, 0);
        if (g_idx_on && tpos >= 2048) {
            launch_qsa_score_nt(S0.ik_pool, bs[0].iqn, g_idx_score, tpos, g_idx_max_pool, g_nb, s);
            launch_qsa_topk_any(g_idx_score, bs[0].itop, tpos, g_idx_max_pool, g_nb, s, g_idx_max_pool);
            if (S0.kv_host && S0.hot_nb) {
                for (int z = 0; z < g_nb; ++z) {
                    const int tz = tpos + z;
                    hot_gather(S0, bs[0].itop + (size_t)z * 512, tz, s);
                    launch_attn_split4g_q8_nt_sel(bs[(size_t)z].woq, bs[(size_t)z].wod,
                                                  g_hot_kq, g_hot_kd, g_hot_vq, g_hot_vd,
                                                  bs[(size_t)z].pre, S0.pm, S0.ps, S0.pacc,
                                                  g_hot_ident, 2051, NQH, NKVH, tz, 1, QNB, s, 2051);
                }
            } else {
                launch_qsa_expand_pos(bs[0].itop, bs[0].isel, tpos, 2051, g_nb, 2051, s);
                launch_attn_split4g_q8_nt_sel(bs[0].woq, bs[0].wod, S0.kq, S0.kd, S0.vq, S0.vd,
                                              bs[0].pre, bs[0].att_pm, bs[0].att_ps, bs[0].att_pacc,
                                              bs[0].isel, 2051, NQH, NKVH, tpos, g_nb, QNB, s, S0.cap);
            }
        } else {
            if (S0.mir_cap && tpos + g_nb <= S0.mir_cap)
                launch_attn_split4g_q8_nt(bs[0].woq, bs[0].wod, S0.mir_kq, S0.mir_kd, S0.mir_vq,
                                          S0.mir_vd, bs[0].pre, bs[0].att_pm, bs[0].att_ps,
                                          bs[0].att_pacc, NQH, NKVH, tpos + 1, g_nb, QNB, s,
                                          S0.mir_cap);
            else
                launch_attn_split4g_q8_nt(bs[0].woq, bs[0].wod, S0.kq, S0.kd, S0.vq, S0.vd, bs[0].pre,
                                          bs[0].att_pm, bs[0].att_ps, bs[0].att_pacc, NQH, NKVH,
                                          tpos + 1, g_nb, QNB, s, S0.cap);
        }
    } else {
        for (int t = 0; t < g_nb; ++t) {
            bind_slot(t);
            State & S = slot_state(il, t);
            const int pos = g_mchunk ? g_slot_pos[t] : (g_prefill ? tpos + t : tpos);
            if (g_idx_on && pos >= 2048) {
                launch_qsa_score_nt(S.ik_pool, bs[(size_t)t].iqn, g_idx_score, pos, g_idx_max_pool, 1, s);
                launch_qsa_topk_any(g_idx_score, bs[(size_t)t].itop, pos, g_idx_max_pool, 1, s,
                                      g_idx_max_pool);
                if (S.kv_host && S.hot_nb) {
                    hot_gather(S, bs[(size_t)t].itop, pos, s);
                    launch_attn_split4g_q8_nt_sel(bs[(size_t)t].woq, bs[(size_t)t].wod,
                                                  g_hot_kq, g_hot_kd, g_hot_vq, g_hot_vd,
                                                  bs[(size_t)t].pre, S.pm, S.ps, S.pacc,
                                                  g_hot_ident, 2051, NQH, NKVH, pos, 1, QNB, s, 2051);
                } else {
                    launch_qsa_expand_pos(bs[(size_t)t].itop, bs[(size_t)t].isel, pos, 2051, 1, 2051, s);
                    launch_attn_split4g_q8_nt_sel(bs[(size_t)t].woq, bs[(size_t)t].wod, S.kq, S.kd, S.vq,
                                                  S.vd, bs[(size_t)t].pre, S.pm, S.ps, S.pacc,
                                                  bs[(size_t)t].isel, 2051, NQH, NKVH, pos, 1, QNB, s,
                                                  S.cap);
                }
            } else {
                const int nsplit = (pos + 1) <= 64 ? 4 : 16;
                if (S.mir_cap && pos < S.mir_cap)
                    launch_attn_split4g_q8(bs[(size_t)t].woq, bs[(size_t)t].wod, S.mir_kq, S.mir_kd,
                                           S.mir_vq, S.mir_vd, g_pre, S.pm, S.ps, S.pacc, NQH, NKVH,
                                           pos + 1, QNB, nsplit, s, S.mir_cap);
                else
                    launch_attn_split4g_q8(bs[(size_t)t].woq, bs[(size_t)t].wod, S.kq, S.kd, S.vq,
                                           S.vd, g_pre, S.pm, S.ps, S.pacc, NQH, NKVH, pos + 1, QNB,
                                           nsplit, s, S.cap);
            }
        }
    }
    if (g_attn_stack && g_nb > 1) {
        launch_hadamard64(bs[0].pre, g_nb * G4, s);
        launch_attn_gate_quant(bs[0].pre, bs[0].attn_gate, bs[0].gated, bs[0].woq, bs[0].wod,
                               G4, g_nb, s);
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
    launch_hc_norm_quant(g_x, h_norm, g_xn, NEMBD, s, EPS, g_aq, g_ad, 1);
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
    launch_hc_pre_quant(g_xn, g_gate, g_mixed, NEMBD, 0.25f, g_aq, g_ad, 1, s);
    gemv_dev(h_out, g_aq, g_ad, g_head, s);                    // 248320 rows
    HIPCHK(hipStreamSynchronize(s));
}

// R161: device-only head for the single-token decode loop.  `g_x` already holds the residual on the
// device (the old path copied it to the host and immediately back), so the norm, the fused down+tail
// Q8 pack, the fused up+hc_pre and the output GEMV stay on one stream with no mid-token host sync.
static void head_forward_dev(hipStream_t s) {
    launch_hc_norm_quant(g_x, h_norm, g_xn, NEMBD, s, EPS, g_aq, g_ad, 1);
    gemv_dev(h_down, g_aq, g_ad, g_raw, s);                    // 256 rows
    launch_hc_tail_quant(g_raw, g_loh, g_inj, 256, NHC, g_aq, g_ad, 1, s);
    launch_hc_up_pre_quant(h_up, g_aq, g_ad, g_xn, g_mixed, NEMBD, 0.25f,
                           g_aq + 4096, g_ad + 64, s);
    gemv_dev(h_out, g_aq + 4096, g_ad + 64, g_head, s);        // 248320 rows
}

// R105: the head, batched.  Its output projection is 508 MB -- a fifth of the dense set -- and every
// token reads all of it, so this is the largest single weight the batch shares.
static void head_forward_b(hipStream_t s) {
    for (int t = 0; t < g_nb; ++t) {
        bind_slot(t);
        upv(xh_b[(size_t)t].data(), g_x, sizeof(float) * DIM);
        launch_hc_norm_quant(g_x, h_norm, g_xn, NEMBD, s, EPS, g_aq, g_ad, 1);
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

// ---------------------------------------------------------------- R146: MTP draft + verify
static std::vector<float> ple_row(int64_t tok, const std::vector<int64_t> & prev);
static std::vector<float> embed_row(int32_t tok);

static std::vector<float> mtp_rms_norm(const std::vector<float> & v, const std::vector<float> & w,
                                       int n) {
    float ss = 0.f;
    for (int i = 0; i < n; ++i) ss += v[(size_t)i] * v[(size_t)i];
    const float inv = 1.f / sqrtf(ss / (float)n + EPS);
    std::vector<float> o((size_t)n);
    for (int i = 0; i < n; ++i) o[(size_t)i] = v[(size_t)i] * inv * w[(size_t)i];
    return o;
}

static void mtp_head_forward(const std::vector<float> & x, hipStream_t s) {
    upv(x.data(), g_x, sizeof(float) * x.size());
    launch_hc_norm_quant(g_x, mtp_hcnorm, g_xn, NEMBD, s, EPS, g_aq, g_ad, 1);
    gemv_dev(mtp_hcdown, g_aq, g_ad, g_raw, s);
    HIPCHK(hipStreamSynchronize(s));
    const auto rawh = down(g_raw, 256);
    std::vector<float> loh((size_t)256);
    for (int i = 0; i < 256; ++i) {
        const float v = rawh[(size_t)i] / (float)NHC;
        loh[(size_t)i] = v / (1.f + expf(-v));
    }
    upv(loh.data(), g_loh, sizeof(float) * loh.size());
    pack_dev(g_loh, 256, 0, s);
    gemv_dev(mtp_hcup, g_aq, g_ad, g_gate, s);
    launch_hc_pre_quant(g_xn, g_gate, g_mixed, NEMBD, 0.25f, g_aq, g_ad, 1, s);
    gemv_dev(h_out, g_aq, g_ad, g_head, s);
    HIPCHK(hipStreamSynchronize(s));
}

// One MTP block forward: token x at absolute draft position pos with trunk-hidden hprev.  Returns the
// block-40 residual (the chain input for the next draft step) and samples the draft token.
static void mtp_build_input(int32_t tok, const std::vector<float> & hprev, float * dst, hipStream_t s) {
    std::vector<float> ex = embed_row(tok);
    std::vector<float> ev(ex.begin(), ex.begin() + NEMBD);
    std::vector<float> en = mtp_rms_norm(ev, mtp_enorm_h, NEMBD);
    std::vector<float> hn = mtp_rms_norm(hprev, mtp_hnorm_h, DIM);
    std::vector<float> eh((size_t)4 * 4096);
    for (int h = 0; h < NHC; ++h) {
        memcpy(eh.data() + (size_t)h * 4096, en.data(), sizeof(float) * NEMBD);
        memcpy(eh.data() + (size_t)h * 4096 + NEMBD, hn.data() + (size_t)h * NEMBD,
               sizeof(float) * NEMBD);
    }
    upv(eh.data(), mtp_in_d, sizeof(float) * eh.size());
    launch_quant_q8(mtp_in_d, mtp_aq, mtp_ad, 4096 / QK8_0, 4, s);
    gemv_batch<4>(mtp_eh, mtp_aq, mtp_ad, dst, s);
}

static std::vector<float> mtp_block_only(std::vector<State> & mst, int32_t tok,
                                         const std::vector<float> & hprev, int pos,
                                         hipStream_t s, std::vector<float> * ik_out = nullptr) {
    mtp_build_input(tok, hprev, mtp_x_d, s);
    HIPCHK(hipMemcpyAsync(bs[0].x, mtp_x_d, sizeof(float) * DIM, hipMemcpyDeviceToDevice, s));
    bs[0].x_valid = true;
    g_dev_res = true;
    g_dev_x_valid = true;
    g_prefill = false;
    g_mchunk = true;
    g_num_seq = 1;
    g_nb = 1;
    g_seq_off[0] = 0; g_seq_n[0] = 1;
    g_slot_seq[0] = 0; g_slot_pos[0] = pos;
    g_mst[0] = &mst;
    const bool save_ok = g_dev_ffn_ok;
    g_dev_ffn_ok = true;
    attn_block_b(Bmtp, NBLK, 0, s);
    g_dev_ffn_ok = save_ok;
    HIPCHK(hipStreamSynchronize(s));
    if (ik_out && g_idx_on) {
        ik_out->resize(128);
        HIPCHK(hipMemcpy(ik_out->data(), bs[0].ik, sizeof(float) * 128,
                         hipMemcpyDeviceToHost));
    }
    return down(bs[0].x, DIM);
}

static std::vector<float> mtp_forward(std::vector<State> & mst, int32_t tok,
                                      const std::vector<float> & hprev, int pos,
                                      int32_t * next_tok, hipStream_t s,
                                      std::vector<float> * ik_out = nullptr) {
    std::vector<float> hout = mtp_block_only(mst, tok, hprev, pos, s, ik_out);
    mtp_head_forward(hout, s);
    int32_t arg = -1;
    launch_argmax(g_head, g_tok_out, g_pv, g_pi, h_out.rows, s);
    HIPCHK(hipStreamSynchronize(s));
    HIPCHK(hipMemcpy(&arg, g_tok_out, sizeof(int), hipMemcpyDeviceToHost));
    if (next_tok) *next_tok = arg;
    return hout;
}

struct MtpDraft {
    std::vector<int32_t> d;                  // proposed tokens d1..dD
    std::vector<int32_t> in_tok;             // chain input tokens (pending_next, d1, ...)
    std::vector<std::vector<float>> in_h;    // chain input hidden states
    // R149: Bmtp indexer state before drafting and raw keys per draft step (g_idx_on only).
    std::vector<std::vector<float>> ik;
    std::vector<float> ring_bak;
    std::vector<__half> pool_bak;
    int pool_g0 = 0, pool_maxg = 0;
};

static MtpDraft mtp_draft(std::vector<State> & mst, const std::vector<float> & last_x,
                          int32_t next_tok, int k, int base_pos, hipStream_t s) {
    MtpDraft R;
    if (g_idx_on) {
        State & S = mst[(size_t)NBLK];
        R.ring_bak.resize(4 * 128);
        HIPCHK(hipMemcpy(R.ring_bak.data(), S.ik_ring, sizeof(float) * 4 * 128,
                         hipMemcpyDeviceToHost));
        R.pool_g0 = base_pos / 4;
        R.pool_maxg = S.cap / 4;
        R.pool_bak.assign(2 * 128, __half{});
        if (R.pool_g0 <= R.pool_maxg)
            HIPCHK(hipMemcpy(R.pool_bak.data(), S.ik_pool + (size_t)R.pool_g0 * 128,
                             sizeof(__half) * 128, hipMemcpyDeviceToHost));
        if (R.pool_g0 + 1 <= R.pool_maxg)
            HIPCHK(hipMemcpy(R.pool_bak.data() + 128,
                             S.ik_pool + (size_t)(R.pool_g0 + 1) * 128,
                             sizeof(__half) * 128, hipMemcpyDeviceToHost));
    }
    std::vector<float> h = last_x;
    int32_t tok = next_tok;
    for (int i = 0; i < k; ++i) {
        R.in_tok.push_back(tok);
        R.in_h.push_back(h);
        int32_t nt = 0;
        std::vector<float> ik;
        h = mtp_forward(mst, tok, h, base_pos + i, &nt, s, g_idx_on ? &ik : nullptr);
        if (g_idx_on) R.ik.push_back(std::move(ik));
        R.d.push_back(nt);
        tok = nt;
    }
    return R;
}

// Restore the Bmtp indexer state to just before drafting and replay only the accepted prefix's
// raw indexer keys (stale draft ring/pool entries must not leak into the next draft round).
static void mtp_commit_draft_indexer(std::vector<State> & mst, const MtpDraft & dr,
                                     int base_pos, int kept, hipStream_t s) {
    if (!g_idx_on || kept <= 0 || kept > (int)dr.ik.size()) return;
    State & S = mst[(size_t)NBLK];
    HIPCHK(hipMemcpy(S.ik_ring, dr.ring_bak.data(), sizeof(float) * 4 * 128,
                     hipMemcpyHostToDevice));
    if (dr.pool_g0 <= dr.pool_maxg)
        HIPCHK(hipMemcpy(S.ik_pool + (size_t)dr.pool_g0 * 128, dr.pool_bak.data(),
                         sizeof(__half) * 128, hipMemcpyHostToDevice));
    if (dr.pool_g0 + 1 <= dr.pool_maxg)
        HIPCHK(hipMemcpy(S.ik_pool + (size_t)(dr.pool_g0 + 1) * 128,
                         dr.pool_bak.data() + 128, sizeof(__half) * 128,
                         hipMemcpyHostToDevice));
    std::vector<float> raw((size_t)kept * 128);
    for (int i = 0; i < kept; ++i)
        memcpy(raw.data() + (size_t)i * 128, dr.ik[(size_t)i].data(), sizeof(float) * 128);
    upv(raw.data(), g_rep_ik_raw, sizeof(float) * raw.size());
    for (int i = 0; i < kept; ++i)
        idx_update_one(Bmtp, S, g_rep_ik_raw + (size_t)i * 128, base_pos + i, s);
    HIPCHK(hipStreamSynchronize(s));
}

// Fill the MTP block's KV with the prompt's token/hidden pairs (absolute positions 0..L-1).
// `pres` is flat row-major: row p is the trunk residual after token p (L*DIM floats).
static void mtp_prompt_init(std::vector<State> & mst, const std::vector<int32_t> & ids,
                            const std::vector<float> & pres, int pre_n, hipStream_t s) {
    const int L = (int)ids.size();
    std::vector<float> zero((size_t)DIM, 0.f);
    if ((size_t)L * (size_t)DIM != pres.size()) {
        fprintf(stderr, "mtp_prompt_init: residual rows %zu != %d tokens\n",
                pres.size() / (size_t)DIM, L);
        exit(2);
    }
    for (int base = 0; base < L;) {
        int rem = L - base;
        int n = std::min(pre_n, rem);
        if (n != 2 && n != 4 && n != 8 && n != 16 && n != 32 && n != 64 && n != 128 && n != 256)
            n = n >= 128 ? 128 : n >= 64 ? 64 : n >= 32 ? 32 : n >= 16 ? 16 : n >= 8 ? 8 : n >= 4 ? 4 : n >= 2 ? 2 : 1;
        g_dev_res = true;
        g_prefill = false;
        g_mchunk = true;
        g_num_seq = 1;
        g_nb = n;
        g_seq_off[0] = 0; g_seq_n[0] = n;
        g_mst[0] = &mst;
        xh_b.assign((size_t)std::max(pre_n, n), std::vector<float>());
        std::vector<float> hp((size_t)DIM);
        for (int t = 0; t < n; ++t) {
            const int p = base + t;
            const float * src = p == 0 ? zero.data() : pres.data() + (size_t)(p - 1) * DIM;
            memcpy(hp.data(), src, sizeof(float) * (size_t)DIM);
            mtp_build_input(ids[(size_t)p], hp, bs[(size_t)t].x, s);
            bs[(size_t)t].x_valid = true;
            g_slot_seq[t] = 0;
            g_slot_pos[t] = p;
        }
        HIPCHK(hipStreamSynchronize(s));
        const bool save_ok = g_dev_ffn_ok;
        g_dev_ffn_ok = true;
        attn_block_b(Bmtp, NBLK, base, s);
        g_dev_ffn_ok = save_ok;
        HIPCHK(hipStreamSynchronize(s));
        base += n;
    }
}

// R155: resume an already-restored block-40 state.  `start` is the cached prefix length, `prev_h` the
// trunk residual after token `start-1`, and `pres` holds the residuals of the suffix tokens
// `start..L-1` (row r = residual after token start+r), exactly what the chunked prefill collected.
static void mtp_prompt_init_suffix(std::vector<State> & mst, const std::vector<int32_t> & ids,
                                   const std::vector<float> & pres, int start, int pre_n,
                                   const std::vector<float> & prev_h, hipStream_t s) {
    const int L = (int)ids.size();
    const int n_suf = L - start;
    if ((size_t)n_suf * (size_t)DIM != pres.size()) {
        fprintf(stderr, "mtp_prompt_init_suffix: residual rows %zu != %d suffix tokens\n",
                pres.size() / (size_t)DIM, n_suf);
        exit(2);
    }
    if (n_suf <= 0) return;
    if (prev_h.size() != (size_t)DIM) {
        fprintf(stderr, "mtp_prompt_init_suffix: prev residual is %zu floats\n", prev_h.size());
        exit(2);
    }
    for (int base = start; base < L;) {
        int rem = L - base;
        int n = std::min(pre_n, rem);
        if (n != 2 && n != 4 && n != 8 && n != 16 && n != 32 && n != 64 && n != 128 && n != 256)
            n = n >= 128 ? 128 : n >= 64 ? 64 : n >= 32 ? 32 : n >= 16 ? 16 : n >= 8 ? 8 : n >= 4 ? 4 : n >= 2 ? 2 : 1;
        g_dev_res = true;
        g_prefill = false;
        g_mchunk = true;
        g_num_seq = 1;
        g_nb = n;
        g_seq_off[0] = 0; g_seq_n[0] = n;
        g_mst[0] = &mst;
        xh_b.assign((size_t)std::max(pre_n, n), std::vector<float>());
        std::vector<float> hp((size_t)DIM);
        for (int t = 0; t < n; ++t) {
            const int p = base + t;
            if (p == start) memcpy(hp.data(), prev_h.data(), sizeof(float) * (size_t)DIM);
            else memcpy(hp.data(), pres.data() + (size_t)(p - 1 - start) * DIM,
                        sizeof(float) * (size_t)DIM);
            mtp_build_input(ids[(size_t)p], hp, bs[(size_t)t].x, s);
            bs[(size_t)t].x_valid = true;
            g_slot_seq[t] = 0;
            g_slot_pos[t] = p;
        }
        HIPCHK(hipStreamSynchronize(s));
        const bool save_ok = g_dev_ffn_ok;
        g_dev_ffn_ok = true;
        attn_block_b(Bmtp, NBLK, base, s);
        g_dev_ffn_ok = save_ok;
        HIPCHK(hipStreamSynchronize(s));
        base += n;
    }
}

// Run a trunk chunk of one sequence (same arithmetic as the R145 chunk prefill) and return each
// token's last residual.  The trunk State is mutated; the caller has a backup for reject rollback.
struct VSeq {
    std::vector<State> * states = nullptr;
    std::vector<State> * bak = nullptr;
    const std::vector<int32_t> * toks = nullptr;
    const std::vector<int64_t> * hist = nullptr;
    int base_pos = 0;
    int off = 0;
};

// R155: one exact-arithmetic verify pass over one or more sequences (total `total` token slots, a
// supported chunk depth).  Each sequence occupies a contiguous slot range [off, off+n) with its own
// recurrent/attention State, so multiple MTP jobs share the weight reads of the verify forward.
static void target_chunk_run_multi(const std::vector<VSeq> & seqs, int total, int pre_n,
                                   std::vector<std::vector<std::vector<float>>> & resm,
                                   hipStream_t s) {
    const int nseq = (int)seqs.size();
    const bool prev_exact = g_exact_chunk;
    g_exact_chunk = true;
    const bool prev_cap = g_gdn_capture;
    g_gdn_capture = true;
    g_verify_captured = false;
    g_ring_hist.clear();
    if (g_idx_on) {
        for (int il = 0; il < NBLK; ++il) {
            if (!B[(size_t)il].attention) continue;
            for (int sq = 0; sq < nseq; ++sq) {
                State & S = (*seqs[(size_t)sq].states)[(size_t)il];
                const size_t slot = (size_t)il * CAP_SEQ + (size_t)sq;
                HIPCHK(hipMemcpyAsync(g_cap_ring + slot * 4 * 128, S.ik_ring,
                                      sizeof(float) * 4 * 128, hipMemcpyDeviceToDevice, s));
                const int g0 = seqs[(size_t)sq].base_pos / 4, maxg = S.cap / 4;
                if (g0 <= maxg)
                    HIPCHK(hipMemcpyAsync(g_cap_pool + slot * 2 * 128,
                                          S.ik_pool + (size_t)g0 * 128,
                                          sizeof(__half) * 128, hipMemcpyDeviceToDevice, s));
                if (g0 + 1 <= maxg)
                    HIPCHK(hipMemcpyAsync(g_cap_pool + slot * 2 * 128 + 128,
                                          S.ik_pool + (size_t)(g0 + 1) * 128,
                                          sizeof(__half) * 128, hipMemcpyDeviceToDevice, s));
            }
        }
    }
    g_dev_res = true;
    g_prefill = false;
    g_mchunk = true;
    g_num_seq = nseq;
    g_nb = total;
    for (int sq = 0; sq < nseq; ++sq) {
        g_mst[sq] = seqs[(size_t)sq].states;
        g_seq_off[sq] = seqs[(size_t)sq].off;
        g_seq_n[sq] = (int)seqs[(size_t)sq].toks->size();
    }
    xh_b.assign((size_t)std::max(pre_n, total), std::vector<float>());
    std::vector<std::vector<float>> emb((size_t)total);
    for (int sq = 0; sq < nseq; ++sq) {
        const VSeq & q = seqs[(size_t)sq];
        std::vector<int64_t> hh = *q.hist;
        for (int ti = 0; ti < (int)q.toks->size(); ++ti) {
            const int slot = q.off + ti;
            const int32_t tok = (*q.toks)[(size_t)ti];
            const size_t avail = std::min<size_t>(2, hh.size());
            std::vector<int64_t> tail;
            for (size_t j = avail; j > 0; --j) tail.push_back(hh[hh.size() - j]);
            xh_b[(size_t)slot] = embed_row(tok);
            emb[(size_t)slot] = ple_row(tok, tail);
            hh.push_back(tok);
            bs[(size_t)slot].x_valid = false;
            g_slot_seq[slot] = sq;
            g_slot_pos[slot] = q.base_pos + ti;
        }
    }
    g_ring_hist.assign((size_t)total, {});
    for (int il = 0; il < NBLK; ++il) {
        if (il == 1) {
            // single-token PLE insert per token: the chunk PLE kernel has a different reduction order
            // from the single-token path, and verification must match greedy decode bit for bit.
            for (int sq = 0; sq < nseq; ++sq) {
                const VSeq & q = seqs[(size_t)sq];
                State & S1 = (*q.states)[1];
                for (int ti = 0; ti < (int)q.toks->size(); ++ti) {
                    const int slot = q.off + ti;
                    bind_slot(slot);
                    if (g_dev_res) xh_b[(size_t)slot] = down(g_x, DIM);
                    xh_b[(size_t)slot] = ple_insert(B[1], S1, xh_b[(size_t)slot],
                                                    emb[(size_t)slot], s);
                    bs[(size_t)slot].x_valid = false;
                    g_ring_hist[(size_t)slot] = S1.ring;
                }
            }
        }
        if (B[(size_t)il].attention)
            attn_block_b(B[(size_t)il], il, seqs[0].base_pos, s);
        else
            gdn_block_b(B[(size_t)il], il, s);
    }
    HIPCHK(hipStreamSynchronize(s));
    resm.assign((size_t)nseq, {});
    for (int sq = 0; sq < nseq; ++sq) {
        const VSeq & q = seqs[(size_t)sq];
        const int n = (int)q.toks->size();
        resm[(size_t)sq].assign((size_t)n, {});
        for (int ti = 0; ti < n; ++ti) {
            const int slot = q.off + ti;
            resm[(size_t)sq][(size_t)ti] = down(bs[(size_t)slot].x, DIM);
        }
    }
    g_verify_captured = g_gdn_capture;
    g_gdn_capture = prev_cap;
    g_exact_chunk = prev_exact;
}

// Run a trunk chunk of one sequence (same arithmetic as the R145 chunk prefill) and return each
// token's last residual.  The trunk State is mutated; the caller has a backup for reject rollback.
static void target_chunk_run(std::vector<State> & states, std::vector<State> & bak,
                             const std::vector<int32_t> & toks,
                             const std::vector<int64_t> & hist_prev, int base_pos, int pre_n,
                             std::vector<std::vector<float>> & res, hipStream_t s) {
    const int n = (int)toks.size();
    if (n == 3) {         // chunk kernels accept power-of-two depths; 3 = 2 + 1
        const bool prev_ex = g_exact_chunk;
        g_exact_chunk = true;
        std::vector<int32_t> a(toks.begin(), toks.begin() + 2);
        std::vector<int32_t> b(toks.begin() + 2, toks.end());
        target_chunk_run(states, bak, a, hist_prev, base_pos, pre_n, res, s);
        std::vector<int64_t> h2 = hist_prev;
        for (int t = 0; t < 2; ++t) h2.push_back(a[(size_t)t]);
        std::vector<std::vector<float>> r2;
        target_chunk_run(states, bak, b, h2, base_pos + 2, pre_n, r2, s);
        res.push_back(r2[0]);
        g_exact_chunk = prev_ex;
        return;
    }
    VSeq v;
    v.states = &states;
    v.bak = &bak;
    v.toks = &toks;
    v.hist = &hist_prev;
    v.base_pos = base_pos;
    v.off = 0;
    std::vector<VSeq> seqs(1, v);
    std::vector<std::vector<std::vector<float>>> resm;
    target_chunk_run_multi(seqs, n, pre_n, resm, s);
    res = std::move(resm[0]);
}

// After a speculative verify chunk on `states`, roll the trunk back to the accepted prefix (`kept`
// tokens) and return the residual of the last accepted token.  When the verify chunk captured the
// GDN inputs, only the recurrent blocks are restored/replayed; otherwise re-run the accepted chunk.
static void mtp_finish_verify(std::vector<State> & states, std::vector<State> & bak,
                              const std::vector<int32_t> & toks,
                              const std::vector<int64_t> & hist_prev,
                              int base_pos, int pre_n, int kept,
                              const std::vector<std::vector<float>> & res,
                              std::vector<float> & last_x, hipStream_t s) {
    const int last_idx = kept - 1;
    if (kept >= (int)toks.size()) {
        last_x = res[(size_t)last_idx];
        return;
    }
    if (g_verify_captured) {
        const gdn_shape & GD = ::D;
        // restore the GDN recurrence and replay its accepted-prefix state updates
        for (int il = 0; il < NBLK; ++il) {
            if (B[(size_t)il].attention) continue;
            State & S = states[(size_t)il];
            const State & Sv = bak[(size_t)il];
            HIPCHK(hipMemcpyAsync(S.cst[0], Sv.cst[0],
                                  sizeof(float) * (size_t)GD.conv_state_floats(),
                                  hipMemcpyDeviceToDevice, s));
            HIPCHK(hipMemcpyAsync(S.cst[1], Sv.cst[1],
                                  sizeof(float) * (size_t)GD.conv_state_floats(),
                                  hipMemcpyDeviceToDevice, s));
            HIPCHK(hipMemcpyAsync(S.ssm, Sv.ssm, sizeof(float) * (size_t)GD.state_floats(),
                                  hipMemcpyDeviceToDevice, s));
            S.cur = Sv.cur;
            const float * qz = g_cap_qkvz + ((size_t)il * CAP_ROWS) * (size_t)GD.qkvz_rows();
            const float * gs = g_cap_gs + ((size_t)il * CAP_ROWS) * (size_t)GD.n_v_heads;
            const float * bt = g_cap_bs + ((size_t)il * CAP_ROWS) * (size_t)GD.n_v_heads;
            launch_gdn_conv_nt(S.cst[S.cur], S.cst[1 - S.cur], B[(size_t)il].conv1d, qz,
                               g_rep_qkv, GD.conv_channels(), GD.conv_k, kept,
                               GD.qkvz_rows(), GD.conv_channels(), s);
            S.cur = 1 - S.cur;
            launch_gdn_qk_norm(g_rep_qkv, GD.n_k_heads, s, 1e-6f, kept,
                               GD.conv_channels());
            launch_gdn_step_nt(S.ssm, g_rep_qkv, g_rep_qkv + GD.key_dim(),
                               g_rep_qkv + 2 * GD.key_dim(), gs, bt, g_rep_o,
                               GD.n_v_heads, GD.n_k_heads, kept, GD.conv_channels(),
                               GD.conv_channels(), GD.n_v_heads, GD.inner, 32, s);
        }
        if (g_idx_on) {
            for (int il = 0; il < NBLK; ++il) {
                if (!B[(size_t)il].attention) continue;
                State & S = states[(size_t)il];
                HIPCHK(hipMemcpyAsync(S.ik_ring, g_cap_ring + ((size_t)il * CAP_SEQ) * 4 * 128,
                                      sizeof(float) * 4 * 128, hipMemcpyDeviceToDevice, s));
                const int g0 = base_pos / 4, maxg = S.cap / 4;
                if (g0 <= maxg)
                    HIPCHK(hipMemcpyAsync(S.ik_pool + (size_t)g0 * 128,
                                          g_cap_pool + ((size_t)il * CAP_SEQ) * 2 * 128,
                                          sizeof(__half) * 128, hipMemcpyDeviceToDevice, s));
                if (g0 + 1 <= maxg)
                    HIPCHK(hipMemcpyAsync(S.ik_pool + (size_t)(g0 + 1) * 128,
                                          g_cap_pool + ((size_t)il * CAP_SEQ) * 2 * 128 + 128,
                                          sizeof(__half) * 128, hipMemcpyDeviceToDevice, s));
                for (int t = 0; t < kept; ++t)
                    idx_update_one(B[(size_t)il], S,
                                   g_cap_ik + ((size_t)il * CAP_ROWS + (size_t)t) * 128,
                                   base_pos + t, s);
            }
        }
        if (g_ring_hist.size() >= (size_t)kept)
            states[1].ring = g_ring_hist[(size_t)(kept - 1)];
        last_x = res[(size_t)last_idx];
    } else {
        state_copy_recurrent(states, bak, s);
        std::vector<int32_t> pref(toks.begin(), toks.begin() + kept);
        std::vector<std::vector<float>> res2;
        target_chunk_run(states, bak, pref, hist_prev, base_pos, pre_n, res2, s);
        last_x = res2[(size_t)last_idx];
    }
}

// R155: roll back several verify sequences that shared one trunk forward.  Each sequence's accepted
// prefix is replayed from the captured GDN/indexer inputs (fast path) or re-run from its backup.
static void mtp_finish_verify_multi(const std::vector<VSeq> & seqs, int pre_n,
                                    const std::vector<int> & kept,
                                    const std::vector<std::vector<std::vector<float>>> & res,
                                    std::vector<std::vector<float>> & last_xs, hipStream_t s) {
    const int nseq = (int)seqs.size();
    last_xs.assign((size_t)nseq, {});
    const gdn_shape & GD = ::D;
    for (int sq = 0; sq < nseq; ++sq) {
        std::vector<State> & states = *seqs[(size_t)sq].states;
        std::vector<State> & bak = *seqs[(size_t)sq].bak;
        const std::vector<int32_t> & toks = *seqs[(size_t)sq].toks;
        const int n = (int)toks.size();
        const int k = kept[(size_t)sq];
        const int off = seqs[(size_t)sq].off;
        const int base_pos = seqs[(size_t)sq].base_pos;
        if (k >= n) {
            last_xs[(size_t)sq] = res[(size_t)sq][(size_t)(k - 1)];
            continue;
        }
        if (g_verify_captured) {
            for (int il = 0; il < NBLK; ++il) {
                if (B[(size_t)il].attention) continue;
                State & S = states[(size_t)il];
                const State & Sv = bak[(size_t)il];
                HIPCHK(hipMemcpyAsync(S.cst[0], Sv.cst[0],
                                      sizeof(float) * (size_t)GD.conv_state_floats(),
                                      hipMemcpyDeviceToDevice, s));
                HIPCHK(hipMemcpyAsync(S.cst[1], Sv.cst[1],
                                      sizeof(float) * (size_t)GD.conv_state_floats(),
                                      hipMemcpyDeviceToDevice, s));
                HIPCHK(hipMemcpyAsync(S.ssm, Sv.ssm, sizeof(float) * (size_t)GD.state_floats(),
                                      hipMemcpyDeviceToDevice, s));
                S.cur = Sv.cur;
                const float * qz = g_cap_qkvz +
                    ((size_t)il * CAP_ROWS + (size_t)off) * (size_t)GD.qkvz_rows();
                const float * gs = g_cap_gs +
                    ((size_t)il * CAP_ROWS + (size_t)off) * (size_t)GD.n_v_heads;
                const float * bt = g_cap_bs +
                    ((size_t)il * CAP_ROWS + (size_t)off) * (size_t)GD.n_v_heads;
                launch_gdn_conv_nt(S.cst[S.cur], S.cst[1 - S.cur], B[(size_t)il].conv1d, qz,
                                   g_rep_qkv, GD.conv_channels(), GD.conv_k, k,
                                   GD.qkvz_rows(), GD.conv_channels(), s);
                S.cur = 1 - S.cur;
                launch_gdn_qk_norm(g_rep_qkv, GD.n_k_heads, s, 1e-6f, k, GD.conv_channels());
                launch_gdn_step_nt(S.ssm, g_rep_qkv, g_rep_qkv + GD.key_dim(),
                                   g_rep_qkv + 2 * GD.key_dim(), gs, bt, g_rep_o,
                                   GD.n_v_heads, GD.n_k_heads, k, GD.conv_channels(),
                                   GD.conv_channels(), GD.n_v_heads, GD.inner, 32, s);
            }
            if (g_idx_on) {
                for (int il = 0; il < NBLK; ++il) {
                    if (!B[(size_t)il].attention) continue;
                    State & S = states[(size_t)il];
                    const size_t slot = (size_t)il * CAP_SEQ + (size_t)sq;
                    HIPCHK(hipMemcpyAsync(S.ik_ring, g_cap_ring + slot * 4 * 128,
                                          sizeof(float) * 4 * 128, hipMemcpyDeviceToDevice, s));
                    const int g0 = base_pos / 4, maxg = S.cap / 4;
                    if (g0 <= maxg)
                        HIPCHK(hipMemcpyAsync(S.ik_pool + (size_t)g0 * 128,
                                              g_cap_pool + slot * 2 * 128,
                                              sizeof(__half) * 128, hipMemcpyDeviceToDevice, s));
                    if (g0 + 1 <= maxg)
                        HIPCHK(hipMemcpyAsync(S.ik_pool + (size_t)(g0 + 1) * 128,
                                              g_cap_pool + slot * 2 * 128 + 128,
                                              sizeof(__half) * 128, hipMemcpyDeviceToDevice, s));
                    for (int t = 0; t < k; ++t)
                        idx_update_one(B[(size_t)il], S,
                                       g_cap_ik + ((size_t)il * CAP_ROWS + (size_t)(off + t)) * 128,
                                       base_pos + t, s);
                }
            }
            if (g_ring_hist.size() >= (size_t)(off + k))
                states[1].ring = g_ring_hist[(size_t)(off + k - 1)];
            last_xs[(size_t)sq] = res[(size_t)sq][(size_t)(k - 1)];
        } else {
            state_copy_recurrent(states, bak, s);
            std::vector<int32_t> pref(toks.begin(), toks.begin() + k);
            std::vector<std::vector<float>> res2;
            target_chunk_run(states, bak, pref, *seqs[(size_t)sq].hist, base_pos, pre_n, res2, s);
            last_xs[(size_t)sq] = res2[(size_t)(k - 1)];
        }
    }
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

// ---------------------------------------------------------------- R141: persistent session server
//
// The engine stays loaded and every session checkpoint stays hot in host memory (LRU, optional
// disk spill).  One HTTP request runs one session on the single stream: the saved prefix is restored,
// the suffix is chunk-prefilled with the same kernel path as a fresh run, and decode continues from
// the exact saved residual.  No weight staging and no 100 MB file round trip per turn.

struct MemSession {
    std::vector<int32_t> toks;
    std::vector<float> last_x;
    std::vector<uint8_t> bytes;          // empty once spilled / evicted
    std::string disk;
    uint64_t stamp = 0;
};
static std::map<std::string, MemSession> g_sessions;
static size_t g_cache_mem_cap = 1024ull * 1024ull * 1024ull;
static size_t g_cache_mem_used = 0;
static std::string g_cache_dir;
static uint64_t g_session_stamp = 0;

static uint64_t fnv64(const std::string & s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}
static std::string session_disk_path(const std::string & key) {
    char buf[64];
    snprintf(buf, sizeof buf, "%016llx.q4state", (unsigned long long)fnv64(key));
    return g_cache_dir.empty() ? std::string() : (g_cache_dir + "/" + buf);
}
static bool write_bytes_file(const std::string & path, const std::vector<uint8_t> & b) {
    if (path.empty()) return false;
    // R151: write a sibling temp file and rename atomically, so a crash or concurrent scan never
    // observes a half-written `.q4state` header/payload.
    const std::string tmp = path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    bool ok = b.empty() || fwrite(b.data(), 1, b.size(), f) == b.size();
    if (fflush(f) != 0) ok = false;
    if (fclose(f) != 0) ok = false;
    if (!ok) { unlink(tmp.c_str()); return false; }
    if (rename(tmp.c_str(), path.c_str()) != 0) { unlink(tmp.c_str()); return false; }
    return true;
}
static bool read_bytes_file(const std::string & path, std::vector<uint8_t> & b) {
    if (path.empty()) return false;
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) { fclose(f); return false; }
    b.resize((size_t)n);
    bool ok = n == 0 || fread(b.data(), 1, (size_t)n, f) == (size_t)n;
    fclose(f);
    return ok;
}
static void cache_spill_lru() {
    while (g_cache_mem_used > g_cache_mem_cap && !g_sessions.empty()) {
        auto pick = g_sessions.end();
        for (auto it = g_sessions.begin(); it != g_sessions.end(); ++it) {
            if (it->second.bytes.empty()) continue;
            if (pick == g_sessions.end() || it->second.stamp < pick->second.stamp) pick = it;
        }
        if (pick == g_sessions.end()) break;
        MemSession & e = pick->second;
        if (!g_cache_dir.empty()) {
            if (e.disk.empty()) e.disk = session_disk_path(pick->first);
            write_bytes_file(e.disk, e.bytes);
        }
        g_cache_mem_used -= e.bytes.size();
        e.bytes.clear();
        e.bytes.shrink_to_fit();
        if (g_cache_dir.empty()) g_sessions.erase(pick);
    }
}

// R151: rebuild the in-memory cache index from `.q4state` files at startup.  Only the small header,
// token list and last residual are read; the payload stays on disk until a request matches it.  The
// synthetic key (`@disk:<file>`) keeps these entries distinct from live session keys; shared-prefix
// matching in the server scans every entry by token list anyway.
static void load_disk_cache_metadata(int ctx, int pre_n) {
    if (g_cache_dir.empty()) return;
    DIR * d = opendir(g_cache_dir.c_str());
    if (!d) return;
    size_t loaded = 0, bytes_meta = 0;
    const size_t meta_cap = std::max<size_t>(64ull * 1024 * 1024, g_cache_mem_cap / 8);
    while (dirent * de = readdir(d)) {
        const std::string name = de->d_name;
        if (name.size() < 8 || name.compare(name.size() - 8, 8, ".q4state") != 0) continue;
        const std::string path = g_cache_dir + "/" + name;
        FILE * f = fopen(path.c_str(), "rb");
        if (!f) continue;
        char magic[8];
        uint32_t ver = 0, fctx = 0, fnblk = 0, fdim = 0, nt = 0, fidx = 0, fpre = 0;
        bool ok = cache_rr(f, magic, 8) && memcmp(magic, STATE_MAGIC, 8) == 0 &&
                  cache_ru32(f, ver) && cache_ru32(f, fctx) && cache_ru32(f, fnblk) &&
                  cache_ru32(f, fdim) && cache_ru32(f, nt) && cache_ru32(f, fidx) &&
                  cache_ru32(f, fpre);
        ok = ok && ver == STATE_VERSION && (int)fctx == ctx && fnblk == (uint32_t)NBLK &&
             fdim == (uint32_t)DIM && (int)fpre == pre_n && nt > 0 && nt <= (uint32_t)ctx;
        std::vector<int32_t> toks;
        std::vector<float> lx((size_t)DIM);
        if (ok) {
            toks.resize((size_t)nt);
            ok = cache_rr(f, toks.data(), sizeof(int32_t) * (size_t)nt) &&
                 cache_rr(f, lx.data(), sizeof(float) * (size_t)DIM);
        }
        fclose(f);
        if (!ok) continue;
        const size_t msz = sizeof(int32_t) * toks.size() + sizeof(float) * lx.size();
        if (bytes_meta + msz > meta_cap && loaded > 0) continue;
        const std::string key = "@disk:" + name;
        MemSession & e = g_sessions[key];
        e.toks = std::move(toks);
        e.last_x = std::move(lx);
        e.disk = path;
        e.stamp = ++g_session_stamp;
        bytes_meta += msz;
        ++loaded;
    }
    closedir(d);
    if (loaded) printf("state cache: indexed %zu disk snapshot(s) from '%s'\n", loaded,
                       g_cache_dir.c_str());
}

// Build the JSON body's request fields with a deliberately small parser: the fields the runner needs
// are a prompt string or ids list, a token budget, temperature/top-p and a session key.
static bool json_find_key(const std::string & body, const std::string & key, size_t & valpos) {
    const std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    p += pat.size();
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\r' || body[p] == '\n')) ++p;
    if (p >= body.size() || body[p] != ':') return false;
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\r' || body[p] == '\n')) ++p;
    valpos = p;
    return p < body.size();
}
static bool json_parse_string_at(const std::string & s, size_t p, std::string & out) {
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    out.clear();
    while (p < s.size()) {
        unsigned char c = (unsigned char)s[p++];
        if (c == '"') return true;
        if (c == '\\') {
            if (p >= s.size()) return false;
            char e = s[p++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (p + 4 > s.size()) return false;
                    unsigned v = 0;
                    for (int i = 0; i < 4; ++i) {
                        char h = s[p++]; v <<= 4;
                        if (h >= '0' && h <= '9') v |= (unsigned)(h - '0');
                        else if (h >= 'a' && h <= 'f') v |= (unsigned)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') v |= (unsigned)(h - 'A' + 10);
                        else return false;
                    }
                    if (v < 0x80) out.push_back((char)v);
                    else if (v < 0x800) { out.push_back((char)(0xC0 | (v >> 6))); out.push_back((char)(0x80 | (v & 63))); }
                    else { out.push_back((char)(0xE0 | (v >> 12))); out.push_back((char)(0x80 | ((v >> 6) & 63))); out.push_back((char)(0x80 | (v & 63))); }
                    break;
                }
                default: return false;
            }
        } else out.push_back((char)c);
    }
    return false;
}
static bool json_get_string(const std::string & body, const std::string & key, std::string & out) {
    size_t p;
    if (!json_find_key(body, key, p)) return false;
    return json_parse_string_at(body, p, out);
}
static bool json_get_number(const std::string & body, const std::string & key, double & out) {
    size_t p;
    if (!json_find_key(body, key, p)) return false;
    const char * b = body.c_str() + p;
    char * end = nullptr;
    double v = strtod(b, &end);
    if (end == b) return false;
    out = v;
    return true;
}
static bool json_get_ids(const std::string & body, const std::string & key, std::vector<int32_t> & ids) {
    size_t p;
    if (!json_find_key(body, key, p) || body[p] != '[') return false;
    ++p;
    while (p < body.size()) {
        while (p < body.size() && (body[p] == ' ' || body[p] == ',' || body[p] == '\n' || body[p] == '\r' || body[p] == '\t')) ++p;
        if (p >= body.size()) return false;
        if (body[p] == ']') return true;
        char * end = nullptr;
        long v = strtol(body.c_str() + p, &end, 10);
        if (end == body.c_str() + p) return false;
        ids.push_back((int32_t)v);
        p = (size_t)(end - body.c_str());
    }
    return false;
}
static std::string json_escape(const std::string & s) {
    std::string o;
    o.reserve(s.size() + 8);
    const size_t n = s.size();
    for (size_t i = 0; i < n;) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"': o += "\\\""; ++i; continue;
            case '\\': o += "\\\\"; ++i; continue;
            case '\n': o += "\\n"; ++i; continue;
            case '\r': o += "\\r"; ++i; continue;
            case '\t': o += "\\t"; ++i; continue;
            case '\b': o += "\\b"; ++i; continue;
            case '\f': o += "\\f"; ++i; continue;
            default: break;
        }
        if (c < 0x20) {
            char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; ++i; continue;
        }
        if (c < 0x80) { o.push_back((char)c); ++i; continue; }
        // Valid UTF-8 sequence: copy it.  An incomplete byte sequence from a token boundary is
        // replaced by U+FFFD so the JSON body is always valid UTF-8.
        size_t need = 0;
        uint32_t cp = 0;
        if ((c & 0xe0) == 0xc0) { need = 1; cp = c & 0x1f; }
        else if ((c & 0xf0) == 0xe0) { need = 2; cp = c & 0x0f; }
        else if ((c & 0xf8) == 0xf0) { need = 3; cp = c & 0x07; }
        bool ok = need > 0 && i + need < n;
        if (ok) {
            for (size_t k = 1; k <= need; ++k) {
                unsigned char d = (unsigned char)s[i + k];
                if ((d & 0xc0) != 0x80) { ok = false; break; }
                cp = (cp << 6) | (d & 0x3f);
            }
            if (ok && ((need == 1 && cp < 0x80) || (need == 2 && cp < 0x800) ||
                       (need == 3 && cp < 0x10000) || cp > 0x10ffff ||
                       (cp >= 0xd800 && cp <= 0xdfff))) ok = false;
        }
        if (ok) { o.append(s, i, need + 1); i += need + 1; }
        else { o += "\\ufffd"; ++i; }
    }
    return o;
}

struct ServeRun {
    std::vector<int32_t> out;
    std::vector<int32_t> processed;
    std::vector<float> last_x;
    double t_prefill = 0.0, t_decode = 0.0;
    int cached = 0;
};

static int32_t serve_sample(float temp, float top_p, hipStream_t s) {
    int arg = 0;
    if (temp <= 0.f) {
        launch_argmax(g_head, g_tok_out, g_pv, g_pi, h_out.rows, s);
        HIPCHK(hipStreamSynchronize(s));
        HIPCHK(hipMemcpy(&arg, g_tok_out, sizeof(int), hipMemcpyDeviceToHost));
    } else {
        arg = sample_host(down(g_head, (size_t)h_out.rows), temp, top_p, rng_state);
    }
    return arg;
}

// Prefill the suffix from `base`, then decode `ntokens` outputs.  The global `st` must already hold the
// state of `ids[0..base-1]`; `cached_x` is the residual of token base-1 when base > 0.
static ServeRun serve_run(const std::vector<int32_t> & ids, int base, const std::vector<float> & cached_x,
                          int ntokens, float temp, float top_p, int pre_n, int ctx, hipStream_t s) {
    ServeRun R;
    R.cached = base;
    R.processed.assign(ids.begin(), ids.begin() + base);
    std::vector<int64_t> hist;
    hist.reserve(ids.size() + (size_t)std::max(0, ntokens));
    for (int i = 0; i < base; ++i) hist.push_back(ids[(size_t)i]);
    std::vector<std::vector<float>> emb((size_t)pre_n);
    std::vector<float> x;
    const auto tp0 = std::chrono::steady_clock::now();
    g_prefill = true;
    g_st = &st;
    if (base < (int)ids.size()) {
        int last_n = 1;
        for (int cur = base; cur < (int)ids.size(); cur += g_nb) {
            const int rem = (int)ids.size() - cur;
            int n = std::min<int>(pre_n, rem);
            if (n != 2 && n != 4 && n != 8 && n != 16 && n != 32 && n != 64 && n != 128 && n != 256)
                n = n >= 128 ? 128 : n >= 64 ? 64 : n >= 32 ? 32 : n >= 16 ? 16 : n >= 8 ? 8 : n >= 4 ? 4 : n >= 2 ? 2 : 1;
            if ((cur & 3) != 0) n = 1;
            g_nb = n;
            last_n = n;
            xh_b.assign((size_t)pre_n, std::vector<float>());
            for (int t = 0; t < n; ++t) { bind_slot(t); bs[(size_t)t].x_valid = false; }
            const size_t h0 = hist.size();
            const int nth = std::min(n, (int)std::max(1u, std::thread::hardware_concurrency()));
            std::vector<std::thread> th;
            for (int k = 0; k < nth; ++k)
                th.emplace_back([&, k]() {
                    for (int t = k; t < n; t += nth) {
                        const int64_t tok = ids[(size_t)cur + t];
                        const size_t avail = std::min<size_t>(2, h0 + (size_t)t);
                        std::vector<int64_t> tail;
                        tail.reserve(avail);
                        for (size_t j = avail; j > 0; --j) {
                            const size_t back = j;
                            if ((size_t)t >= back) tail.push_back(ids[(size_t)cur + t - (int)back]);
                            else tail.push_back(hist[h0 - (back - (size_t)t)]);
                        }
                        xh_b[(size_t)t] = embed_row(tok);
                        emb[(size_t)t] = ple_row(tok, tail);
                    }
                });
            for (auto & thd : th) thd.join();
            for (int t = 0; t < n; ++t) {
                hist.push_back(ids[(size_t)cur + t]);
                R.processed.push_back(ids[(size_t)cur + t]);
            }
            for (int il = 0; il < NBLK; ++il) {
                if (il == 1) {
                    if (g_dev_res && n >= 2) {
                        ple_insert_chunk_dev(B[1], st[1], bs[0].x, emb, n, s);
                        for (int t = 0; t < n; ++t) bs[(size_t)t].x_valid = true;
                        g_dev_x_valid = true;
                    } else {
                        for (int t = 0; t < n; ++t) {
                            bind_slot(t);
                            if (g_dev_res) xh_b[(size_t)t] = down(g_x, DIM);
                            xh_b[(size_t)t] = ple_insert(B[1], st[1], xh_b[(size_t)t], emb[(size_t)t], s);
                            bs[(size_t)t].x_valid = false;
                        }
                    }
                }
                if (B[(size_t)il].attention) attn_block_b(B[(size_t)il], il, cur, s);
                else                         gdn_block_b(B[(size_t)il], il, s);
            }
        }
        g_prefill = false;
        bind_slot((size_t)(last_n - 1));
        x = down(g_x, DIM);
    } else {
        g_prefill = false;
        x = cached_x;
    }
    bind_slot(0);
    R.last_x = x;
    R.t_prefill = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
    head_forward(x, s);
    int32_t next_token = serve_sample(temp, top_p, s);
    R.out.push_back(next_token);
    for (int step = 1; step < ntokens; ++step) {
        const int32_t tokid = next_token;
        const auto ts = std::chrono::steady_clock::now();
        x = embed_row(tokid);
        g_dev_x_valid = false;
        std::vector<float> e = ple_row(tokid, hist);
        hist.push_back(tokid);
        R.processed.push_back(tokid);
        for (int il = 0; il < NBLK; ++il) {
            if (il == 1) {
                if (g_dev_res) x = down(g_x, DIM);
                x = ple_insert(B[1], st[1], x, e, s);
                g_dev_x_valid = false;
            }
            if (B[(size_t)il].attention) x = attn_block(B[(size_t)il], st[(size_t)il], x, (int)R.processed.size() - 1, s, nullptr);
            else                         x = gdn_block(B[(size_t)il], st[(size_t)il], x, (int)R.processed.size() - 1, s);
        }
        if (g_dev_res) x = down(g_x, DIM);
        R.last_x = x;
        head_forward(x, s);
        next_token = serve_sample(temp, top_p, s);
        R.out.push_back(next_token);
        R.t_decode += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
    }
    return R;
}

static void serve_http(int port, Tokenizer & tok, float def_temp, float def_top_p, int pre_n,
                       int ctx, hipStream_t s) {
    int ls = socket(AF_INET, SOCK_STREAM, 0);
    if (ls < 0) { perror("socket"); exit(2); }
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);
    if (bind(ls, (sockaddr *)&addr, sizeof addr) != 0) { perror("bind"); exit(2); }
    if (listen(ls, 16) != 0) { perror("listen"); exit(2); }
    printf("serving on http://127.0.0.1:%d (ctx %d, chunk %d, mem cache %zu MB, disk cache '%s')\n",
           port, ctx, pre_n, g_cache_mem_cap / (1024 * 1024), g_cache_dir.c_str());
    fflush(stdout);
    for (;;) {
        int fd = accept(ls, nullptr, nullptr);
        if (fd < 0) continue;
        std::string req;
        char buf[65536];
        size_t hdr_end = std::string::npos, content_len = 0;
        bool have_len = false;
        for (;;) {
            ssize_t n = recv(fd, buf, sizeof buf, 0);
            if (n <= 0) break;
            req.append(buf, (size_t)n);
            if (req.size() > (size_t)64 * 1024 * 1024) break;
            if (hdr_end == std::string::npos) {
                hdr_end = req.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    std::string hdr = req.substr(0, hdr_end + 4);
                    std::string low = hdr;
                    for (char & c : low) c = (char)tolower((unsigned char)c);
                    size_t p = low.find("content-length:");
                    if (p != std::string::npos) {
                        content_len = (size_t)strtoul(hdr.c_str() + p + 15, nullptr, 10);
                        have_len = true;
                    }
                }
            }
            if (hdr_end != std::string::npos && have_len && req.size() >= hdr_end + 4 + content_len) break;
            if (hdr_end != std::string::npos && !have_len) {
                // no body (GET)
                if (req.compare(0, 3, "GET") == 0) break;
            }
        }
        if (hdr_end == std::string::npos) { close(fd); continue; }
        std::string body = req.substr(hdr_end + 4, content_len);
        std::string method, path;
        {
            size_t sp1 = req.find(' ');
            size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : req.find(' ', sp1 + 1);
            if (sp1 != std::string::npos) {
                method = req.substr(0, sp1);
                path = sp2 == std::string::npos ? std::string() : req.substr(sp1 + 1, sp2 - sp1 - 1);
            }
        }
        int status = 200;
        std::string resp;
        if (path == "/health" || path == "/healthz") {
            resp = "{\"status\":\"ok\"}";
        } else if (method == "POST" && (path == "/completion" || path == "/v1/completions")) {
            std::string prompt;
            std::vector<int32_t> ids;
            bool have_ids = json_get_ids(body, "ids", ids);
            bool have_prompt = !have_ids && json_get_string(body, "prompt", prompt);
            double v = 0;
            float temp = def_temp, top_p = def_top_p;
            if (json_get_number(body, "temperature", v)) temp = (float)v;
            if (json_get_number(body, "top_p", v)) top_p = (float)v;
            int n_predict = 32;
            if (json_get_number(body, "n_predict", v)) n_predict = (int)v;
            else if (json_get_number(body, "max_tokens", v)) n_predict = (int)v;
            if (n_predict < 0) n_predict = 0;
            std::string skey;
            json_get_string(body, "session", skey);
            if (skey.empty()) json_get_string(body, "cache_key", skey);
            if (have_prompt) tok.encode(prompt, ids);
            if (!have_ids && !have_prompt) {
                status = 400;
                resp = "{\"error\":\"missing prompt or ids\"}";
            } else if ((int)ids.size() > ctx) {
                status = 400;
                resp = "{\"error\":\"prompt exceeds context\"}";
            } else {
                int base = 0;
                std::vector<float> cached_x;
                bool hit = false;
                if (!skey.empty()) {
                    auto it = g_sessions.find(skey);
                    if (it != g_sessions.end()) {
                        MemSession & e = it->second;
                        e.stamp = ++g_session_stamp;
                        bool pref = e.toks.size() <= ids.size();
                        for (size_t i = 0; pref && i < e.toks.size(); ++i)
                            if (e.toks[i] != ids[i]) pref = false;
                        if (pref) {
                            std::vector<uint8_t> bytes;
                            bool have = false;
                            if (!e.bytes.empty()) { bytes = e.bytes; have = true; }
                            else if (!e.disk.empty()) have = read_bytes_file(e.disk, bytes);
                            if (have) {
                                std::vector<int32_t> ctk;
                                if (deserialize_state(bytes, ctx, pre_n, ids, ctk, cached_x, s)) {
                                    hit = true;
                                    base = (int)ctk.size();
                                }
                            }
                        }
                    }
                }
                if (!hit) { state_zero(s); cached_x.clear(); base = 0; }
                ServeRun R = serve_run(ids, base, cached_x, n_predict, temp, top_p, pre_n, ctx, s);
                std::string text = tok.decode(R.out);
                if (!skey.empty()) {
                    std::vector<uint8_t> snap;
                    serialize_state(ctx, pre_n, R.processed, R.last_x, snap, s);
                    auto it = g_sessions.find(skey);
                    if (it != g_sessions.end() && !it->second.bytes.empty())
                        g_cache_mem_used -= it->second.bytes.size();
                    MemSession & e = g_sessions[skey];
                    e.toks = R.processed;
                    e.last_x = R.last_x;
                    e.bytes.swap(snap);
                    e.disk = session_disk_path(skey);
                    e.stamp = ++g_session_stamp;
                    g_cache_mem_used += e.bytes.size();
                    cache_spill_lru();
                }
                char stats[512];
                snprintf(stats, sizeof stats,
                         "\"timings\":{\"prefill_ms\":%.3f,\"decode_ms\":%.3f,\"prompt_tokens\":%zu,"
                         "\"cached_tokens\":%d,\"generated_tokens\":%zu,\"prefill_tokens\":%zu}",
                         R.t_prefill * 1e3, R.t_decode * 1e3, ids.size(), base, R.out.size(),
                         ids.size() - (size_t)base);
                std::string toks_json;
                {
                    char b[32];
                    for (size_t i = 0; i < R.out.size(); ++i) {
                        if (i) toks_json += ",";
                        snprintf(b, sizeof b, "%d", R.out[i]);
                        toks_json += b;
                    }
                }
                resp = std::string("{\"content\":\"") + json_escape(text) + "\",\"choices\":[{\"text\":\"" +
                       json_escape(text) + "\",\"index\":0,\"finish_reason\":\"length\"}],\"tokens\":[" +
                       toks_json + "]," + stats + ",\"session\":\"" + json_escape(skey) + "\"}";
                printf("serve: prompt=%zu cached=%d prefill=%.0f ms decode=%.0f ms gen=%zu%s\n",
                       ids.size(), base, R.t_prefill * 1e3, R.t_decode * 1e3, R.out.size(),
                       skey.empty() ? "" : (" session=" + skey).c_str());
                fflush(stdout);
            }
        } else {
            status = 404;
            resp = "{\"error\":\"not found\"}";
        }
        const char * reason = status == 200 ? "OK" : status == 400 ? "Bad Request" : "Not Found";
        char hdr[256];
        snprintf(hdr, sizeof hdr,
                 "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
                 "Connection: close\r\n\r\n", status, reason, resp.size());
        std::string out = std::string(hdr) + resp;
        size_t sent = 0;
        while (sent < out.size()) {
            ssize_t n = send(fd, out.data() + sent, out.size() - sent, 0);
            if (n <= 0) break;
            sent += (size_t)n;
        }
        close(fd);
    }
}

// ---------------------------------------------------------------- R144: continuous batching server
//
// The HTTP listener is concurrent; requests enter a FIFO queue and up to `max_batch` sequences are
// admitted at once.  Every scheduler iteration advances the active set:
//   - prefill jobs get a power-of-two chunk (shared across up to 4 jobs in one engine pass),
//   - decode jobs get one token a job, grouped in powers of two (1/2/4) so the batched GEMV depth is
//     supported and every job shares the dense/head/MoE reads,
//   - a finished prompt computes its head, samples the first output token, and enters the decode set.
// Each active job owns one State pool slot and its own position/history; session checkpoints are the
// same LRU/memory/disk R141 cache, now serialized from that job's pool state.

struct BJob {
    uint64_t id = 0;
    std::string skey, prompt;
    std::vector<int32_t> ids;
    bool have_prompt = false, have_ids = false;
    int n_predict = 32;
    float temp = 0.f, top_p = 0.9f;
    bool stream = false, chat = false;
    bool eos_hit = false;              // stop token generated: finish_reason stop/tool_calls
    chat::ChatContext chat_ctx;        // Qwen4 template options + tool schemas for the parser
    std::atomic<bool> cancelled{false};

    int pool = -1;
    int phase = 0;                    // 0 prefill, 1 prompt head, 2 decode, 3 done
    std::vector<int32_t> processed;
    std::vector<int64_t> hist;
    std::vector<int32_t> out;
    std::vector<float> last_x;
    int cursor = 0;
    int cached = 0;
    double t_req = 0.0, t_admit = 0.0, t_pre = 0.0, t_dec = 0.0;

    bool use_mtp = false;
    bool mtp_loaded = false;          // R155: block-40 state restored from a prefix snapshot
    std::vector<float> mtp_anchor_x;  // residual after cached prefix (for suffix block-40 init)
    int mtp_state_tokens = 0;         // tokens represented in this job's block-40 state
    std::vector<float> mtp_res;       // flat prompt residuals (token rows) for MTP prompt init
    long mtp_rounds = 0, mtp_kept = 0;
    int mtp_bad = 0;                   // R154: consecutive low-acceptance rounds
    int mtp_d = 0;                     // R154: current draft depth (mtp_k until a low-acceptance round)

    int status = 200;
    std::string resp;
    std::mutex m;
    std::condition_variable cv;
    bool done = false;
};
static std::mutex g_bj_mtx;
static std::condition_variable g_bj_cv;
static std::deque<std::shared_ptr<BJob>> g_bj_pending;
static std::atomic<uint64_t> g_bj_id{1};
static std::atomic<int> g_srv_active{0};
static std::atomic<long> g_srv_completed{0};
static int g_srv_ctx = 4096, g_srv_chunk = 64, g_srv_max_batch = 1, g_srv_mtp = 0;
static std::chrono::steady_clock::time_point g_srv_t0;
static Tokenizer * g_srv_tok = nullptr;

static const char * serve_reason(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 429: return "Too Many Requests";
        case 499: return "Client Closed Request";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "Error";
    }
}
static std::string serve_error_body(const char * type, const char * msg) {
    return std::string("{\"error\":{\"message\":\"") + json_escape(msg) + "\",\"type\":\"" +
           type + "\",\"param\":null,\"code\":null}}";
}
static bool serve_sock_closed(int fd) {
    char c;
    const ssize_t n = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    return false;
}
static bool serve_send_raw(int fd, const char * p, size_t n) {
    size_t sent = 0;
    while (sent < n) {
        const ssize_t k = send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (k <= 0) return false;
        sent += (size_t)k;
    }
    return true;
}
static void serve_send_json(int fd, int status, const std::string & resp) {
    char hdr[256];
    snprintf(hdr, sizeof hdr,
             "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
             "Connection: close\r\n\r\n", status, serve_reason(status), resp.size());
    std::string out = std::string(hdr) + resp;
    serve_send_raw(fd, out.data(), out.size());
}
static void bjob_push_out(const std::shared_ptr<BJob> & job, int32_t tok) {
    {
        std::lock_guard<std::mutex> lk(job->m);
        if (job->eos_hit) return;
        if (chat::is_stop_token(tok)) {
            // Qwen4 <|im_end|>/<|endoftext|>: stop before appending, and make the normal
            // out.size() >= n_predict check complete the job on this step.
            job->eos_hit = true;
            job->n_predict = (int)job->out.size();
        } else {
            job->out.push_back(tok);
        }
    }
    job->cv.notify_all();
}
static bool json_get_bool(const std::string & body, const std::string & key, bool & out) {
    size_t p;
    if (!json_find_key(body, key, p)) return false;
    if (body.compare(p, 4, "true") == 0) { out = true; return true; }
    if (body.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}
// Qwen4 chat response serialization (OpenAI chat.completion / chat.completion.chunk).
static std::string chat_message_json(const chat::ParsedOutput & po) {
    std::string m = "{\"role\":\"assistant\",\"content\":\"" + json_escape(po.content) + "\"";
    if (!po.reasoning.empty())
        m += ",\"reasoning_content\":\"" + json_escape(po.reasoning) + "\"";
    if (!po.tool_calls.empty()) {
        m += ",\"tool_calls\":[";
        for (size_t i = 0; i < po.tool_calls.size(); ++i) {
            if (i) m += ",";
            const auto & tc = po.tool_calls[i];
            m += "{\"id\":\"" + json_escape(tc.id) + "\",\"type\":\"function\","
                 "\"function\":{\"name\":\"" + json_escape(tc.name) +
                 "\",\"arguments\":\"" + json_escape(tc.arguments) + "\"}}";
        }
        m += "]";
    }
    m += "}";
    return m;
}
static std::string chat_tool_delta_json(const chat::ParsedToolCall & tc, int index) {
    return "{\"tool_calls\":[{\"index\":" + std::to_string(index) +
           ",\"id\":\"" + json_escape(tc.id) + "\",\"type\":\"function\","
           "\"function\":{\"name\":\"" + json_escape(tc.name) +
           "\",\"arguments\":\"" + json_escape(tc.arguments) + "\"}}]}";
}
static std::string chat_sse_frame(uint64_t jobid, const std::string & delta_json,
                                  const char * finish_reason) {
    std::string f = "data: {\"id\":\"chatcmpl-" + std::to_string(jobid) +
                    "\",\"object\":\"chat.completion.chunk\",\"created\":0,"
                    "\"model\":\"qwen4\",\"choices\":[{\"index\":0,\"delta\":" +
                    delta_json + ",\"finish_reason\":";
    if (finish_reason && *finish_reason) f += std::string("\"") + finish_reason + "\"";
    else f += "null";
    f += "}]}\n\n";
    return f;
}

static void serve_conn_thread(int fd, float def_temp, float def_top_p) {
    std::string req;
    char buf[65536];
    size_t hdr_end = std::string::npos, content_len = 0;
    bool have_len = false;
    for (;;) {
        ssize_t n = recv(fd, buf, sizeof buf, 0);
        if (n <= 0) break;
        req.append(buf, (size_t)n);
        if (req.size() > (size_t)64 * 1024 * 1024) break;
        if (hdr_end == std::string::npos) {
            hdr_end = req.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                std::string hdr = req.substr(0, hdr_end + 4);
                std::string low = hdr;
                for (char & c : low) c = (char)tolower((unsigned char)c);
                size_t p = low.find("content-length:");
                if (p != std::string::npos) {
                    content_len = (size_t)strtoul(hdr.c_str() + p + 15, nullptr, 10);
                    have_len = true;
                }
            }
        }
        if (hdr_end != std::string::npos && have_len && req.size() >= hdr_end + 4 + content_len) break;
        if (hdr_end != std::string::npos && !have_len && req.compare(0, 3, "GET") == 0) break;
    }
    if (hdr_end == std::string::npos) { close(fd); return; }
    if (content_len > (size_t)32 * 1024 * 1024) {
        serve_send_json(fd, 413, serve_error_body("invalid_request_error", "request body too large"));
        close(fd);
        return;
    }
    std::string body = req.substr(hdr_end + 4, content_len);
    std::string method, path;
    {
        size_t sp1 = req.find(' ');
        size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : req.find(' ', sp1 + 1);
        if (sp1 != std::string::npos) {
            method = req.substr(0, sp1);
            path = sp2 == std::string::npos ? std::string() : req.substr(sp1 + 1, sp2 - sp1 - 1);
        }
    }
    int status = 200;
    std::string resp;
    if (path == "/health" || path == "/healthz") {
        int queued = 0;
        {
            std::lock_guard<std::mutex> lk(g_bj_mtx);
            queued = (int)g_bj_pending.size();
        }
        double up = g_srv_t0.time_since_epoch().count() ? std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - g_srv_t0).count() : 0.0;
        char b[512];
        snprintf(b, sizeof b,
                 "{\"status\":\"ok\",\"model\":\"qwen4\",\"ctx\":%d,\"chunk\":%d,\"max_batch\":%d,"
                 "\"mtp\":%d,\"active\":%d,\"queued\":%d,\"completed\":%ld,\"uptime_s\":%.1f}",
                 g_srv_ctx, g_srv_chunk, g_srv_max_batch, g_srv_mtp, g_srv_active.load(), queued,
                 g_srv_completed.load(), up);
        resp = b;
    } else if (path == "/stats") {
        int queued = 0;
        {
            std::lock_guard<std::mutex> lk(g_bj_mtx);
            queued = (int)g_bj_pending.size();
        }
        double up = g_srv_t0.time_since_epoch().count() ? std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - g_srv_t0).count() : 0.0;
        char b[512];
        snprintf(b, sizeof b,
                 "{\"active\":%d,\"queued\":%d,\"completed\":%ld,\"uptime_s\":%.1f,\"ctx\":%d,"
                 "\"chunk\":%d,\"max_batch\":%d,\"mtp\":%d,\"cache_cap_bytes\":%zu}",
                 g_srv_active.load(), queued, g_srv_completed.load(), up, g_srv_ctx, g_srv_chunk,
                 g_srv_max_batch, g_srv_mtp, g_cache_mem_cap);
        resp = b;
    } else if (path == "/v1/models" || path == "/models") {
        resp = "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4\",\"object\":\"model\","
               "\"owned_by\":\"local\"}]}";
    } else if (method == "POST" &&
               (path == "/completion" || path == "/v1/completions" || path == "/v1/chat/completions")) {
        const bool is_chat = path == "/v1/chat/completions";
        auto job = std::make_shared<BJob>();
        job->id = g_bj_id.fetch_add(1);
        job->temp = def_temp; job->top_p = def_top_p; job->n_predict = 32;
        job->chat = is_chat;
        bool have_ids = false, have_prompt = false;
        std::string chat_err;
        if (is_chat) {
            chat::ChatRequest creq;
            if (chat::parse_chat_request(body, creq, chat_err)) {
                job->prompt = std::move(creq.prompt);
                job->chat_ctx = std::move(creq.ctx);
                have_prompt = !job->prompt.empty();
            }
        } else {
            have_ids = json_get_ids(body, "ids", job->ids);
            have_prompt = !have_ids && json_get_string(body, "prompt", job->prompt);
        }
        job->have_ids = have_ids; job->have_prompt = have_prompt;
        double v = 0;
        if (json_get_number(body, "temperature", v)) job->temp = (float)v;
        if (json_get_number(body, "top_p", v)) job->top_p = (float)v;
        if (json_get_number(body, "n_predict", v)) job->n_predict = (int)v;
        else if (json_get_number(body, "max_tokens", v)) job->n_predict = (int)v;
        if (job->n_predict < 1) job->n_predict = 1;
        json_get_bool(body, "stream", job->stream);
        json_get_string(body, "session", job->skey);
        if (job->skey.empty()) json_get_string(body, "cache_key", job->skey);
        if (is_chat && !chat_err.empty()) {
            status = 400;
            resp = serve_error_body("invalid_request_error", chat_err.c_str());
        } else if (!have_ids && !have_prompt) {
            status = 400;
            resp = serve_error_body("invalid_request_error",
                                    is_chat ? "missing messages" : "missing prompt or ids");
        } else {
            job->t_req = std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            {
                std::lock_guard<std::mutex> lk(g_bj_mtx);
                g_bj_pending.push_back(job);
            }
            g_bj_cv.notify_one();

            auto cancel = [&]() {
                job->cancelled.store(true);
                {
                    std::lock_guard<std::mutex> lk(g_bj_mtx);
                    for (auto it = g_bj_pending.begin(); it != g_bj_pending.end(); ++it)
                        if (it->get() == job.get()) { g_bj_pending.erase(it); break; }
                }
                g_bj_cv.notify_one();
                job->cv.notify_all();
            };
            const bool stream = job->stream;
            bool sse_started = false;
            bool eos_hit = false;
            int stream_tool_idx = 0;
            chat::StreamParser chat_sp(job->chat_ctx);
            size_t emitted_tokens = 0;
            std::string emitted_text;
            const char * obj_name = is_chat ? "chat.completion.chunk" : "text_completion";
            const std::string id_prefix = is_chat ? "chatcmpl-" : "cmpl-";
            auto send_delta_frame = [&](const std::string & delta_json,
                                        const char * finish_reason) -> bool {
                std::string frame = chat_sse_frame(job->id, delta_json, finish_reason);
                return serve_send_raw(fd, frame.data(), frame.size());
            };
            for (;;) {
                bool done = false;
                int jstatus = 200;
                std::string jresp;
                std::vector<int32_t> out_copy;
                {
                    std::unique_lock<std::mutex> lk(job->m);
                    if (stream) {
                        job->cv.wait_for(lk, std::chrono::milliseconds(40),
                                         [&] { return job->done || job->out.size() > emitted_tokens ||
                                                      job->cancelled.load(); });
                        done = job->done;
                        eos_hit = job->eos_hit;
                        jstatus = job->status;
                        jresp = job->resp;
                        if (job->out.size() > emitted_tokens || done) out_copy = job->out;
                    } else {
                        job->cv.wait_for(lk, std::chrono::milliseconds(40),
                                         [&] { return job->done || job->cancelled.load(); });
                        done = job->done;
                        eos_hit = job->eos_hit;
                        jstatus = job->status;
                        jresp = job->resp;
                    }
                }
                if (job->cancelled.load() || serve_sock_closed(fd)) {
                    cancel();
                    close(fd);
                    return;
                }
                if (stream) {
                    if (!sse_started && done && jstatus != 200) {
                        serve_send_json(fd, jstatus, jresp);
                        close(fd);
                        return;
                    }
                    if (!sse_started && (done || out_copy.size() > emitted_tokens)) {
                        const char * hdr =
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                            "Cache-Control: no-cache\r\nConnection: close\r\n\r\n";
                        if (!serve_send_raw(fd, hdr, strlen(hdr))) { cancel(); close(fd); return; }
                        sse_started = true;
                        if (is_chat && !send_delta_frame("{\"role\":\"assistant\"}", nullptr)) {
                            cancel(); close(fd); return;
                        }
                    }
                    if (sse_started && (done || out_copy.size() > emitted_tokens)) {
                        if (is_chat) {
                            std::string full = g_srv_tok ? g_srv_tok->decode(out_copy) : std::string();
                            chat::ChatDelta cd = chat_sp.feed(full, done);
                            if (!cd.reasoning.empty()) {
                                if (!send_delta_frame("{\"reasoning_content\":\"" +
                                                      json_escape(cd.reasoning) + "\"}", nullptr)) {
                                    cancel(); close(fd); return;
                                }
                            }
                            if (!cd.content.empty()) {
                                if (!send_delta_frame("{\"content\":\"" +
                                                      json_escape(cd.content) + "\"}", nullptr)) {
                                    cancel(); close(fd); return;
                                }
                            }
                            for (const auto & tc : cd.tool_calls) {
                                if (!send_delta_frame(chat_tool_delta_json(tc, stream_tool_idx++), nullptr)) {
                                    cancel(); close(fd); return;
                                }
                            }
                        } else {
                            std::string full = g_srv_tok ? g_srv_tok->decode(out_copy) : std::string();
                            if (full.size() > emitted_text.size()) {
                                std::string delta = full.substr(emitted_text.size());
                                emitted_text = full;
                                std::string frame;
                                frame.reserve(delta.size() * 4 + 256);
                                frame += "data: {\"id\":\"";
                                frame += id_prefix;
                                frame += std::to_string(job->id);
                                frame += "\",\"object\":\"";
                                frame += obj_name;
                                frame += "\",\"created\":0,\"model\":\"qwen4\",\"choices\":[{\"index\":0,";
                                frame += "\"text\":\"" + json_escape(delta) +
                                         "\",\"finish_reason\":null}]}\n\n";
                                if (!serve_send_raw(fd, frame.data(), frame.size())) {
                                    cancel(); close(fd); return;
                                }
                            }
                        }
                        emitted_tokens = out_copy.size();
                    }
                    if (done) {
                        const char * fr = eos_hit
                            ? (chat_sp.tool_call_count() > 0 ? "tool_calls" : "stop") : "length";
                        std::string frame;
                        if (is_chat) {
                            frame = chat_sse_frame(job->id, "{}", fr);
                        } else {
                            frame.reserve(256);
                            frame += "data: {\"id\":\"";
                            frame += id_prefix;
                            frame += std::to_string(job->id);
                            frame += "\",\"object\":\"";
                            frame += obj_name;
                            frame += "\",\"created\":0,\"model\":\"qwen4\",\"choices\":[{\"index\":0,";
                            frame += "\"text\":\"\",\"finish_reason\":\"";
                            frame += fr;
                            frame += "\"}]}\n\n";
                        }
                        frame += "data: [DONE]\n\n";
                        serve_send_raw(fd, frame.data(), frame.size());
                        close(fd);
                        return;
                    }
                } else if (done) {
                    status = jstatus;
                    resp = jresp;
                    break;
                }
            }
        }
    } else if (method != "POST" &&
               (path == "/completion" || path == "/v1/completions" || path == "/v1/chat/completions")) {
        status = 405;
        resp = serve_error_body("invalid_request_error", "use POST");
    } else {
        status = 404;
        resp = serve_error_body("invalid_request_error", "not found");
    }
    serve_send_json(fd, status, resp);
    close(fd);
}

static void serve_http_cont(int port, Tokenizer & tok, float def_temp, float def_top_p, int pre_n,
                            int ctx, int max_batch, hipStream_t s) {
    // per-active-slot state pools and per-batch-slot head slices
    std::vector<std::vector<State>> pool((size_t)max_batch);
    for (int p = 0; p < max_batch; ++p) {
        pool[(size_t)p].resize(NBLK);
        for (int il = 0; il < NBLK; ++il) state_init(pool[(size_t)p][(size_t)il], B[(size_t)il], ctx, s);
    }
    // R148: one MTP block state per state-pool slot (only the Bmtp attention cells are used).
    std::vector<std::vector<State>> mtp_pool((size_t)max_batch);
    std::vector<std::vector<State>> bak_pool;
    if (mtp_k > 0) {
        for (int p = 0; p < max_batch; ++p) {
            mtp_pool[(size_t)p].resize(NBLK + 1);
            state_init(mtp_pool[(size_t)p][(size_t)NBLK], Bmtp, ctx, s, false);
        }
        if (g_mtp_batch) {
            bak_pool.resize((size_t)max_batch);
            for (int p = 0; p < max_batch; ++p) {
                bak_pool[(size_t)p].resize(NBLK);
                for (int il = 0; il < NBLK; ++il)
                    if (!B[(size_t)il].attention)
                        state_init(bak_pool[(size_t)p][(size_t)il], B[(size_t)il], ctx, s);
            }
        }
    }
    HIPCHK(hipStreamSynchronize(s));
    int nhead_slots = std::max(max_batch, mtp_k > 0 ? mtp_k : 1);
    if (g_mtp_batch && mtp_k > 0)
        nhead_slots = std::max(nhead_slots, std::min(pre_n, CAP_ROWS));
    float * head_buf = dnew((size_t)nhead_slots * (size_t)h_out.rows);
    for (int p = 0; p < nhead_slots && p < (int)bs.size(); ++p)
        bs[(size_t)p].head = head_buf + (size_t)p * (size_t)h_out.rows;
    std::vector<int> free_pools;
    for (int p = max_batch - 1; p >= 0; --p) free_pools.push_back(p);
    std::vector<std::shared_ptr<BJob>> active;
    std::vector<std::vector<float>> emb((size_t)pre_n);
    struct PendingSnap {
        std::string key;
        int pool = -1;
        std::vector<int32_t> toks;
        std::vector<float> last_x;
        int mtp_valid = -1;               // tokens covered by the pool's block-40 state, -1 = none
    };
    std::deque<PendingSnap> pending_snaps;

    g_dev_res = true;
    g_prefill = false;
    g_mchunk = true;
    g_nb = pre_n;
    xh_b.assign((size_t)pre_n, std::vector<float>());
    if (!g_cache_dir.empty()) mkdir(g_cache_dir.c_str(), 0755);
    load_disk_cache_metadata(ctx, pre_n);

    auto now_s = []() { return std::chrono::steady_clock::now(); };

    auto make_cache_key = [&](const std::vector<int32_t> & toks) {
        std::string raw((const char *)toks.data(), sizeof(int32_t) * toks.size());
        char b[32];
        snprintf(b, sizeof b, "#%016llx", (unsigned long long)fnv64(raw));
        return std::string(b);
    };
    auto append_mtp_res = [&](const std::shared_ptr<BJob> & job, int slot0, int k) {
        if (!job->use_mtp || k <= 0) return;
        HIPCHK(hipStreamSynchronize(s));
        const size_t old = job->mtp_res.size();
        job->mtp_res.resize(old + (size_t)k * (size_t)DIM);
        HIPCHK(hipMemcpy(job->mtp_res.data() + old, bs[(size_t)slot0].x,
                         sizeof(float) * (size_t)k * (size_t)DIM, hipMemcpyDeviceToHost));
    };
    auto init_job_mtp = [&](const std::shared_ptr<BJob> & job) {
        if (!job->use_mtp || job->pool < 0) return;
        if (job->mtp_loaded) {
            // Block-40's state for `cached` tokens was restored with the snapshot; extend it over any
            // suffix the prefill pass just ran (mtp_res holds exactly those residuals).
            if (job->cached < (int)job->ids.size())
                mtp_prompt_init_suffix(mtp_pool[(size_t)job->pool], job->ids, job->mtp_res,
                                       job->cached, pre_n, job->mtp_anchor_x, s);
            job->mtp_loaded = false;
        } else {
            mtp_prompt_init(mtp_pool[(size_t)job->pool], job->ids, job->mtp_res, pre_n, s);
        }
        job->mtp_state_tokens = (int)job->processed.size();
        job->mtp_res.clear();
        job->mtp_res.shrink_to_fit();
    };
    auto flush_snaps = [&]() {
        while (!pending_snaps.empty()) {
            PendingSnap ps = std::move(pending_snaps.front());
            pending_snaps.pop_front();
            if (ps.pool >= 0) {
                if (ps.last_x.size() == (size_t)DIM) {
                    std::vector<uint8_t> snap;
                    State * mtpS = ps.mtp_valid >= 0 ? &mtp_pool[(size_t)ps.pool][(size_t)NBLK] : nullptr;
                    serialize_state_st(ctx, pre_n, ps.toks, ps.last_x, pool[(size_t)ps.pool], snap, s,
                                       mtpS, ps.mtp_valid);
                    auto it = g_sessions.find(ps.key);
                    if (it != g_sessions.end() && !it->second.bytes.empty())
                        g_cache_mem_used -= it->second.bytes.size();
                    MemSession & e = g_sessions[ps.key];
                    e.toks = ps.toks;
                    e.last_x = ps.last_x;
                    e.bytes.swap(snap);
                    e.disk = session_disk_path(ps.key);
                    e.stamp = ++g_session_stamp;
                    g_cache_mem_used += e.bytes.size();
                    cache_spill_lru();
                }
                free_pools.push_back(ps.pool);
            }
        }
    };
    auto complete_job = [&](std::shared_ptr<BJob> job, int status) {
        if (status == 200) {
            std::string text = tok.decode(job->out);
            double qms = (job->t_admit - job->t_req) * 1e3;
            double totms = (std::chrono::duration<double>(now_s().time_since_epoch()).count() - job->t_req) * 1e3;
            char stats[640];
            snprintf(stats, sizeof stats,
                     "\"timings\":{\"prefill_ms\":%.3f,\"decode_ms\":%.3f,\"queue_ms\":%.3f,"
                     "\"total_ms\":%.3f,\"prompt_tokens\":%zu,\"cached_tokens\":%d,"
                     "\"generated_tokens\":%zu,\"prefill_tokens\":%zu}",
                     job->t_pre * 1e3, job->t_dec * 1e3, qms, totms, job->ids.size(), job->cached,
                     job->out.size(), job->ids.size() - (size_t)job->cached);
            std::string toks_json;
            {
                char b[32];
                for (size_t i = 0; i < job->out.size(); ++i) {
                    if (i) toks_json += ",";
                    snprintf(b, sizeof b, "%d", job->out[i]);
                    toks_json += b;
                }
            }
            char usage[160];
            snprintf(usage, sizeof usage,
                     "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"total_tokens\":%zu}",
                     job->ids.size(), job->out.size(), job->ids.size() + job->out.size());
            if (job->chat) {
                chat::ParsedOutput po = chat::parse_chat_output(text, job->chat_ctx);
                const char * fr = job->eos_hit
                    ? (po.tool_calls.empty() ? "stop" : "tool_calls") : "length";
                job->resp = std::string("{\"id\":\"chatcmpl-") + std::to_string(job->id) +
                            "\",\"object\":\"chat.completion\",\"created\":0,\"model\":\"qwen4\","
                            "\"choices\":[{\"index\":0,\"message\":" + chat_message_json(po) +
                            ",\"finish_reason\":\"" + fr + "\"}]" + "," + usage + ",\"tokens\":[" +
                            toks_json + "]," + stats + ",\"session\":\"" + json_escape(job->skey) + "\"}";
            } else {
                const char * fr = job->eos_hit ? "stop" : "length";
                job->resp = std::string("{\"content\":\"") + json_escape(text) +
                            "\",\"choices\":[{\"text\":\"" + json_escape(text) +
                            "\",\"index\":0,\"finish_reason\":\"" + fr + "\"}]," + usage +
                            ",\"tokens\":[" + toks_json + "]," + stats +
                            ",\"session\":\"" + json_escape(job->skey) + "\"}";
            }
            if (job->skey.empty())
                printf("serve: prompt=%zu cached=%d prefill=%.0f ms decode=%.0f ms gen=%zu q=%.0f ms\n",
                       job->ids.size(), job->cached, job->t_pre * 1e3, job->t_dec * 1e3,
                       job->out.size(), qms);
            else
                printf("serve: prompt=%zu cached=%d prefill=%.0f ms decode=%.0f ms gen=%zu q=%.0f ms session=%s\n",
                       job->ids.size(), job->cached, job->t_pre * 1e3, job->t_dec * 1e3,
                       job->out.size(), qms, job->skey.c_str());
            fflush(stdout);
        } else if (status == 499) {
            job->resp = serve_error_body("cancelled", "client closed connection");
        } else {
            job->resp = serve_error_body("invalid_request_error", "prompt exceeds context or empty");
        }
        job->status = status;
        if (status == 200) g_srv_completed.fetch_add(1);
        job->phase = 3;
        if (status == 200 && job->pool >= 0 && job->last_x.size() == (size_t)DIM) {
            PendingSnap ps;
            ps.key = job->skey.empty() ? make_cache_key(job->processed) : job->skey;
            ps.pool = job->pool;
            ps.toks = job->processed;
            ps.last_x = job->last_x;
            // R155: the block-40 trailer rides along only when the job's draft state covers every token
            // in this snapshot (a job that fell back to plain decode has a stale block-40 state).
            if (job->use_mtp && job->mtp_state_tokens == (int)job->processed.size() &&
                job->pool >= 0 && mtp_k > 0)
                ps.mtp_valid = (int)job->processed.size();
            pending_snaps.push_back(std::move(ps));
            job->pool = -1;
        } else if (job->pool >= 0) {
            free_pools.push_back(job->pool);
            job->pool = -1;
        }
        {
            std::lock_guard<std::mutex> lk(job->m);
            job->done = true;
        }
        job->cv.notify_all();
    };

    int ls = socket(AF_INET, SOCK_STREAM, 0);
    if (ls < 0) { perror("socket"); exit(2); }
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);
    if (bind(ls, (sockaddr *)&addr, sizeof addr) != 0) { perror("bind"); exit(2); }
    if (listen(ls, 32) != 0) { perror("listen"); exit(2); }
    g_srv_ctx = ctx; g_srv_chunk = pre_n; g_srv_max_batch = max_batch; g_srv_mtp = mtp_k;
    g_srv_tok = &tok;
    g_srv_t0 = std::chrono::steady_clock::now();
    printf("serving on http://127.0.0.1:%d (ctx %d, chunk %d, max batch %d, mem cache %zu MB, disk cache '%s')\n",
           port, ctx, pre_n, max_batch, g_cache_mem_cap / (1024 * 1024), g_cache_dir.c_str());
    fflush(stdout);
    signal(SIGPIPE, SIG_IGN);

    // listener thread: accepts connections and hands each to a detached request thread
    std::thread([ls, def_temp, def_top_p]() {
        for (;;) {
            int fd = accept(ls, nullptr, nullptr);
            if (fd < 0) continue;
            std::thread(serve_conn_thread, fd, def_temp, def_top_p).detach();
        }
    }).detach();

    for (;;) {
        // R152: retire jobs whose HTTP client disconnected.  Active jobs get a 499 completion (no
        // snapshot, pool returned); pending ones are dropped here or by the request thread.
        for (auto it = active.begin(); it != active.end();) {
            if ((*it)->cancelled.load() && (*it)->phase != 3) complete_job(*it, 499);
            if ((*it)->phase == 3) it = active.erase(it); else ++it;
        }
        g_srv_active.store((int)active.size());
        // admit queued requests while slots are free (skip a request whose session key is already active)
        std::vector<std::shared_ptr<BJob>> admitted;
        {
            std::unique_lock<std::mutex> lk(g_bj_mtx);
            if (g_bj_pending.empty() && active.empty()) {
                if (!pending_snaps.empty()) {
                    lk.unlock();
                    flush_snaps();
                    lk.lock();
                    continue;
                }
                g_bj_cv.wait(lk);
            }
            if (active.empty() && !g_bj_pending.empty()) {
                lk.unlock();
                std::this_thread::sleep_for(std::chrono::milliseconds(2));   // coalesce a simultaneous burst
                lk.lock();
            }
            if (!pending_snaps.empty() && !g_bj_pending.empty()) {
                lk.unlock();
                flush_snaps();                                                // snapshots are deferred until the next
                lk.lock();                                                    // request needs a pool or a prefix
            }
            for (auto it = g_bj_pending.begin(); it != g_bj_pending.end() && !free_pools.empty();) {
                auto j = *it;
                if (j->cancelled.load()) { it = g_bj_pending.erase(it); continue; }
                bool dup = false;
                if (!j->skey.empty()) {
                    for (auto & a : active) if (a->skey == j->skey) { dup = true; break; }
                    for (auto & a : admitted) if (a->skey == j->skey) { dup = true; break; }
                }
                if (dup) { ++it; continue; }
                j->pool = free_pools.back();
                free_pools.pop_back();
                admitted.push_back(j);
                it = g_bj_pending.erase(it);
            }
        }
        for (auto & job : admitted) {
            if (!job->have_ids) tok.encode(job->prompt, job->ids);
            job->t_admit = std::chrono::duration<double>(now_s().time_since_epoch()).count();
            if (job->ids.empty() || (int)job->ids.size() > ctx) {
                complete_job(job, 400);
                continue;
            }
            if ((long long)job->ids.size() + job->n_predict > ctx) {
                job->n_predict = std::max(1, ctx - (int)job->ids.size());
            }
            job->use_mtp = (mtp_k > 0 && job->temp <= 0.f);
            state_zero_st(pool[(size_t)job->pool], s);
            bool hit = false;
            std::vector<int32_t> ctk;
            std::vector<float> cx;
            // Shared-prefix cache: any completed checkpoint (session-keyed or content-hash-keyed)
            // whose token history is a prefix of this request is a candidate; take the longest one.
            // R148: an MTP job has no serialized block-40 KV in the cache, so it rebuilds the prefix.
            std::vector<std::pair<size_t, std::string>> cands;
            {
                for (auto & kv : g_sessions) {
                    const MemSession & e = kv.second;
                    if (e.toks.empty() || e.toks.size() > job->ids.size() ||
                        e.toks.size() <= (size_t)job->cached) continue;
                    bool pref = true;
                    for (size_t i = 0; pref && i < e.toks.size(); ++i)
                        if (e.toks[i] != job->ids[i]) pref = false;
                    if (pref) cands.push_back({e.toks.size(), kv.first});
                }
                std::sort(cands.begin(), cands.end(), [](const std::pair<size_t, std::string> & a,
                                                           const std::pair<size_t, std::string> & b) {
                    return a.first > b.first;
                });
                for (auto & cd : cands) {
                    auto it = g_sessions.find(cd.second);
                    if (it == g_sessions.end()) continue;
                    MemSession & e = it->second;
                    e.stamp = ++g_session_stamp;
                    const std::vector<uint8_t> * bp = nullptr;
                    std::vector<uint8_t> disk_bytes;
                    if (!e.bytes.empty()) bp = &e.bytes;
                    else if (!e.disk.empty() && read_bytes_file(e.disk, disk_bytes)) bp = &disk_bytes;
                    State * mtpS = job->use_mtp
                        ? &mtp_pool[(size_t)job->pool][(size_t)NBLK] : nullptr;
                    if (bp && deserialize_state_st(*bp, ctx, pre_n, job->ids, ctk, cx,
                                                   pool[(size_t)job->pool], s, mtpS)) {
                        hit = true;
                        if (job->use_mtp) {
                            job->mtp_loaded = true;
                            job->mtp_anchor_x = cx;
                            job->mtp_state_tokens = (int)ctk.size();
                        }
                        // Promote a disk hit into the memory LRU when it fits the cap; the snapshot
                        // is already validated, so this can only evict another entry, not fail.
                        if (e.bytes.empty() && bp == &disk_bytes &&
                            disk_bytes.size() <= g_cache_mem_cap && !disk_bytes.empty()) {
                            size_t old = e.bytes.size();
                            e.bytes.swap(disk_bytes);
                            g_cache_mem_used = g_cache_mem_used - old + e.bytes.size();
                            cache_spill_lru();
                        }
                        break;
                    }
                }
            }
            if (hit) {
                job->cached = (int)ctk.size();
                job->processed = ctk;
                job->hist.assign(ctk.begin(), ctk.end());
                job->last_x = cx;
                job->cursor = job->cached;
                printf("serve: reuse prefix %d token(s) for request '%s'\n", job->cached,
                       job->skey.empty() ? "(none)" : job->skey.c_str());
                fflush(stdout);
            } else {
                job->cached = 0;
                job->cursor = 0;
                job->processed.clear();
                job->hist.clear();
                job->last_x.clear();
            }
            job->phase = (job->cursor < (int)job->ids.size()) ? 0 : 1;
            active.push_back(job);
        }

        // ---- R145: mixed prefill+decode pass.  When decode jobs and prefill jobs coexist, one
        // engine pass carries every decode token (k=1) plus arbitrary-length prompt chunks whose
        // total fills a supported power-of-two depth; dense/MoE/head reads are shared by all tokens.
        bool did_mixed = false;
        {
            std::vector<std::shared_ptr<BJob>> dj, pj;
            for (auto & j : active) {
                if (j->phase == 2) dj.push_back(j);
                else if (j->phase == 0) pj.push_back(j);
            }
            if (!dj.empty() && !pj.empty()) {
                const int D = (int)dj.size();
                std::sort(pj.begin(), pj.end(), [](const std::shared_ptr<BJob> & a,
                                                   const std::shared_ptr<BJob> & b) {
                    return a->cursor < b->cursor;
                });
                int sum_rem = 0;
                for (auto & j : pj) sum_rem += (int)j->ids.size() - j->cursor;
                int M = 0;
                for (int cand = pre_n; cand >= 2; cand /= 2) {
                    if (cand > D && cand - D <= sum_rem) { M = cand; break; }
                }
                if (M > 0) {
                    const int R = M - D;
                    const int np = std::min((int)pj.size(), R);
                    std::vector<int> q((size_t)np, 0);
                    int left = R;
                    while (left > 0) {
                        bool any = false;
                        for (int z = 0; z < np && left > 0; ++z) {
                            int rem = (int)pj[(size_t)z]->ids.size() - pj[(size_t)z]->cursor - q[(size_t)z];
                            if (rem > 0) { q[(size_t)z]++; --left; any = true; }
                        }
                        if (!any) break;
                    }
                    if (left == 0) {
                        const int nseq = D + np;
                        int off = 0;
                        std::vector<std::vector<float>> dj_oldx((size_t)D);
                        std::vector<int> dj_tid((size_t)D, -1), dj_pos((size_t)D, 0);
                        xh_b.assign((size_t)pre_n, std::vector<float>());
                        for (int t = 0; t < D; ++t) {
                            auto & job = dj[(size_t)t];
                            g_mst[t] = &pool[(size_t)job->pool];
                            g_seq_off[t] = off; g_seq_n[t] = 1;
                            const int slot = off++;
                            const int32_t tid = job->out.back();
                            dj_oldx[(size_t)t] = job->last_x;
                            dj_tid[(size_t)t] = tid;
                            dj_pos[(size_t)t] = (int)job->processed.size();
                            xh_b[(size_t)slot] = embed_row(tid);
                            const size_t avail = std::min<size_t>(2, job->hist.size());
                            std::vector<int64_t> tail;
                            for (size_t j = avail; j > 0; --j)
                                tail.push_back(job->hist[job->hist.size() - j]);
                            emb[(size_t)slot] = ple_row(tid, tail);
                            job->hist.push_back(tid);
                            bs[(size_t)slot].x_valid = false;
                            g_slot_seq[slot] = t;
                            g_slot_pos[slot] = (int)job->processed.size();
                        }
                        for (int z = 0; z < np; ++z) {
                            auto & job = pj[(size_t)z];
                            const int seq = D + z;
                            const int k = q[(size_t)z];
                            const int bcur = job->cursor;
                            g_mst[seq] = &pool[(size_t)job->pool];
                            g_seq_off[seq] = off; g_seq_n[seq] = k;
                            for (int i = 0; i < k; ++i) {
                                const int slot = off + i;
                                const int32_t tid = job->ids[(size_t)(bcur + i)];
                                const size_t avail = std::min<size_t>(2, job->hist.size());
                                std::vector<int64_t> tail;
                                for (size_t j = avail; j > 0; --j)
                                    tail.push_back(job->hist[job->hist.size() - j]);
                                xh_b[(size_t)slot] = embed_row(tid);
                                emb[(size_t)slot] = ple_row(tid, tail);
                                job->hist.push_back(tid);
                                job->processed.push_back(tid);
                                bs[(size_t)slot].x_valid = false;
                                g_slot_seq[slot] = seq;
                                g_slot_pos[slot] = bcur + i;
                            }
                            job->cursor = bcur + k;
                            off += k;
                        }
                        g_nb = M; g_num_seq = nseq;
                        const auto tm = now_s();
                        for (int il = 0; il < NBLK; ++il) {
                            if (il == 1) {
                                for (int seq = 0; seq < nseq; ++seq) {
                                    const int so = g_seq_off[seq], k = g_seq_n[seq];
                                    State & S = (*g_mst[seq])[1];
                                    if (g_dev_res && k >= 2) {
                                        ple_insert_chunk_dev(B[1], S, bs[(size_t)so].x, emb, k, s, so);
                                        for (int t = 0; t < k; ++t) bs[(size_t)(so + t)].x_valid = true;
                                        g_dev_x_valid = true;
                                    } else {
                                        for (int i = 0; i < k; ++i) {
                                            const int slot = so + i;
                                            bind_slot(slot);
                                            if (g_dev_res) xh_b[(size_t)slot] = down(g_x, DIM);
                                            xh_b[(size_t)slot] = ple_insert(B[1], S, xh_b[(size_t)slot],
                                                                            emb[(size_t)slot], s);
                                            bs[(size_t)slot].x_valid = false;
                                        }
                                    }
                                }
                            }
                            if (B[(size_t)il].attention) attn_block_b(B[(size_t)il], il, 0, s);
                            else                         gdn_block_b(B[(size_t)il], il, s);
                        }
                        if (mtp_k > 0) {
                            for (int z = 0; z < np; ++z)
                                append_mtp_res(pj[(size_t)z], g_seq_off[D + z], q[(size_t)z]);
                        }
                        const double dt = std::chrono::duration<double>(now_s() - tm).count();
                        for (int t = 0; t < D; ++t) {
                            auto & job = dj[(size_t)t];
                            bind_slot(t);
                            if (g_dev_res) xh_b[(size_t)t] = down(g_x, DIM);
                            job->last_x = xh_b[(size_t)t];
                            job->processed.push_back(job->out.back());
                            job->t_dec += dt;
                        }
                        for (int z = 0; z < np; ++z) {
                            auto & job = pj[(size_t)z];
                            job->t_pre += dt;
                            if (job->cursor >= (int)job->ids.size()) {
                                const int slot = g_seq_off[D + z] + q[(size_t)z] - 1;
                                HIPCHK(hipStreamSynchronize(s));
                                job->last_x = down(bs[(size_t)slot].x, DIM);
                                job->phase = 1;
                            }
                        }
                        if (D == 1) {
                            auto & job = dj[0];
                            bind_slot(0);
                            head_forward(job->last_x, s);
                            int32_t arg = serve_sample(job->temp, job->top_p, s);
                            bjob_push_out(job, arg);
                        } else if (D == 2 || D == 4) {
                            g_nb = D;
                            for (int t = 0; t < D; ++t) {
                                xh_b[(size_t)t] = dj[(size_t)t]->last_x;
                                bs[(size_t)t].x_valid = false;
                            }
                            head_forward_b(s);
                            for (int t = 0; t < D; ++t) {
                                bind_slot(t);
                                int32_t arg = serve_sample(dj[(size_t)t]->temp, dj[(size_t)t]->top_p, s);
                                bjob_push_out(dj[(size_t)t], arg);
                            }
                        } else {                         // D == 3: 2 batched + 1 single head
                            g_nb = 2;
                            xh_b[0] = dj[0]->last_x; xh_b[1] = dj[1]->last_x;
                            bs[0].x_valid = false; bs[1].x_valid = false;
                            head_forward_b(s);
                            for (int t = 0; t < 2; ++t) {
                                bind_slot(t);
                                int32_t arg = serve_sample(dj[(size_t)t]->temp, dj[(size_t)t]->top_p, s);
                                bjob_push_out(dj[(size_t)t], arg);
                            }
                            bind_slot(0);
                            head_forward(dj[2]->last_x, s);
                            int32_t arg = serve_sample(dj[2]->temp, dj[2]->top_p, s);
                            bjob_push_out(dj[2], arg);
                        }
                        if (mtp_k > 0) {
                            for (int t = 0; t < D; ++t) {
                                auto & job = dj[(size_t)t];
                                if (!job->use_mtp || job->pool < 0) continue;
                                mtp_block_only(mtp_pool[(size_t)job->pool], dj_tid[(size_t)t],
                                               dj_oldx[(size_t)t], dj_pos[(size_t)t], s);
                            }
                        }
                        for (int t = 0; t < D; ++t) {
                            auto & job = dj[(size_t)t];
                            if ((int)job->out.size() >= job->n_predict) complete_job(job, 200);
                        }
                        did_mixed = true;
                    }
                }
            }
        }

        if (!did_mixed) {
        // ---- one prefill round for the least-progressed prefill jobs (up to 4, power of two)
        {
            std::vector<std::shared_ptr<BJob>> pj;
            for (auto & j : active) if (j->phase == 0) pj.push_back(j);
            if (!pj.empty()) {
                std::sort(pj.begin(), pj.end(), [](const std::shared_ptr<BJob> & a,
                                                   const std::shared_ptr<BJob> & b) {
                    return a->cursor < b->cursor;
                });
                int chosen = 1;
                while (chosen * 2 <= (int)pj.size() && chosen * 2 <= 4) chosen *= 2;
                int minrem = INT_MAX;
                for (int z = 0; z < chosen; ++z)
                    minrem = std::min(minrem, (int)pj[(size_t)z]->ids.size() - pj[(size_t)z]->cursor);
                int cap = std::max(1, pre_n / chosen);
                int k = 1;
                while (k * 2 <= std::min(minrem, cap)) k *= 2;
                const int M = chosen * k;
                g_nb = M; g_num_seq = chosen;
                xh_b.assign((size_t)pre_n, std::vector<float>());
                int off = 0;
                for (int z = 0; z < chosen; ++z) {
                    auto & job = pj[(size_t)z];
                    g_mst[z] = &pool[(size_t)job->pool];
                    g_seq_off[z] = off;
                    g_seq_n[z] = k;
                    const int bcur = job->cursor;
                    for (int i = 0; i < k; ++i) {
                        const int slot = off + i;
                        const int32_t tid = job->ids[(size_t)(bcur + i)];
                        const size_t avail = std::min<size_t>(2, job->hist.size());
                        std::vector<int64_t> tail;
                        for (size_t j = avail; j > 0; --j)
                            tail.push_back(job->hist[job->hist.size() - j]);
                        xh_b[(size_t)slot] = embed_row(tid);
                        emb[(size_t)slot] = ple_row(tid, tail);
                        job->hist.push_back(tid);
                        job->processed.push_back(tid);
                        bs[(size_t)slot].x_valid = false;
                        g_slot_seq[slot] = z;
                        g_slot_pos[slot] = bcur + i;
                    }
                    job->cursor = bcur + k;
                    off += k;
                }
                const auto tp = now_s();
                for (int il = 0; il < NBLK; ++il) {
                    if (il == 1) {
                        for (int z = 0; z < chosen; ++z) {
                            auto & job = pj[(size_t)z];
                            const int so = g_seq_off[z];
                            State & S = (*g_mst[z])[1];
                            if (g_dev_res && k >= 2) {
                                ple_insert_chunk_dev(B[1], S, bs[(size_t)so].x, emb, k, s, so);
                                for (int t = 0; t < k; ++t) bs[(size_t)(so + t)].x_valid = true;
                                g_dev_x_valid = true;
                            } else {
                                for (int i = 0; i < k; ++i) {
                                    const int slot = so + i;
                                    bind_slot(slot);
                                    if (g_dev_res) xh_b[(size_t)slot] = down(g_x, DIM);
                                    xh_b[(size_t)slot] = ple_insert(B[1], S, xh_b[(size_t)slot],
                                                                    emb[(size_t)slot], s);
                                    bs[(size_t)slot].x_valid = false;
                                }
                            }
                        }
                    }
                    if (B[(size_t)il].attention) attn_block_b(B[(size_t)il], il, 0, s);
                    else                         gdn_block_b(B[(size_t)il], il, s);
                }
                if (mtp_k > 0) {
                    for (int z = 0; z < chosen; ++z)
                        append_mtp_res(pj[(size_t)z], g_seq_off[z], k);
                }
                const double dt = std::chrono::duration<double>(now_s() - tp).count();
                for (int z = 0; z < chosen; ++z) {
                    auto & job = pj[(size_t)z];
                    job->t_pre += dt;
                    if (job->cursor >= (int)job->ids.size()) {
                        const int slot = g_seq_off[z] + k - 1;
                        HIPCHK(hipStreamSynchronize(s));
                        job->last_x = down(bs[(size_t)slot].x, DIM);
                        job->phase = 1;
                    }
                }
            }
        }

        }

        // ---- prompt heads: sample the first output token from the last prompt residual.  When 2/4
        // prompts finish together the 508 MB head is read once (K=1 keeps the single-sequence path).
        for (;;) {
            std::vector<std::shared_ptr<BJob>> hj;
            for (auto & j : active) if (j->phase == 1) hj.push_back(j);
            if (hj.empty()) break;
            int K = 1;
            while (K * 2 <= (int)hj.size() && K * 2 <= 4) K *= 2;
            if (K > max_batch) K = max_batch;
            const auto th = now_s();
            if (K == 1) {
                auto & job = hj[0];
                bind_slot(0);
                head_forward(job->last_x, s);
                int32_t arg = serve_sample(job->temp, job->top_p, s);
                bjob_push_out(job, arg);
                if (job->use_mtp) init_job_mtp(job);
                job->t_pre += std::chrono::duration<double>(now_s() - th).count();
                if ((int)job->out.size() >= job->n_predict) complete_job(job, 200);
                else job->phase = 2;
            } else {
                g_nb = K;
                for (int t = 0; t < K; ++t) {
                    xh_b[(size_t)t] = hj[(size_t)t]->last_x;
                    bs[(size_t)t].x_valid = false;
                }
                head_forward_b(s);
                for (int t = 0; t < K; ++t) {
                    auto & job = hj[(size_t)t];
                    bind_slot(t);
                    int32_t arg = serve_sample(job->temp, job->top_p, s);
                    bjob_push_out(job, arg);
                }
                const double dt = std::chrono::duration<double>(now_s() - th).count();
                for (int t = 0; t < K; ++t) {
                    auto & job = hj[(size_t)t];
                    if (job->use_mtp) init_job_mtp(job);
                    job->t_pre += dt;
                    if ((int)job->out.size() >= job->n_predict) complete_job(job, 200);
                    else job->phase = 2;
                }
            }
        }

        // ---- batched decode: groups of power-of-two active decode jobs (2 or 4 share a step)
        if (!did_mixed) {
        auto serve_mtp_round = [&](std::shared_ptr<BJob> job) {
            const auto td = now_s();
            const int remaining = job->n_predict - (int)job->out.size();
            if (remaining <= 0) { complete_job(job, 200); return; }
            if (!job->mtp_d) job->mtp_d = mtp_k;
            int D = std::min(job->mtp_d, remaining);
            if (D == 3) D = 2;
            const int base_pos = (int)job->processed.size();
            const int32_t pending = job->out.back();
            std::vector<float> cur_last_x = job->last_x;
            MtpDraft dr = mtp_draft(mtp_pool[(size_t)job->pool], cur_last_x, pending, D,
                                    base_pos, s);
            std::vector<int32_t> toks((size_t)D);
            toks[0] = pending;
            for (int i = 1; i < D; ++i) toks[(size_t)i] = dr.d[(size_t)(i - 1)];
            state_copy_recurrent(st_bak, pool[(size_t)job->pool], s);
            std::vector<std::vector<float>> res;
            target_chunk_run(pool[(size_t)job->pool], st_bak, toks, job->hist, base_pos,
                             pre_n, res, s);
            std::vector<int32_t> args((size_t)D);
            for (int j = 0; j < D; ++j) xh_b[(size_t)j] = res[(size_t)j];
            g_nb = D;
            head_forward_b(s);
            for (int j = 0; j < D; ++j) {
                bind_slot(j);
                launch_argmax(g_head, g_tok_out, g_pv, g_pi, h_out.rows, s);
                HIPCHK(hipStreamSynchronize(s));
                int32_t a = 0;
                HIPCHK(hipMemcpy(&a, g_tok_out, sizeof(int), hipMemcpyDeviceToHost));
                args[(size_t)j] = a;
            }
            int kept = D;
            for (int j = 0; j < D; ++j) {
                if (args[(size_t)j] != dr.d[(size_t)j]) { kept = j + 1; break; }
            }
            std::vector<float> new_last_x;
            mtp_finish_verify(pool[(size_t)job->pool], st_bak, toks, job->hist, base_pos,
                              pre_n, kept, res, new_last_x, s);
            if (g_idx_on && kept < D)
                mtp_commit_draft_indexer(mtp_pool[(size_t)job->pool], dr, base_pos, kept, s);
            for (int i = 1; i < kept; ++i) bjob_push_out(job, toks[(size_t)i]);
            bjob_push_out(job, args[(size_t)(kept - 1)]);
            for (int i = 0; i < kept; ++i) {
                job->hist.push_back(toks[(size_t)i]);
                job->processed.push_back(toks[(size_t)i]);
            }
            job->last_x = new_last_x;
            job->mtp_state_tokens = (int)job->processed.size();
            ++job->mtp_rounds;
            job->mtp_kept += kept;
            if (kept <= 1) {
                if (++job->mtp_bad >= 2) job->use_mtp = false;   // R154: resume batched decode path
                else job->mtp_d = 2;
            } else job->mtp_bad = 0;
            job->t_dec += std::chrono::duration<double>(now_s() - td).count();
            if ((int)job->out.size() >= job->n_predict) complete_job(job, 200);
        };
        auto serve_mtp_batch_round = [&](std::vector<std::shared_ptr<BJob>> & grp, int D, int M) {
            struct Work {
                std::shared_ptr<BJob> job;
                MtpDraft dr;
                std::vector<int32_t> toks;
                int base_pos = 0;
                int off = 0;
                std::vector<int32_t> args;
                int kept = 0;
            };
            const auto t0 = now_s();
            std::vector<Work> ws;
            ws.reserve(grp.size());
            std::vector<VSeq> seqs;
            seqs.reserve(grp.size());
            int off = 0;
            for (size_t k = 0; k < grp.size(); ++k) {
                auto job = grp[k];
                Work w;
                w.job = job;
                w.base_pos = (int)job->processed.size();
                w.off = off;
                const int32_t pending = job->out.back();
                std::vector<float> cur_last_x = job->last_x;
                w.dr = mtp_draft(mtp_pool[(size_t)job->pool], cur_last_x, pending, D,
                                 w.base_pos, s);
                w.toks.resize((size_t)D);
                w.toks[0] = pending;
                for (int i = 1; i < D; ++i) w.toks[(size_t)i] = w.dr.d[(size_t)(i - 1)];
                state_copy_recurrent(bak_pool[(size_t)job->pool], pool[(size_t)job->pool], s);
                w.args.assign((size_t)D, 0);
                off += D;
                ws.push_back(std::move(w));
            }
            for (size_t k = 0; k < ws.size(); ++k) {
                VSeq v;
                auto & w = ws[k];
                v.states = &pool[(size_t)w.job->pool];
                v.bak = &bak_pool[(size_t)w.job->pool];
                v.toks = &w.toks;
                v.hist = &w.job->hist;
                v.base_pos = w.base_pos;
                v.off = w.off;
                seqs.push_back(v);
            }
            std::vector<std::vector<std::vector<float>>> resm;
            // R155: depth >= 8 dense GEMV switches to the 16-lane arm (and grouped MoE/split arms
            // re-associate); verification must reproduce single-token decode bit for bit, so force the
            // exact arms for the whole batched verify + head.
            const bool prev_lpr = g_lpr_gemv, prev_exact = g_exact_chunk;
            g_lpr_gemv = false;
            g_exact_chunk = true;
            target_chunk_run_multi(seqs, M, pre_n, resm, s);
            xh_b.assign((size_t)std::max(pre_n, M), std::vector<float>());
            for (size_t k = 0; k < ws.size(); ++k)
                for (int j = 0; j < D; ++j)
                    xh_b[(size_t)(ws[k].off + j)] = resm[k][(size_t)j];
            g_nb = M;
            head_forward_b(s);
            for (size_t k = 0; k < ws.size(); ++k) {
                for (int j = 0; j < D; ++j) {
                    bind_slot(ws[k].off + j);
                    launch_argmax(g_head, g_tok_out, g_pv, g_pi, h_out.rows, s);
                    HIPCHK(hipStreamSynchronize(s));
                    int32_t a = 0;
                    HIPCHK(hipMemcpy(&a, g_tok_out, sizeof(int), hipMemcpyDeviceToHost));
                    ws[k].args[(size_t)j] = a;
                }
                int kept = D;
                for (int j = 0; j < D; ++j)
                    if (ws[k].args[(size_t)j] != ws[k].dr.d[(size_t)j]) { kept = j + 1; break; }
                ws[k].kept = kept;
            }
            g_lpr_gemv = prev_lpr;
            g_exact_chunk = prev_exact;
            std::vector<int> kepts;
            kepts.reserve(ws.size());
            for (auto & w : ws) kepts.push_back(w.kept);
            std::vector<std::vector<float>> last_xs;
            mtp_finish_verify_multi(seqs, pre_n, kepts, resm, last_xs, s);
            const double dt = std::chrono::duration<double>(now_s() - t0).count();
            for (size_t k = 0; k < ws.size(); ++k) {
                auto & w = ws[k];
                auto job = w.job;
                const int kept = w.kept;
                if (g_idx_on && kept < D)
                    mtp_commit_draft_indexer(mtp_pool[(size_t)job->pool], w.dr, w.base_pos, kept, s);
                for (int i = 1; i < kept; ++i) bjob_push_out(job, w.toks[(size_t)i]);
                bjob_push_out(job, w.args[(size_t)(kept - 1)]);
                for (int i = 0; i < kept; ++i) {
                    job->hist.push_back(w.toks[(size_t)i]);
                    job->processed.push_back(w.toks[(size_t)i]);
                }
                job->last_x = last_xs[k];
                job->mtp_state_tokens = (int)job->processed.size();
                ++job->mtp_rounds;
                job->mtp_kept += kept;
                if (kept <= 1) {
                    if (++job->mtp_bad >= 2) job->use_mtp = false;
                    else job->mtp_d = 2;
                } else job->mtp_bad = 0;
                job->t_dec += dt;
                if ((int)job->out.size() >= job->n_predict) complete_job(job, 200);
            }
        };
        for (;;) {
            for (auto it = active.begin(); it != active.end();) {
                if ((*it)->cancelled.load() && (*it)->phase != 3) complete_job(*it, 499);
                if ((*it)->phase == 3) it = active.erase(it); else ++it;
            }
            g_srv_active.store((int)active.size());
            std::vector<std::shared_ptr<BJob>> dj, mdj, ndj;
            for (auto & j : active) if (j->phase == 2) {
                if (mtp_k > 0 && j->use_mtp) mdj.push_back(j);
                else ndj.push_back(j);
            }
            if (mdj.empty() && ndj.empty()) break;
            if (g_mtp_batch && !bak_pool.empty()) {
                for (size_t i = 0; i < mdj.size();) {
                    auto & j0 = mdj[i];
                    const int rem0 = j0->n_predict - (int)j0->out.size();
                    if (rem0 <= 0) { serve_mtp_round(j0); ++i; continue; }
                    int d0 = std::min(j0->mtp_d ? j0->mtp_d : mtp_k, rem0);
                    if (d0 == 3) d0 = 2;
                    std::vector<std::shared_ptr<BJob>> grp{j0};
                    int sum = d0;
                    size_t j = i + 1;
                    while (j < mdj.size() && grp.size() < 4) {
                        auto & jj = mdj[j];
                        const int rem = jj->n_predict - (int)jj->out.size();
                        if (rem <= 0) break;
                        int dj = std::min(jj->mtp_d ? jj->mtp_d : mtp_k, rem);
                        if (dj == 3) dj = 2;
                        const int ns = sum + dj;
                        if (dj == d0 && ns <= CAP_ROWS && ns <= pre_n &&
                            (ns == 2 || ns == 4 || ns == 8 || ns == 16)) {
                            grp.push_back(jj);
                            sum = ns;
                            ++j;
                        } else break;
                    }
                    if (grp.size() == 1) { serve_mtp_round(j0); ++i; }
                    else { serve_mtp_batch_round(grp, d0, sum); i = j; }
                }
            } else {
                for (auto & job : mdj) serve_mtp_round(job);
            }
            if (ndj.empty()) continue;
            dj = std::move(ndj);
            int K = 1;
            while (K * 2 <= (int)dj.size() && K * 2 <= 4) K *= 2;
            if (K > max_batch) K = max_batch;
            g_nb = K; g_num_seq = K;
            for (int t = 0; t < K; ++t) {
                auto & job = dj[(size_t)t];
                g_mst[t] = &pool[(size_t)job->pool];
                g_seq_off[t] = t; g_seq_n[t] = 1;
                g_slot_seq[t] = t;
                g_slot_pos[t] = (int)job->processed.size();
                const int32_t tid = job->out.back();
                xh_b[(size_t)t] = embed_row(tid);
                const size_t avail = std::min<size_t>(2, job->hist.size());
                std::vector<int64_t> tail;
                for (size_t j = avail; j > 0; --j) tail.push_back(job->hist[job->hist.size() - j]);
                emb[(size_t)t] = ple_row(tid, tail);
                job->hist.push_back(tid);
                bs[(size_t)t].x_valid = false;
            }
            const auto td = now_s();
            for (int il = 0; il < NBLK; ++il) {
                if (il == 1) {
                    for (int t = 0; t < K; ++t) {
                        auto & job = dj[(size_t)t];
                        bind_slot(t);
                        if (g_dev_res) xh_b[(size_t)t] = down(g_x, DIM);
                        xh_b[(size_t)t] = ple_insert(B[1], pool[(size_t)job->pool][1],
                                                      xh_b[(size_t)t], emb[(size_t)t], s);
                        bs[(size_t)t].x_valid = false;
                    }
                }
                if (B[(size_t)il].attention) attn_block_b(B[(size_t)il], il, 0, s);
                else                         gdn_block_b(B[(size_t)il], il, s);
            }
            for (int t = 0; t < K; ++t) {
                auto & job = dj[(size_t)t];
                bind_slot(t);
                if (g_dev_res) xh_b[(size_t)t] = down(g_x, DIM);
                job->last_x = xh_b[(size_t)t];
                job->processed.push_back(job->out.back());
            }
            head_forward_b(s);
            for (int t = 0; t < K; ++t) {
                auto & job = dj[(size_t)t];
                bind_slot(t);
                int32_t arg = serve_sample(job->temp, job->top_p, s);
                bjob_push_out(job, arg);
            }
            const double dt = std::chrono::duration<double>(now_s() - td).count();
            for (int t = 0; t < K; ++t) {
                auto & job = dj[(size_t)t];
                job->t_dec += dt;
                if ((int)job->out.size() >= job->n_predict) complete_job(job, 200);
            }
        }
        }

        // remove completed jobs
        active.erase(std::remove_if(active.begin(), active.end(),
                                    [](const std::shared_ptr<BJob> & j) { return j->phase == 3; }),
                     active.end());
        g_srv_active.store((int)active.size());
    }
}

int main(int argc, char ** argv) {
    // R117: the shallow expert `down` (nblk 8) takes 8 lanes a row instead of 32, where 24 of them address
    // blocks that do not exist.  Both arms are in the KL band (1.257e-02 vs 8.997e-03 against the golden,
    // argmax 198 in both); this knob is how they are run against each other.
    if (getenv("GFX906_QWEN4_NO_LPR8")) gfx906_qwen4::iq3s_lpr8 = false;
    if (getenv("GFX906_QWEN4_UNION_CAP")) gfx906_qwen4::moe_union_cap = atoi(getenv("GFX906_QWEN4_UNION_CAP"));
    if (getenv("GFX906_QWEN4_GROUP_BX")) gfx906_qwen4::moe_group_bx = atoi(getenv("GFX906_QWEN4_GROUP_BX"));
    if (const char * gg = getenv("GFX906_QWEN4_GROUP_G")) {
        const int g = atoi(gg);
        gfx906_qwen4::moe_group_g_iq3s = g; gfx906_qwen4::moe_group_g_iq2s = g;
        gfx906_qwen4::moe_group_g_iq2xxs = g; gfx906_qwen4::moe_group_g_iq2xs = g;
        gfx906_qwen4::moe_group_g_iq3xxs = g;
    }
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
    std::vector<std::string> prompt_files;
    std::string ids_arg, verify;
    int ntokens = 32, ctx = 4096;
    bool profile = false, trace = false, no_gather = false, pin_gather = false;
    std::string arena_file, dump_routing;
    int arena_slabs = -1;                   // -1: as many as fit after the dense set and a headroom
    int batch_n = 1;                        // R105: independent sequences stepped together
    int pre_n = 0;                          // R109: chunked prefill -- prompt tokens per pass
    std::string trace_file, logits_file;
    std::string state_load, state_save, state_save_prompt;
    int serve_port = 0;
    int max_batch = 4;
    std::string cache_dir;
    long cache_mem_mb = 1024;
    float temp = 0.f, top_p = 0.9f;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char * what) -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", what); exit(2); }
            return argv[++i];
        };
        if (a == "--prompt") prompt = next("--prompt");
        else if (a == "--prompt-file") prompt_files.push_back(next("--prompt-file"));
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
        else if (a == "--state-load") state_load = next("--state-load");
        else if (a == "--state-save") state_save = next("--state-save");
        else if (a == "--state-save-prompt") state_save_prompt = next("--state-save-prompt");
        else if (a == "--serve") serve_port = atoi(next("--serve").c_str());
        else if (a == "--mtp") mtp_k = atoi(next("--mtp").c_str());
        else if (a == "--max-batch") max_batch = atoi(next("--max-batch").c_str());
        else if (a == "--cache-dir") cache_dir = next("--cache-dir");
        else if (a == "--cache-mem-mb") cache_mem_mb = atol(next("--cache-mem-mb").c_str());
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

    if (serve_port > 0 && pre_n <= 1) pre_n = 256;
    if (serve_port > 0 && pre_n != 2 && pre_n != 4 && pre_n != 8 && pre_n != 16 && pre_n != 32 &&
        pre_n != 64 && pre_n != 128 && pre_n != 256) {
        fprintf(stderr, "--serve needs --prefill-chunk 2/4/8/16/32/64/128/256\n");
        return 2;
    }
    if (serve_port > 0) {
        if (max_batch < 1 || max_batch > 4) { fprintf(stderr, "--max-batch supports 1..4\n"); return 2; }
        g_cache_dir = cache_dir;
        g_cache_mem_cap = (size_t)std::max<long>(1, cache_mem_mb) * 1024ull * 1024ull;
    }
    skip_gather = no_gather;          // --no-gather is a timer, not a mode: see gather()
    std::string err;
    // verbose, and the vocab: the runner tokenises
    if (!sh.open(argv[1], err, true, true)) { fprintf(stderr, "model: %s\n", err.c_str()); return 1; }
    if (!shp.open(argv[2], err, false)) { fprintf(stderr, "ngram: %s\n", err.c_str()); return 1; }
    std::vector<std::string> prompt_texts;
    for (const std::string & path : prompt_files) {
        // R136: prompts past MAX_ARG_STRLEN (>128 KiB) cannot ride argv; read the file's bytes raw.
        FILE * pf = fopen(path.c_str(), "rb");
        if (!pf) { fprintf(stderr, "prompt file %s: cannot open\n", path.c_str()); return 2; }
        std::string buf;
        char chunk[4096];
        size_t n;
        while ((n = fread(chunk, 1, sizeof chunk, pf)) > 0) buf.append(chunk, n);
        fclose(pf);
        prompt_texts.push_back(std::move(buf));
    }
    if (!prompt_texts.empty()) prompt = prompt_texts[0];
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
    if (serve_port <= 0 && (int)ids.size() > ctx) {
        fprintf(stderr, "prompt is %zu tokens, --ctx %d; increase --ctx or shorten the prompt\n",
                ids.size(), ctx);
        return 2;
    }
    printf("prompt: %zu token(s):", ids.size());
    for (int32_t id : ids) printf(" %d", id);
    printf("\n  \"%s\"\n", tok.decode(ids).c_str());
    // R135: only pay the indexer when the run can actually reach a rejecting context (pos >= 2048) and
    // is not the independent-sequence batch path (whose slots have their own pools).
    // R137: the indexer now runs in the independent-sequence batch path too (each State owns its
    // pool/ring since R135); the gathered attention loop below is per token, so a shared scratch is
    // safe on the one stream.
    g_idx_on = ctx > 2048 &&
               (serve_port > 0 || (long long)ids.size() + (long long)ntokens > 2048 ||
                !state_load.empty() || !state_save.empty() || !state_save_prompt.empty());
    {
        const char * hk = getenv("GFX906_QWEN4_HOST_KV");
        g_host_kv = hk ? atoi(hk) != 0 : ctx >= 131072;
        if (g_host_kv)
            printf("kv tier: host-pinned KV (ctx %d; indexer pools and recurrent state stay in VRAM)\n", ctx);
    }
    if (mtp_k > 0) {
        if (mtp_k != 2 && mtp_k != 4) { fprintf(stderr, "--mtp N supports N=2 or 4\n"); return 2; }
        if (temp > 0.f && serve_port == 0) {
            fprintf(stderr, "--mtp is greedy-only (temperature 0)\n"); return 2;
        }
        if (pre_n <= 1 || pre_n < mtp_k) {
            fprintf(stderr, "--mtp needs --prefill-chunk >= %d\n", mtp_k); return 2;
        }
        if (serve_port > 0 && pre_n < max_batch) {
            fprintf(stderr, "--serve --mtp needs --prefill-chunk >= --max-batch\n"); return 2;
        }
    }

    // ---- the weights
    const auto t_stage0 = std::chrono::steady_clock::now();
    B.resize(NBLK);
    for (int il = 0; il < NBLK; ++il) stage_block(B[(size_t)il], il);
    if (mtp_k > 0) {
        stage_block(Bmtp, NBLK);
        mtp_eh = stage_dt("blk.40.nextn.eh_proj.weight");
        mtp_enorm = stage_f32("blk.40.nextn.enorm.weight");
        mtp_hnorm = stage_f32("blk.40.nextn.hnorm.weight");
        mtp_hcnorm = stage_f32("blk.40.nextn.hc_head_norm.weight");
        mtp_hcdown = stage_dt("blk.40.nextn.hc_head_down.weight");
        mtp_hcup = stage_dt("blk.40.nextn.hc_head_up.weight");
        mtp_enorm_h = down(mtp_enorm, NEMBD);
        mtp_hnorm_h = down(mtp_hnorm, DIM);
        mtp_in_d = dnew((size_t)4 * 4096);
        mtp_x_d = dnew((size_t)DIM);
        mtp_aq = (int8_t *)dalloc_bytes((size_t)4 * 4096);
        mtp_ad = (__half *)dalloc_bytes(sizeof(__half) * (size_t)4 * (4096 / QK8_0));
        g_cap_qkvz = dnew((size_t)NBLK * CAP_ROWS * (size_t)D.qkvz_rows());
        g_cap_gs = dnew((size_t)NBLK * CAP_ROWS * (size_t)D.n_v_heads);
        g_cap_bs = dnew((size_t)NBLK * CAP_ROWS * (size_t)D.n_v_heads);
        g_rep_qkv = dnew((size_t)4 * (size_t)D.conv_channels());
        g_rep_o = dnew((size_t)4 * (size_t)D.inner);
        if (g_idx_on) {
            g_cap_ik = dnew((size_t)NBLK * CAP_ROWS * 128);
            g_cap_ring = dnew((size_t)NBLK * CAP_SEQ * 4 * 128);
            g_cap_pool = (__half *)dalloc_bytes(sizeof(__half) * (size_t)NBLK * CAP_SEQ * 2 * 128);
            g_rep_ik_raw = dnew((size_t)4 * 128);
        }
    }
    h_down = stage_dt("output_hc_down.weight");
    h_up = stage_dt("output_hc_up.weight");
    h_out = stage_dt("output.weight");
    h_norm = stage_f32("output_hc_norm.weight");
    g_head = dnew((size_t)h_out.rows);
    if (batch_n != 1 && batch_n != 2 && batch_n != 4 && !(batch_n == 3 && pre_n > 1)) {
        fprintf(stderr, "--batch %d: only 1, 2 or 4 (or 3 with --prefill-chunk; the batched GEMV is templated on BATCH)\n", batch_n);
        return 2;
    }
    g_nb = batch_n;
    workspace_init();
    g_idx_max_pool = ctx / 4 + 2;
    g_idx_score = dnew((size_t)std::max(1, pre_n > 1 ? pre_n : 1) * (size_t)g_idx_max_pool);
    if (g_idx_on) g_idx_topk_scratch = (int *)dalloc_bytes(qsa_topk_scratch_bytes());
    // R150: the server keeps its state pools per max-batch slot and the multi-sequence batch path
    // builds one `stb` pool a sequence after the arena budget; the global single-sequence `st` (and
    // its block-40 MTP state) would be an unused extra pool of context-sized KV.  Do not allocate
    // them when another path owns the states, so the arena budget and free VRAM match.
    const bool need_global_st = serve_port == 0 && batch_n <= 1;
    st.resize(need_global_st ? NBLK : 0);
    if (need_global_st)
        for (int il = 0; il < NBLK; ++il) state_init(st[(size_t)il], B[(size_t)il], ctx, s);
    if (mtp_k > 0) {
        st_bak.resize(NBLK);
        for (int il = 0; il < NBLK; ++il)
            if (!B[(size_t)il].attention) state_init(st_bak[(size_t)il], B[(size_t)il], ctx, s);
        mtp_state.resize(need_global_st ? NBLK + 1 : 0);
        if (need_global_st) state_init(mtp_state[(size_t)NBLK], Bmtp, ctx, s, false);
    }
    HIPCHK(hipStreamSynchronize(s));
    // R140: exact session prefix restore.  The cache is single-sequence; `--batch` keeps its own states.
    bool cache_hit = false;
    int cache_base = 0;
    std::vector<int32_t> cache_toks;
    std::vector<float> cache_x;
    if (!state_load.empty() && serve_port == 0) {
        if (batch_n != 1) { fprintf(stderr, "--state-load is not supported with --batch %d\n", batch_n); return 2; }
        cache_hit = load_state_file(state_load.c_str(), ctx, pre_n, ids, cache_toks, cache_x, s);
        if (cache_hit) {
            cache_base = (int)cache_toks.size();
            printf("state cache: reusing %d token(s) of saved prefix from %s\n", cache_base,
                   state_load.c_str());
        }
    }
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
    const int narena = NBLK + (mtp_k > 0 ? 1 : 0);
    arena_g.resize((size_t)narena); arena_u.resize((size_t)narena); arena_d.resize((size_t)narena);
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
        // R162: always keep at least 1 GB of VRAM free at all times for the desktop/compositor and
        // the small post-arena allocations (head logits, sampler, MTP capture, slices).  The old
        // 256 MB host-KV reserve left the running engine within 256 MB of a 16 GB card's limit and
        // could starve the desktop when it needed a new scanout/GPU buffer.  Batch/server state
        // pools and the pre_n slice scratch are still added below.
        size_t headroom = (size_t)1024 * 1024 * 1024;
        if (const char * e = getenv("GFX906_QWEN4_VRAM_RESERVE_MB"))
            headroom = (size_t)std::max(256, atoi(e)) * 1024 * 1024;
        if (mtp_k > 0) {
            headroom += (size_t)NEXP * (Bmtp.ex_gate.slab + Bmtp.ex_up.slab + Bmtp.ex_down.slab);
        }
        if (batch_n > 1 || serve_port > 0) {      // batch / server slot caches, reserved before the arena
            size_t st_b = 0;
            for (int il = 0; il < NBLK; ++il) st_b += state_vram_bytes(B[(size_t)il], ctx);
            const size_t bmtp_b = mtp_k > 0 ? state_vram_bytes(Bmtp, ctx, false) : 0;
            headroom += (st_b + bmtp_b) * (size_t)(batch_n > 1 ? batch_n : max_batch);
            // R154: slices_init() allocates its per-chunk scratch after the arena (g_nb = pre_n).
            // At pre_n 256 that is ~280 MB; reserve it so serve/batch cannot overcommit the arena.
            if (pre_n > 128) headroom += (size_t)192 * 1024 * 1024;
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
        // R150: fail cleanly when the requested ctx/batch/MTP state pools cannot fit beside the dense
        // weights, instead of draining the budget to zero and letting the later hipMalloc fail.
        const size_t need_spare_b = spare ? (size_t)KTOP * per_slab : 0;
        if (headroom > free_b || headroom + need_spare_b > free_b) {
            fprintf(stderr,
                    "arena: not enough VRAM for ctx %d, batch %d, max-batch %d, mtp %d: "
                    "state+headroom needs %.0f MB (+ %.0f MB spare slabs), only %.0f MB free\n",
                    ctx, batch_n, max_batch, mtp_k,
                    (double)headroom / 1e6, (double)need_spare_b / 1e6, (double)free_b / 1e6);
            return 2;
        }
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
            g_d_slot.resize((size_t)narena, nullptr);
            for (int il = 0; il < NBLK; ++il) {
                HIPCHK(hipMalloc(&g_d_slot[(size_t)il], sizeof(int) * NEXP));
                upv(arena_g[(size_t)il].slot.data(), g_d_slot[(size_t)il], sizeof(int) * NEXP);
            }
            g_device_swiglu = true;                 // the chain's swiglu is the device one by construction
            if (!g_dev_ffn_ok) printf("hybrid residency: %d resident + %d spare slabs a block\n", nres, spare);
        }
    }

    if (mtp_k > 0) {
        if (!g_dev_chain) { fprintf(stderr, "--mtp needs --device-ffn with --arena\n"); return 2; }
        auto fill_mtp = [&](Arena & A, const ExpPack & p) {
            A.slab = p.slab; A.type = p.type; A.name = p.name; A.nres = p.n;
            A.slot.resize((size_t)p.n); A.expert.resize((size_t)p.n);
            for (int i = 0; i < p.n; ++i) { A.slot[(size_t)i] = i; A.expert[(size_t)i] = i; }
            A.w = (uint8_t *)dalloc_bytes((size_t)p.n * p.slab);
            const GgufTensor * t = sh.tensor(p.name);
            upv(sh.data(*t), A.w, (size_t)p.n * p.slab);
        };
        fill_mtp(arena_g[(size_t)NBLK], Bmtp.ex_gate);
        fill_mtp(arena_u[(size_t)NBLK], Bmtp.ex_up);
        fill_mtp(arena_d[(size_t)NBLK], Bmtp.ex_down);
        if ((int)g_d_slot.size() <= NBLK) g_d_slot.resize((size_t)narena, nullptr);
        HIPCHK(hipMalloc(&g_d_slot[(size_t)NBLK], sizeof(int) * NEXP));
        std::vector<int> idmap((size_t)NEXP);
        for (int i = 0; i < NEXP; ++i) idmap[(size_t)i] = i;
        upv(idmap.data(), g_d_slot[(size_t)NBLK], sizeof(int) * NEXP);
        HIPCHK(hipStreamSynchronize(s));
    }
    g_device_mixer = g_device_ffn;                     // the mixer tails need no arena (R88)

    if (serve_port > 0) {
        if (!g_device_ffn) { fprintf(stderr, "--serve needs --device-ffn\n"); return 2; }
        g_dev_res = true;
        g_nb = pre_n;
        g_prefill = true;
        g_st = &st;
        slices_init();
        xh_b.assign((size_t)pre_n, std::vector<float>());
        if (!g_cache_dir.empty()) mkdir(g_cache_dir.c_str(), 0755);
        serve_http_cont(serve_port, tok, temp, top_p, pre_n, ctx, max_batch, s);
        return 0;
    }

    // ---- R105: `--batch N` runs N sequences through the same chain, with the dense projections issued
    // once for all N.  It is its own loop, so the single-token path below is untouched; token 0's logits
    // are the check that the two agree.
    if (g_nb > 1 || getenv("GFX906_QWEN4_BATCH_PATH")) {   // the env form runs the batch code with N = 1 (a bisect)
        // R143: `--batch N --prefill-chunk P` -- P-token chunks drawn from all N sequences together.
        // Dense projections and grouped MoE read each weight once for the chunk; each sequence keeps its
        // own State and position, and attention/recurrence walks the chunk per sequence segment.
        if (pre_n > 1) {
            if (!g_device_ffn) { fprintf(stderr, "--batch --prefill-chunk needs --device-ffn\n"); return 2; }
            if (batch_n < 1 || batch_n > 4) { fprintf(stderr, "--batch supports 1..4\n"); return 2; }
            if (pre_n != 2 && pre_n != 4 && pre_n != 8 && pre_n != 16 && pre_n != 32 &&
                pre_n != 64 && pre_n != 128 && pre_n != 256) {
                fprintf(stderr, "--prefill-chunk %d: 2, 4, 8, 16, 32, 64, 128 or 256\n", pre_n);
                return 2;
            }
            if (prompt_texts.size() > 1 && (int)prompt_texts.size() != batch_n) {
                fprintf(stderr, "--prompt-file repeated %zu times for --batch %d\n", prompt_texts.size(), batch_n);
                return 2;
            }
            std::vector<std::vector<int32_t>> ids_batch((size_t)batch_n);
            for (int sq = 0; sq < batch_n; ++sq) {
                if (prompt_texts.size() > 1) {
                    tok.encode(prompt_texts[(size_t)sq], ids_batch[(size_t)sq]);
                } else {
                    ids_batch[(size_t)sq] = ids;
                }
                if (ids_batch[(size_t)sq].empty()) { fprintf(stderr, "empty prompt for sequence %d\n", sq); return 2; }
                if ((int)ids_batch[(size_t)sq].size() > ctx) { fprintf(stderr, "prompt exceeds ctx\n"); return 2; }
            }
            g_dev_res = true;
            g_prefill = true;
            g_nb = pre_n;
            g_st = &st;
            slices_init();
            xh_b.assign((size_t)pre_n, std::vector<float>());
            stb.assign((size_t)batch_n, std::vector<State>(NBLK));
            for (int tt = 0; tt < batch_n; ++tt)
                for (int il = 0; il < NBLK; ++il)
                    state_init(stb[(size_t)tt][(size_t)il], B[(size_t)il], ctx, s);
            std::vector<std::vector<State>> mtp_b((size_t)batch_n);
            if (mtp_k > 0) {
                for (int sq = 0; sq < batch_n; ++sq) {
                    mtp_b[(size_t)sq].resize(NBLK + 1);
                    state_init(mtp_b[(size_t)sq][(size_t)NBLK], Bmtp, ctx, s, false);
                }
            }
            HIPCHK(hipStreamSynchronize(s));
            g_prefill = false;
            g_mchunk = true;
            g_num_seq = batch_n;
            for (int sq = 0; sq < batch_n; ++sq) g_mst[sq] = &stb[(size_t)sq];
            // per-sequence head output slices (the prefill chunk's shared head stays unused here)
            const int nhead_slots = std::max(batch_n, mtp_k > 0 ? mtp_k : 1);
            float * multi_head_buf = dnew((size_t)nhead_slots * (size_t)h_out.rows);
            for (int sq = 0; sq < nhead_slots; ++sq)
                bs[(size_t)sq].head = multi_head_buf + (size_t)sq * (size_t)h_out.rows;
            std::vector<int> pos_b((size_t)batch_n, 0), len_b((size_t)batch_n, 0);
            std::vector<std::vector<int64_t>> hist_b((size_t)batch_n);
            std::vector<std::vector<int32_t>> out_b((size_t)batch_n);
            std::vector<std::vector<float>> last_res((size_t)batch_n);
            std::vector<std::vector<float>> pres_b((size_t)batch_n);
            std::vector<std::vector<float>> emb((size_t)pre_n);
            for (int sq = 0; sq < batch_n; ++sq) {
                len_b[(size_t)sq] = (int)ids_batch[(size_t)sq].size();
                hist_b[(size_t)sq].reserve((size_t)len_b[(size_t)sq] + (size_t)ntokens);
            }
            const auto tb0 = std::chrono::steady_clock::now();
            double t_pre = 0.0;
            // ---- prompt prefill: fill each round with a supported total depth, balanced across the
            // still-active sequences, contiguous slots per sequence
            for (;;) {
                int total_rem = 0;
                for (int sq = 0; sq < batch_n; ++sq) total_rem += len_b[(size_t)sq] - pos_b[(size_t)sq];
                if (total_rem <= 0) break;
                // Scheduler: pick 1, 2 or 4 sequences and a power-of-two chunk p for each, so both
                // the total GEMV depth and every sequence's segment length are supported depths (the
                // GDN/attention/PLE chunk kernels and the exact PLE GEMV path all assume those shapes).
                std::vector<int> act;
                for (int sq = 0; sq < batch_n; ++sq)
                    if (pos_b[(size_t)sq] < len_b[(size_t)sq]) act.push_back(sq);
                std::sort(act.begin(), act.end(), [&](int a, int b) {
                    return (len_b[(size_t)a] - pos_b[(size_t)a]) > (len_b[(size_t)b] - pos_b[(size_t)b]);
                });
                int chosen = (int)act.size();
                if (chosen == 3) chosen = 2;          // 3 is not a power of two; pair two sequences this round
                while (chosen > 1 && (1 << (31 - __builtin_clz(chosen))) != chosen) --chosen;
                if (chosen > 4) chosen = 4;
                int minrem = INT_MAX;
                for (int z = 0; z < chosen; ++z) minrem = std::min(minrem, len_b[(size_t)act[(size_t)z]] - pos_b[(size_t)act[(size_t)z]]);
                const int cap = std::max(1, pre_n / chosen);
                int p2 = 1;
                while (p2 * 2 <= std::min(minrem, cap)) p2 *= 2;
                std::vector<int> q((size_t)batch_n, 0);
                for (int z = 0; z < chosen; ++z) q[(size_t)act[(size_t)z]] = p2;
                const int M = chosen * p2;
                if (M != 2 && M != 4 && M != 8 && M != 16 && M != 32 && M != 64 && M != 128 && M != 256 && M != 1) {
                    fprintf(stderr, "multi chunk: unsupported M=%d\n", M); return 2;
                }
                int off = 0;
                for (int sq = 0; sq < batch_n; ++sq) {
                    g_seq_off[sq] = off;
                    g_seq_n[sq] = q[(size_t)sq];
                    off += q[(size_t)sq];
                }
                g_num_seq = batch_n;
                g_nb = M;
                xh_b.assign((size_t)pre_n, std::vector<float>());
                std::vector<int> term_slot((size_t)batch_n, -1);
                for (int sq = 0; sq < batch_n; ++sq) {
                    const int k = q[(size_t)sq];
                    const int base_pos = pos_b[(size_t)sq];
                    for (int i = 0; i < k; ++i) {
                        const int slot = g_seq_off[sq] + i;
                        const int32_t tid = ids_batch[(size_t)sq][(size_t)(base_pos + i)];
                        const size_t avail = std::min<size_t>(2, hist_b[(size_t)sq].size());
                        std::vector<int64_t> tail;
                        for (size_t j = avail; j > 0; --j)
                            tail.push_back(hist_b[(size_t)sq][hist_b[(size_t)sq].size() - j]);
                        xh_b[(size_t)slot] = embed_row(tid);
                        emb[(size_t)slot] = ple_row(tid, tail);
                        hist_b[(size_t)sq].push_back(tid);
                        bs[(size_t)slot].x_valid = false;
                        g_slot_seq[slot] = sq;
                        g_slot_pos[slot] = base_pos + i;
                    }
                    if (k > 0) {
                        pos_b[(size_t)sq] += k;
                        if (pos_b[(size_t)sq] == len_b[(size_t)sq]) term_slot[(size_t)sq] = g_seq_off[sq] + k - 1;
                    }
                }
                for (int il = 0; il < NBLK; ++il) {
                    if (il == 1) {
                        for (int sq = 0; sq < batch_n; ++sq) {
                            const int k = q[(size_t)sq];
                            if (!k) continue;
                            const int so = g_seq_off[sq];
                            if (g_dev_res && k >= 2) {
                                ple_insert_chunk_dev(B[1], stb[(size_t)sq][1], bs[(size_t)so].x, emb, k, s, so);
                                for (int t = 0; t < k; ++t) bs[(size_t)(so + t)].x_valid = true;
                                g_dev_x_valid = true;
                            } else {
                                for (int i = 0; i < k; ++i) {
                                    const int slot = so + i;
                                    bind_slot(slot);
                                    if (g_dev_res) xh_b[(size_t)slot] = down(g_x, DIM);
                                    xh_b[(size_t)slot] = ple_insert(B[1], stb[(size_t)sq][1],
                                                                    xh_b[(size_t)slot], emb[(size_t)slot], s);
                                    bs[(size_t)slot].x_valid = false;
                                }
                            }
                        }
                    }
                    if (B[(size_t)il].attention) attn_block_b(B[(size_t)il], il, 0, s);
                    else                         gdn_block_b(B[(size_t)il], il, s);
                }
                if (mtp_k > 0) {
                    HIPCHK(hipStreamSynchronize(s));
                    for (int sq = 0; sq < batch_n; ++sq) {
                        const int kk = q[(size_t)sq];
                        if (!kk) continue;
                        const size_t old = pres_b[(size_t)sq].size();
                        pres_b[(size_t)sq].resize(old + (size_t)kk * (size_t)DIM);
                        HIPCHK(hipMemcpy(pres_b[(size_t)sq].data() + old, bs[(size_t)g_seq_off[sq]].x,
                                         sizeof(float) * (size_t)kk * (size_t)DIM,
                                         hipMemcpyDeviceToHost));
                    }
                }
                for (int sq = 0; sq < batch_n; ++sq) {
                    if (term_slot[(size_t)sq] >= 0) {
                        HIPCHK(hipStreamSynchronize(s));
                        last_res[(size_t)sq] = down(bs[(size_t)term_slot[(size_t)sq]].x, DIM);
                    }
                }
            }
            t_pre = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
            // ---- prompt head, one batched read for all sequences
            g_nb = batch_n;
            g_num_seq = batch_n;
            for (int sq = 0; sq < batch_n; ++sq) {
                g_seq_off[sq] = sq; g_seq_n[sq] = 1;
                g_slot_seq[sq] = sq; g_slot_pos[sq] = pos_b[(size_t)sq];
                xh_b[(size_t)sq] = last_res[(size_t)sq];
            }
            head_forward_b(s);
            std::vector<int32_t> next_tok((size_t)batch_n, -1);
            for (int sq = 0; sq < batch_n; ++sq) {
                bind_slot(sq);
                int32_t arg;
                if (temp <= 0.f) {
                    launch_argmax(g_head, g_tok_out, g_pv, g_pi, h_out.rows, s);
                    HIPCHK(hipStreamSynchronize(s));
                    HIPCHK(hipMemcpy(&arg, g_tok_out, sizeof(int), hipMemcpyDeviceToHost));
                } else {
                    arg = (int32_t)sample_host(down(g_head, (size_t)h_out.rows), temp, top_p, rng_state);
                }
                next_tok[(size_t)sq] = arg;
                if (ntokens > 0) out_b[(size_t)sq].push_back(arg);
            }
            if (mtp_k > 0) {
                for (int sq = 0; sq < batch_n; ++sq)
                    mtp_prompt_init(mtp_b[(size_t)sq], ids_batch[(size_t)sq], pres_b[(size_t)sq],
                                    pre_n, s);
                pres_b.clear();
            }
            // ---- batched decode: one token a sequence a step, all N sharing dense/head/MoE reads
            double t_dec = 0.0;
            if (mtp_k > 0) {
                const auto ts = std::chrono::steady_clock::now();
                long mtp_rounds = 0, mtp_kept = 0;
                for (int sq = 0; sq < batch_n; ++sq) {
                    int mtp_bad = 0, mtp_d = mtp_k;
                    bool mtp_quiet = false;
                    long mtp_quiet_steps = 0;
                    while ((int)out_b[(size_t)sq].size() < ntokens) {
                        const int remaining = ntokens - (int)out_b[(size_t)sq].size();
                        int D = std::min(mtp_d, remaining);
                        if (D == 3) D = 2;
                        const int base_pos = (int)hist_b[(size_t)sq].size();
                        const int32_t pending = out_b[(size_t)sq].back();
                        std::vector<float> cur_last_x = last_res[(size_t)sq];
                        if (mtp_quiet) {
                            std::vector<float> xx = embed_row(pending);
                            g_dev_x_valid = false;
                            const std::vector<float> em = ple_row(pending, hist_b[(size_t)sq]);
                            hist_b[(size_t)sq].push_back(pending);
                            for (int il = 0; il < NBLK; ++il) {
                                if (il == 1) {
                                    if (g_dev_res) xx = down(g_x, DIM);
                                    xx = ple_insert(B[1], stb[(size_t)sq][1], xx, em, s);
                                    g_dev_x_valid = false;
                                }
                                if (B[(size_t)il].attention)
                                    xx = attn_block(B[(size_t)il], stb[(size_t)sq][(size_t)il], xx,
                                                    base_pos, s, nullptr);
                                else
                                    xx = gdn_block(B[(size_t)il], stb[(size_t)sq][(size_t)il], xx,
                                                   base_pos, s);
                            }
                            if (g_dev_res) xx = down(g_x, DIM);
                            last_res[(size_t)sq] = xx;
                            head_forward(xx, s);
                            launch_argmax(g_head, g_tok_out, g_pv, g_pi, h_out.rows, s);
                            HIPCHK(hipStreamSynchronize(s));
                            int32_t a = 0;
                            HIPCHK(hipMemcpy(&a, g_tok_out, sizeof(int), hipMemcpyDeviceToHost));
                            out_b[(size_t)sq].push_back(a);
                            ++mtp_quiet_steps;
                            continue;
                        }
                        MtpDraft dr = mtp_draft(mtp_b[(size_t)sq], cur_last_x, pending, D,
                                                base_pos, s);
                        std::vector<int32_t> toks((size_t)D);
                        toks[0] = pending;
                        for (int i = 1; i < D; ++i) toks[(size_t)i] = dr.d[(size_t)(i - 1)];
                        state_copy_recurrent(st_bak, stb[(size_t)sq], s);
                        std::vector<std::vector<float>> res;
                        target_chunk_run(stb[(size_t)sq], st_bak, toks, hist_b[(size_t)sq],
                                         base_pos, pre_n, res, s);
                        std::vector<int32_t> args((size_t)D);
                        for (int j = 0; j < D; ++j) xh_b[(size_t)j] = res[(size_t)j];
                        g_nb = D;
                        head_forward_b(s);
                        for (int j = 0; j < D; ++j) {
                            bind_slot(j);
                            launch_argmax(g_head, g_tok_out, g_pv, g_pi, h_out.rows, s);
                            HIPCHK(hipStreamSynchronize(s));
                            int32_t a = 0;
                            HIPCHK(hipMemcpy(&a, g_tok_out, sizeof(int), hipMemcpyDeviceToHost));
                            args[(size_t)j] = a;
                        }
                        int kept = D;
                        for (int j = 0; j < D; ++j) {
                            if (args[(size_t)j] != dr.d[(size_t)j]) { kept = j + 1; break; }
                        }
                        std::vector<float> new_last_x;
                        mtp_finish_verify(stb[(size_t)sq], st_bak, toks, hist_b[(size_t)sq],
                                          base_pos, pre_n, kept, res, new_last_x, s);
                        if (g_idx_on && kept < D)
                            mtp_commit_draft_indexer(mtp_b[(size_t)sq], dr, base_pos, kept, s);
                        for (int i = 1; i < kept; ++i)
                            out_b[(size_t)sq].push_back(toks[(size_t)i]);
                        out_b[(size_t)sq].push_back(args[(size_t)(kept - 1)]);
                        for (int i = 0; i < kept; ++i)
                            hist_b[(size_t)sq].push_back(toks[(size_t)i]);
                        last_res[(size_t)sq] = new_last_x;
                        ++mtp_rounds; mtp_kept += kept;
                        if (kept <= 1) {
                            if (++mtp_bad >= 2) mtp_quiet = true;
                            else mtp_d = 2;
                        } else { mtp_bad = 0; mtp_d = mtp_k; }
                    }
                    if (mtp_quiet_steps) {
                        printf("mtp batch seq %d: fallback %ld token(s)\n", sq, mtp_quiet_steps);
                    }
                }
                t_dec += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
                printf("mtp: %ld round(s), average kept %.2f of %d\n", mtp_rounds,
                       mtp_rounds ? (double)mtp_kept / mtp_rounds : 0.0, mtp_k);
            } else for (int step = 1; step < ntokens; ++step) {
                const auto ts = std::chrono::steady_clock::now();
                g_nb = batch_n;
                g_num_seq = batch_n;
                for (int sq = 0; sq < batch_n; ++sq) {
                    const int32_t tid = next_tok[(size_t)sq];
                    xh_b[(size_t)sq] = embed_row(tid);
                    const size_t avail = std::min<size_t>(2, hist_b[(size_t)sq].size());
                    std::vector<int64_t> tail;
                    for (size_t j = avail; j > 0; --j)
                        tail.push_back(hist_b[(size_t)sq][hist_b[(size_t)sq].size() - j]);
                    emb[(size_t)sq] = ple_row(tid, tail);
                    hist_b[(size_t)sq].push_back(tid);
                    bs[(size_t)sq].x_valid = false;
                    g_seq_off[sq] = sq; g_seq_n[sq] = 1;
                    g_slot_seq[sq] = sq; g_slot_pos[sq] = pos_b[(size_t)sq];
                }
                for (int il = 0; il < NBLK; ++il) {
                    if (il == 1) {
                        for (int sq = 0; sq < batch_n; ++sq) {
                            bind_slot(sq);
                            if (g_dev_res) xh_b[(size_t)sq] = down(g_x, DIM);
                            xh_b[(size_t)sq] = ple_insert(B[1], stb[(size_t)sq][1], xh_b[(size_t)sq],
                                                           emb[(size_t)sq], s);
                            bs[(size_t)sq].x_valid = false;
                        }
                    }
                    if (B[(size_t)il].attention) attn_block_b(B[(size_t)il], il, 0, s);
                    else                         gdn_block_b(B[(size_t)il], il, s);
                }
                for (int sq = 0; sq < batch_n; ++sq) {
                    bind_slot(sq);
                    if (g_dev_res) xh_b[(size_t)sq] = down(g_x, DIM);
                    ++pos_b[(size_t)sq];
                }
                head_forward_b(s);
                for (int sq = 0; sq < batch_n; ++sq) {
                    bind_slot(sq);
                    int32_t arg;
                    if (temp <= 0.f) {
                        launch_argmax(g_head, g_tok_out, g_pv, g_pi, h_out.rows, s);
                        HIPCHK(hipStreamSynchronize(s));
                        HIPCHK(hipMemcpy(&arg, g_tok_out, sizeof(int), hipMemcpyDeviceToHost));
                    } else {
                        arg = (int32_t)sample_host(down(g_head, (size_t)h_out.rows), temp, top_p, rng_state);
                    }
                    next_tok[(size_t)sq] = arg;
                    out_b[(size_t)sq].push_back(arg);
                }
                t_dec += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
            }
            double total_ptok = 0;
            for (int sq = 0; sq < batch_n; ++sq) total_ptok += len_b[(size_t)sq];
            const double t_all = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
            printf("\nmulti chunk: %d sequence(s), chunk %d, prefill %.3f s = **%.0f tok/s aggregate** "
                   "(%.0f tokens), decode %.3f s = **%.1f tok/s aggregate** (%d token(s) each)\n",
                   batch_n, pre_n, t_pre, total_ptok / (t_pre + 1e-9), total_ptok, t_dec,
                   ntokens > 1 ? (double)batch_n * (ntokens - 1) / (t_dec + 1e-9) : 0.0, ntokens);
            int agree = 1;
            for (int sq = 1; sq < batch_n; ++sq) if (out_b[(size_t)sq] != out_b[0]) agree = 0;
            printf("  sequences agree: %s (wall %.3f s)\n", agree ? "yes" : "no", t_all);
            for (int sq = 0; sq < batch_n; ++sq) {
                printf("  [%d] prompt %d token(s), text: %s\n", sq, len_b[(size_t)sq],
                       tok.decode(out_b[(size_t)sq]).c_str());
            }
            (void)profile;
            return 0;
        }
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
                // R141: generated tokens must enter through the token embedding too, not only PLE.
                xh_b[(size_t)tt] = embed_row(tokid);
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
    std::vector<float> x, verify_logits, last_x;
    std::vector<int32_t> processed_ids;
    if (cache_hit) {
        hist.assign(cache_toks.begin(), cache_toks.end());
        processed_ids = cache_toks;
    }
    // A chunked prefill next run must restart on a multiple of `pre_n`, otherwise its suffix
    // GEMMs use different batch depths than a fresh full-prompt run.  Checkpoints are therefore
    // taken at the last aligned boundary at or before the requested token count; the <=pre_n-1
    // remainder is prefilled again on load (still exact, same chunk shapes as a fresh run).
    const int final_processed = (int)ids.size() + (ntokens > 0 ? ntokens : 1);
    auto aligned_target = [&](int n) {
        if (pre_n <= 1) return n;
        // The checkpoint must restart on a multiple of both the chunk size and the indexer's 4-token
        // pool boundary; otherwise the resumed suffix has different chunk shapes from a fresh run.
        const int align = pre_n < 4 ? 4 : pre_n;
        int t = (n / align) * align;
        if (t == 0) return n;
        return std::max(t, cache_base);
    };
    // R155: an MTP snapshot needs block-40's KV filled for the whole saved prefix, which only exists
    // after the prompt prefill; save at the full prompt length rather than an aligned earlier point.
    const int save_prompt_at = !state_save_prompt.empty()
        ? (mtp_k > 0 ? (int)ids.size() : aligned_target((int)ids.size())) : -1;
    const int save_final_at = !state_save.empty() ? aligned_target(final_processed) : -1;
    bool saved_prompt = false, saved_final = false;
    if (cache_hit && cache_base > 0) {
        if (!state_save_prompt.empty() && save_prompt_at == cache_base && !saved_prompt) {
            save_state_file(state_save_prompt.c_str(), ctx, pre_n, cache_toks, cache_x, s);
            saved_prompt = true;
        }
        if (!state_save.empty() && save_final_at == cache_base && !saved_final) {
            save_state_file(state_save.c_str(), ctx, pre_n, cache_toks, cache_x, s);
            saved_final = true;
        }
    }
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
    std::vector<float> mtp_prompt_res;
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
        for (int base = cache_base; base < (int)ids.size(); base += g_nb) {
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
            // A resumed suffix not aligned to the indexer's 4-token pool boundary is walked single-token
            // until it is; idx_update_prefill only pools aligned chunks and idx_update_one handles any
            // position.  (Aligned checkpoints never take this path; it is the fallback for tiny prompts.)
            if ((base & 3) != 0) n = 1;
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
                for (int t = 0; t < n; ++t) {
                    hist.push_back(ids[(size_t)base + t]);
                    processed_ids.push_back(ids[(size_t)base + t]);
                }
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
            if (mtp_k > 0) {
                HIPCHK(hipStreamSynchronize(s));
                const size_t old = mtp_prompt_res.size();
                mtp_prompt_res.resize(old + (size_t)n * (size_t)DIM);
                HIPCHK(hipMemcpy(mtp_prompt_res.data() + old, bs[0].x,
                                 sizeof(float) * (size_t)n * (size_t)DIM,
                                 hipMemcpyDeviceToHost));
            }
            if (phase_t) { HIPCHK(hipStreamSynchronize(s)); ph_run += std::chrono::duration<double>(now_s() - p1).count(); }
            if (pre_n > 1 && mtp_k == 0 && (save_prompt_at >= 0 || save_final_at >= 0)) {
                const int done = (int)processed_ids.size();
                if (save_prompt_at == done && !saved_prompt) {
                    std::vector<float> lx = down(g_x, DIM);
                    save_state_file(state_save_prompt.c_str(), ctx, pre_n, processed_ids, lx, s);
                    saved_prompt = true;
                }
                if (save_final_at == done && !saved_final) {
                    std::vector<float> lx = down(g_x, DIM);
                    save_state_file(state_save.c_str(), ctx, pre_n, processed_ids, lx, s);
                    saved_final = true;
                }
            }
        }
        if (phase_t) fprintf(stderr, "PHASE prep=%.1fms total=%.1fms ple1=%.1fms\n", ph_prep*1e3, ph_run*1e3, ph_ple1*1e3);
        g_prefill = false;
        t_prefill = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        const bool cache_exact = cache_hit && cache_base == (int)ids.size();
        if (cache_exact) {
            bind_slot(0);
            x = cache_x;
        } else {
            bind_slot((size_t)(last_n - 1));                 // the last *processed* slot of the last chunk
            x = down(g_x, DIM);                              // the last prompt token's residual
        }
        last_x = x;
        if (mtp_k == 0 && !state_save_prompt.empty() && !saved_prompt &&
            save_prompt_at == (int)processed_ids.size()) {
            save_state_file(state_save_prompt.c_str(), ctx, pre_n, processed_ids, last_x, s);
            saved_prompt = true;
        }
        if (mtp_k == 0 && !state_save.empty() && !saved_final &&
            save_final_at == (int)processed_ids.size()) {
            save_state_file(state_save.c_str(), ctx, pre_n, processed_ids, last_x, s);
            saved_final = true;
        }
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
    } else {
        idx0 = cache_base;
        if (cache_hit && cache_base == (int)ids.size()) {
            x = cache_x;
            last_x = x;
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
            if (!state_save_prompt.empty() && !saved_prompt) {
                save_state_file(state_save_prompt.c_str(), ctx, pre_n, processed_ids, last_x, s);
                saved_prompt = true;
            }
        }
    }
    if (mtp_k > 0) {
        const auto tmi = std::chrono::steady_clock::now();
        const bool mtp_restored = cache_hit && cache_base == (int)ids.size() &&
                                  g_mtp_state_tokens == cache_base;
        if (!mtp_restored) {
            if (cache_hit && cache_base > 0)
                mtp_prompt_init_suffix(mtp_state, ids, mtp_prompt_res, cache_base, pre_n, cache_x, s);
            else
                mtp_prompt_init(mtp_state, processed_ids, mtp_prompt_res, pre_n, s);
        }
        g_mtp_state_tokens = (int)processed_ids.size();
        t_prefill += std::chrono::duration<double>(std::chrono::steady_clock::now() - tmi).count();
        if (!state_save_prompt.empty() && !saved_prompt &&
            save_prompt_at == (int)processed_ids.size()) {
            save_state_file(state_save_prompt.c_str(), ctx, pre_n, processed_ids, last_x, s);
            saved_prompt = true;
        }
        float * hb = dnew((size_t)mtp_k * (size_t)h_out.rows);
        for (int t = 0; t < mtp_k; ++t) bs[(size_t)t].head = hb + (size_t)t * (size_t)h_out.rows;
    }
    g_ple_ring_ready = false;
    for (int idx = idx0;; ++idx) {
        g_nb = 1;
        const bool from_prompt = idx < (int)ids.size();
        if (!from_prompt && next_token < 0) break;
        if (!from_prompt && mtp_k > 0) {
            // R146 greedy speculative decode: draft with block 40, verify the chunk on the trunk,
            // roll the trunk State back to the accepted prefix on a mismatch.
            const auto ts = std::chrono::steady_clock::now();
            int32_t pending_next = next_token;
            std::vector<float> cur_last_x = last_x;
            long mtp_rounds = 0, mtp_kept = 0, mtp_quiet_steps = 0;
            int mtp_bad = 0, mtp_d = mtp_k;
            bool mtp_quiet = false;
            double t_dr = 0, t_bk = 0, t_vf = 0, t_hd = 0, t_rr = 0;
            while ((int)out_ids.size() < ntokens) {
                const int remaining = ntokens - (int)out_ids.size();
                if (remaining <= 1) {
                    out_ids.push_back(pending_next);
                    ++produced;
                    break;
                }
                int D = std::min(mtp_d, remaining);
                if (D == 3) D = 2;
                const int base_pos = (int)processed_ids.size();
                HIPCHK(hipStreamSynchronize(s));
                if (mtp_quiet) {
                    // Speculation stays off for the rest of this run; block-40 state is no longer read.
                    std::vector<float> xx = embed_row(pending_next);
                    g_dev_x_valid = false;
                    const std::vector<float> em = ple_row(pending_next, hist);
                    hist.push_back(pending_next);
                    for (int il = 0; il < NBLK; ++il) {
                        if (il == 1) {
                            if (g_dev_res) xx = down(g_x, DIM);
                            xx = ple_insert(B[1], st[1], xx, em, s);
                            g_dev_x_valid = false;
                        }
                        if (B[(size_t)il].attention)
                            xx = attn_block(B[(size_t)il], st[(size_t)il], xx, base_pos, s, nullptr);
                        else
                            xx = gdn_block(B[(size_t)il], st[(size_t)il], xx, base_pos, s);
                    }
                    if (g_dev_res) xx = down(g_x, DIM);
                    cur_last_x = xx;
                    processed_ids.push_back(pending_next);
                    out_ids.push_back(pending_next);
                    ++produced;
                    ++mtp_quiet_steps;
                    head_forward(xx, s);
                    launch_argmax(g_head, g_tok_out, g_pv, g_pi, h_out.rows, s);
                    HIPCHK(hipStreamSynchronize(s));
                    int32_t a = 0;
                    HIPCHK(hipMemcpy(&a, g_tok_out, sizeof(int), hipMemcpyDeviceToHost));
                    pending_next = a;
                    continue;
                }
                auto q0 = std::chrono::steady_clock::now();
                MtpDraft dr = mtp_draft(mtp_state, cur_last_x, pending_next, D, base_pos, s);
                const std::vector<int32_t> & drafts = dr.d;
                auto q1 = std::chrono::steady_clock::now(); t_dr += std::chrono::duration<double>(q1-q0).count();
                std::vector<int32_t> toks((size_t)D);
                toks[0] = pending_next;
                for (int i = 1; i < D; ++i) toks[(size_t)i] = drafts[(size_t)(i - 1)];
                state_copy_recurrent(st_bak, st, s);
                auto q2 = std::chrono::steady_clock::now(); t_bk += std::chrono::duration<double>(q2-q1).count();
                std::vector<std::vector<float>> res;
                target_chunk_run(st, st_bak, toks, hist, base_pos, pre_n, res, s);
                auto q3 = std::chrono::steady_clock::now(); t_vf += std::chrono::duration<double>(q3-q2).count();
                std::vector<int32_t> args((size_t)D);
                for (int j = 0; j < D; ++j) xh_b[(size_t)j] = res[(size_t)j];
                g_nb = D;
                head_forward_b(s);
                for (int j = 0; j < D; ++j) {
                    bind_slot(j);
                    launch_argmax(g_head, g_tok_out, g_pv, g_pi, h_out.rows, s);
                    HIPCHK(hipStreamSynchronize(s));
                    int32_t a = 0;
                    HIPCHK(hipMemcpy(&a, g_tok_out, sizeof(int), hipMemcpyDeviceToHost));
                    args[(size_t)j] = a;
                }
                auto q4 = std::chrono::steady_clock::now(); t_hd += std::chrono::duration<double>(q4-q3).count();
                int kept = D;
                for (int j = 0; j < D; ++j) {
                    if (args[(size_t)j] != drafts[(size_t)j]) { kept = j + 1; break; }
                }
                std::vector<float> new_last_x;
                mtp_finish_verify(st, st_bak, toks, hist, base_pos, pre_n, kept, res,
                                  new_last_x, s);
                if (g_idx_on && kept < D)
                    mtp_commit_draft_indexer(mtp_state, dr, base_pos, kept, s);
                // R147: the MTP KV cells for the accepted prefix are already the ones the draft wrote
                // at those positions; cells past `kept` are stale but the next round overwrites them
                // before they are read (attention at position p only reads cells <= p), so neither a
                // context-sized backup nor a replay is needed.
                auto q5 = std::chrono::steady_clock::now(); t_rr += std::chrono::duration<double>(q5-q4).count();
                const int last_idx = kept - 1;
                cur_last_x = new_last_x;
                for (int i = 0; i < kept; ++i) {
                    const int32_t tk = toks[(size_t)i];
                    hist.push_back(tk);
                    processed_ids.push_back(tk);
                    if ((int)out_ids.size() < ntokens) {
                        out_ids.push_back(tk);
                        ++produced;
                    }
                }
                if (mtp_quiet_steps == 0) g_mtp_state_tokens = (int)processed_ids.size();
                pending_next = args[(size_t)last_idx];
                ++mtp_rounds; mtp_kept += kept;
                if (kept <= 1) {
                    if (++mtp_bad >= 2) mtp_quiet = true;
                    else mtp_d = 2;
                } else { mtp_bad = 0; mtp_d = mtp_k; }
            }
            printf("mtp: %ld round(s), average kept %.2f of %d; draft %.0f bk %.0f verify %.0f head %.0f rerun %.0f ms",
                   mtp_rounds, mtp_rounds ? (double)mtp_kept / mtp_rounds : 0.0, mtp_k,
                   t_dr*1e3, t_bk*1e3, t_vf*1e3, t_hd*1e3, t_rr*1e3);
            if (mtp_quiet_steps) printf("; fallback step(s) %ld", mtp_quiet_steps);
            printf("\n");
            last_x = cur_last_x;
            if (!state_save_prompt.empty() && !saved_prompt &&
                save_prompt_at == (int)processed_ids.size()) {
                save_state_file(state_save_prompt.c_str(), ctx, pre_n, processed_ids, cur_last_x, s);
                saved_prompt = true;
            }
            if (!state_save.empty() && !saved_final) {
                save_state_file(state_save.c_str(), ctx, pre_n, processed_ids, cur_last_x, s);
                saved_final = true;
            }
            t_decode += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
            next_token = -1;
            break;
        }
        const int32_t tokid = from_prompt ? ids[(size_t)idx] : next_token;
        // R141: generated tokens must be embedded just like prompt tokens; carrying the previous
        // token's residual meant only PLE changed during decode.
        x = embed_row(tokid);
        g_dev_x_valid = false;           // a new token starts from its own embedding, not g_x (R95)
        const std::vector<float> emb = ple_row(tokid, hist);      // 2176 B off the SSD, once a token
        if (g_dev_res && mtp_k == 0 && state_save.empty() && state_save_prompt.empty() && !trace)
            upv(emb.data(), g_ple_emb, sizeof(float) * (size_t)NEMBD);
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
                const bool dev_ple = g_dev_res && mtp_k == 0 && state_save.empty() &&
                                     state_save_prompt.empty() && !trace;
                if (dev_ple) {
                    ple_insert_dev1(B[1], st[1], g_x, g_ple_emb, s);
                    g_dev_x_valid = true;
                } else {
                    g_ple_ring_ready = false;
                    if (g_dev_res) x = down(g_x, DIM);      // ple_insert reads it on the host
                    x = ple_insert(B[1], st[1], x, emb, s);
                    g_dev_x_valid = false;  // ple_insert returns a *host* vector; block 1 must upload it
                }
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
        const bool dev_head = g_dev_res && mtp_k == 0 && state_save.empty() &&
                              state_save_prompt.empty() && !trace;
        if (dev_head) {
            head_forward_dev(s);
        } else {
            if (g_dev_res) x = down(g_x, DIM);              // host paths read the head input on the host
            last_x = x;
            processed_ids.push_back(tokid);
            const int done = (int)processed_ids.size();
            if (!state_save_prompt.empty() && !saved_prompt && from_prompt &&
                idx == (int)ids.size() - 1 && save_prompt_at == done) {
                save_state_file(state_save_prompt.c_str(), ctx, pre_n, processed_ids, last_x, s);
                saved_prompt = true;
            }
            if (!state_save.empty() && !saved_final && save_final_at == done) {
                save_state_file(state_save.c_str(), ctx, pre_n, processed_ids, last_x, s);
                saved_final = true;
            }
            head_forward(x, s);
        }
        if (dev_head) processed_ids.push_back(tokid);
        if (!verify.empty() && from_prompt && idx == (int)ids.size() - 1) {
            HIPCHK(hipStreamSynchronize(s));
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
            HIPCHK(hipStreamSynchronize(s));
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
        // R161: the token's wall time includes the final sync (argmax/sample), which now is the only
        // host wait on the device-only head path.
        ph_end(4);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_step).count();
        if (from_prompt) t_prefill += dt; else t_decode += dt;
        if (profile) { if (!from_prompt) per_token.push_back(dt); ph_report(); }
        if (!from_prompt) {
            // R141: the token being scored is the generated token to emit; `arg` is the *next* one.
            out_ids.push_back((int32_t)tokid);
            ++produced;
            if (produced >= ntokens) break;
        }
        next_token = (int32_t)arg;
    }
    if (!state_save.empty() && !saved_final) {
        if (processed_ids.empty() || last_x.size() != (size_t)DIM ||
            save_final_at != (int)processed_ids.size()) {
            fprintf(stderr, "state cache: internal error, no checkpoint at %d (processed %zu)\n",
                    save_final_at, processed_ids.size());
            return 2;
        }
        save_state_file(state_save.c_str(), ctx, pre_n, processed_ids, last_x, s);
        saved_final = true;
    }
    if (!state_save.empty())
        printf("state cache: saved %d token(s) to %s\n", save_final_at, state_save.c_str());
    if (!state_save_prompt.empty() && !saved_prompt) {
        if (last_x.size() == (size_t)DIM && save_prompt_at == (int)processed_ids.size()) {
            save_state_file(state_save_prompt.c_str(), ctx, pre_n, processed_ids, last_x, s);
            saved_prompt = true;
        }
    }
    const double rate = produced > 0 ? produced / t_decode : 0.0;
    printf("\n%d token(s) in %.3f s of decode: **%.1f tok/s** (greedy, ctx %d)\n",
           produced, t_decode, rate, ctx);
    printf("  prefill %zu token(s) took %.3f s (%.0f tok/s), %s\n", ids.size(), t_prefill,
           ids.size() / (t_prefill + 1e-9),
          temp > 0 ? "sampled on the host (temperature/top-p)" : "greedy");
    if (profile && per_token.size() > 2) {
        std::vector<double> v = per_token;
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
    if (getenv("GFX906_QWEN4_HYBRID_STATS"))
        printf("hybrid: %ld slot passes, %ld resident/cached hits, %ld gathers (%.2f misses/block-token)\n",
               g_hy_slots, g_hy_hit, g_hy_miss,
               g_hy_slots ? (double)g_hy_miss / (double)(g_hy_slots * NBLK) : 0.0);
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
