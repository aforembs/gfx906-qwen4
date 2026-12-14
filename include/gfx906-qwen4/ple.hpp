// PLE: the per-layer n-gram embedding table -- Qwen4's "engram", and the last phase of a token that had
// no kernel.
//
// One layer of the 40 uses it (`ple.layers` [1]), it is one tensor of **21.76 GB at Q8_0** in the
// current reference file (11.52 GB as IQ4_NL in the previous one, R73), and a token reads **16 rows of
// 128 values = 2176 B (Q8_0) or 1152 B (IQ4_NL) in 16 independent random accesses**.  That number is
// the whole design problem: 2.2 kB is nothing, and 16 random reads into 22 GB is everything, because it
// is latency rather than bandwidth and because the table cannot live in 16 GB of VRAM beside the model.
//
// The kernels below decode IQ4_NL (R56's measurement); the Q8_0 arm the current table needs is not
// written yet -- rung 1 of r26 is the check it fails (R73).
//
// The reference is `llm_graph_input_qwen4exp_ple::set_input` (the hash) and
// `llama_model_qwen4exp::graph::build_ple` (what the layer does with the rows), both in
// src/models/qwen4exp.cpp:
//
//   for n = 2..ngram, and g = 0..heads_per_ngram-1:
//       mixed = ctx[0]*mult[0] ^ (ctx[1]*mult[1]) ^ ...            (uint64, n terms)
//       idx[(n-2)*per_gram + g] = mixed % vocab[h] + offset[h]      h = (n-2)*per_gram + g
//
//   where ctx[0] is this token, ctx[1..] the preceding ones oldest-first, any of which reads as EOS
//   (and *everything* older is cut to EOS) if it is missing or is EOS itself.
//
//   emb   = 16 gathered rows of 128       -> 2048 values
//   key   = ple_key   (8192 x 2048) @ emb          8192 = hc * n_embd
//   value = ple_value (2048 x 2048) @ emb
//   s     = per-stream dot(key_norm, query_norm(hidden)) / sqrt(2048)     [hc]
//   gate  = sigmoid(sign(s) * sqrt(|s|))                                  [hc]
//   out   = hidden + value (*) gate + silu(conv1d(norm(gated), k=4, dil=3))
//
// This file is the gather and the hash -- the part with no analogue in the rest of the engine.  The two
// projections are the dense GEMV's job (`launch_gemv_soa_any`), and they are 33.5 MB (ple_key, BF16) plus
// 8.4 MB (ple_value) read once per token on one layer, i.e. ~60-75 us at the measured rates.
#pragma once

#include "gfx906-qwen4/gguf.hpp"
#include "gfx906-qwen4/q8.hpp"

namespace gfx906_qwen4 {

struct ple_shape {
    int n_heads;        // 16   (ngram_size - 1) * heads_per_ngram
    int head_dim;       // 128  embedding_length_per_layer_input
    int ngram;          // 3
    int per_gram;       // 8    heads_per_ngram
    int conv_k;         // 4
    int dilation;       // = ngram
    int hc;             // 4    hyper-connection streams
    int n_embd;         // 2048
    int eos;            // 248044
    int hc_dim() const { return hc * n_embd; }        // 8192
    int emb_len() const { return n_heads * head_dim; } // 2048: the gathered row
    uint64_t mult[3];
    int64_t head_offset[16];
    int64_t head_vocab[16];
};

// Qwen4-35B-A3B's own keys (`qwen4exp.ple.*`), and the table's shape:
// `per_layer_token_embd.weight`, IQ4_NL, [128, 160003584] = 11.52 GB = 4 x 18 B per row.
inline constexpr ple_shape PLE_QWEN4{
    16, 128, 3, 8, 4, 3, 4, 2048, 248044,
    {23703573157769ull, 20109073645365ull, 8052911324071ull},
    {0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
     80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747},
    {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
     10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339},
};

// ---------------------------------------------------------------- the hash

// `prev` is oldest-first: prev[t*n_prev + 0] is the token 2 positions back, +1 is 1 position back, for
// ngram 3.  A missing predecessor is negative.  Mirrors the reference loop, including the rule that an
// EOS anywhere in the window cuts everything older than it -- and that the token's *own* EOS does not cut
// its own context.
__host__ __device__ inline void ple_index_ref(int64_t tok, const int64_t * prev, int * idx,
                                              const ple_shape & P) {
    const int n_prev = P.ngram - 1;
    int64_t ctx[4];
    ctx[0] = tok;
    bool cut = false;
    for (int s = 1; s < P.ngram; ++s) {
        const int64_t t = cut ? -1 : prev[n_prev - s];
        cut = cut || t < 0 || t == P.eos;
        ctx[s] = cut ? P.eos : t;
    }
    for (int n = 2; n <= P.ngram; ++n) {
        uint64_t mixed = (uint64_t)ctx[0] * P.mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * P.mult[j];
        const int base = (n - 2) * P.per_gram;
        for (int g = 0; g < P.per_gram; ++g) {
            const int h = base + g;
            idx[h] = (int)(mixed % (uint64_t)P.head_vocab[h] + (uint64_t)P.head_offset[h]);
        }
    }
}

// ---------------------------------------------------------------- the gather

// One wave per (head, token): 64 lanes cover the head's 128 values two at a time.  IQ4_NL stores a
// 32-value block as 2 bytes of fp16 scale and 16 bytes of nibbles, with value j (j < 16) taking the low
// nibble of byte j and value j+16 the high nibble -- so a lane's two consecutive values are a low/low
// pair below 16 and a high/high pair above it, never one of each, and the byte indices are adjacent.
__global__ void k_ple_gather(const uint8_t * __restrict__ table, const int * __restrict__ idx,
                             float * __restrict__ emb, int n_tokens, int head_dim,
                             const signed char * __restrict__ ks) {
    const int lane = (int)(threadIdx.x % 64);
    const int head = (int)(blockIdx.x);
    const int t = (int)(blockIdx.y);
    if (t >= n_tokens) return;
    const int row_bytes = (head_dim / 32) * 18;
    const uint8_t * row = table + (size_t)idx[(size_t)t * 16 + head] * (size_t)row_bytes;
    const int v0 = lane * 2;                          // 0, 2, ..., 126
    const int blk = v0 / 32;
    const int within = v0 % 32;                       // even, 0..30
    const uint8_t * q = row + blk * 18 + 2;           // the nibbles
    const float sc = __half2float(*reinterpret_cast<const __half *>(row + blk * 18));
    int a, b;
    if (within < 16) {
        a = (int)(q[within] & 0xF);
        b = (int)(q[within + 1] & 0xF);
    } else {
        a = (int)(q[within - 16] >> 4);
        b = (int)(q[within - 15] >> 4);
    }
    float * out = emb + ((size_t)t * 16 + head) * head_dim + v0;
    out[0] = sc * (float)ks[a];
    out[1] = sc * (float)ks[b];
}

// A readable version, for the reference: one row of 128 values from four 18-byte IQ4_NL blocks.
// `ks` is the 16-entry table (gfx906_qwen4::kvalues_iq4nl_h).
inline void ple_row_ref(const uint8_t * table, int64_t row, float * out, int head_dim,
                        const signed char * ks) {
    const uint8_t * p = table + (size_t)row * (size_t)(head_dim / 32 * 18);
    for (int b = 0; b < head_dim / 32; ++b) {
        const __half d = *reinterpret_cast<const __half *>(p + b * 18);
        const float sc = __half2float(d);
        const uint8_t * q = p + b * 18 + 2;
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j] = sc * (float)ks[q[j] & 0xF];
            out[b * 32 + j + 16] = sc * (float)ks[q[j] >> 4];
        }
    }
}

// The same gather over a **Q8_0** table (R73): the current reference file ships the n-gram table at
// Q8_0, so a row of `head_dim` values is `head_dim / 32` blocks of 34 B (fp16 scale, then 32 int8),
// 136 B per 128-value row instead of IQ4_NL's 72 B.  Same wave shape as `k_ple_gather`: one wave per
// (head, token), two adjacent values a lane, both inside one 32-value block because `v0` is even.
__global__ void k_ple_gather_q8(const uint8_t * __restrict__ table, const int * __restrict__ idx,
                                float * __restrict__ emb, int n_tokens, int head_dim) {
    const int lane = (int)(threadIdx.x % 64);
    const int head = (int)(blockIdx.x);
    const int t = (int)(blockIdx.y);
    if (t >= n_tokens) return;
    const int row_bytes = (head_dim / 32) * 34;
    const uint8_t * row = table + (size_t)idx[(size_t)t * 16 + head] * (size_t)row_bytes;
    const int v0 = lane * 2;
    const uint8_t * p = row + (v0 / 32) * 34;
    const float sc = __half2float(*reinterpret_cast<const __half *>(p));
    const int8_t * q = reinterpret_cast<const int8_t *>(p + 2) + (v0 % 32);
    float * out = emb + ((size_t)t * 16 + head) * head_dim + v0;
    out[0] = sc * (float)q[0];
    out[1] = sc * (float)q[1];
}

inline void ple_row_ref_q8(const uint8_t * table, int64_t row, float * out, int head_dim) {
    const uint8_t * p = table + (size_t)row * (size_t)(head_dim / 32 * 34);
    for (int b = 0; b < head_dim / 32; ++b) {
        const float sc = __half2float(*reinterpret_cast<const __half *>(p + b * 34));
        const int8_t * q = reinterpret_cast<const int8_t *>(p + b * 34 + 2);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = sc * (float)q[j];
    }
}

// The index kernel: **one lane per (token, head)**, because gfx906 has no 64-bit divide and each
// `mixed % vocab` is a software routine of ~50-100 instructions.  One thread doing all 16 of a token's
// heads measured 12.1 us for a single token (nothing to hide the latency behind); 16 lanes doing one
// each is 1.1 us.  The n-gram window is re-derived per lane rather than shared, which is two extra
// 64-bit multiplies and cheaper than any of the alternatives.
__global__ void k_ple_index(const int64_t * __restrict__ toks, const int64_t * __restrict__ prev,
                            int * __restrict__ idx, int n_tokens, ple_shape P) {
    const int per_block = 64 / P.n_heads;        // 4 tokens per wave at 16 heads
    const int t = (int)blockIdx.x * per_block + (int)threadIdx.x / P.n_heads;
    const int head = (int)(threadIdx.x % P.n_heads);
    // `ple_shape` arrives by value, i.e. in constant memory, and 16 lanes indexing 16 different
    // `head_vocab` entries is a divergent constant read -- serialised, and 6.5 us for one token before
    // this staging.  One LDS copy and the divergence is paid once.
    __shared__ int64_t sv[16], so16[16];
    if (threadIdx.x < 16) {
        sv[threadIdx.x] = P.head_vocab[threadIdx.x];
        so16[threadIdx.x] = P.head_offset[threadIdx.x];
    }
    __syncthreads();
    if (t >= n_tokens) return;

    const int n_prev = P.ngram - 1;
    const int64_t * pv = prev + (size_t)t * n_prev;
    int64_t ctx[4];
    ctx[0] = toks[t];
    bool cut = false;
    for (int s = 1; s < P.ngram; ++s) {
        const int64_t v = cut ? -1 : pv[n_prev - s];
        cut = cut || v < 0 || v == P.eos;
        ctx[s] = cut ? P.eos : v;
    }
    const int n = head / P.per_gram + 2;         // heads 0..7 are the 2-gram, 8..15 the 3-gram
    uint64_t mixed = (uint64_t)ctx[0] * P.mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * P.mult[j];
    idx[(size_t)t * P.n_heads + head] = (int)(mixed % (uint64_t)sv[head] + (uint64_t)so16[head]);
}

inline void launch_ple_index(const int64_t * toks, const int64_t * prev, int * idx, int n_tokens,
                             hipStream_t s, const ple_shape & P = PLE_QWEN4) {
    const int per_block = 64 / P.n_heads;
    k_ple_index<<<(n_tokens + per_block - 1) / per_block, 64, 0, s>>>(toks, prev, idx, n_tokens, P);
}

// `ks` is the IQ4_NL table in device memory (16 signed bytes); the caller owns it, because the same
// table is what every IQ4_NL kernel in this repo reads.
inline void launch_ple_gather(const void * table, const int * idx, float * emb, int n_tokens,
                              const signed char * ks, hipStream_t s, const ple_shape & P = PLE_QWEN4) {
    dim3 grid(P.n_heads, n_tokens);
    k_ple_gather<<<grid, 64, 0, s>>>((const uint8_t *)table, idx, emb, n_tokens, P.head_dim, ks);
}

inline void launch_ple_gather_q8(const void * table, const int * idx, float * emb, int n_tokens,
                                 hipStream_t s, const ple_shape & P = PLE_QWEN4) {
    dim3 grid(P.n_heads, n_tokens);
    k_ple_gather_q8<<<grid, 64, 0, s>>>((const uint8_t *)table, idx, emb, n_tokens, P.head_dim);
}

// The row stride a table of `type` has, for staging and for `ple_row_ref*` (R73: the reference file's
// table is Q8_0, the previous one's IQ4_NL -- both are 4 blocks of a 128-value row).
inline int ple_row_bytes(uint32_t type, int head_dim) {
    if (type == GGML_TYPE_Q8_0) return (head_dim / 32) * 34;
    return (head_dim / 32) * 18;
}

inline bool ple_gather_type_ok(uint32_t type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL;
}

inline void launch_ple_gather_typed(uint32_t type, const void * table, const int * idx, float * emb,
                                   int n_tokens, const signed char * ks, hipStream_t s,
                                   const ple_shape & P = PLE_QWEN4) {
    if (type == GGML_TYPE_Q8_0) launch_ple_gather_q8(table, idx, emb, n_tokens, s, P);
    else launch_ple_gather(table, idx, emb, n_tokens, ks, s, P);
}

inline void ple_row_ref_typed(uint32_t type, const uint8_t * table, int64_t row, float * out,
                              int head_dim, const signed char * ks) {
    if (type == GGML_TYPE_Q8_0) ple_row_ref_q8(table, row, out, head_dim);
    else ple_row_ref(table, row, out, head_dim, ks);
}

} // namespace gfx906_qwen4
