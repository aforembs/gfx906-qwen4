// The attention layer's two elementwise kernels: the per-head RMSNorm and the partial rotary
// embedding.  Everything else in a Qwen4 full-attention layer is already a kernel elsewhere (the
// GEMVs, the KV write, the gathered attention, the router, the experts).
//
// The model's geometry (`qwen4exp.*` in the file):
//
//   attention.head_count        16        q heads of 256
//   attention.head_count_kv      2        k/v heads of 256
//   attention.key_length       256        the norm is over 256, per head, gamma broadcast over heads
//   attention.layer_norm_rms_epsilon 1e-06
//   rope.dimension_count        64        **partial**: 64 of each head's 256 values rotate
//   rope.dimension_sections     [11,11,10,0]
//   rope.freq_base              1e7
//
// and llama.cpp's rope for `qwen4exp` is `LLAMA_ROPE_TYPE_IMROPE` in NEOX order (src/llama-model.cpp
// 3987), so a pair is (i, i + n_dims/2) and theta_j = pos * freq_base^(-2j/n_dims), accumulated
// iteratively in float the way ggml's `ggml_rope_cache_init` does it.
//
// **The four sections do not enter the arithmetic for text** (R61): IMROPE picks one of the four
// position components per rotary pair (`sector % 3`, see ggml_mrope_cache_init), and for text every
// token's four positions are the same number, so whichever component a pair selects it evaluates to
// pos * theta_scale^j.  The sections matter for images, where the grid position differs per axis.
// That is why this kernel takes a single `pos`: it is exact for the text path, and a vision tower
// would have to extend it (PLAN 3.1 puts vision out of scope for v1).
#pragma once

#include "gfx906-qwen4/q8.hpp"
// Include *after* kernels/q8_gemv.hip: the device half uses WAVE and wave_sum.

namespace gfx906_qwen4 {

// out[(t*H + h)*D + i] = x[(t*H + h)*D + i] / sqrt(mean(x^2) + eps) * w[i]
__global__ void k_head_rmsnorm(const float * __restrict__ x, const float * __restrict__ w,
                               float * __restrict__ out, int n_heads, int D, float eps) {
    const int h = (int)blockIdx.x % n_heads;
    const int t = (int)blockIdx.x / n_heads;
    const int lane = (int)threadIdx.x % WAVE;
    const float * src = x + ((size_t)t * n_heads + h) * D;
    float s = 0.f;
    for (int i = lane; i < D; i += WAVE) s += src[i] * src[i];
    s = wave_sum(s, lane);                 // every lane holds the total
    const float inv = rsqrtf(s / (float)D + eps);
    float * dst = out + ((size_t)t * n_heads + h) * D;
    for (int i = lane; i < D; i += WAVE) dst[i] = src[i] * inv * w[i];
}

// in-place partial NEOX rotation of the first `n_dims` values of every head, per token:
//   for j < n_dims/2:  (v[j], v[j+n_dims/2]) *= [[c, -s], [s, c]],  theta = pos * theta_scale^j
//   theta_scale = freq_base^(-2/n_dims), and the values past n_dims are left alone.
__global__ void k_rope_neox(float * __restrict__ x, int n_heads, int D, int n_dims, int ntokens,
                            int pos0, float freq_base, int pos_step) {
    const int t = (int)blockIdx.x / n_heads;
    if (t >= ntokens) return;
    const int h = (int)blockIdx.x % n_heads;
    const int j = (int)threadIdx.x;
    const int half = n_dims / 2;
    if (j >= half) return;                 // no cross-lane exchange below, so an early exit is safe
    const float theta_scale = powf(freq_base, -2.0f / (float)n_dims);
    // ggml accumulates theta in float, pair after pair; so does this (it is what the dump compares)
    float theta = (float)(pos0 + pos_step * t);
    for (int i = 0; i < j; ++i) theta *= theta_scale;
    const float c = cosf(theta), s = sinf(theta);
    float * row = x + ((size_t)t * n_heads + h) * D;
    const float x0 = row[j], x1 = row[j + half];
    row[j] = x0 * c - x1 * s;
    row[j + half] = x0 * s + x1 * c;
}

// ---------------------------------------------------------------- the KV cell's rotation (R75)
//
// The cell is 8 bits, so what it costs is decided by *where* the values sit when they are quantised.
// Rotating K and V by the 64-value orthonormal Walsh-Hadamard at `ggml_gen_hadamard`
// (`src/llama-kv-cache.cpp:23`) leaves every dot invariant -- q is rotated the same way, and the
// attention output is rotated back, since H = H^-1 -- while making the 8-bit rounding noise 2.3x
// smaller: 1.57e-02 -> 6.79e-03 as `over eps` on block 3's `attn_pregate-3`, same 1088 B/cell
// (MEASUREMENTS R75, tools/kv_cell_probe.py).  The block is 64 because that is what measured best:
// llama.cpp's own n_rot_k = 256 scores *worse* here (1.04e-02), and its source has the same TODO for K
// that it already resolved for V.
//
// K and V are 2 heads x 256 = four 64-blocks each; q is 16 heads x 256 = 64 blocks.
//
// One wave per block, one lane per value, and the butterfly *is* the shuffle: six `__shfl_xor` stages
// and nothing else.  The obvious transcription -- one thread per 64-value block with a `float t[64]`
// and three nested loops over it -- spills those 64 floats to scratch and measures 16 us a launch
// against this one's 2.4, i.e. 4x the whole token's launch budget for the same arithmetic (R76).
__global__ void k_hadamard64(float * __restrict__ x) {
    const int lane = threadIdx.x;                       // 0..63, exactly one wave
    float * v = x + (size_t)blockIdx.x * 64;
    float y = v[lane];
#pragma unroll
    for (int s = 1; s < 64; s *= 2) {
        const float o = __shfl_xor(y, s);
        y = (lane & s) ? (o - y) : (y + o);
    }
    v[lane] = y * 0.125f;                               // 1/sqrt(64): orthonormal, so H*H = I
}

// ---------------------------------------------------------------- the output gate (R116)
//
// `pre * sigmoid(gate)`, one value per (token, query head, head dim) -- G4 of them a token.  It used to be
// computed on the host, between two D2H copies and an H2D copy, with a `hipStreamSynchronize` in front of
// them, once per token per attention layer: that sync is the reason the attention block could not be issued
// as one stream.  Same multiply and the same sigmoid shape as the host code it replaces; `__expf` instead
// of `expf` is the one difference, measured against it at 1 ulp of the product.
__global__ void k_attn_gate(const float * __restrict__ pre, const float * __restrict__ gate,
                            float * __restrict__ out, int n) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    out[i] = pre[i] * (1.f / (1.f + __expf(-gate[i])));
}

inline void launch_attn_gate(const float * pre, const float * gate, float * out, int n, hipStream_t s) {
    if (n <= 0) return;
    k_attn_gate<<<(n + 255) / 256, 256, 0, s>>>(pre, gate, out, n);
}

// ---------------------------------------------------------------- references

// the same transform on the host, deliberately written as the butterfly rather than as a 64x64
// product so that a transcription error cannot agree with itself (R32's rule)
inline void hadamard64_ref(float * x) {
    double t[64];
    for (int i = 0; i < 64; ++i) t[i] = x[i];
    for (int s = 1; s < 64; s *= 2)
        for (int i = 0; i < 64; i += 2 * s)
            for (int j = 0; j < s; ++j) {
                const double a = t[i + j], c = t[i + j + s];
                t[i + j] = a + c;
                t[i + j + s] = a - c;
            }
    for (int i = 0; i < 64; ++i) x[i] = (float)(t[i] * 0.125);
}

inline void hadamard64_ref(float * x, int n_values) {
    for (int i = 0; i + 64 <= n_values; i += 64) hadamard64_ref(x + i);
}

inline void head_rmsnorm_ref(const float * x, const float * w, float * out, int n_heads, int D,
                             int ntokens, float eps) {
    for (int t = 0; t < ntokens; ++t)
        for (int h = 0; h < n_heads; ++h) {
            const float * src = x + ((size_t)t * n_heads + h) * D;
            double s = 0.0;
            for (int i = 0; i < D; ++i) s += (double)src[i] * src[i];
            const float inv = 1.f / sqrtf((float)(s / D) + eps);
            float * dst = out + ((size_t)t * n_heads + h) * D;
            for (int i = 0; i < D; ++i) dst[i] = src[i] * inv * w[i];
        }
}

inline void rope_neox_ref(float * x, int n_heads, int D, int n_dims, int ntokens, int pos0,
                          float freq_base, int pos_step = 1) {
    const int half = n_dims / 2;
    const float theta_scale = powf(freq_base, -2.0f / (float)n_dims);
    for (int t = 0; t < ntokens; ++t)
        for (int h = 0; h < n_heads; ++h) {
            float theta = (float)(pos0 + pos_step * t);
            float * row = x + ((size_t)t * n_heads + h) * D;
            for (int j = 0; j < half; ++j, theta *= theta_scale) {
                const float c = cosf(theta), s = sinf(theta);
                const float x0 = row[j], x1 = row[j + half];
                row[j] = x0 * c - x1 * s;
                row[j + half] = x0 * s + x1 * c;
            }
        }
}

// ---------------------------------------------------------------- launchers

// one wave per (token, head): 16 heads x 2 tokens is 32 blocks, so a layer's q norm is 32 waves --
// a latency kernel, the same shape as the GDN step's per-head norms (R54).
inline void launch_head_rmsnorm(const float * x, const float * w, float * out, int n_heads, int D,
                                int ntokens, hipStream_t s, float eps = 1e-6f) {
    k_head_rmsnorm<<<n_heads * ntokens, WAVE, 0, s>>>(x, w, out, n_heads, D, eps);
}

// `pos_step` is 1 for a prefill chunk (a chunk's slot t is prompt position pos0 + t) and 0 for the batch
// path, whose slots are independent sequences at the *same* position (R118).
inline void launch_rope_neox(float * x, int n_heads, int D, int n_dims, int ntokens, int pos0,
                             float freq_base, hipStream_t s, int pos_step = 1) {
    // one wave per (token, head), the first n_dims/2 lanes doing the work
    k_rope_neox<<<n_heads * ntokens, WAVE, 0, s>>>(x, n_heads, D, n_dims, ntokens, pos0, freq_base,
                                                   pos_step);
}

// the cell's rotation: one wave per 64 values, so a token's whole q/k/v is 80 blocks and each layer
// pays 4 launches (k, v, q, and the output on the way back) at ~2.4 us -- 100 us a token, 1.2% of the
// 8 ms a 125 tok/s step has (R76).
inline void launch_hadamard64(float * d, int n_values, hipStream_t s) {
    const int nb = n_values / 64;
    if (nb <= 0) return;
    k_hadamard64<<<nb, 64, 0, s>>>(d);
}

} // namespace gfx906_qwen4
