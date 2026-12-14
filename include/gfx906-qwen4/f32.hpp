// An fp32 x fp32 GEMV, because one matmul in this model is not quantised in the reference.
//
// llama.cpp's `vec_dot_type` follows the **weight** type: a Q8_0 weight dots Q8_0 (32-value)
// activations, Q4_K/Q5_K/Q6_K/IQ4_XS dot Q8_K (256-value), and an **F32 weight dots F32** -- there is
// no quantised dot for it at all (R74 measured this the hard way, on every `vs the dump` tolerance in
// the harness).  This file has exactly one F32 matmul on the token path: `ffn_gate_inp.weight`, the
// router, 256 x 2048 a block.
//
// The engine repacked every dense row to Q8_0, router included, and R80 measured what that costs: the
// router's own error is 3.4e-3 relative (R74), the 8th-vs-9th logit gap is **under 0.01 for a quarter
// of all 440 decisions** sampled, and a residual that moves by 1e-7 picks a different expert one time
// in twenty.  So the router runs on the file's own F32 weights and an unquantised activation here --
// the reference's arithmetic, not an approximation of it.
//
// It is affordable precisely because it is small: 2 MB of weights and 8 kB of activation a block,
// 80 MB a token against the 2.45 GB the rest of the dense set reads.
#pragma once

#include "gfx906-qwen4/q8.hpp"
// Include *after* kernels/q8_gemv.hip: WAVE and wave_sum live there.

namespace gfx906_qwen4 {

// One wave per row, sixteen-byte pieces: 2048 values is 128 float4s, i.e. two per lane.  `out` is fp32.
__global__ void k_gemv_f32(const float * __restrict__ W, const float * __restrict__ A,
                           float * __restrict__ out, int M, int K) {
    constexpr int ROWS = 4;
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int stride = gridDim.x * nwave;
    const int nvec = K / 4;                               // float4 pieces

    for (int r0 = (blockIdx.x * nwave + wave) * ROWS; r0 < M; r0 += stride * ROWS) {
        float acc[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= M) break;                          // wave-uniform
            const float4 * wrow = reinterpret_cast<const float4 *>(W + (size_t)row * K);
            float s = 0.f;
            for (int v = lane; v < nvec; v += WAVE) {
                const float4 wv = wrow[v];
                const float4 av = reinterpret_cast<const float4 *>(A)[v];
                s += wv.x * av.x + wv.y * av.y + wv.z * av.z + wv.w * av.w;
            }
            acc[r] += s;
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float v = wave_sum(acc[r], lane);
            if (lane == 0 && r0 + r < M) out[r0 + r] = v;
        }
    }
}

inline void launch_gemv_f32(const float * W, const float * A, float * out, int M, int K, hipStream_t s) {
    const int need = (M + 3) / 4;
    const int cap = 60 * 4;
    const int bx = need < cap ? (need < 1 ? 1 : need) : cap;
    k_gemv_f32<<<bx, 256, 0, s>>>(W, A, out, M, K);
}

// The host definition.  It sums in double in index order, which is *not* the kernel's tree, so the
// check binds them to float rounding (~1e-7 relative on 2048 terms) rather than to the bit -- which is
// the honest tolerance for a matmul whose two sides are allowed to reduce differently (R32).
inline float dot_f32_ref(const float * w, const float * a, int K) {
    double acc = 0.0;
    for (int i = 0; i < K; ++i) acc += (double)w[i] * (double)a[i];
    return (float)acc;
}

} // namespace gfx906_qwen4
