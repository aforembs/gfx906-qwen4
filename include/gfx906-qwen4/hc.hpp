// HC: Qwen4-35B-A3B's hyper-connections.  Four parallel residual streams [n_embd][4] replace the usual
// single residual, and each half-layer mixes them down to one stream and scatters its output back:
//
//   build_hc_mix  (src/models/qwen4exp.cpp)
//     xn    = rmsnorm(x, eps) * w_norm            per stream: reduce over one stream's 2048, scale by
//                                                that stream's own gamma (the converter folded the
//                                                gamma to 1 + w, so w_norm is [2048][4])
//     lo    = silu(hc_down @ xn / hc)             256 wide, a GEMV (launch_gemv_soa_any)
//     gate  = hc_up @ lo                          4 x 2048 wide, a GEMV
//     mixed = (1/hc) sum_h xn[i][h] * sigmoid(gate[i][h])      <- k_hc_pre
//
//   build_hc_combine
//     w     = 2 * sigmoid(inject[h])              one weight per stream, centres the scatter on 1, so
//                                                 a zero injection is a plain residual add
//     cur[i][h] = x[i][h] + block_out[i] * w[h]   <- k_hc_post
//
// The two matmuls are ordinary GEMVs and are measured as such in R52's phase table (2 x 19.4 us a
// layer, the 8192-row `hc_up` dominating).  What was *priced* but never implemented is the mixing
// itself -- the two reductions above, which is what this file is.
//
// The reduction is over the four streams for one element, and there are 2048 elements, so one wave
// per 16 elements: lane `l` holds stream l%4 of element l/4, which makes each element's four values a
// quad exchange rather than a strided walk through 32 kB (R57's lesson from the indexer: the layout of
// the reduction is the kernel).  The exchange is a *butterfly* -- `v += xor(v,1); v += xor(v,2)` -- and
// has to stay one: `v + xor(v,1) + xor(v,2)` is not a 4-lane sum, it is three lanes' values (v0 + v1 +
// v2) from lane 0's seat, and every lane still comes back with a plausible number.  That mistake is
// R58, and it is why the first version of this kernel agreed with its own reference in sums to 3 digits
// while being 0.57 of the right answer.
#pragma once

#include "gfx906-qwen4/q8.hpp"
// Include *after* kernels/q8_gemv.hip: the device half uses WAVE and xor_bcast.

namespace gfx906_qwen4 {

// The model's hyper-connection geometry (`qwen4exp.hyper_connection.*`).
struct hc_shape {
    int hc;      // 4   streams
    int n_embd;  // 2048
    int dim() const { return hc * n_embd; }
};

// mixed[i] = scale * sum_h x[i + h*n_embd] * sigmoid(gate[i + h*n_embd])
// R112: `grid.y` is the token of the chunk.  Every token's mixer is an independent reduction over its own
// four streams, so stacking them in one launch is the *same* arithmetic per element -- 4 launches a block
// become 2, and the profile said this family was 326 of the 1339 launches a prompt token.
__global__ void k_hc_pre(const float * __restrict__ x, const float * __restrict__ gate,
                         float * __restrict__ mixed, int n_embd, float scale) {
    const int t = (int)blockIdx.y;
    const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= n_embd) return;
    const int dim = 4 * n_embd;
    x += (size_t)t * dim; gate += (size_t)t * dim; mixed += (size_t)t * n_embd;
    const float * xp = x + i, * gp = gate + i;
    const float v0 = xp[0] / (1.f + __expf(-gp[0]));
    const float v1 = xp[n_embd] / (1.f + __expf(-gp[n_embd]));
    const float v2 = xp[2 * n_embd] / (1.f + __expf(-gp[2 * n_embd]));
    const float v3 = xp[3 * n_embd] / (1.f + __expf(-gp[3 * n_embd]));
    const float v = (v0 + v1) + (v2 + v3);
    mixed[i] = scale * v;
}

// cur[i + h*n_embd] = x[i + h*n_embd] + block_out[i] * 2 * sigmoid(inject[h])
//
// The injection is one value per *stream*, not per element (R59): `hc_attn_down_inject` is a 4-row
// projection over the 8192-wide xn, so `inject` is [hc] and `build_hc_combine` broadcasts it over the
// stream.  Indexing it by the element (as this kernel first did) reads past four floats and produces a
// number that looks like a residual add until the check prints the sum -- the same failure shape as
// R58's three-lane quad sum, one layer down.
//
// `inject` must be the **post-scale** value, i.e. what `build_hc_combine` sees: Qwen4's file fuses the
// injection into the 260-row `hc_attn_down_inject` and its graph divides all 260 rows by hc before this
// op, while Qwen3.8's file ships a separate 4-row `hc_attn_inject` and divides inside the combine.  So
// the caller folds the 1/hc -- this kernel applies 2*sigmoid exactly once (rung 12 of r26_forward).
__global__ void k_hc_post(const float * __restrict__ block_out, const float * __restrict__ residual,
                          const float * __restrict__ inject, float * __restrict__ cur, int n_embd) {
    const int t = (int)blockIdx.z;
    const int h = (int)blockIdx.y;
    const int dim = 4 * n_embd;
    block_out += (size_t)t * n_embd;
    residual += (size_t)t * dim + (size_t)h * n_embd;
    cur += (size_t)t * dim + (size_t)h * n_embd;
    const float w = 2.f / (1.f + __expf(-inject[(size_t)t * 4 + h]));
    for (int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x; i < n_embd;
         i += (int)gridDim.x * (int)blockDim.x)
        cur[i] = residual[i] + block_out[i] * w;
}

// The mixer's grouped RMSNorm: rms over each stream's own 2048 values, times that stream's gamma.
// (ggml_rms_norm over ne0 = n_embd, then mul with a [n_embd][hc] gamma; so four independent norms.)
// R94: this was **one wave per stream** (grid 4 x 64), so each stream walked its 2048 values in 32
// dependent strides of one wave -- 4 of 60 CUs busy and two latency chains of 32 iterations, measured at
// **32 us a call, 2.56 ms of a 21.8 ms token**, the largest single kernel in the profile.  One block of
// 256 threads per stream cuts each chain to 8 strides and reduces inside the block (the wave shuffle
// first, then one LDS pass over the 4 waves).  Same arithmetic up to the summation order.
__global__ void k_hc_norm(const float * __restrict__ x, const float * __restrict__ w,
                          float * __restrict__ out, int n_embd, float eps) {
    const int h = (int)blockIdx.x;
    x += (size_t)blockIdx.y * (size_t)4 * n_embd; out += (size_t)blockIdx.y * (size_t)4 * n_embd;
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    const int lane = tid % WAVE;
    const float * src = x + (size_t)h * n_embd;
    const float * wp = w + (size_t)h * n_embd;
    float * dst = out + (size_t)h * n_embd;
    __shared__ float red[32];
    const int nw = (nt + WAVE - 1) / WAVE;
    if (n_embd == 2048 && nt == 256) {
        float v[8];
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            v[k] = src[tid + k * 256];
            s += v[k] * v[k];
        }
        s = wave_sum(s, lane);
        if (lane == 0) red[tid / WAVE] = s;
        __syncthreads();
        if (tid < WAVE) {
            float q = (tid < nw) ? red[tid] : 0.f;
            q = wave_sum(q, tid);
            if (tid == 0) red[0] = q;
        }
        __syncthreads();
        const float inv = rsqrtf(red[0] / (float)n_embd + eps);
#pragma unroll
        for (int k = 0; k < 8; ++k)
            dst[tid + k * 256] = v[k] * inv * wp[tid + k * 256];
        return;
    }
    float s = 0.f;
    for (int i = tid; i < n_embd; i += nt) s += src[i] * src[i];
    s = wave_sum(s, lane);
    if (lane == 0) red[tid / WAVE] = s;
    __syncthreads();
    if (tid < WAVE) {
        float q = (tid < nw) ? red[tid] : 0.f;
        q = wave_sum(q, tid);
        if (tid == 0) red[0] = q;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / (float)n_embd + eps);
    for (int i = tid; i < n_embd; i += nt) dst[i] = src[i] * inv * wp[i];
}

// ---------------------------------------------------------------- references

inline void hc_pre_ref(const float * x, const float * gate, float * mixed, int n_embd, float scale) {
    for (int i = 0; i < n_embd; ++i) {
        float s = 0.f;
        for (int h = 0; h < 4; ++h) s += x[i + (size_t)h * n_embd] * (1.f / (1.f + expf(-gate[i + (size_t)h * n_embd])));
        mixed[i] = scale * s;
    }
}

inline void hc_post_ref(const float * block_out, const float * residual, const float * inject,
                        float * cur, int n_embd) {
    for (size_t i = 0; i < (size_t)4 * n_embd; ++i)
        cur[i] = residual[i] + block_out[i % n_embd] * (2.f / (1.f + expf(-inject[i / n_embd])));
}

inline void hc_norm_ref(const float * x, const float * w, float * out, int n_embd, float eps) {
    for (int h = 0; h < 4; ++h) {
        double s = 0.0;
        for (int i = 0; i < n_embd; ++i) s += (double)x[(size_t)h * n_embd + i] * x[(size_t)h * n_embd + i];
        const float inv = 1.f / sqrtf((float)(s / n_embd) + eps);
        for (int i = 0; i < n_embd; ++i)
            out[(size_t)h * n_embd + i] = x[(size_t)h * n_embd + i] * inv * w[i + (size_t)h * n_embd];
    }
}

// ---------------------------------------------------------------- launchers

inline void launch_hc_pre(const float * x, const float * gate, float * mixed, int n_embd,
                          hipStream_t s, float scale = 0.25f, int ntok = 1) {
    k_hc_pre<<<dim3((n_embd + 255) / 256, ntok), 256, 0, s>>>(x, gate, mixed, n_embd, scale);
}

inline void launch_hc_post(const float * block_out, const float * residual, const float * inject,
                           float * cur, int n_embd, hipStream_t s, int ntok = 1) {
    const int bx = (n_embd + 255) / 256;
    k_hc_post<<<dim3(bx, 4, ntok), 256, 0, s>>>(block_out, residual, inject, cur, n_embd);
}

inline void launch_hc_norm(const float * x, const float * w, float * out, int n_embd, hipStream_t s,
                           float eps = 1e-6f, int ntok = 1) {
    k_hc_norm<<<dim3(4, ntok), 256, 0, s>>>(x, w, out, n_embd, eps);   // R94: 4 blocks x 4 waves, not 4 x 1
    // R101: R97's 16 waves a stream was +2% on the runner and moved the **harness's** full-model KL from
    // under its 1e-2 gate to 1.082e-02 (544/545 rungs) -- the summation order is arithmetic, and this
    // engine's rule is that the default is the one the reference reproduces.  Reverted.
}

} // namespace gfx906_qwen4
