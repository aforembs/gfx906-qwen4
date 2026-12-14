// GDN: the gated delta-net step that 30 of Qwen4-35B-A3B's 40 trunk layers run instead of attention.
//
// This is P3's largest gap, and it is not a new kind of kernel -- it is one 128x128 fp32 matrix per
// value head, streamed once and updated in registers.  The recurrence is llama.cpp's
// `ggml_compute_forward_gated_delta_net` (src/ggml-cpu/ops.cpp), which is also what
// `qwen4exp.cpp`'s `build_layer_attn_linear` lowers to, and the whole point of this file is that the
// two agree:
//
//   per value head h (32 of them), with k/q head k = h % 16 and S a 128x128 fp32 state:
//
//     y   = silu(conv1d(x, ssm_conv1d, 4))           8192 channels: q 2048 | k 2048 | v 4096
//     qh  = q / sqrt(q.q + eps)                      L2 norm per head (build_gdn_l2_norm)
//     kh  = k / sqrt(k.k + eps)
//     g   = ssm_a[h] * softplus(alpha[h] + ssm_dt[h])  (ssm_a is stored as -exp(A_log): negative)
//     beta= sigmoid(beta[h])
//
//     S  *= exp(g)                                   one scalar per head, not per column
//     d[j]  = (v[j] - (S k)[j]) * beta                [head_dim] vector
//     S[i][j] += k[i] * d[j]                          rank-1 update
//     o[j]  = (S q)[j] / sqrt(128)                    llama.cpp's `scale`
//
//     z'   = sigmoid(z)                               gated RMSNorm, the one difference from Qwen3.5's
//     out  = rmsnorm(o, ssm_norm, 128) * z'           GDN (sigmoid, not silu)
//
//     y    = ssm_out @ out                            (4096 x 4096, a plain GEMV: launch_gemv_soa_any)
//
// Layout choices this engine makes, so the kernels below have one definition each and the CPU
// reference can be read against them:
//
//   state      [h][j][i] fp32, row-major: S[i][j] is stored transposed exactly as llama.cpp does
//              (its `s_out[j*S_v + i] == S[i][j]`), so row j of the buffer is column j of S.
//   conv state [t][c] fp32, oldest first, conv_k-1 = 3 rows of 8192 -- llama.cpp's `state_cols`.
//   conv weight[c][t] fp32, ggml ne {conv_k, channels}: four contiguous taps per channel (R58).
//   staging    qkv[8192] fp32 = silu(conv) for q|k|v, then q and k replaced in place by their
//              normalised forms (`k_gdn_qk_norm`), so the step reads q|k|v from one row.
//
// So a GDN layer per token is 4 launches and 4.2 MB of state traffic (2 MB read + 2 MB written, the
// 128x128 fp32 state being 64 kB per head); the 4096-wide projections are the dense GEMV's job.
#pragma once

#include "gfx906-qwen4/q8.hpp"

namespace gfx906_qwen4 {

struct gdn_shape {
    int n_v_heads;      // 32   ssm.time_step_rank (value heads)
    int n_k_heads;      // 16   ssm.group_count   (q and k heads)
    int head_dim;       // 128  ssm.state_size    (both k and v)
    int conv_k;         // 4    ssm.conv_kernel
    int inner;          // 4096 ssm.inner_size = n_v_heads * head_dim
    int key_dim()      const { return n_k_heads * head_dim; }   // 2048: q, and k
    int conv_channels() const { return 2 * key_dim() + inner; }  // 8192: q | k | v
    int z_offset()     const { return conv_channels(); }        // z is the last inner rows of qkvz
    int qkvz_rows()    const { return conv_channels() + inner; }// 12288 = attn_qkv_gate's rows
    int state_floats() const { return n_v_heads * head_dim * head_dim; }        // 2 097 152 -> 8 MB f32? no: 2 MB
    int conv_state_floats() const { return (conv_k - 1) * conv_channels(); }    // 24 576
};

// The file's own numbers (`qwen4exp.ssm.*`).  ss[a] holds ssm_a already multiplied into the gate.
inline constexpr gdn_shape GDN_QWEN4{32, 16, 128, 4, 4096};

// ---------------------------------------------------------------- CPU references (the definition)
//
// Each one mirrors a kernel below line for line; the bench requires them to agree to float rounding,
// and `gdn_ref` composes all four so the whole step has one host-side answer.

// conv1d + silu, one thread per channel; state is shifted in place (oldest first).
// The kernel is [c][t]: ggml ne = {4, 8192}, so the four taps of one channel are contiguous (R58 --
// reading it as [t][c] is a 2.54 absolute error against llama.cpp's own conv output, and it is silent
// because both layouts give a plausible silu).
inline void gdn_conv_ref(const float * st, float * st_out, const float * kern, const float * x,
                         float * y, int channels, int ck) {
    for (int c = 0; c < channels; ++c) {
        float acc = 0.f;
        for (int t = 0; t < ck - 1; ++t) acc += kern[c * ck + t] * st[t * channels + c];
        acc += kern[c * ck + ck - 1] * x[c];
        y[c] = acc / (1.f + expf(-acc));                 // silu
        for (int t = 0; t + 2 < ck; ++t) st_out[t * channels + c] = st[(t + 1) * channels + c];
        st_out[(ck - 2) * channels + c] = x[c];
    }
}

// L2 norm per head, in place: v / sqrt(v.v + eps), where eps is llama.cpp's eps/n folded back in.
inline void gdn_qk_norm_ref(float * v, int n_heads, int head_dim, float eps) {
    for (int h = 0; h < n_heads; ++h) {
        float * p = v + (size_t)h * head_dim;
        double s = 0.0;
        for (int i = 0; i < head_dim; ++i) s += (double)p[i] * p[i];
        const float inv = 1.f / sqrtf((float)s + eps);
        for (int i = 0; i < head_dim; ++i) p[i] *= inv;
    }
}

// The delta rule for one head, on one 128x128 fp32 state: decay, (v - S k) * beta, rank-1 update,
// then S q / sqrt(dim).  `m` is [j][i] as stored above, so row j's dot is with the whole vector.
inline void gdn_step_ref(float * m, const float * qh, const float * kh, const float * vh, float decay,
                         float beta, float * out, int dim) {
    for (int j = 0; j < dim; ++j) {
        float * row = m + (size_t)j * dim;
        for (int i = 0; i < dim; ++i) row[i] *= decay;
        float d = 0.f;
        for (int i = 0; i < dim; ++i) d += row[i] * kh[i];
        d = (vh[j] - d) * beta;
        for (int i = 0; i < dim; ++i) row[i] += kh[i] * d;
        float o = 0.f;
        for (int i = 0; i < dim; ++i) o += row[i] * qh[i];
        out[j] = o / sqrtf((float)dim);
    }
}

// Gated RMSNorm: rmsnorm(o, w, dim) * sigmoid(z).
inline void gdn_norm_gate_ref(const float * o, const float * z, const float * w, float * y, int dim,
                              float eps) {
    double s = 0.0;
    for (int i = 0; i < dim; ++i) s += (double)o[i] * o[i];
    const float rms = sqrtf((float)(s / dim) + eps);
    for (int i = 0; i < dim; ++i) y[i] = (o[i] / rms) * w[i] * (1.f / (1.f + expf(-z[i])));
}

// ---------------------------------------------------------------- kernels

// conv1d + silu over the 8192 conv channels, and the state shift.  One thread per channel, so the
// state rows (`[t][c]`) are read coalesced across a block; 4 taps and 4 floats per channel is 32 kB
// in and 32 kB out for the whole layer, i.e. the smallest phase in it.
__global__ void k_gdn_conv_silu(const float * __restrict__ st, float * __restrict__ st_out,
                                const float * __restrict__ kern, const float * __restrict__ x,
                                float * __restrict__ y, int channels, int ck) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    // kern is [c][ck] (ggml ne {ck, channels}), so a lane's four taps are one 16 B load -- and the
    // state rows stay coalesced because they are [t][c].
    float acc = 0.f;
    for (int t = 0; t < ck - 1; ++t) acc += kern[c * ck + t] * st[t * channels + c];
    acc += kern[c * ck + ck - 1] * x[c];
    y[c] = acc / (1.f + __expf(-acc));
    for (int t = 0; t + 2 < ck; ++t) st_out[t * channels + c] = st[(t + 1) * channels + c];
    st_out[(ck - 2) * channels + c] = x[c];
}

// The causal conv, chunk-resident (R118): one launch for a chunk's tokens instead of one a token, with the
// ring kept in registers across them.  A prefill chunk is one sequence, so its tokens share this state and
// the ring must advance in order -- which it does, inside the kernel.  Same taps, same order, so the output
// is the single-token launch's, bit for bit; what it saves is 240 launches a chunk of a kernel whose whole
// job is 8 KB of state (4.2 us a launch, 15 GB/s).
// R131: split the token axis into grid.y chunks.  The old grid was channels/256 = 32 blocks on 60 CUs (1
// warp a SIMD), so every token's load/store latency was exposed; each token's taps are independent once
// the 3-row history is known, so a chunk only needs to initialise its ring from x[t0-3..t0-1] (or the
// carried state for t0=0), and only the last chunk writes the new state.  Same arithmetic order per output.
__global__ void k_gdn_conv_silu_nt(const float * __restrict__ st, float * __restrict__ st_out,
                                   const float * __restrict__ kern, const float * __restrict__ x,
                                   float * __restrict__ y, int channels, int ck, int nt,
                                   int xstride, int ystride, int tchunk) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels || ck > 8 || ck < 2) return;
    const int t0 = blockIdx.y * tchunk;
    if (t0 >= nt) return;
    const int t1 = min(t0 + tchunk, nt);
    float r[8];                                       // ck - 1 taps; this model's ck is 4
#pragma unroll
    for (int k = 0; k < 8; ++k) r[k] = 0.f;
    // The tap at position t0-(ck-1)+k is x if >=0, otherwise the initial state row (t0 small).
    for (int k = 0; k + 1 < ck; ++k) {
        const int pos = t0 - (ck - 1) + k;
        r[k] = pos >= 0 ? x[(size_t)pos * (size_t)xstride + c]
                        : st[(size_t)(pos + ck - 1) * (size_t)channels + c];
    }
    for (int t = t0; t < t1; ++t) {
        const float * xt = x + (size_t)t * (size_t)xstride;
        float acc = 0.f;
        for (int k = 0; k + 1 < ck; ++k) acc += kern[c * ck + k] * r[k];
        acc += kern[c * ck + ck - 1] * xt[c];
        (y + (size_t)t * (size_t)ystride)[c] = acc / (1.f + __expf(-acc));
        for (int k = 0; k + 2 < ck; ++k) r[k] = r[k + 1];
        r[ck - 2] = xt[c];
    }
    if (t1 == nt)
        for (int t = 0; t + 1 < ck; ++t) st_out[t * channels + c] = r[t];
}

// L2 norm per head: one wave per head, two values per lane, one wave_sum.
//
// R116: `grid.y` is the token, so a chunk's worth of tokens is one launch instead of one a token.  The
// buffers are per token *slices* of one allocation (the runner's SF macro), so the token is an offset
// (`stride` floats), not a copy: the arithmetic per head is the single-token launch's, unchanged.
template <int HEADDIM>
__global__ void k_gdn_qk_norm(float * __restrict__ v, int n_heads, float eps, int stride) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = (int)(threadIdx.x % WAVE);
    float * p = v + (size_t)t * (size_t)stride + (size_t)h * HEADDIM;
    constexpr int PER = HEADDIM / WAVE;                 // 2 at 128
    float a[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) a[i] = p[lane * PER + i];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) s += a[i] * a[i];
    s = wave_sum(s, lane);
    const float inv = 1.f / sqrtf(s + eps);
#pragma unroll
    for (int i = 0; i < PER; ++i) p[lane * PER + i] = a[i] * inv;
}

// The delta rule: one row of the state per 32-lane group, 8 rows per 256-thread block, and the
// activation's four vectors staged in LDS once per block.  Every lane holds four consecutive floats
// of one row, so a group reads 512 B contiguously and a block 4 kB -- the shape R1 says to keep
// (lane-per-row would read 128 rows 512 B apart).
//
// decay and beta are per head, so they are scalars; q and k are the *normalised* vectors.
template <int HEADDIM>
__global__ void k_gdn_step(float * __restrict__ m, const float * __restrict__ qh,
                           const float * __restrict__ kh, const float * __restrict__ vh,
                           const float * __restrict__ g, const float * __restrict__ beta,
                           float * __restrict__ out, int row_chunk, int n_k_heads) {
    constexpr int LPR = 32;                       // lanes per row
    constexpr int RW = WAVE / LPR;                // 2 rows per wave
    constexpr int GROUPS = 256 / LPR;             // 8 rows per block pass
    const int h = blockIdx.y;
    const int lane = (int)(threadIdx.x % LPR);
    const int grp = (int)(threadIdx.x / LPR);
    const int row_base = blockIdx.x * row_chunk;

    __shared__ float sq[HEADDIM], sk[HEADDIM];
    __shared__ float sdecay, sbeta;
    // q and k have n_k_heads entries each and 32 value heads share them: v head h reads head h%nk.
    // (This is llama.cpp's `iq1 = iv1 % neq1` and it is the one index in this kernel that is shared
    // between heads -- getting it wrong here is silent, because every head would still be a valid
    // 128-vector.)
    const int hk = h % n_k_heads;
    for (int i = (int)threadIdx.x; i < HEADDIM; i += (int)blockDim.x) {
        sq[i] = qh[(size_t)hk * HEADDIM + i];
        sk[i] = kh[(size_t)hk * HEADDIM + i];
    }
    if (threadIdx.x == 0) {
        sdecay = __expf(g[h]);
        sbeta = beta[h];
    }
    __syncthreads();

    const int per = HEADDIM / LPR;                // 4 floats per lane
    const float decay = sdecay, b = sbeta;
    float * mb = m + (size_t)h * HEADDIM * HEADDIM;

    for (int r = 0; r < row_chunk; r += GROUPS) {
        const int row = row_base + r + grp;
        if (row >= HEADDIM) break;                 // wave-uniform, and row_chunk divides HEADDIM
        float * p = mb + (size_t)row * HEADDIM + lane * per;
        float x[per];
#pragma unroll
        for (int i = 0; i < per; ++i) x[i] = p[i] * decay;
        float d = 0.f;
#pragma unroll
        for (int i = 0; i < per; ++i) d += x[i] * sk[lane * per + i];
        d = lpr_sum<LPR>(d);
        d = (vh[(size_t)h * HEADDIM + row] - d) * b;    // v is per value head
#pragma unroll
        for (int i = 0; i < per; ++i) x[i] += sk[lane * per + i] * d;
#pragma unroll
        for (int i = 0; i < per; ++i) p[i] = x[i];
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < per; ++i) o += x[i] * sq[lane * per + i];
        o = lpr_sum<LPR>(o);
        if (lane == 0) out[(size_t)h * HEADDIM + row] = o / sqrtf((float)HEADDIM);
    }
}

// The same delta rule for a whole chunk, one launch (R118).  A prefill chunk is one sequence, so its tokens
// share the state and their order is the recurrence; the kernel holds a state row in registers across them
// instead of reading and writing it once a token.  At 2 MB of state a block and 30 blocks that is 120 MB a
// token of traffic for 8 KB of arithmetic, which is the whole 0.28 ms the step costs.
template <int HEADDIM>
__global__ void k_gdn_step_nt(float * __restrict__ m, const float * __restrict__ qh,
                              const float * __restrict__ kh, const float * __restrict__ vh,
                              const float * __restrict__ g, const float * __restrict__ beta,
                              float * __restrict__ out, int row_chunk, int n_k_heads, int nt,
                              int xstride, int vstride, int gstride, int ostride) {
    constexpr int LPR = 32;
    constexpr int GROUPS = 256 / LPR;
    const int h = blockIdx.y;
    const int lane = (int)(threadIdx.x % LPR);
    const int grp = (int)(threadIdx.x / LPR);
    const int row_base = blockIdx.x * row_chunk;
    const int hk = h % n_k_heads;

    // R127: read q/k straight from the global staging row instead of copying nt*2*128 floats into LDS.
    // The loop is dependency-chained per token anyway, and every block/wave reads the same 512 B vector
    // through L1/L2; staging 32 tokens of fp32 q/k is 32 KB a block, which leaves one block a CU at nt=32
    // and turns 128 blocks into three waves.  Same floats, same order, so bit-identical.
    const int per = HEADDIM / LPR;
    float * mb = m + (size_t)h * HEADDIM * HEADDIM;
    const float * qrow = qh + (size_t)hk * HEADDIM + lane * per;
    const float * krow = kh + (size_t)hk * HEADDIM + lane * per;
    for (int r = 0; r < row_chunk; r += GROUPS) {
        const int row = row_base + r + grp;
        if (row >= HEADDIM) break;
        float * p = mb + (size_t)row * HEADDIM + lane * per;
        float x[per];
#pragma unroll
        for (int i = 0; i < per; ++i) x[i] = p[i];
        for (int t = 0; t < nt; ++t) {
            const float decay = __expf(g[(size_t)t * gstride + h]);
            const float b = beta[(size_t)t * gstride + h];
            float k[per], q[per];
#pragma unroll
            for (int i = 0; i < per; ++i) {
                k[i] = krow[(size_t)t * xstride + i];
                q[i] = qrow[(size_t)t * xstride + i];
            }
#pragma unroll
            for (int i = 0; i < per; ++i) x[i] *= decay;   // the single-token kernel's `p[i] * decay`
            float d = 0.f;
#pragma unroll
            for (int i = 0; i < per; ++i) d += x[i] * k[i];
            d = lpr_sum<LPR>(d);
            d = (vh[(size_t)t * vstride + (size_t)h * HEADDIM + row] - d) * b;
#pragma unroll
            for (int i = 0; i < per; ++i) x[i] += k[i] * d;
            float o = 0.f;
#pragma unroll
            for (int i = 0; i < per; ++i) o += x[i] * q[i];
            o = lpr_sum<LPR>(o);
            if (lane == 0)
                out[(size_t)t * ostride + (size_t)h * HEADDIM + row] = o / sqrtf((float)HEADDIM);
        }
#pragma unroll
        for (int i = 0; i < per; ++i) p[i] = x[i];
    }
}

// LPR16 exact-tree twin of k_gdn_step_nt4: 16 lanes hold one row's 128 values as two 4-value
// pseudo-lanes each, mapped to the reference 32-lane tree as L = lane and L = lane+16.  That makes
// offset 16 the local pair sum, leaves offsets 8/4/2/1 on lane masks, and makes both q/k loads a
// contiguous float4 pair (lane*4 and 64+lane*4).  Four LDS exchanges per reduction instead of five,
// half the wave count, same arithmetic order -> bit-identical.
template <int HEADDIM, int NT>
__global__ __launch_bounds__(NT, 2)
void k_gdn_step_nt16(float * __restrict__ m, const float * __restrict__ qh,
                     const float * __restrict__ kh, const float * __restrict__ vh,
                     const float * __restrict__ g, const float * __restrict__ beta,
                     float * __restrict__ out, int n_k_heads, int nt,
                     int xstride, int vstride, int gstride, int ostride) {
    constexpr int LPR = 16, GROUPS = NT / LPR;
    const int h = blockIdx.y;
    const int ll = (int)(threadIdx.x % LPR);
    const int grp = (int)(threadIdx.x / LPR);
    const int row = blockIdx.x * GROUPS + grp;
    if (row >= HEADDIM) return;
    const int hk = h % n_k_heads;
    float * mb = m + (size_t)h * HEADDIM * HEADDIM;
    const float * qhead = qh + (size_t)hk * HEADDIM;
    const float * khead = kh + (size_t)hk * HEADDIM;
    float * prow = mb + (size_t)row * HEADDIM;
    float x[8];
    {
        const float4 a = *reinterpret_cast<const float4 *>(prow + ll * 4);
        const float4 b = *reinterpret_cast<const float4 *>(prow + 64 + ll * 4);
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    }
    for (int t = 0; t < nt; ++t) {
        const float decay = __expf(g[(size_t)t * gstride + h]);
        const float b = beta[(size_t)t * gstride + h];
        const float4 * kp = reinterpret_cast<const float4 *>(khead + (size_t)t * xstride);
        const float4 * qp = reinterpret_cast<const float4 *>(qhead + (size_t)t * xstride);
        const float4 k0 = kp[ll], k1 = kp[16 + ll];
        const float4 q0 = qp[ll], q1 = qp[16 + ll];
        const float k[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        const float q[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        float d0 = 0.f, d1 = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] *= decay;
            d0 += x[i] * k[i];
            x[4 + i] *= decay;
            d1 += x[4 + i] * k[4 + i];
        }
        float ds = d0 + d1;
#pragma unroll
        for (int mask = 8; mask >= 1; mask >>= 1) ds += xor_bcast(ds, mask);
        const float dd = (vh[(size_t)t * vstride + (size_t)h * HEADDIM + row] - ds) * b;
        float o0 = 0.f, o1 = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] += k[i] * dd;
            o0 += x[i] * q[i];
            x[4 + i] += k[4 + i] * dd;
            o1 += x[4 + i] * q[4 + i];
        }
        float os = o0 + o1;
#pragma unroll
        for (int mask = 8; mask >= 1; mask >>= 1) os += xor_bcast(os, mask);
        if (ll == 0)
            out[(size_t)t * ostride + (size_t)h * HEADDIM + row] = os / sqrtf((float)HEADDIM);
    }
    {
        const float4 a = make_float4(x[0], x[1], x[2], x[3]);
        const float4 b = make_float4(x[4], x[5], x[6], x[7]);
        *reinterpret_cast<float4 *>(prow + ll * 4) = a;
        *reinterpret_cast<float4 *>(prow + 64 + ll * 4) = b;
    }
}

// LPR8 exact-tree twin: 8 lanes hold a row's 128 values as four 4-value pseudo-lanes mapped to the
// reference 32-lane tree as L = lane + 8*j (j=0..3).  Offsets 16 and 8 are local pair sums,
// (d0+d2)+(d1+d3), and offsets 4/2/1 are lane masks 4/2/1: three LDS exchanges per reduction, four
// contiguous float4 loads per q/k stream.  Bit-identical to the 32-lane walk.
template <int HEADDIM, int NT>
__global__ __launch_bounds__(NT, 2)
void k_gdn_step_nt8(float * __restrict__ m, const float * __restrict__ qh,
                    const float * __restrict__ kh, const float * __restrict__ vh,
                    const float * __restrict__ g, const float * __restrict__ beta,
                    float * __restrict__ out, int n_k_heads, int nt,
                    int xstride, int vstride, int gstride, int ostride) {
    constexpr int LPR = 8, GROUPS = NT / LPR;
    const int h = blockIdx.y;
    const int ll = (int)(threadIdx.x % LPR);
    const int grp = (int)(threadIdx.x / LPR);
    const int row = blockIdx.x * GROUPS + grp;
    if (row >= HEADDIM) return;
    const int hk = h % n_k_heads;
    float * mb = m + (size_t)h * HEADDIM * HEADDIM;
    const float * qhead = qh + (size_t)hk * HEADDIM;
    const float * khead = kh + (size_t)hk * HEADDIM;
    float * prow = mb + (size_t)row * HEADDIM;
    float x[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 a = *reinterpret_cast<const float4 *>(prow + 32 * j + ll * 4);
        x[4 * j + 0] = a.x; x[4 * j + 1] = a.y; x[4 * j + 2] = a.z; x[4 * j + 3] = a.w;
    }
    for (int t = 0; t < nt; ++t) {
        const float decay = __expf(g[(size_t)t * gstride + h]);
        const float b = beta[(size_t)t * gstride + h];
        const float4 * kp = reinterpret_cast<const float4 *>(khead + (size_t)t * xstride);
        const float4 * qp = reinterpret_cast<const float4 *>(qhead + (size_t)t * xstride);
        float k[16], q[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 kv = kp[ll + 8 * j], qv = qp[ll + 8 * j];
            k[4 * j + 0] = kv.x; k[4 * j + 1] = kv.y; k[4 * j + 2] = kv.z; k[4 * j + 3] = kv.w;
            q[4 * j + 0] = qv.x; q[4 * j + 1] = qv.y; q[4 * j + 2] = qv.z; q[4 * j + 3] = qv.w;
        }
        float d[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            d[j] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[4 * j + i] *= decay;
                d[j] += x[4 * j + i] * k[4 * j + i];
            }
        }
        float ds = (d[0] + d[2]) + (d[1] + d[3]);
#pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) ds += xor_bcast(ds, mask);
        const float dd = (vh[(size_t)t * vstride + (size_t)h * HEADDIM + row] - ds) * b;
        float o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[j] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[4 * j + i] += k[4 * j + i] * dd;
                o[j] += x[4 * j + i] * q[4 * j + i];
            }
        }
        float os = (o[0] + o[2]) + (o[1] + o[3]);
#pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) os += xor_bcast(os, mask);
        if (ll == 0)
            out[(size_t)t * ostride + (size_t)h * HEADDIM + row] = os / sqrtf((float)HEADDIM);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 a = make_float4(x[4 * j + 0], x[4 * j + 1], x[4 * j + 2], x[4 * j + 3]);
        *reinterpret_cast<float4 *>(prow + 32 * j + ll * 4) = a;
    }
}

// R131: row_chunk 32 specialised -- each 32-lane group owns four rows (grp, grp+8, grp+16, grp+24)
// held in registers across the whole token loop.  Token outer means q/k are loaded once per four rows
// (they were reloaded per row), and the four rows' dot reductions are interleaved offset-outer so the
// ds_bpermute waits overlap.  Per-row arithmetic order is unchanged, so the output is bit-identical.
template <int HEADDIM, int RPG = 4>
__global__ __launch_bounds__(256, 2) void k_gdn_step_nt4(float * __restrict__ m, const float * __restrict__ qh,
                               const float * __restrict__ kh, const float * __restrict__ vh,
                               const float * __restrict__ g, const float * __restrict__ beta,
                               float * __restrict__ out, int n_k_heads, int nt,
                               int xstride, int vstride, int gstride, int ostride) {
    constexpr int LPR = 32, GROUPS = 8, PER = HEADDIM / LPR;
    const int h = blockIdx.y;
    const int lane = (int)(threadIdx.x % LPR);
    const int grp = (int)(threadIdx.x / LPR);
    const int row_base = blockIdx.x * (GROUPS * RPG);
    const int hk = h % n_k_heads;
    float * mb = m + (size_t)h * HEADDIM * HEADDIM;
    const float * qrow = qh + (size_t)hk * HEADDIM + lane * PER;
    const float * krow = kh + (size_t)hk * HEADDIM + lane * PER;
    float x[RPG][PER];
    float * prow[RPG];
    int rows[RPG];
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        rows[r] = row_base + r * GROUPS + grp;
        prow[r] = mb + (size_t)rows[r] * HEADDIM + lane * PER;
#pragma unroll
        for (int i = 0; i < PER; ++i) x[r][i] = prow[r][i];
    }
    for (int t = 0; t < nt; ++t) {
        const float decay = __expf(g[(size_t)t * gstride + h]);
        const float b = beta[(size_t)t * gstride + h];
        float k[PER], q[PER];
        if constexpr (PER == 4) {
            const float4 kv = *reinterpret_cast<const float4 *>(krow + (size_t)t * xstride);
            const float4 qv = *reinterpret_cast<const float4 *>(qrow + (size_t)t * xstride);
            k[0] = kv.x; k[1] = kv.y; k[2] = kv.z; k[3] = kv.w;
            q[0] = qv.x; q[1] = qv.y; q[2] = qv.z; q[3] = qv.w;
        } else {
#pragma unroll
            for (int i = 0; i < PER; ++i) {
                k[i] = krow[(size_t)t * xstride + i];
                q[i] = qrow[(size_t)t * xstride + i];
            }
        }
        float d[RPG], o[RPG];
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            d[r] = 0.f;
#pragma unroll
            for (int i = 0; i < PER; ++i) {
                x[r][i] *= decay;
                d[r] += x[r][i] * k[i];
            }
        }
#pragma unroll
        for (int off = LPR / 2; off > 0; off >>= 1)
#pragma unroll
            for (int r = 0; r < RPG; ++r) d[r] += xor_bcast(d[r], off);
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            const int row = rows[r];
            d[r] = (vh[(size_t)t * vstride + (size_t)h * HEADDIM + row] - d[r]) * b;
            o[r] = 0.f;
#pragma unroll
            for (int i = 0; i < PER; ++i) {
                x[r][i] += k[i] * d[r];
                o[r] += x[r][i] * q[i];
            }
        }
#pragma unroll
        for (int off = LPR / 2; off > 0; off >>= 1)
#pragma unroll
            for (int r = 0; r < RPG; ++r) o[r] += xor_bcast(o[r], off);
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RPG; ++r)
                out[(size_t)t * ostride + (size_t)h * HEADDIM + rows[r]] = o[r] / sqrtf((float)HEADDIM);
        }
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r)
#pragma unroll
        for (int i = 0; i < PER; ++i) prow[r][i] = x[r][i];
}

// Gated RMSNorm: one wave per value head, two values per lane.  `grid.y` is the token (R116); `o`/`y` are
// per-token slices with one stride and `z` (the mixer's output) with another.
template <int HEADDIM>
__global__ void k_gdn_norm_gate(const float * __restrict__ o, const float * __restrict__ z,
                                const float * __restrict__ w, float * __restrict__ y, float eps,
                                int ostride, int zstride) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = (int)(threadIdx.x % WAVE);
    constexpr int PER = HEADDIM / WAVE;
    const size_t base = (size_t)h * HEADDIM;
    o += (size_t)t * (size_t)ostride;
    y += (size_t)t * (size_t)ostride;
    z += (size_t)t * (size_t)zstride;
    float a[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) a[i] = o[base + lane * PER + i];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) s += a[i] * a[i];
    s = wave_sum(s, lane);
    const float rms = sqrtf(s / (float)HEADDIM + eps);
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int j = lane * PER + i;
        y[base + j] = (a[i] / rms) * w[j] * (1.f / (1.f + __expf(-z[base + j])));
    }
}

// The gate and beta the step reads: 32 values each, computed from four per-head vectors.  A launch
// of its own because the runner has them in VRAM, and 32 threads is the honest size for 64 flops.
__global__ void k_gdn_gate_beta(float * __restrict__ gate, float * __restrict__ beta,
                                const float * __restrict__ ssm_a, const float * __restrict__ ssm_dt,
                                const float * __restrict__ alpha, const float * __restrict__ beta_in,
                                int n, int gstride, int astride) {
    const int h = (int)threadIdx.x;
    const int t = (int)blockIdx.y;                      // R116: grid.y = the token
    if (h >= n) return;
    gate += (size_t)t * (size_t)gstride;
    beta += (size_t)t * (size_t)gstride;
    alpha += (size_t)t * (size_t)astride;
    beta_in += (size_t)t * (size_t)astride;
    const float a = alpha[h] + ssm_dt[h];
    // softplus, numerically the same as llama.cpp's ggml_softplus: log(1+exp(x)), with the large-x
    // branch linear so a 20-sigma alpha does not overflow
    const float sp = a > 20.f ? a : __logf(1.f + __expf(a));
    gate[h] = ssm_a[h] * sp;
    beta[h] = 1.f / (1.f + __expf(-beta_in[h]));
}

// ---------------------------------------------------------------- launchers

inline void launch_gdn_conv(const float * st, float * st_out, const float * kern, const float * x,
                            float * y, int channels, int ck, hipStream_t s) {
    const int bx = (channels + 255) / 256;
    k_gdn_conv_silu<<<bx, 256, 0, s>>>(st, st_out, kern, x, y, channels, ck);
}

// R118: the whole chunk's conv, one launch (see k_gdn_conv_silu_nt).  `xt`/`yt` are per-token slices with
// `xstride`/`ystride` floats between them.
inline void launch_gdn_conv_nt(const float * st, float * st_out, const float * kern, const float * x,
                               float * y, int channels, int ck, int nt, int xstride, int ystride,
                               hipStream_t s, int tchunk = 8) {
    const int bx = (channels + 255) / 256;
    const int ny = (nt + tchunk - 1) / tchunk;
    k_gdn_conv_silu_nt<<<dim3(bx, ny), 256, 0, s>>>(st, st_out, kern, x, y, channels, ck, nt,
                                                    xstride, ystride, tchunk);
}

// q and k are contiguous in the staging row (q at 0, k at key_dim), so this normalises 2*n_k_heads
// consecutive heads in place -- the layout `launch_gdn_step` then reads.
// `nt` is the number of tokens in the chunk (grid.y) and `stride` the floats between two tokens' rows.
inline void launch_gdn_qk_norm(float * v, int n_k_heads, hipStream_t s, float eps = 1e-6f, int nt = 1,
                               int stride = 0) {
    if (stride <= 0) stride = 2 * n_k_heads * 128;
    k_gdn_qk_norm<128><<<dim3(2 * n_k_heads, nt), WAVE, 0, s>>>(v, 2 * n_k_heads, eps, stride);
}

// `rows_per_block` is the launch's only tunable: 32 rows is 4 blocks per head (128 blocks a layer,
// which is what fills 60 CUs at 2 blocks each); 16 and 64 are the neighbours r23_gdn sweeps.
inline void launch_gdn_step_rc(float * m, const float * qh, const float * kh, const float * vh,
                               const float * g, const float * beta, float * out, int n_v_heads,
                               int n_k_heads, int rows_per_block, hipStream_t s) {
    const int bx = 128 / rows_per_block;
    dim3 grid(bx, n_v_heads);
    k_gdn_step<128><<<grid, 256, 0, s>>>(m, qh, kh, vh, g, beta, out, rows_per_block, n_k_heads);
}

inline void launch_gdn_step(float * m, const float * qh, const float * kh, const float * vh,
                            const float * g, const float * beta, float * out, int n_v_heads,
                            int n_k_heads, hipStream_t s) {
    launch_gdn_step_rc(m, qh, kh, vh, g, beta, out, n_v_heads, n_k_heads, 32, s);
}

// R118: the whole chunk's delta rule, one launch.  Same per-token arithmetic in the same order (checked by
// dump against the sequential run), 8x less state traffic.
inline int gdn_step_rpg = 1;
inline int gdn_step_lpr = 8;
inline int gdn_step_nt = 256;
inline void launch_gdn_step_nt(float * m, const float * qh, const float * kh, const float * vh,
                              const float * g, const float * beta, float * out, int n_v_heads,
                              int n_k_heads, int nt, int xstride, int vstride, int gstride,
                              int ostride, int row_chunk, hipStream_t s) {
    const int bx = 128 / row_chunk;
    if (row_chunk == 32) {
        if (gdn_step_lpr == 8) {
            if (gdn_step_nt == 128)
                k_gdn_step_nt8<128, 128><<<dim3(8, n_v_heads), 128, 0, s>>>(
                    m, qh, kh, vh, g, beta, out, n_k_heads, nt, xstride, vstride, gstride, ostride);
            else
                k_gdn_step_nt8<128, 256><<<dim3(4, n_v_heads), 256, 0, s>>>(
                    m, qh, kh, vh, g, beta, out, n_k_heads, nt, xstride, vstride, gstride, ostride);
            return;
        }
        if (gdn_step_lpr == 16) {
            k_gdn_step_nt16<128, 256><<<dim3(8, n_v_heads), 256, 0, s>>>(
                m, qh, kh, vh, g, beta, out, n_k_heads, nt, xstride, vstride, gstride, ostride);
            return;
        }
        if (gdn_step_rpg == 1)
            k_gdn_step_nt4<128, 1><<<dim3(16, n_v_heads), 256, 0, s>>>(m, qh, kh, vh, g, beta, out,
                                                                  n_k_heads, nt, xstride, vstride,
                                                                  gstride, ostride);
        else if (gdn_step_rpg == 2)
            k_gdn_step_nt4<128, 2><<<dim3(8, n_v_heads), 256, 0, s>>>(m, qh, kh, vh, g, beta, out,
                                                                 n_k_heads, nt, xstride, vstride,
                                                                 gstride, ostride);
        else
            k_gdn_step_nt4<128, 4><<<dim3(4, n_v_heads), 256, 0, s>>>(m, qh, kh, vh, g, beta, out,
                                                                 n_k_heads, nt, xstride, vstride,
                                                                 gstride, ostride);
        return;
    }
    k_gdn_step_nt<128><<<dim3(bx, n_v_heads), 256, 0, s>>>(m, qh, kh, vh, g, beta, out, row_chunk,
                                                           n_k_heads, nt, xstride, vstride, gstride,
                                                           ostride);
}

inline void launch_gdn_gate_beta(float * gate, float * beta, const float * ssm_a,
                                const float * ssm_dt, const float * alpha, const float * beta_in,
                                int n_v_heads, hipStream_t s, int nt = 1, int astride = 0) {
    k_gdn_gate_beta<<<dim3(1, nt), 64, 0, s>>>(gate, beta, ssm_a, ssm_dt, alpha, beta_in, n_v_heads,
                                              n_v_heads, astride > 0 ? astride : 2 * n_v_heads);
}

inline void launch_gdn_norm_gate(const float * o, const float * z, const float * w, float * y,
                                 int n_v_heads, hipStream_t s, float eps = 1e-6f, int nt = 1,
                                 int ostride = 0, int zstride = 0) {
    if (ostride <= 0) ostride = n_v_heads * 128;
    if (zstride <= 0) zstride = ostride;
    k_gdn_norm_gate<128><<<dim3(n_v_heads, nt), WAVE, 0, s>>>(o, z, w, y, eps, ostride, zstride);
}

// The whole step, as a layer issues it: conv over 8192 channels, the L2 norms in place, the delta
// rule for all 32 heads, then the gated norm.  The 4096-wide projections on either side are the
// dense GEMV's job (`launch_gemv_soa_any`), not this file's.
inline void launch_gdn_step_layer(const gdn_shape & G, const float * conv_state,
                                  float * conv_state_out, const float * conv_kernel,
                                  const float * x_qkvz,      // 12288 fp32: the qkvz matmul's row
                                  float * qkv,               // 8192 fp32 scratch
                                  const float * ssm_a, const float * ssm_dt, const float * beta_in,
                                  const float * alpha_in, float * state, float * out, float * z_out,
                                  const float * norm_w, float * gate_scratch, float * beta_scratch,
                                  hipStream_t s) {
    launch_gdn_conv(conv_state, conv_state_out, conv_kernel, x_qkvz, qkv, G.conv_channels(),
                    G.conv_k, s);
    launch_gdn_qk_norm(qkv, G.n_k_heads, s);
    // gate = ssm_a[h] * softplus(alpha[h] + ssm_dt[h]); beta = sigmoid(beta[h]) -- 32 values each
    launch_gdn_gate_beta(gate_scratch, beta_scratch, ssm_a, ssm_dt, alpha_in, beta_in, G.n_v_heads, s);
    launch_gdn_step(state, qkv, qkv + G.key_dim(), qkv + 2 * G.key_dim(), gate_scratch, beta_scratch,
                    out, G.n_v_heads, G.n_k_heads, s);
    launch_gdn_norm_gate(out, x_qkvz + G.z_offset(), norm_w, z_out, G.n_v_heads, s);
}

} // namespace gfx906_qwen4
