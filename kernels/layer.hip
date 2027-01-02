// The decode path that is not a GEMV: rmsnorm+quantise, attention, residual,
// sampler.  P1's "single-GPU runner" needs these before a layer can be composed,
// and each one has to be measured before the layer can claim a breakdown.
//
// Rules from q8_gemv.hip apply here unchanged: never leave a wave before a
// full-mask shuffle, idle lanes take a guarded path and contribute zero, and
// `make smoke` after every change.
//
// Include *after* kernels/q8_gemv.hip: it uses WAVE, wave_sum, wave_max,
// xor_bcast_int and dot8_ilp4 from there.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "gfx906-qwen4/q8.hpp"

namespace gfx906_qwen4 {

// ---------------------------------------------------------------- rmsnorm + Q8
//
// A decode step needs x_hat = x * rsqrt(mean(x^2) + eps) * w, and then the GEMV
// wants it as Q8 SoA (qs[nblk*32], d[nblk]) because that is the layout every
// kernel here reads.  So one launch does both: the wave sums x^2 (wave_sum, 3
// instructions per step), every lane applies the scale to its own blocks, and the
// quantiser is the same one the host uses in pack_q8_soa_row -- same rounding, so
// a device-packed activation matches a host-packed one block for block.
//
// One wave per token; lane l owns K-blocks l, l+64, ...  K <= 2560 in both models,
// i.e. 4 blocks per lane at most, so nothing about this is bandwidth bound: it is
// 2 passes over 10 KB per token plus two wave sums.
template <int NB>
__global__ void k_rmsnorm_q8(const float * __restrict__ x, const float * __restrict__ w,
                             int8_t * __restrict__ qs, __half * __restrict__ d,
                             float eps, int nblk, int ntok) {
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int t = blockIdx.x * (blockDim.x / WAVE) + wave;
    // A wave whose token does not exist clamps to token 0 and skips the stores:
    // the last block has up to 3 idle waves, and this kernel has two wave sums
    // before the write, so the wave may not simply return (the v3 hang rule).
    const bool live = t < ntok;
    x += (size_t)(live ? t : 0) * nblk * QK8_0;

    float ss = 0.f;
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int blk = lane + b * WAVE;
        if (blk >= nblk) continue;
        const float4 * p = reinterpret_cast<const float4 *>(x + blk * QK8_0);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 v = p[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    const float inv = rsqrtf(wave_sum(ss, lane) / (float)(nblk * QK8_0) + eps);

    if (!live) return;                 // all wave sums are done by here
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int blk = lane + b * WAVE;
        if (blk >= nblk) continue;
        float v[QK8_0];
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < QK8_0; ++i) {
            v[i] = x[blk * QK8_0 + i] * inv * w[blk * QK8_0 + i];
            amax = fmaxf(amax, fabsf(v[i]));
        }
        const float dd = amax / 127.f;
        const float rcp = dd != 0.f ? 1.f / dd : 0.f;
        d[blk] = __float2half(dd);
#pragma unroll
        for (int i = 0; i < QK8_0; ++i)
            qs[blk * QK8_0 + i] = (int8_t)lrintf(v[i] * rcp);
    }
}

// One block per token, two lanes per 32-value block (R46).
//
// The kernel above is one wave per token: for the engine's H that is 64 active lanes on a card with
// 240 block slots, 40 values per lane per pass, two passes -- 8.1 us for 20 kB, the worst
// bytes-per-microsecond in the layer after the sampler.  The arithmetic is trivial; the cost is that
// one wave issues its loads 40 values deep and waits.
//
// Here a block of `threads` threads normalises one token: `threads/64` waves, two lanes per Q8 block,
// so each lane handles 16 values (one half-block: four float4 in the sum pass) and the block's
// sum-of-squares is one LDS combine over the waves.  `NB` passes cover NB * (threads/64) * 32 blocks;
// the launcher picks the smallest NB that fits.  Every wave reaches both __syncthreads() (liveness is
// block-uniform, and the idle passes only skip their loads) -- the v3 hang rule.
template <int NB, int BC = 0>
__global__ void k_rmsnorm_q8_block(const float * __restrict__ x, const float * __restrict__ w,
                                   int8_t * __restrict__ qs, __half * __restrict__ d,
                                   float eps, int nblk, int ntok) {
    __shared__ float s_wave[8];
    __shared__ float s_inv;
    const int lane = (int)(threadIdx.x % WAVE);
    const int wave = (int)(threadIdx.x / WAVE);
    const int nwave = (int)(blockDim.x / WAVE);
    const int t = (int)blockIdx.x;
    const bool live = t < ntok;
    x += (size_t)(live ? t : 0) * nblk * QK8_0;

    const int sub = lane & 1;                       // which half of the block this lane owns
    const int per = (WAVE / 2) * nwave;             // blocks per pass over the whole block
    float ss = 0.f;
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int blk = wave * (WAVE / 2) + (lane >> 1) + b * per;
        if (blk >= nblk) continue;
        const float4 * p = reinterpret_cast<const float4 *>(x + (size_t)blk * QK8_0 + sub * 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v = p[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    // both lanes of a pair end up holding the pair's total, so the wave sum double-counts it: half
    // it back (exact -- 0.5 is a power of two) rather than mask lanes.
    ss += xor_bcast(ss, 1);
    const float ws = wave_sum(ss, lane) * 0.5f;
    float tot;
    if (BC == 0) {                        // one thread reduces, everyone reads it back: 2 barriers
        if (lane == 0) s_wave[wave] = ws;
        __syncthreads();
        if (threadIdx.x == 0) {
            float t0 = 0.f;
            for (int k = 0; k < nwave; ++k) t0 += s_wave[k];
            s_inv = rsqrtf(t0 / (float)(nblk * QK8_0) + eps);
        }
        __syncthreads();
        tot = s_inv;
    } else {                              // each wave publishes, every thread reduces: 1 barrier, and
                                          // the same add order as BC == 0 so the bytes cannot differ
        if (lane == 0) s_wave[wave] = ws;
        __syncthreads();
        float t0 = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) t0 += (k < nwave) ? s_wave[k] : 0.f;
        tot = rsqrtf(t0 / (float)(nblk * QK8_0) + eps);
    }
    const float inv = tot;
    if (!live) return;                              // the block is uniform, so this is safe

#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int blk = wave * (WAVE / 2) + (lane >> 1) + b * per;
        if (blk >= nblk) continue;
        const float * xp = x + (size_t)blk * QK8_0 + sub * 16;
        const float * wp = w + (size_t)blk * QK8_0 + sub * 16;
        float v[16];
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = xp[i] * inv * wp[i];
            amax = fmaxf(amax, fabsf(v[i]));
        }
        amax = fmaxf(amax, xor_bcast(amax, 1));     // the block's amax over both halves
        const float dd = amax / 127.f;
        const float rcp = dd != 0.f ? 1.f / dd : 0.f;
        if (sub == 0) d[blk] = __float2half(dd);
        int8_t * q = qs + (size_t)blk * QK8_0 + sub * 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) q[i] = (int8_t)lrintf(v[i] * rcp);
    }
}

// threads must be a multiple of 64 and at most 512 (8 waves of LDS slots).
template <int BC = 0>
inline void launch_rmsnorm_q8_block(const float * x, const float * w, int8_t * qs, __half * d,
                                    float eps, int nblk, int ntok, hipStream_t s, int threads = 256) {
    const int nwave = threads / WAVE;
    if (nwave < 1 || nwave > 8) { fprintf(stderr, "rmsnorm_block: threads %d\n", threads); abort(); }
    const int cover = nwave * (WAVE / 2);
    if (nblk > cover * 4) { fprintf(stderr, "rmsnorm_block: nblk %d > %d\n", nblk, cover * 4); abort(); }
    const int bx = ntok < 1 ? 1 : ntok;
    if (nblk <= cover)          k_rmsnorm_q8_block<1, BC><<<bx, threads, 0, s>>>(x, w, qs, d, eps,
                                                                                 nblk, ntok);
    else if (nblk <= cover * 2) k_rmsnorm_q8_block<2, BC><<<bx, threads, 0, s>>>(x, w, qs, d, eps,
                                                                                 nblk, ntok);
    else                        k_rmsnorm_q8_block<4, BC><<<bx, threads, 0, s>>>(x, w, qs, d, eps,
                                                                                 nblk, ntok);
}

// add + rmsnorm + quantise, one block per token (R47).
//
// R46 made the norm block-wide, and that changed what folding costs: with one block per token the
// phase needs no cross-block combine, so the residual add that feeds it -- 2.8 us of 10240 adds, a
// launch and 20 kB of traffic -- can be folded in without paying the barrier R44 priced at 30 us.
//
//   xout = a + res                          the new residual stream (fp32)
//   qs,d = Q8( rmsnorm(xout) * w )
//
// The fold saves the round trip the two launches make over the residual stream: the add wrote xout
// and the norm read it back.  `KEEP == 1` holds each lane's 16 summed values in registers across the
// barrier instead of re-reading them, which is the difference between one pass over the token and
// two.  `res` and `xout` may alias (a lane only ever reads and writes its own 16 values).
template <int NB, int KEEP>
__global__ void k_rmsnorm_q8_add_block(const float * __restrict__ a, const float * __restrict__ res,
                                      const float * __restrict__ w, float * __restrict__ xout,
                                      int8_t * __restrict__ qs, __half * __restrict__ d, float eps,
                                      int nblk, int ntok) {
    __shared__ float s_wave[8];
    __shared__ float s_inv;
    const int lane = (int)(threadIdx.x % WAVE);
    const int wave = (int)(threadIdx.x / WAVE);
    const int nwave = (int)(blockDim.x / WAVE);
    const int t = (int)blockIdx.x;
    const bool live = t < ntok;
    const size_t off = (size_t)(live ? t : 0) * nblk * QK8_0;
    a += off; res += off; xout += off;

    const int sub = lane & 1;
    const int per = (WAVE / 2) * nwave;             // blocks per pass over the whole block
    float keep[KEEP ? NB * 16 : 1];
    float ss = 0.f;
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int blk = wave * (WAVE / 2) + (lane >> 1) + b * per;
        if (blk >= nblk) continue;
        const size_t o = (size_t)blk * QK8_0 + sub * 16;
        const float4 * ap = reinterpret_cast<const float4 *>(a + o);
        const float4 * rp = reinterpret_cast<const float4 *>(res + o);
        float4 * op = reinterpret_cast<float4 *>(xout + o);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 av = ap[i], rv = rp[i];
            float4 sv;
            sv.x = av.x + rv.x; sv.y = av.y + rv.y; sv.z = av.z + rv.z; sv.w = av.w + rv.w;
            op[i] = sv;
            ss += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
            if (KEEP) {
                keep[b * 16 + i * 4 + 0] = sv.x;
                keep[b * 16 + i * 4 + 1] = sv.y;
                keep[b * 16 + i * 4 + 2] = sv.z;
                keep[b * 16 + i * 4 + 3] = sv.w;
            }
        }
    }
    ss += xor_bcast(ss, 1);
    const float ws = wave_sum(ss, lane) * 0.5f;
    if (lane == 0) s_wave[wave] = ws;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.f;
        for (int k = 0; k < nwave; ++k) tot += s_wave[k];
        s_inv = rsqrtf(tot / (float)(nblk * QK8_0) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    if (!live) return;                              // block-uniform, so this is safe

#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int blk = wave * (WAVE / 2) + (lane >> 1) + b * per;
        if (blk >= nblk) continue;
        const size_t o = (size_t)blk * QK8_0 + sub * 16;
        float v[16];
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float sv = KEEP ? keep[b * 16 + i] : xout[o + i];
            v[i] = sv * inv * w[o + i];
            amax = fmaxf(amax, fabsf(v[i]));
        }
        amax = fmaxf(amax, xor_bcast(amax, 1));
        const float dd = amax / 127.f;
        const float rcp = dd != 0.f ? 1.f / dd : 0.f;
        if (sub == 0) d[blk] = __float2half(dd);
        int8_t * q = qs + (size_t)blk * QK8_0 + sub * 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) q[i] = (int8_t)lrintf(v[i] * rcp);
    }
}

template <int KEEP = 0>
inline void launch_rmsnorm_q8_add_block(const float * a, const float * res, const float * w,
                                        float * xout, int8_t * qs, __half * d, float eps, int nblk,
                                        int ntok, hipStream_t s, int threads = 256) {
    const int nwave = threads / WAVE;
    if (nwave < 1 || nwave > 8) { fprintf(stderr, "rmsnorm_add_block: threads %d\n", threads); abort(); }
    const int cover = nwave * (WAVE / 2);
    if (nblk > cover * 4) { fprintf(stderr, "rmsnorm_add_block: nblk %d > %d\n", nblk, cover * 4); abort(); }
    const int bx = ntok < 1 ? 1 : ntok;
    if (nblk <= cover)
        k_rmsnorm_q8_add_block<1, KEEP><<<bx, threads, 0, s>>>(a, res, w, xout, qs, d, eps, nblk, ntok);
    else if (nblk <= cover * 2)
        k_rmsnorm_q8_add_block<2, KEEP><<<bx, threads, 0, s>>>(a, res, w, xout, qs, d, eps, nblk, ntok);
    else
        k_rmsnorm_q8_add_block<4, KEEP><<<bx, threads, 0, s>>>(a, res, w, xout, qs, d, eps, nblk, ntok);
}

// ------------------------------------------------------------- residual add
// out += residual (fp32).  Trivial, but it is a launch, and launches are 1.6 us
// (MEASUREMENTS R1): the point of measuring it is to know when to fold it.
__global__ void k_residual_add(float * __restrict__ out, const float * __restrict__ res, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] += res[i];
}

// ------------------------------------------------- Q8 attention, one query token
//
// GQA decode: nq query heads over nkv kv heads, head_dim D, T cached cells, K and
// V both Q8 SoA per (kv head, cell, 32-value block).  No mask materialisation: the
// caller decides which cells exist (a sliding window is T = window, a global layer
// is T = context).
//
// Grid: nq * (D/64) blocks of 64 threads.  Block (h, tile) computes 64 of head h's
// output dims:
//   * QK: lane l scores cells l, l+64, ... and writes score[cell] to LDS;
//   * softmax: max and sum are two wave reductions, exp stays in LDS;
//   * PV: lane l owns output dim tile*64 + l and walks all T cells, reading p from
//     LDS (broadcast) and V[cell][dim] as 64 contiguous bytes per instruction.
//
// Both tiles of a head redo the QK pass, i.e. QK costs 2x its necessary work at
// D=128 and 4x at D=256.  That is deliberate for a first kernel -- QK is one V_DOT4
// chain per (cell, block) and the softmax needs the scores in LDS anyway -- but it
// is the first thing to fix if attention ever shows up in a profile (see R10).
//
// Scores are scaled by `scale` (1/sqrt(D) for both models) before the max, so the
// softmax sees the same numbers as the reference.
template <int NB>
__global__ void k_attn_decode_q8(const int8_t * __restrict__ qq, const __half * __restrict__ qd,
                                 const int8_t * __restrict__ kq, const __half * __restrict__ kd,
                                 const int8_t * __restrict__ vq, const __half * __restrict__ vd,
                                 float * __restrict__ out, int nq, int nkv, int T, int nblk,
                                 float scale) {
    extern __shared__ float s_p[];                // T probabilities
    const int lane = threadIdx.x % WAVE;
    const int tiles = (nblk * QK8_0) / 64;
    const int tile = blockIdx.x % tiles;
    const int head = blockIdx.x / tiles;
    const int kv = head / (nq / nkv);
    const int ncell = nblk * QK8_0;               // head_dim

    const int8_t * qh = qq + (size_t)head * nblk * QK8_0;
    const __half * qdh = qd + (size_t)head * nblk;
    const int8_t * kbase = kq + ((size_t)kv * T) * nblk * QK8_0;
    const __half * kdbase = kd + ((size_t)kv * T) * nblk;
    const int8_t * vbase = vq + ((size_t)kv * T) * nblk * QK8_0;
    const __half * vdbase = vd + ((size_t)kv * T) * nblk;

    // ---- QK: my cells
    float mx = -INFINITY;
    for (int c = lane; c < T; c += WAVE) {
        const int8_t * kc = kbase + (size_t)c * nblk * QK8_0;
        const __half * kdc = kdbase + (size_t)c * nblk;
        float acc = 0.f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int4 * ap = reinterpret_cast<const int4 *>(qh + b * QK8_0);
            const int4 * bp = reinterpret_cast<const int4 *>(kc + b * QK8_0);
            const int4 a0 = ap[0], a1 = ap[1], b0 = bp[0], b1 = bp[1];
            const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const int k[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            acc += __half2float(qdh[b]) * __half2float(kdc[b]) * (float)dot8_ilp4(k, a);
        }
        s_p[c] = acc * scale;
        mx = fmaxf(mx, s_p[c]);
    }
    __syncthreads();
    // max over the wave (every lane is live: the cell loop is bounded, not exited)
    const float vmax = wave_max(mx, lane);
    float sum = 0.f;
    for (int c = lane; c < T; c += WAVE) {
        const float e = __expf(s_p[c] - vmax);
        s_p[c] = e;
        sum += e;
    }
    const float inv_sum = 1.f / (wave_sum(sum, lane) + 1e-20f);
    __syncthreads();

    // ---- PV: my output dim
    const int dim = tile * 64 + lane;
    const int vblk = dim / QK8_0;
    const int voff = dim % QK8_0;
    // Four cells in flight: with one wave per block there is no other wave to hide a
    // dependent load behind, so the only lever is ILP inside the lane.
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int c = 0;
    for (; c + 3 < T; c += 4) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int cc = c + u;
            const int8_t * vc = vbase + (size_t)cc * nblk * QK8_0;
            acc[u] += s_p[cc] * __half2float(vdbase[(size_t)cc * nblk + vblk]) *
                      (float)vc[vblk * QK8_0 + voff];
        }
    }
    for (; c < T; ++c) {
        const int8_t * vc = vbase + (size_t)c * nblk * QK8_0;
        acc[0] += s_p[c] * __half2float(vdbase[(size_t)c * nblk + vblk]) *
                  (float)vc[vblk * QK8_0 + voff];
    }
    acc[0] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    out[(size_t)head * ncell + dim] = acc[0] * inv_sum;
}

// --------------------------- Q8 attention, split over the KV (flash-decoding)
//
// R10 measured the single-wave version above at 109 us for 24 heads x 1024 cells,
// 20 GB/s, and the cause was arithmetic: 24 heads x 2 dim tiles is 48 blocks of one
// wave each on a card with 60 CUs and 10 wave slots per CU, so 1% of the wave slots
// are in use and the kernel is one dependent load per lane per cell.  Attention is
// also linear in the context (1024 -> 109 us, 8192 -> 1226), which is the signature
// of a kernel that is parallelism-starved rather than bandwidth-bound (2.2 MB of KV
// at 750 GB/s would be 3 us).
//
// So split the cell range: every block takes T/nsplit cells of one (head, tile) and
// produces the three values an online softmax needs -- chunk max, chunk sum, and the
// unnormalised PV accumulator -- and a second launch combines them in one pass:
//
//     out = sum_c acc_c * exp(m_c - M) / sum_c s_c * exp(m_c - M),  M = max_c m_c
//
// nsplit = 8 turns 48 blocks into 384 (6.4 per CU) and the combine is 2 KB per
// block.  The numerics differ from the single-wave version only by fp32 rounding,
// which is why the reference check runs against both.
template <int NB>
__global__ void k_attn_split_q8(const int8_t * __restrict__ qq, const __half * __restrict__ qd,
                                const int8_t * __restrict__ kq, const __half * __restrict__ kd,
                                const int8_t * __restrict__ vq, const __half * __restrict__ vd,
                                float * __restrict__ pm, float * __restrict__ ps,
                                float * __restrict__ pacc, int nq, int nkv, int T, int nblk,
                                float scale, int nsplit) {
    extern __shared__ float s_p[];                // this chunk's scores
    const int lane = threadIdx.x % WAVE;
    const int tiles = (nblk * QK8_0) / 64;
    const int blk = blockIdx.x;                   // (head * tiles + tile)
    const int chunk = blockIdx.y;
    const int tile = blk % tiles;
    const int head = blk / tiles;
    const int kv = head / (nq / nkv);
    const int ncell = nblk * QK8_0;

    const int per = (T + nsplit - 1) / nsplit;
    const int c0 = chunk * per;
    const int c1 = c0 + per < T ? c0 + per : T;

    const int8_t * qh = qq + (size_t)head * nblk * QK8_0;
    const __half * qdh = qd + (size_t)head * nblk;

    float mx = -INFINITY;
    for (int c = c0 + lane; c < c1; c += WAVE) {
        const int8_t * kc = kq + ((size_t)kv * T + c) * nblk * QK8_0;
        const __half * kdc = kd + ((size_t)kv * T + c) * nblk;
        float acc = 0.f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int4 * ap = reinterpret_cast<const int4 *>(qh + b * QK8_0);
            const int4 * bp = reinterpret_cast<const int4 *>(kc + b * QK8_0);
            const int4 a0 = ap[0], a1 = ap[1], b0 = bp[0], b1 = bp[1];
            const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const int k[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            acc += __half2float(qdh[b]) * __half2float(kdc[b]) * (float)dot8_ilp4(k, a);
        }
        s_p[c - c0] = acc * scale;
        mx = fmaxf(mx, s_p[c - c0]);
    }
    __syncthreads();
    const float m = wave_max(mx, lane);
    float sum = 0.f;
    for (int c = c0 + lane; c < c1; c += WAVE) {
        const float e = __expf(s_p[c - c0] - m);
        s_p[c - c0] = e;
        sum += e;
    }
    const float ssum = wave_sum(sum, lane);
    __syncthreads();

    const int dim = tile * 64 + lane;
    const int vblk = dim / QK8_0;
    const int voff = dim % QK8_0;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int c = c0;
    for (; c + 3 < c1; c += 4) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int cc = c + u;
            const int8_t * vc = vq + ((size_t)kv * T + cc) * nblk * QK8_0;
            acc[u] += s_p[cc - c0] * __half2float(vd[((size_t)kv * T + cc) * nblk + vblk]) *
                      (float)vc[vblk * QK8_0 + voff];
        }
    }
    for (; c < c1; ++c) {
        const int8_t * vc = vq + ((size_t)kv * T + c) * nblk * QK8_0;
        acc[0] += s_p[c - c0] * __half2float(vd[((size_t)kv * T + c) * nblk + vblk]) *
                  (float)vc[vblk * QK8_0 + voff];
    }
    const int slot = blk * nsplit + chunk;
    if (lane == 0) { pm[slot] = m; ps[slot] = ssum; }
    pacc[(size_t)slot * 64 + lane] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
}

// Combine pass: one wave per (head, tile), lane = output dim within the tile.
__global__ void k_attn_combine(float * __restrict__ out, const float * __restrict__ pm,
                               const float * __restrict__ ps, const float * __restrict__ pacc,
                               int ncell, int nsplit) {
    const int lane = threadIdx.x % WAVE;
    const int tiles = ncell / 64;
    const int blk = blockIdx.x;
    const int tile = blk % tiles;
    const int head = blk / tiles;

    float M = -INFINITY;
    for (int q = 0; q < nsplit; ++q) M = fmaxf(M, pm[blk * nsplit + q]);
    float S = 0.f, acc = 0.f;
    for (int q = 0; q < nsplit; ++q) {
        const float w = __expf(pm[blk * nsplit + q] - M);
        S += ps[blk * nsplit + q] * w;
        acc += pacc[(size_t)(blk * nsplit + q) * 64 + lane] * w;
    }
    out[(size_t)head * ncell + tile * 64 + lane] = acc / S;
}

// ----------------------- Q8 attention, split and vectorised (R10's next step)
//
// R10's split fixed the parallelism (48 blocks -> 48 x nsplit) but the scaling said
// the residual cost was per-lane serial work: the PV loop gave a lane one output dim
// and walked every cell, so each cell was a dependent byte load plus arithmetic and
// nothing overlapped.  ~470 cycles per cell with four accumulators in flight.
//
// Here a lane owns *four* dims, which is one 32-bit load out of the V row: 32 lanes
// cover a 128-dim head, so with 64 lanes in a wave two cells are in flight and one
// xor_bcast folds the halves at the end.  Per cell that is 1 load instead of 4 lanes'
// worth of byte loads, and 32 lanes read 128 contiguous bytes instead of 32.
//
// The same kernel takes D=256 (Qwen) as 64 lanes x 1 cell, so `cfl` is 2 or 1 and the
// fold disappears when it is 1.
// ABL is a diagnostic template parameter (R8's discipline, applied here in R27): bit 0 removes the
// PV loop's V read, bit 1 removes the QK dot.  Only bench/r6_layer instantiates it non-zero, and
// the results are timings, not answers.
template <int NB, bool QREG = false, int ABL = 0>
__global__ void k_attn_split4_q8(const int8_t * __restrict__ qq, const __half * __restrict__ qd,
                                 const int8_t * __restrict__ kq, const __half * __restrict__ kd,
                                 const int8_t * __restrict__ vq, const __half * __restrict__ vd,
                                 float * __restrict__ pm, float * __restrict__ ps,
                                 float * __restrict__ pacc, int nq, int nkv, int T, int nblk,
                                 float scale, int nsplit) {
    extern __shared__ float s_p[];                // this chunk's scores
    const int lane = threadIdx.x % WAVE;
    const int chunk = blockIdx.y;
    const int head = blockIdx.x;
    const int kv = head / (nq / nkv);
    const int ncell = nblk * QK8_0;
    const int lpr = ncell / 4;                    // lanes per cell: 32 (D=128), 64 (D=256)
    const int cfl = WAVE / lpr;                   // cells in flight: 2 or 1

    const int per = (T + nsplit - 1) / nsplit;
    const int c0 = chunk * per;
    const int c1 = c0 + per < T ? c0 + per : T;

    const int8_t * qh = qq + (size_t)head * nblk * QK8_0;
    const __half * qdh = qd + (size_t)head * nblk;

    // Q is constant across cells; QREG keeps it in registers instead of re-reading it from L1
    // once per cell per block (R27's ablation).  NB*8 ints: 32 at D=128, 64 at D=256.
    int qr[NB][8];
    float qrs[NB];
    if (QREG) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int4 * ap = reinterpret_cast<const int4 *>(qh + b * QK8_0);
            const int4 a0 = ap[0], a1 = ap[1];
            qr[b][0] = a0.x; qr[b][1] = a0.y; qr[b][2] = a0.z; qr[b][3] = a0.w;
            qr[b][4] = a1.x; qr[b][5] = a1.y; qr[b][6] = a1.z; qr[b][7] = a1.w;
            qrs[b] = __half2float(qdh[b]);
        }
    }
    float mx = -INFINITY;
    for (int c = c0 + lane; c < c1; c += WAVE) {
        const int8_t * kc = kq + ((size_t)kv * T + c) * nblk * QK8_0;
        const __half * kdc = kd + ((size_t)kv * T + c) * nblk;
        float acc = 0.f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int4 * bp = reinterpret_cast<const int4 *>(kc + b * QK8_0);
            const int4 b0 = bp[0], b1 = bp[1];
            const int k[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            int a[8];
            float as;
            if (QREG) {
#pragma unroll
                for (int j = 0; j < 8; ++j) a[j] = qr[b][j];
                as = qrs[b];
            } else {
                const int4 * ap = reinterpret_cast<const int4 *>(qh + b * QK8_0);
                const int4 a0 = ap[0], a1 = ap[1];
                a[0] = a0.x; a[1] = a0.y; a[2] = a0.z; a[3] = a0.w;
                a[4] = a1.x; a[5] = a1.y; a[6] = a1.z; a[7] = a1.w;
                as = __half2float(qdh[b]);
            }
            if (ABL & 2) acc += as * __half2float(kdc[b]);
            else         acc += as * __half2float(kdc[b]) * (float)dot8_ilp4(k, a);
        }
        s_p[c - c0] = acc * scale;
        mx = fmaxf(mx, s_p[c - c0]);
    }
    __syncthreads();
    const float m = wave_max(mx, lane);
    float sum = 0.f;
    for (int c = c0 + lane; c < c1; c += WAVE) {
        const float e = __expf(s_p[c - c0] - m);
        s_p[c - c0] = e;
        sum += e;
    }
    const float ssum = wave_sum(sum, lane);
    __syncthreads();

    // ---- PV: four dims per lane, cfl cells in flight
    const int lrow = lane % lpr;                  // my group of four dims
    const int csub = lane / lpr;                  // which of the cfl cells
    const int d0 = lrow * 4;
    const int vb = d0 / QK8_0;
    const int vo = d0 % QK8_0;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int c = c0 + csub; c < c1; c += cfl) {
        const int8_t * vc = vq + ((size_t)kv * T + c) * nblk * QK8_0;
        const int v = (ABL & 1) ? 0x01010101 : *reinterpret_cast<const int *>(vc + vb * QK8_0 + vo);
        const float w = s_p[c - c0] * ((ABL & 1) ? 1.f : __half2float(vd[((size_t)kv * T + c) * nblk + vb]));
        a0 += w * (float)(int)(signed char)(v & 0xff);
        a1 += w * (float)(int)(signed char)((v >> 8) & 0xff);
        a2 += w * (float)(int)(signed char)((v >> 16) & 0xff);
        a3 += w * (float)(int)(signed char)((v >> 24) & 0xff);
    }
    if (cfl > 1) {                                // fold the cell halves: one exchange
        a0 += xor_bcast(a0, lpr);
        a1 += xor_bcast(a1, lpr);
        a2 += xor_bcast(a2, lpr);
        a3 += xor_bcast(a3, lpr);
    }
    const int slot = head * nsplit + chunk;
    if (lane == 0) { pm[slot] = m; ps[slot] = ssum; }
    if (csub == 0) {
        float * o = pacc + (size_t)slot * ncell + d0;
        o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3;   // four contiguous dims
    }
}

// --------------------------- Q8 attention, the GQA group in one block (R27)
//
// R11 left this at 22 us / 1024 cells and 623 GB/s at 8192, and the note that became a decision
// says why it cannot go further: with 24 query heads over 8 kv heads, three heads share a K/V
// row, and each of them is its own block -- so every K row and every V row is read three times.
// At 256k that is 886 GB/s of *issued* reads against a 557 MB/step HBM footprint, i.e. the kernel
// is limited by the re-reading, not by the memory (R12's 15.7 ms against a 6.2 ms floor).
//
// So one block takes the whole sharing group: `GH` query heads of one kv head, for one chunk of
// the cell range.  Per cell it reads K once and V once and applies them to GH heads, and the
// per-head softmax state and PV accumulators live in registers (GH of each, so GH <= 4).  A group
// wider than GH (Qwen: 24 q / 2 kv = 12 heads) is covered by several blocks in the same launch,
// which still cuts its K/V reads to a third.
//
// Layout and numerics are otherwise identical to k_attn_split4_q8 -- four dims per lane, chunk
// max/sum/unnormalised-PV per head, the same combine kernel -- so the two agree to fp32 rounding
// and the reference check runs against both.
template <int NB, int GH>
__global__ void k_attn_split4g_q8(const int8_t * __restrict__ qq, const __half * __restrict__ qd,
                                  const int8_t * __restrict__ kq, const __half * __restrict__ kd,
                                  const int8_t * __restrict__ vq, const __half * __restrict__ vd,
                                  float * __restrict__ pm, float * __restrict__ ps,
                                  float * __restrict__ pacc, int nq, int nkv, int T, int cstride,
                                  int nblk, float scale, int nsplit, int npair) {
    extern __shared__ float s_p[];                // GH chunks of `per` scores
    const int lane = threadIdx.x % WAVE;
    const int chunk = blockIdx.y;
    const int gh = nq / nkv;                      // query heads per kv head
    const int kv = blockIdx.x / npair;
    const int pair = blockIdx.x % npair;
    const int h0 = kv * gh + pair * GH;
    const int nh = (kv * gh + gh - h0) < GH ? (kv * gh + gh - h0) : GH;   // block-uniform
    const int ncell = nblk * QK8_0;
    const int lpr = ncell / 4;
    const int cfl = WAVE / lpr;

    const int per = (T + nsplit - 1) / nsplit;
    const int c0 = chunk * per;
    const int c1 = c0 + per < T ? c0 + per : T;

    float mx[GH];
#pragma unroll
    for (int i = 0; i < GH; ++i) mx[i] = -INFINITY;

    // ---- QK: my cells, all my heads; K is read once per cell and reused
    // `cstride` is the cache's own cell stride (R115): the cells this query reads are the same ones the
    // KV write put there, so the padded prefix copy the caller used to build is gone.
    for (int c = c0 + lane; c < c1; c += WAVE) {
        const int8_t * kc = kq + ((size_t)kv * cstride + c) * nblk * QK8_0;
        const __half * kdc = kd + ((size_t)kv * cstride + c) * nblk;
        float acc[GH];
#pragma unroll
        for (int i = 0; i < GH; ++i) acc[i] = 0.f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int4 * bp = reinterpret_cast<const int4 *>(kc + b * QK8_0);
            const int4 b0 = bp[0], b1 = bp[1];
            const int k[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            const float ks = __half2float(kdc[b]);
            for (int i = 0; i < GH; ++i) {
                if (i >= nh) break;               // block-uniform
                const int8_t * qh = qq + (size_t)(h0 + i) * nblk * QK8_0;
                const int4 * ap = reinterpret_cast<const int4 *>(qh + b * QK8_0);
                const int4 a0 = ap[0], a1 = ap[1];
                const int q[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                acc[i] += ks * __half2float(qd[(size_t)(h0 + i) * nblk + b]) * (float)dot8_ilp4(k, q);
            }
        }
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
            s_p[i * per + (c - c0)] = acc[i] * scale;
            mx[i] = fmaxf(mx[i], s_p[i * per + (c - c0)]);
        }
    }
    __syncthreads();

    float m[GH], ssum[GH], sum[GH];
#pragma unroll
    for (int i = 0; i < GH; ++i) {
        m[i] = 0.f; ssum[i] = 0.f; sum[i] = 0.f;
        if (i < nh) m[i] = wave_max(mx[i], lane);
    }
    for (int c = c0 + lane; c < c1; c += WAVE) {
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
            const float e = __expf(s_p[i * per + (c - c0)] - m[i]);
            s_p[i * per + (c - c0)] = e;
            sum[i] += e;
        }
    }
#pragma unroll
    for (int i = 0; i < GH; ++i) if (i < nh) ssum[i] = wave_sum(sum[i], lane);
    __syncthreads();

    // ---- PV: four dims per lane, cfl cells in flight, V read once per cell
    const int lrow = lane % lpr;
    const int csub = lane / lpr;
    const int d0 = lrow * 4;
    const int vb = d0 / QK8_0;
    const int vo = d0 % QK8_0;
    float a[GH][4];
    float a2[GH][4];                              // cell-half accumulators, folded at the end
#pragma unroll
    for (int i = 0; i < GH; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) { a[i][j] = 0.f; a2[i][j] = 0.f; }
    // cfl is 1 (D=256) or 2 (D=128); keep both halves in registers so the fold is exact
    for (int c = c0 + csub; c < c1; c += cfl) {
        const int8_t * vc = vq + ((size_t)kv * cstride + c) * nblk * QK8_0;
        const int v = *reinterpret_cast<const int *>(vc + vb * QK8_0 + vo);
        const float vs = __half2float(vd[((size_t)kv * cstride + c) * nblk + vb]);
        const float f0 = (float)(int)(signed char)(v & 0xff) * vs;
        const float f1 = (float)(int)(signed char)((v >> 8) & 0xff) * vs;
        const float f2 = (float)(int)(signed char)((v >> 16) & 0xff) * vs;
        const float f3 = (float)(int)(signed char)((v >> 24) & 0xff) * vs;
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
            const float w = s_p[i * per + (c - c0)];
            a[i][0] += w * f0; a[i][1] += w * f1; a[i][2] += w * f2; a[i][3] += w * f3;
        }
    }
    if (cfl > 1) {
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
#pragma unroll
            for (int j = 0; j < 4; ++j) a[i][j] = a[i][j] + xor_bcast(a[i][j], lpr);
        }
    }
    (void)a2;

    if (csub == 0) {
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
            const int slot = (h0 + i) * nsplit + chunk;
            float * o = pacc + (size_t)slot * ncell + d0;
            o[0] = a[i][0]; o[1] = a[i][1]; o[2] = a[i][2]; o[3] = a[i][3];
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
            const int slot = (h0 + i) * nsplit + chunk;
            pm[slot] = m[i];
            ps[slot] = ssum[i];
        }
    }
}

// --------------------------- the same, one launch for a chunk of tokens (R120)
//
// A prefill chunk is one sequence, so its tokens' *queries* are independent of each other: every cell they
// read was written by the KV-write launch that precedes this one.  Only the cell range differs (token t
// reads `T0 + t` cells), so `blockIdx.z` = the token turns the per-token pair (attention + combine) into
// one launch a layer-chunk.  Two things make this the *same* arithmetic and not a reassociation: each
// block walks the same cells in the same order for the same head pair, and a token's `nsplit` is derived
// from its own `T` with the caller's rule (4 at <= 64 cells, 16 above), so the split layout of a token is
// identical to what `k_attn_split4g_q8` writes for it.
//
// A block whose `chunk >= nsplit` returns before touching its slot: it is block-uniform and comes before
// any wave-wide exchange (PLAN 3.1.1).  A block *inside* nsplit but past T writes the zeros and `-inf` the
// single-token launch writes for it, which is what the combine's weights expect.
//
// Strides: the per-token slices are the caller's own stacks, so `qq/qd` are `G4` values a token, `out` is
// `nq*ncell`, and the three scratch planes are `nq*16` and `nq*16*ncell` (16 = the widest split, so a
// 4-split token stays inside its own slice).
template <int NB, int GH>
__global__ void k_attn_split4g_q8_nt(const int8_t * __restrict__ qq, const __half * __restrict__ qd,
                                     const int8_t * __restrict__ kq, const __half * __restrict__ kd,
                                     const int8_t * __restrict__ vq, const __half * __restrict__ vd,
                                     float * __restrict__ out, float * __restrict__ pm,
                                     float * __restrict__ ps, float * __restrict__ pacc,
                                     int nq, int nkv, int T0, int cstride, int nblk, float scale,
                                     int npair) {
    extern __shared__ float s_p[];                // GH chunks of `per` scores
    const int z = blockIdx.z;                     // the token
    const int T = T0 + z;
    const int nsplit = T <= 64 ? 4 : 16;          // the caller's rule, per token
    const int chunk = blockIdx.y;
    if (chunk >= nsplit) return;                  // block-uniform (blockIdx and the job/split count only)
    const size_t ncell = (size_t)nblk * QK8_0;
    qq   += (size_t)z * (size_t)nq * (size_t)nblk * QK8_0;
    qd   += (size_t)z * (size_t)nq * (size_t)nblk;
    out  += (size_t)z * (size_t)nq * ncell;
    pm   += (size_t)z * (size_t)nq * 16;
    ps   += (size_t)z * (size_t)nq * 16;
    pacc += (size_t)z * (size_t)nq * 16 * ncell;

    const int lane = threadIdx.x % WAVE;
    const int gh = nq / nkv;                      // query heads per kv head
    const int kv = blockIdx.x / npair;
    const int pair = blockIdx.x % npair;
    const int h0 = kv * gh + pair * GH;
    const int nh = (kv * gh + gh - h0) < GH ? (kv * gh + gh - h0) : GH;   // block-uniform
    const int cfl = WAVE / ((int)ncell / 4);

    const int per = (T + nsplit - 1) / nsplit;
    const int c0 = chunk * per;
    const int c1 = c0 + per < T ? c0 + per : T;

    float mx[GH];
#pragma unroll
    for (int i = 0; i < GH; ++i) mx[i] = -INFINITY;

    for (int c = c0 + lane; c < c1; c += WAVE) {
        const int8_t * kc = kq + ((size_t)kv * cstride + c) * nblk * QK8_0;
        const __half * kdc = kd + ((size_t)kv * cstride + c) * nblk;
        float acc[GH];
#pragma unroll
        for (int i = 0; i < GH; ++i) acc[i] = 0.f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int4 * bp = reinterpret_cast<const int4 *>(kc + b * QK8_0);
            const int4 b0 = bp[0], b1 = bp[1];
            const int k[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            const float ks = __half2float(kdc[b]);
            for (int i = 0; i < GH; ++i) {
                if (i >= nh) break;               // block-uniform
                const int8_t * qh = qq + (size_t)(h0 + i) * nblk * QK8_0;
                const int4 * ap = reinterpret_cast<const int4 *>(qh + b * QK8_0);
                const int4 a0 = ap[0], a1 = ap[1];
                const int q[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                acc[i] += ks * __half2float(qd[(size_t)(h0 + i) * nblk + b]) * (float)dot8_ilp4(k, q);
            }
        }
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
            s_p[i * per + (c - c0)] = acc[i] * scale;
            mx[i] = fmaxf(mx[i], s_p[i * per + (c - c0)]);
        }
    }
    __syncthreads();

    float m[GH], ssum[GH], sum[GH];
#pragma unroll
    for (int i = 0; i < GH; ++i) {
        m[i] = 0.f; ssum[i] = 0.f; sum[i] = 0.f;
        if (i < nh) m[i] = wave_max(mx[i], lane);
    }
    for (int c = c0 + lane; c < c1; c += WAVE) {
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
            const float e = __expf(s_p[i * per + (c - c0)] - m[i]);
            s_p[i * per + (c - c0)] = e;
            sum[i] += e;
        }
    }
#pragma unroll
    for (int i = 0; i < GH; ++i) if (i < nh) ssum[i] = wave_sum(sum[i], lane);
    __syncthreads();

    const int lpr = (int)ncell / 4;
    const int lrow = lane % lpr;
    const int csub = lane / lpr;
    const int d0 = lrow * 4;
    const int vb = d0 / QK8_0;
    const int vo = d0 % QK8_0;
    float a[GH][4];
#pragma unroll
    for (int i = 0; i < GH; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) a[i][j] = 0.f;
    for (int c = c0 + csub; c < c1; c += cfl) {
        const int8_t * vc = vq + ((size_t)kv * cstride + c) * nblk * QK8_0;
        const int v = *reinterpret_cast<const int *>(vc + vb * QK8_0 + vo);
        const float vs = __half2float(vd[((size_t)kv * cstride + c) * nblk + vb]);
        const float f0 = (float)(int)(signed char)(v & 0xff) * vs;
        const float f1 = (float)(int)(signed char)((v >> 8) & 0xff) * vs;
        const float f2 = (float)(int)(signed char)((v >> 16) & 0xff) * vs;
        const float f3 = (float)(int)(signed char)((v >> 24) & 0xff) * vs;
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
            const float w = s_p[i * per + (c - c0)];
            a[i][0] += w * f0; a[i][1] += w * f1; a[i][2] += w * f2; a[i][3] += w * f3;
        }
    }
    if (cfl > 1) {
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
#pragma unroll
            for (int j = 0; j < 4; ++j) a[i][j] = a[i][j] + xor_bcast(a[i][j], lpr);
        }
    }

    if (csub == 0) {
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
            const int slot = (h0 + i) * nsplit + chunk;
            float * o = pacc + (size_t)slot * ncell + d0;
            o[0] = a[i][0]; o[1] = a[i][1]; o[2] = a[i][2]; o[3] = a[i][3];
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
            const int slot = (h0 + i) * nsplit + chunk;
            pm[slot] = m[i];
            ps[slot] = ssum[i];
        }
    }
}

// R135: gathered variant of `k_attn_split4g_q8_nt_sel` -- each token reads the 2048 cells of its top-512
// indexer blocks plus the `(pos+1)&3` unpooled tail cells, in the order the selection lists them.  Fixed
// 16 splits (only called above 2048 cells, where the caller's rule is already 16).
template <int NB, int GH>
__global__ void k_attn_split4g_q8_nt_sel(const int8_t * __restrict__ qq, const __half * __restrict__ qd,
                                         const int8_t * __restrict__ kq, const __half * __restrict__ kd,
                                         const int8_t * __restrict__ vq, const __half * __restrict__ vd,
                                         float * __restrict__ out, float * __restrict__ pm,
                                         float * __restrict__ ps, float * __restrict__ pacc,
                                         const int * __restrict__ sel, int sel_stride,
                                         int nq, int nkv, int T0, int cstride, int nblk, float scale,
                                         int npair) {
    extern __shared__ float s_p[];
    const int z = blockIdx.z;
    const int pos = T0 + z;
    const int nsel = 2048 + ((pos + 1) & 3);
    const int chunk = blockIdx.y;
    if (chunk >= 16) return;
    const size_t ncell = (size_t)nblk * QK8_0;
    qq   += (size_t)z * (size_t)nq * (size_t)nblk * QK8_0;
    qd   += (size_t)z * (size_t)nq * (size_t)nblk;
    out  += (size_t)z * (size_t)nq * ncell;
    pm   += (size_t)z * (size_t)nq * 16;
    ps   += (size_t)z * (size_t)nq * 16;
    pacc += (size_t)z * (size_t)nq * 16 * ncell;
    const int * selz = sel + (size_t)z * (size_t)sel_stride;

    const int lane = (int)(threadIdx.x % WAVE);
    const int gh = nq / nkv;
    const int kv = (int)blockIdx.x / npair;
    const int pair = (int)blockIdx.x % npair;
    const int h0 = kv * gh + pair * GH;
    const int nh = (kv * gh + gh - h0) < GH ? (kv * gh + gh - h0) : GH;
    const int cfl = WAVE / ((int)ncell / 4);
    const int per = (nsel + 15) / 16;
    const int c0 = chunk * per;
    const int c1 = c0 + per < nsel ? c0 + per : nsel;

    float mx[GH];
#pragma unroll
    for (int i = 0; i < GH; ++i) mx[i] = -INFINITY;
    for (int ci = c0 + lane; ci < c1; ci += WAVE) {
        const int c = selz[ci];
        const int8_t * kc = kq + ((size_t)kv * cstride + c) * nblk * QK8_0;
        const __half * kdc = kd + ((size_t)kv * cstride + c) * nblk;
        float acc[GH];
#pragma unroll
        for (int i = 0; i < GH; ++i) acc[i] = 0.f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int4 * bp = reinterpret_cast<const int4 *>(kc + b * QK8_0);
            const int4 b0 = bp[0], b1 = bp[1];
            const int k[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            const float ks = __half2float(kdc[b]);
            for (int i = 0; i < GH; ++i) {
                if (i >= nh) break;
                const int8_t * qh = qq + (size_t)(h0 + i) * nblk * QK8_0;
                const int4 * ap = reinterpret_cast<const int4 *>(qh + b * QK8_0);
                const int4 a0 = ap[0], a1 = ap[1];
                const int q[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                acc[i] += ks * __half2float(qd[(size_t)(h0 + i) * nblk + b]) * (float)dot8_ilp4(k, q);
            }
        }
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
            s_p[i * per + (ci - c0)] = acc[i] * scale;
            mx[i] = fmaxf(mx[i], s_p[i * per + (ci - c0)]);
        }
    }
    __syncthreads();
    float m[GH], ssum[GH], sum[GH];
#pragma unroll
    for (int i = 0; i < GH; ++i) {
        m[i] = 0.f; ssum[i] = 0.f; sum[i] = 0.f;
        if (i < nh) m[i] = wave_max(mx[i], lane);
    }
    for (int ci = c0 + lane; ci < c1; ci += WAVE) {
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
            const float e = __expf(s_p[i * per + (ci - c0)] - m[i]);
            s_p[i * per + (ci - c0)] = e;
            sum[i] += e;
        }
    }
#pragma unroll
    for (int i = 0; i < GH; ++i) if (i < nh) ssum[i] = wave_sum(sum[i], lane);
    __syncthreads();
    const int lpr = (int)ncell / 4;
    const int lrow = lane % lpr;
    const int csub = lane / lpr;
    const int d0 = lrow * 4;
    const int vb = d0 / QK8_0;
    const int vo = d0 % QK8_0;
    float a[GH][4];
#pragma unroll
    for (int i = 0; i < GH; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) a[i][j] = 0.f;
    // R159: the cell loop is a dependent chain of 129 global V loads per lane at one wave a CU.
    // Prefetch four cells before the four in-order accumulations; same ci order and same adds.
    int ci = c0 + csub;
    for (; ci + 7 * cfl < c1; ci += 8 * cfl) {
        int vv[8];
        float vss[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = selz[ci + k * cfl];
            const int8_t * vc = vq + ((size_t)kv * cstride + c) * nblk * QK8_0;
            vv[k] = *reinterpret_cast<const int *>(vc + vb * QK8_0 + vo);
            vss[k] = __half2float(vd[((size_t)kv * cstride + c) * nblk + vb]);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int v = vv[k];
            const float vs = vss[k];
            const float f0 = (float)(int)(signed char)(v & 0xff) * vs;
            const float f1 = (float)(int)(signed char)((v >> 8) & 0xff) * vs;
            const float f2 = (float)(int)(signed char)((v >> 16) & 0xff) * vs;
            const float f3 = (float)(int)(signed char)((v >> 24) & 0xff) * vs;
#pragma unroll
            for (int i = 0; i < GH; ++i) {
                if (i >= nh) break;
                const float w = s_p[i * per + (ci + k * cfl - c0)];
                a[i][0] += w * f0; a[i][1] += w * f1; a[i][2] += w * f2; a[i][3] += w * f3;
            }
        }
    }
    for (; ci < c1; ci += cfl) {
        const int c = selz[ci];
        const int8_t * vc = vq + ((size_t)kv * cstride + c) * nblk * QK8_0;
        const int v = *reinterpret_cast<const int *>(vc + vb * QK8_0 + vo);
        const float vs = __half2float(vd[((size_t)kv * cstride + c) * nblk + vb]);
        const float f0 = (float)(int)(signed char)(v & 0xff) * vs;
        const float f1 = (float)(int)(signed char)((v >> 8) & 0xff) * vs;
        const float f2 = (float)(int)(signed char)((v >> 16) & 0xff) * vs;
        const float f3 = (float)(int)(signed char)((v >> 24) & 0xff) * vs;
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
            const float w = s_p[i * per + (ci - c0)];
            a[i][0] += w * f0; a[i][1] += w * f1; a[i][2] += w * f2; a[i][3] += w * f3;
        }
    }
    if (cfl > 1) {
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
#pragma unroll
            for (int j = 0; j < 4; ++j) a[i][j] = a[i][j] + xor_bcast(a[i][j], lpr);
        }
    }
    if (csub == 0) {
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
            const int slot = (h0 + i) * 16 + chunk;
            float * o = pacc + (size_t)slot * ncell + d0;
            o[0] = a[i][0]; o[1] = a[i][1]; o[2] = a[i][2]; o[3] = a[i][3];
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < GH; ++i) {
            if (i >= nh) break;
            const int slot = (h0 + i) * 16 + chunk;
            pm[slot] = m[i];
            ps[slot] = ssum[i];
        }
    }
}

// the chunk's combine: `blockIdx.y` = the token, one block a head, same weights as k_attn_combine4
__global__ void k_attn_combine4_nt(float * __restrict__ out, const float * __restrict__ pm,
                                   const float * __restrict__ ps, const float * __restrict__ pacc,
                                   int nq, int ncell, int T0) {
    const int z = blockIdx.y;
    const int T = T0 + z;
    const int nsplit = T <= 64 ? 4 : 16;
    const int lane = threadIdx.x % WAVE;
    const int lpr = ncell / 4;
    const int csub = lane / lpr;
    if (csub) return;
    const int head = blockIdx.x;
    const int d0 = (lane % lpr) * 4;
    out  += (size_t)z * (size_t)nq * ncell;
    pm   += (size_t)z * (size_t)nq * 16;
    ps   += (size_t)z * (size_t)nq * 16;
    pacc += (size_t)z * (size_t)nq * 16 * ncell;

    float M = -INFINITY;
    for (int q = 0; q < nsplit; ++q) M = fmaxf(M, pm[head * nsplit + q]);
    float S = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int q = 0; q < nsplit; ++q) {
        const float w = __expf(pm[head * nsplit + q] - M);
        S += ps[head * nsplit + q] * w;
        const float * p = pacc + (size_t)(head * nsplit + q) * ncell + d0;
        a0 += p[0] * w; a1 += p[1] * w; a2 += p[2] * w; a3 += p[3] * w;
    }
    float * o = out + (size_t)head * ncell + d0;
    o[0] = a0 / S; o[1] = a1 / S; o[2] = a2 / S; o[3] = a3 / S;
}

// Combine, four dims per lane: same online-softmax weights as k_attn_combine.
__global__ void k_attn_combine4(float * __restrict__ out, const float * __restrict__ pm,
                                const float * __restrict__ ps, const float * __restrict__ pacc,
                                int ncell, int nsplit) {
    const int lane = threadIdx.x % WAVE;
    const int lpr = ncell / 4;
    const int csub = lane / lpr;
    if (csub) return;                            // the four-dim split uses lpr lanes
    const int head = blockIdx.x;
    const int d0 = (lane % lpr) * 4;

    float M = -INFINITY;
    for (int q = 0; q < nsplit; ++q) M = fmaxf(M, pm[head * nsplit + q]);
    float S = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int q = 0; q < nsplit; ++q) {
        const float w = __expf(pm[head * nsplit + q] - M);
        S += ps[head * nsplit + q] * w;
        const float * p = pacc + (size_t)(head * nsplit + q) * ncell + d0;
        a0 += p[0] * w; a1 += p[1] * w; a2 += p[2] * w; a3 += p[3] * w;
    }
    float * o = out + (size_t)head * ncell + d0;
    o[0] = a0 / S; o[1] = a1 / S; o[2] = a2 / S; o[3] = a3 / S;
}

// ------------------------------------------------------------- router: top-k
//
// PLAN 3.7 lists `router_topk` as one kernel: the router GEMV is an ordinary dense
// GEMV (measured with the rest), so what is left is the selection -- sigmoid, then
// the k largest experts out of nexp (128 for Mini, 512 for Qwen).
//
// One wave per token, and nexp/64 scores per lane in registers (8 at nexp 512).  The
// top-k is k rounds of (max, argmax): one `wave_max` plus one `xor_bcast_int`
// min-index reduce per round, then the winner's slot is masked to -inf.  k is 8 or 10,
// so ~20 reductions of 6 steps; a sort is more code for the same k out of 512, and a
// radix top-k only pays at k >> 32.
//
// The chosen experts are written as `int2 (expert, token)` -- the same `assign` array
// `k_gemv_moe_union` consumes -- plus the scores, unnormalised; the caller divides by
// their sum.
// The selection itself, so the fused router (R39) and the standalone kernel run the *same* code:
// same tie-break, same order of rounds, same assign layout.  One wave, all lanes live.
template <int PER, bool BALLOT = false>
__device__ inline void router_topk_body(const float * __restrict__ logits, int2 * __restrict__ assign,
                                        float * __restrict__ weight, int nexp, int k, int t) {
    // R113: `t` addresses the token in a stacked launch (the fused router passes 0).  Until then every
    // caller launched one block, where the offset is invisible and the multi-row launch would have had
    // every token write the first token's picks.
    logits += (size_t)t * nexp; assign += (size_t)t * k; weight += (size_t)t * k;
    const int lane = threadIdx.x % WAVE;
    float sc[PER];
    int idx[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int e = lane + i * WAVE;
        idx[i] = e;
        sc[i] = (e < nexp) ? 1.f / (1.f + __expf(-logits[e])) : -INFINITY;   // sigmoid
    }
    for (int r = 0; r < k; ++r) {
        float bv = -INFINITY;
        int bi = -1;
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            // highest score, lowest expert index on a tie
            if (sc[i] > bv || (sc[i] == bv && idx[i] >= 0 && (bi < 0 || idx[i] < bi))) { bv = sc[i]; bi = idx[i]; }
        }
        const float vmax = wave_max(bv, lane);
        int cand;
        if (BALLOT) {
            // The winning *lane* is one ballot away, so the 6-step index butterfly is only needed
            // when two lanes hold the same float -- which sigmoid outputs do only if two logits are
            // bit-identical.  Both arms stay, because whether this wins is a measurement (R39).
            const unsigned long long m = __ballot(bv == vmax);
            const int cnt = __builtin_popcountll(m);
            const int win = __builtin_ffsll((long long)m) - 1;
            const int wbi = __builtin_amdgcn_ds_bpermute((win < 0 ? 0 : win) * 4, bi);   // all lanes
            if (cnt <= 1) {
                // `cand` has to be **wave-uniform**: the clearing loop below uses it on every lane,
                // and a lane left holding INT_MAX would not clear the winner, so the next round
                // would pick it again (9 of 10 slots wrong, measured).  `wbi` is broadcast to all
                // lanes by the ds_bpermute, so everyone gets the same answer.
                cand = m ? wbi : INT_MAX;
            } else {
                cand = (bv == vmax) ? bi : INT_MAX;
                for (int off = WAVE / 2; off > 0; off >>= 1) {
                    const int o = xor_bcast_int(cand, off);
                    cand = o < cand ? o : cand;
                }
            }
        } else {
            cand = (bv == vmax) ? bi : INT_MAX;
            for (int off = WAVE / 2; off > 0; off >>= 1) {
                const int o = xor_bcast_int(cand, off);
                cand = o < cand ? o : cand;
            }
        }
        if (lane == 0 && cand < INT_MAX) {
            assign[r] = make_int2(cand, t);
            weight[r] = vmax;
        }
        // consume it: cand is wave-uniform, so every lane clears the same expert
#pragma unroll
        for (int i = 0; i < PER; ++i)
            if (idx[i] == cand) sc[i] = -INFINITY;
    }
}

template <int PER, bool BALLOT>
__global__ void k_router_topk(const float * __restrict__ logits, int2 * __restrict__ assign,
                              float * __restrict__ weight, int nexp, int k, int t) {
    (void)t;
    router_topk_body<PER, BALLOT>(logits, assign, weight, nexp, k, (int)blockIdx.x);
}

template <bool BALLOT>
inline void launch_router_topk_v(const float * logits, int2 * assign, float * weight, int nexp, int k,
                                 int ntok, hipStream_t s) {
    if (nexp > 512) { fprintf(stderr, "router: nexp %d > 512\n", nexp); abort(); }
    switch (nexp) {
        case 128: k_router_topk<2, BALLOT><<<ntok, 64, 0, s>>>(logits, assign, weight, nexp, k, 0); break;
        default:  k_router_topk<8, BALLOT><<<ntok, 64, 0, s>>>(logits, assign, weight, nexp, k, 0); break;
    }
}

// ---------------------------------------- the hyper-connection mixer's tail (R88)
// `raw[260] -> lo[256] = silu(raw/NHC)`, `inj[NHC] = raw[256+h]/NHC`, i.e. `hc_tail` in the runner.  It is
// six lines of host math behind a sync and two copies, and the block does it **twice** -- once for the
// attention half's mixer and once for the FFN's -- so it is 80 round trips a token for 1.2 kB of
// arithmetic.  Same caveat as (R87): `expf`'s last bit, and `lo` is then packed to Q8.
__global__ void k_hc_tail(const float * __restrict__ raw, float * __restrict__ lo,
                          float * __restrict__ inj, int n, int nhc) {
    const int t = (int)blockIdx.y;                     // R112: the token of the chunk
    raw += (size_t)t * (size_t)(n + nhc); lo += (size_t)t * (size_t)n; inj += (size_t)t * (size_t)nhc;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = raw[i] / (float)nhc;
        lo[i] = v / (1.f + expf(-v));
    }
    if (i < nhc) inj[i] = raw[n + i] / (float)nhc;
}

inline void launch_hc_tail(const float * raw, float * lo, float * inj, int n, int nhc, hipStream_t s,
                           int ntok = 1) {
    const int threads = 256;
    k_hc_tail<<<dim3((n + threads - 1) / threads, ntok), threads, 0, s>>>(raw, lo, inj, n, nhc);
}

// ---------------------------------------- the shared expert's last two host steps (R87)
// After the shared expert's down projection the host does two things a kernel can do: `sig` is the
// sigmoid of the coefficient row's third value, and the block's FFN output is
// `moe + shared * sig`.  Both are float in the host path (R82/R83), so the only thing that moves is
// `expf`'s last bit -- the same caveat the swiglu carries (R83).
__global__ void k_ffn_shared(const float * __restrict__ moe, const float * __restrict__ shared,
                             const float * __restrict__ coef, float * __restrict__ out, int n) {
    const int t = (int)blockIdx.y;                 // R113: the chunk's token
    moe += (size_t)t * n; shared += (size_t)t * n; out += (size_t)t * n; coef += (size_t)t;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float s = 1.f / (1.f + expf(-coef[0]));
    if (i < n) out[i] = moe[i] + shared[i] * s;
}

inline void launch_ffn_shared(const float * moe, const float * shared, const float * coef, float * out,
                              int n, hipStream_t s, int ntok = 1) {
    k_ffn_shared<<<dim3((n + 255) / 256, ntok), 256, 0, s>>>(moe, shared, coef, out, n);
}

// ---------------------------------------------------------------- MoE setup (R86)
//
// The routed FFN's host side, moved onto the device.  The router already computes its logits and its top-k
// on the device (`launch_router_topk`), and everything the union kernels and the combine then need is a
// function of those two arrays plus the block's arena slot map:
//
//   gate|up assignments  (slot_of[expert], 0)      -- one activation row, every assignment
//   down assignments     (slot_of[expert], rank)   -- the rank is which slot's swiglu row to read
//   weights              (p / sum) / s8            -- p = exp(lg - max lg) over all experts, s8 = the
//                                                     pick sum, i.e. exactly the host's two divisions (R80
//                                                     pins the combine's order, so the weights are not
//                                                     renormalised any other way)
//
// With a fully resident arena this removes the router's 1 KB device-to-host copy, the 256 `exp` calls and
// the two assignment copies from the token -- the host never learns which experts were picked.  The
// arithmetic is the host's, in double, including the max over *all* experts (which does not cancel to the
// last bit if it is taken over the eight picks instead).
//
// **The slot map is the precondition**: `slot_of[e] < 0` means the arena does not hold expert e, and this
// kernel cannot gather.  The caller checks residency on the host and takes the host path when a pick
// could miss; the kernel therefore never sees a -1 (it would write a bad assignment, not a wrong answer,
// which is exactly the kind of failure that hides).
__global__ void k_moe_setup(const float * __restrict__ logits, const int2 * __restrict__ assign,
                            const int * __restrict__ slot_of, int2 * __restrict__ as_g,
                            int2 * __restrict__ as_d, float * __restrict__ weight, int nexp, int k) {
    extern __shared__ double smoe[];                // [blockDim] scratch + [blockDim] p
    double * red = smoe;
    double * pe = smoe + blockDim.x;
    const int i = threadIdx.x;
    // R113: `blockIdx.x` is the chunk's token, so one launch serves the whole chunk and the assignment
    // arrays are stacked: `as_g.y` is the token (which *is* the activation row in the stacked pack) and
    // `as_d.y` is the assignment index (which is the row of the stacked swiglu).  That is the same
    // convention the single-token chain used with t = 0, so nothing downstream changes.
    const int tok = (int)blockIdx.x;
    logits += (size_t)tok * nexp; assign += (size_t)tok * k;
    as_g += (size_t)tok * k; as_d += (size_t)tok * k; weight += (size_t)tok * k;

    double mx = -1e300;
    for (int e = i; e < nexp; e += blockDim.x) mx = fmax(mx, (double)logits[e]);
    red[i] = mx;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (i < s) red[i] = fmax(red[i], red[i + s]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();

    double p = 0.0;
    for (int e = i; e < nexp; e += blockDim.x) {
        const double v = exp((double)logits[e] - mx);
        pe[e] = v;
        p += v;
    }
    red[i] = p;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (i < s) red[i] += red[i + s];
        __syncthreads();
    }
    const double sum = red[0];
    __syncthreads();                                // pe[] is stable from here

    if (i < k) {
        const int e = assign[i].x;
        const int sl = slot_of[e];
        as_g[i] = make_int2(sl, tok);
        as_d[i] = make_int2(sl, tok * k + i);
    }
    __syncthreads();
    if (i == 0) {
        double s8 = 0.0;
        for (int r = 0; r < k; ++r) s8 += pe[assign[r].x] / sum;
        for (int r = 0; r < k; ++r)
            weight[r] = (float)((pe[assign[r].x] / sum) / s8);
    }
}

inline void launch_moe_setup(const float * logits, const int2 * assign, const int * slot_of,
                             int2 * as_g, int2 * as_d, float * weight, int nexp, int k, hipStream_t s,
                             int ntok = 1) {
    const int threads = 256;
    k_moe_setup<<<ntok, threads, 2 * threads * sizeof(double), s>>>(logits, assign, slot_of, as_g, as_d,
                                                                   weight, nexp, k);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  moe_setup failed: %s\n", hipGetErrorString(e));
}

// R159: single-token router top-k + MoE setup in one launch.  `k_router_topk` (64 threads) and
// `k_moe_setup` (256 threads) are consecutive and both one block a token; keeping wave 0 on the top-k
// and all 256 threads on the setup (same thread/reduction mapping as the two separate kernels) removes
// 40 launches a token with identical arithmetic and assignment tables.
// R160: warp-shuffle bitonic sort for the router's 256 sigmoid keys.  Each of the four wave64s
// sorts its 64 keys with shfl_xor (no shared traffic), publishes its top 16 into `cand`, and wave 0
// sorts the 64 candidates the same way.  The top-16 from each wave contains the global top-16, so
// this is exact for k <= 16; k > 16 falls back to the shared-memory sort above.
__device__ inline unsigned long long shfl_xor64(unsigned long long v, int mask) {
    unsigned lo = (unsigned)(v & 0xffffffffu), hi = (unsigned)(v >> 32);
    lo = __shfl_xor(lo, mask);
    hi = __shfl_xor(hi, mask);
    return ((unsigned long long)hi << 32) | lo;
}
__device__ inline void bitonic64(unsigned long long &key, int lane) {
#pragma unroll
    for (int size = 2; size <= 64; size <<= 1) {
        const bool desc = ((lane & size) == 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const unsigned long long o = shfl_xor64(key, stride);
            const bool lower = ((lane & stride) == 0);
            const bool take_max = (desc == lower);
            key = take_max ? (key > o ? key : o) : (key < o ? key : o);
        }
    }
}

__device__ int g_r162_sd_ctr = 0;
__device__ int g_r162_sd_flag = 0;
__device__ int g_r162_sd_task = 0;

template <int PER, bool BALLOT>
__global__ void k_router_topk_setup(const float * __restrict__ logits, int2 * __restrict__ assign,
                                    float * __restrict__ rweight, const int * __restrict__ slot_of,
                                    int2 * __restrict__ as_g, int2 * __restrict__ as_d,
                                    float * __restrict__ weight, int nexp, int k,
                                    const float * __restrict__ sh_g = nullptr,
                                    const float * __restrict__ sh_u = nullptr,
                                    int8_t * __restrict__ sh_qs = nullptr,
                                    __half * __restrict__ sh_d = nullptr, int sh_nblk = 0,
                                    const int8_t * __restrict__ sd_wq = nullptr,
                                    const __half * __restrict__ sd_wd = nullptr,
                                    int8_t * __restrict__ sd_aq = nullptr,
                                    __half * __restrict__ sd_ad = nullptr,
                                    float * __restrict__ sd_out = nullptr,
                                    int sd_rows = 0, int sd_nblk = 0, int gen = 0,
                                    int task_base = 0) {
    extern __shared__ double smoe[];
    double * red = smoe;
    double * pe = smoe + blockDim.x;
    const int i = threadIdx.x;
    const int sw_blocks = (sh_nblk > 0) ? 1 + (sh_nblk + 3) / 4 : 1;
    // R162: append the shared-expert down GEMV (LPR16 narrow shape, K=512) to the same grid.
    // Those blocks wait only on the swiglu flag, so they overlap the router block's remaining work
    // instead of waiting for the whole kernel to finish; row arithmetic is k_gemv_q8s_narrow<1,16>.
    // Deadlock-free swiglu queue: every non-router block claims at most one swiglu task, so the
    // work is done no matter which block IDs the scheduler runs first.  The counters are monotonic
    // (host passes the claim base; the done counter is mod `sw_tasks`), so no reset race.
    const int sw_tasks = sw_blocks - 1;
    const bool do_sd = sd_wq && (int)blockIdx.x >= sw_blocks;
    if (sd_wq && (int)blockIdx.x > 0) {
        __shared__ int stask;
        if (i == 0) stask = atomicAdd(&g_r162_sd_task, 1) - task_base;
        __syncthreads();
        const int task = stask;
        if (task < sw_tasks) {
            if (i < 128) {
                const int blk = task * 4 + (i >> 5);
                const int el = i & 31;
                if (blk < sh_nblk) {
                    const int idx = blk * QK8_0 + el;
                    const float x = sh_g[idx];
                    const float v = (x / (1.f + expf(-x))) * sh_u[idx];
                    float amax = fabsf(v);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
                    const float dd = amax / 127.f;
                    const float rcp = dd != 0.f ? 1.f / dd : 0.f;
                    sh_qs[idx] = (int8_t)lrintf(v * rcp);
                    if (el == 0) sh_d[blk] = __float2half(dd);
                }
            }
            __syncthreads();
            __threadfence();
            if (i == 0) {
                const int done = atomicAdd(&g_r162_sd_ctr, 1);
                if ((done % sw_tasks) == sw_tasks - 1) {
                    __threadfence();
                    g_r162_sd_flag = gen;
                }
            }
        }
        if (!do_sd) return;
    }
    if (do_sd) {
        const int b0 = (int)blockIdx.x - sw_blocks;
        if (i == 0) {
            // R162: no swiglu worker blocks (sh_nblk == 0) means no producer; never spin forever.
            while (sw_tasks > 0 && atomicAdd(&g_r162_sd_flag, 0) != gen) {}
            __threadfence();
        }
        __syncthreads();
        constexpr int LPR = 16;
        const int lane = (int)(threadIdx.x % WAVE);
        const int wave = (int)(threadIdx.x / WAVE);
        const int nwave = (int)(blockDim.x / WAVE);
        const int me = lane % LPR;
        const int grp = lane / LPR;
        const bool ok = me < sd_nblk;
        int a[8];
        float as;
        if (ok) {
            const int4 * ap = reinterpret_cast<const int4 *>(sd_aq) + 2 * me;
            const int4 a0 = ap[0], a1 = ap[1];
            a[0] = a0.x; a[1] = a0.y; a[2] = a0.z; a[3] = a0.w;
            a[4] = a1.x; a[5] = a1.y; a[6] = a1.z; a[7] = a1.w;
            as = __half2float(sd_ad[me]);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) a[j] = 0;
            as = 0.f;
        }
        const int sd_blocks = (int)gridDim.x - sw_blocks;
        const int RW = WAVE / LPR;
        const int stride = sd_blocks * nwave * RW;
        const int base0 = (b0 * nwave + wave) * RW;
        for (int base = base0; base < sd_rows; base += stride) {
            const int want = base + grp;
            const int row = want < sd_rows ? want : sd_rows - 1;
            float acc = 0.f;
            if (ok) {
                const int4 * wp = reinterpret_cast<const int4 *>(sd_wq + (size_t)row * sd_nblk * 32);
                const int4 w0 = wp[me], w1 = wp[sd_nblk + me];
                const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const float wscale = __half2float(sd_wd[(size_t)row * sd_nblk + me]);
                acc = wscale * as * (float)dot8_ilp4(w, a);
            }
            float v = acc;
#pragma unroll
            for (int off = LPR / 2; off > 0; off >>= 1) v += xor_bcast(v, off);
            if (me == 0 && want < sd_rows) sd_out[row] = v;
        }
        return;
    }
    // R162: the shared-expert swiglu + Q8 pack is independent of the router top-k; run it on
    // extra blocks (four Q8 blocks a block, 128 values) alongside the router instead of two
    // serial passes in the router's single block.  Per-value arithmetic and the 32-lane amax
    // reduction are unchanged.
    if (sd_wq) { if ((int)blockIdx.x > 0) return; }
    if ((int)blockIdx.x > 0) {
        const int sb = (int)blockIdx.x - 1;
        if (i < 128) {
            const int blk = sb * 4 + (i >> 5);
            const int el = i & 31;
            if (blk < sh_nblk) {
                const int idx = blk * QK8_0 + el;
                const float x = sh_g[idx];
                const float v = (x / (1.f + expf(-x))) * sh_u[idx];
                float amax = fabsf(v);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
                const float dd = amax / 127.f;
                const float rcp = dd != 0.f ? 1.f / dd : 0.f;
                sh_qs[idx] = (int8_t)lrintf(v * rcp);
                if (el == 0) sh_d[blk] = __float2half(dd);
            }
        }
        return;
    }
    // R159: sort the 256 keys bitonically instead of one wave doing 8 serial max+ballot rounds.
    // R160: do the two sorts with shfl_xor in registers (5.3 us vs 9.9 us in shared memory).
    __shared__ unsigned long long sk[256];
    __shared__ unsigned long long cand[64];
    {
        unsigned long long key = 0;
        if (i < nexp) {
            const float sc = 1.f / (1.f + __expf(-logits[i]));
            key = ((unsigned long long)__float_as_uint(sc) << 32) | (unsigned)(~i);
        }
        if (k <= 16) {
            const int lane = i & 63;
            const int wave = i >> 6;
            bitonic64(key, lane);
            if (lane < 16) cand[wave * 16 + lane] = key;
            __syncthreads();
            if (wave == 0) {
                unsigned long long kk = cand[lane];
                bitonic64(kk, lane);
                if (lane < k) {
                    assign[lane] = make_int2((int)(~(unsigned)(kk & 0xffffffffu)), 0);
                    rweight[lane] = __uint_as_float((unsigned)(kk >> 32));
                }
            }
        } else {
            sk[i] = key;
            __syncthreads();
            for (int kk = 2; kk <= 256; kk <<= 1) {
                for (int j = kk >> 1; j > 0; j >>= 1) {
                    if (j >= WAVE) __syncthreads();
                    const int ixj = i ^ j;
                    if (ixj > i && ixj < 256) {
                        const bool desc = (i & kk) == 0;
                        const unsigned long long a = sk[i], b = sk[ixj];
                        if ((a > b) != desc) { sk[i] = b; sk[ixj] = a; }
                    }
                    __syncthreads();
                }
            }
            if (i < k) {
                const unsigned long long k2 = sk[i];
                assign[i] = make_int2((int)(~(unsigned)(k2 & 0xffffffffu)), 0);
                rweight[i] = __uint_as_float((unsigned)(k2 >> 32));
            }
        }
    }
    __threadfence_block();
    __syncthreads();

    // R162: fold the 256 -> 64 stage of each reduction into the four values a wave-0 lane loads,
    // then run the remaining 64 -> 1 stages with shuffles.  The tree pairing and double-add order
    // are the same as the shared-memory version (`(r[i]+r[i+128]) + (r[i+64]+r[i+192])`, then
    // 32..1), so the result is bit-identical, with no 128-wide barrier stage.
    __shared__ double smx;
    double mx = -1e300;
    for (int e = i; e < nexp; e += blockDim.x) mx = fmax(mx, (double)logits[e]);
    red[i] = mx;
    __syncthreads();
    if (i < 64) {
        double v = fmax(fmax(red[i], red[i + 128]), fmax(red[i + 64], red[i + 192]));
#pragma unroll
        for (int s = 32; s > 0; s >>= 1) v = fmax(v, __shfl_xor(v, s));
        if (i == 0) smx = v;
    }
    __syncthreads();
    mx = smx;
    double p = 0.0;
    for (int e = i; e < nexp; e += blockDim.x) {
        const double v = exp((double)logits[e] - mx);
        pe[e] = v;
        p += v;
    }
    red[i] = p;
    __syncthreads();
    if (i < 64) {
        double v = (red[i] + red[i + 128]) + (red[i + 64] + red[i + 192]);
#pragma unroll
        for (int s = 32; s > 0; s >>= 1) v = v + __shfl_xor(v, s);
        if (i == 0) smx = v;
    }
    __syncthreads();
    const double sum = smx;
    if (i < k) {
        const int e = assign[i].x;
        const int sl = slot_of[e];
        as_g[i] = make_int2(sl, 0);
        as_d[i] = make_int2(sl, i);
        red[i] = pe[e] / sum;                       // same division, now in parallel across the k picks
    }
    __syncthreads();
    if (i == 0) {
        double s8 = 0.0;
        for (int r = 0; r < k; ++r) s8 += red[r];
        for (int r = 0; r < k; ++r)
            weight[r] = (float)(red[r] / s8);
    }
}

inline void launch_router_topk_setup(const float * logits, int2 * assign, float * rweight,
                                     const int * slot_of, int2 * as_g, int2 * as_d, float * weight,
                                     int nexp, int k, hipStream_t s,
                                     const float * sh_g = nullptr, const float * sh_u = nullptr,
                                     int8_t * sh_qs = nullptr, __half * sh_d = nullptr,
                                     int sh_nblk = 0,
                                     const void * sd_wq = nullptr, const void * sd_wd = nullptr,
                                     int8_t * sd_aq = nullptr, __half * sd_ad = nullptr,
                                     float * sd_out = nullptr, int sd_rows = 0, int sd_nblk = 0) {
    const int threads = 256;
    const bool swiglu_ok = sh_g && sh_u && sh_qs && sh_d && sh_nblk > 0;
    const int sw_blocks = swiglu_ok ? 1 + (sh_nblk + 3) / 4 : 1;
    const bool sd_args = sd_wq && sd_wd && sd_aq && sd_ad && sd_out && sd_rows > 0 && sd_nblk > 0;
    if (sd_args && !swiglu_ok) {
        // R162: the down GEMV consumes the swiglu pack; a sd-only launch would wait on a producer
        // that does not exist.  Reject the invalid combination instead of hanging the GPU.
        fprintf(stderr, "launch_router_topk_setup: shared-down fusion requires shared swiglu args\n");
        abort();
    }
    int sd_blocks = 0;
    if (sd_args) {
        if (sd_nblk > 16) { fprintf(stderr, "launch_router_topk_setup: sd_nblk %d > 16\n", sd_nblk); abort(); }
        sd_blocks = (sd_rows + 15) / 16;
    }
    const int grid = sw_blocks + sd_blocks;
    static int gen = 0;
    static int task_base = 0;
    int base = 0;
    if (sd_blocks) {
        ++gen;
        base = task_base;
        task_base += grid - 1;
    }
    if (nexp == 128)
        k_router_topk_setup<2, true><<<grid, threads, 2 * threads * sizeof(double), s>>>(
            logits, assign, rweight, slot_of, as_g, as_d, weight, nexp, k,
            sh_g, sh_u, sh_qs, sh_d, sh_nblk,
            (const int8_t *)sd_wq, (const __half *)sd_wd, sd_aq, sd_ad, sd_out,
            sd_rows, sd_nblk, gen, base);
    else
        k_router_topk_setup<8, true><<<grid, threads, 2 * threads * sizeof(double), s>>>(
            logits, assign, rweight, slot_of, as_g, as_d, weight, nexp, k,
            sh_g, sh_u, sh_qs, sh_d, sh_nblk,
            (const int8_t *)sd_wq, (const __half *)sd_wd, sd_aq, sd_ad, sd_out,
            sd_rows, sd_nblk, gen, base);
}

// ---------------------------------------------------------------- router fused (R39)
//
// The router GEMV writes 512 logits (1.3 MB of weights, 4.4 us) and the top-k then reads 2 kB back
// (7.7 us for the launch plus one wave of work).  Two launches for 306 kB is the shape R13 ranked
// first for fusion, and the fusion needs no cooperative launch and no spin: every block
// `__threadfence()`s and bumps a counter after its last store, and the block that sees
// `gridDim.x - 1` -- the last one to finish, therefore with every logit visible -- runs the top-k
// over the whole array with the same `router_topk_body` the standalone kernel uses.  The winner
// resets the counter, so the buffer is reusable without a memset per token.
//
// Only the last block does the selection, and only its wave 0: a block exiting while another
// continues is fine (the wave rule is about lanes within a wave, and no lane of wave 0 leaves
// early).  nblk <= SLOTS * WAVE is the register contract of this kernel, i.e. K <= 4096, which is
// both models' hidden size.
__global__ void k_router_gemv_topk(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                                   const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                                   float * __restrict__ logits, int * __restrict__ counter,
                                   int2 * __restrict__ assign, float * __restrict__ weight,
                                   int M, int nblk, int nexp, int k, int t) {
    constexpr int SLOTS = 2;
    const int lane = (int)(threadIdx.x % WAVE);
    const int wave = (int)(threadIdx.x / WAVE);
    const int nwave = (int)(blockDim.x / WAVE);

    int aq[SLOTS][8];
    float asc[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int blk = lane + s * WAVE;
        const bool ok = blk < nblk;
        int4 a0 = make_int4(0, 0, 0, 0), a1 = a0;
        if (ok) {
            const int4 * ap = reinterpret_cast<const int4 *>(Aq) + 2 * blk;
            a0 = ap[0];
            a1 = ap[1];
        }
        aq[s][0] = a0.x; aq[s][1] = a0.y; aq[s][2] = a0.z; aq[s][3] = a0.w;
        aq[s][4] = a1.x; aq[s][5] = a1.y; aq[s][6] = a1.z; aq[s][7] = a1.w;
        asc[s] = ok ? __half2float(Ad[blk]) : 0.f;
    }

    const int stride = (int)gridDim.x * nwave;
    for (int row = (int)blockIdx.x * nwave + wave; row < M; row += stride) {
        const int8_t * wrow = Wq + (size_t)row * nblk * 32;
        const __half * drow = Wd + (size_t)row * nblk;
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const int blk = lane + s * WAVE;
            if (blk >= nblk) continue;              // predicated, not a wave exit
            const int4 * wp = reinterpret_cast<const int4 *>(wrow) + 2 * blk;
            const int4 w0 = wp[0];
            const int4 w1 = wp[1];
            const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            acc += __half2float(drow[blk]) * asc[s] * (float)dot8_ilp4(w, aq[s]);
        }
        const float v = wave_sum(acc, lane);
        if (lane == 0) logits[row] = v;
    }

    // every block's stores must be visible before it counts itself done
    __threadfence();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        const int done = atomicAdd(counter, 1);
        is_last = (done == (int)gridDim.x - 1) ? 1 : 0;
        if (is_last) *counter = 0;                  // self-cleaning, so no memset per token
    }
    __syncthreads();
    if (!is_last || wave != 0) return;
    router_topk_body<8, true>(logits, assign, weight, nexp, k, t);
}

inline void launch_router_gemv_topk(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                    float * logits, int * counter, int2 * assign, float * weight,
                                    int M, int nblk, int nexp, int k, int t, hipStream_t s) {
    if (nexp > 512 || nblk > 2 * WAVE) {
        fprintf(stderr, "router fused: nexp %d nblk %d out of range\n", nexp, nblk);
        abort();
    }
    const int bx = std::min(240, M < 1 ? 1 : M);
    k_router_gemv_topk<<<bx, 256, 0, s>>>((const int8_t *)Wq, (const __half *)Wd,
                                          (const int8_t *)Aq, (const __half *)Ad, logits, counter,
                                          assign, weight, M, nblk, nexp, k, t);
}

// One entry point for the router, which is what a runner wants: the ballot selection always, and the
// fused kernel only where it wins.  Measured (R39, paired, best of 7 interleaved passes):
//
//   nexp 128 (Mini):  gemv 4.39, +topk butterfly 13.38, +topk ballot 11.68, fused 13.84
//   nexp 512 (Qwen):  gemv 5.42, +topk butterfly 19.42, +topk ballot 17.68, fused 16.29
//
// so the ballot is worth 10-15% at both sizes and the fusion only pays at 512, where the selection
// is long enough to hide the fence every block pays before it counts itself done.
inline void launch_router(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                          float * logits, int * counter, int2 * assign, float * weight, int M,
                          int nblk, int nexp, int k, int t, hipStream_t s) {
    if (nexp > 256 && nblk <= 2 * WAVE) {
        launch_router_gemv_topk(Wq, Wd, Aq, Ad, logits, counter, assign, weight, M, nblk, nexp, k, t, s);
    } else {
        launch_gemv_soa<1, true>(Wq, Wd, Aq, Ad, logits, M, nblk, s);
        launch_router_topk_v<true>(logits, assign, weight, nexp, k, t, s);
    }
}

// ---------------------------------------------------------------- sampler
// argmax over the vocab: per-lane max, per-wave reduce (value, lowest index), then
// one atomic across blocks.  Temperature-0 decode needs nothing else; a top-k adds
// a second pass over the same bytes.
//
// The cross-block combine cannot be `atomicMax(tok, idx)` -- that picks the largest
// *index* of the block winners, not the largest value (it returned 123175 instead
// of 23172 to prove it).  So the value is reduced as a monotone unsigned bit
// pattern (flip the sign bit / complement the negatives, which turns float order
// into unsigned order) and the index is exchanged only by the lane that won:
//   if (atomicMax(acc, mono) < mono) atomicExch(tok, idx)
__device__ inline unsigned mono_f32(float v) {
    const unsigned u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Two launches, no atomics.  One block (the first version) is a single CU doing
// 201024 dependent loads: 227 us.  Four blocks with an atomicMax/atomicExch pair is
// faster and flaky -- a block without the maximum can be the last to write, and the
// block with it can lose the race between its two atomics (it returned 0, 256, 512
// on successive runs).  So: every block reduces its own slice into a (value, index)
// pair, and one tiny kernel picks the winner by value with the lowest index as the
// tie-break.  Deterministic, and the second launch is 1.6 us.
__global__ void k_argmax_partial(const float * __restrict__ logits, float * __restrict__ pv,
                                 int * __restrict__ pi, int n) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    float bv = -INFINITY;
    int best = -1;
    for (int i = blockIdx.x * nwave * WAVE + wave * WAVE + lane; i < n; i += gridDim.x * nwave * WAVE) {
        const float v = logits[i];
        if (v > bv || (v == bv && (best < 0 || i < best))) { bv = v; best = i; }
    }
    // Two reductions, not one: a (value, index) pair cannot travel through the
    // butterfly coherently -- it was tried and it lost the winner.  Reduce the value
    // first (wave_max), then the lowest index that holds it, which is deterministic.
    const float vmax = wave_max(bv, lane);
    int cand = (bv == vmax) ? best : INT_MAX;
    for (int off = WAVE / 2; off > 0; off >>= 1) {
        const int o = xor_bcast_int(cand, off);
        cand = o < cand ? o : cand;
    }
    if (lane == 0) { sv[wave] = vmax; si[wave] = cand; }
    __syncthreads();
    if (wave == 0) {
        const float v = lane < nwave ? sv[lane] : -INFINITY;
        int idx = lane < nwave ? si[lane] : INT_MAX;
        const float m2 = wave_max(v, lane);
        idx = (v == m2) ? idx : INT_MAX;
        for (int off = WAVE / 2; off > 0; off >>= 1) {
            const int o = xor_bcast_int(idx, off);
            idx = o < idx ? o : idx;
        }
        if (lane == 0) { pv[blockIdx.x] = m2; pi[blockIdx.x] = idx; }
    }
}

// nb <= 64 winners: one wave, value then index, no atomics
__global__ void k_argmax_final(const float * __restrict__ pv, const int * __restrict__ pi,
                               int * __restrict__ tok, int nb) {
    const int lane = threadIdx.x % WAVE;
    float v = lane < nb ? pv[lane] : -INFINITY;
    int idx = lane < nb ? pi[lane] : INT_MAX;
    const float vmax = wave_max(v, lane);
    idx = (v == vmax) ? idx : INT_MAX;
    for (int off = WAVE / 2; off > 0; off >>= 1) {
        const int o = xor_bcast_int(idx, off);
        idx = o < idx ? o : idx;
    }
    if (lane == 0) *tok = idx;
}

// ------------------------------------------------------------ launchers
inline void launch_rmsnorm_q8(const float * x, const float * w, int8_t * qs, __half * d,
                              float eps, int nblk, int ntok, hipStream_t s) {
    const int waves = 4;                       // 256 threads, one wave per token
    const int bx = (ntok + waves - 1) / waves;
    if (nblk <= 64)       k_rmsnorm_q8<1><<<bx, 64 * waves, 0, s>>>(x, w, qs, d, eps, nblk, ntok);
    else if (nblk <= 128) k_rmsnorm_q8<2><<<bx, 64 * waves, 0, s>>>(x, w, qs, d, eps, nblk, ntok);
    else                  k_rmsnorm_q8<4><<<bx, 64 * waves, 0, s>>>(x, w, qs, d, eps, nblk, ntok);
}

inline void launch_residual_add(float * out, const float * res, int n, hipStream_t s) {
    const int bx = (n + 255) / 256;
    k_residual_add<<<bx, 256, 0, s>>>(out, res, n);
}

inline void launch_attn_decode_q8(const void * qq, const void * qd, const void * kq, const void * kd,
                                  const void * vq, const void * vd, float * out, int nq, int nkv,
                                  int T, int nblk, hipStream_t s) {
    const int ncell = nblk * QK8_0;
    const int tiles = ncell / 64;
    const size_t lds = sizeof(float) * (size_t)T;
    if (lds > 48 * 1024) { fprintf(stderr, "attn: T %d needs %zu B of LDS\n", T, lds); abort(); }
    const float scale = 1.f / sqrtf((float)ncell);
    const int bx = nq * tiles;
#define ATTN(N) k_attn_decode_q8<N><<<bx, 64, lds, s>>>((const int8_t *)qq, (const __half *)qd, \
        (const int8_t *)kq, (const __half *)kd, (const int8_t *)vq, (const __half *)vd, \
        out, nq, nkv, T, nblk, scale)
    switch (nblk) {
        case 4:  ATTN(4); break;
        case 8:  ATTN(8); break;
        default: fprintf(stderr, "attn: head nblk %d not instantiated (4 for D=128, 8 for D=256)\n", nblk);
                 abort();
    }
#undef ATTN
}

// scratch for the two-pass sampler: 64 (value, index) pairs
// split attention: nsplit chunks per (head, tile) plus the combine launch.  The
// scratch is nq*tiles*nsplit (max, sum) and the same count of 64-float partials.
inline size_t attn_split_scratch(int nq, int nblk, int nsplit) {
    const int tiles = (nblk * QK8_0) / 64;
    return (size_t)nq * tiles * nsplit * 64;
}

inline void launch_attn_split_q8(const void * qq, const void * qd, const void * kq, const void * kd,
                                 const void * vq, const void * vd, float * out, float * pm,
                                 float * ps, float * pacc, int nq, int nkv, int T, int nblk,
                                 int nsplit, hipStream_t s) {
    const int ncell = nblk * QK8_0;
    const int tiles = ncell / 64;
    const int per = (T + nsplit - 1) / nsplit;
    const size_t lds = sizeof(float) * (size_t)per;
    if (lds > 32 * 1024) { fprintf(stderr, "attn split: chunk %d needs %zu B of LDS\n", per, lds); abort(); }
    const float scale = 1.f / sqrtf((float)ncell);
    dim3 grid(nq * tiles, nsplit);
#define ATTN_S(N) k_attn_split_q8<N><<<grid, 64, lds, s>>>((const int8_t *)qq, (const __half *)qd, \
        (const int8_t *)kq, (const __half *)kd, (const int8_t *)vq, (const __half *)vd, \
        pm, ps, pacc, nq, nkv, T, nblk, scale, nsplit)
    switch (nblk) {
        case 4:  ATTN_S(4); break;
        case 8:  ATTN_S(8); break;
        default: fprintf(stderr, "attn split: head nblk %d not instantiated\n", nblk); abort();
    }
#undef ATTN_S
    k_attn_combine<<<nq * tiles, 64, 0, s>>>(out, pm, ps, pacc, ncell, nsplit);
}

// vectorised split attention: one block per (head, chunk), four dims per lane
inline size_t attn_split4_scratch(int nq, int ncell, int nsplit) {
    return (size_t)nq * nsplit * ncell;
}

inline void launch_attn_split4_q8(const void * qq, const void * qd, const void * kq, const void * kd,
                                  const void * vq, const void * vd, float * out, float * pm,
                                  float * ps, float * pacc, int nq, int nkv, int T, int nblk,
                                  int nsplit, hipStream_t s) {
    const int ncell = nblk * QK8_0;
    const int per = (T + nsplit - 1) / nsplit;
    const size_t lds = sizeof(float) * (size_t)per;
    if (lds > 32 * 1024) { fprintf(stderr, "attn split4: chunk %d needs %zu B of LDS\n", per, lds); abort(); }
    const float scale = 1.f / sqrtf((float)ncell);
    dim3 grid(nq, nsplit);
#define ATTN_S4(N, Q) k_attn_split4_q8<N, Q><<<grid, 64, lds, s>>>((const int8_t *)qq, (const __half *)qd, \
        (const int8_t *)kq, (const __half *)kd, (const int8_t *)vq, (const __half *)vd, \
        pm, ps, pacc, nq, nkv, T, nblk, scale, nsplit)
    switch (nblk) {
        case 4:  ATTN_S4(4, false); break;
        case 8:  ATTN_S4(8, false); break;
        default: fprintf(stderr, "attn split4: head nblk %d not instantiated\n", nblk); abort();
    }
#undef ATTN_S4
    k_attn_combine4<<<nq, 64, 0, s>>>(out, pm, ps, pacc, ncell, nsplit);
}

// ablation arms for the R27 diagnostic: ABL 1 = no V read, 2 = no QK dot, 3 = neither
inline void launch_attn_split4abl_q8(const void * qq, const void * qd, const void * kq, const void * kd,
                                     const void * vq, const void * vd, float * out, float * pm,
                                     float * ps, float * pacc, int nq, int nkv, int T, int nblk,
                                     int nsplit, int abl, hipStream_t s) {
    const int ncell = nblk * QK8_0;
    const int per = (T + nsplit - 1) / nsplit;
    const size_t lds = sizeof(float) * (size_t)per;
    const float scale = 1.f / sqrtf((float)ncell);
    dim3 grid(nq, nsplit);
#define ATTN_A(N, A) k_attn_split4_q8<N, false, A><<<grid, 64, lds, s>>>( \
        (const int8_t *)qq, (const __half *)qd, (const int8_t *)kq, (const __half *)kd, \
        (const int8_t *)vq, (const __half *)vd, pm, ps, pacc, nq, nkv, T, nblk, scale, nsplit)
    if (nblk == 4) {
        if (abl == 1) ATTN_A(4, 1);
        else if (abl == 2) ATTN_A(4, 2);
        else ATTN_A(4, 3);
    } else {
        if (abl == 1) ATTN_A(8, 1);
        else if (abl == 2) ATTN_A(8, 2);
        else ATTN_A(8, 3);
    }
#undef ATTN_A
    k_attn_combine4<<<nq, 64, 0, s>>>(out, pm, ps, pacc, ncell, nsplit);
}

// the same, with Q held in registers across the cell loop (R27's ablation switch)
inline void launch_attn_split4q_q8(const void * qq, const void * qd, const void * kq, const void * kd,
                                   const void * vq, const void * vd, float * out, float * pm,
                                   float * ps, float * pacc, int nq, int nkv, int T, int nblk,
                                   int nsplit, hipStream_t s) {
    const int ncell = nblk * QK8_0;
    const int per = (T + nsplit - 1) / nsplit;
    const size_t lds = sizeof(float) * (size_t)per;
    if (lds > 32 * 1024) { fprintf(stderr, "attn split4q: chunk %d needs %zu B of LDS\n", per, lds); abort(); }
    const float scale = 1.f / sqrtf((float)ncell);
    dim3 grid(nq, nsplit);
#define ATTN_Q(N) k_attn_split4_q8<N, true><<<grid, 64, lds, s>>>((const int8_t *)qq, (const __half *)qd, \
        (const int8_t *)kq, (const __half *)kd, (const int8_t *)vq, (const __half *)vd, \
        pm, ps, pacc, nq, nkv, T, nblk, scale, nsplit)
    switch (nblk) {
        case 4:  ATTN_Q(4); break;
        case 8:  ATTN_Q(8); break;
        default: fprintf(stderr, "attn split4q: head nblk %d not instantiated\n", nblk); abort();
    }
#undef ATTN_Q
    k_attn_combine4<<<nq, 64, 0, s>>>(out, pm, ps, pacc, ncell, nsplit);
}

// grouped split attention: one block per (kv head, head-pair, chunk), GH heads inside
// `cstride` (cells per kv head in the cache) defaults to `T`: the compact/padded form the first callers
// built with a copy.  Pass the cache's own capacity stride to read it in place (R115).
inline void launch_attn_split4g_q8(const void * qq, const void * qd, const void * kq, const void * kd,
                                   const void * vq, const void * vd, float * out, float * pm,
                                   float * ps, float * pacc, int nq, int nkv, int T, int nblk,
                                   int nsplit, hipStream_t s, int cstride = 0) {
    if (cstride <= 0) cstride = T;
    const int ncell = nblk * QK8_0;
    const int per = (T + nsplit - 1) / nsplit;
    const int gh = nq / nkv;
    const int gsz = gh < 4 ? gh : 4;                 // heads per block: 3 for 24/8, 4 for 24/2
    const int npair = (gh + gsz - 1) / gsz;
    const size_t lds = sizeof(float) * (size_t)gsz * per;
    if (lds > 32 * 1024) { fprintf(stderr, "attn split4g: %d heads x chunk %d needs %zu B of LDS\n",
                                   gsz, per, lds); abort(); }
    const float scale = 1.f / sqrtf((float)ncell);
    dim3 grid(nkv * npair, nsplit);
#define ATTN_G(N, G) k_attn_split4g_q8<N, G><<<grid, 64, lds, s>>>( \
        (const int8_t *)qq, (const __half *)qd, (const int8_t *)kq, (const __half *)kd, \
        (const int8_t *)vq, (const __half *)vd, pm, ps, pacc, nq, nkv, T, cstride, nblk, scale, \
        nsplit, npair)
    if (nblk == 4) {
        if (gsz == 1) ATTN_G(4, 1);
        else if (gsz == 2) ATTN_G(4, 2);
        else if (gsz == 3) ATTN_G(4, 3);
        else ATTN_G(4, 4);
    } else if (nblk == 8) {
        if (gsz == 1) ATTN_G(8, 1);
        else if (gsz == 2) ATTN_G(8, 2);
        else if (gsz == 3) ATTN_G(8, 3);
        else ATTN_G(8, 4);
    } else {
        fprintf(stderr, "attn split4g: head nblk %d not instantiated\n", nblk);
        abort();
    }
#undef ATTN_G
    k_attn_combine4<<<nq, 64, 0, s>>>(out, pm, ps, pacc, ncell, nsplit);
}

// R120: the chunk's attention -- `ntok` consecutive prompt tokens of one sequence, in one launch.  `T0` is
// the first token's cell count (position + 1), so token `z` reads `T0 + z` cells; the scratch planes are
// the caller's per-token stacks, `nq*16` and `nq*16*ncell` apart (16 = the widest split).
inline void launch_attn_split4g_q8_nt(const void * qq, const void * qd, const void * kq, const void * kd,
                                      const void * vq, const void * vd, float * out, float * pm,
                                      float * ps, float * pacc, int nq, int nkv, int T0, int ntok,
                                      int nblk, hipStream_t s, int cstride) {
    if (ntok <= 0) return;
    const int ncell = nblk * QK8_0;
    const int Tmax = T0 + ntok - 1;
    const int nsmax = Tmax <= 64 ? 4 : 16;           // gridDim.y: the widest split any token in the chunk uses
    const int per = (Tmax + nsmax - 1) / nsmax;
    const int gh = nq / nkv;
    // R159: single-token decode is latency-bound with only 64 blocks at GH=4 (one wave per CU); split
    // the 8 query heads per kv head into smaller groups for more concurrent blocks.  Per-head math and
    // the 16-way split are unchanged, so this is bit-identical.
    const int gsz = ntok == 1 ? 1 : (gh < 4 ? gh : 4);
    const int npair = (gh + gsz - 1) / gsz;
    const size_t lds = sizeof(float) * (size_t)gsz * per;
    if (lds > 32 * 1024) { fprintf(stderr, "attn split4g nt: %d heads x chunk %d needs %zu B of LDS\n",
                                   gsz, per, lds); abort(); }
    const float scale = 1.f / sqrtf((float)ncell);
    dim3 grid(nkv * npair, nsmax, ntok);
#define ATTN_GN(N, G) k_attn_split4g_q8_nt<N, G><<<grid, 64, lds, s>>>( \
        (const int8_t *)qq, (const __half *)qd, (const int8_t *)kq, (const __half *)kd, \
        (const int8_t *)vq, (const __half *)vd, out, pm, ps, pacc, nq, nkv, T0, cstride, nblk, \
        scale, npair)
    if (nblk == 4) {
        if (gsz == 1) ATTN_GN(4, 1);
        else if (gsz == 2) ATTN_GN(4, 2);
        else if (gsz == 3) ATTN_GN(4, 3);
        else ATTN_GN(4, 4);
    } else if (nblk == 8) {
        if (gsz == 1) ATTN_GN(8, 1);
        else if (gsz == 2) ATTN_GN(8, 2);
        else if (gsz == 3) ATTN_GN(8, 3);
        else ATTN_GN(8, 4);
    } else {
        fprintf(stderr, "attn split4g nt: head nblk %d not instantiated\n", nblk);
        abort();
    }
#undef ATTN_GN
    dim3 cgrid(nq, ntok);
    k_attn_combine4_nt<<<cgrid, 64, 0, s>>>(out, pm, ps, pacc, nq, ncell, T0);
}

// R135: the gathered (indexer-selected) chunk attention.  The 16-split combine is the existing
// `k_attn_combine4_nt` with `T0 >= 2048` (every token in this path uses 16 splits).
inline void launch_attn_split4g_q8_nt_sel(const void * qq, const void * qd, const void * kq,
                                          const void * kd, const void * vq, const void * vd,
                                          float * out, float * pm, float * ps, float * pacc,
                                          const int * sel, int sel_stride, int nq, int nkv,
                                          int T0, int ntok, int nblk, hipStream_t s, int cstride,
                                          bool do_combine = true) {
    if (ntok <= 0) return;
    const int ncell = nblk * QK8_0;
    const int gh = nq / nkv;
    // R159: same latency fix as the non-selected path -- single-token decode splits the 8 query heads
    // per kv head into 1-head blocks so the grid fills the CUs (256 blocks vs 64).
    const int gsz = ntok == 1 ? 1 : (gh < 4 ? gh : 4);
    const int npair = (gh + gsz - 1) / gsz;
    const int per = (2051 + 15) / 16;
    const size_t lds = sizeof(float) * (size_t)gsz * (size_t)per;
    const float scale = 1.f / sqrtf((float)ncell);
    dim3 grid((unsigned)(nkv * npair), 16u, (unsigned)ntok);
#define ATTN_GNS(N, G) k_attn_split4g_q8_nt_sel<N, G><<<grid, 64, lds, s>>>( \
        (const int8_t *)qq, (const __half *)qd, (const int8_t *)kq, (const __half *)kd, \
        (const int8_t *)vq, (const __half *)vd, out, pm, ps, pacc, sel, sel_stride, nq, nkv, T0, \
        cstride, nblk, scale, npair)
    if (nblk == 4) {
        if (gsz == 1) ATTN_GNS(4, 1);
        else if (gsz == 2) ATTN_GNS(4, 2);
        else if (gsz == 3) ATTN_GNS(4, 3);
        else ATTN_GNS(4, 4);
    } else if (nblk == 8) {
        if (gsz == 1) ATTN_GNS(8, 1);
        else if (gsz == 2) ATTN_GNS(8, 2);
        else if (gsz == 3) ATTN_GNS(8, 3);
        else ATTN_GNS(8, 4);
    } else {
        fprintf(stderr, "attn split4g nt sel: head nblk %d not instantiated\n", nblk);
        abort();
    }
#undef ATTN_GNS
    if (do_combine) {
        dim3 cgrid((unsigned)nq, (unsigned)ntok);
        k_attn_combine4_nt<<<cgrid, 64, 0, s>>>(out, pm, ps, pacc, nq, ncell, T0);
    }
}

// Top-k selection: one wave per token.  The scores come out unnormalised; the caller
// divides by their sum, which is what the CPU reference does too.
inline void launch_router_topk(const float * logits, int2 * assign, float * weight, int nexp, int k,
                               int ntok, hipStream_t s) {
    launch_router_topk_v<false>(logits, assign, weight, nexp, k, ntok, s);
}

inline void launch_argmax(const float * logits, int * tok, float * pv, int * pi, int n,
                          hipStream_t s) {
    const int nb = 60;
    k_argmax_partial<<<nb, 256, 0, s>>>(logits, pv, pi, n);
    k_argmax_final<<<1, 64, 0, s>>>(pv, pi, tok, nb);
}

// ---------------------------------------------------------------- the KV write (R35)
//
// The attention kernels in this file read a Q8 cache laid out as
//
//   kq[(kv*T + cell) * nblk * 32 .. +nblk*32]   kd[(kv*T + cell) * nblk]
//   vq / vd likewise, nblk = D / 32
//
// and until now that cache was filled on the host (r6_layer does exactly that), which a runner
// cannot do: one cell per layer per token, 48 times, with the K/V still in VRAM from the qkv GEMV.
// This is the missing half of the cache -- the write.  Per cell it is 2 * 8 heads * 128 dim at
// Mini's geometry = 2176 B, i.e. nothing; what it costs is the launch, so the bench (r19_kv) prices
// it as a launch first and as bytes only to show which it is.
//
// One lane per 32-value block, serial within the block: no cross-lane reduction, so no wave
// discipline to get wrong, and the quantiser is the same arithmetic as the host's `quantize_q8`
// (d = amax/127, then lrint(x/d)), which is why a device-written cell can be compared to the
// host-written one byte for byte.
__global__ void k_kv_write(const float * __restrict__ kf, const float * __restrict__ vf,
                           int8_t * __restrict__ kq, __half * __restrict__ kd,
                           int8_t * __restrict__ vq, __half * __restrict__ vd,
                           int nkv, int D, int T, int cell) {
    const int nblk = D / QK8_0;
    const int total = 2 * nkv * nblk;                 // K blocks, then V blocks
    const int stride = (blockDim.x / WAVE) * WAVE;
    for (int g = (int)threadIdx.x; g < total; g += stride) {
        const bool is_v = g >= nkv * nblk;
        const int hb = is_v ? g - nkv * nblk : g;
        const int head = hb / nblk, blk = hb - head * nblk;
        const float * src = (is_v ? vf : kf) + (size_t)head * D + blk * QK8_0;
        int8_t * dst_q = (is_v ? vq : kq) + ((size_t)head * T + cell) * nblk * QK8_0 + blk * QK8_0;
        __half * dst_d = (is_v ? vd : kd) + ((size_t)head * T + cell) * nblk + blk;
        float amax = 0.f;
        for (int i = 0; i < QK8_0; ++i) amax = fmaxf(amax, fabsf(src[i]));
        const float d = amax / 127.f;
        const float inv = d != 0.f ? 1.f / d : 0.f;
        *dst_d = __float2half(d);
        for (int i = 0; i < QK8_0; ++i) dst_q[i] = (int8_t)lrintf(src[i] * inv);
    }
}

// One cell, one launch -- what a sequential runner does (48 of these per token at Mini's 48 slots).
inline void launch_kv_write(const float * kf, const float * vf, void * kq, void * kd, void * vq,
                            void * vd, int nkv, int D, int T, int cell, hipStream_t s) {
    k_kv_write<<<1, 64, 0, s>>>((const float *)kf, (const float *)vf, (int8_t *)kq, (__half *)kd,
                                (int8_t *)vq, (__half *)vd, nkv, D, T, cell);
}

// --------------------------------------------------------- the vectorised write
//
// R35's writer gives one thread one 32-value block and does that block with 32 scalar float loads
// and 32 single-byte stores.  The cell is 2 kB of work, so the kernel is all ramp -- 6.39 us per
// launch, 48 of which the plan's own dependency order forces (a layer must write the cell before
// its attention reads it) = 307 us/token.  The stores are the expensive half: 32 byte stores per
// block, 8 stores per head, none of them full width.
//
// Same quantiser, vectorised: 8 `float4` loads in, 2 16-byte stores out, one `__half` for the scale.
// The bytes are bit-identical to `k_kv_write` because `amax` is a max (order-free) and the scale and
// the rounding are the same expressions on the same inputs.
__device__ inline void kv_pack_block(const float * __restrict__ src, int8_t * __restrict__ dst_q,
                                     __half * __restrict__ dst_d) {
    const float4 * sp = reinterpret_cast<const float4 *>(src);
    float4 v[8];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = sp[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)),
                                 fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
    }
    const float d = amax / 127.f;
    const float inv = d != 0.f ? 1.f / d : 0.f;
    *dst_d = __float2half(d);
    unsigned int w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned int b0 = (unsigned int)(int)(int8_t)lrintf(v[i].x * inv);
        const unsigned int b1 = (unsigned int)(int)(int8_t)lrintf(v[i].y * inv);
        const unsigned int b2 = (unsigned int)(int)(int8_t)lrintf(v[i].z * inv);
        const unsigned int b3 = (unsigned int)(int)(int8_t)lrintf(v[i].w * inv);
        w[i] = (b0 & 0xffu) | ((b1 & 0xffu) << 8) | ((b2 & 0xffu) << 16) | ((b3 & 0xffu) << 24);
    }
    uint4 * dp = reinterpret_cast<uint4 *>(dst_q);
    dp[0] = make_uint4(w[0], w[1], w[2], w[3]);
    dp[1] = make_uint4(w[4], w[5], w[6], w[7]);
}

// One lane per 32-value block, `2 * nkv * nblk` blocks of work in the cell.
__global__ void k_kv_write_vec(const float * __restrict__ kf, const float * __restrict__ vf,
                               int8_t * __restrict__ kq, __half * __restrict__ kd,
                               int8_t * __restrict__ vq, __half * __restrict__ vd,
                               int nkv, int D, int T, int cell) {
    const int nblk = D / QK8_0;
    const int total = 2 * nkv * nblk;
    const int stride = blockDim.x;
    for (int g = (int)(blockIdx.x * blockDim.x + threadIdx.x); g < total; g += gridDim.x * stride) {
        const bool is_v = g >= nkv * nblk;
        const int hb = is_v ? g - nkv * nblk : g;
        const int head = hb / nblk, blk = hb - head * nblk;
        const float * src = (is_v ? vf : kf) + (size_t)head * D + blk * QK8_0;
        int8_t * dst_q = (is_v ? vq : kq) + ((size_t)head * T + cell) * nblk * QK8_0 + blk * QK8_0;
        __half * dst_d = (is_v ? vd : kd) + ((size_t)head * T + cell) * nblk + blk;
        kv_pack_block(src, dst_q, dst_d);
    }
}

inline void launch_kv_write_vec(const float * kf, const float * vf, void * kq, void * kd, void * vq,
                                void * vd, int nkv, int D, int T, int cell, hipStream_t s,
                                int threads = 64) {
    const int total = 2 * nkv * (D / QK8_0);
    const int bx = (total + threads - 1) / threads;
    k_kv_write_vec<<<bx < 1 ? 1 : bx, threads, 0, s>>>((const float *)kf, (const float *)vf,
                                                       (int8_t *)kq, (__half *)kd, (int8_t *)vq,
                                                       (__half *)vd, nkv, D, T, cell);
}

// Several cells in one launch: `jobs` is device-side (or pinned) and each wave takes one, which is
// the shape a graph wants -- 48 writes are one dispatch instead of 48.  A job carries its own
// pointers because every layer has its own K/V rows and its own cell index.
struct kv_job {
    const float * kf;
    const float * vf;
    int8_t * kq;
    __half * kd;
    int8_t * vq;
    __half * vd;
    int cell;
};

__global__ void k_kv_write_jobs(const kv_job * __restrict__ jobs, int njobs, int nkv, int D, int T) {
    const int wave = (int)(threadIdx.x / WAVE);
    const int nwave = (int)(blockDim.x / WAVE);
    for (int j = blockIdx.x * nwave + wave; j < njobs; j += gridDim.x * nwave) {
        const kv_job & job = jobs[j];
        const int nblk = D / QK8_0;
        const int total = 2 * nkv * nblk;
        const int lane = (int)(threadIdx.x % WAVE);
        for (int g = lane; g < total; g += WAVE) {
            const bool is_v = g >= nkv * nblk;
            const int hb = is_v ? g - nkv * nblk : g;
            const int head = hb / nblk, blk = hb - head * nblk;
            const float * src = (is_v ? job.vf : job.kf) + (size_t)head * D + blk * QK8_0;
            int8_t * dst_q = (is_v ? job.vq : job.kq) +
                             ((size_t)head * T + job.cell) * nblk * QK8_0 + blk * QK8_0;
            __half * dst_d = (is_v ? job.vd : job.kd) + ((size_t)head * T + job.cell) * nblk + blk;
            float amax = 0.f;
            for (int i = 0; i < QK8_0; ++i) amax = fmaxf(amax, fabsf(src[i]));
            const float d = amax / 127.f;
            const float inv = d != 0.f ? 1.f / d : 0.f;
            *dst_d = __float2half(d);
            for (int i = 0; i < QK8_0; ++i) dst_q[i] = (int8_t)lrintf(src[i] * inv);
        }
    }
}

// The batched shape (R48's other arm): one wave per job, vectorised inside.  This is the form a
// runner uses when the current cell is read from its fp32 source and the packed write is deferred,
// because then all 48 cells of a token can go in one launch.
__global__ void k_kv_write_jobs_vec(const kv_job * __restrict__ jobs, int njobs, int nkv, int D,
                                    int T) {
    const int nblk = D / QK8_0;
    const int total = 2 * nkv * nblk;
    const int wave = (int)(threadIdx.x / WAVE);
    const int nwave = (int)(blockDim.x / WAVE);
    const int lane = (int)(threadIdx.x % WAVE);
    for (int j = blockIdx.x * nwave + wave; j < njobs; j += gridDim.x * nwave) {
        const kv_job & job = jobs[j];
        for (int g = lane; g < total; g += WAVE) {
            const bool is_v = g >= nkv * nblk;
            const int hb = is_v ? g - nkv * nblk : g;
            const int head = hb / nblk, blk = hb - head * nblk;
            const float * src = (is_v ? job.vf : job.kf) + (size_t)head * D + blk * QK8_0;
            int8_t * dst_q = (is_v ? job.vq : job.kq) +
                             ((size_t)head * T + job.cell) * nblk * QK8_0 + blk * QK8_0;
            __half * dst_d = (is_v ? job.vd : job.kd) + ((size_t)head * T + job.cell) * nblk + blk;
            kv_pack_block(src, dst_q, dst_d);
        }
    }
}

// R104: one job, passed **by value**.  The runner's attention block used to `hipMalloc` a device struct
// for its single job, upload it, launch, synchronise and `hipFree` -- every block, every token: ten
// allocations, ten frees and three syncs a token for 56 bytes.  A by-value parameter travels in the
// launch's parameter space, so there is no buffer to order, no upload and no sync.
__global__ void k_kv_write_job1(const kv_job job, int nkv, int D, int T) {
    const int nblk = D / QK8_0;
    const int total = 2 * nkv * nblk;
    const int wave = (int)(threadIdx.x / WAVE);
    const int nwave = (int)(blockDim.x / WAVE);
    const int lane = (int)(threadIdx.x % WAVE);
    if (wave != 0) return;                    // one wave does one job -- the same mapping as the vec kernel
    for (int g = lane; g < total; g += WAVE) {
        const bool is_v = g >= nkv * nblk;
        const int hb = is_v ? g - nkv * nblk : g;
        const int head = hb / nblk, blk = hb - head * nblk;
        const float * src = (is_v ? job.vf : job.kf) + (size_t)head * D + blk * QK8_0;
        int8_t * dst_q = (is_v ? job.vq : job.kq) +
                         ((size_t)head * T + job.cell) * nblk * QK8_0 + blk * QK8_0;
        __half * dst_d = (is_v ? job.vd : job.kd) + ((size_t)head * T + job.cell) * nblk + blk;
        kv_pack_block(src, dst_q, dst_d);
    }
}
inline void launch_kv_write_job1(const kv_job & job, int nkv, int D, int T, hipStream_t s,
                                 int threads = 128) {
    (void)threads;
    k_kv_write_job1<<<1, 128, 0, s>>>(job, nkv, D, T);   // the vec kernel launches one block for one job
}

inline void launch_kv_write_jobs_vec(const kv_job * jobs, int njobs, int nkv, int D, int T,
                                     hipStream_t s, int threads = 128) {
    const int nwave = threads / WAVE;
    const int rows = (njobs + nwave - 1) / nwave;
    k_kv_write_jobs_vec<<<rows < 1 ? 1 : rows, threads, 0, s>>>(jobs, njobs, nkv, D, T);
}

// R104: the attention block's q/gate de-interleave, on the device.  `wq` writes [q_h | gate_h] per head
// and the host used to split them after a 64 KB round trip, behind a sync, every block -- around 0.2 ms a
// token across the ten.  Only the *split* moves here: the q's Hadamard and its Q8 pack stay host-side,
// because a kernel-side rotation agrees to 4.8e-07 and not to the byte, and the harness's bytes are what
// this engine reproduces (R76).
// R118: `grid.y` is the token, so a chunk's worth of de-interleave is one launch instead of one a token
// (the per-token rows are slices of one allocation, so the token is an offset).
__global__ void k_qg_split(const float * __restrict__ qg, float * __restrict__ q,
                           float * __restrict__ g, int n, int qd, int qstride, int gstride) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int t = (int)blockIdx.y;
    qg += (size_t)t * 2 * (size_t)qstride;
    qg += 0;
    float * qq = q + (size_t)t * (size_t)qstride;
    float * gg = g + (size_t)t * (size_t)gstride;
    const int h = i / qd, r = i - h * qd;
    qq[i] = qg[(size_t)h * 2 * qd + r];
    gg[i] = qg[(size_t)h * 2 * qd + qd + r];
}
inline void launch_qg_split(const float * qg, float * q, float * g, int n, int qd, hipStream_t s,
                            int nt = 1, int qstride = 0, int gstride = 0) {
    const int threads = 256;
    if (qstride <= 0) qstride = n;
    if (gstride <= 0) gstride = n;
    k_qg_split<<<dim3((n + threads - 1) / threads, nt), threads, 0, s>>>(qg, q, g, n, qd, qstride,
                                                                        gstride);
}

inline void launch_kv_write_jobs(const kv_job * jobs, int njobs, int nkv, int D, int T,
                                 hipStream_t s) {
    const int rows = (njobs + 1) / 2;                  // 2 waves per block, one job per wave
    const int bx = rows < 1 ? 1 : rows;
    k_kv_write_jobs<<<bx, 128, 0, s>>>(jobs, njobs, nkv, D, T);
}

} // namespace gfx906_qwen4
