// Q2_0: the other half of the expert down projection, read in place.
//
// R19 measured that the 48 expert down tensors come in two packs -- 18 IQ4_NL (8.49 GB, R21) and
// 30 Q2_0 (7.08 GB) -- on the same shape (2560 rows x 640 K, 20 blocks of 32 values).  So this is
// the one place in the model where two formats can be compared on identical rows, identical K and
// identical geometry, and the only difference is bytes (0.5625 against 0.2812) and decode.
//
// The format has nothing to look up and nothing to sign:
//
//   block_q2_0 { ggml_half d; uint8_t qs[16]; }     64 values, 18 bytes, 0.2812 B/value
//   value j = d * (q - 1),  q = (qs[j/4] >> (2*(j%4))) & 3   -> -1, 0, +1, +2
//
// so one byte is four consecutive values, in order, and the dot against a Q8 activation is
//
//   sum_{32 values} d * (q_i - 1) * aq_i = d * ad * sum_i (q_i - 1) * aq_i
//
// The inner sum is an int8 dot whose left operand is [q0-1, q1-1, q2-1, q3-1] per input byte.
// Expanding four 2-bit fields into four int8 lanes by hand costs ~12 instructions per 4 values
// (four masks, three shifts, three ors, a subtract); a 1 KB table indexed by the *byte* costs one
// LDS read, because a byte of Q2_0 is exactly one dot operand:
//
//   uint32_t tab[256];  tab[b] = [ (b&3)-1, ((b>>2)&3)-1, ((b>>4)&3)-1, ((b>>6)&3)-1 ]
//
// which makes this decode 1 LDS + 1 V_DOT4 per 4 values -- cheaper than IQ4_NL's 6 perms per
// 8 values (R21) for half the bytes.  The table is built by the block's own threads at launch
// (256 dwords = one per thread), so it costs one store each and no upload.
//
// Include *after* kernels/q8_gemv.hip: the device half uses WAVE, wave_sum, xor_bcast.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include "gfx906-qwen4/q8.hpp"

namespace gfx906_qwen4 {

struct q20_block {             // 18 bytes, 64 values -- ggml's block_q2_0
    __half  d;
    uint8_t qs[16];
};
static_assert(sizeof(q20_block) == 18, "q20_block must be ggml's 18 bytes");

constexpr int QK2_0 = 64;              // values per Q2_0 block
constexpr int Q2_0_PER_Q8 = QK2_0 / QK8_0;   // two 32-value blocks per Q2_0 block

// The 256-entry byte table, on the host (uploaded once) and rebuilt in LDS by the kernel.
inline void q20_table(uint32_t * tab) {
    for (int b = 0; b < 256; ++b) {
        const int q0 = (b & 3) - 1, q1 = ((b >> 2) & 3) - 1;
        const int q2 = ((b >> 4) & 3) - 1, q3 = ((b >> 6) & 3) - 1;
        tab[b] = (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8) |
                 ((uint32_t)(q2 & 0xFF) << 16) | ((uint32_t)(q3 & 0xFF) << 24);
    }
}

// ---------------------------------------------------------------- host side

inline void dequantize_row_q20(const q20_block * y, float * x, int k) {
    const int nb = k / QK2_0;
    for (int i = 0; i < nb; ++i) {
        const float d = __half2float(y[i].d);
        for (int j = 0; j < QK2_0; ++j)
            x[i * QK2_0 + j] = d * (((y[i].qs[j / 4] >> (2 * (j % 4))) & 3) - 1);
    }
}

// Reference dot of one Q2_0 row against a Q8 SoA activation (nblk 32-value blocks).
inline float dot_q20_q8_ref(const q20_block * w, const int8_t * aq, const __half * ad, int nblk) {
    float acc = 0.f;
    for (int b = 0; b < nblk; ++b) {
        const q20_block & blk = w[b / Q2_0_PER_Q8];
        const int half = b % Q2_0_PER_Q8;                 // which 32 of the 64 values
        int isum = 0;
        for (int j = 0; j < QK8_0; j += 4) {
            const uint8_t byte = blk.qs[half * (QK8_0 / 4) + j / 4];
            for (int l = 0; l < 4; ++l) {
                const int q = ((byte >> (2 * l)) & 3) - 1;
                isum += q * (int)aq[b * QK8_0 + j + l];
            }
        }
        acc += __half2float(blk.d) * __half2float(ad[b]) * (float)isum;
    }
    return acc;
}

// Packer for the bench: llama.cpp's reference quantiser (scale = amax of the 64-value block,
// round(w/d) + 1 clamped to 0..3), so the bench's numbers are the pack the file could ship.
inline void pack_q20_row(const float * x, q20_block * out, int K) {
    const int nb = K / QK2_0;
    for (int i = 0; i < nb; ++i) {
        float amax = 0.f;
        for (int j = 0; j < QK2_0; ++j) amax = std::max(amax, fabsf(x[i * QK2_0 + j]));
        const float d = amax > 0.f ? amax : 1.f;
        out[i].d = __float2half(d);
        std::fill(out[i].qs, out[i].qs + QK2_0 / 4, 0);
        for (int j = 0; j < QK2_0; ++j) {
            int q = (int)roundf(x[i * QK2_0 + j] / d) + 1;
            q = std::max(0, std::min(3, q));
            out[i].qs[j / 4] |= (uint8_t)(q << (2 * (j % 4)));
        }
    }
}

// ---------------------------------------------------------------- device side

// One lane per 32-value block: 8 bytes of indices, each one an int8x4 dot operand.  Normally this
// would be eight byte loads; a lane's eight bytes are contiguous within its half of the 64-value
// block, which is *not* 4-byte aligned (blocks are 18 B and qs starts 2 bytes in), so they are
// read as bytes -- the format gives no choice, and the wave still covers each block exactly once.
__device__ inline int dot32_q20(const uint8_t * qs, const int * a, const uint32_t * tab) {
    int isum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) isum = __builtin_amdgcn_sdot4((int)tab[qs[i]], a[i], isum, false);
    return isum;
}

// The table is 256 dwords = 1024 B of LDS, one store per thread of a 256-thread block.
__device__ inline void q20_build_table(uint32_t * tab, int tid, int nthreads) {
    for (int b = tid; b < 256; b += nthreads) {
        const int q0 = (b & 3) - 1, q1 = ((b >> 2) & 3) - 1;
        const int q2 = ((b >> 4) & 3) - 1, q3 = ((b >> 6) & 3) - 1;
        tab[b] = (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8) |
                 ((uint32_t)(q2 & 0xFF) << 16) | ((uint32_t)(q3 & 0xFF) << 24);
    }
    __syncthreads();
}

// SLOTS = ceil(nblk / LPR), LPR = lanes per row (WAVE or WAVE/2), as in include/gfx906-qwen4/iq.hpp.
// nblk counts 32-value blocks, so it must be even (two per Q2_0 block).
template <int SLOTS, int LPR = WAVE>
__global__ __launch_bounds__(256, 2)
void k_gemv_q20(const q20_block * __restrict__ W, const int8_t * __restrict__ Aq,
                const __half * __restrict__ Ad, float * __restrict__ out, int M, int nblk) {
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;

    __shared__ uint32_t tab[256];
    q20_build_table(tab, threadIdx.x, blockDim.x);

    int aq[SLOTS][8];
    float asc[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int b = ll + s * LPR;
        const bool ok = b < nblk;
        int4 a0 = make_int4(0, 0, 0, 0), a1 = a0;
        if (ok) {
            const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)b * QK8_0);
            a0 = ap[0];
            a1 = ap[1];
        }
        aq[s][0] = a0.x; aq[s][1] = a0.y; aq[s][2] = a0.z; aq[s][3] = a0.w;
        aq[s][4] = a1.x; aq[s][5] = a1.y; aq[s][6] = a1.z; aq[s][7] = a1.w;
        asc[s] = ok ? __half2float(Ad[b]) : 0.f;
    }

    // row layout: nblk/2 blocks of 18 B per row
    const int super_row = nblk / Q2_0_PER_Q8;
    for (int r = (blockIdx.x * NGRP + grp); r < M; r += stride) {
        const q20_block * wr = W + (size_t)r * super_row;
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const int b = ll + s * LPR;
            if (b >= nblk) continue;              // predicated, not a wave exit
            const q20_block & blk = wr[b / Q2_0_PER_Q8];
            const uint8_t * qs = blk.qs + (b % Q2_0_PER_Q8) * (QK8_0 / 4);
            const float d = __half2float(blk.d) * asc[s];
            acc += d * (float)dot32_q20(qs, aq[s], tab);
        }
        const float v = (LPR == WAVE) ? wave_sum(acc, ll) : half_wave_sum(acc);
        if (ll == 0) out[r] = v;
    }
}

// The expert union: one block per (row group, assignment), the assignment's activation in
// registers across the rows, 4 rows per group.
template <int SLOTS, int LPR = WAVE>
__global__ __launch_bounds__(256, 2)
void k_gemv_moe_union_q20(const q20_block * __restrict__ W, const int8_t * __restrict__ Aq,
                          const __half * __restrict__ Ad, float * __restrict__ out,
                          const int2 * __restrict__ assign, int rows, int nblk) {
    constexpr int ROWS = 4;
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;
    const int a = blockIdx.y;

    __shared__ uint32_t tab[256];
    q20_build_table(tab, threadIdx.x, blockDim.x);

    const int2 sel = assign[a];                  // .x = expert, .y = token
    const int super_row = nblk / Q2_0_PER_Q8;
    const q20_block * wbase = W + (size_t)sel.x * rows * super_row;
    float * obase = out + (size_t)a * rows;

    int aq[SLOTS][8];
    float asc[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int b = ll + s * LPR;
        const bool ok = b < nblk;
        int4 a0 = make_int4(0, 0, 0, 0), a1 = a0;
        if (ok) {
            const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)sel.y * nblk * QK8_0) + 2 * b;
            a0 = ap[0];
            a1 = ap[1];
        }
        aq[s][0] = a0.x; aq[s][1] = a0.y; aq[s][2] = a0.z; aq[s][3] = a0.w;
        aq[s][4] = a1.x; aq[s][5] = a1.y; aq[s][6] = a1.z; aq[s][7] = a1.w;
        asc[s] = ok ? __half2float(Ad[(size_t)sel.y * nblk + b]) : 0.f;
    }

    for (int r0 = (blockIdx.x * NGRP + grp) * ROWS; r0 < rows; r0 += stride * ROWS) {
#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= rows) break;                       // group-uniform, never a wave break
            const q20_block * wr = wbase + (size_t)row * super_row;
            float acc = 0.f;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int b = ll + s * LPR;
                if (b >= nblk) continue;                  // predicated, not a wave exit
                const q20_block & blk = wr[b / Q2_0_PER_Q8];
                const uint8_t * qs = blk.qs + (b % Q2_0_PER_Q8) * (QK8_0 / 4);
                const float d = __half2float(blk.d) * asc[s];
                acc += d * (float)dot32_q20(qs, aq[s], tab);
            }
            const float v = (LPR == WAVE) ? wave_sum(acc, ll) : half_wave_sum(acc);
            if (ll == 0) obase[row] = v;
        }
    }
}

// Lanes per row: the same rule as the IQ path (R22) -- 32 below 96 blocks, 64 above.
constexpr int q20_lpr_for(int nblk) { return nblk <= 96 ? WAVE / 2 : WAVE; }

template <int LPR, int SLOTS>
inline void launch_gemv_q20_arm(const void * W, const void * Aq, const void * Ad, float * out,
                                int M, int nblk, hipStream_t s) {
    const int bx = std::min(512, (M + (256 / LPR) - 1) / (256 / LPR));
    k_gemv_q20<SLOTS, LPR><<<bx, 256, 0, s>>>((const q20_block *)W, (const int8_t *)Aq,
                                             (const __half *)Ad, out, M, nblk);
}

inline void launch_gemv_q20(const void * W, const void * Aq, const void * Ad, float * out, int M,
                            int nblk, hipStream_t s) {
    if (nblk % Q2_0_PER_Q8) { fprintf(stderr, "gemv_q20: nblk %d is not a multiple of %d\n",
                                      nblk, Q2_0_PER_Q8); abort(); }
    const int lpr = q20_lpr_for(nblk), slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "gemv_q20: nblk %d needs more than 3 slots\n", nblk); abort(); }
    if (lpr == WAVE / 2) {
        if (slots == 1)      launch_gemv_q20_arm<WAVE / 2, 1>(W, Aq, Ad, out, M, nblk, s);
        else if (slots == 2) launch_gemv_q20_arm<WAVE / 2, 2>(W, Aq, Ad, out, M, nblk, s);
        else                 launch_gemv_q20_arm<WAVE / 2, 3>(W, Aq, Ad, out, M, nblk, s);
    } else {
        if (slots == 1)      launch_gemv_q20_arm<WAVE, 1>(W, Aq, Ad, out, M, nblk, s);
        else if (slots == 2) launch_gemv_q20_arm<WAVE, 2>(W, Aq, Ad, out, M, nblk, s);
        else                 launch_gemv_q20_arm<WAVE, 3>(W, Aq, Ad, out, M, nblk, s);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  q20 launch failed: %s (nblk %d)\n", hipGetErrorString(e), nblk);
}

template <int LPR, int SLOTS>
inline void launch_gemv_moe_union_q20_arm(const void * W, const void * Aq, const void * Ad,
                                          float * out, const int2 * assign, int rows, int nblk,
                                          int nassign, hipStream_t s) {
    const dim3 grid(moe_union_bx(rows, nassign), nassign);   // R120: see q8.hpp
    k_gemv_moe_union_q20<SLOTS, LPR><<<grid, 256, 0, s>>>((const q20_block *)W, (const int8_t *)Aq,
                                                         (const __half *)Ad, out, assign, rows, nblk);
}

inline void launch_gemv_moe_union_q20(const void * W, const void * Aq, const void * Ad, float * out,
                                      const int2 * assign, int rows, int nblk, int nassign,
                                      hipStream_t s) {
    if (nblk % Q2_0_PER_Q8) { fprintf(stderr, "moe_union_q20: nblk %d\n", nblk); abort(); }
    const int lpr = q20_lpr_for(nblk), slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "moe_union_q20: nblk %d needs more than 3 slots\n", nblk); abort(); }
    if (lpr == WAVE / 2) {
        if (slots == 1)      launch_gemv_moe_union_q20_arm<WAVE / 2, 1>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else if (slots == 2) launch_gemv_moe_union_q20_arm<WAVE / 2, 2>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else                 launch_gemv_moe_union_q20_arm<WAVE / 2, 3>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
    } else {
        if (slots == 1)      launch_gemv_moe_union_q20_arm<WAVE, 1>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else if (slots == 2) launch_gemv_moe_union_q20_arm<WAVE, 2>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else                 launch_gemv_moe_union_q20_arm<WAVE, 3>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  q20 union failed: %s (nblk %d)\n", hipGetErrorString(e), nblk);
}

} // namespace gfx906_qwen4
