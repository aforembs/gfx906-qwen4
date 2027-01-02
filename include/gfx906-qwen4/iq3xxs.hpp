// IQ3_XXS: the cheapest member of the codebook family the experts' gate/up projections use.
//
// R19 measured that 64% of the expert bytes -- every gate and up tensor in the model -- are
// IQ2/IQ3_S family (IQ2_S 10 tensors, IQ2_XS 10, IQ2_XXS 9, IQ3_S 13, IQ3_XXS 6 per projection,
// 13.68 GB each way), and R23 set the target they have to beat: the 227-404 GB/s that Q2_0's
// 256-entry table reaches at 0.2812 B/value.  This is the cheapest format in that family to
// decode, so it is the right one to measure first -- the same argument R20 made for IQ4_NL.
//
//   block_iq3_xxs { ggml_half d; uint8_t qs[96]; }     256 values, 98 bytes, 0.3828 B/value
//
//   qs[0..63]   8 sub-blocks of 32 values, 8 grid indices each (one index = 4 values)
//   qs[64..95]  4 bytes per sub-block: bits 0-6 sign byte for l=0, 7-13 l=1, 14-20 l=2,
//               21-27 l=3, 28-31 a 4-bit scale
//
// and the value is  y = d * (0.5 + scale) * 0.5 * iq3xxs_grid[index][j] * ±1, where the grid is
// 256 dwords of four int8 *magnitudes* (bytes 4..62, never zero) -- signs are separate, which is
// what makes this format cost more than a table lookup:
//
//   per 4 values:  1 LDS grid read + the sign mask + 1 V_DOT4
//
// The sign byte holds 7 bits for 8 values; the 8th is the parity of the 7 ("with xor we can
// correct the bit instead of having to mask it", llama.cpp's unpack_ksigns), so the device side
// reproduces it with popcount rather than a 128-byte table -- and the smoke test is what proves
// that, not the arithmetic.
//
// Negating a grid dword per byte is the expensive part, and there is a cheap way to do it that
// this format allows: the increment bytes are 0x00/0x01, so
//
//   signed = (grid ^ (inc * 0xFF)) + inc      inc has 1 in the byte whose sign bit is set
//
// is a correct per-byte negate *provided no grid byte is 0* -- because (255 - g) + 1 = 256 carries
// into the next byte exactly when g = 0.  iq3xxs_grid's bytes are 4..62 (checked over all 256
// entries above), so the three instructions are safe.
//
// The 0/1 form is the part that has to be tabulated: the sign *byte* is 7 bits for 8 values, so
// the natural per-byte masks (bits 0..3 in one dword, 4..7 in the other) are exactly what a
// 128-entry table keyed by those 7 bits can hold -- 1 KB of LDS, one read per 8 values.
// Deriving them arithmetically instead is a trap this round fell into: `sb & 0x08040201` gives
// bytes 0/1/2/4/8, not 0/1, and multiplying that by 0xFF carries into the neighbouring byte.  It
// looked right for nine of ten super-blocks of one row and then cost 15% of the tenth.
//
// Include *after* kernels/q8_gemv.hip: the device half uses WAVE, wave_sum, half_wave_sum.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include "gfx906-qwen4/q8.hpp"

namespace gfx906_qwen4 {

struct iq3xxs_block {          // 98 bytes, 256 values -- ggml's block_iq3_xxs
    __half  d;
    uint8_t qs[96];
};
static_assert(sizeof(iq3xxs_block) == 98, "iq3xxs_block must be ggml's 98 bytes");

constexpr int IQ3XXS_K = 256;                 // values per block (ggml's QK_K; not included
                                              // from q4k.hpp so this header stands alone)
constexpr int IQ3XXS_SUB = 8;                 // 32-value sub-blocks per block
constexpr int IQ3XXS_SUPER = IQ3XXS_K / QK8_0;   // 256 / 32: Q8 blocks per IQ3_XXS block
constexpr int IQ3XXS_GRID = 256;

// The grid, verbatim from ggml-common.h (256 dwords, four int8 magnitudes each, 4..62).
static const uint32_t iq3xxs_grid_h[IQ3XXS_GRID] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};

// ---------------------------------------------------------------- host side

inline void dequantize_row_iq3xxs(const iq3xxs_block * x, float * y, int k) {
    const int nb = k / IQ3XXS_K;
    for (int i = 0; i < nb; ++i) {
        const float d = __half2float(x[i].d);
        const uint8_t * qs = x[i].qs;
        const uint8_t * ss = qs + IQ3XXS_K / 4;                 // 64 grid indices, then scale+signs
        for (int ib = 0; ib < IQ3XXS_SUB; ++ib) {
            const uint32_t aux = (uint32_t)ss[4 * ib] | ((uint32_t)ss[4 * ib + 1] << 8) |
                                 ((uint32_t)ss[4 * ib + 2] << 16) | ((uint32_t)ss[4 * ib + 3] << 24);
            const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const int v7 = (aux >> (7 * l)) & 127;
                const uint8_t signs = (uint8_t)(v7 ^ ((__builtin_popcount(v7) & 1) << 7));
                const uint8_t * g0 = (const uint8_t *)&iq3xxs_grid_h[qs[8 * ib + 2 * l + 0]];
                const uint8_t * g1 = (const uint8_t *)&iq3xxs_grid_h[qs[8 * ib + 2 * l + 1]];
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * (float)g0[j] * ((signs >> j) & 1 ? -1.f : 1.f);
                    y[j + 4] = db * (float)g1[j] * ((signs >> (j + 4)) & 1 ? -1.f : 1.f);
                }
                y += 8;
            }
        }
    }
}

// Reference dot of one IQ3_XXS row against a Q8 SoA activation (nblk 32-value blocks).  Written
// per value on purpose: the kernel does it per 4 values with a table and a sign mask, so the two
// agree only if both the grid indexing and the parity trick are right.
inline float dot_iq3xxs_q8_ref(const iq3xxs_block * w, const int8_t * aq, const __half * ad,
                               int nblk) {
    float acc = 0.f;
    for (int b = 0; b < nblk; ++b) {
        const iq3xxs_block & blk = w[b / IQ3XXS_SUPER];
        const int ib = b % IQ3XXS_SUPER;
        const uint8_t * qs = blk.qs;
        const uint8_t * ss = qs + IQ3XXS_K / 4;
        const uint32_t aux = (uint32_t)ss[4 * ib] | ((uint32_t)ss[4 * ib + 1] << 8) |
                             ((uint32_t)ss[4 * ib + 2] << 16) | ((uint32_t)ss[4 * ib + 3] << 24);
        const float db = __half2float(blk.d) * (0.5f + (float)(aux >> 28)) * 0.5f;
        int isum = 0;
        for (int e = 0; e < 8; ++e) {
            const int v7 = (aux >> (7 * (e / 2))) & 127;
            const uint8_t signs = (uint8_t)(v7 ^ ((__builtin_popcount(v7) & 1) << 7));
            const uint8_t * g = (const uint8_t *)&iq3xxs_grid_h[qs[8 * ib + e]];
            for (int j = 0; j < 4; ++j) {
                const int bit = (e & 1) ? j + 4 : j;
                const int v = g[j] * ((signs >> bit) & 1 ? -1 : 1);
                isum += v * (int)aq[b * QK8_0 + e * 4 + j];
            }
        }
        acc += db * __half2float(ad[b]) * (float)isum;
    }
    return acc;
}

// Packer for the bench: scale 0 (db = d/4), d chosen so grid magnitude 62 covers the row's
// 64-value maximum, signs from the sign of each value, and the nearest of the 256 grid entries
// for each group of four.  Not llama.cpp's iterative quantiser -- the benches are about layout
// and decode cost, and the references dequantise whatever lands in the block (R16's rule).
inline void pack_iq3xxs_row(const float * x, iq3xxs_block * out, int K) {
    const int nb = K / IQ3XXS_K;
    for (int i = 0; i < nb; ++i) {
        iq3xxs_block & blk = out[i];
        // one scale for the whole block here: 0 means db = d*0.25
        float amax = 0.f;
        for (int j = 0; j < IQ3XXS_K; ++j) amax = std::max(amax, fabsf(x[i * IQ3XXS_K + j]));
        const float db = amax > 0.f ? amax / 62.f : 1.f;
        blk.d = __float2half(db * 4.f);
        for (int ib = 0; ib < IQ3XXS_SUB; ++ib) {
            uint32_t aux = 0;                              // scale 0 in bits 28-31
            for (int l = 0; l < 4; ++l) {
                int signs = 0;
                for (int e = 0; e < 2; ++e) {
                    const int base = i * IQ3XXS_K + ib * 32 + l * 8 + e * 4;
                    int t[4];
                    for (int j = 0; j < 4; ++j) {
                        const float v = x[base + j] / db;
                        const int q = (int)lrintf(v);
                        if (q < 0) signs |= 1 << (e * 4 + j);
                        t[j] = std::abs(q);
                    }
                    int best = 0; float bd = 1e30f;
                    for (int g = 0; g < IQ3XXS_GRID; ++g) {
                        const uint32_t gw = iq3xxs_grid_h[g];
                        float d2 = 0.f;
                        for (int j = 0; j < 4; ++j) {
                            const float df = (float)((gw >> (8 * j)) & 0xFF) - (float)t[j];
                            d2 += df * df;
                        }
                        if (d2 < bd) { bd = d2; best = g; }
                    }
                    blk.qs[8 * ib + 2 * l + e] = (uint8_t)best;
                }
                // 7 stored bits for 8 signs, with bit 7 recoverable as the parity of them
                signs &= 127;
                if (__builtin_popcount(signs) & 1) signs ^= 128;
                aux |= (uint32_t)(signs & 127) << (7 * l);
            }
            uint8_t * ss = blk.qs + IQ3XXS_K / 4;
            ss[4 * ib + 0] = (uint8_t)(aux & 0xFF);
            ss[4 * ib + 1] = (uint8_t)((aux >> 8) & 0xFF);
            ss[4 * ib + 2] = (uint8_t)((aux >> 16) & 0xFF);
            ss[4 * ib + 3] = (uint8_t)((aux >> 24) & 0xFF);
        }
    }
}

// ---------------------------------------------------------------- device side

// One lane per 32-value sub-block.  The grid lives in LDS (1 KB, one dword per thread of a
// 256-thread block); the scale+sign dword is read as four bytes because a 98-byte block makes it
// 2-byte aligned at best -- the arena could pad blocks to 4 at load, and that is worth about ten
// instructions per 32 values (noted in R24, not done here: this measures the shipped layout).
__device__ inline int dot32_iq3xxs(const uint8_t * qs, uint32_t aux, const int * a,
                                   const uint32_t * grid, const uint2 * signs) {
    int isum = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint2 inc = signs[(aux >> (7 * l)) & 127];
        const uint32_t g0 = grid[qs[2 * l + 0]];
        const uint32_t g1 = grid[qs[2 * l + 1]];
        // per-byte negate; safe because every grid byte is 4..62 (see the header)
        const int w0 = negate4(g0, inc.x);
        const int w1 = negate4(g1, inc.y);
        isum = __builtin_amdgcn_sdot4(w0, a[2 * l + 0], isum, false);
        isum = __builtin_amdgcn_sdot4(w1, a[2 * l + 1], isum, false);
    }
    return isum;
}

// The scale is per 32-value sub-block: db = d * (0.5 + (aux >> 28)) * 0.5
__device__ inline float iq3xxs_scale(uint32_t aux) { return (0.5f + (float)(aux >> 28)) * 0.5f; }

__device__ inline uint32_t iq3xxs_aux(const uint8_t * ss /* = qs + 64 */, int ib) {
    const uint8_t * p = ss + 4 * ib;      // 2-byte aligned at best
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ inline void iq3xxs_build_grid(uint32_t * grid, uint2 * signs, int tid, int nthreads) {
    for (int g = tid; g < IQ3XXS_GRID; g += nthreads) grid[g] = iq3xxs_grid_h[g];
    build_sign_pair_table(signs, tid, nthreads);     // shared with IQ2_XXS (kernels/q8_gemv.hip)
}

template <int SLOTS, int LPR = WAVE>
__global__ __launch_bounds__(256, 2)
void k_gemv_iq3xxs(const iq3xxs_block * __restrict__ W, const int8_t * __restrict__ Aq,
                   const __half * __restrict__ Ad, float * __restrict__ out, int M, int nblk) {
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;

    __shared__ uint32_t grid[IQ3XXS_GRID];
    __shared__ uint2 signs[128];
    iq3xxs_build_grid(grid, signs, threadIdx.x, blockDim.x);

    int aq[SLOTS][8];
    float asc[SLOTS];
    uint32_t aux[SLOTS];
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
        aux[s] = 0;
    }

    const int super_row = nblk / IQ3XXS_SUPER;
    for (int r = (blockIdx.x * NGRP + grp); r < M; r += stride) {
        const iq3xxs_block * wr = W + (size_t)r * super_row;
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const int b = ll + s * LPR;
            if (b >= nblk) continue;              // predicated, not a wave exit
            const iq3xxs_block & blk = wr[b / IQ3XXS_SUPER];
            const int ib = b % IQ3XXS_SUPER;
            const uint32_t a32 = iq3xxs_aux(blk.qs + IQ3XXS_K / 4, ib);
            const float db = __half2float(blk.d) * asc[s] * iq3xxs_scale(a32);
            acc += db * (float)dot32_iq3xxs(blk.qs + 8 * ib, a32, aq[s], grid, signs);
        }
        const float v = (LPR == WAVE) ? wave_sum(acc, ll)
                         : (LPR == WAVE / 2) ? half_wave_sum(acc) : lpr_sum<LPR>(acc);
        if (ll == 0) out[r] = v;
    }
}

template <int SLOTS, int LPR = WAVE, int ROWS = 4>
__global__ __launch_bounds__(256, 2)
void k_gemv_moe_union_iq3xxs(const iq3xxs_block * __restrict__ W, const int8_t * __restrict__ Aq,
                             const __half * __restrict__ Ad, float * __restrict__ out,
                             const int2 * __restrict__ assign, int rows, int nblk) {
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;
    const int a = blockIdx.y;

    __shared__ uint32_t grid[IQ3XXS_GRID];
    __shared__ uint2 signs[128];
    iq3xxs_build_grid(grid, signs, threadIdx.x, blockDim.x);

    const int2 sel = assign[a];
    const int super_row = nblk / IQ3XXS_SUPER;
    const iq3xxs_block * wbase = W + (size_t)sel.x * rows * super_row;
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
            const iq3xxs_block * wr = wbase + (size_t)row * super_row;
            float acc = 0.f;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int b = ll + s * LPR;
                if (b >= nblk) continue;                  // predicated, not a wave exit
                const iq3xxs_block & blk = wr[b / IQ3XXS_SUPER];
                const int ib = b % IQ3XXS_SUPER;
                const uint32_t a32 = iq3xxs_aux(blk.qs + IQ3XXS_K / 4, ib);
                const float db = __half2float(blk.d) * asc[s] * iq3xxs_scale(a32);
                acc += db * (float)dot32_iq3xxs(blk.qs + 8 * ib, a32, aq[s], grid, signs);
            }
            const float v = (LPR == WAVE) ? wave_sum(acc, ll)
                         : (LPR == WAVE / 2) ? half_wave_sum(acc) : lpr_sum<LPR>(acc);
            if (ll == 0) obase[row] = v;
        }
    }
}

// Lanes per row: R22's table -- 32 below 96 blocks, 64 above (gate|up is 80).
constexpr int iq3xxs_lpr_for(int nblk) { return nblk <= 16 ? WAVE / 4 : (nblk <= 96 ? WAVE / 2 : WAVE); }
constexpr int iq3xxs_lpr_group_for(int nblk) { return nblk <= 16 ? WAVE / 4 : iq3xxs_lpr_for(nblk); }

template <int LPR, int SLOTS>
inline void launch_gemv_iq3xxs_arm(const void * W, const void * Aq, const void * Ad, float * out,
                                   int M, int nblk, hipStream_t s) {
    const int bx = std::min(512, (M + (256 / LPR) - 1) / (256 / LPR));
    k_gemv_iq3xxs<SLOTS, LPR><<<bx, 256, 0, s>>>((const iq3xxs_block *)W, (const int8_t *)Aq,
                                                 (const __half *)Ad, out, M, nblk);
}

inline void launch_gemv_iq3xxs(const void * W, const void * Aq, const void * Ad, float * out,
                               int M, int nblk, hipStream_t s) {
    if (nblk % IQ3XXS_SUPER) { fprintf(stderr, "gemv_iq3xxs: nblk %d is not a multiple of %d\n",
                                       nblk, IQ3XXS_SUPER); abort(); }
    const int lpr = iq3xxs_lpr_for(nblk), slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "gemv_iq3xxs: nblk %d needs more than 3 slots\n", nblk); abort(); }
    if (lpr == WAVE / 4) {
        if (slots == 1)      launch_gemv_iq3xxs_arm<WAVE / 4, 1>(W, Aq, Ad, out, M, nblk, s);
    } else if (lpr == WAVE / 2) {
        if (slots == 1)      launch_gemv_iq3xxs_arm<WAVE / 2, 1>(W, Aq, Ad, out, M, nblk, s);
        else if (slots == 2) launch_gemv_iq3xxs_arm<WAVE / 2, 2>(W, Aq, Ad, out, M, nblk, s);
        else                 launch_gemv_iq3xxs_arm<WAVE / 2, 3>(W, Aq, Ad, out, M, nblk, s);
    } else {
        if (slots == 1)      launch_gemv_iq3xxs_arm<WAVE, 1>(W, Aq, Ad, out, M, nblk, s);
        else if (slots == 2) launch_gemv_iq3xxs_arm<WAVE, 2>(W, Aq, Ad, out, M, nblk, s);
        else                 launch_gemv_iq3xxs_arm<WAVE, 3>(W, Aq, Ad, out, M, nblk, s);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  iq3xxs launch failed: %s (nblk %d)\n", hipGetErrorString(e), nblk);
}

template <int LPR, int SLOTS>
inline void launch_gemv_moe_union_iq3xxs_arm(const void * W, const void * Aq, const void * Ad,
                                             float * out, const int2 * assign, int rows, int nblk,
                                             int nassign, hipStream_t s) {
    if (nassign < 32) {   // R162: see iq3s.hpp
        const dim3 grid(moe_union_bx(rows, nassign, 3, 256 / LPR), nassign);
        k_gemv_moe_union_iq3xxs<SLOTS, LPR, 3><<<grid, 256, 0, s>>>(
            (const iq3xxs_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, rows, nblk);
        return;
    }
    const dim3 grid(moe_union_bx(rows, nassign, 4, 256 / LPR), nassign);   // R120/R159: see q8.hpp
    k_gemv_moe_union_iq3xxs<SLOTS, LPR><<<grid, 256, 0, s>>>(
        (const iq3xxs_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, rows, nblk);
}

inline void launch_gemv_moe_union_iq3xxs(const void * W, const void * Aq, const void * Ad,
                                         float * out, const int2 * assign, int rows, int nblk,
                                         int nassign, hipStream_t s) {
    if (nblk % IQ3XXS_SUPER) { fprintf(stderr, "moe_union_iq3xxs: nblk %d\n", nblk); abort(); }
    const int lpr = iq3xxs_lpr_for(nblk), slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "moe_union_iq3xxs: nblk %d\n", nblk); abort(); }
    if (lpr == WAVE / 4) {
        if (slots == 1)      launch_gemv_moe_union_iq3xxs_arm<WAVE / 4, 1>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
    } else if (lpr == WAVE / 2) {
        if (slots == 1)      launch_gemv_moe_union_iq3xxs_arm<WAVE / 2, 1>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else if (slots == 2) launch_gemv_moe_union_iq3xxs_arm<WAVE / 2, 2>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else                 launch_gemv_moe_union_iq3xxs_arm<WAVE / 2, 3>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
    } else {
        if (slots == 1)      launch_gemv_moe_union_iq3xxs_arm<WAVE, 1>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else if (slots == 2) launch_gemv_moe_union_iq3xxs_arm<WAVE, 2>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else                 launch_gemv_moe_union_iq3xxs_arm<WAVE, 3>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  iq3xxs union failed: %s (nblk %d)\n", hipGetErrorString(e), nblk);
}


// R131: grouped IQ3_XXS union.
__device__ inline void decode32_iq3xxs(const uint8_t * qs, uint32_t aux, const uint32_t * grid,
                                       const uint2 * signs, int w[8]) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint2 inc = signs[(aux >> (7 * l)) & 127];
        w[2 * l + 0] = negate4(grid[qs[2 * l + 0]], inc.x);
        w[2 * l + 1] = negate4(grid[qs[2 * l + 1]], inc.y);
    }
}

template <int SLOTS, int LPR, int G, int ROWS = 4>
__global__ __launch_bounds__(256, 2)
void k_gemv_moe_group_iq3xxs(const iq3xxs_block * __restrict__ W, const int8_t * __restrict__ Aq,
                             const __half * __restrict__ Ad, float * __restrict__ out,
                             const int2 * __restrict__ assign, const int * __restrict__ order,
                             const int * __restrict__ off, const int2 * __restrict__ gdesc,
                             const int * __restrict__ ngroups, int rows, int nblk) {
    const int gid = blockIdx.y;
    if (gid >= ngroups[0]) return;
    const int2 gd = gdesc[gid];
    const int slot = gd.x, beg = gd.y;
    const int ng = min(G, off[slot + 1] - beg);
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;

    __shared__ uint32_t grid[IQ3XXS_GRID];
    __shared__ uint2 signs[128];
    iq3xxs_build_grid(grid, signs, threadIdx.x, blockDim.x);

    const int super_row = nblk / IQ3XXS_SUPER;
    const iq3xxs_block * wbase = W + (size_t)slot * rows * super_row;

    int aq[G][SLOTS][8];
    float asc[G][SLOTS];
#pragma unroll
    for (int gj = 0; gj < G; ++gj) {
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const int b = ll + s * LPR;
            if (b < nblk) {
                const int2 sel = assign[order[beg + gj]];
                const int4 * ap = reinterpret_cast<const int4 *>(
                    Aq + (size_t)sel.y * nblk * QK8_0) + 2 * b;
                const int4 a0 = ap[0], a1 = ap[1];
                aq[gj][s][0] = a0.x; aq[gj][s][1] = a0.y; aq[gj][s][2] = a0.z; aq[gj][s][3] = a0.w;
                aq[gj][s][4] = a1.x; aq[gj][s][5] = a1.y; aq[gj][s][6] = a1.z; aq[gj][s][7] = a1.w;
                asc[gj][s] = __half2float(Ad[(size_t)sel.y * nblk + b]);
            } else {
                asc[gj][s] = 0.f;
#pragma unroll
                for (int m = 0; m < 8; ++m) aq[gj][s][m] = 0;
            }
        }
    }

    auto run_rows = [&](auto full_c) {
        constexpr bool FULL = decltype(full_c)::value;
    for (int r0 = (blockIdx.x * NGRP + grp) * ROWS; r0 < rows; r0 += stride * ROWS) {
#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= rows) break;
            const iq3xxs_block * wr = wbase + (size_t)row * super_row;
            float acc[G];
#pragma unroll
            for (int gj = 0; gj < G; ++gj) acc[gj] = 0.f;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int b = ll + s * LPR;
                if (b >= nblk) continue;
                const iq3xxs_block & blk = wr[b / IQ3XXS_SUPER];
                const int ib = b % IQ3XXS_SUPER;
                const uint32_t a32 = iq3xxs_aux(blk.qs + IQ3XXS_K / 4, ib);
                int w[8];
                decode32_iq3xxs(blk.qs + 8 * ib, a32, grid, signs, w);
                const float hd = __half2float(blk.d);
                const float sc = iq3xxs_scale(a32);
                int isum[G];
#pragma unroll
                for (int gj = 0; gj < G; ++gj) isum[gj] = 0;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
#pragma unroll
                    for (int gj = 0; gj < G; ++gj) {
                        if (FULL || gj < ng)
                            isum[gj] = __builtin_amdgcn_sdot4(w[m], aq[gj][s][m], isum[gj], false);
                    }
                }
#pragma unroll
                for (int gj = 0; gj < G; ++gj) {
                    if (!FULL && gj >= ng) continue;
                    acc[gj] += (hd * asc[gj][s] * sc) * (float)isum[gj];
                }
            }
#pragma unroll
            for (int gj = 0; gj < G; ++gj) {
                if (gj >= ng) continue;
                const float v = (LPR == WAVE) ? wave_sum(acc[gj], ll)
                           : (LPR == WAVE / 2) ? half_wave_sum(acc[gj]) : lpr_sum<LPR>(acc[gj]);
                if (ll == 0) out[(size_t)order[beg + gj] * (size_t)rows + row] = v;
            }
        }
    }
    };
    if (ng == G) run_rows(std::true_type{});
    else run_rows(std::false_type{});
}

// R138: staged-LDS grouped arm with the stride-12-int activation layout; G=4 fits two CTAs and beats
// the old register arm on both VGPR pressure and weight-decode amortisation.
template <int SLOTS, int LPR, int G, int ROWS = 4>
__global__ __launch_bounds__(256, 2)
void k_gemv_moe_group_iq3xxs_lds(const iq3xxs_block * __restrict__ W, const int8_t * __restrict__ Aq,
                                 const __half * __restrict__ Ad, float * __restrict__ out,
                                 const int2 * __restrict__ assign, const int * __restrict__ order,
                                 const int * __restrict__ off, const int2 * __restrict__ gdesc,
                                 const int * __restrict__ ngroups, int rows, int nblk) {
    const int gid = blockIdx.y;
    if (gid >= ngroups[0]) return;
    const int2 gd = gdesc[gid];
    const int slot = gd.x, beg = gd.y;
    const int ng = min(G, off[slot + 1] - beg);
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;

    __shared__ uint32_t grid[IQ3XXS_GRID];
    __shared__ uint2 signs[128];
    iq3xxs_build_grid(grid, signs, threadIdx.x, blockDim.x);

    extern __shared__ int8_t smem[];
    int * s_a = reinterpret_cast<int *>(smem);
    float * s_d = reinterpret_cast<float *>(smem + (size_t)G * SLOTS * LPR * 12 * sizeof(int));
    const int nslot = ng * SLOTS * LPR;
    for (int i = threadIdx.x; i < nslot; i += 256) {
        const int ll_ = i % LPR;
        const int rest = i / LPR;
        const int s_ = rest % SLOTS;
        const int gj = rest / SLOTS;
        const int b = ll_ + s_ * LPR;
        int4 a0 = make_int4(0, 0, 0, 0), a1 = make_int4(0, 0, 0, 0);
        float d = 0.f;
        if (gj < ng && b < nblk) {
            const int2 sel = assign[order[beg + gj]];
            const int4 * ap = reinterpret_cast<const int4 *>(
                Aq + (size_t)sel.y * nblk * QK8_0) + 2 * b;
            a0 = ap[0]; a1 = ap[1];
            d = __half2float(Ad[(size_t)sel.y * nblk + b]);
        }
        int * dst = s_a + (size_t)i * 12;
        dst[0] = a0.x; dst[1] = a0.y; dst[2] = a0.z; dst[3] = a0.w;
        dst[4] = a1.x; dst[5] = a1.y; dst[6] = a1.z; dst[7] = a1.w;
        s_d[i] = d;
    }
    __syncthreads();

    const int super_row = nblk / IQ3XXS_SUPER;
    const iq3xxs_block * wbase = W + (size_t)slot * rows * super_row;

    auto run_rows = [&](auto full_c) {
        constexpr bool FULL = decltype(full_c)::value;
        for (int r0 = (blockIdx.x * NGRP + grp) * ROWS; r0 < rows; r0 += stride * ROWS) {
#pragma unroll 1
            for (int r = 0; r < ROWS; ++r) {
                const int row = r0 + r;
                if (row >= rows) break;
                const iq3xxs_block * wr = wbase + (size_t)row * super_row;
                float acc[G];
#pragma unroll
                for (int gj = 0; gj < G; ++gj) acc[gj] = 0.f;
#pragma unroll
                for (int s = 0; s < SLOTS; ++s) {
                    const int b = ll + s * LPR;
                    if (b >= nblk) continue;
                    const iq3xxs_block & blk = wr[b / IQ3XXS_SUPER];
                    const int ib = b % IQ3XXS_SUPER;
                    const uint32_t a32 = iq3xxs_aux(blk.qs + IQ3XXS_K / 4, ib);
                    int w[8];
                    decode32_iq3xxs(blk.qs + 8 * ib, a32, grid, signs, w);
                    const float hd = __half2float(blk.d);
                    const float sc = iq3xxs_scale(a32);
#pragma unroll
                    for (int gj = 0; gj < G; ++gj) {
                        if (!FULL && gj >= ng) continue;
                        const int idx = (gj * SLOTS + s) * LPR + ll;
                        const int4 * ap = reinterpret_cast<const int4 *>(s_a + (size_t)idx * 12);
                        const int4 a0 = ap[0], a1 = ap[1];
                        const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                        int isum = 0;
#pragma unroll
                        for (int m = 0; m < 8; ++m)
                            isum = __builtin_amdgcn_sdot4(w[m], a[m], isum, false);
                        acc[gj] += (hd * s_d[idx] * sc) * (float)isum;
                    }
                }
#pragma unroll
                for (int gj = 0; gj < G; ++gj) {
                    if (gj >= ng) continue;
                    const float v = (LPR == WAVE) ? wave_sum(acc[gj], ll)
                               : (LPR == WAVE / 2) ? half_wave_sum(acc[gj]) : lpr_sum<LPR>(acc[gj]);
                    if (ll == 0) out[(size_t)order[beg + gj] * (size_t)rows + row] = v;
                }
            }
        }
    };
    if (ng == G) run_rows(std::true_type{});
    else run_rows(std::false_type{});
}

template <int LPR, int SLOTS, int G>
inline void launch_gemv_moe_group_iq3xxs_arm(const void * W, const void * Aq, const void * Ad,
                                             float * out, const int2 * assign, const int * order,
                                             const int * off, const int2 * gdesc, const int * ngroups,
                                             int rows, int nblk, int nassign, hipStream_t s) {
    const int ngm = (G == 8) ? moe_group_ng_max8 : moe_group_ng_max;
    const int gy = (ngm > 0 && ngm < nassign) ? ngm : nassign;
    const dim3 grid(moe_group_bx_pick(rows, nassign, 3), gy);
    {
        const size_t lds = (size_t)G * SLOTS * LPR * 52;
        k_gemv_moe_group_iq3xxs_lds<SLOTS, LPR, G><<<grid, 256, lds, s>>>(
            (const iq3xxs_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, order, off,
            gdesc, ngroups, rows, nblk);
    }
}

inline void launch_gemv_moe_group_iq3xxs(const void * W, const void * Aq, const void * Ad, float * out,
                                         const int2 * assign, const int * order, const int * off,
                                         const int2 * gdesc, const int * ngroups, int rows, int nblk,
                                         int nassign, hipStream_t s) {
    if (nblk % IQ3XXS_SUPER) { fprintf(stderr, "moe_group_iq3xxs: nblk %d\n", nblk); abort(); }
    const int lpr = iq3xxs_lpr_group_for(nblk), slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "moe_group_iq3xxs: nblk %d\n", nblk); abort(); }
    auto go = [&](auto lpr_c, auto slots_c) {
        if (moe_group_g_iq3xxs == 8)
            launch_gemv_moe_group_iq3xxs_arm<decltype(lpr_c)::value, decltype(slots_c)::value, 8>(
                W, Aq, Ad, out, assign, order, off, gdesc, ngroups, rows, nblk, nassign, s);
        else
            launch_gemv_moe_group_iq3xxs_arm<decltype(lpr_c)::value, decltype(slots_c)::value, 4>(
                W, Aq, Ad, out, assign, order, off, gdesc, ngroups, rows, nblk, nassign, s);
    };
    if (lpr == WAVE / 4) {
        go(std::integral_constant<int, WAVE / 4>{}, std::integral_constant<int, 1>{});
    } else if (lpr == WAVE / 2) {
        if (slots == 1) go(std::integral_constant<int, WAVE / 2>{}, std::integral_constant<int, 1>{});
        else if (slots == 2) go(std::integral_constant<int, WAVE / 2>{}, std::integral_constant<int, 2>{});
        else go(std::integral_constant<int, WAVE / 2>{}, std::integral_constant<int, 3>{});
    } else {
        if (slots == 1) go(std::integral_constant<int, WAVE>{}, std::integral_constant<int, 1>{});
        else if (slots == 2) go(std::integral_constant<int, WAVE>{}, std::integral_constant<int, 2>{});
        else go(std::integral_constant<int, WAVE>{}, std::integral_constant<int, 3>{});
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  iq3xxs group failed: %s (nblk %d)\n", hipGetErrorString(e), nblk);
}

} // namespace gfx906_qwen4
