// IQ2_XXS: the smallest pack in the file, and the family's byte limit.
//
// R24 measured IQ3_XXS at 170-253 GB/s and concluded that the packed gate|up wins for the tier
// even though it loses 4-16% of time to a Q8 repack.  IQ2_XXS is the same decode with half the
// grid entries: 0.2578 B/value (4.1x fewer bytes than a Q8 repack), and its grid entry covers
// *eight* values instead of four -- so the per-value instruction count should be nearly the same
// while the bytes drop 1.5x again.  That is the prediction this round tests: if time per value is
// flat across the family, the format choice is decided by the arena alone, and the family's
// smallest member is the right one.
//
//   block_iq2_xxs { ggml_half d; uint16_t qs[32]; }     256 values, 66 bytes, 0.2578 B/value
//
//   per 32-value sub-block: 8 bytes at qs + 8*ib
//     [0..3]  4 grid indices, one per 8 values
//     [4..7]  bits 0-6 sign byte for l=0, 7-13 l=1, 14-20 l=2, 21-27 l=3, 28-31 the scale
//   value = d * (0.5 + scale) * 0.25 * iq2xxs_grid[index][j] * ±1,   grid bytes 8..43
//
// The sign byte is the same 8-bits-per-8-values layout as IQ3_XXS (7 stored + parity), so the
// tabulated increment masks and the per-byte negate are shared with it, in kernels/q8_gemv.hip.
//
// Include *after* kernels/q8_gemv.hip: the device half uses WAVE, wave_sum, half_wave_sum,
// build_sign_pair_table and negate4.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include "gfx906-qwen4/q8.hpp"

namespace gfx906_qwen4 {

struct iq2xxs_block {          // 66 bytes, 256 values -- ggml's block_iq2_xxs
    __half   d;
    uint16_t qs[32];
};
static_assert(sizeof(iq2xxs_block) == 66, "iq2xxs_block must be ggml's 66 bytes");

constexpr int IQ2XXS_K = 256;                 // values per block
constexpr int IQ2XXS_SUB = 8;                 // 32-value sub-blocks per block
constexpr int IQ2XXS_SUPER = IQ2XXS_K / QK8_0;    // Q8 blocks per IQ2_XXS block
constexpr int IQ2XXS_GRID = 256;

// The grid, verbatim from ggml-common.h (256 entries of eight int8 magnitudes, 8..43).
static const uint64_t iq2xxs_grid_h[IQ2XXS_GRID] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x08080808082b0808ULL,
    0x08080808082b082bULL, 0x08080808082b2b08ULL, 0x08080808082b2b2bULL, 0x0808080819080819ULL,
    0x0808080819081908ULL, 0x0808080819190808ULL, 0x0808080819192b08ULL, 0x08080808192b0819ULL,
    0x08080808192b1908ULL, 0x080808082b080808ULL, 0x080808082b08082bULL, 0x080808082b082b2bULL,
    0x080808082b2b082bULL, 0x0808081908080819ULL, 0x0808081908081908ULL, 0x0808081908190808ULL,
    0x0808081908191919ULL, 0x0808081919080808ULL, 0x080808192b081908ULL, 0x080808192b192b08ULL,
    0x0808082b08080808ULL, 0x0808082b0808082bULL, 0x0808082b082b082bULL, 0x0808082b2b08082bULL,
    0x0808190808080819ULL, 0x0808190808081908ULL, 0x0808190808190808ULL, 0x08081908082b0819ULL,
    0x08081908082b1908ULL, 0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819082b08ULL,
    0x08081908192b0808ULL, 0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b190808ULL,
    0x080819082b2b1908ULL, 0x0808191908080808ULL, 0x080819190808082bULL, 0x0808191908082b08ULL,
    0x08081919082b0808ULL, 0x080819191908192bULL, 0x08081919192b2b19ULL, 0x080819192b080808ULL,
    0x080819192b190819ULL, 0x0808192b08082b19ULL, 0x0808192b08190808ULL, 0x0808192b19080808ULL,
    0x0808192b2b081908ULL, 0x0808192b2b2b1908ULL, 0x08082b0808080808ULL, 0x08082b0808081919ULL,
    0x08082b0808082b08ULL, 0x08082b0808191908ULL, 0x08082b08082b2b08ULL, 0x08082b0819080819ULL,
    0x08082b0819081908ULL, 0x08082b0819190808ULL, 0x08082b081919082bULL, 0x08082b082b082b08ULL,
    0x08082b1908081908ULL, 0x08082b1919080808ULL, 0x08082b2b0808082bULL, 0x08082b2b08191908ULL,
    0x0819080808080819ULL, 0x0819080808081908ULL, 0x0819080808190808ULL, 0x08190808082b0819ULL,
    0x0819080819080808ULL, 0x08190808192b0808ULL, 0x081908082b081908ULL, 0x081908082b190808ULL,
    0x081908082b191919ULL, 0x0819081908080808ULL, 0x0819081908082b08ULL, 0x08190819082b0808ULL,
    0x0819081919190808ULL, 0x0819081919192b2bULL, 0x081908192b080808ULL, 0x0819082b082b1908ULL,
    0x0819082b19081919ULL, 0x0819190808080808ULL, 0x0819190808082b08ULL, 0x08191908082b0808ULL,
    0x08191908082b1919ULL, 0x0819190819082b19ULL, 0x081919082b080808ULL, 0x0819191908192b08ULL,
    0x08191919192b082bULL, 0x0819192b08080808ULL, 0x0819192b0819192bULL, 0x08192b0808080819ULL,
    0x08192b0808081908ULL, 0x08192b0808190808ULL, 0x08192b0819080808ULL, 0x08192b082b080819ULL,
    0x08192b1908080808ULL, 0x08192b1908081919ULL, 0x08192b192b2b0808ULL, 0x08192b2b19190819ULL,
    0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808082b2bULL, 0x082b080819081908ULL,
    0x082b0808192b0819ULL, 0x082b08082b080808ULL, 0x082b08082b08082bULL, 0x082b0819082b2b19ULL,
    0x082b081919082b08ULL, 0x082b082b08080808ULL, 0x082b082b0808082bULL, 0x082b190808080819ULL,
    0x082b190808081908ULL, 0x082b190808190808ULL, 0x082b190819080808ULL, 0x082b19081919192bULL,
    0x082b191908080808ULL, 0x082b191919080819ULL, 0x082b1919192b1908ULL, 0x082b192b2b190808ULL,
    0x082b2b0808082b08ULL, 0x082b2b08082b0808ULL, 0x082b2b082b191908ULL, 0x082b2b2b19081908ULL,
    0x1908080808080819ULL, 0x1908080808081908ULL, 0x1908080808190808ULL, 0x1908080808192b08ULL,
    0x19080808082b0819ULL, 0x19080808082b1908ULL, 0x1908080819080808ULL, 0x1908080819082b08ULL,
    0x190808081919192bULL, 0x19080808192b0808ULL, 0x190808082b080819ULL, 0x190808082b081908ULL,
    0x190808082b190808ULL, 0x1908081908080808ULL, 0x19080819082b0808ULL, 0x19080819192b0819ULL,
    0x190808192b080808ULL, 0x190808192b081919ULL, 0x1908082b08080819ULL, 0x1908082b08190808ULL,
    0x1908082b19082b08ULL, 0x1908082b1919192bULL, 0x1908082b192b2b08ULL, 0x1908190808080808ULL,
    0x1908190808082b08ULL, 0x19081908082b0808ULL, 0x190819082b080808ULL, 0x190819082b192b19ULL,
    0x190819190819082bULL, 0x19081919082b1908ULL, 0x1908192b08080808ULL, 0x19082b0808080819ULL,
    0x19082b0808081908ULL, 0x19082b0808190808ULL, 0x19082b0819080808ULL, 0x19082b0819081919ULL,
    0x19082b1908080808ULL, 0x19082b1919192b08ULL, 0x19082b19192b0819ULL, 0x19082b192b08082bULL,
    0x19082b2b19081919ULL, 0x19082b2b2b190808ULL, 0x1919080808080808ULL, 0x1919080808082b08ULL,
    0x1919080808190819ULL, 0x1919080808192b19ULL, 0x19190808082b0808ULL, 0x191908082b080808ULL,
    0x191908082b082b08ULL, 0x1919081908081908ULL, 0x191908191908082bULL, 0x191908192b2b1908ULL,
    0x1919082b2b190819ULL, 0x191919082b190808ULL, 0x191919082b19082bULL, 0x1919191908082b2bULL,
    0x1919192b08080819ULL, 0x1919192b19191908ULL, 0x19192b0808080808ULL, 0x19192b0808190819ULL,
    0x19192b0808192b19ULL, 0x19192b08192b1908ULL, 0x19192b1919080808ULL, 0x19192b2b08082b08ULL,
    0x192b080808081908ULL, 0x192b080808190808ULL, 0x192b080819080808ULL, 0x192b0808192b2b08ULL,
    0x192b081908080808ULL, 0x192b081919191919ULL, 0x192b082b08192b08ULL, 0x192b082b192b0808ULL,
    0x192b190808080808ULL, 0x192b190808081919ULL, 0x192b191908190808ULL, 0x192b19190819082bULL,
    0x192b19192b081908ULL, 0x192b2b081908082bULL, 0x2b08080808080808ULL, 0x2b0808080808082bULL,
    0x2b08080808082b2bULL, 0x2b08080819080819ULL, 0x2b0808082b08082bULL, 0x2b08081908081908ULL,
    0x2b08081908192b08ULL, 0x2b08081919080808ULL, 0x2b08082b08190819ULL, 0x2b08190808080819ULL,
    0x2b08190808081908ULL, 0x2b08190808190808ULL, 0x2b08190808191919ULL, 0x2b08190819080808ULL,
    0x2b081908192b0808ULL, 0x2b08191908080808ULL, 0x2b0819191908192bULL, 0x2b0819192b191908ULL,
    0x2b08192b08082b19ULL, 0x2b08192b19080808ULL, 0x2b08192b192b0808ULL, 0x2b082b080808082bULL,
    0x2b082b1908081908ULL, 0x2b082b2b08190819ULL, 0x2b19080808081908ULL, 0x2b19080808190808ULL,
    0x2b190808082b1908ULL, 0x2b19080819080808ULL, 0x2b1908082b2b0819ULL, 0x2b1908190819192bULL,
    0x2b1908192b080808ULL, 0x2b19082b19081919ULL, 0x2b19190808080808ULL, 0x2b191908082b082bULL,
    0x2b19190819081908ULL, 0x2b19191919190819ULL, 0x2b192b082b080819ULL, 0x2b192b19082b0808ULL,
    0x2b2b08080808082bULL, 0x2b2b080819190808ULL, 0x2b2b08082b081919ULL, 0x2b2b081908082b19ULL,
    0x2b2b082b08080808ULL, 0x2b2b190808192b08ULL, 0x2b2b2b0819190808ULL, 0x2b2b2b1908081908ULL,
};

// ---------------------------------------------------------------- host side

inline void dequantize_row_iq2xxs(const iq2xxs_block * x, float * y, int k) {
    const int nb = k / IQ2XXS_K;
    for (int i = 0; i < nb; ++i) {
        const float d = __half2float(x[i].d);
        const uint8_t * q = (const uint8_t *)x[i].qs;
        for (int ib = 0; ib < IQ2XXS_SUB; ++ib) {
            const uint8_t * p = q + 8 * ib;
            const uint32_t aux1 = (uint32_t)p[4] | ((uint32_t)p[5] << 8) |
                                  ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24);
            const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint64_t g = iq2xxs_grid_h[p[l]];
                const int v7 = (aux1 >> (7 * l)) & 127;
                const uint8_t signs = (uint8_t)(v7 ^ ((__builtin_popcount(v7) & 1) << 7));
                for (int j = 0; j < 8; ++j) {
                    const int gb = (int)((g >> (8 * j)) & 0xFF);
                    y[j] = db * (float)gb * ((signs >> j) & 1 ? -1.f : 1.f);
                }
                y += 8;
            }
        }
    }
}

// Reference dot of one IQ2_XXS row against a Q8 SoA activation (nblk 32-value blocks), per value.
inline float dot_iq2xxs_q8_ref(const iq2xxs_block * w, const int8_t * aq, const __half * ad,
                               int nblk) {
    float acc = 0.f;
    for (int b = 0; b < nblk; ++b) {
        const iq2xxs_block & blk = w[b / IQ2XXS_SUPER];
        const int ib = b % IQ2XXS_SUPER;
        const uint8_t * p = (const uint8_t *)blk.qs + 8 * ib;
        const uint32_t aux1 = (uint32_t)p[4] | ((uint32_t)p[5] << 8) |
                              ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24);
        const float db = __half2float(blk.d) * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        int isum = 0;
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = iq2xxs_grid_h[p[l]];
            const int v7 = (aux1 >> (7 * l)) & 127;
            const uint8_t signs = (uint8_t)(v7 ^ ((__builtin_popcount(v7) & 1) << 7));
            for (int j = 0; j < 8; ++j) {
                const int gb = (int)((g >> (8 * j)) & 0xFF);
                isum += gb * ((signs >> j) & 1 ? -1 : 1) * (int)aq[b * QK8_0 + l * 8 + j];
            }
        }
        acc += db * __half2float(ad[b]) * (float)isum;
    }
    return acc;
}

// Packer for the bench: scale 0 (db = d/4), d chosen so grid magnitude 43 covers the block's
// maximum, signs from each value's sign, nearest of the 256 grid entries per 8 values.
inline void pack_iq2xxs_row(const float * x, iq2xxs_block * out, int K) {
    const int nb = K / IQ2XXS_K;
    for (int i = 0; i < nb; ++i) {
        iq2xxs_block & blk = out[i];
        float amax = 0.f;
        for (int j = 0; j < IQ2XXS_K; ++j) amax = std::max(amax, fabsf(x[i * IQ2XXS_K + j]));
        const float db = amax > 0.f ? amax / 43.f : 1.f;
        blk.d = __float2half(db * 4.f);
        for (int ib = 0; ib < IQ2XXS_SUB; ++ib) {
            uint8_t * p = (uint8_t *)blk.qs + 8 * ib;
            uint32_t aux1 = 0;                              // scale 0 in bits 28-31
            for (int l = 0; l < 4; ++l) {
                int signs = 0;
                int t[8];
                for (int j = 0; j < 8; ++j) {
                    const float v = x[i * IQ2XXS_K + ib * 32 + l * 8 + j] / db;
                    const int q = (int)lrintf(v);
                    if (q < 0) signs |= 1 << j;
                    t[j] = std::abs(q);
                }
                int best = 0; float bd = 1e30f;
                for (int g = 0; g < IQ2XXS_GRID; ++g) {
                    const uint64_t gw = iq2xxs_grid_h[g];
                    float d2 = 0.f;
                    for (int j = 0; j < 8; ++j) {
                        const float df = (float)((gw >> (8 * j)) & 0xFF) - (float)t[j];
                        d2 += df * df;
                    }
                    if (d2 < bd) { bd = d2; best = g; }
                }
                p[l] = (uint8_t)best;
                signs &= 127;                               // the 8th bit is their parity
                if (__builtin_popcount(signs) & 1) signs ^= 128;
                aux1 |= (uint32_t)(signs & 127) << (7 * l);
            }
            p[4] = (uint8_t)(aux1 & 0xFF);
            p[5] = (uint8_t)((aux1 >> 8) & 0xFF);
            p[6] = (uint8_t)((aux1 >> 16) & 0xFF);
            p[7] = (uint8_t)((aux1 >> 24) & 0xFF);
        }
    }
}

// ---------------------------------------------------------------- device side

// One lane per 32-value sub-block: four 8-value groups, each one 64-bit grid read, one sign
// table read, two negates and two V_DOT4.  The 8 bytes of indices and the scale/sign dword are
// read as bytes (66-byte blocks are 2-byte aligned at best).
// GS pads the grid's LDS entries (in 8-byte units).  R49 uses it as the control for IQ2_XS's rate:
// IQ2_XXS's table is 256 entries x 8 B = 2 KB, IQ2_XS's is 512 x 8 B = 4 KB, and the only difference
// between the two formats' gathers is that table.  If IQ2_XXS slows to IQ2_XS's rate at GS = 2, the
// table's footprint -- not the index load, not the data's distribution -- is what the rate is set by.
// ABL is R50's ladder, shared with iq2xs.hpp: 2 drops the sign table read, 4 drops the V_DOT4s and
// leaves the loads and adds.  Each arm computes something wrong on purpose -- it exists to price the
// gap to IQ2_XS, not to run.
template <int GS = 1, int ABL = 0>
__device__ inline int dot32_iq2xxs(const uint8_t * p, uint32_t aux1, const int * a,
                                   const uint64_t * grid, const uint2 * signs) {
    int isum = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int sidx = (aux1 >> (7 * l)) & 127;
        const uint64_t g = (ABL & 128) ? grid[threadIdx.x & 31] : grid[GS * p[l]];
        const uint2 inc = (ABL & 2) ? make_uint2(0u, 0u)
                          : (ABL & 64) ? signs[threadIdx.x & 31]
                          : signs[sidx];
        if (ABL & 256) {                  // R51: the same entry as TWO 32-bit LDS reads (bit-identical)
            const uint32_t * gw = reinterpret_cast<const uint32_t *>(&grid[GS * p[l]]);
            isum = __builtin_amdgcn_sdot4(negate4(gw[0], inc.x), a[2 * l + 0], isum, false);
            isum = __builtin_amdgcn_sdot4(negate4(gw[1], inc.y), a[2 * l + 1], isum, false);
        } else if (ABL & 32) {            // no negate ALU, both gathers kept (R51)
            isum = __builtin_amdgcn_sdot4((int)(uint32_t)g, a[2 * l + 0], isum, false);
            isum = __builtin_amdgcn_sdot4((int)(uint32_t)(g >> 32), a[2 * l + 1], isum, false);
            isum -= (int)((inc.x ^ inc.y) >> 31) + (sidx >> 5);
        } else if (ABL & 64) {            // conflict-free sign address, negation kept
            isum = __builtin_amdgcn_sdot4(negate4((uint32_t)g, inc.x), a[2 * l + 0], isum, false);
            isum = __builtin_amdgcn_sdot4(negate4((uint32_t)(g >> 32), inc.y), a[2 * l + 1], isum,
                                          false);
            isum -= (sidx >> 5);
        } else if (ABL & 128) {           // conflict-free grid address
            isum = __builtin_amdgcn_sdot4(negate4((uint32_t)g, inc.x), a[2 * l + 0], isum, false);
            isum = __builtin_amdgcn_sdot4(negate4((uint32_t)(g >> 32), inc.y), a[2 * l + 1], isum,
                                          false);
            isum -= (sidx >> 5);
        } else if (ABL & 4) {
            isum += (int)(g ^ (g >> 16) ^ (g >> 32) ^ (g >> 48)) + a[2 * l + 0] + a[2 * l + 1];
        } else {
            isum = __builtin_amdgcn_sdot4(negate4((uint32_t)g, inc.x), a[2 * l + 0], isum, false);
            isum = __builtin_amdgcn_sdot4(negate4((uint32_t)(g >> 32), inc.y), a[2 * l + 1], isum,
                                          false);
        }
    }
    return isum;
}

// The scale is per 32-value sub-block: db = d * (0.5 + (aux1 >> 28)) * 0.25
__device__ inline float iq2xxs_scale(uint32_t aux1) { return (0.5f + (float)(aux1 >> 28)) * 0.25f; }

__device__ inline uint32_t iq2xxs_aux1(const uint8_t * p /* = sub-block start */) {
    return (uint32_t)p[4] | ((uint32_t)p[5] << 8) | ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24);
}

template <int GS = 1>
__device__ inline void iq2xxs_build_grid(uint64_t * grid, uint2 * signs, int tid, int nthreads) {
    for (int g = tid; g < IQ2XXS_GRID; g += nthreads) grid[GS * g] = iq2xxs_grid_h[g];
    build_sign_pair_table(signs, tid, nthreads);     // shared with IQ3_XXS
}

template <int SLOTS, int LPR = WAVE, int GS = 1, int ABL = 0>
__global__ __launch_bounds__(256, 2)
void k_gemv_iq2xxs(const iq2xxs_block * __restrict__ W, const int8_t * __restrict__ Aq,
                   const __half * __restrict__ Ad, float * __restrict__ out, int M, int nblk) {
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;

    __shared__ uint64_t grid[GS * IQ2XXS_GRID];
    __shared__ uint2 signs[128];
    iq2xxs_build_grid<GS>(grid, signs, threadIdx.x, blockDim.x);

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

    const int super_row = nblk / IQ2XXS_SUPER;
    for (int r = (blockIdx.x * NGRP + grp); r < M; r += stride) {
        const iq2xxs_block * wr = W + (size_t)r * super_row;
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const int b = ll + s * LPR;
            if (b >= nblk) continue;              // predicated, not a wave exit
            const iq2xxs_block & blk = wr[b / IQ2XXS_SUPER];
            const uint8_t * p = (const uint8_t *)blk.qs + 8 * (b % IQ2XXS_SUPER);
            const uint32_t a32 = iq2xxs_aux1(p);
            const float db = ((ABL & 1) ? 0.125f : iq2xxs_scale(a32)) * __half2float(blk.d) * asc[s];
            acc += db * (float)dot32_iq2xxs<GS, ABL>(p, a32, aq[s], grid, signs);
        }
        const float v = (LPR == WAVE) ? wave_sum(acc, ll)
                         : (LPR == WAVE / 2) ? half_wave_sum(acc) : lpr_sum<LPR>(acc);
        if (ll == 0) out[r] = v;
    }
}

template <int SLOTS, int LPR = WAVE, int GS = 1, int ABL = 0, int ROWS = 4>
__global__ __launch_bounds__(256, 2)
void k_gemv_moe_union_iq2xxs(const iq2xxs_block * __restrict__ W, const int8_t * __restrict__ Aq,
                             const __half * __restrict__ Ad, float * __restrict__ out,
                             const int2 * __restrict__ assign, int rows, int nblk) {
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;
    const int a = blockIdx.y;

    __shared__ uint64_t grid[GS * IQ2XXS_GRID];
    __shared__ uint2 signs[128];
    iq2xxs_build_grid<GS>(grid, signs, threadIdx.x, blockDim.x);

    const int2 sel = assign[a];
    const int super_row = nblk / IQ2XXS_SUPER;
    const iq2xxs_block * wbase = W + (size_t)sel.x * rows * super_row;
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
            const iq2xxs_block * wr = wbase + (size_t)row * super_row;
            float acc = 0.f;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int b = ll + s * LPR;
                if (b >= nblk) continue;                  // predicated, not a wave exit
                const iq2xxs_block & blk = wr[b / IQ2XXS_SUPER];
                const uint8_t * p = (const uint8_t *)blk.qs + 8 * (b % IQ2XXS_SUPER);
                const uint32_t a32 = iq2xxs_aux1(p);
                const float db = ((ABL & 1) ? 0.125f : iq2xxs_scale(a32)) * __half2float(blk.d)
                                 * asc[s];
                acc += db * (float)dot32_iq2xxs<GS, ABL>(p, a32, aq[s], grid, signs);
            }
            const float v = (LPR == WAVE) ? wave_sum(acc, ll)
                         : (LPR == WAVE / 2) ? half_wave_sum(acc) : lpr_sum<LPR>(acc);
            if (ll == 0) obase[row] = v;
        }
    }
}

constexpr int iq2xxs_lpr_for(int nblk) { return nblk <= 16 ? WAVE / 4 : (nblk <= 96 ? WAVE / 2 : WAVE); }
constexpr int iq2xxs_lpr_group_for(int nblk) { return nblk <= 16 ? WAVE / 4 : iq2xxs_lpr_for(nblk); }

template <int LPR, int SLOTS, int GS = 1, int ABL = 0>
inline void launch_gemv_iq2xxs_arm(const void * W, const void * Aq, const void * Ad, float * out,
                                   int M, int nblk, hipStream_t s) {
    const int bx = std::min(512, (M + (256 / LPR) - 1) / (256 / LPR));
    k_gemv_iq2xxs<SLOTS, LPR, GS, ABL><<<bx, 256, 0, s>>>((const iq2xxs_block *)W, (const int8_t *)Aq,
                                                 (const __half *)Ad, out, M, nblk);
}

template <int GS = 1, int ABL = 0>
inline void launch_gemv_iq2xxs(const void * W, const void * Aq, const void * Ad, float * out,
                               int M, int nblk, hipStream_t s) {
    if (nblk % IQ2XXS_SUPER) { fprintf(stderr, "gemv_iq2xxs: nblk %d is not a multiple of %d\n",
                                       nblk, IQ2XXS_SUPER); abort(); }
    const int lpr = iq2xxs_lpr_for(nblk), slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "gemv_iq2xxs: nblk %d needs more than 3 slots\n", nblk); abort(); }
    if (lpr == WAVE / 4) {
        if (slots == 1)      launch_gemv_iq2xxs_arm<WAVE / 4, 1, GS, ABL>(W, Aq, Ad, out, M, nblk, s);
    } else if (lpr == WAVE / 2) {
        if (slots == 1)      launch_gemv_iq2xxs_arm<WAVE / 2, 1, GS, ABL>(W, Aq, Ad, out, M, nblk, s);
        else if (slots == 2) launch_gemv_iq2xxs_arm<WAVE / 2, 2, GS, ABL>(W, Aq, Ad, out, M, nblk, s);
        else                 launch_gemv_iq2xxs_arm<WAVE / 2, 3, GS, ABL>(W, Aq, Ad, out, M, nblk, s);
    } else {
        if (slots == 1)      launch_gemv_iq2xxs_arm<WAVE, 1, GS, ABL>(W, Aq, Ad, out, M, nblk, s);
        else if (slots == 2) launch_gemv_iq2xxs_arm<WAVE, 2, GS, ABL>(W, Aq, Ad, out, M, nblk, s);
        else                 launch_gemv_iq2xxs_arm<WAVE, 3, GS, ABL>(W, Aq, Ad, out, M, nblk, s);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  iq2xxs launch failed: %s (nblk %d)\n", hipGetErrorString(e), nblk);
}

template <int LPR, int SLOTS, int GS = 1, int ABL = 0>
inline void launch_gemv_moe_union_iq2xxs_arm(const void * W, const void * Aq, const void * Ad,
                                             float * out, const int2 * assign, int rows, int nblk,
                                             int nassign, hipStream_t s) {
    if (nassign < 32) {   // R162: see iq3s.hpp
        const dim3 grid(moe_union_bx(rows, nassign, 3, 256 / LPR), nassign);
        k_gemv_moe_union_iq2xxs<SLOTS, LPR, GS, ABL, 3><<<grid, 256, 0, s>>>(
            (const iq2xxs_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, rows, nblk);
        return;
    }
    const dim3 grid(moe_union_bx(rows, nassign, 4, 256 / LPR), nassign);   // R120/R159: see q8.hpp
    k_gemv_moe_union_iq2xxs<SLOTS, LPR, GS, ABL><<<grid, 256, 0, s>>>(
        (const iq2xxs_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, rows, nblk);
}

template <int GS = 1, int ABL = 0>
inline void launch_gemv_moe_union_iq2xxs(const void * W, const void * Aq, const void * Ad,
                                         float * out, const int2 * assign, int rows, int nblk,
                                         int nassign, hipStream_t s) {
    if (nblk % IQ2XXS_SUPER) { fprintf(stderr, "moe_union_iq2xxs: nblk %d\n", nblk); abort(); }
    const int lpr = iq2xxs_lpr_for(nblk), slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "moe_union_iq2xxs: nblk %d\n", nblk); abort(); }
    if (lpr == WAVE / 4) {
        if (slots == 1)      launch_gemv_moe_union_iq2xxs_arm<WAVE / 4, 1, GS, ABL>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
    } else if (lpr == WAVE / 2) {
        if (slots == 1)      launch_gemv_moe_union_iq2xxs_arm<WAVE / 2, 1, GS, ABL>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else if (slots == 2) launch_gemv_moe_union_iq2xxs_arm<WAVE / 2, 2, GS, ABL>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else                 launch_gemv_moe_union_iq2xxs_arm<WAVE / 2, 3, GS, ABL>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
    } else {
        if (slots == 1)      launch_gemv_moe_union_iq2xxs_arm<WAVE, 1, GS, ABL>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else if (slots == 2) launch_gemv_moe_union_iq2xxs_arm<WAVE, 2, GS, ABL>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else                 launch_gemv_moe_union_iq2xxs_arm<WAVE, 3, GS, ABL>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  iq2xxs union failed: %s (nblk %d)\n", hipGetErrorString(e), nblk);
}


// R131: grouped IQ2_XXS union (the shipped GS=1 arm).
__device__ inline void decode32_iq2xxs(const uint8_t * p, uint32_t aux1, const uint64_t * grid,
                                       const uint2 * signs, int w[8]) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int sidx = (aux1 >> (7 * l)) & 127;
        const uint64_t g = grid[p[l]];
        const uint2 inc = signs[sidx];
        w[2 * l + 0] = negate4((uint32_t)g, inc.x);
        w[2 * l + 1] = negate4((uint32_t)(g >> 32), inc.y);
    }
}

template <int SLOTS, int LPR, int G, int ROWS = 4>
__global__ __launch_bounds__(256, 2)
void k_gemv_moe_group_iq2xxs(const iq2xxs_block * __restrict__ W, const int8_t * __restrict__ Aq,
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

    __shared__ uint64_t grid[IQ2XXS_GRID];
    __shared__ uint2 signs[128];
    iq2xxs_build_grid<1>(grid, signs, threadIdx.x, blockDim.x);

    const int super_row = nblk / IQ2XXS_SUPER;
    const iq2xxs_block * wbase = W + (size_t)slot * rows * super_row;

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

    for (int r0 = (blockIdx.x * NGRP + grp) * ROWS; r0 < rows; r0 += stride * ROWS) {
#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= rows) break;
            const iq2xxs_block * wr = wbase + (size_t)row * super_row;
            float acc[G];
#pragma unroll
            for (int gj = 0; gj < G; ++gj) acc[gj] = 0.f;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int b = ll + s * LPR;
                if (b >= nblk) continue;
                const iq2xxs_block & blk = wr[b / IQ2XXS_SUPER];
                const uint8_t * p = (const uint8_t *)blk.qs + 8 * (b % IQ2XXS_SUPER);
                const uint32_t a32 = iq2xxs_aux1(p);
                int w[8];
                decode32_iq2xxs(p, a32, grid, signs, w);
                const float sc = iq2xxs_scale(a32);
                const float hd = __half2float(blk.d);
                int isum[G];
#pragma unroll
                for (int gj = 0; gj < G; ++gj) isum[gj] = 0;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
#pragma unroll
                    for (int gj = 0; gj < G; ++gj)
                        isum[gj] = __builtin_amdgcn_sdot4(w[m], aq[gj][s][m], isum[gj], false);
                }
#pragma unroll
                for (int gj = 0; gj < G; ++gj)
                    acc[gj] += ((sc * hd) * asc[gj][s]) * (float)isum[gj];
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
}

// R138: staged-LDS grouped arm, same SoA int4 layout as IQ2_S (switches the G=4 kernel from 128 VGPR
// to ~56 VGPR, no scratch; G=4 also beats G=8 here because weight decode is cheap).
template <int SLOTS, int LPR, int G, int ROWS = 4>
__global__ __launch_bounds__(256, 2)
void k_gemv_moe_group_iq2xxs_lds(const iq2xxs_block * __restrict__ W, const int8_t * __restrict__ Aq,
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

    __shared__ uint64_t grid[IQ2XXS_GRID];
    __shared__ uint2 signs[128];
    iq2xxs_build_grid<1>(grid, signs, threadIdx.x, blockDim.x);

    extern __shared__ int8_t smem[];
    int4 * s_a = reinterpret_cast<int4 *>(smem);
    float * s_d = reinterpret_cast<float *>(smem + (size_t)G * SLOTS * LPR * 32);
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
        const int blk_ = gj * SLOTS + s_;
        s_a[(size_t)(2 * blk_ + 0) * LPR + ll_] = a0;
        s_a[(size_t)(2 * blk_ + 1) * LPR + ll_] = a1;
        s_d[(size_t)blk_ * LPR + ll_] = d;
    }
    __syncthreads();

    const int super_row = nblk / IQ2XXS_SUPER;
    const iq2xxs_block * wbase = W + (size_t)slot * rows * super_row;

    for (int r0 = (blockIdx.x * NGRP + grp) * ROWS; r0 < rows; r0 += stride * ROWS) {
#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= rows) break;
            const iq2xxs_block * wr = wbase + (size_t)row * super_row;
            float acc[G];
#pragma unroll
            for (int gj = 0; gj < G; ++gj) acc[gj] = 0.f;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int b = ll + s * LPR;
                if (b >= nblk) continue;
                const iq2xxs_block & blk = wr[b / IQ2XXS_SUPER];
                const uint8_t * p = (const uint8_t *)blk.qs + 8 * (b % IQ2XXS_SUPER);
                const uint32_t a32 = iq2xxs_aux1(p);
                int w[8];
                decode32_iq2xxs(p, a32, grid, signs, w);
                const float sc = iq2xxs_scale(a32);
                const float hd = __half2float(blk.d);
#pragma unroll
                for (int gj = 0; gj < G; ++gj) {
                    if (gj >= ng) continue;
                    const int blk_ = gj * SLOTS + s;
                    const int idx = blk_ * LPR + ll;
                    const int4 a0 = s_a[(size_t)(2 * blk_ + 0) * LPR + ll];
                    const int4 a1 = s_a[(size_t)(2 * blk_ + 1) * LPR + ll];
                    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    int isum = 0;
#pragma unroll
                    for (int m = 0; m < 8; ++m)
                        isum = __builtin_amdgcn_sdot4(w[m], a[m], isum, false);
                    acc[gj] += ((sc * hd) * s_d[idx]) * (float)isum;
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
}

template <int LPR, int SLOTS, int G>
inline void launch_gemv_moe_group_iq2xxs_arm(const void * W, const void * Aq, const void * Ad,
                                             float * out, const int2 * assign, const int * order,
                                             const int * off, const int2 * gdesc, const int * ngroups,
                                             int rows, int nblk, int nassign, hipStream_t s) {
    const int ngm = (G == 8) ? moe_group_ng_max8 : moe_group_ng_max;
    const int gy = (ngm > 0 && ngm < nassign) ? ngm : nassign;
    const dim3 grid(moe_group_bx_pick(rows, nassign, 2), gy);
    {
        const size_t lds = (size_t)G * SLOTS * LPR * 36;
        k_gemv_moe_group_iq2xxs_lds<SLOTS, LPR, G><<<grid, 256, lds, s>>>(
            (const iq2xxs_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, order, off,
            gdesc, ngroups, rows, nblk);
    }
}

inline void launch_gemv_moe_group_iq2xxs(const void * W, const void * Aq, const void * Ad, float * out,
                                         const int2 * assign, const int * order, const int * off,
                                         const int2 * gdesc, const int * ngroups, int rows, int nblk,
                                         int nassign, hipStream_t s) {
    if (nblk % IQ2XXS_SUPER) { fprintf(stderr, "moe_group_iq2xxs: nblk %d\n", nblk); abort(); }
    const int lpr = iq2xxs_lpr_group_for(nblk), slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "moe_group_iq2xxs: nblk %d\n", nblk); abort(); }
    auto go = [&](auto lpr_c, auto slots_c) {
        if (moe_group_g_iq2xxs == 8)
            launch_gemv_moe_group_iq2xxs_arm<decltype(lpr_c)::value, decltype(slots_c)::value, 8>(
                W, Aq, Ad, out, assign, order, off, gdesc, ngroups, rows, nblk, nassign, s);
        else
            launch_gemv_moe_group_iq2xxs_arm<decltype(lpr_c)::value, decltype(slots_c)::value, 4>(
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
    if (e != hipSuccess) printf("  iq2xxs group failed: %s (nblk %d)\n", hipGetErrorString(e), nblk);
}

} // namespace gfx906_qwen4
