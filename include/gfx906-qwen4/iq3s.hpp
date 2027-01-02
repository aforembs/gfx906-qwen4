// IQ3_S: the largest single share of the gate|up bytes (34%), and the family's 9-bit index.
//
// R24/R25 measured the two cheapest members of the IQ2/IQ3_S family; the shipped gate|up mix is
// 34% IQ3_S, 21% IQ2_S, 18% IQ2_XS, 14% IQ2_XXS, 14% IQ3_XXS by bytes (R19/R26), so most of those
// bytes had no kernel of their own and R26's tier table had to *model* them from the two measured
// ones.  This closes the biggest gap.
//
//   block_iq3_s { ggml_half d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; }
//   256 values, 110 bytes, 0.4297 B/value
//
// per 32-value sub-block j:
//   qs[8j .. 8j+7]   8 grid indices of 4 values each -- the low 8 bits
//   qh[j] bit e      the 9th bit of grid index e   (so the grid is 512 entries, 2 KB in LDS)
//   signs[4j + l]    one *full* byte per 8 values, bit i = the sign of value i -- no parity trick
//   scales[j/2]      nibble j&1:  db = d * (1 + 2*scale), no 0.5 or 0.25 factor
//
// So versus IQ3_XXS this trades a 1 KB grid for a 2 KB one and a 128-entry sign table for a
// 256-entry one, and it *saves* the parity recovery (popc, xor, broadcast) on every 8 values.
// Per 4 values: two shifts and an or for the 9th index bit, one LDS grid read, one negate and one
// V_DOT4 -- 3.2 instructions per byte against IQ3_XXS's 4.4, so it should be the faster of the two
// despite carrying 12% more bytes.
//
// Include *after* kernels/q8_gemv.hip: uses WAVE, wave_sum, half_wave_sum, negate4 and
// build_sign_pair_table_raw.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include "gfx906-qwen4/q8.hpp"

namespace gfx906_qwen4 {

struct iq3s_block {            // 110 bytes, 256 values -- ggml's block_iq3_s
    __half  d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t signs[32];
    uint8_t scales[4];
};
static_assert(sizeof(iq3s_block) == 110, "iq3s_block must be ggml's 110 bytes");

constexpr int IQ3S_K = 256;                   // values per block
constexpr int IQ3S_SUB = 8;                   // 32-value sub-blocks per block
constexpr int IQ3S_SUPER = IQ3S_K / QK8_0;    // Q8 blocks per IQ3_S block
constexpr int IQ3S_GRID = 512;

// The grid, verbatim from ggml-common.h (512 dwords, four int8 magnitudes each, 1..15).
static const uint32_t iq3s_grid_h[IQ3S_GRID] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};

// ---------------------------------------------------------------- host side

inline void dequantize_row_iq3s(const iq3s_block * x, float * y, int k) {
    const int nb = k / IQ3S_K;
    for (int i = 0; i < nb; ++i) {
        const float d = __half2float(x[i].d);
        for (int j = 0; j < IQ3S_SUB; ++j) {
            const float db = d * (1.f + 2.f * (float)((x[i].scales[j / 2] >> (4 * (j & 1))) & 0xF));
            for (int e = 0; e < 8; ++e) {
                const int idx = x[i].qs[8 * j + e] | (((x[i].qh[j] >> e) & 1) << 8);
                const uint8_t g0 = (uint8_t)((iq3s_grid_h[idx] >> 0) & 0xFF);
                const uint8_t g1 = (uint8_t)((iq3s_grid_h[idx] >> 8) & 0xFF);
                const uint8_t g2 = (uint8_t)((iq3s_grid_h[idx] >> 16) & 0xFF);
                const uint8_t g3 = (uint8_t)((iq3s_grid_h[idx] >> 24) & 0xFF);
                const uint8_t sb = x[i].signs[4 * j + e / 2];
                const int bit = (e & 1) ? 4 : 0;
                y[0] = db * (float)g0 * ((sb >> (bit + 0)) & 1 ? -1.f : 1.f);
                y[1] = db * (float)g1 * ((sb >> (bit + 1)) & 1 ? -1.f : 1.f);
                y[2] = db * (float)g2 * ((sb >> (bit + 2)) & 1 ? -1.f : 1.f);
                y[3] = db * (float)g3 * ((sb >> (bit + 3)) & 1 ? -1.f : 1.f);
                y += 4;
            }
        }
    }
}

// Reference dot of one IQ3_S row against a Q8 SoA activation (nblk 32-value blocks), per value.
inline float dot_iq3s_q8_ref(const iq3s_block * w, const int8_t * aq, const __half * ad, int nblk) {
    float acc = 0.f;
    for (int b = 0; b < nblk; ++b) {
        const iq3s_block & blk = w[b / IQ3S_SUPER];
        const int j = b % IQ3S_SUPER;
        const float db = __half2float(blk.d) *
                         (1.f + 2.f * (float)((blk.scales[j / 2] >> (4 * (j & 1))) & 0xF));
        int isum = 0;
        for (int e = 0; e < 8; ++e) {
            const int idx = blk.qs[8 * j + e] | (((blk.qh[j] >> e) & 1) << 8);
            const uint32_t g = iq3s_grid_h[idx];
            const uint8_t sb = blk.signs[4 * j + e / 2];
            const int bit = (e & 1) ? 4 : 0;
            for (int m = 0; m < 4; ++m) {
                const int gb = (int)((g >> (8 * m)) & 0xFF);
                isum += gb * ((sb >> (bit + m)) & 1 ? -1 : 1) * (int)aq[b * QK8_0 + e * 4 + m];
            }
        }
        acc += db * __half2float(ad[b]) * (float)isum;
    }
    return acc;
}

// Packer for the bench: scale 0 (db = d), d chosen so grid magnitude 15 covers the block maximum,
// signs from each value's sign, nearest of the 512 grid entries per 4 values.  Not llama.cpp's
// iterative quantiser -- the benches are about layout and decode cost (R16's rule).
inline void pack_iq3s_row(const float * x, iq3s_block * out, int K) {
    const int nb = K / IQ3S_K;
    for (int i = 0; i < nb; ++i) {
        iq3s_block & blk = out[i];
        float amax = 0.f;
        for (int q = 0; q < IQ3S_K; ++q) amax = std::max(amax, fabsf(x[i * IQ3S_K + q]));
        const float db = amax > 0.f ? amax / 15.f : 1.f;
        blk.d = __float2half(db);
        std::fill(blk.scales, blk.scales + 4, 0);          // scale 0 -> db = d
        std::fill(blk.qh, blk.qh + 8, 0);
        for (int j = 0; j < IQ3S_SUB; ++j) {
            for (int l = 0; l < 4; ++l) {
                int signs = 0;
                for (int e = 0; e < 2; ++e) {
                    const int base = i * IQ3S_K + j * 32 + l * 8 + e * 4;
                    int t[4];
                    for (int m = 0; m < 4; ++m) {
                        const float v = x[base + m] / db;
                        const int q = (int)lrintf(v);
                        if (q < 0) signs |= 1 << (e * 4 + m);
                        t[m] = std::abs(q);
                    }
                    int best = 0; float bd = 1e30f;
                    for (int g = 0; g < IQ3S_GRID; ++g) {
                        const uint32_t gw = iq3s_grid_h[g];
                        float d2 = 0.f;
                        for (int m = 0; m < 4; ++m) {
                            const float df = (float)((gw >> (8 * m)) & 0xFF) - (float)t[m];
                            d2 += df * df;
                        }
                        if (d2 < bd) { bd = d2; best = g; }
                    }
                    blk.qs[8 * j + 2 * l + e] = (uint8_t)(best & 0xFF);
                    if (best & 256) blk.qh[j] |= (uint8_t)(1 << (2 * l + e));   // the 9th bit
                }
                blk.signs[4 * j + l] = (uint8_t)signs;
            }
        }
    }
}

// ---------------------------------------------------------------- device side

// One lane per 32-value sub-block: four (sign byte, two grid entries) groups.  The 9th index bit
// costs a shift and an or; the sign table is read once per 8 values and both halves of the byte
// are used, which is why this is cheaper per byte than IQ3_XXS despite the wider grid.
__device__ inline int dot32_iq3s(const uint8_t * qs8, uint8_t qhb, const uint8_t * signs4,
                                 const int * a, const uint32_t * grid, const uint2 * sgn) {
    int isum = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint2 inc = sgn[signs4[l]];
        const int i0 = qs8[2 * l + 0] | ((qhb >> (2 * l + 0)) & 1) << 8;
        const int i1 = qs8[2 * l + 1] | ((qhb >> (2 * l + 1)) & 1) << 8;
        isum = __builtin_amdgcn_sdot4(negate4(grid[i0], inc.x), a[2 * l + 0], isum, false);
        isum = __builtin_amdgcn_sdot4(negate4(grid[i1], inc.y), a[2 * l + 1], isum, false);
    }
    return isum;
}

// R129: decode one 32-value sub-block into eight signed int8x4 dwords once, so a group of tokens
// that picked the same expert shares the grid/sign work instead of repeating it per assignment.
__device__ inline void decode32_iq3s(const uint8_t * qs8, uint8_t qhb, const uint8_t * signs4,
                                     const uint32_t * grid, const uint2 * sgn, int * w) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint2 inc = sgn[signs4[l]];
        const int i0 = qs8[2 * l + 0] | ((qhb >> (2 * l + 0)) & 1) << 8;
        const int i1 = qs8[2 * l + 1] | ((qhb >> (2 * l + 1)) & 1) << 8;
        w[2 * l + 0] = negate4(grid[i0], inc.x);
        w[2 * l + 1] = negate4(grid[i1], inc.y);
    }
}

// The scale is per 32-value sub-block: db = d * (1 + 2*scale), no 0.5/0.25 factor as in the XXS forms
__device__ inline float iq3s_scale(const iq3s_block & blk, int j) {
    return 1.f + 2.f * (float)((blk.scales[j / 2] >> (4 * (j & 1))) & 0xF);
}

__device__ inline void iq3s_build_tables(uint32_t * grid, uint2 * sgn, int tid, int nthreads) {
    for (int g = tid; g < IQ3S_GRID; g += nthreads) grid[g] = iq3s_grid_h[g];
    build_sign_pair_table_raw(sgn, tid, nthreads);
}

template <int SLOTS, int LPR = WAVE>
__global__ __launch_bounds__(256, 2)
void k_gemv_iq3s(const iq3s_block * __restrict__ W, const int8_t * __restrict__ Aq,
                 const __half * __restrict__ Ad, float * __restrict__ out, int M, int nblk) {
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;

    __shared__ uint32_t grid[IQ3S_GRID];
    __shared__ uint2 sgn[256];
    iq3s_build_tables(grid, sgn, threadIdx.x, blockDim.x);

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

    const int super_row = nblk / IQ3S_SUPER;
    for (int r = (blockIdx.x * NGRP + grp); r < M; r += stride) {
        const iq3s_block * wr = W + (size_t)r * super_row;
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const int b = ll + s * LPR;
            if (b >= nblk) continue;              // predicated, not a wave exit
            const iq3s_block & blk = wr[b / IQ3S_SUPER];
            const int j = b % IQ3S_SUPER;
            const float db = __half2float(blk.d) * asc[s] * iq3s_scale(blk, j);
            acc += db * (float)dot32_iq3s(blk.qs + 8 * j, blk.qh[j], blk.signs + 4 * j, aq[s], grid, sgn);
        }
        const float v = (LPR == WAVE) ? wave_sum(acc, ll)
                       : (LPR == WAVE / 2) ? half_wave_sum(acc) : lpr_sum<LPR>(acc);
        if (ll == 0) out[r] = v;
    }
}

template <int SLOTS, int LPR = WAVE, int ROWS = 4>
__global__ __launch_bounds__(256, 2)
void k_gemv_moe_union_iq3s(const iq3s_block * __restrict__ W, const int8_t * __restrict__ Aq,
                           const __half * __restrict__ Ad, float * __restrict__ out,
                           const int2 * __restrict__ assign, int rows, int nblk) {
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;
    const int a = blockIdx.y;

    __shared__ uint32_t grid[IQ3S_GRID];
    __shared__ uint2 sgn[256];
    iq3s_build_tables(grid, sgn, threadIdx.x, blockDim.x);

    const int2 sel = assign[a];
    const int super_row = nblk / IQ3S_SUPER;
    // R162: the lane's super-block column and 32-value sub-block j are constant over rows; hoist
    // them out of the row loop so the inner access is a constant offset from the row pointer.
    const int j_lane = ll % IQ3S_SUPER;
    const int sblk_lane = ll / IQ3S_SUPER;
    constexpr int SB_STEP = LPR / IQ3S_SUPER;
    const iq3s_block * wbase = W + ((size_t)sel.x * (size_t)rows) * (size_t)super_row + sblk_lane;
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
            const iq3s_block * wr = wbase + (size_t)row * super_row;
            float acc = 0.f;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int b = ll + s * LPR;
                if (b >= nblk) continue;                  // predicated, not a wave exit
                const iq3s_block & blk = wr[s * SB_STEP];
                const float db = __half2float(blk.d) * asc[s] * iq3s_scale(blk, j_lane);
                acc += db * (float)dot32_iq3s(blk.qs + 8 * j_lane, blk.qh[j_lane],
                                              blk.signs + 4 * j_lane, aq[s], grid, sgn);
            }
            const float v = (LPR == WAVE) ? wave_sum(acc, ll)
                       : (LPR == WAVE / 2) ? half_wave_sum(acc) : lpr_sum<LPR>(acc);
            if (ll == 0) obase[row] = v;
        }
    }
}

// R117: a row of only `nblk` 32-value blocks cannot use a half wave (nblk 8, the expert `down`, leaves 24
// of 32 lanes addressing nothing).  LPR 8 puts all eight lanes on blocks that exist and cuts the row's
// reduction from five steps to three.
constexpr int iq3s_lpr_for(int nblk) { return nblk <= 16 ? WAVE / 8 : nblk <= 96 ? WAVE / 2 : WAVE; }

// `GFX906_QWEN4_NO_LPR8` in the runner restores the half-wave grouping for the shallow rows (the arm R85-R116
// shipped).  Both are in the KL band: 8 lanes is 1.257e-02 against the golden, 32 lanes is 8.997e-03, and
// the eight-lane arm is ~4% faster (R117).
inline bool iq3s_lpr8 = true;
inline int iq3s_lpr_pick(int nblk) {
    return (iq3s_lpr8 && nblk <= 16) ? WAVE / 8 : (nblk <= 96 ? WAVE / 2 : WAVE);
}

template <int LPR, int SLOTS>
inline void launch_gemv_iq3s_arm(const void * W, const void * Aq, const void * Ad, float * out,
                                 int M, int nblk, hipStream_t s) {
    const int bx = std::min(512, (M + (256 / LPR) - 1) / (256 / LPR));
    k_gemv_iq3s<SLOTS, LPR><<<bx, 256, 0, s>>>((const iq3s_block *)W, (const int8_t *)Aq,
                                               (const __half *)Ad, out, M, nblk);
}

inline void launch_gemv_iq3s(const void * W, const void * Aq, const void * Ad, float * out, int M,
                             int nblk, hipStream_t s) {
    if (nblk % IQ3S_SUPER) { fprintf(stderr, "gemv_iq3s: nblk %d is not a multiple of %d\n",
                                     nblk, IQ3S_SUPER); abort(); }
    const int lpr = iq3s_lpr_pick(nblk), slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "gemv_iq3s: nblk %d needs more than 3 slots\n", nblk); abort(); }
    if (lpr == WAVE / 8) {
        if (slots == 1)      launch_gemv_iq3s_arm<WAVE / 8, 1>(W, Aq, Ad, out, M, nblk, s);
        else if (slots == 2) launch_gemv_iq3s_arm<WAVE / 8, 2>(W, Aq, Ad, out, M, nblk, s);
        else                 launch_gemv_iq3s_arm<WAVE / 8, 3>(W, Aq, Ad, out, M, nblk, s);
    } else if (lpr == WAVE / 2) {
        if (slots == 1)      launch_gemv_iq3s_arm<WAVE / 2, 1>(W, Aq, Ad, out, M, nblk, s);
        else if (slots == 2) launch_gemv_iq3s_arm<WAVE / 2, 2>(W, Aq, Ad, out, M, nblk, s);
        else                 launch_gemv_iq3s_arm<WAVE / 2, 3>(W, Aq, Ad, out, M, nblk, s);
    } else {
        if (slots == 1)      launch_gemv_iq3s_arm<WAVE, 1>(W, Aq, Ad, out, M, nblk, s);
        else if (slots == 2) launch_gemv_iq3s_arm<WAVE, 2>(W, Aq, Ad, out, M, nblk, s);
        else                 launch_gemv_iq3s_arm<WAVE, 3>(W, Aq, Ad, out, M, nblk, s);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  iq3s launch failed: %s (nblk %d)\n", hipGetErrorString(e), nblk);
}

template <int LPR, int SLOTS>
inline void launch_gemv_moe_union_iq3s_arm(const void * W, const void * Aq, const void * Ad,
                                           float * out, const int2 * assign, int rows, int nblk,
                                           int nassign, hipStream_t s) {
    // R120: `240 / nassign` was tuned at nassign = 8 (R85's nine arms); at a prefill chunk's nassign it
    // leaves the card short, and 2 rows an iteration beats 4 there too (`bench/r28_union` at nassign 64:
    // bx 3/4 rows 84.5 us, bx 7/4 rows 65.3, bx 7/2 rows 57.7).  Both are schedules, not results -- see
    // `moe_union_bx` in q8.hpp.
    if (nassign >= 32) {
        const dim3 grid(moe_union_bx(rows, nassign, 2, 256 / LPR), nassign);
        k_gemv_moe_union_iq3s<SLOTS, LPR, 2><<<grid, 256, 0, s>>>(
            (const iq3s_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, rows, nblk);
        return;
    }
    // R162: three rows a group-iteration, not four, at single-token nassign 8: it spreads 512-row
    // gate/up (bx 22) and 2048-row down (bx 22) over more blocks in one pass, interleaved microbench
    // ~11% faster than ROWS4/bx16 on both shapes; same per-row lane/reduction order, bit-identical.
    const dim3 grid(moe_union_bx(rows, nassign, 3, 256 / LPR), nassign);
    k_gemv_moe_union_iq3s<SLOTS, LPR, 3><<<grid, 256, 0, s>>>(
        (const iq3s_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, rows, nblk);
}

inline void launch_gemv_moe_union_iq3s(const void * W, const void * Aq, const void * Ad, float * out,
                                       const int2 * assign, int rows, int nblk, int nassign,
                                       hipStream_t s) {
    if (nblk % IQ3S_SUPER) { fprintf(stderr, "moe_union_iq3s: nblk %d\n", nblk); abort(); }
    const int lpr = iq3s_lpr_pick(nblk), slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "moe_union_iq3s: nblk %d needs more than 3 slots\n", nblk); abort(); }
    if (lpr == WAVE / 8) {
        if (slots == 1)      launch_gemv_moe_union_iq3s_arm<WAVE / 8, 1>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else if (slots == 2) launch_gemv_moe_union_iq3s_arm<WAVE / 8, 2>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else                 launch_gemv_moe_union_iq3s_arm<WAVE / 8, 3>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
    } else if (lpr == WAVE / 2) {
        if (slots == 1)      launch_gemv_moe_union_iq3s_arm<WAVE / 2, 1>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else if (slots == 2) launch_gemv_moe_union_iq3s_arm<WAVE / 2, 2>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else                 launch_gemv_moe_union_iq3s_arm<WAVE / 2, 3>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
    } else {
        if (slots == 1)      launch_gemv_moe_union_iq3s_arm<WAVE, 1>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else if (slots == 2) launch_gemv_moe_union_iq3s_arm<WAVE, 2>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else                 launch_gemv_moe_union_iq3s_arm<WAVE, 3>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  iq3s union failed: %s (nblk %d)\n", hipGetErrorString(e), nblk);
}



// R129: grouped union -- one CTA works one (arena slot, group of <=G assignments) and decodes each
// weight sub-block once for all of them. The arithmetic per output is the same order as the
// per-assignment union (same 8 sequential sdot4s, same scale multiplies), so it is bit-identical while
// reading each expert's rows once per group instead of once per assignment.
template <int SLOTS, int LPR, int G, int ROWS = 2>
__global__ __launch_bounds__(256, 2)
void k_gemv_moe_group_iq3s(const iq3s_block * __restrict__ W, const int8_t * __restrict__ Aq,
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

    __shared__ uint32_t grid[IQ3S_GRID];
    __shared__ uint2 sgn[256];
    iq3s_build_tables(grid, sgn, threadIdx.x, blockDim.x);

    const int super_row = nblk / IQ3S_SUPER;
    const iq3s_block * wbase = W + (size_t)slot * rows * super_row;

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
            const iq3s_block * wr = wbase + (size_t)row * super_row;
            float acc[G];
#pragma unroll
            for (int gj = 0; gj < G; ++gj) acc[gj] = 0.f;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int b = ll + s * LPR;
                if (b >= nblk) continue;
                const iq3s_block & blk = wr[b / IQ3S_SUPER];
                const int jsub = b % IQ3S_SUPER;
                int w[8];
                decode32_iq3s(blk.qs + 8 * jsub, blk.qh[jsub], blk.signs + 4 * jsub,
                              grid, sgn, w);
                const float hd = __half2float(blk.d);
                const float sc = iq3s_scale(blk, jsub);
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

// R138: G=8 arm with the group's activations staged in LDS instead of living in 128 registers.
// The register arm above spills ~250-280 B at G=8 (VGPR 128) and costs 2.7x more time; staging
// G*SLOTS*LPR Q8 blocks in a stride-12-int layout (8 values + 4 pad, 4-way bank minimum) is
// 26.6 KB at LPR32/G8 (2 CTAs fit beside the 4 KB tables) and keeps the per-output sdot4 reduction
// order identical to the register arm.  The staging loop only fills the `ng` active assignments.
template <int SLOTS, int LPR, int G, int ROWS = 2>
__global__ __launch_bounds__(256, 2)
void k_gemv_moe_group_iq3s_lds(const iq3s_block * __restrict__ W, const int8_t * __restrict__ Aq,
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

    __shared__ uint32_t grid[IQ3S_GRID];
    __shared__ uint2 sgn[256];
    iq3s_build_tables(grid, sgn, threadIdx.x, blockDim.x);

    extern __shared__ int8_t smem[];
    int * s_a = reinterpret_cast<int *>(smem);       // stride 12 ints: 8 values + 4 pad, 4-way banks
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

    const int super_row = nblk / IQ3S_SUPER;
    const iq3s_block * wbase = W + (size_t)slot * rows * super_row;

    auto run_rows = [&](auto full_c) {
        constexpr bool FULL = decltype(full_c)::value;
        for (int r0 = (blockIdx.x * NGRP + grp) * ROWS; r0 < rows; r0 += stride * ROWS) {
#pragma unroll 1
            for (int r = 0; r < ROWS; ++r) {
                const int row = r0 + r;
                if (row >= rows) break;
                const iq3s_block * wr = wbase + (size_t)row * super_row;
                float acc[G];
#pragma unroll
                for (int gj = 0; gj < G; ++gj) acc[gj] = 0.f;
#pragma unroll
                for (int s = 0; s < SLOTS; ++s) {
                    const int b = ll + s * LPR;
                    if (b >= nblk) continue;
                    const iq3s_block & blk = wr[b / IQ3S_SUPER];
                    const int jsub = b % IQ3S_SUPER;
                    int w[8];
                    decode32_iq3s(blk.qs + 8 * jsub, blk.qh[jsub], blk.signs + 4 * jsub,
                                  grid, sgn, w);
                    const float hd = __half2float(blk.d);
                    const float sc = iq3s_scale(blk, jsub);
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
inline void launch_gemv_moe_group_iq3s_arm(const void * W, const void * Aq, const void * Ad,
                                           float * out, const int2 * assign, const int * order,
                                           const int * off, const int2 * gdesc, const int * ngroups,
                                           int rows, int nblk, int nassign, hipStream_t s) {
    const int bx = moe_group_bx_pick(rows, nassign, 3, rows >= 1024 ? 2 : 4);
    const int ngm = (G == 8) ? moe_group_ng_max8 : moe_group_ng_max;
    const int gy = (ngm > 0 && ngm < nassign) ? ngm : nassign;
    dim3 grid(bx, gy);
    if constexpr (G == 4)
        k_gemv_moe_group_iq3s<SLOTS, LPR, 4><<<grid, 256, 0, s>>>(
            (const iq3s_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, order, off,
            gdesc, ngroups, rows, nblk);
    else {
        const size_t lds = (size_t)G * SLOTS * LPR * 52;
        k_gemv_moe_group_iq3s_lds<SLOTS, LPR, 8><<<grid, 256, lds, s>>>(
            (const iq3s_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, order, off,
            gdesc, ngroups, rows, nblk);
    }
}

inline void launch_gemv_moe_group_iq3s(const void * W, const void * Aq, const void * Ad, float * out,
                                       const int2 * assign, const int * order, const int * off,
                                       const int2 * gdesc, const int * ngroups, int rows, int nblk,
                                       int nassign, hipStream_t s) {
    if (nblk % IQ3S_SUPER) { fprintf(stderr, "moe_group_iq3s: nblk %d\n", nblk); abort(); }
    const int lpr = iq3s_lpr_pick(nblk), slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "moe_group_iq3s: nblk %d needs more than 3 slots\n", nblk); abort(); }
    auto go = [&](auto lpr_c, auto slots_c, auto g_c) {
        launch_gemv_moe_group_iq3s_arm<decltype(lpr_c)::value, decltype(slots_c)::value,
                                       decltype(g_c)::value>(W, Aq, Ad, out, assign, order, off,
                                                             gdesc, ngroups, rows, nblk, nassign, s);
    };
    auto go_g = [&](auto lpr_c, auto slots_c) {
        if (moe_group_g_iq3s == 4) go(lpr_c, slots_c, std::integral_constant<int, 4>{});
        else go(lpr_c, slots_c, std::integral_constant<int, 8>{});
    };
    auto go_slots = [&](auto lpr_c) {
        if (slots == 1) go_g(lpr_c, std::integral_constant<int, 1>{});
        else if (slots == 2) go_g(lpr_c, std::integral_constant<int, 2>{});
        else go_g(lpr_c, std::integral_constant<int, 3>{});
    };
    if (lpr == WAVE / 8) go_slots(std::integral_constant<int, WAVE / 8>{});
    else if (lpr == WAVE / 2) go_slots(std::integral_constant<int, WAVE / 2>{});
    else go_slots(std::integral_constant<int, WAVE>{});
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  iq3s group failed: %s (nblk %d)\n", hipGetErrorString(e), nblk);
}

} // namespace gfx906_qwen4
