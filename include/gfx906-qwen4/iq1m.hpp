// IQ1_M: 1.75 bpw -- the format blk.1's expert gate|up ships in the current reference file (R73),
// and the one format this engine had no kernel for at all.
//
// ggml's block_iq1_m is 56 bytes per 256 values, and it is not shaped like the other i-quants:
//
//   struct { uint8_t qs[QK_K/8];      // 32: low 8 bits of a grid index, 4 per 32-value group
//            uint8_t qh[QK_K/16];     // 16: the index's high 3 bits AND a 1-bit delta sign
//            uint8_t scales[QK_K/32]; }; // 8: 3-bit scales, two per uint16, PLUS the fp16 `d` in
//                                          //     the top nibble of each uint16 -- the scale is
//                                          //     12-bit packed, not a separate half
//
// so `d` is assembled from four nibbles (ggml's iq1m_scale_t) and every 32-value group carries two
// 3-bit scales because its 32 values are two 16-value halves with their own scale.  A value is
// `dl * (grid[j] + delta)` where delta is +-IQ1S_DELTA (0.125) chosen per 8-value sub-block: the
// grid is a *ternary-ish* {-1, 0, 1} pattern rather than magnitudes, which is why 1.75 bpw works.
//
// The 2048-entry grid lives in iq1s_grid.h (generated from ggml-common.h).  Everything here follows
// llama.cpp's `dequantize_row_iq1_m` and `vec_dot_iq1_m_q8_1` term for term; the host reference below
// is the "two implementations" half of R32's rule.
#pragma once

#include "gfx906-qwen4/gguf.hpp"
#include "gfx906-qwen4/q8.hpp"
#include "gfx906-qwen4/iq1s_grid.h"

namespace gfx906_qwen4 {

struct iq1m_block {            // 56 bytes, 256 values -- ggml's block_iq1_m
    uint8_t qs[32];
    uint8_t qh[16];
    uint8_t scales[8];
};
static_assert(sizeof(iq1m_block) == 56, "iq1m_block must be ggml's 56 bytes");

constexpr int IQ1M_K = 256;                       // values per block
constexpr int IQ1M_SUB = 8;                       // 32-value groups per block
constexpr int IQ1M_SUPER = IQ1M_K / QK8_0;        // 8 Q8 blocks per IQ1_M block
constexpr float IQ1M_DELTA = 0.125f;

// The 12-bit packed fp16 scale (ggml's iq1m_scale_t), read straight out of `scales`.
__host__ __device__ inline float iq1m_d(const uint8_t * sc) {
    const uint16_t u = (uint16_t)((((const uint16_t *)sc)[0] >> 12) |
                                  ((((const uint16_t *)sc)[1] >> 8) & 0x00F0) |
                                  ((((const uint16_t *)sc)[2] >> 4) & 0x0F00) |
                                  ((((const uint16_t *)sc)[3] >> 0) & 0xF000));
    return __half2float(*reinterpret_cast<const __half *>(&u));
}

// One 32-value group's two scales and four 11-bit grid indices.  `b` is the group index within the
// block (0..7); groups come in pairs that share a uint16 of `scales`.
struct iq1m_group {
    int idx[4];
    float delta[4];
    float dl[2];
};

__host__ __device__ inline iq1m_group iq1m_unpack(const iq1m_block & blk, int b) {
    iq1m_group g;
    const uint16_t * sc = (const uint16_t *)blk.scales;
    const float d = iq1m_d(blk.scales);
    const int sh = 6 * (b % 2);
    g.dl[0] = d * (float)(2 * ((sc[b / 2] >> (sh + 0)) & 0x7) + 1);
    g.dl[1] = d * (float)(2 * ((sc[b / 2] >> (sh + 3)) & 0x7) + 1);
    const uint8_t * q = blk.qs + 4 * b;
    const uint8_t * h = blk.qh + 2 * b;
    for (int l = 0; l < 4; ++l) {
        const uint8_t hb = h[l / 2];
        const int shift = (l % 2) ? 4 : 8;
        g.idx[l] = (int)q[l] | ((hb << shift) & 0x700);
        const bool neg = (l % 2) ? (hb & 0x80) : (hb & 0x08);
        g.delta[l] = neg ? -IQ1M_DELTA : IQ1M_DELTA;
    }
    return g;
}

// One row of 256 values, for the reference arm and for `r17_dense`'s decoder cross-check against
// llama.cpp's own `dequantize_row_iq1_m` (R32's rule, and the only way to see a table entry that is
// off by one).
inline void iq1m_dequant_row(const uint8_t * src, float * out, int K) {
    const int nb = K / IQ1M_K;
    for (int i = 0; i < nb; ++i) {
        const iq1m_block & blk = *reinterpret_cast<const iq1m_block *>(src + (size_t)i * sizeof(iq1m_block));
        for (int ib = 0; ib < IQ1M_SUB; ++ib) {
            const iq1m_group g = iq1m_unpack(blk, ib);
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = reinterpret_cast<const int8_t *>(&iq1s_grid_h[g.idx[l]]);
                const float dl = (l < 2) ? g.dl[0] : g.dl[1];
                for (int j = 0; j < 8; ++j)
                    out[i * IQ1M_K + ib * 32 + l * 8 + j] = dl * ((float)grid[j] + g.delta[l]);
            }
        }
    }
}

// Host reference: one IQ1_M row against a Q8 SoA activation (nblk 32-value blocks), per value.
inline float dot_iq1m_q8_ref(const iq1m_block * w, const int8_t * aq, const __half * ad, int nblk) {
    float acc = 0.f;
    for (int b = 0; b < nblk; ++b) {
        const iq1m_block & blk = w[b / IQ1M_SUPER];
        const int ib = b % IQ1M_SUPER;
        const iq1m_group g = iq1m_unpack(blk, ib);
        const float db = __half2float(ad[b]);
        float sum1 = 0.f, sum2 = 0.f;
        for (int l = 0; l < 4; ++l) {
            const int8_t * grid = reinterpret_cast<const int8_t *>(&iq1s_grid_h[g.idx[l]]);
            float s = 0.f, sa = 0.f;
            for (int j = 0; j < 8; ++j) {
                s += (float)grid[j] * (float)aq[b * QK8_0 + l * 8 + j];
                sa += (float)aq[b * QK8_0 + l * 8 + j];
            }
            s += g.delta[l] * sa;
            if (l < 2) sum1 += s; else sum2 += s;
        }
        acc += db * (g.dl[0] * sum1 + g.dl[1] * sum2);
    }
    return acc;
}

// ---------------------------------------------------------------- the expert union (decode)

// Per 32-value group, in dp4a terms: two 8-value halves per scale, each half = dot(grid, a) +
// delta * sum(a).  The grid entries are int8 already, so unlike IQ2_XXS there is no negation table
// and no sign LDS -- `sdot4` runs on the bytes as they sit in the grid.
__device__ inline void iq1m_dot32(const iq1m_block & blk, int ib, const int * a, const uint64_t * grid,
                                  float & sum1, float & sum2) {
    const iq1m_group g = iq1m_unpack(blk, ib);
    const int ones = 0x01010101;
    int isum[2] = {0, 0};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int64_t gv = grid[g.idx[l]];
        const int g0 = (int)(uint32_t)(uint64_t)gv;          // values 0..3 in one word
        const int g1 = (int)(uint32_t)((uint64_t)gv >> 32);  // values 4..7
        int acc = __builtin_amdgcn_sdot4(g0, a[2 * l + 0], 0, false);
        acc = __builtin_amdgcn_sdot4(g1, a[2 * l + 1], acc, false);
        int sa = __builtin_amdgcn_sdot4(a[2 * l + 0], ones, 0, false);
        sa = __builtin_amdgcn_sdot4(a[2 * l + 1], ones, sa, false);
        // the delta is a fraction of an integer sum: keep it in float, accumulate the int part apart
        isum[l < 2 ? 0 : 1] += acc;
        const float dterm = g.delta[l] * (float)sa;
        if (l < 2) sum1 += dterm; else sum2 += dterm;
    }
    sum1 += (float)isum[0];
    sum2 += (float)isum[1];
    sum1 *= g.dl[0];
    sum2 *= g.dl[1];
}

// R134: the `delta * sum(a)` term depends only on the activation, not on the weight.  Precompute its
// four 8-value sums once per lane/slot (as the same two sdot4s against 0x01010101 the row loop used)
// and reuse them across every row of the expert slab: halves the sdot count in the inner loop.
__device__ inline void iq1m_dot32_sa(const iq1m_block & blk, int ib, const int * a,
                                     const int * sa, const uint64_t * grid,
                                     float & sum1, float & sum2) {
    const iq1m_group g = iq1m_unpack(blk, ib);
    int isum[2] = {0, 0};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int64_t gv = grid[g.idx[l]];
        const int g0 = (int)(uint32_t)(uint64_t)gv;
        const int g1 = (int)(uint32_t)((uint64_t)gv >> 32);
        int acc = __builtin_amdgcn_sdot4(g0, a[2 * l + 0], 0, false);
        acc = __builtin_amdgcn_sdot4(g1, a[2 * l + 1], acc, false);
        isum[l < 2 ? 0 : 1] += acc;
        const float dterm = g.delta[l] * (float)sa[l];
        if (l < 2) sum1 += dterm; else sum2 += dterm;
    }
    sum1 += (float)isum[0];
    sum2 += (float)isum[1];
    sum1 *= g.dl[0];
    sum2 *= g.dl[1];
}

template <int SLOTS, int LPR = WAVE>
__global__ __launch_bounds__(256, 2)
void k_gemv_moe_union_iq1m(const iq1m_block * __restrict__ W, const int8_t * __restrict__ Aq,
                           const __half * __restrict__ Ad, float * __restrict__ out,
                           const int2 * __restrict__ assign, int rows, int nblk) {
    constexpr int ROWS = 4;
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;
    const int a = blockIdx.y;

    __shared__ uint64_t grid[IQ1S_GRID];
    for (int g = (int)threadIdx.x; g < IQ1S_GRID; g += (int)blockDim.x) grid[g] = iq1s_grid_h[g];
    __syncthreads();

    const int2 sel = assign[a];
    const int super_row = nblk / IQ1M_SUPER;
    const iq1m_block * wbase = W + (size_t)sel.x * rows * super_row;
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

    int sag[SLOTS][4];
    {
        const int ones = 0x01010101;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                int sa = __builtin_amdgcn_sdot4(aq[s][2 * l + 0], ones, 0, false);
                sa = __builtin_amdgcn_sdot4(aq[s][2 * l + 1], ones, sa, false);
                sag[s][l] = sa;
            }
        }
    }
    for (int r0 = (blockIdx.x * NGRP + grp) * ROWS; r0 < rows; r0 += stride * ROWS) {
#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= rows) break;
            const iq1m_block * wr = wbase + (size_t)row * super_row;
            float acc = 0.f;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int b = ll + s * LPR;
                if (b >= nblk) continue;
                const iq1m_block & blk = wr[b / IQ1M_SUPER];
                float s1 = 0.f, s2 = 0.f;
                iq1m_dot32_sa(blk, b % IQ1M_SUPER, aq[s], sag[s], grid, s1, s2);
                acc += asc[s] * (s1 + s2);
            }
            const float v = (LPR == WAVE) ? wave_sum(acc, ll) : half_wave_sum(acc);
            if (ll == 0) obase[row] = v;
        }
    }
}

template <int LPR, int SLOTS>
inline void launch_gemv_moe_union_iq1m_arm(const void * W, const void * Aq, const void * Ad,
                                           float * out, const int2 * assign, int rows, int nblk,
                                           int nassign, hipStream_t s) {
    const int bx = std::min(512, (rows + (256 / LPR) * 4 - 1) / ((256 / LPR) * 4));
    k_gemv_moe_union_iq1m<SLOTS, LPR><<<dim3(bx, nassign), 256, 0, s>>>(
        (const iq1m_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, rows, nblk);
}

inline void launch_gemv_moe_union_iq1m(const void * W, const void * Aq, const void * Ad, float * out,
                                       const int2 * assign, int rows, int nblk, int nassign,
                                       hipStream_t s) {
    if (nblk % IQ1M_SUPER) { fprintf(stderr, "moe_union_iq1m: nblk %d\n", nblk); abort(); }
    const int lpr = nblk <= 96 ? WAVE / 2 : WAVE;
    const int slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "moe_union_iq1m: nblk %d needs >3 slots\n", nblk); abort(); }
    if (lpr == WAVE / 2) {
        if (slots == 1)      launch_gemv_moe_union_iq1m_arm<WAVE / 2, 1>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else if (slots == 2) launch_gemv_moe_union_iq1m_arm<WAVE / 2, 2>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else                 launch_gemv_moe_union_iq1m_arm<WAVE / 2, 3>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
    } else {
        if (slots == 1)      launch_gemv_moe_union_iq1m_arm<WAVE, 1>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else if (slots == 2) launch_gemv_moe_union_iq1m_arm<WAVE, 2>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
        else                 launch_gemv_moe_union_iq1m_arm<WAVE, 3>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  iq1m union failed: %s (nblk %d)\n", hipGetErrorString(e), nblk);
}


// R131: grouped IQ1_M union -- unpack the ternary grid indices and deltas once per weight group and
// dot them against up to G tokens in one expert slot.
template <int SLOTS, int LPR, int G>
__global__ __launch_bounds__(256, 2)
void k_gemv_moe_group_iq1m(const iq1m_block * __restrict__ W, const int8_t * __restrict__ Aq,
                           const __half * __restrict__ Ad, float * __restrict__ out,
                           const int2 * __restrict__ assign, const int * __restrict__ order,
                           const int * __restrict__ off, const int2 * __restrict__ gdesc,
                           const int * __restrict__ ngroups, int rows, int nblk) {
    constexpr int ROWS = 4;
    const int gid = blockIdx.y;
    if (gid >= ngroups[0]) return;
    const int2 gd = gdesc[gid];
    const int slot = gd.x, beg = gd.y;
    const int ng = min(G, off[slot + 1] - beg);
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;

    __shared__ uint64_t grid[IQ1S_GRID];
    for (int g = (int)threadIdx.x; g < IQ1S_GRID; g += (int)blockDim.x) grid[g] = iq1s_grid_h[g];
    __syncthreads();

    const int super_row = nblk / IQ1M_SUPER;
    const iq1m_block * wbase = W + (size_t)slot * rows * super_row;

    int aq[G][SLOTS][8];
    float asc[G][SLOTS];
#pragma unroll
    for (int gj = 0; gj < G; ++gj) {
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const int b = ll + s * LPR;
            if (gj < ng && b < nblk) {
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
            const iq1m_block * wr = wbase + (size_t)row * super_row;
            float acc[G];
#pragma unroll
            for (int gj = 0; gj < G; ++gj) acc[gj] = 0.f;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int b = ll + s * LPR;
                if (b >= nblk) continue;
                const iq1m_block & blk = wr[b / IQ1M_SUPER];
                const iq1m_group g = iq1m_unpack(blk, b % IQ1M_SUPER);
                const int ones = 0x01010101;
                int is0[G], is1[G];
                float sum1[G], sum2[G];
#pragma unroll
                for (int gj = 0; gj < G; ++gj) { is0[gj] = 0; is1[gj] = 0; sum1[gj] = 0.f; sum2[gj] = 0.f; }
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int64_t gv = grid[g.idx[l]];
                    const int g0 = (int)(uint32_t)(uint64_t)gv;
                    const int g1 = (int)(uint32_t)((uint64_t)gv >> 32);
#pragma unroll
                    for (int gj = 0; gj < G; ++gj) {
                        if (gj >= ng) continue;
                        int a0 = __builtin_amdgcn_sdot4(g0, aq[gj][s][2 * l + 0], 0, false);
                        a0 = __builtin_amdgcn_sdot4(g1, aq[gj][s][2 * l + 1], a0, false);
                        int sa = __builtin_amdgcn_sdot4(aq[gj][s][2 * l + 0], ones, 0, false);
                        sa = __builtin_amdgcn_sdot4(aq[gj][s][2 * l + 1], ones, sa, false);
                        if (l < 2) is0[gj] += a0; else is1[gj] += a0;
                        const float dterm = g.delta[l] * (float)sa;
                        if (l < 2) sum1[gj] += dterm; else sum2[gj] += dterm;
                    }
                }
#pragma unroll
                for (int gj = 0; gj < G; ++gj) {
                    if (gj >= ng) continue;
                    float s1 = sum1[gj] + (float)is0[gj];
                    float s2 = sum2[gj] + (float)is1[gj];
                    s1 *= g.dl[0];
                    s2 *= g.dl[1];
                    acc[gj] += asc[gj][s] * (s1 + s2);
                }
            }
#pragma unroll
            for (int gj = 0; gj < G; ++gj) {
                if (gj >= ng) continue;
                const float v = (LPR == WAVE) ? wave_sum(acc[gj], ll) : half_wave_sum(acc[gj]);
                if (ll == 0) out[(size_t)order[beg + gj] * (size_t)rows + row] = v;
            }
        }
    }
}

template <int LPR, int SLOTS, int G>
inline void launch_gemv_moe_group_iq1m_arm(const void * W, const void * Aq, const void * Ad,
                                           float * out, const int2 * assign, const int * order,
                                           const int * off, const int2 * gdesc, const int * ngroups,
                                           int rows, int nblk, int nassign, hipStream_t s) {
    const int bx = std::min(512, (rows + (256 / LPR) * 4 - 1) / ((256 / LPR) * 4));
    k_gemv_moe_group_iq1m<SLOTS, LPR, G><<<dim3(bx, nassign), 256, 0, s>>>(
        (const iq1m_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, order, off,
        gdesc, ngroups, rows, nblk);
}

inline void launch_gemv_moe_group_iq1m(const void * W, const void * Aq, const void * Ad, float * out,
                                       const int2 * assign, const int * order, const int * off,
                                       const int2 * gdesc, const int * ngroups, int rows, int nblk,
                                       int nassign, hipStream_t s) {
    if (nblk % IQ1M_SUPER) { fprintf(stderr, "moe_group_iq1m: nblk %d\n", nblk); abort(); }
    const int lpr = nblk <= 96 ? WAVE / 2 : WAVE;
    const int slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "moe_group_iq1m: nblk %d\n", nblk); abort(); }
    auto go = [&](auto lpr_c, auto slots_c) {
        launch_gemv_moe_group_iq1m_arm<decltype(lpr_c)::value, decltype(slots_c)::value, 4>(
            W, Aq, Ad, out, assign, order, off, gdesc, ngroups, rows, nblk, nassign, s);
    };
    if (lpr == WAVE / 2) {
        if (slots == 1) go(std::integral_constant<int, WAVE / 2>{}, std::integral_constant<int, 1>{});
        else if (slots == 2) go(std::integral_constant<int, WAVE / 2>{}, std::integral_constant<int, 2>{});
        else go(std::integral_constant<int, WAVE / 2>{}, std::integral_constant<int, 3>{});
    } else {
        if (slots == 1) go(std::integral_constant<int, WAVE>{}, std::integral_constant<int, 1>{});
        else if (slots == 2) go(std::integral_constant<int, WAVE>{}, std::integral_constant<int, 2>{});
        else go(std::integral_constant<int, WAVE>{}, std::integral_constant<int, 3>{});
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  iq1m group failed: %s (nblk %d)\n", hipGetErrorString(e), nblk);
}

} // namespace gfx906_qwen4
