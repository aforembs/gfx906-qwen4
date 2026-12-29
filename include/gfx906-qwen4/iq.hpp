// IQ4_NL: the largest expert pack in the real model (8.49 GB, R19), read in place.
//
// R16 measured Q4_K at parity in time with Q8 for half the bytes, and R19 then found that no
// expert tensor in the actual file is Q4_K -- the experts are IQ2/IQ3/IQ4_NL/Q2_0.  The
// cheapest of those to decode is IQ4_NL: 18 bytes per 32 values (the same 0.5625 B/value as
// Q4_K) but the nibbles index a 16-entry *table* rather than being scaled directly:
//
//   block_iq4_nl { ggml_half d; uint8_t qs[16]; }        y[j] = d*ks[qs[j]&0xF]  (j = 0..15)
//                                                        y[j+16] = d*ks[qs[j]>>4]
//   ks = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}
//
// So this is the test of R16's "unpack must cost <= 2 ops per 4 values" rule: the same bytes as
// Q4_K, but every value needs a table lookup.  If that rule is what makes Q4_K fast, IQ4_NL
// should lose; if it holds, the wider formats (IQ2/IQ3_S) are affordable too.
//
//   ./build/r11_iq [rows] [K] [iters]
//
// Rows/K default to the expert gate|up shape (2304 x 2304) so the Q4_K number is R16's.
#pragma once

#include "gfx906-qwen4/q8.hpp"

namespace gfx906_qwen4 {

struct iq4nl_block {           // 18 bytes, 32 values -- ggml's block_iq4_nl
    __half  d;
    uint8_t qs[16];
};
static_assert(sizeof(iq4nl_block) == 18, "iq4nl_block must be ggml's 18 bytes");

constexpr int QK4_NL = 32;                     // values per IQ4_NL block
#define GFX906_QWEN4_IQ4NL_KS -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113
static const signed char kvalues_iq4nl_h[16] = { GFX906_QWEN4_IQ4NL_KS };   // host (ref + packer)
// The table is passed as a pointer rather than reached through a __constant__ symbol: with
// the symbol, the kernel silently read zeros on this toolchain (gfx906, ROCm 7.2) and every
// dot came out 0 with no launch error -- the failure mode R9 warns about for bad launches.
// An explicit 16-byte device buffer goes through the ordinary path.  Shortcut: the host
// table is enough for the reference and the packer, and the device copy is uploaded once.

// Reference: dequantise the block and dot it against the Q8 activation, in float.
inline float dot_iq4nl_q8_ref(const iq4nl_block * w, const int8_t * aq, const __half * ad,
                              int nblk) {
    float acc = 0.f;
    for (int b = 0; b < nblk; ++b) {
        const float d = __half2float(w[b].d);
        float t = 0.f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t qb = w[b].qs[j];
            t += (float)kvalues_iq4nl_h[qb & 0xF] * (float)aq[b * QK8_0 + j];
            t += (float)kvalues_iq4nl_h[qb >> 4] * (float)aq[b * QK8_0 + j + 16];
        }
        acc += d * __half2float(ad[b]) * t;
    }
    return acc;
}

// ---------------------------------------------- the two decode arms (R20)
//
// DECODE 0 -- the table lives in LDS and every value is a gather + fp16 convert +
// fma: `lut[qs[j] & 0xF] * (float)aq`.  32 of those per 32-value block, i.e. ~190
// instructions, against 8 for Q8's sdot4.  This is the arm R20 measured at 139-195
// GB/s (0.54-0.65x Q4_K on the same bytes) and it is kept as the counter-example.
//
// DECODE 1 -- keep the table in four registers and select the bytes with
// V_PERM_B32: for 4 packed bytes (8 nibbles, i.e. 8 values) it is 4 perms to
// narrow each index set to 0..7, 2 perms to choose between the table's low and
// high half by index bit 3, and then the two resulting int8x4 are sdot4'd
// against the activation -- 8 instructions for 8 values instead of ~48, and no
// float anywhere.  This is llama.cpp's HIP trick (ggml-cuda/vecdotq.cuh,
// get_int_from_table_16); the intrinsic is used rather than __byte_perm because
// on gfx906 __byte_perm compiles to the same V_PERM_B32 and the CUDA form needs
// two extra perms to handle index bit 3.
//
// __builtin_amdgcn_perm(a, b, sel): byte i of the result comes from the 8-byte
// {a, b} at the nibble sel[i], where 0-3 selects b's bytes and 4-7 selects a's.
// That asymmetry is why the table halves are passed in that order below, and it
// is checked byte for byte by the CPU-reference smoke in bench/r11_iq.hip.
__device__ inline int dot32_iq4nl_perm(const uint8_t * qs, const int * a, uint4 t) {
    int isum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {              // 4 words = 8 values each
        const int q4 = *reinterpret_cast<const int *>(qs + 4 * i);
        const int e = q4, o = q4 >> 4;          // low nibbles: values 0..15, high: 16..31
        const uint32_t em = 0x03020100u | ((uint32_t)(e & 0x08080808) >> 1);
        const uint32_t om = 0x03020100u | ((uint32_t)(o & 0x08080808) >> 1);
        const uint32_t elo = __builtin_amdgcn_perm(t.y, t.x, e & 0x07070707);
        const uint32_t olo = __builtin_amdgcn_perm(t.y, t.x, o & 0x07070707);
        const uint32_t ehi = __builtin_amdgcn_perm(t.w, t.z, e & 0x07070707);
        const uint32_t ohi = __builtin_amdgcn_perm(t.w, t.z, o & 0x07070707);
        const int ve = (int)__builtin_amdgcn_perm(ehi, elo, em);   // values 0..3 in byte order
        const int vo = (int)__builtin_amdgcn_perm(ohi, olo, om);   // values 16..19
        isum = __builtin_amdgcn_sdot4(ve, a[i], isum, false);
        isum = __builtin_amdgcn_sdot4(vo, a[i + 4], isum, false);
    }
    return isum;
}

// The R20 arm: one LDS gather and two converts per value.  Returns a float in the
// activation's own scale (the caller multiplies by the block scale).
__device__ inline float dot32_iq4nl_gather(const uint8_t * qs, const int * a, const signed char * lut) {
    float t = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint8_t qb = qs[j];
        const int alo = a[j / 4], ahi = a[(j + 16) / 4];
        const int8_t wlo = (int8_t)((alo >> (8 * (j % 4))) & 0xFF);
        const int8_t whi = (int8_t)((ahi >> (8 * ((j + 16) % 4))) & 0xFF);
        t += (float)lut[qb & 0xF] * (float)wlo + (float)lut[qb >> 4] * (float)whi;
    }
    return t;
}

// DECODE selects between the two decode arms above.
//
// LPR is lanes per row: WAVE (one row per wave) or WAVE/2 (two rows per wave, 5-step
// reduction).  SLOTS = ceil(nblk / LPR).  Lanes that own no block are predicated out, so
// the useful fraction of a wave is nblk/(LPR*SLOTS) -- at 64 lanes and K=640 (nblk 20)
// that is 31%, and the model's expert down_proj is exactly K=640 (R21).  LPR 32 with
// SLOTS 1 gives 62% on the same shape.
template <int SLOTS, int DECODE, int LPR = WAVE>
__global__ __launch_bounds__(256, 2)
void k_gemv_iq4nl(const iq4nl_block * __restrict__ W, const int8_t * __restrict__ Aq,
                  const __half * __restrict__ Ad, float * __restrict__ out, int M, int nblk,
                  const signed char * __restrict__ ks) {
    constexpr int NGRP = 256 / LPR;                // row groups per block
    const int ll = threadIdx.x % LPR;              // lane within the row group
    const int wave = threadIdx.x / WAVE;
    const int grp = threadIdx.x / LPR;             // row group within the block
    const int stride = gridDim.x * NGRP;

    __shared__ signed char lut[16];
    if (DECODE == 0 && threadIdx.x < 16) lut[threadIdx.x] = ks[threadIdx.x];
    if (DECODE == 0) __syncthreads();
    // four dwords of the same 16 bytes, in registers (a pointer, not a __constant__
    // symbol: the symbol read as zeros on this toolchain, R20 bug 3)
    const uint4 t = (DECODE == 1) ? *reinterpret_cast<const uint4 *>(ks) : make_uint4(0, 0, 0, 0);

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

    // The row index depends on the group only, never on a lane, so both halves of the wave
    // stay together through the reduction (R7's rule: a per-group row may not break the wave).
    for (int r = (blockIdx.x * NGRP + grp); r < M; r += stride) {
        const iq4nl_block * wr = W + (size_t)r * nblk;
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const int b = ll + s * LPR;
            if (b >= nblk) continue;              // predicated, not a wave exit
            const iq4nl_block & blk = wr[b];
            const float d = __half2float(blk.d) * asc[s];
            if constexpr (DECODE == 1) acc += d * (float)dot32_iq4nl_perm(blk.qs, aq[s], t);
            else                       acc += d * dot32_iq4nl_gather(blk.qs, aq[s], lut);
        }
        // Without this the idle lanes (b >= nblk) each write their own zero over the row --
        // the kernel then "runs" and produces 0.000 for every row with no launch error, which
        // is exactly what the first version of this bench measured.
        const float v = (LPR == WAVE) ? wave_sum(acc, ll) : half_wave_sum(acc);
        if (ll == 0) out[r] = v;
    }
}

// LPR 32 is worth it whenever 64-lane slots leave more than a third of the wave idle: at
// nblk 20 (K=640, the expert down_proj) 64 lanes use 31% and 32 lanes use 62%; at nblk 80
// (K=2560, gate|up) 3x32 = 96 lane-slots for 80 blocks (83%) beats 2x64 = 128 (62%).  Above
// ~96 blocks the 5-step reduction and the extra slot stop paying, so stay at 64 (R21).
constexpr int iq_lpr_for(int nblk) { return nblk <= 96 ? WAVE / 2 : WAVE; }

template <int DECODE = 1>
inline void launch_gemv_iq4nl(const void * W, const int8_t * Aq, const __half * Ad, float * out,
                              int M, int nblk, hipStream_t s, const signed char * ks) {
    const int lpr = iq_lpr_for(nblk);
    const int slots = (nblk + lpr - 1) / lpr;     // IQ4_NL has one block per Q8 block
    const int bx = std::min(512, (M + (256 / lpr) - 1) / (256 / lpr));
    if (slots > 3) { printf("  iq4nl: nblk %d needs more than 3 slots at lpr %d\n", nblk, lpr); return; }
#define GFX906_QWEN4_IQ_LAUNCH(S, L) \
    k_gemv_iq4nl<S, DECODE, L><<<bx, 256, 0, s>>>((const iq4nl_block *)W, Aq, Ad, out, M, nblk, ks)
    if (lpr == WAVE / 2) {
        switch (slots) {
            case 1: GFX906_QWEN4_IQ_LAUNCH(1, WAVE / 2); break;
            case 2: GFX906_QWEN4_IQ_LAUNCH(2, WAVE / 2); break;
            default: GFX906_QWEN4_IQ_LAUNCH(3, WAVE / 2); break;
        }
    } else {
        switch (slots) {
            case 1: GFX906_QWEN4_IQ_LAUNCH(1, WAVE); break;
            case 2: GFX906_QWEN4_IQ_LAUNCH(2, WAVE); break;
            default: GFX906_QWEN4_IQ_LAUNCH(3, WAVE); break;
        }
    }
#undef GFX906_QWEN4_IQ_LAUNCH
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  iq4nl launch failed: %s (bx %d nblk %d lpr %d)\n",
                                hipGetErrorString(e), bx, nblk, lpr);
}

// Explicit-arm launchers, so a bench can time both lanes-per-row choices on one shape.
template <int SLOTS, int DECODE, int LPR>
inline void launch_gemv_iq4nl_arm(const void * W, const int8_t * Aq, const __half * Ad,
                                  float * out, int M, int nblk, hipStream_t s,
                                  const signed char * ks) {
    const int bx = std::min(512, (M + (256 / LPR) - 1) / (256 / LPR));
    k_gemv_iq4nl<SLOTS, DECODE, LPR><<<bx, 256, 0, s>>>((const iq4nl_block *)W, Aq, Ad, out, M,
                                                        nblk, ks);
}

// ------------------------------- the expert union on IQ4_NL (the path R19 asks for)
//
// Same decomposition as k_gemv_moe_union_q4k: one block per (row group, assignment), the
// assignment's activation blocks held in registers across the rows, lane l owns sub-blocks
// l, l+64, l+128.  IQ4_NL needs no `-dmin*m_j*sum_i a_i` correction (its block scale is a
// single fp16), so the inner loop is the decode plus one int dot per 32 values -- which is
// why DECODE=1 matters here more than in the GEMV: this is 90% of the expert bytes.
template <int SLOTS, int DECODE, int LPR = WAVE>
__global__ __launch_bounds__(256, 2)
void k_gemv_moe_union_iq4nl(const iq4nl_block * __restrict__ W, const int8_t * __restrict__ Aq,
                            const __half * __restrict__ Ad, float * __restrict__ out,
                            const int2 * __restrict__ assign, int rows, int nblk,
                            const signed char * __restrict__ ks) {
    constexpr int ROWS = 4;
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int wave = threadIdx.x / WAVE;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;
    const int a = blockIdx.y;

    __shared__ signed char lut[16];
    if (DECODE == 0 && threadIdx.x < 16) lut[threadIdx.x] = ks[threadIdx.x];
    if (DECODE == 0) __syncthreads();
    const uint4 t = (DECODE == 1) ? *reinterpret_cast<const uint4 *>(ks) : make_uint4(0, 0, 0, 0);

    const int2 sel = assign[a];                  // .x = expert, .y = token
    const iq4nl_block * wbase = W + (size_t)sel.x * rows * nblk;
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
            const iq4nl_block * wr = wbase + (size_t)row * nblk;
            float acc = 0.f;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int b = ll + s * LPR;
                if (b >= nblk) continue;                  // predicated, not a wave exit
                const iq4nl_block & blk = wr[b];
                const float d = __half2float(blk.d) * asc[s];
                if constexpr (DECODE == 1) acc += d * (float)dot32_iq4nl_perm(blk.qs, aq[s], t);
                else                       acc += d * dot32_iq4nl_gather(blk.qs, aq[s], lut);
            }
            const float v = (LPR == WAVE) ? wave_sum(acc, ll) : half_wave_sum(acc);
            if (ll == 0) obase[row] = v;
        }
    }
}

// The union takes the same lanes-per-row decision as the GEMV: at K=640 (nblk 20) the
// 64-lane form leaves 69% of every wave idle and the down-projection is half of an expert's
// bytes (0.92 of 1.87 MB in blk.0 of the real file, R21).
inline dim3 iq_union_grid(int rows, int nassign, int lpr) {
    return dim3(moe_union_bx(rows, nassign, 4, 256 / lpr), nassign);   // R120/R159: see q8.hpp
}

template <int DECODE = 1>
inline void launch_gemv_moe_union_iq4nl(const void * W, const void * Aq, const void * Ad,
                                        float * out, const int2 * assign, int rows, int nblk,
                                        int nassign, hipStream_t s, const signed char * ks) {
    const int lpr = iq_lpr_for(nblk);
    const int slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "moe_union_iq4nl: nblk %d\n", nblk); abort(); }
    const dim3 grid = iq_union_grid(rows, nassign, lpr);
#define GFX906_QWEN4_IQU_LAUNCH(S, L) \
    k_gemv_moe_union_iq4nl<S, DECODE, L><<<grid, 256, 0, s>>>( \
        (const iq4nl_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, rows, nblk, ks)
    if (lpr == WAVE / 2) {
        switch (slots) {
            case 1: GFX906_QWEN4_IQU_LAUNCH(1, WAVE / 2); break;
            case 2: GFX906_QWEN4_IQU_LAUNCH(2, WAVE / 2); break;
            default: GFX906_QWEN4_IQU_LAUNCH(3, WAVE / 2); break;
        }
    } else {
        switch (slots) {
            case 1: GFX906_QWEN4_IQU_LAUNCH(1, WAVE); break;
            case 2: GFX906_QWEN4_IQU_LAUNCH(2, WAVE); break;
            default: GFX906_QWEN4_IQU_LAUNCH(3, WAVE); break;
        }
    }
#undef GFX906_QWEN4_IQU_LAUNCH
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  iq4nl union failed: %s (nblk %d lpr %d)\n",
                                hipGetErrorString(e), nblk, lpr);
}

// ------------------------------------------------ IQ4_XS: ggml's block_iq4_xs (R71)
//
// 136 bytes per 256 values: the *same* 16-entry table as IQ4_NL, but the scale is a 6-bit
// integer per 32 values instead of an fp16, so a 256-value block carries one fp16 super-scale
// and eight 6-bit sub-scales (4 low bits in scales_l, 2 high bits packed into scales_h, biased
// by 32).  The unit of work is therefore still one 32-value Q8 block -- the addressing is 17
// bytes per unit inside a 136-byte block, and the decode is IQ4_NL's.
//
// This exists because the file is not homogeneous: blk.0..23 ship IQ3_S gate|up, blk.24..39
// ship **IQ4_XS**, which the whole-model rung found by producing NaN at layer 24 and nothing
// anywhere else (R71).  R52 measured "IQ3_S gate|up at 245 GB/s" on the layers it touched and
// reported that as the model's number; it is half of one.
struct iq4xs_block {           // 136 bytes, 256 values -- ggml's block_iq4_xs
    __half d;                  // the super-scale of 256 values
    uint16_t scales_h;         // 2 high bits of each of the 8 sub-scales
    uint8_t scales_l[4];       // 4 low bits each, two per byte
    uint8_t qs[128];           // 8 sub-blocks x 16 bytes = 32 nibbles
};
static_assert(sizeof(iq4xs_block) == 136, "iq4xs_block must be ggml's 136 bytes");

constexpr int IQ4XS_PER = 8;   // 32-value units per 256-value block

__host__ __device__ inline float iq4xs_scale(const iq4xs_block & b, int sub) {
    const int ls = ((b.scales_l[sub >> 1] >> (4 * (sub & 1))) & 0xF) | (((b.scales_h >> (2 * sub)) & 3) << 4);
    return (float)(ls - 32);
}

// Reference: dequantise and dot in float, over the same bytes the kernel reads.
inline float dot_iq4xs_q8_ref(const iq4xs_block * w, const int8_t * aq, const __half * ad, int nblk) {
    float acc = 0.f;
    for (int b = 0; b < nblk; ++b) {                 // one 32-value unit per Q8 block
        const iq4xs_block & blk = w[b / IQ4XS_PER];
        const int sub = b % IQ4XS_PER;
        const float d = __half2float(blk.d) * iq4xs_scale(blk, sub);
        const uint8_t * qs = blk.qs + sub * 16;
        float t = 0.f;
        for (int j = 0; j < 16; ++j) {
            t += (float)kvalues_iq4nl_h[qs[j] & 0xF] * (float)aq[b * QK8_0 + j];
            t += (float)kvalues_iq4nl_h[qs[j] >> 4] * (float)aq[b * QK8_0 + j + 16];
        }
        acc += d * __half2float(ad[b]) * t;
    }
    return acc;
}

// The expert union on IQ4_XS: the same shape as the IQ4_NL union (one 32-value unit per lane,
// four rows per group, the activation resident in registers across the rows).
template <int SLOTS, int LPR = WAVE>
__global__ __launch_bounds__(256, 2)
void k_gemv_moe_union_iq4xs(const iq4xs_block * __restrict__ W, const int8_t * __restrict__ Aq,
                            const __half * __restrict__ Ad, float * __restrict__ out,
                            const int2 * __restrict__ assign, int rows, int nblk,
                            const signed char * __restrict__ ks) {
    constexpr int ROWS = 4;
    constexpr int NGRP = 256 / LPR;
    const int ll = threadIdx.x % LPR;
    const int wave = threadIdx.x / WAVE;
    const int grp = threadIdx.x / LPR;
    const int stride = gridDim.x * NGRP;
    const int a = blockIdx.y;

    const uint4 t = *reinterpret_cast<const uint4 *>(ks);

    const int2 sel = assign[a];
    const iq4xs_block * wbase = W + (size_t)sel.x * rows * (nblk / IQ4XS_PER);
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
            if (row >= rows) break;
            const iq4xs_block * wr = wbase + (size_t)row * (nblk / IQ4XS_PER);
            float acc = 0.f;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int b = ll + s * LPR;
                if (b >= nblk) continue;
                const iq4xs_block & blk = wr[b / IQ4XS_PER];
                const float d = __half2float(blk.d) * iq4xs_scale(blk, b % IQ4XS_PER) * asc[s];
                acc += d * (float)dot32_iq4nl_perm(blk.qs + (b % IQ4XS_PER) * 16, aq[s], t);
            }
            const float v = (LPR == WAVE) ? wave_sum(acc, ll) : half_wave_sum(acc);
            if (ll == 0) obase[row] = v;
        }
    }
}

template <int SLOTS, int LPR>
inline void launch_gemv_moe_union_iq4xs_arm(const void * W, const void * Aq, const void * Ad,
                                            float * out, const int2 * assign, int rows, int nblk,
                                            int nassign, hipStream_t s, const signed char * ks) {
    const dim3 grid = iq_union_grid(rows, nassign, LPR);
    k_gemv_moe_union_iq4xs<SLOTS, LPR><<<grid, 256, 0, s>>>(
        (const iq4xs_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, rows, nblk, ks);
}

inline void launch_gemv_moe_union_iq4xs(const void * W, const void * Aq, const void * Ad, float * out,
                                        const int2 * assign, int rows, int nblk, int nassign,
                                        hipStream_t s, const signed char * ks) {
    if (nblk % IQ4XS_PER) { fprintf(stderr, "moe_union_iq4xs: nblk %d\n", nblk); abort(); }
    const int lpr = iq_lpr_for(nblk), slots = (nblk + lpr - 1) / lpr;
    if (slots > 3) { fprintf(stderr, "moe_union_iq4xs: nblk %d needs more than 3 slots\n", nblk); abort(); }
    if (lpr == WAVE / 2) {
        if (slots == 1)      launch_gemv_moe_union_iq4xs_arm<1, WAVE / 2>(W, Aq, Ad, out, assign, rows, nblk, nassign, s, ks);
        else if (slots == 2) launch_gemv_moe_union_iq4xs_arm<2, WAVE / 2>(W, Aq, Ad, out, assign, rows, nblk, nassign, s, ks);
        else                 launch_gemv_moe_union_iq4xs_arm<3, WAVE / 2>(W, Aq, Ad, out, assign, rows, nblk, nassign, s, ks);
    } else {
        if (slots == 1)      launch_gemv_moe_union_iq4xs_arm<1, WAVE>(W, Aq, Ad, out, assign, rows, nblk, nassign, s, ks);
        else if (slots == 2) launch_gemv_moe_union_iq4xs_arm<2, WAVE>(W, Aq, Ad, out, assign, rows, nblk, nassign, s, ks);
        else                 launch_gemv_moe_union_iq4xs_arm<3, WAVE>(W, Aq, Ad, out, assign, rows, nblk, nassign, s, ks);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) printf("  iq4xs union failed: %s (nblk %d lpr %d)\n",
                                hipGetErrorString(e), nblk, lpr);
}

// Explicit-arm launcher for the bench (both lanes-per-row choices on one shape).
template <int SLOTS, int DECODE, int LPR>
inline void launch_gemv_moe_union_iq4nl_arm(const void * W, const void * Aq, const void * Ad,
                                            float * out, const int2 * assign, int rows, int nblk,
                                            int nassign, hipStream_t s, const signed char * ks) {
    const dim3 grid = iq_union_grid(rows, nassign, LPR);
    k_gemv_moe_union_iq4nl<SLOTS, DECODE, LPR><<<grid, 256, 0, s>>>(
        (const iq4nl_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, rows, nblk, ks);
}

// Host-side packer for the bench: quantise floats to IQ4_NL with the nearest table entry
// (llama.cpp's own quantiser is iterative over the scale for quality; the bench only needs a
// valid block, and the reference dequantises whatever lands in it).
inline void pack_iq4nl_row(const float * x, iq4nl_block * out, int K) {
    const int nblk = K / QK4_NL;
    for (int b = 0; b < nblk; ++b) {
        iq4nl_block & blk = out[b];
        float amax = 0.f;
        for (int j = 0; j < QK4_NL; ++j) amax = std::max(amax, fabsf(x[b * QK4_NL + j]));
        const float d = amax / 127.f;
        blk.d = __float2half(d != 0.f ? d : 1.f);
        for (int j = 0; j < QK4_NL / 2; ++j) {
            auto q = [&](float v) {
                const float t = v / (d != 0.f ? d : 1.f);
                int best = 0; float bd = 1e30f;
                for (int k = 0; k < 16; ++k) {
                    const float e = fabsf(t - (float)kvalues_iq4nl_h[k]);
                    if (e < bd) { bd = e; best = k; }
                }
                return best;
            };
            const int lo = q(x[b * QK4_NL + j]), hi = q(x[b * QK4_NL + j + QK4_NL / 2]);
            blk.qs[j] = (uint8_t)(lo | (hi << 4));
        }
    }
}

} // namespace gfx906_qwen4
