// gfx906 int8-dot GEMV.  v6.
//
// History, because most of these were silent-wrong-answer or self-inflicted
// performance bugs:
//   v2  activation staged in LDS, correct, but 4-way LDS bank conflicts.
//   v3  activation moved to registers; crashed the GPU on its first launch
//       (2026-11-25 15:41, ring gfx timeout, machine had to be rebooted).
//   v4  wave-exit rule fixed (no hang), but every arm was numerically wrong:
//       the register tile was int[16] = 64 int8 per lane while an x4 group
//       holds 128 int8, so half of every group was dropped from the sum.
//   v5  full group tile, registers for BATCH <= 2: correct, but LLVM SROA'd the
//       136-byte group struct into scratch (440 B spill/thread) and it ran at
//       5% of the stream ceiling.
//   v6  activation lives in LDS for every batch size with a conflict-free
//       stride; only the 8 ints of one block, one row, are in flight.  One
//       templated tile serves both the dot4 and the fp16-arithmetic arms.
//   v6b (this file, `k_gemv_q8s_batch_v6`) packs the tail of the last 64-lane
//       slot instead of leaving 48 lanes adding zero (R6, 1.06-1.15x).
//   v7  (`k_gemv_q8s_batch_v7`) gives a lane 2-4 K-blocks so the wave sum is
//       5 steps instead of 6 and serves 2-16 rows at once (R7, 1.2-2.3x).  This
//       is the batch>=4 kernel: 22 us on 1280x2560 batch 8, 155 GB/s.
//   v8/v9 tried the two things R7's instruction counts suggested -- a double-
//       buffered weight prefetch and 16-byte units per lane.  Both lost and both
//       are in attic/, with their numbers, so nobody re-derives them (R8).
//       v7 also carries a diagnostic template parameter (reduction / LDS / weight
//       loads off at compile time, -DGFX906_QWEN4_ABLATION) that produced R8's table.
//   v10/v11 tried to attack the LDS term that R8's ablation priced at 19 us of 62:
//       hoisting the reads out of the dot loop, and register-blocking two rows
//       against one read.  Both spill at 2 blocks/CU and lose 3-7x; the register
//       file is the wall (R9).  Also in attic/.  Do not add a live value to this
//       kernel without reading R9 first.
//
// ---- the hang (v3), do not repeat it -------------------------------------
//   `if (lane >= ngrp) return;` followed by `__shfl_xor_sync(0xffffffff, ...)`.
//   Lanes that exited a wave are not "ignored" by the mask: on gfx906 the
//   reduction waits for them, the wavefront never completes, the kernel becomes
//   unkillable and the whole shader partition hangs (ring gfx timeout, sway
//   wedged, reboot).  The router shape has ngrp = 2560/128 = 20 of 64 lanes, so
//   every shape hit it.  Rules for every kernel here:
//     * never return/break out of a wave before a full-mask __shfl_*_sync;
//     * idle lanes take the safe path (guarded load, zero contribution);
//     * a `break` must be wave-uniform (depend only on blockIdx / wave).
//   Run `./build/r1_dot --smoke` after touching a kernel: one bounded launch
//   per arm, every row checked, so a bug costs a launch and not a reboot.
//
// ---- why this decomposition ---------------------------------------------
// Every shape in both models has K <= 2560, i.e. ngrp <= 20 Q8 groups of 128
// values, so one wave of 64 lanes maps lane -> group with no stride loop and a
// lane's 136-byte weight group is one contiguous read.
//
// The activation is one vector per token, reused across all M rows.  It is
// staged in LDS at a 148-byte stride per (token, group): 32 ints at offset 0,
// four fp32 scales at offset 128.  148/4 = 37 ints, and 37 mod 32 = 5 is
// coprime with the 32 banks, so lane l hits bank 5l + j -- conflict-free.
// A 136-byte stride would be 2-way conflicted and 128 bytes 32-way.
//
// Registers hold only what a row needs: 8 weight ints per block, ROWS rows in
// flight for memory parallelism, ROWS*BATCH accumulators.  Keeping the
// activation in registers instead costs 32 VGPRs per token and spills.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include "gfx906-qwen4/q8.hpp"

namespace gfx906_qwen4 {

inline constexpr int WAVE = 64;          // gfx906 is wave64
inline constexpr int GRP_INTS = 32;      // 128 int8 values per q8_block_x4
inline constexpr int LDS_STRIDE = 148;   // 128 B ints + 16 B scales + 4 B pad

// rows in flight per wave: enough loads outstanding to saturate HBM, few enough
// accumulators to stay out of scratch
constexpr int rows_for(int batch) { return batch <= 2 ? 4 : 2; }


// Four independent V_DOT4 chains instead of one.
//
// The natural inner loop is `isum = sdot4(w[j], a[j], isum)` eight times, which
// is a single 8-deep dependency chain at 4-8 cycles per V_DOT4.  Measured cost:
// batch 8 on 6144x2560 ran at 1.5 TFLOP/s, ~10% of the V_DOT4 rate, while batch 1
// on the same shape is weight-bound.  Splitting the eight into four chains of two
// leaves the same instructions with 4x the ILP, which is all this is.
__device__ inline int dot8_ilp4(const int (&w)[8], const int (&a)[8]) {
    int i0 = __builtin_amdgcn_sdot4(w[0], a[0], 0, false);
    int i1 = __builtin_amdgcn_sdot4(w[1], a[1], 0, false);
    int i2 = __builtin_amdgcn_sdot4(w[2], a[2], 0, false);
    int i3 = __builtin_amdgcn_sdot4(w[3], a[3], 0, false);
    i0 = __builtin_amdgcn_sdot4(w[4], a[4], i0, false);
    i1 = __builtin_amdgcn_sdot4(w[5], a[5], i1, false);
    i2 = __builtin_amdgcn_sdot4(w[6], a[6], i2, false);
    i3 = __builtin_amdgcn_sdot4(w[7], a[7], i3, false);
    return (i0 + i1) + (i2 + i3);
}
// One chain per dot: integer addition is associative mod 2^32, so bit-identical to dot8_ilp4, and in
// the four-row tile the 32 independent dots already provide the ILP without the extra live regs.
__device__ inline int dot8_seq(const int (&w)[8], const int (&a)[8]) {
    int i = __builtin_amdgcn_sdot4(w[0], a[0], 0, false);
    i = __builtin_amdgcn_sdot4(w[1], a[1], i, false);
    i = __builtin_amdgcn_sdot4(w[2], a[2], i, false);
    i = __builtin_amdgcn_sdot4(w[3], a[3], i, false);
    i = __builtin_amdgcn_sdot4(w[4], a[4], i, false);
    i = __builtin_amdgcn_sdot4(w[5], a[5], i, false);
    i = __builtin_amdgcn_sdot4(w[6], a[6], i, false);
    i = __builtin_amdgcn_sdot4(w[7], a[7], i, false);
    return i;
}

// ---- the reduction, and why it is not __shfl_xor_sync
//
// A GEMV with one K-block per lane needs a 64-lane sum per (row, token).  That
// sum is where the batch kernel's time went: `__shfl_xor_sync` has to be correct
// for a wave with inactive lanes, so each of the 6 butterfly steps compiles to
//     v_and, v_xor, v_add, v_cmp, v_cndmask, v_lshl        (6 VALU)
//     s_cmp_eq, s_cselect, s_cmp_lg, s_cbranch, s_cmp_eq,
//     s_cselect, s_andn2, s_cbranch                         (8 SALU + branches)
//     ds_bpermute_b32, s_waitcnt, v_add_f32                 (the actual work)
// ~16 instructions per step, 96 per reduction, against 16 V_DOT4 for the whole
// 2560-deep row.  Profiled: VALU 48%, SALU 42% of issue slots with 76% VALU
// utilisation -- an issue-bound kernel doing bookkeeping.
//
// All of that is provably unnecessary here: no lane ever leaves the wave before
// the reduction (the only `break` is wave-uniform, on a row index), so the mask
// path is dead code the compiler cannot remove.  ds_bpermute by hand is the same
// instruction the compiler would have emitted, minus the mask logic, and it is
// legal for exactly the reason the masked form is legal: every lane participates.
// Do not use this in a kernel where a lane can exit early -- that is the v3 hang
// (see the header).
__device__ inline float xor_bcast(float v, int xormask) {
    // The intrinsic, not inline asm: the compiler knows this is an LDS
    // operation and emits the s_waitcnt before the value is used.  Hand-written
    // asm without that wait reads a stale register and gives a wrong sum.
    const int lane = (int)(threadIdx.x & (WAVE - 1));
    const int r = __builtin_amdgcn_ds_bpermute((lane ^ xormask) * 4, __float_as_int(v));
    return __int_as_float(r);
}

// Full-wave sum; every lane ends up with the total.  Requires all 64 lanes live.
__device__ inline float wave_sum(float v, int lane) {
#pragma unroll
    for (int off = WAVE / 2; off > 0; off >>= 1) v += xor_bcast(v, off);
    return v;
}

// ------------------------------------------------- IQ sign machinery (R24, R25)
//
// IQ2/IQ3_S family blocks store signs as one byte per 8 values (bit j = value j), with the 8th
// bit recoverable as the parity of the 7 stored ones.  Turning that byte into a per-byte
// negation of a 4-value weight dword is the expensive part of the decode, and the cheap way is
// to tabulate the *increments*: for each of the 128 stored sign values, two dwords whose bytes
// are 0x00/0x01 for the low and high nibble of the sign byte.  Then
//
//     signed = (grid ^ (inc * 0xFF)) + inc
//
// is a correct per-byte negate as long as no grid byte is 0 ((255 - g) + 1 = 256 carries when
// g == 0; the iq2xxs/iq3xxs grids are 8..43 and 4..62, so they are safe and the reference check
// is what keeps that true).
//
// Do not try to derive the 0/1 bytes arithmetically: `sb & 0x08040201` tests a different bit in
// each byte and yields 0/1/2/4/8, and multiplying that by 0xFF carries into the next byte.  That
// version passed nine of ten super-blocks of a test row (R24).
__device__ inline void build_sign_pair_table(uint2 * tab, int tid, int nthreads) {
    for (int v7 = tid; v7 < 128; v7 += nthreads) {
        const int sb = v7 ^ ((__builtin_popcount(v7) & 1) << 7);
        uint32_t a = 0, b = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if ((sb >> k) & 1) a |= 1u << (8 * k);
            if ((sb >> (k + 4)) & 1) b |= 1u << (8 * k);
        }
        tab[v7] = make_uint2(a, b);
    }
    __syncthreads();
}

// R51: the same 128-entry table in two LDS layouts.  Packed (uint2 pairs) costs one 64-bit LDS read per
// lookup, but a 64-bit read moves 256 bytes per wave and its addresses land on 16 bank pairs, so two
// phases is the floor and duplicate banks push it higher.  Split (x in dwords 0..127, y in 128..255)
// costs two 32-bit reads whose addresses each spread over all 32 banks.  Same values, same bytes, and a
// repack is not even needed -- the layout is chosen when the block builds its tables.
__device__ inline void build_sign_pair_table_split(uint32_t * sx, uint32_t * sy, int tid,
                                                   int nthreads) {
    for (int v7 = tid; v7 < 128; v7 += nthreads) {
        const int sb = v7 ^ ((__builtin_popcount(v7) & 1) << 7);
        uint32_t a = 0, b = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if ((sb >> k) & 1) a |= 1u << (8 * k);
            if ((sb >> (k + 4)) & 1) b |= 1u << (8 * k);
        }
        sx[v7] = a;
        sy[v7] = b;
    }
    __syncthreads();
}

// IQ3_S stores a full 8-bit sign byte per 8 values (no parity bit to recover), so its table is
// indexed by the byte itself -- 256 entries rather than 128.
__device__ inline void build_sign_pair_table_raw(uint2 * tab, int tid, int nthreads) {
    for (int sb = tid; sb < 256; sb += nthreads) {
        uint32_t a = 0, b = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if ((sb >> k) & 1) a |= 1u << (8 * k);
            if ((sb >> (k + 4)) & 1) b |= 1u << (8 * k);
        }
        tab[sb] = make_uint2(a, b);
    }
    __syncthreads();
}

__device__ inline int negate4(uint32_t g, uint32_t inc) {
    return (int)((g ^ (inc * 0xFFu)) + inc);
}

// Half-wave sum: 32 lanes per row, two rows per wave (R22).  Every xor mask is < 32, so both
// exchanges stay inside their own 32-lane group and the two row groups never talk to each
// other -- which is what makes a per-group row index legal.
__device__ inline float half_wave_sum(float v) {
#pragma unroll
    for (int off = (WAVE / 2) / 2; off > 0; off >>= 1) v += xor_bcast(v, off);
    return v;
}

// Integer flavour, for reductions whose payload is an index (the sampler).  Do not
// smuggle an int through xor_bcast: INT_MAX as a float is a NaN bit pattern and the
// result is not stable across compiles.
__device__ inline int xor_bcast_int(int v, int xormask) {
    const int lane = (int)(threadIdx.x & (WAVE - 1));
    return __builtin_amdgcn_ds_bpermute((lane ^ xormask) * 4, v);
}

// Same butterfly, max instead of sum: softmax needs a wave maximum, and using
// wave_sum for it (as the first version of the attention kernel did) silently
// adds the lanes' partial maxima together.  Same "all lanes live" requirement.
__device__ inline float wave_max(float v, int lane) {
#pragma unroll
    for (int off = WAVE / 2; off > 0; off >>= 1) v = fmaxf(v, xor_bcast(v, off));
    return v;
}


// ------------------------------------------------------- arithmetic ceilings
// Register-only, no memory traffic: what can this card actually issue?
//
// This matters for the batch >= 4 path, where the GEMV stops being weight-bound
// and starts being arithmetic-bound.  V_DOT4_I32_I8 is worth 4 MACs per lane per
// instruction; packed half2 FMA is worth 2.  If Vega20 issues V_DOT4 at a
// quarter rate it is worth 1 MAC/lane-cycle and *loses* to fp16, which changes
// the quantisation plan.  Eight independent accumulators per lane so the chain
// cannot be the limit.
template <int OPS>
__global__ void k_sdot_rate(int iters, int * sink) {
    int w = threadIdx.x + 1, a = threadIdx.x * 3 + 1;
    int acc[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[c] = 0;
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < OPS; ++j)
#pragma unroll
            for (int c = 0; c < 8; ++c)
                acc[c] = __builtin_amdgcn_sdot4(w, a, acc[c], false);
    }
    int t = 0;
#pragma unroll
    for (int c = 0; c < 8; ++c) t += acc[c];
    if (t == 0x7fffffff) *sink = t;
}

// NOTE: a packed-hfma2 probe lived here and was removed. With fixed operands, and
// even with thread-dependent ones, LLVM collapses the recurrence to a closed form
// and the measured "rate" is 46 000 TMAC/s, i.e. the arithmetic was deleted. The
// ISA figure for V_PK_FMA_F16 is 2 MACs/lane/cycle (half of V_DOT4), so int8 dot4
// is the better instruction on this card regardless; do not trust a loop-based
// fp16 probe here without checking the ISA for v_pk_fma_f16.

// --------------------------------------------------------------------- noop
// Launch floor. Every kernel in this engine costs this before doing work; at
// 48 layers x ~10 launches per token it is the difference between 6 and 3 ms
// per token, which is why the plan insists on a launch-light graph.
__global__ void k_noop() {}

// ------------------------------------------------------------------ stream read
__global__ void k_stream_read(const int4 * __restrict__ p, size_t n4, int * sink) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    int4 acc = make_int4(0, 0, 0, 0);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        int4 v = p[i];
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if (acc.x == 0x7fffffff) *sink = acc.y ^ acc.z ^ acc.w;   // never taken
}

// ------------------------------------------- one q8 GEMV tile, both arms
// DOT4 = true  : int8 x int8 with V_DOT4_I32_I8
// DOT4 = false : the same bytes converted to float and multiplied (isolates the
//                value of the dot instruction from the value of the shorter
//                weights, so the comparison is not confounded)
// Requires 1 <= ngrp <= WAVE (checked on the host).  Idle lanes contribute a
// zeroed activation, which is why no lane may exit the wave.
template <int BATCH, bool DOT4>
__global__ void k_gemv_q8(const q8_block_x4 * __restrict__ W,
                          const q8_block_x4 * __restrict__ A,
                          float * __restrict__ out, int M, int ngrp) {
    constexpr int ROWS = rows_for(BATCH);
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int stride = gridDim.x * nwave;
    const bool own = lane < ngrp;

    extern __shared__ int8_t s_a[];        // BATCH * ngrp * LDS_STRIDE

    // ---- stage the batch: 32 ints + 4 fp32 scales per (token, group)
    if (own) {
#pragma unroll
        for (int t = 0; t < BATCH; ++t) {
            const q8_block_x4 * g = &A[(size_t)t * ngrp + lane];
            int8_t * rec = s_a + (size_t)(t * ngrp + lane) * LDS_STRIDE;
            // global loads are 8-byte aligned (alignas(8) qs, 136-byte stride),
            // but the 148-byte LDS record is only 4-byte aligned, so the store
            // half is split into dwords
            const int2 * gp = reinterpret_cast<const int2 *>(&g->qs[0][0]);
            int * dp = reinterpret_cast<int *>(rec);
#pragma unroll
            for (int q = 0; q < GRP_INTS / 2; ++q) {
                const int2 v = gp[q];
                dp[2 * q] = v.x;
                dp[2 * q + 1] = v.y;
            }
            const __half2 d01 = *reinterpret_cast<const __half2 *>(&g->d[0]);
            const __half2 d23 = *reinterpret_cast<const __half2 *>(&g->d[2]);
            float * sp = reinterpret_cast<float *>(rec + 128);
            sp[0] = __low2float(d01); sp[1] = __high2float(d01);
            sp[2] = __low2float(d23); sp[3] = __high2float(d23);
        }
    }
    __syncthreads();

    for (int r0 = (blockIdx.x * nwave + wave) * ROWS; r0 < M; r0 += stride * ROWS) {
        float acc[ROWS][BATCH];
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int t = 0; t < BATCH; ++t) acc[r][t] = 0.f;

        // r0 is wave-uniform, so this block cannot split a wave.
        // Not unrolled on purpose: with ROWS unrolled LLVM keeps every row's
        // 8-int block tile live to overlap the loads, exceeds the 64-VGPR
        // budget and spills 488 B/thread -- 45+ spill stores per row.  Memory
        // parallelism comes from the 4 waves per block instead, for free.
        if (own) {
#pragma unroll 1
            for (int r = 0; r < ROWS; ++r) {
                const int row = r0 + r;
                if (row >= M) break;
                const q8_block_x4 * g = &W[(size_t)row * ngrp + lane];   // 136 B, HBM
                const int2 * gp = reinterpret_cast<const int2 *>(&g->qs[0][0]);
                float ws[4];
                {
                    const __half2 d01 = *reinterpret_cast<const __half2 *>(&g->d[0]);
                    const __half2 d23 = *reinterpret_cast<const __half2 *>(&g->d[2]);
                    ws[0] = __low2float(d01); ws[1] = __high2float(d01);
                    ws[2] = __low2float(d23); ws[3] = __high2float(d23);
                }
#pragma unroll
                for (int t = 0; t < BATCH; ++t) {
                    const int * ap = reinterpret_cast<const int *>(s_a + (size_t)(t * ngrp + lane) * LDS_STRIDE);
                    const float * asp = reinterpret_cast<const float *>(
                        reinterpret_cast<const int8_t *>(ap) + 128);
                    float part = 0.f;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int w8[8];
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int2 v = gp[k * 4 + q];
                            w8[2 * q] = v.x; w8[2 * q + 1] = v.y;
                        }
                        if constexpr (DOT4) {
                            int isum = 0;
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                                isum = __builtin_amdgcn_sdot4(w8[j], ap[k * 8 + j], isum, false);
                            part += ws[k] * asp[k] * (float)isum;
                        } else {
                            float sub = 0.f;
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const int av = ap[k * 8 + j];
#pragma unroll
                                for (int b = 0; b < 4; ++b) {
                                    const int8_t wq8 = (int8_t)(w8[j] >> (b * 8));
                                    const int8_t aq8 = (int8_t)(av >> (b * 8));
                                    sub += (float)wq8 * (float)aq8;
                                }
                            }
                            part += ws[k] * asp[k] * sub;
                        }
                    }
                    acc[r][t] += part;
                }
            }
        }

        // every lane of the wave reaches these shuffles
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int t = 0; t < BATCH; ++t) {
                float v = acc[r][t];
#pragma unroll
                for (int off = WAVE / 2; off > 0; off >>= 1)
                    v += __shfl_xor_sync(0xffffffffffffffffULL, v, off, WAVE);
                if (lane == 0 && r0 + r < M) out[(size_t)t * M + r0 + r] = v;
            }
        }
    }
}


// --------------------------------------------- SoA block-per-lane q8 GEMV
// The shipping shape of this kernel.  Lane -> one 32-value block, so a wave of
// 64 lanes reads 64 * 32 = 2 KB contiguous per instruction pair -- full lane
// utilisation regardless of how narrow ngrp is (the x4 tile only uses ngrp of
// 64 lanes, which is 8% at K=640).
//
// Layout required: qs[row][blk][32] int8, 32-byte aligned; d[row][blk] fp16
// (see pack_q8_soa_row).  Per block: two 16-byte weight loads, one 16-bit
// scale, eight V_DOT4.
//
// Slots: the wave covers SLOTS * WAVE blocks, i.e. SLOTS * 2048 values.  With
// SLOTS = 2 that is K <= 4096; both models are K <= 2560.
//
// Split-K: the same kernel serves a K-chunk of the row (base, nb) by writing a
// partial sum to `part[(split * BATCH + t) * M + row]` instead of the output.
// Small M cannot fill 240 wave slots with 4 rows per wave -- measured 25% of the
// stream at M=512 against 66% at M=6144 -- so for M <= 1024 the row is split
// across KSPLIT waves and combined by k_reduce_splitk afterwards.
//
// Larger batches re-read the activation from global (it is L1-hot at 2.6-21 KB)
// because holding 8 tokens x 2 blocks x 8 ints in registers spills -- and batch
// > 1 is dot-throughput bound anyway.
//
// ROWS (rows per wave) is the R37 knob applied here: the default stays 4 -- which is what every
// number in MEASUREMENTS.md up to R37 was taken with -- and `launch_gemv_soa_rows` exposes it so
// the shapes can be swept (R38).
template <int BATCH, bool DOT4, int KSPLIT, int ROWS = 4>
__global__ void k_gemv_q8s(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                           const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                           float * __restrict__ out, int M, int nblk, int nb) {
    constexpr int SLOTS = 2;
    constexpr bool IN_REGS = BATCH <= 2;
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    // grid is (row blocks) x KSPLIT: block b serves split b % KSPLIT over the
    // K-chunk [split*nb, split*nb+nb).  The row stride counts row blocks only --
    // using the whole grid would skip rows by a factor of KSPLIT.
    const int split = KSPLIT == 1 ? 0 : (blockIdx.x % KSPLIT);
    const int rb = KSPLIT == 1 ? blockIdx.x : (blockIdx.x / KSPLIT);
    const int base = split * nb;
    // The last split is short when KSPLIT does not divide nblk -- 320 blocks over 3 splits is
    // 107+107+106, and without this the third split reads block 320, i.e. the *next row's* first
    // block, so every row gets one block of its neighbour added (R34: err 2.7e-04 instead of
    // 4.4e-08, invisible to any check that only looks at the magnitude of the result).
    const int nb_here = (KSPLIT == 1) ? nb : (nb < nblk - base ? nb : nblk - base);
    const int stride = (KSPLIT == 1 ? gridDim.x : gridDim.x / KSPLIT) * nwave;

    int aq[BATCH][SLOTS][8];
    float asc[BATCH][SLOTS];
    if constexpr (IN_REGS) {
#pragma unroll
        for (int t = 0; t < BATCH; ++t)
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int rel = lane + s * WAVE;
                const bool ok = rel < nb_here;
                const int blk = base + rel;
                int4 a0 = make_int4(0, 0, 0, 0), a1 = a0;
                if (ok) {
                    const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * 32) + 2 * blk;
                    a0 = ap[0];
                    a1 = ap[1];
                }
                aq[t][s][0] = a0.x; aq[t][s][1] = a0.y; aq[t][s][2] = a0.z; aq[t][s][3] = a0.w;
                aq[t][s][4] = a1.x; aq[t][s][5] = a1.y; aq[t][s][6] = a1.z; aq[t][s][7] = a1.w;
                asc[t][s] = ok ? __half2float(Ad[(size_t)t * nblk + blk]) : 0.f;
            }
    }

    for (int r0 = (rb * nwave + wave) * ROWS; r0 < M; r0 += stride * ROWS) {
#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= M) break;                       // wave-uniform

            // One row at a time, and the token loop fully unrolled: `acc[t]` then
            // has compile-time indices and lives in VGPRs.  The previous shape
            // (acc[ROWS][BATCH] with a rolled token loop) could not be scalarised
            // -- measured .amdhsa_private_segment_fixed_size = 144 B at BATCH=8
            // and 0 at BATCH=1, which is exactly where the batch path lost 5x.
            float acc[BATCH];
#pragma unroll
            for (int t = 0; t < BATCH; ++t) acc[t] = 0.f;

            const int8_t * wrow = Wq + (size_t)row * nblk * 32;
            const __half * drow = Wd + (size_t)row * nblk;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int rel = lane + s * WAVE;
                if (rel >= nb_here) continue;          // predicated, not a wave exit
                const int blk = base + rel;
                const int4 * wp = reinterpret_cast<const int4 *>(wrow);
                const int4 w0 = wp[blk];
                const int4 w1 = wp[nblk + blk];
                const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const float ws = __half2float(drow[blk]);
#pragma unroll
                for (int t = 0; t < BATCH; ++t) {
                    int a[8];
                    float as;
                    if constexpr (IN_REGS) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) a[j] = aq[t][s][j];
                        as = asc[t][s];
                    } else {
                        const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * 32) + 2 * blk;
                        const int4 a0 = ap[0], a1 = ap[1];
                        a[0] = a0.x; a[1] = a0.y; a[2] = a0.z; a[3] = a0.w;
                        a[4] = a1.x; a[5] = a1.y; a[6] = a1.z; a[7] = a1.w;
                        as = __half2float(Ad[(size_t)t * nblk + blk]);
                    }
                    if constexpr (DOT4) {
                        acc[t] += ws * as * (float)dot8_ilp4(w, a);
                    } else {
                        float sub = 0.f;
#pragma unroll
                        for (int j = 0; j < 8; ++j)
#pragma unroll
                            for (int b = 0; b < 4; ++b)
                                sub += (float)(int8_t)(w[j] >> (b * 8)) * (float)(int8_t)(a[j] >> (b * 8));
                        acc[t] += ws * as * sub;
                    }
                }
            }

            // reduce and store while the row is still hot; every lane of the wave
            // reaches these shuffles
#pragma unroll
            for (int t = 0; t < BATCH; ++t) {
                float v = acc[t];
#pragma unroll
                for (int off = WAVE / 2; off > 0; off >>= 1)
                    v += __shfl_xor_sync(0xffffffffffffffffULL, v, off, WAVE);
                if (lane != 0) continue;
                if constexpr (KSPLIT == 1) out[(size_t)t * M + row] = v;
                else out[(size_t)(split * BATCH + t) * M + row] = v;
            }
        }
    }
}

// Sum the KSPLIT partials. One thread per output element; the traffic is
// BATCH * M * KSPLIT floats, i.e. nothing next to a 2.7 KB row.
template <int BATCH, int KSPLIT>
__global__ void k_reduce_splitk(const float * __restrict__ part, float * __restrict__ out, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;      // t * M + row
    if (i >= BATCH * M) return;
    const int t = i / M, row = i - t * M;
    float v = 0.f;
#pragma unroll
    for (int s = 0; s < KSPLIT; ++s) v += part[(size_t)(s * BATCH + t) * M + row];
    out[i] = v;
}

// ------------------------------------- SoA half-block-per-lane q8 GEMV (v2)
// k_gemv_q8s above has each lane read a whole 32-byte block: 16 bytes of a
// 32-byte stride per instruction, i.e. every cache line is touched by two
// consecutive instructions and only half used by each.  Measured consequence is
// exactly 50% of the stream ceiling (54% at 2304 rows, where occupancy is full).
//
// This variant gives each lane 16 of a block's 32 values, two lanes per block,
// so a wave instruction covers 64 x 16 = 1 KB fully contiguous and uses every
// byte of the 8 cache lines it touches.  The two half-sums are combined with one
// __shfl_xor_sync(1) per (row, token) -- safe for the same reason everything
// else here is: lanes never exit the wave, and a pair shares its block index, so
// the exchange is always between peers working on the same block.
//
// nblk <= SLOTS * WAVE/2 = 96, i.e. K <= 3072 (both models: 2560).
template <int BATCH, bool DOT4>
__global__ void k_gemv_q8s2(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                            const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                            float * __restrict__ out, int M, int nblk) {
    constexpr int ROWS = 4;
    constexpr int LPG = 2;                       // lanes per 32-value block
    constexpr int BPR = WAVE / LPG;              // blocks per wave pass: 32
    constexpr int SLOTS = 3;                     // nblk <= 96
    constexpr int HALF_INTS = 4;                 // 16 int8
    constexpr bool IN_REGS = BATCH <= 2;
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int stride = gridDim.x * nwave;
    const int blk0 = lane / LPG;
    const int half = lane % LPG;

    int aq[BATCH][SLOTS][HALF_INTS];
    float asc[BATCH][SLOTS];
    if constexpr (IN_REGS) {
#pragma unroll
        for (int t = 0; t < BATCH; ++t)
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int blk = blk0 + s * BPR;
                const bool ok = blk < nblk;
                int4 av = make_int4(0, 0, 0, 0);
                if (ok) {
                    const int4 * ap = reinterpret_cast<const int4 *>(
                        Aq + (size_t)t * nblk * 32 + (size_t)blk * 32 + half * 16);
                    av = *ap;
                }
                aq[t][s][0] = av.x; aq[t][s][1] = av.y; aq[t][s][2] = av.z; aq[t][s][3] = av.w;
                asc[t][s] = ok ? __half2float(Ad[(size_t)t * nblk + blk]) : 0.f;
            }
    }

    for (int r0 = (blockIdx.x * nwave + wave) * ROWS; r0 < M; r0 += stride * ROWS) {
        float acc[ROWS][BATCH];
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int t = 0; t < BATCH; ++t) acc[r][t] = 0.f;

#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= M) break;                       // wave-uniform
            const int8_t * wrow = Wq + (size_t)row * nblk * 32;
            const __half * drow = Wd + (size_t)row * nblk;
            float part[BATCH];
#pragma unroll
            for (int t = 0; t < BATCH; ++t) part[t] = 0.f;

#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int blk = blk0 + s * BPR;
                if (blk >= nblk) continue;             // predicated, not a wave exit
                const int4 w4 = *reinterpret_cast<const int4 *>(wrow + (size_t)blk * 32 + half * 16);
                const float ws = __half2float(drow[blk]);
                int w[HALF_INTS] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll 1
                for (int t = 0; t < BATCH; ++t) {
                    int a[HALF_INTS];
                    float as;
                    if constexpr (IN_REGS) {
#pragma unroll
                        for (int j = 0; j < HALF_INTS; ++j) a[j] = aq[t][s][j];
                        as = asc[t][s];
                    } else {
                        const int4 av = *reinterpret_cast<const int4 *>(
                            Aq + (size_t)t * nblk * 32 + (size_t)blk * 32 + half * 16);
                        a[0] = av.x; a[1] = av.y; a[2] = av.z; a[3] = av.w;
                        as = __half2float(Ad[(size_t)t * nblk + blk]);
                    }
                    if constexpr (DOT4) {
                        int isum = 0;
#pragma unroll
                        for (int j = 0; j < HALF_INTS; ++j)
                            isum = __builtin_amdgcn_sdot4(w[j], a[j], isum, false);
                        part[t] += ws * as * (float)isum;
                    } else {
                        float sub = 0.f;
#pragma unroll
                        for (int j = 0; j < HALF_INTS; ++j)
#pragma unroll
                            for (int b = 0; b < 4; ++b)
                                sub += (float)(int8_t)(w[j] >> (b * 8)) * (float)(int8_t)(a[j] >> (b * 8));
                        part[t] += ws * as * sub;
                    }
                }
            }

            // join the two halves of each block; the odd lane then drops its copy
#pragma unroll
            for (int t = 0; t < BATCH; ++t) {
                const float v = part[t] + __shfl_xor_sync(0xffffffffffffffffULL, part[t], 1, WAVE);
                acc[r][t] += (half == 0) ? v : 0.f;
            }
        }

#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int t = 0; t < BATCH; ++t) {
                float v = acc[r][t];
#pragma unroll
                for (int off = WAVE / 2; off > 0; off >>= 1)
                    v += __shfl_xor_sync(0xffffffffffffffffULL, v, off, WAVE);
                if (lane == 0 && r0 + r < M) out[(size_t)t * M + r0 + r] = v;
            }
        }
    }
}

// ----------------------------------------------------------------- fp16 gemv
// The plain-engine arm: 16-byte weight loads, fp16 arithmetic, 4 accumulators.
// One wave covers WAVE * 8 = 512 values per pass, so the vector index strides --
// with K up to 2560 a "lane < K/8" assumption silently drops 80% of the sum.
__global__ void k_gemv_f16(const __half * __restrict__ W, const __half * __restrict__ A,
                           float * __restrict__ out, int M, int K) {
    constexpr int ROWS = 4;
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int stride = gridDim.x * nwave;
    const int nvec = K / 8;                               // 16-byte pieces

    for (int r0 = (blockIdx.x * nwave + wave) * ROWS; r0 < M; r0 += stride * ROWS) {
        float acc[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;

#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= M) break;
            const uint4 * wrow = reinterpret_cast<const uint4 *>(W + (size_t)row * K);
            float s = 0.f;
            for (int v = lane; v < nvec; v += WAVE) {
                const uint4 wv = wrow[v];
                const uint4 av = reinterpret_cast<const uint4 *>(A)[v];
                const __half2 * wh = reinterpret_cast<const __half2 *>(&wv);
                const __half2 * ah = reinterpret_cast<const __half2 *>(&av);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fw = __half22float2(wh[j]);
                    float2 fa = __half22float2(ah[j]);
                    s += fw.x * fa.x + fw.y * fa.y;
                }
            }
            acc[r] += s;
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float v = acc[r];
#pragma unroll
            for (int off = WAVE / 2; off > 0; off >>= 1)
                v += __shfl_xor_sync(0xffffffffffffffffULL, v, off, WAVE);
            if (lane == 0 && r0 + r < M) out[r0 + r] = v;
        }
    }
}


// ------------------------------------------------- MoE union expert GEMV
// One launch for all of a layer's routed experts.
//
// Why: a single expert's gate|up is 3.5 MB, which is 4.3 us of streaming at the
// measured 819 GB/s ceiling, and it actually costs 10 us (348 GB/s) because a
// call that short never amortises launch plus memory-latency ramp.  Measured
// consequence -- split-K within one small GEMV made it worse on every shape, so
// the wasted time is fixed cost, not missing parallelism.  The way out is to
// spend one dispatch on ten experts (35 MB, 43 us) instead of ten dispatches on
// 3.5 MB.
//
// Layout, all SoA as in pack_q8_soa_row:
//   Wq/Wd    [ne][rows][nblk][32] int8 / [ne][rows][nblk] fp16 -- expert-stacked
//   Aq/Ad    [ntok][nblk][32] and [ntok][nblk]
//   assign   [nassign] int2: .x = expert, .y = token
//   out      [nassign][rows]   (combine/weighting is the caller's next step)
//
// Grid: x = row blocks, y = assignment.  Every dispatch is thus >= 240 blocks
// whenever there are enough experts, and the per-assignment activation (one
// token, SLOTS blocks per lane) stays in registers.
template <int SLOTS>
__global__ void k_gemv_moe_union(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                                 const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                                 float * __restrict__ out, const int2 * __restrict__ assign,
                                 int rows, int nblk) {
    constexpr int ROWS = 4;
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int stride = gridDim.x * nwave;
    const int a = blockIdx.y;                    // assignment (block-uniform)

    const int2 sel = assign[a];                  // .x = expert, .y = token
    const int8_t * wbase = Wq + (size_t)sel.x * rows * nblk * 32;
    const __half * dbase = Wd + (size_t)sel.x * rows * nblk;
    float * obase = out + (size_t)a * rows;

    // activation for this assignment's token, in registers
    int aq[SLOTS][8];
    float asc[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int blk = lane + s * WAVE;
        const bool ok = blk < nblk;
        int4 a0 = make_int4(0, 0, 0, 0), a1 = a0;
        if (ok) {
            const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)sel.y * nblk * 32) + 2 * blk;
            a0 = ap[0];
            a1 = ap[1];
        }
        aq[s][0] = a0.x; aq[s][1] = a0.y; aq[s][2] = a0.z; aq[s][3] = a0.w;
        aq[s][4] = a1.x; aq[s][5] = a1.y; aq[s][6] = a1.z; aq[s][7] = a1.w;
        asc[s] = ok ? __half2float(Ad[(size_t)sel.y * nblk + blk]) : 0.f;
    }

    for (int r0 = (blockIdx.x * nwave + wave) * ROWS; r0 < rows; r0 += stride * ROWS) {
        // one row at a time with a scalar accumulator: acc[ROWS] across a rolled
        // row loop goes to the private segment (see k_gemv_q8s_batch)
#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= rows) break;                  // wave-uniform
            float acc = 0.f;
            const int8_t * wrow = wbase + (size_t)row * nblk * 32;
            const __half * drow = dbase + (size_t)row * nblk;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int blk = lane + s * WAVE;
                if (blk >= nblk) continue;           // predicated, not a wave exit
                const int4 * wp = reinterpret_cast<const int4 *>(wrow) + 2 * blk;
                const int4 w0 = wp[0];
                const int4 w1 = wp[1];
                const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                acc += __half2float(drow[blk]) * asc[s] * (float)dot8_ilp4(w, aq[s]);
            }
            // wave_sum, not __shfl_xor_sync: 3 instructions per step instead of
            // ~16, and every lane is still live here (the only break is
            // wave-uniform on `row`).  This is the MoE hot path (MEASUREMENTS R5).
            const float v = wave_sum(acc, lane);
            if (lane == 0) obase[row] = v;
        }
    }
}

// Combine the per-assignment rows into each token's output:
//   out[t*rows + i] = sum over assignments a with assign[a].y == t of
//                     weight[a] * part[a*rows + i]
// One thread per (token, row); the ring-1 pass over top-k experts is a few tens
// of KB, i.e. one small dispatch that the fused kernel below makes unnecessary
// for the down-projection.
__global__ void k_moe_combine(const float * __restrict__ part, const float * __restrict__ weight,
                              const int2 * __restrict__ assign,
                              float * __restrict__ out, int nassign, int rows, int ntok) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;      // row
    const int t = blockIdx.y;
    if (i >= rows || t >= ntok) return;
    float v = 0.f;
    for (int a = 0; a < nassign; ++a)
        if (assign[a].y == t) v += weight[a] * part[(size_t)a * rows + i];
    out[(size_t)t * rows + i] = v;
}


// R130: the assignment table for every resident/chunk path is rank-major within each token -- token t
// owns assignments a = t*ktop .. (t+1)*ktop-1, so the old combine's scan over all nassign per output
// thread was O(A) per token and became O(chunk) per token at large chunks.  The sum order is identical:
// r = 0..ktop-1 ascending.
template <int KTOP_CT>
__global__ void k_moe_combine_rank(const float * __restrict__ part, const float * __restrict__ weight,
                                   float * __restrict__ out, int rows, int ntok) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const int t = blockIdx.y;
    const int base = t * KTOP_CT;
    float acc = 0.f;
#pragma unroll
    for (int r = 0; r < KTOP_CT; ++r)
        acc += weight[base + r] * part[(size_t)(base + r) * rows + i];
    out[(size_t)t * rows + i] = acc;
}

// ------------------------------------- fused expert down-projection + combine
// The MoE down-projection is the one op whose "ring-1" reduction can be folded
// in: every routed expert contributes to the SAME output rows, weighted by the
// router probability, so there is no reason to write nassign row blocks to
// scratch and then dispatch a second pass over them (measured 3.7-10.1 us, 6-9%
// of the expert GEMV, MEASUREMENTS.md R2).
//
// MEASURED AND REJECTED: accumulating through atomics costs 21-30% more at
// batch 4 and buys nothing at batch 1 (MEASUREMENTS.md R2).  Kept as the
// counter-example to k_moe_ring1_add, which folds the same sum into the consumer
// for free.  Do not use this on the hot path.
//
// Each block still owns one (expert, token) assignment and accumulates into the
// per-token output with atomicAdd, so `out` must arrive zeroed -- launch_gemv_moe_down_fused
// zeroes it with an async memset, which is a copy-engine op rather than a
// dispatch.  Contention is nassign deep per address and spread over the whole
// block grid, so it costs one atomic per output row per assignment instead of a
// scratch store plus a scratch read plus a dispatch.
template <int SLOTS>
__global__ void k_gemv_moe_down_fused(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                                      const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                                      float * __restrict__ out, const int2 * __restrict__ assign,
                                      const float * __restrict__ weight,
                                      int rows, int nblk) {
    constexpr int ROWS = 4;
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int stride = gridDim.x * nwave;
    const int a = blockIdx.y;

    const int2 sel = assign[a];
    const int8_t * wbase = Wq + (size_t)sel.x * rows * nblk * 32;
    const __half * dbase = Wd + (size_t)sel.x * rows * nblk;
    const float wgt = weight[a];
    // per-token accumulator: every token has its own `rows` of output, so only
    // the top-k experts of one token contend on an address.  Summing all tokens
    // into one block measured 31-40% slower purely from contention.
    float * obase = out + (size_t)sel.y * rows;

    int aq[SLOTS][8];
    float asc[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int blk = lane + s * WAVE;
        const bool ok = blk < nblk;
        int4 a0 = make_int4(0, 0, 0, 0), a1 = a0;
        if (ok) {
            const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)sel.y * nblk * 32) + 2 * blk;
            a0 = ap[0];
            a1 = ap[1];
        }
        aq[s][0] = a0.x; aq[s][1] = a0.y; aq[s][2] = a0.z; aq[s][3] = a0.w;
        aq[s][4] = a1.x; aq[s][5] = a1.y; aq[s][6] = a1.z; aq[s][7] = a1.w;
        asc[s] = ok ? __half2float(Ad[(size_t)sel.y * nblk + blk]) : 0.f;
    }

    for (int r0 = (blockIdx.x * nwave + wave) * ROWS; r0 < rows; r0 += stride * ROWS) {
        // one row at a time with a scalar accumulator: acc[ROWS] across a rolled
        // row loop goes to the private segment (see k_gemv_q8s_batch)
#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= rows) break;                  // wave-uniform
            float acc = 0.f;
            const int8_t * wrow = wbase + (size_t)row * nblk * 32;
            const __half * drow = dbase + (size_t)row * nblk;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int blk = lane + s * WAVE;
                if (blk >= nblk) continue;           // predicated, not a wave exit
                const int4 * wp = reinterpret_cast<const int4 *>(wrow) + 2 * blk;
                const int4 w0 = wp[0];
                const int4 w1 = wp[1];
                const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                acc += __half2float(drow[blk]) * asc[s] * (float)dot8_ilp4(w, aq[s]);
            }
            const float v = wave_sum(acc, lane);
            if (lane == 0) atomicAdd(obase + row, wgt * v);
        }
    }
}


// ---------------------------------------- ring-1 sum folded into the consumer
// The third option, and the one that wins: do not accumulate (atomics measured
// 3-75% SLOWER than two passes, see MEASUREMENTS.md R2), and do not spend a
// dispatch on the sum either -- fold it into a kernel that has to touch those
// rows anyway.  The MoE down-projection's output rows are exactly what the
// residual add / next RMSNorm reads, so the ring-1 sum costs 0 dispatches and
// 0 extra traffic: nassign * rows * 4 B, i.e. 410 KB per token at top-10.
__global__ void k_moe_ring1_add(const float * __restrict__ part, const float * __restrict__ weight,
                                const int2 * __restrict__ assign,
                                const float * __restrict__ residual,
                                float * __restrict__ out, int nassign, int rows, int ntok) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;      // row
    const int t = blockIdx.y;
    if (i >= rows || t >= ntok) return;
    float v = residual[(size_t)t * rows + i];
    for (int a = 0; a < nassign; ++a)
        if (assign[a].y == t) v += weight[a] * part[(size_t)a * rows + i];
    out[(size_t)t * rows + i] = v;
}


// ------------------------------------- batch-tiled q8 GEMV (activation in LDS)
// The batch >= 4 path, and the shape that finally works.
//
// Why the versions above fail here: with BATCH tokens in flight, the natural
// kernel needs BATCH x (8 activation ints + accumulator) live at once.
//   * acc[ROWS][BATCH] with a rolled token loop -> the array cannot be
//     scalarised, so it lands in the private segment (measured priv=144 B at
//     BATCH=8 vs 0 at BATCH=1);
//   * fully unrolling the token loop instead -> 70 spills, priv=220 B.
// Either way the accumulator lives in L1 and the batch path runs at 3% of the
// measured V_DOT4 ceiling (R3).
//
// The fix is to stop keeping the batch in registers: stage all tokens'
// activations (and scales) in LDS once per block, then loop
//     row -> token -> slot
// with ONE scalar accumulator per (row, token) and both slots' weight fragments
// (16 ints) held across the token loop.  Registers ~40 regardless of BATCH; the
// extra cost is 2 LDS reads per (row, token, slot), i.e. 32 LDS instructions per
// row at batch 8 against 128 V_DOT4.
//
// LDS layout: int8 payload as [(t*nblk + blk) * 32] (16-byte aligned), fp32
// scales as a separate array after it, so the scale reads are 4-byte strided and
// conflict-free while the payload reads take a 4-way conflict on a 32-byte
// stride -- cheaper than any register scheme that spills.
template <int BATCH>
__global__ void k_gemv_q8s_batch(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                                 const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                                 float * __restrict__ out, int M, int nblk) {
    constexpr int ROWS = 4;
    constexpr int SLOTS = 2;
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int stride = gridDim.x * nwave;

    extern __shared__ int8_t smem[];
    int8_t * s_a = smem;                                        // BATCH*nblk*32
    float * s_d = reinterpret_cast<float *>(smem + (size_t)BATCH * nblk * 32);

    // Per-lane block offsets, computed once.  Everything below indexes with
    // 32-bit offsets off running 64-bit pointers: profiling this kernel showed
    // SQ_INSTS_SALU = 2.48M against SQ_INSTS_VALU = 2.96M, i.e. half the issue
    // slots were scalar 64-bit address math (multiply per row, per token, per
    // slot) instead of V_DOT4.
    int off[SLOTS];
    int dn[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int blk = lane + s * WAVE;
        off[s] = blk * 32;                                       // byte offset in a row
        dn[s] = blk;                                             // scale index in a row
    }

    // ---- stage the batch once per block
    {
        const int8_t * aq = Aq;
        const __half * ad = Ad;
        int8_t * sa = s_a;
        float * sd = s_d;
#pragma unroll
        for (int t = 0; t < BATCH; ++t) {
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                if (dn[s] >= nblk) continue;
                const int4 * ap = reinterpret_cast<const int4 *>(aq + off[s]);
                int4 * dp = reinterpret_cast<int4 *>(sa + off[s]);
                dp[0] = ap[0];
                dp[1] = ap[1];
                sd[dn[s]] = __half2float(ad[dn[s]]);
            }
            aq += nblk * 32;
            ad += nblk;
            sa += nblk * 32;
            sd += nblk;
        }
    }
    __syncthreads();

    const int row_step = nblk * 32;
    for (int r0 = (blockIdx.x * nwave + wave) * ROWS; r0 < M; r0 += stride * ROWS) {
        const int8_t * wq = Wq + (size_t)r0 * row_step;
        const __half * wd = Wd + (size_t)r0 * nblk;
#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= M) break;                       // wave-uniform
            if (r) { wq += row_step; wd += nblk; }

            int w[SLOTS][8];
            float ws[SLOTS];
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                int4 w0 = make_int4(0, 0, 0, 0), w1 = w0;
                float sc = 0.f;
                if (dn[s] < nblk) {
                    const int4 * wp = reinterpret_cast<const int4 *>(wq + off[s]);
                    w0 = wp[0];
                    w1 = wp[1];
                    sc = __half2float(wd[dn[s]]);
                }
                w[s][0] = w0.x; w[s][1] = w0.y; w[s][2] = w0.z; w[s][3] = w0.w;
                w[s][4] = w1.x; w[s][5] = w1.y; w[s][6] = w1.z; w[s][7] = w1.w;
                ws[s] = sc;
            }

            const int8_t * sa = s_a;
            const float * sd = s_d;
            float * o = out + row;
// two tokens in flight: each token's 6-step shuffle reduction is independent,
            // so pairing them hides that latency.  Four measured worse (registers).
#pragma unroll 2
            for (int t = 0; t < BATCH; ++t) {
                float acc = 0.f;
#pragma unroll
                for (int s = 0; s < SLOTS; ++s) {
                    if (dn[s] >= nblk) continue;       // predicated, not a wave exit
                    const int4 * ap = reinterpret_cast<const int4 *>(sa + off[s]);
                    const int4 a0 = ap[0], a1 = ap[1];
                    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    acc += ws[s] * sd[dn[s]] * (float)dot8_ilp4(w[s], a);
                }
                const float v = wave_sum(acc, lane);
                if (lane == 0) *o = v;
                sa += nblk * 32;
                sd += nblk;
                o += M;
            }
        }
    }
}

// ---- v4: one lane per row, no cross-lane reduction
//
// Everything above decomposes K across the wave, so every (row, token) output
// needs a 64-lane sum.  That sum is the reason the batch path sat at ~4% of the
// V_DOT4 ceiling: 16 V_DOT4 for a 2560-deep row against a 6-step butterfly (and,
// before wave_sum, ~96 instructions of exec-mask bookkeeping per reduction).
//
// The other decomposition is the classic one: a lane owns a whole row and walks
// K itself, so the accumulator never leaves the lane and there is no reduction
// at all.  The price used to be memory layout -- 64 lanes then read 64 rows at
// the same k, i.e. 64 sectors 2560 B apart instead of 2 KB contiguous.  Each
// sector is still consumed entirely, so this is a question for the profiler, not
// for theory: measured below, and it wins.
//
// Two things it needs to work here:
//   * the activation block is shared by all 64 lanes, so the LDS read is a
//     broadcast (one address for the wave, no bank conflicts), and the staged
//     slice is tiny: BATCH * nb * 32 bytes rather than the whole row;
//   * rows per wave = 64, so the grid has to split K to fill 60 CUs.  KSPLIT
//     partials go to a scratch buffer and k_reduce_splitk sums them (one extra
//     launch of ~2 us, only for shapes where it pays).
template <int BATCH, int KSPLIT>
__global__ void k_gemv_row_lane(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                                const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                                float * __restrict__ out, int M, int nblk) {
    extern __shared__ int8_t smem[];
    int8_t * s_a = smem;                                    // BATCH*nb*32
    float * s_d = reinterpret_cast<float *>(smem + (size_t)BATCH * (nblk / KSPLIT) * 32);

    const int tid = threadIdx.x;
    const int lane = tid % WAVE;
    const int wave = tid / WAVE;
    const int nwave = blockDim.x / WAVE;

    const int gw = blockIdx.x * nwave + wave;                // (row tile, slice)
    const int rowtile = gw / KSPLIT;
    const int slice = gw - rowtile * KSPLIT;

    const int nb = nblk / KSPLIT;                            // blocks this slice
    const int blk0 = slice * nb;
    const size_t row_step = (size_t)nblk * 32;

    // ---- stage this slice's activations, once per block
    for (int i = tid; i < BATCH * nb; i += blockDim.x) {
        const int t = i / nb, b = i - t * nb;
        const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * row_step + (size_t)(blk0 + b) * 32);
        int4 * dp = reinterpret_cast<int4 *>(s_a + (size_t)i * 32);
        dp[0] = ap[0];
        dp[1] = ap[1];
        s_d[i] = __half2float(Ad[(size_t)t * nblk + blk0 + b]);
    }
    __syncthreads();

    const int row = rowtile * WAVE + lane;
    if (row >= M) return;                    // no barrier or shuffle after this

    const int8_t * wq = Wq + (size_t)row * row_step;
    const __half * wd = Wd + (size_t)row * nblk;

    float acc[BATCH];
#pragma unroll
    for (int t = 0; t < BATCH; ++t) acc[t] = 0.f;

#pragma unroll 2
    for (int b = 0; b < nb; ++b) {
        const int4 * wp = reinterpret_cast<const int4 *>(wq + (size_t)(blk0 + b) * 32);
        const int4 w0 = wp[0], w1 = wp[1];
        const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        const float ws = __half2float(wd[blk0 + b]);
#pragma unroll
        for (int t = 0; t < BATCH; ++t) {
            const int4 * ap = reinterpret_cast<const int4 *>(s_a + (size_t)(t * nb + b) * 32);
            const int4 a0 = ap[0], a1 = ap[1];
            const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            acc[t] += ws * s_d[t * nb + b] * (float)dot8_ilp4(w, a);
        }
    }

    if (KSPLIT == 1) {
        float * o = out + row;
#pragma unroll
        for (int t = 0; t < BATCH; ++t) o[(size_t)t * M] = acc[t];
    } else {
        // scratch layout matches k_reduce_splitk: part[(slice * BATCH + t) * M + row]
#pragma unroll
        for (int t = 0; t < BATCH; ++t) out[(size_t)(slice * BATCH + t) * M + row] = acc[t];
    }
}

// ---- v5: v3 without the LDS staging
//
// The staged activation is 23 KB per block (batch 8, nblk 80) and it is copied
// once per *block*, not once per row group.  At 1280 rows that is 120 blocks x
// 23 KB = 2.8 MB of copies for 3.3 MB of weights -- 45% of the launch is the
// same 20 KB of activations being staged over and over.  At 6144 rows the copies
// amortise (12.8 row groups per block) and the profiler run above is the reason
// the block cap that wins at 1280 rows loses at 6144: more blocks, more copies.
//
// So drop the staging.  A lane reads its own K-block of a token's activation,
// which is 64 consecutive 32-byte blocks of one row -- one coalesced 2 KB read
// per (token, slot), the same 2 KB for every row group, so L1/L2 serve it after
// the first row group.  No barrier, no LDS, no staging pass: the kernel is the
// same loop with `aq` where `s_a` was.
//
// Cost: 10 MB of L2 traffic per launch instead of 2.8 MB of L2 copies plus 10 MB
// of LDS reads.  Which is cheaper is a measurement (see MEASUREMENTS.md).
template <int BATCH>
__global__ void __launch_bounds__(256, 2)
k_gemv_q8s_batch_v5(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                    const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                    float * __restrict__ out, int M, int nblk) {
    constexpr int ROWS = 4;
    constexpr int SLOTS = 2;
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int stride = gridDim.x * nwave;

    int off[SLOTS], dn[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int blk = lane + s * WAVE;
        off[s] = blk * 32;
        dn[s] = blk;
    }

    // loop-invariant: this lane's activation scales, one per (slot, token)
    float asc[SLOTS][BATCH];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s)
#pragma unroll
        for (int t = 0; t < BATCH; ++t)
            asc[s][t] = (dn[s] < nblk) ? __half2float(Ad[(size_t)t * nblk + dn[s]]) : 0.f;

    const size_t row_step = (size_t)nblk * 32;
    for (int r0 = (blockIdx.x * nwave + wave) * ROWS; r0 < M; r0 += stride * ROWS) {
        const int8_t * wq = Wq + (size_t)r0 * row_step;
        const __half * wd = Wd + (size_t)r0 * nblk;
#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= M) break;                       // wave-uniform
            if (r) { wq += row_step; wd += nblk; }

            int w[SLOTS][8];
            float ws[SLOTS];
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                int4 w0 = make_int4(0, 0, 0, 0), w1 = w0;
                float sc = 0.f;
                if (dn[s] < nblk) {
                    const int4 * wp = reinterpret_cast<const int4 *>(wq + off[s]);
                    w0 = wp[0];
                    w1 = wp[1];
                    sc = __half2float(wd[dn[s]]);
                }
                w[s][0] = w0.x; w[s][1] = w0.y; w[s][2] = w0.z; w[s][3] = w0.w;
                w[s][4] = w1.x; w[s][5] = w1.y; w[s][6] = w1.z; w[s][7] = w1.w;
                ws[s] = sc;
            }

            const int8_t * aq = Aq;
            float acc[BATCH];
#pragma unroll
            for (int t = 0; t < BATCH; ++t) {
                float a_ = 0.f;
#pragma unroll
                for (int s = 0; s < SLOTS; ++s) {
                    if (dn[s] >= nblk) continue;
                    const int4 * ap = reinterpret_cast<const int4 *>(aq + off[s]);
                    const int4 a0 = ap[0], a1 = ap[1];
                    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    a_ += ws[s] * asc[s][t] * (float)dot8_ilp4(w[s], a);
                }
                acc[t] = a_;
                aq += nblk * 32;
            }

#pragma unroll
            for (int off_ = WAVE / 2; off_ > 0; off_ >>= 1) {
                float r_[BATCH];
#pragma unroll
                for (int t = 0; t < BATCH; ++t) r_[t] = xor_bcast(acc[t], off_);
#pragma unroll
                for (int t = 0; t < BATCH; ++t) acc[t] += r_[t];
            }
            if (lane == 0) {
                float * o = out + row;
#pragma unroll
                for (int t = 0; t < BATCH; ++t) { *o = acc[t]; o += M; }
            }
        }
    }
}

// ------------------------------------------------------------ launcher helpers
//
// v2: the per-block LDS holds only the int8 payload.  The activation scales are
// loop-invariant for a whole block (a lane multiplies the same BATCH x SLOTS
// scales into every row it touches), so they live in registers instead of being
// re-read from LDS on every (row, token, slot): that was 64 scalar LDS reads per
// row group, ~15% of the kernel's LDS issue slots and 100% of the fp32 array in
// the staging buffer.
//
// The point is occupancy, not instruction count.  23 KB per block kept 2 blocks
// per CU resident; 20 KB (batch 8, nblk 80) allows 3, which is the experiment
// R4 asked for -- it is only worth it if the profiler shows the kernel is
// latency bound rather than issue bound, so measure, do not assume.
template <int BATCH>
__global__ void k_gemv_q8s_batch_v2(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                                    const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                                    float * __restrict__ out, int M, int nblk) {
    constexpr int ROWS = 4;
    constexpr int SLOTS = 2;
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int stride = gridDim.x * nwave;

    extern __shared__ int8_t smem[];
    int8_t * s_a = smem;                                        // BATCH*nblk*32

    int off[SLOTS];
    int dn[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int blk = lane + s * WAVE;
        off[s] = blk * 32;
        dn[s] = blk;
    }

    // loop-invariant: this lane's activation scales, one per (slot, token)
    float asc[SLOTS][BATCH];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s)
#pragma unroll
        for (int t = 0; t < BATCH; ++t)
            asc[s][t] = (dn[s] < nblk) ? __half2float(Ad[(size_t)t * nblk + dn[s]]) : 0.f;

    {
        const int8_t * aq = Aq;
        int8_t * sa = s_a;
#pragma unroll
        for (int t = 0; t < BATCH; ++t) {
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                if (dn[s] >= nblk) continue;
                const int4 * ap = reinterpret_cast<const int4 *>(aq + off[s]);
                int4 * dp = reinterpret_cast<int4 *>(sa + off[s]);
                dp[0] = ap[0];
                dp[1] = ap[1];
            }
            aq += nblk * 32;
            sa += nblk * 32;
        }
    }
    __syncthreads();

    const int row_step = nblk * 32;
    for (int r0 = (blockIdx.x * nwave + wave) * ROWS; r0 < M; r0 += stride * ROWS) {
        const int8_t * wq = Wq + (size_t)r0 * row_step;
        const __half * wd = Wd + (size_t)r0 * nblk;
#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= M) break;                       // wave-uniform
            if (r) { wq += row_step; wd += nblk; }

            int w[SLOTS][8];
            float ws[SLOTS];
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                int4 w0 = make_int4(0, 0, 0, 0), w1 = w0;
                float sc = 0.f;
                if (dn[s] < nblk) {
                    const int4 * wp = reinterpret_cast<const int4 *>(wq + off[s]);
                    w0 = wp[0];
                    w1 = wp[1];
                    sc = __half2float(wd[dn[s]]);
                }
                w[s][0] = w0.x; w[s][1] = w0.y; w[s][2] = w0.z; w[s][3] = w0.w;
                w[s][4] = w1.x; w[s][5] = w1.y; w[s][6] = w1.z; w[s][7] = w1.w;
                ws[s] = sc;
            }

            const int8_t * sa = s_a;
            float * o = out + row;
#pragma unroll 2
            for (int t = 0; t < BATCH; ++t) {
                float acc = 0.f;
#pragma unroll
                for (int s = 0; s < SLOTS; ++s) {
                    if (dn[s] >= nblk) continue;       // predicated, not a wave exit
                    const int4 * ap = reinterpret_cast<const int4 *>(sa + off[s]);
                    const int4 a0 = ap[0], a1 = ap[1];
                    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    acc += ws[s] * asc[s][t] * (float)dot8_ilp4(w[s], a);
                }
                const float v = wave_sum(acc, lane);
                if (lane == 0) *o = v;
                sa += nblk * 32;
                o += M;
            }
        }
    }
}

// v3: the v0 kernel with the whole batch's reductions grouped.
//
// After the mask bookkeeping was removed (wave_sum), the reduction turned into
// 6 x (ds_bpermute, s_waitcnt, v_add) per (row, token): three instructions per
// step, but the s_waitcnt makes the chain *serial*, so 32 reductions per row
// group each exposed ~6 x LDS latency.  Nothing overlapped.  Reducing the BATCH
// accumulators together turns 8 chains of 6 into 6 rounds of 8, so one wait
// covers eight exchanges: same instructions, 8x less latency exposed.
//
// That needs BATCH accumulators live across the reduction, which the 64-VGPR
// budget at four blocks per CU does not have.  __launch_bounds__(..., 2) tells
// the compiler it only has to fit two blocks per CU, i.e. 128 VGPRs, so it can
// hold them instead of spilling (priv != 0 means it lost that bet -- check with
// --save-temps as usual).
template <int BATCH, int ROWS = 4>
__global__ void __launch_bounds__(256, 2)
k_gemv_q8s_batch_v3(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                    const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                    float * __restrict__ out, int M, int nblk) {
    constexpr int SLOTS = 2;
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int stride = gridDim.x * nwave;

    extern __shared__ int8_t smem[];
    int8_t * s_a = smem;                                        // BATCH*nblk*32
    float * s_d = reinterpret_cast<float *>(smem + (size_t)BATCH * nblk * 32);

    int off[SLOTS];
    int dn[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int blk = lane + s * WAVE;
        off[s] = blk * 32;
        dn[s] = blk;
    }

    {
        const int8_t * aq = Aq;
        const __half * ad = Ad;
        int8_t * sa = s_a;
        float * sd = s_d;
#pragma unroll
        for (int t = 0; t < BATCH; ++t) {
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                if (dn[s] >= nblk) continue;
                const int4 * ap = reinterpret_cast<const int4 *>(aq + off[s]);
                int4 * dp = reinterpret_cast<int4 *>(sa + off[s]);
                dp[0] = ap[0];
                dp[1] = ap[1];
                sd[dn[s]] = __half2float(ad[dn[s]]);
            }
            aq += nblk * 32;
            ad += nblk;
            sa += nblk * 32;
            sd += nblk;
        }
    }
    __syncthreads();

    const int row_step = nblk * 32;
    for (int r0 = (blockIdx.x * nwave + wave) * ROWS; r0 < M; r0 += stride * ROWS) {
        const int8_t * wq = Wq + (size_t)r0 * row_step;
        const __half * wd = Wd + (size_t)r0 * nblk;
#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= M) break;                       // wave-uniform
            if (r) { wq += row_step; wd += nblk; }

            int w[SLOTS][8];
            float ws[SLOTS];
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                int4 w0 = make_int4(0, 0, 0, 0), w1 = w0;
                float sc = 0.f;
                if (dn[s] < nblk) {
                    const int4 * wp = reinterpret_cast<const int4 *>(wq + off[s]);
                    w0 = wp[0];
                    w1 = wp[1];
                    sc = __half2float(wd[dn[s]]);
                }
                w[s][0] = w0.x; w[s][1] = w0.y; w[s][2] = w0.z; w[s][3] = w0.w;
                w[s][4] = w1.x; w[s][5] = w1.y; w[s][6] = w1.z; w[s][7] = w1.w;
                ws[s] = sc;
            }

            const int8_t * sa = s_a;
            const float * sd = s_d;
            float acc[BATCH];
#pragma unroll
            for (int t = 0; t < BATCH; ++t) {
                float a_ = 0.f;
#pragma unroll
                for (int s = 0; s < SLOTS; ++s) {
                    if (dn[s] >= nblk) continue;
                    const int4 * ap = reinterpret_cast<const int4 *>(sa + off[s]);
                    const int4 a0 = ap[0], a1 = ap[1];
                    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    a_ += ws[s] * sd[dn[s]] * (float)dot8_ilp4(w[s], a);
                }
                acc[t] = a_;
                sa += nblk * 32;
                sd += nblk;
            }

            // one round of BATCH exchanges per butterfly step, one wait per round
#pragma unroll
            for (int off_ = WAVE / 2; off_ > 0; off_ >>= 1) {
                float r_[BATCH];
#pragma unroll
                for (int t = 0; t < BATCH; ++t) r_[t] = xor_bcast(acc[t], off_);
#pragma unroll
                for (int t = 0; t < BATCH; ++t) acc[t] += r_[t];
            }
            if (lane == 0) {
                float * o = out + row;
#pragma unroll
                for (int t = 0; t < BATCH; ++t) { *o = acc[t]; o += M; }
            }
        }
    }
}

// ---- v6: v3 with the tail blocks packed instead of half-waved (R6)
//
// v3 maps one lane to one K-block, so a row of nblk blocks needs
// ceil(nblk/64) slots of 64 lanes and the last slot is idle whenever nblk is
// not a multiple of 64.  K=2560 is 80 blocks, so 2 slots of 8 V_DOT4 = 16 dots
// per (row, token) of which 48 of 128 lanes do nothing: 37.5% of the dot
// instructions compute zero.  K=2304 (72 blocks) wastes 56% of the second slot.
//
// The fix keeps the lane-per-block mapping (R5: it is worth ~12x of memory
// throughput, do not touch it) and only repacks the *tail*: FULL slots stay
// lane-per-block, then the remaining rem = nblk - 64*FULL blocks are spread over
// the wave at TAILC ints (16 int8) per lane, i.e. 8/TAILC lanes per block.  Every
// lane still contributes to the same 64-lane wave sum, so the reduction does not
// change at all -- a tail lane's partial sum lands in the same accumulator and
// the existing 6-step butterfly sums it.
//
//   nblk 80 (K 2560): 1 full slot + 16 blocks x 4 lanes x 2 ints = 10 dots (was 16)
//   nblk 72 (K 2304): 1 full slot +  8 blocks x 8 lanes x 1 int  =  9 dots (was 16)
//   nblk 20 (K  640): 0 full     + 20 blocks x 2 lanes x 4 ints =  4 dots (was  8)
//   nblk 16 (K  512): 0 full     + 16 blocks x 4 lanes x 2 ints =  2 dots (was  8)
//   nblk 64/128:      rem = 0, identical to v3.
//   nblk 36/40 (K 1152/1280): rem is too big to pack (36*2 > 64), so TAILC 0 and
//     the last slot is guarded -- also faster than v3, which always paid two
//     slots for a row that fits in one.
//
// The guard is the usual one: a lane with no tail block loads nothing and adds
// zero; nothing exits the wave before the reduction (see the hang note).
constexpr int tail_chunk(int nblk) {          // ints per lane for the tail
    const int rem = nblk % WAVE;
    if (rem == 0) return 0;                   // no tail: v3 exactly
    for (int c = 1; c < 8; c <<= 1)           // 8/c lanes per block
        if (rem * (8 / c) <= WAVE) return c;
    return 0;                                 // no gain: one lane per block
}

// tail dot: N independent V_DOT4 on two chains, N a compile-time constant
// (2 for K=2560, 1 for K=2304, 4 for K=640).
template <int N>
__device__ inline int dot_tail(const int (&w)[N], const int (&a)[N]) {
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int i = 0; i < N; i += 2) {
        s0 = __builtin_amdgcn_sdot4(w[i], a[i], s0, false);
        if (i + 1 < N) s1 = __builtin_amdgcn_sdot4(w[i + 1], a[i + 1], s1, false);
    }
    return s0 + s1;
}

// Load N ints (N = 1, 2 or 4) from a 4/8/16-byte-aligned pointer as one wide
// access: one LDG per lane instead of N, which matters because this is the
// per-row weight prologue.
template <int N>
__device__ inline void load_ints(const int * p, int (&v)[N]) {
    if (N == 4) {
        const int4 x = *reinterpret_cast<const int4 *>(p);
        v[0] = x.x; v[1] = x.y; v[2] = x.z; v[3] = x.w;
    } else if (N == 2) {
        const int2 x = *reinterpret_cast<const int2 *>(p);
        v[0] = x.x; v[1] = x.y;
    } else {
        v[0] = *p;
    }
}

template <int N>
__device__ inline void store_ints(int * p, const int (&v)[N]) {
    if (N == 4) *reinterpret_cast<int4 *>(p) = make_int4(v[0], v[1], v[2], v[3]);
    else if (N == 2) *reinterpret_cast<int2 *>(p) = make_int2(v[0], v[1]);
    else *p = v[0];
}

// TAILC 0 means "no packed tail": FULL slots of 64 lanes with the last one
// guarded, which is bit-for-bit the v3 decomposition.
template <int BATCH, int FULL, int TAILC, int ROWS = 4>
__global__ void __launch_bounds__(256, 2)
k_gemv_q8s_batch_v6(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                    const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                    float * __restrict__ out, int M, int nblk) {
    constexpr int TLANES = TAILC ? 8 / TAILC : 0;        // lanes per tail block
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int stride = gridDim.x * nwave;

    extern __shared__ int8_t smem[];
    int8_t * s_a = smem;                                        // BATCH*nblk*32
    float * s_d = reinterpret_cast<float *>(smem + (size_t)BATCH * nblk * 32);

    int off[FULL > 0 ? FULL : 1];
    int dn[FULL > 0 ? FULL : 1];
#pragma unroll
    for (int s = 0; s < FULL; ++s) {
        const int blk = lane + s * WAVE;
        off[s] = blk * 32;
        dn[s] = blk;
    }

    // the tail lane's block, byte offset inside the row, and whether it exists
    const int tblk = FULL * WAVE + lane / (TLANES ? TLANES : 1);
    const int toff = tblk * 32 + (TLANES ? (lane % TLANES) * TAILC * 4 : 0);
    const bool tok = TAILC == 0 || tblk < nblk;

    {
        const int8_t * aq = Aq;
        const __half * ad = Ad;
        int8_t * sa = s_a;
        float * sd = s_d;
#pragma unroll
        for (int t = 0; t < BATCH; ++t) {
#pragma unroll
            for (int s = 0; s < FULL; ++s) {
                if (dn[s] >= nblk) continue;
                const int4 * ap = reinterpret_cast<const int4 *>(aq + off[s]);
                int4 * dp = reinterpret_cast<int4 *>(sa + off[s]);
                dp[0] = ap[0];
                dp[1] = ap[1];
                sd[dn[s]] = __half2float(ad[dn[s]]);
            }
            if constexpr (TAILC > 0) {
                if (tok) {
                    int a_[TAILC];
                    load_ints<TAILC>(reinterpret_cast<const int *>(aq + toff), a_);
                    store_ints<TAILC>(reinterpret_cast<int *>(sa + toff), a_);
                    sd[tblk] = __half2float(ad[tblk]);
                }
            }
            aq += nblk * 32;
            ad += nblk;
            sa += nblk * 32;
            sd += nblk;
        }
    }
    __syncthreads();

    const int row_step = nblk * 32;
    for (int r0 = (blockIdx.x * nwave + wave) * ROWS; r0 < M; r0 += stride * ROWS) {
        const int8_t * wq = Wq + (size_t)r0 * row_step;
        const __half * wd = Wd + (size_t)r0 * nblk;
#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= M) break;                       // wave-uniform
            if (r) { wq += row_step; wd += nblk; }

            int w[FULL > 0 ? FULL : 1][8];
            float ws[FULL > 0 ? FULL : 1];
#pragma unroll
            for (int s = 0; s < FULL; ++s) {
                int4 w0 = make_int4(0, 0, 0, 0), w1 = w0;
                float sc = 0.f;
                if (dn[s] < nblk) {
                    const int4 * wp = reinterpret_cast<const int4 *>(wq + off[s]);
                    w0 = wp[0];
                    w1 = wp[1];
                    sc = __half2float(wd[dn[s]]);
                }
                w[s][0] = w0.x; w[s][1] = w0.y; w[s][2] = w0.z; w[s][3] = w0.w;
                w[s][4] = w1.x; w[s][5] = w1.y; w[s][6] = w1.z; w[s][7] = w1.w;
                ws[s] = sc;
            }
            int wt[TAILC ? TAILC : 1];
            float wst = 0.f;
            if constexpr (TAILC > 0) {
#pragma unroll
                for (int i = 0; i < TAILC; ++i) wt[i] = 0;
                if (tok) {
                    load_ints<TAILC>(reinterpret_cast<const int *>(wq + toff), wt);
                    wst = __half2float(wd[tblk]);
                }
            }

            const int8_t * sa = s_a;
            const float * sd = s_d;
            float acc[BATCH];
#pragma unroll
            for (int t = 0; t < BATCH; ++t) {
                float a_ = 0.f;
#pragma unroll
                for (int s = 0; s < FULL; ++s) {
                    if (dn[s] >= nblk) continue;       // predicated, not a wave exit
                    const int4 * ap = reinterpret_cast<const int4 *>(sa + off[s]);
                    const int4 a0 = ap[0], a1 = ap[1];
                    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    a_ += ws[s] * sd[dn[s]] * (float)dot8_ilp4(w[s], a);
                }
                if constexpr (TAILC > 0) {
                    if (tok) {
                        int ta[TAILC];
                        load_ints<TAILC>(reinterpret_cast<const int *>(sa + toff), ta);
                        a_ += wst * sd[tblk] * (float)dot_tail<TAILC>(wt, ta);
                    }
                }
                acc[t] = a_;
                sa += nblk * 32;
                sd += nblk;
            }

            // one round of BATCH exchanges per butterfly step, one wait per round
#pragma unroll
            for (int off_ = WAVE / 2; off_ > 0; off_ >>= 1) {
                float r_[BATCH];
#pragma unroll
                for (int t = 0; t < BATCH; ++t) r_[t] = xor_bcast(acc[t], off_);
#pragma unroll
                for (int t = 0; t < BATCH; ++t) acc[t] += r_[t];
            }
            if (lane == 0) {
                float * o = out + row;
#pragma unroll
                for (int t = 0; t < BATCH; ++t) { *o = acc[t]; o += M; }
            }
        }
    }
}

// ---- v7: fewer lanes per row, so the reduction is shorter (R7)
//
// v6 packs the tail and still reduces 6 steps per (row, token): after the tail
// packing the reduction (6 rounds x BATCH x 2 instructions) costs more than the
// 10 dots it is summing.  The reduction's depth is log2(lanes per row), so the
// only way to shorten it is to give each lane more of the row -- and the register
// budget decides how far that can go, because a lane's blocks live in registers
// across the whole token loop:
//
//   lanes/row  blocks/lane  ints/lane  steps  rows per wave  per-token instrs
//      64          1.25        10        6         4            4 x (10+12+4)
//      16          5           40        4         4             40+8+15
//       8         10           80        3         8             80+6+25
//       4         20          160        2        16            160+4+45
//
// 8 lanes/row needs 80 VGPRs of weights and 4 needs 160, on a 128-VGPR budget
// (two blocks per CU); 16 is the last stop that fits.  It halves the reduction
// (6 -> 4 steps) and shares it across 4 rows instead of paying it 4 times, which
// is 1.6-1.7x fewer instructions per (row, token) at K=2560 and ~3x at K=640.
//
// Layout: lane l of the wave belongs to row group g = l / LPR and covers blocks
// me, me + LPR, me + 2*LPR, ... (interleaved, so the LPR lanes of one row read
// LPR consecutive 32-byte blocks and the DRAM pattern stays the one R5 measured
// at 554 GB/s rather than the 50 GB/s lane-per-row pattern).
//
// Two things that would be bugs if written the obvious way:
//   * the row of a lane depends on its group, so an out-of-range row may NOT
//     break or return -- the loop is wave-uniform (RW rows per step) and the
//     out-of-range groups clamp to row M-1 and simply do not store.  Every lane
//     is live at every xor_bcast, which is the rule from the v3 hang.
//   * BPL = ceil(nblk / LPR), so the last lanes of a group may have fewer blocks
//     than BPL; they guarded-load and contribute zero (v3's `continue`, which is
//     predication and safe, unlike a return).
// ABL is a diagnostic switch, default 0 = the real kernel (nothing is compiled
// differently).  It exists so the limiter can be measured instead of argued
// about: 1 = no cross-lane reduction, 2 = activation from a register constant
// (no LDS traffic), 4 = weights from a register constant (no DRAM traffic).
// Whichever ablation removes the most time names the wall (R8).
template <int BATCH, int LPR, int BPL, int ABL = 0>
__global__ void __launch_bounds__(256, 2)
k_gemv_q8s_batch_v7(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                    const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                    float * __restrict__ out, int M, int nblk) {
    constexpr int RW = WAVE / LPR;                 // rows per wave
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int stride = gridDim.x * nwave;

    extern __shared__ int8_t smem[];
    int8_t * s_a = smem;                                        // BATCH*nblk*32
    // fp32 scales here (2560 B at batch 8 / nblk 80, so 23040 B per block and 2
    // blocks per CU).  Staging them as __half measures the same: 3 blocks per CU
    // fit, and the time does not move -- see R8, occupancy is not the limiter.
    float * s_d = reinterpret_cast<float *>(smem + (size_t)BATCH * nblk * 32);

    const int me = lane % LPR;                     // my block within the row
    const int grp = lane / LPR;                    // my row within the wave
    int boff[BPL];                                 // byte offset of my b-th block
#pragma unroll
    for (int b = 0; b < BPL; ++b) boff[b] = (me + b * LPR) * 32;

    // ---- stage the batch once per block (same layout as v3/v6)
    // One wave stages, and inside it only row group 0: every group covers the
    // *same* set of blocks ({me, me+LPR, ...}), so letting them all stage copies
    // the same 20 KB once per wave per block (+63% global loads, +23% time when
    // all groups did it).  With `wave == 0` the other waves of the block wait at
    // the __syncthreads() instead of duplicating the copy 4x.
    if (wave == 0 && grp == 0) {
        const int8_t * aq = Aq;
        const __half * ad = Ad;
        int8_t * sa = s_a;
        float * sd = s_d;
#pragma unroll
        for (int t = 0; t < BATCH; ++t) {
#pragma unroll
            for (int b = 0; b < BPL; ++b) {
                const int blk = me + b * LPR;
                if (blk >= nblk) continue;
                const int4 * ap = reinterpret_cast<const int4 *>(aq + blk * 32);
                int4 * dp = reinterpret_cast<int4 *>(sa + blk * 32);
                dp[0] = ap[0];
                dp[1] = ap[1];
                sd[blk] = __half2float(ad[blk]);
            }
            aq += nblk * 32;
            ad += nblk;
            sa += nblk * 32;
            sd += nblk;
        }
    }
    __syncthreads();

    const size_t row_step = (size_t)nblk * 32;
    const int step_rows = stride * RW;
    for (int r0 = (blockIdx.x * nwave + wave) * RW; r0 < M; r0 += step_rows) {
        const int row = r0 + grp;
        const bool store = row < M;                // wave-uniform loop, per-lane store
        const int rowc = store ? row : M - 1;
        const int8_t * wq = Wq + (size_t)rowc * row_step;
        const __half * wd = Wd + (size_t)rowc * nblk;

        int w[BPL][8];
        float ws[BPL];
#pragma unroll
        for (int b = 0; b < BPL; ++b) {
            int4 w0 = make_int4(0, 0, 0, 0), w1 = w0;
            float sc = 0.f;
            if ((ABL & 4) == 0 && me + b * LPR < nblk) {
                const int4 * wp = reinterpret_cast<const int4 *>(wq + boff[b]);
                w0 = wp[0];
                w1 = wp[1];
                sc = __half2float(wd[me + b * LPR]);
            } else if (ABL & 4) {
                w0 = make_int4(lane + b, lane + b + 1, lane + b + 2, lane + b + 3);
                w1 = w0;
                sc = 1.f;
            }
            w[b][0] = w0.x; w[b][1] = w0.y; w[b][2] = w0.z; w[b][3] = w0.w;
            w[b][4] = w1.x; w[b][5] = w1.y; w[b][6] = w1.z; w[b][7] = w1.w;
            ws[b] = sc;
        }

        const int8_t * sa = s_a;
        const float * sd = s_d;
        float acc[BATCH];
#pragma unroll
        for (int t = 0; t < BATCH; ++t) {
            float a_ = 0.f;
#pragma unroll
            for (int b = 0; b < BPL; ++b) {
                if (me + b * LPR >= nblk) continue;    // predicated, not a wave exit
                int a[8];
                if ((ABL & 2) == 0) {
                    const int4 * ap = reinterpret_cast<const int4 *>(sa + boff[b]);
                    const int4 a0 = ap[0], a1 = ap[1];
                    a[0] = a0.x; a[1] = a0.y; a[2] = a0.z; a[3] = a0.w;
                    a[4] = a1.x; a[5] = a1.y; a[6] = a1.z; a[7] = a1.w;
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) a[i] = lane + i;
                }
                a_ += ws[b] * (ABL & 2 ? 1.f : sd[me + b * LPR]) * (float)dot8_ilp4(w[b], a);
            }
            acc[t] = a_;
            sa += nblk * 32;
            sd += nblk;
        }

        // log2(LPR) rounds instead of 6; one round of BATCH exchanges per step
#pragma unroll
        for (int off_ = (ABL & 1) ? 0 : LPR / 2; off_ > 0; off_ >>= 1) {
            float r_[BATCH];
#pragma unroll
            for (int t = 0; t < BATCH; ++t) r_[t] = xor_bcast(acc[t], off_);
#pragma unroll
            for (int t = 0; t < BATCH; ++t) acc[t] += r_[t];
        }
        if ((me == 0) && store) {
            float * o = out + row;
#pragma unroll
            for (int t = 0; t < BATCH; ++t) { *o = acc[t]; o += M; }
        }
    }
}

// lanes per row for a shape.  Measured, not modelled (R7): 32 lanes (2 rows per
// wave) wins for every nblk >= 20 and 16 wins below that, because at nblk = 16 a
// 32-lane split leaves half the wave with no block to read and only lengthens the
// reduction.  BPL = ceil(nblk / LPR) <= 4 for nblk <= 128, i.e. <= 32 ints of
// weights per lane.
constexpr int row_split(int nblk) {
    int lpr = 4;
    while (lpr < 32 && lpr < nblk) lpr <<= 1;
    return lpr;
}

inline void launch_noop(hipStream_t s) { k_noop<<<1, 64, 0, s>>>(); }

inline void launch_stream_read(const void * p, size_t bytes, int * sink, int blocks, hipStream_t s) {
    k_stream_read<<<blocks, 256, 0, s>>>((const int4 *)p, bytes / 16, sink);
}

// Blocks per launch: the row groups needed, capped at BLOCKS_PER_CU per CU.
// One block per CU (60) leaves a single wave per SIMD with only ngrp of 64 lanes
// doing work, which is not enough concurrency to cover HBM latency; 4x that is
// the occupancy the LDS footprint allows.
inline constexpr int BLOCKS_PER_CU = 4;
inline int gemv_blocks(int M, int rows) {
    const int need = (M + rows - 1) / rows;      // row groups
    const int cap = 60 * BLOCKS_PER_CU;
    return need < cap ? (need < 1 ? 1 : need) : cap;
}

// ngrp > WAVE cannot be served by one lane per group, and used to hang the wave.
inline bool gemv_ok(int ngrp) { return ngrp >= 1 && ngrp <= WAVE; }

template <int BATCH, bool DOT4>
inline void launch_gemv(const void * W, const void * A, float * out, int M, int ngrp, hipStream_t s) {
    if (!gemv_ok(ngrp)) { fprintf(stderr, "gemv: ngrp %d outside 1..%d\n", ngrp, WAVE); abort(); }
    const size_t lds = (size_t)BATCH * ngrp * LDS_STRIDE;
    k_gemv_q8<BATCH, DOT4><<<gemv_blocks(M, rows_for(BATCH)), 256, lds, s>>>(
        (const q8_block_x4 *)W, (const q8_block_x4 *)A, out, M, ngrp);
}

inline void launch_gemv_f16(const void * W, const void * A, float * out, int M, int K, hipStream_t s) {
    k_gemv_f16<<<gemv_blocks(M, 4), 256, 0, s>>>((const __half *)W, (const __half *)A, out, M, K);
}


// SoA launcher.  nb <= SLOTS * WAVE is the contract of the kernel above.
inline bool gemv_soa_ok(int nb) { return nb >= 1 && nb <= 2 * WAVE; }

template <int BATCH, bool DOT4, int ROWS = 4>
inline void launch_gemv_soa_rows(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                 float * out, int M, int nblk, hipStream_t s) {
    if (!gemv_soa_ok(nblk)) { fprintf(stderr, "gemv_soa: nblk %d outside 1..%d\n", nblk, 2 * WAVE); abort(); }
    k_gemv_q8s<BATCH, DOT4, 1, ROWS><<<gemv_blocks(M, ROWS), 256, 0, s>>>(
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad,
        out, M, nblk, nblk);
}

// The default is one row per wave: R38 swept 1/2/4 on all six shapes this kernel serves and 1 won
// every one of them (1.1x on the widest, 1.5x on the 512-row router, and 1.24x on the 6144x2560
// attention projection, the largest dense GEMV a Qwen layer runs).  `launch_gemv_soa_rows<..., 4>`
// is the arm every number before R38 was taken with, kept as the comparison.
template <int BATCH, bool DOT4>
inline void launch_gemv_soa(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                            float * out, int M, int nblk, hipStream_t s) {
    launch_gemv_soa_rows<BATCH, DOT4, 1>(Wq, Wd, Aq, Ad, out, M, nblk, s);
}

// Split-K: `part` holds KSPLIT * BATCH * M floats of scratch, and the reduce is
// a second (tiny) launch -- 1.6 us, which is why this is only for the shapes
// where the extra occupancy is worth more than that.
template <int BATCH, bool DOT4, int KSPLIT>
inline void launch_gemv_soa_split(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                  float * part, float * out, int M, int nblk, hipStream_t s) {
    const int nb = (nblk + KSPLIT - 1) / KSPLIT;
    if (!gemv_soa_ok(nb) || nb * (KSPLIT - 1) >= nblk) {
        fprintf(stderr, "gemv_soa_split: %d blocks / %d splits -> %d per split is out of range\n",
                nblk, KSPLIT, nb);
        abort();
    }
    k_gemv_q8s<BATCH, DOT4, KSPLIT><<<gemv_blocks(M, 4) * KSPLIT, 256, 0, s>>>(
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad,
        part, M, nblk, nb);
    const int threads = 128;
    const int n = BATCH * M;
    k_reduce_splitk<BATCH, KSPLIT><<<(n + threads - 1) / threads, threads, 0, s>>>(part, out, M);
}

// Measured, and rejected: split-K is 8-44% SLOWER on every shape (router 512
// rows: 148 GB/s at split 2 against 185 whole; expert down 640: 131 against
// 234).  The premise was wrong -- these shapes are 1.4-3.5 MB of weights, i.e.
// 1.7-4 us of streaming at 819 GB/s, so they are latency/ramp bound, not
// occupancy bound, and the reduce pass costs a whole 1.6 us launch on top.
// The fix for small GEMVs is fewer, fatter launches (union the experts into one
// call), which is what the graph in PLAN.md does anyway.  Kept for the record;
// split_k_for() never returns > 1.
constexpr int split_k_for(int) { return 1; }

// Half-block launcher: nblk <= 3 * (WAVE / 2) is the SLOTS contract above.
inline bool gemv_soa2_ok(int nblk) { return nblk >= 1 && nblk <= 3 * (WAVE / 2); }

template <int BATCH, bool DOT4>
inline void launch_gemv_soa2(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                             float * out, int M, int nblk, hipStream_t s) {
    if (!gemv_soa2_ok(nblk)) { fprintf(stderr, "gemv_soa2: nblk %d outside 1..%d\n", nblk, 3 * (WAVE / 2)); abort(); }
    k_gemv_q8s2<BATCH, DOT4><<<gemv_blocks(M, 4), 256, 0, s>>>(
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out, M, nblk);
}
// ------------------------------------- narrow rows: several rows in one wave (R43)
//
// A lane-per-block wave holds 64 blocks, so a row of 10 blocks (K=320) or 20 (K=640) leaves 84% and
// 69% of the wave's dot instructions computing nothing -- R42 measured the mixer's up-projection at
// 226 GB/s and the shared expert's down-projection at 265, against 593-629 for the K=2560 dense
// GEMVs.  R7's answer for the MoE kernels applies unchanged: give a row LPR lanes instead of 64, so
// a wave carries WAVE/LPR rows at once.  LPR 16 puts four rows in a wave and needs four exchange
// steps; LPR 8 puts eight and needs three.
//
// The row index is per *group*, so the loop bound cannot depend on it -- R22's rule.  The wave walks
// a uniform base and each group clamps its row into range, skipping only the store.
__device__ inline float group_sum(float v, int lpr_log2) {
    return v;   // replaced below by the templated version; kept for signature clarity
}

template <int LPR>
__device__ inline float lpr_sum(float v) {
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) v += xor_bcast(v, off);
    return v;
}

template <int BATCH, int LPR>
__global__ void k_gemv_q8s_narrow(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                                  const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                                  float * __restrict__ out, int M, int nblk) {
    constexpr int RW = WAVE / LPR;                 // rows per wave
    const int lane = (int)(threadIdx.x % WAVE);
    const int wave = (int)(threadIdx.x / WAVE);
    const int nwave = (int)(blockDim.x / WAVE);
    const int me = lane % LPR;                     // my block within the row
    const int grp = lane / LPR;                    // my row within the wave

    // one block per lane; the activation block is shared by every row in the wave -- and, since R103,
    // by up to `BATCH` tokens' activation blocks, which is what makes a batched launch read the weight
    // stream once for `BATCH` rows.  Each token keeps its own accumulator, so the dot order per token is
    // the single-row order and a batched row is bit-identical to the same row alone.
    const bool ok = me < nblk;
    int a[BATCH][8];
    float as[BATCH];
#pragma unroll
    for (int t = 0; t < BATCH; ++t) {
        int4 a0 = make_int4(0, 0, 0, 0), a1 = a0;
        if (ok) {
            const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * 32) + 2 * me;
            a0 = ap[0];
            a1 = ap[1];
        }
        a[t][0] = a0.x; a[t][1] = a0.y; a[t][2] = a0.z; a[t][3] = a0.w;
        a[t][4] = a1.x; a[t][5] = a1.y; a[t][6] = a1.z; a[t][7] = a1.w;
        as[t] = ok ? __half2float(Ad[(size_t)t * nblk + me]) : 0.f;
    }

    const int stride = (int)gridDim.x * nwave * RW;
    const int base0 = ((int)blockIdx.x * nwave + wave) * RW;
    for (int base = base0; base < M; base += stride) {
        const int want = base + grp;
        const int row = want < M ? want : M - 1;    // clamped: the wave never breaks
        float acc[BATCH];
#pragma unroll
        for (int t = 0; t < BATCH; ++t) acc[t] = 0.f;
        if (ok) {
            const int4 * wp = reinterpret_cast<const int4 *>(Wq + (size_t)row * nblk * 32);
            const int4 w0 = wp[me];
            const int4 w1 = wp[nblk + me];
            const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const float wscale = __half2float(Wd[(size_t)row * nblk + me]);
#pragma unroll
            for (int t = 0; t < BATCH; ++t) acc[t] = wscale * as[t] * (float)dot8_ilp4(w, a[t]);
        }
#pragma unroll
        for (int t = 0; t < BATCH; ++t) {
            const float v = lpr_sum<LPR>(acc[t]);
            if (me == 0 && want < M) out[(size_t)t * M + row] = v;
        }
    }
}

inline bool gemv_soa_narrow_ok(int nblk) { return nblk >= 1 && nblk <= 2 * WAVE; }

// LPR is picked from nblk: 16 lanes (4 rows/wave) while the row fits in a quarter wave, 32 above --
// R7's table, which was measured on the MoE kernels and holds here too (r22_narrow).
inline int narrow_lpr_for(int nblk) { return nblk <= 16 ? 16 : (nblk <= 32 ? 32 : 64); }

template <int BATCH, int LPR>
inline void launch_gemv_soa_narrow(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                   float * out, int M, int nblk, hipStream_t s) {
    if (!gemv_soa_narrow_ok(nblk) || nblk > LPR) {
        fprintf(stderr, "gemv_soa_narrow: nblk %d does not fit lpr %d\n", nblk, LPR);
        abort();
    }
    const int RW = WAVE / LPR;
    const int bx = std::min(240, std::max(1, (M + RW - 1) / RW));
    k_gemv_q8s_narrow<BATCH, LPR><<<bx, 256, 0, s>>>(
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out, M, nblk);
}

// ------------------------------- the up-projection with its own 4-row inject folded in (R44)
//
// The hyper-connection mixer's last op reads the 10240 values the up-projection just produced: four
// rows of `hc_*_inject` (K=10240) collapse them to four numbers.  As its own launch that is 5.4 us
// for 42.5 kB (R42) -- four blocks of work on a 240-block card -- and it re-reads what is still in
// registers a microsecond earlier.  Folding it into the up-projection's tail removes the launch and
// the re-read.
//
// The sum must not be an atomic: R2 measured atomics 21-30% slower and non-deterministic, and the
// sampler's atomicMax/Exch cost a day (R10).  So each block accumulates its own partial for the four
// inject rows and writes it to scratch, and the **last block to finish** (fence + counter, the
// pattern R39 validated for the router) sums the partials in ascending block order -- deterministic,
// and no second launch.
template <int LPR, int J>
__global__ void k_gemv_q8s_narrow_inject(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                                         const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                                         float * __restrict__ out,
                                         const int8_t * __restrict__ Jq, const __half * __restrict__ Jd,
                                         float * __restrict__ jpart, int * __restrict__ counter,
                                         float * __restrict__ jin, int M, int nblk, int Jnblk) {
    constexpr int RW = WAVE / LPR;
    const int lane = (int)(threadIdx.x % WAVE);
    const int wave = (int)(threadIdx.x / WAVE);
    const int nwave = (int)(blockDim.x / WAVE);
    const int me = lane % LPR;
    const int grp = lane / LPR;
    const bool ok = me < nblk;
    int4 a0 = make_int4(0, 0, 0, 0), a1 = a0;
    if (ok) {
        const int4 * ap = reinterpret_cast<const int4 *>(Aq) + 2 * me;
        a0 = ap[0];
        a1 = ap[1];
    }
    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const float as = ok ? __half2float(Ad[me]) : 0.f;

    float jp[J];
#pragma unroll
    for (int j = 0; j < J; ++j) jp[j] = 0.f;

    const int stride = (int)gridDim.x * nwave * RW;
    const int base0 = ((int)blockIdx.x * nwave + wave) * RW;
    for (int base = base0; base < M; base += stride) {
        const int want = base + grp;
        const int row = want < M ? want : M - 1;
        float acc = 0.f;
        if (ok) {
            const int4 * wp = reinterpret_cast<const int4 *>(Wq + (size_t)row * nblk * 32) + 2 * me;
            const int4 w0 = wp[0];
            const int4 w1 = wp[1];
            const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            acc = __half2float(Wd[(size_t)row * nblk + me]) * as * (float)dot8_ilp4(w, a);
        }
        const float v = lpr_sum<LPR>(acc);
        if (me == 0 && want < M) {
            out[row] = v;
            // the inject's contribution of this row: one byte of each of the J rows, one scale each
            const int blk = row / QK8_0, off = row % QK8_0;
#pragma unroll
            for (int j = 0; j < J; ++j)
                jp[j] += __half2float(Jd[(size_t)j * Jnblk + blk]) *
                         (float)(int)Jq[((size_t)j * Jnblk + blk) * QK8_0 + off] * v;
        }
    }

    // wave sums of the J partials, then one value per block per row
#pragma unroll
    for (int j = 0; j < J; ++j) jp[j] = wave_sum(jp[j], lane);
    __shared__ float sv[4][8];
    if (lane == 0 && wave < 8)
#pragma unroll
        for (int j = 0; j < J; ++j) sv[j][wave] = jp[j];
    __syncthreads();
    if (threadIdx.x < J) {                        // one thread per inject row
        float s = 0.f;
        for (int w = 0; w < nwave; ++w) s += sv[threadIdx.x][w];
        jpart[(size_t)blockIdx.x * J + threadIdx.x] = s;
    }
    __threadfence();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        const int done = atomicAdd(counter, 1);
        is_last = (done == (int)gridDim.x - 1) ? 1 : 0;
        if (is_last) *counter = 0;
    }
    __syncthreads();
    if (!is_last || threadIdx.x >= J) return;
    float s = 0.f;
    for (int b = 0; b < (int)gridDim.x; ++b) s += jpart[(size_t)b * J + threadIdx.x];   // block order
    jin[threadIdx.x] = s;
}

// The same fusion with the inject's weights repacked so a column is one 32-bit load: `J4[row]` is
// the J bytes for that row (`at_j = (int8_t)(j4 >> 8*at_j)`) and `J4d[(row/32)*J + at_j]` its scale.
// This is the layout the file does *not* ship -- 4x10240 as four separate rows -- and the difference
// is the whole point: the four byte reads per output row in the kernel above are 40 kB apart, which
// measured 37.8 us against 11.1 for two launches (r22_narrow).  Repacking at load is the same trade
// every other weight here already made (R5).
template <int LPR, int J, int ABL = 0>
__global__ void k_gemv_q8s_narrow_inject4(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                                          const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                                          float * __restrict__ out,
                                          const int8_t * __restrict__ J4, const __half * __restrict__ J4d,
                                          float * __restrict__ jpart, int * __restrict__ counter,
                                          float * __restrict__ jin, int M, int nblk) {
    constexpr int RW = WAVE / LPR;
    const int lane = (int)(threadIdx.x % WAVE);
    const int wave = (int)(threadIdx.x / WAVE);
    const int nwave = (int)(blockDim.x / WAVE);
    const int me = lane % LPR;
    const int grp = lane / LPR;
    const bool ok = me < nblk;
    int4 a0 = make_int4(0, 0, 0, 0), a1 = a0;
    if (ok) {
        const int4 * ap = reinterpret_cast<const int4 *>(Aq) + 2 * me;
        a0 = ap[0];
        a1 = ap[1];
    }
    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const float as = ok ? __half2float(Ad[me]) : 0.f;

    float jp[J];
#pragma unroll
    for (int j = 0; j < J; ++j) jp[j] = 0.f;

    const int stride = (int)gridDim.x * nwave * RW;
    const int base0 = ((int)blockIdx.x * nwave + wave) * RW;
    for (int base = base0; base < M; base += stride) {
        const int want = base + grp;
        const int row = want < M ? want : M - 1;
        float acc = 0.f;
        if (ok) {
            const int4 * wp = reinterpret_cast<const int4 *>(Wq + (size_t)row * nblk * 32) + 2 * me;
            const int4 w0 = wp[0];
            const int4 w1 = wp[1];
            const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            acc = __half2float(Wd[(size_t)row * nblk + me]) * as * (float)dot8_ilp4(w, a);
        }
        const float v = lpr_sum<LPR>(acc);
        if (me == 0 && want < M) {
            out[row] = v;
            if (ABL == 0) {
                const int j4 = *(const int *)(J4 + (size_t)row * 4);   // one load for all J weights
                const __half * jd = J4d + (size_t)(row / QK8_0) * J;
#pragma unroll
                for (int j = 0; j < J; ++j)
                    jp[j] += __half2float(jd[j]) * (float)(int)(int8_t)(j4 >> (8 * j)) * v;
            }
        }
    }

#pragma unroll
    for (int j = 0; j < J; ++j) jp[j] = wave_sum(jp[j], lane);
    if (ABL == 2) {                       // epilogue ablation: no fence, no counter, no partials
        if (threadIdx.x < J) jin[threadIdx.x] = jp[threadIdx.x];
        return;
    }
    __shared__ float sv[4][8];
    if (lane == 0 && wave < 8)
#pragma unroll
        for (int j = 0; j < J; ++j) sv[j][wave] = jp[j];
    __syncthreads();
    if (threadIdx.x < J) {
        float s = 0.f;
        for (int w = 0; w < nwave; ++w) s += sv[threadIdx.x][w];
        jpart[(size_t)blockIdx.x * J + threadIdx.x] = s;
    }
    __threadfence();
    __shared__ int is_last4;
    if (threadIdx.x == 0) {
        const int done = atomicAdd(counter, 1);
        is_last4 = (done == (int)gridDim.x - 1) ? 1 : 0;
        if (is_last4) *counter = 0;
    }
    __syncthreads();
    if (!is_last4 || threadIdx.x >= J) return;
    float s = 0.f;
    for (int b = 0; b < (int)gridDim.x; ++b) s += jpart[(size_t)b * J + threadIdx.x];
    jin[threadIdx.x] = s;
}

// Scratch is J floats per block and a 4-float result; the counter must start at zero.
inline size_t hc_inject_scratch(int blocks, int J) { return (size_t)blocks * J; }

template <int LPR, int J, int ABL = 0>
inline void launch_gemv_narrow_inject4(const void * Wq, const void * Wd, const void * Aq,
                                       const void * Ad, float * out, const void * J4, const void * J4d,
                                       float * jpart, int * counter, float * jin, int M, int nblk,
                                       hipStream_t s) {
    if (nblk > LPR) { fprintf(stderr, "narrow_inject4: nblk %d > lpr %d\n", nblk, LPR); abort(); }
    const int RW = WAVE / LPR;
    const int bx = std::min(240, std::max(1, (M + RW - 1) / RW));
    k_gemv_q8s_narrow_inject4<LPR, J, ABL><<<bx, 256, 0, s>>>(
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out,
        (const int8_t *)J4, (const __half *)J4d, jpart, counter, jin, M, nblk);
}

template <int LPR, int J>
inline void launch_gemv_narrow_inject(const void * Wq, const void * Wd, const void * Aq,
                                      const void * Ad, float * out, const void * Jq, const void * Jd,
                                      float * jpart, int * counter, float * jin, int M, int nblk,
                                      int Jnblk, hipStream_t s) {
    if (nblk > LPR) { fprintf(stderr, "narrow_inject: nblk %d > lpr %d\n", nblk, LPR); abort(); }
    const int RW = WAVE / LPR;
    const int bx = std::min(240, std::max(1, (M + RW - 1) / RW));
    k_gemv_q8s_narrow_inject<LPR, J><<<bx, 256, 0, s>>>(
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out,
        (const int8_t *)Jq, (const __half *)Jd, jpart, counter, jin, M, nblk, Jnblk);
}

// ---------------------------------------------- the deep row: nblk up to 64 * passes (R34)
//
// 29% of this model's dense bytes are rows longer than 4096 values: 48 tensors at K=6144 (192 Q8
// blocks, the attn_output/ssm_out projections) and 193 at K=10240 (320 blocks, the output_hc_*
// head-cluster tensors).  `k_gemv_q8s` holds a row's whole block set in registers (SLOTS = 2, i.e.
// nblk <= 128), so neither shape can run at all -- `launch_gemv_soa` aborts on them.
//
// The decomposition does not need to change, only the addressing: an activation row is 32 B per
// block, so the whole row is 6-10 KB and fits in LDS.  Stage it once per block, then let a lane
// walk the row's blocks in 64-block passes and keep one accumulator per row, which is also what
// makes the reduction cheap -- one wave_sum per row instead of one per pass.  Weights are read
// once, in order, 32 bytes per lane per pass.
//
// KSPLIT > 1 exists for the shape whose row count is the problem: 10240 x 320 is 80 row groups of
// 4 rows, i.e. 20 blocks of the 240 resident slots, and no decomposition that keeps a row whole can
// fill the GPU.  Splitting the block walk over KSPLIT blocks multiplies the grid by KSPLIT and
// costs the same 1.6 us reduce launch as the other split path.
//
// ROWS (rows per wave) is the one number that decides how much of the GPU a short-wide row set can
// fill: the grid is ceil(M / ROWS / nwave) blocks, so at M=320 a wave of 4 rows gives 20 active
// blocks of 240 and no amount of K-splitting fixes the ramp -- one row per wave gives 80.  It is a
// table, not a constant (R37), the same way lanes per row became one in R22.
//
// LPR (lanes per row, R116) is the depth knob.  At LPR == WAVE the wave owns one row: every lane walks
// the blocks congruent to its own lane index and `wave_sum` reduces the 64 partials -- the shipped walk,
// bit-identical to the single-row arm.  At LPR < WAVE a wave owns WAVE/LPR *rows*, each with LPR lanes,
// so the reduction is log2(LPR) shuffle steps serving all of them: depth 16 then costs 121 us/token on
// the head instead of 424 (r33_depth).  The terms of each row's sum and their order are unchanged; only
// the grouping of the LPR partials is, which is why this arm is not bit-identical -- see R116.
template <int BATCH, bool DOT4, int KSPLIT = 1, int ROWS = 4, int LPR = WAVE>
__global__ __launch_bounds__(512, 1) void k_gemv_q8s_deep(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                               const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                               float * __restrict__ out, int M, int nblk) {
    constexpr int RPW = WAVE / LPR;                          // rows one wave owns
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int rsub = lane / LPR;                             // this lane's row within the wave
    const int bres = lane - rsub * LPR;                      // its block residue within the group
    const int split = KSPLIT == 1 ? 0 : (blockIdx.x % KSPLIT);
    const int rb = KSPLIT == 1 ? blockIdx.x : (blockIdx.x / KSPLIT);
    // R117: with KSPLIT > 1 each split stages *its own slice* of the activation row (a contiguous
    // `nb`-block run), not the whole row.  That is what makes a K-split fit the LDS: the 260-row x 8192
    // shapes could not take depth 8 at all (72 KB) and ran 4 launches a block at depth 4 with 33 blocks
    // on 60 CUs; 8 splits x 32 blocks is 9 KB of LDS and fills the card.
    const int nb = KSPLIT == 1 ? nblk : nblk / KSPLIT;
    const int b0 = split * nb;
    const int npass_l = (nb + LPR - 1) / LPR;

    extern __shared__ int8_t smem[];
    // R130: split the activation blocks into their two 16 B halves (lo, then hi) so that the 16 lanes
    // of an LPR row read 16 contiguous int4s each -- the block-major layout strides 32 B per lane and
    // hits a 4-way LDS bank conflict on every LDS.128.
    int4 * s_alo = reinterpret_cast<int4 *>(smem);           // BATCH*nb int4
    int4 * s_ahi = s_alo + (size_t)BATCH * nb;               // BATCH*nb int4
    float * s_d = reinterpret_cast<float *>(smem + (size_t)BATCH * nb * 32);

    // One staging pass for the whole block; every thread copies a block (32 B) and its scale.
    // R130: flatten (token, block) across the block's threads.  The old t-outer loop left all but nb
    // lanes idle on each of BATCH iterations, serialising BATCH = 32 loads on nb = 16 lanes when the
    // whole 32 x nb slice fits one block's threads.
    {
        const int total = BATCH * nb;
        for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
            const int t = idx / nb;
            const int i = idx - t * nb;
            const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * 32) + 2 * (b0 + i);
            s_alo[idx] = ap[0];
            s_ahi[idx] = ap[1];
            s_d[idx] = __half2float(Ad[(size_t)t * nblk + b0 + i]);
        }
    }
    __syncthreads();

    const int stride = (KSPLIT == 1 ? gridDim.x : gridDim.x / KSPLIT) * nwave * RPW;
    const int rbase = (rb * nwave + wave) * RPW + rsub;
    for (int r0 = rbase * ROWS; r0 < M; r0 += stride * ROWS) {
#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= M) continue;                    // wave-uniform only when LPR == WAVE

            float acc[BATCH];
#pragma unroll
            for (int t = 0; t < BATCH; ++t) acc[t] = 0.f;

            const int8_t * wrow = Wq + (size_t)row * nblk * 32;
            const __half * drow = Wd + (size_t)row * nblk;
            // R159: BATCH=1/LPR=WAVE (single-token decode, 260x8192 HC projections) is latency-bound:
            // a 260-row shape leaves one wave a row on ~65 blocks and four dependent K passes.  Prefetch
            // four weight blocks before computing them (same p order, same dot8_seq + scale arithmetic);
            // keeps the large-depth/prefill instantiations on the original rolled loop.
            if constexpr (BATCH == 1 && LPR == WAVE) {
                int p = 0;
#pragma unroll 1
                for (; p + 4 <= npass_l; p += 4) {
                    int4 pw0[4], pw1[4];
                    float pws[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int i = (p + k) * LPR + bres;
                        if (i < nb) {
                            const int blk = b0 + i;
                            const int4 * wp = reinterpret_cast<const int4 *>(wrow);
                            pw0[k] = wp[blk];
                            pw1[k] = wp[nblk + blk];
                            pws[k] = __half2float(drow[blk]);
                        } else {
                            pw0[k] = make_int4(0, 0, 0, 0);
                            pw1[k] = make_int4(0, 0, 0, 0);
                            pws[k] = 0.f;
                        }
                    }
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int i = (p + k) * LPR + bres;
                        if (i >= nb) continue;
                        const int w[8] = {pw0[k].x, pw0[k].y, pw0[k].z, pw0[k].w,
                                          pw1[k].x, pw1[k].y, pw1[k].z, pw1[k].w};
                        const int4 a0 = s_alo[i], a1 = s_ahi[i];
                        const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                        acc[0] += pws[k] * s_d[i] * (float)dot8_seq(w, a);
                    }
                }
                if (p + 2 <= npass_l) {
                    int4 pw0[2], pw1[2];
                    float pws[2];
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int i = (p + k) * LPR + bres;
                        const int blk = b0 + i;
                        const int4 * wp = reinterpret_cast<const int4 *>(wrow);
                        pw0[k] = wp[blk];
                        pw1[k] = wp[nblk + blk];
                        pws[k] = __half2float(drow[blk]);
                    }
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int i = (p + k) * LPR + bres;
                        const int w[8] = {pw0[k].x, pw0[k].y, pw0[k].z, pw0[k].w,
                                          pw1[k].x, pw1[k].y, pw1[k].z, pw1[k].w};
                        const int4 a0 = s_alo[i], a1 = s_ahi[i];
                        const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                        acc[0] += pws[k] * s_d[i] * (float)dot8_seq(w, a);
                    }
                    p += 2;
                }
#pragma unroll 1
                for (; p < npass_l; ++p) {
                    const int i = p * LPR + bres;
                    if (i >= nb) continue;
                    const int blk = b0 + i;
                    const int4 * wp = reinterpret_cast<const int4 *>(wrow);
                    const int4 w0 = wp[blk], w1 = wp[nblk + blk];
                    const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                    const float ws = __half2float(drow[blk]);
                    const int4 a0 = s_alo[i], a1 = s_ahi[i];
                    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    acc[0] += ws * s_d[i] * (float)dot8_seq(w, a);
                }
            } else {
            // R117 measured `#pragma unroll 2` here: it is the textbook fix for a small grid (a 260-row
            // shape is 33 blocks, so ~16 loads in flight) and it made the *whole run* 5% slower -- the
            // register pressure of the second iteration costs the large shapes more than it gives the
            // small ones.  Left at 1, which is where the kernel was tuned.
#pragma unroll 1
            for (int p = 0; p < npass_l; ++p) {
                const int i = p * LPR + bres;
                if (i >= nb) continue;                  // predicated, not a wave exit
                const int blk = b0 + i;
                const int4 * wp = reinterpret_cast<const int4 *>(wrow);
                const int4 w0 = wp[blk];
                const int4 w1 = wp[nblk + blk];
                const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const float ws = __half2float(drow[blk]);
#pragma unroll
                for (int t = 0; t < BATCH; ++t) {
                    const size_t ai = (size_t)t * nb + i;
                    const int4 a0 = s_alo[ai], a1 = s_ahi[ai];
                    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    if constexpr (DOT4) {
                        acc[t] += ws * s_d[(size_t)t * nb + i] * (float)dot8_seq(w, a);
                    } else {
                        float sub = 0.f;
#pragma unroll
                        for (int j = 0; j < 8; ++j)
#pragma unroll
                            for (int b = 0; b < 4; ++b)
                                sub += (float)(int8_t)(w[j] >> (b * 8)) * (float)(int8_t)(a[j] >> (b * 8));
                        acc[t] += ws * s_d[(size_t)t * nb + i] * sub;
                    }
                }
            }
            }

            // one reduction per row, after the whole row has been walked.  With LPR < WAVE this is
            // log2(LPR) steps and the 64/LPR rows of the wave are reduced at the same time.
            // R130: exchange all BATCH accumulators together (offset outer, token inner) so the
            // ds_bpermute waits of the 32 independent tokens overlap instead of serialising per token.
            constexpr int RSTEP = (LPR == WAVE) ? WAVE : LPR;
#pragma unroll
            for (int off = RSTEP / 2; off > 0; off >>= 1) {
#pragma unroll
                for (int t = 0; t < BATCH; ++t) acc[t] += xor_bcast(acc[t], off);
            }
            if (bres == 0) {
#pragma unroll
                for (int t = 0; t < BATCH; ++t) {
                    if constexpr (KSPLIT == 1) out[(size_t)t * M + row] = acc[t];
                    else out[(size_t)(split * BATCH + t) * M + row] = acc[t];
                }
            }
        }
    }
}

// R114: several *independent* GEMVs in one launch.  The dense half of a block is a dozen projections off
// three packed activations, and six of them are small -- a 1 MB read in a launch that takes 13 us, where 60
// CUs are ramping rather than streaming.  R106-A measured the mechanism on real kernels: four independent
// packs in one grid cost *one* launch's worth of ramp.  (R107 is the other side of it -- fusing kernels that
// depend on each other buys nothing, because the `__syncthreads()` between the phases costs the overlap the
// fusion was meant to save.  These jobs share an activation and write different outputs, so there is nothing
// between them.)
//
// `grid.y` is the job; every job reads the same packed activation (`nblk` is shared) and its own weights.
// The rows are walked exactly as `k_gemv_q8s_deep` walks them, one row per (block, wave), so each row's
// arithmetic -- and its summation order -- is the single-job kernel's, bit for bit.
// A struct, not three arrays: a kernel parameter declared `T *p[N]` decays to a pointer, and the device then
// dereferences the *host stack* the launcher built it on (measured: a page fault at 0x7ffc..., a host address).
template <int NJOB>
struct GemvJobs {
    const int8_t * wq[NJOB];
    const __half * wd[NJOB];
    float * out[NJOB];
    int M[NJOB];
    int boff[NJOB + 1];     // R160: flattened block ranges (active blocks only)
};

template <int BATCH, bool DOT4, int NJOB, int LPR = WAVE>
__global__ void k_gemv_q8s_deep_multi(GemvJobs<NJOB> J, const int8_t * __restrict__ Aq,
                                      const __half * __restrict__ Ad, int nblk) {
    constexpr int RPW = WAVE / LPR;
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int rsub = lane / LPR;
    const int bres = lane - rsub * LPR;
    const int npass = (nblk + LPR - 1) / LPR;
    // R160: jobs are laid out as disjoint ranges of active blocks in grid.x (boff[]), so a small job
    // no longer launches dead blocks that share the largest job's grid width.  The same per-row wave
    // mapping and arithmetic as before.
    int j = 0;
#pragma unroll
    for (int jj = 1; jj < NJOB; ++jj)
        if ((int)blockIdx.x >= J.boff[jj]) j = jj;
    const int bx = J.boff[j + 1] - J.boff[j];
    const int lb = (int)blockIdx.x - J.boff[j];
    if (lb * nwave * RPW >= J.M[j]) return;

    extern __shared__ int8_t smem[];
    int4 * s_alo = reinterpret_cast<int4 *>(smem);           // BATCH*nblk int4
    int4 * s_ahi = s_alo + (size_t)BATCH * nblk;
    float * s_d = reinterpret_cast<float *>(smem + (size_t)BATCH * nblk * 32);

    {
        const int total = BATCH * nblk;
        for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
            const int t = idx / nblk;
            const int i = idx - t * nblk;
            const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * 32) + 2 * i;
            s_alo[idx] = ap[0];
            s_ahi[idx] = ap[1];
            s_d[idx] = __half2float(Ad[(size_t)t * nblk + i]);
        }
    }
    __syncthreads();

    const int m = J.M[j];
    const int stride = bx * nwave * RPW;
    const int rbase = (lb * nwave + wave) * RPW + rsub;
    for (int row = rbase; row < m; row += stride) {
        float acc[BATCH];
#pragma unroll
        for (int t = 0; t < BATCH; ++t) acc[t] = 0.f;
        const int8_t * wrow = J.wq[j] + (size_t)row * nblk * 32;
        const __half * drow = J.wd[j] + (size_t)row * nblk;
#pragma unroll 1
        for (int p = 0; p < npass; ++p) {
            const int blk = p * LPR + bres;
            if (blk >= nblk) continue;
            const int4 * wp = reinterpret_cast<const int4 *>(wrow);
            const int4 w0 = wp[blk];
            const int4 w1 = wp[nblk + blk];
            const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const float ws = __half2float(drow[blk]);
#pragma unroll
            for (int t = 0; t < BATCH; ++t) {
                const size_t ai = (size_t)t * nblk + blk;
                const int4 a0 = s_alo[ai], a1 = s_ahi[ai];
                const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                if constexpr (DOT4) {
                    acc[t] += ws * s_d[(size_t)t * nblk + blk] * (float)dot8_seq(w, a);
                } else {
                    float sub = 0.f;
#pragma unroll
                    for (int q = 0; q < 8; ++q)
#pragma unroll
                        for (int b = 0; b < 4; ++b)
                            sub += (float)(int8_t)(w[q] >> (b * 8)) * (float)(int8_t)(a[q] >> (b * 8));
                    acc[t] += ws * s_d[(size_t)t * nblk + blk] * sub;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < BATCH; ++t) {
            float v = acc[t];
            if constexpr (LPR == WAVE) {
                v = wave_sum(v, lane);
            } else {
#pragma unroll
                for (int off = LPR / 2; off > 0; off >>= 1) v += xor_bcast(v, off);
            }
            if (bres == 0) J.out[j][(size_t)t * m + row] = v;
        }
    }
}

template <int BATCH, bool DOT4, int NJOB, int LPR = WAVE>
inline void launch_gemv_soa_deep_multi(const void * Wq[NJOB], const void * Wd[NJOB], const void * Aq,
                                       const void * Ad, float * const out[NJOB], const int M[NJOB],
                                       int nblk, hipStream_t s) {
    const size_t lds = (size_t)BATCH * nblk * 32 + (size_t)BATCH * nblk * sizeof(float);
    constexpr int NT = LPR == WAVE ? 256 : 512;            // R116, as in launch_gemv_soa_deep_rows
    constexpr int RPW = WAVE / LPR;
    const int nwave = NT / WAVE;
    int total_bx = 0;
    GemvJobs<NJOB> J;
    J.boff[0] = 0;
    for (int j = 0; j < NJOB; ++j) {
        const int rows_per_block = nwave * RPW;
        int bxj = (M[j] + rows_per_block - 1) / rows_per_block;
        if (bxj < 1) bxj = 1;
        const int cap = M[j] >= 1024 ? 360 : 240;     // R160: grid sweep; 360 wins at M >= 2048
        if (bxj > cap) bxj = cap;
        total_bx += bxj;
        J.wq[j] = (const int8_t *)Wq[j];
        J.wd[j] = (const __half *)Wd[j];
        J.out[j] = out[j];
        J.M[j] = M[j];
        J.boff[j + 1] = total_bx;
    }
    k_gemv_q8s_deep_multi<BATCH, DOT4, NJOB, LPR><<<total_bx, NT, lds, s>>>(
        J, (const int8_t *)Aq, (const __half *)Ad, nblk);
}

// R116: the multi-job arm with 16 lanes a row (see launch_gemv_soa_lpr for why and for the price).
template <int BATCH, bool DOT4, int NJOB>
inline void launch_gemv_soa_lpr_multi(const void * Wq[NJOB], const void * Wd[NJOB], const void * Aq,
                                      const void * Ad, float * const out[NJOB], const int M[NJOB],
                                      int nblk, hipStream_t s) {
    launch_gemv_soa_deep_multi<BATCH, DOT4, NJOB, 16>(Wq, Wd, Aq, Ad, out, M, nblk, s);
}

// The row's activation is BATCH*nblk*(32 + 4) bytes of LDS; 512 blocks is 18 KB at batch 1, which
// still leaves 2 blocks per CU.
inline bool gemv_soa_deep_ok(int nblk) { return nblk >= 1 && nblk <= 512; }

// ROWS = rows per wave.  **One**, measured on both shapes the deep kernel exists for (R37):
// K=6144 x 2560 is 26.5 us at 1 against 31.6 at 4 (632 vs 528 GB/s), and K=10240 x 320 is 9.3 us
// against 16.6 (374 vs 210).  The grid is capped at 240 blocks either way, so ROWS>1 only makes
// each block do a longer serial run of rows -- fewer, longer iterations, worse interleaving of the
// memory streams, and a ramp that costs a fifth of the launch on the 320-row shape.
inline int deep_rows_for(int) { return 1; }

template <int BATCH, bool DOT4, int ROWS = 4, int LPR = WAVE>
inline void launch_gemv_soa_deep_rows(const void * Wq, const void * Wd, const void * Aq,
                                      const void * Ad, float * out, int M, int nblk, hipStream_t s) {
    if (!gemv_soa_deep_ok(nblk)) {
        fprintf(stderr, "gemv_soa_deep: nblk %d outside 1..512\n", nblk);
        abort();
    }
    const size_t lds = (size_t)BATCH * nblk * 32 + (size_t)BATCH * nblk * sizeof(float);
    constexpr int NT = LPR == WAVE ? 256 : 512;            // R116: 16 waves a block, not 8
    constexpr int RPW = WAVE / LPR;
    const int nwave = NT / WAVE;
    int bx = (M + nwave * RPW * ROWS - 1) / (nwave * RPW * ROWS);
    if (bx < 1) bx = 1;
    if (bx > 240) bx = 240;
    if constexpr (LPR == WAVE) {
        // R160: the actual row groups a block can serve are nwave*RPW*ROWS; gemv_blocks(M, ROWS)
        // over-launched dead blocks for M < 240 and capped the 2048x4096 shapes at 240 where 360
        // is 1.1x faster (microbench sweep: 15.35 vs 17.00 us).
        int need = (M + nwave * RPW * ROWS - 1) / (nwave * RPW * ROWS);
        if (need < 1) need = 1;
        const int cap = M >= 1024 ? 360 : 240;
        bx = need > cap ? cap : need;
    }
    k_gemv_q8s_deep<BATCH, DOT4, 1, ROWS, LPR><<<bx, NT, lds, s>>>(
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out, M, nblk);
}

// R116: the depth arm.  16 lanes a row (4 rows a wave) and 512 threads, so the reduction -- which is what
// makes depth 8 cost 2.13x on the head (R115) and what collapses depth 16 (424 us/token) -- is
// log2(16) steps for four rows at once instead of log2(64) for one.  Measured in r33_depth: head 248320x2048
// 139 us/token at B=8 and 121 at B=16, against 270 and 424 for the exact arm; qkvz 8.2/7.5 against
// 10.1/16.9.  The arithmetic per row is the same terms in the same order; the grouping of the LPR partials
// is not, so a prefill arm that uses this must be checked against the sequential run with a tolerance
// rather than bit-for-bit.
template <int BATCH, bool DOT4 = true>
inline void launch_gemv_soa_lpr(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                float * out, int M, int nblk, hipStream_t s) {
    launch_gemv_soa_deep_rows<BATCH, DOT4, 1, 16>(Wq, Wd, Aq, Ad, out, M, nblk, s);
}


// R131: exact-wave-order batched GEMV for nblk == 64 (the PLE projections): each wave owns one row,
// each lane owns one 32-value block, the weight block is loaded once and dotted against all T tokens
// from global/L2 activation.  Same per-row terms and same `wave_sum` order as the single-row
// k_gemv_q8s<1> arm, so it is bit-identical to the sequential path while sharing each weight read
// across the chunk's tokens.
template <int T, int NT = 256>
__global__ __launch_bounds__(NT, 2)
void k_gemv_q8_exact_batch64(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                             const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                             float * __restrict__ out, int M) {
    const int wave = (int)(threadIdx.x / WAVE);
    const int lane = (int)(threadIdx.x % WAVE);
    const int nwave = NT / WAVE;
    const int row = (int)blockIdx.x * nwave + wave;
    if (row >= M) return;
    const int4 * wp = reinterpret_cast<const int4 *>(Wq + (size_t)row * 64 * 32);
    const int4 w0 = wp[lane], w1 = wp[64 + lane];
    const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    const float ws = __half2float(Wd[(size_t)row * 64 + lane]);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * 64 * 32);
        const int4 a0 = ap[2 * lane], a1 = ap[2 * lane + 1];
        const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float as = __half2float(Ad[(size_t)t * 64 + lane]);
        acc[t] += ws * as * (float)dot8_ilp4(w, a);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
#pragma unroll
        for (int off = WAVE / 2; off > 0; off >>= 1) v += xor_bcast(v, off);
        if (lane == 0) out[(size_t)t * (size_t)M + row] = v;
    }
}

template <int T>
inline void launch_gemv_q8_exact_batch64(const void * Wq, const void * Wd, const void * Aq,
                                         const void * Ad, float * out, int M, hipStream_t s) {
    const int bx = (M + 3) / 4;
    k_gemv_q8_exact_batch64<T><<<bx, 256, 0, s>>>((const int8_t *)Wq, (const __half *)Wd,
                                                  (const int8_t *)Aq, (const __half *)Ad, out, M);
}

// ---------------------------------------------- the K-loop tile (R125, from bench/r34_tile)
//
// The shipped walk gives a lane one weight block, one row and one token, and stages the *whole* activation
// row (`BATCH*nblk*36` bytes of LDS), so its depth is capped by the LDS and R122 measured what depth costs
// anyway: every launch ~28 us at 20-78 GB/s, 3% of the card's int8 issue rate, i.e. latency-bound on
// per-lane work.  This is the other decomposition, the one bench/r34_tile validated against the reference
// (max |d| 3-5e-04, which is the reduction's reassociation and nothing else):
//
//   * a CTA owns 32 rows x T tokens; `acc[2][T]` lives in registers across the K walk, so a weight block
//     is read once and used T times and depth no longer costs the LDS;
//   * one K-slice of the activation -- LPR 16 blocks = 512 values, `T*16*36` bytes -- is staged, and a lane
//     owns one block of the slice for 2 rows;
//   * one reduction a (row, token) at the end, log2(16) steps.
//
// r34_tile's table, us a token for one GEMV (16-token prompt, interleaved): qkvz 7520x2048 7.45 -> 5.58,
// ssm_out 2048x2048 3.92 -> 2.56, wo 2048x4096 8.73 -> 5.20, hc_up 8192x256 3.34 -> 2.46; the 248320-row
// head is where it *loses* (127.6 -> 132.2), so the arm is only for shapes whose grid it can fill.  R126
// re-measured T and rows-a-CTA separately: T=32 pays once a lane group owns a single row (see
// `launch_gemm_q8_tile`), which is the form the depth-32 chunk takes.
template <int T, int RPW = 2, int LPR = 16, int NT = 256>
__global__ __launch_bounds__(NT, 2)
void k_gemm_q8_tile(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                    const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                    float * __restrict__ out, int M, int nblk) {
    constexpr int NGRP = NT / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;

    extern __shared__ int8_t smem[];
    int4 * s_alo = reinterpret_cast<int4 *>(smem);          // T * LPR int4
    int4 * s_ahi = s_alo + (size_t)T * LPR;                 // T * LPR int4
    float * s_d = reinterpret_cast<float *>(smem + (size_t)T * LPR * 32);

    float acc[RPW][T];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;

    const int row0 = blockIdx.x * (NGRP * RPW);
    constexpr int LPR_LOG = LPR == 16 ? 4 : (LPR == 8 ? 3 : (LPR == 4 ? 2 : (LPR == 2 ? 1 : 0)));
    for (int b0 = 0; b0 < nblk; b0 += LPR) {
        const int nb = min(LPR, nblk - b0);
        if (nb == LPR) {
            for (int i = threadIdx.x; i < T * LPR; i += NT) {
                const int t = i >> LPR_LOG, b = i & (LPR - 1);
                const size_t si = (size_t)t * LPR + b;
                const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * QK8_0) + 2 * (b0 + b);
                s_alo[si] = ap[0];
                s_ahi[si] = ap[1];
                s_d[si] = __half2float(Ad[(size_t)t * nblk + b0 + b]);
            }
        } else {
            for (int i = threadIdx.x; i < T * nb; i += NT) {
                const int t = i / nb, b = i - t * nb;
                const size_t si = (size_t)t * LPR + b;
                const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * QK8_0) + 2 * (b0 + b);
                s_alo[si] = ap[0];
                s_ahi[si] = ap[1];
                s_d[si] = __half2float(Ad[(size_t)t * nblk + b0 + b]);
            }
        }
        __syncthreads();
        if (ll < nb) {
            const int blk = b0 + ll;
            const int8_t * wrow[RPW];
            const __half * drow[RPW];
            float ws[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const int row = row0 + grp + r * NGRP;
                wrow[r] = row < M ? Wq + (size_t)row * nblk * QK8_0 : nullptr;
                drow[r] = row < M ? Wd + (size_t)row * nblk : nullptr;
                ws[r] = row < M ? __half2float(drow[r][blk]) : 0.f;
            }
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (!wrow[r]) continue;
                const int4 * wp = reinterpret_cast<const int4 *>(wrow[r]);
                const int4 w0 = wp[blk], w1 = wp[nblk + blk];
                const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const size_t si = (size_t)t * LPR + ll;
                    const int4 a0 = s_alo[si], a1 = s_ahi[si];
                    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    acc[r][t] += ws[r] * s_d[(size_t)t * LPR + ll] * (float)dot8_seq(w, a);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int row = row0 + grp + r * NGRP;
        if (row >= M) continue;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int step = 1; step < LPR; step *= 2) v += __shfl_xor(v, step, LPR);
            if (ll == 0) out[(size_t)t * M + row] = v;
        }
    }
}

// R131: T=64 tile sharing each staged weight block across two 32-token groups through LDS.
// 256 threads = 64 groups of LPR=4 lanes: groups 0..31 own rows 0..31 for tokens 0..31, groups 32..63
// the same rows for tokens 32..63.  Both groups read the same (row, block) weights, which are staged
// once per slice into LDS (32 rows x 4 blocks x 36 B) instead of twice from global.  The activation
// slice is 64 x 4 blocks.  Compared with two T=32 launches: half the weight traffic and half the
// launches, same activation staging per token; measured 15-27% faster per token on every dense shape.
template <int NJOB>
struct Tile64Jobs {
    const int8_t * wq[NJOB];
    const __half * wd[NJOB];
    float * out[NJOB];
    int M[NJOB];
    int boff[NJOB + 1];
};

template <int NJOB>
__global__ __launch_bounds__(256, 2)
void k_gemm_q8_tile64(Tile64Jobs<NJOB> J, const int8_t * __restrict__ Aq,
                      const __half * __restrict__ Ad, int nblk) {
    constexpr int T = 64, LPR = 4, ROWS = 32;
    constexpr int NT = 256, NGRP = NT / LPR;
    // R133: four rows a group and 8 tokens a group (acc[4][8] = the same 32 accumulators a lane had)
    // reuse each staged activation load across four rows instead of one: the activation LDS read is
    // 2/3 of the non-dot instructions here.  Same K-slice walk and the same LPR=4 reduction, so the
    // per-output summation order is unchanged (bit-identical to the 1-row mapping).
    constexpr int RR = 4, TT = 8, RCH = ROWS / RR;
    // R139: pad the staged weight rows from LPR=4 to 5 int4 so the 8 row groups in a warp hit
    // eight quad-columns instead of eight lanes per bank (8-way -> 4-way LDS weight reads).
    constexpr int WSTR = 5;
    const int ll = (int)(threadIdx.x % LPR);
    const int grp = (int)(threadIdx.x / LPR);
    const int rc = grp & (RCH - 1);
    const int tq = grp / RCH;

    int j = 0;
#pragma unroll
    for (int k = 1; k < NJOB; ++k)
        if ((int)blockIdx.x >= J.boff[k]) j = k;
    const int xb = (int)blockIdx.x - J.boff[j];
    const int M = J.M[j];
    const int row0 = xb * ROWS;

    extern __shared__ int8_t smem[];
    int4 * s_alo = reinterpret_cast<int4 *>(smem);                 // T * LPR
    int4 * s_ahi = s_alo + (size_t)T * LPR;
    float * s_d = reinterpret_cast<float *>(smem + (size_t)T * LPR * 32);
    int4 * s_wlo = reinterpret_cast<int4 *>(smem + (size_t)T * LPR * 36);
    int4 * s_whi = s_wlo + ROWS * WSTR;
    float * s_wd = reinterpret_cast<float *>(s_whi + ROWS * WSTR);

    const int8_t * Wq = J.wq[j];
    const __half * Wd = J.wd[j];
    float acc[RR][TT];
#pragma unroll
    for (int r = 0; r < RR; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[r][t] = 0.f;

    for (int b0 = 0; b0 < nblk; b0 += LPR) {
        const int nb = min(LPR, nblk - b0);
        if (nb == LPR) {
            for (int i = (int)threadIdx.x; i < T * LPR; i += NT) {
                const int t = i >> 2, b = i & 3;
                const size_t si = (size_t)t * LPR + b;
                const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * QK8_0) + 2 * (b0 + b);
                s_alo[si] = ap[0];
                s_ahi[si] = ap[1];
                s_d[si] = __half2float(Ad[(size_t)t * nblk + b0 + b]);
            }
        } else {
            for (int i = (int)threadIdx.x; i < T * nb; i += NT) {
                const int t = i / nb, b = i - t * nb;
                const size_t si = (size_t)t * LPR + b;
                const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * QK8_0) + 2 * (b0 + b);
                s_alo[si] = ap[0];
                s_ahi[si] = ap[1];
                s_d[si] = __half2float(Ad[(size_t)t * nblk + b0 + b]);
            }
        }
        for (int idx = (int)threadIdx.x; idx < ROWS * LPR; idx += NT) {
            const int rw = idx >> 2, l = idx & 3;
            const int rr = row0 + rw;
            const int wi = rw * WSTR + l;
            if (rr < M && l < nb) {
                const int blk = b0 + l;
                const int4 * wp = reinterpret_cast<const int4 *>(Wq + (size_t)rr * nblk * QK8_0);
                s_wlo[wi] = wp[blk];
                s_whi[wi] = wp[nblk + blk];
                s_wd[wi] = __half2float(Wd[(size_t)rr * nblk + blk]);
            } else {
                s_wlo[wi] = make_int4(0, 0, 0, 0);
                s_whi[wi] = make_int4(0, 0, 0, 0);
                s_wd[wi] = 0.f;
            }
        }
        __syncthreads();
        if (ll < nb) {
            int w[RR][8];
            float ws[RR];
#pragma unroll
            for (int r = 0; r < RR; ++r) {
                const int wi = (rc * RR + r) * WSTR + ll;
                const int4 w0 = s_wlo[wi], w1 = s_whi[wi];
                w[r][0] = w0.x; w[r][1] = w0.y; w[r][2] = w0.z; w[r][3] = w0.w;
                w[r][4] = w1.x; w[r][5] = w1.y; w[r][6] = w1.z; w[r][7] = w1.w;
                ws[r] = s_wd[wi];
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const size_t si = (size_t)(tq * TT + t) * LPR + ll;
                const int4 a0 = s_alo[si], a1 = s_ahi[si];
                const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                const float sd = s_d[si];
#pragma unroll
                for (int r = 0; r < RR; ++r)
                    acc[r][t] += ws[r] * sd * (float)dot8_seq(w[r], a);
            }
        }
        __syncthreads();
    }

    {
        float * out = J.out[j];
#pragma unroll
        for (int r = 0; r < RR; ++r) {
            const int row = row0 + rc * RR + r;
            if (row >= M) continue;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                float v = acc[r][t];
#pragma unroll
                for (int step = 1; step < LPR; step *= 2) v += __shfl_xor(v, step, LPR);
                if (ll == 0) out[(size_t)(tq * TT + t) * (size_t)M + row] = v;
            }
        }
    }
}

template <int NJOB>
inline void launch_gemm_q8_tile64_multi_arm(const void * const Wq[NJOB], const void * const Wd[NJOB],
                                            float * const out[NJOB], const int M[NJOB], const void * Aq,
                                            const void * Ad, int nblk, hipStream_t s) {
    constexpr size_t lds = (size_t)64 * 4 * 36 + (size_t)32 * 5 * 36;
    Tile64Jobs<NJOB> J;
    int total = 0;
#pragma unroll
    for (int j = 0; j < NJOB; ++j) {
        J.wq[j] = (const int8_t *)Wq[j];
        J.wd[j] = (const __half *)Wd[j];
        J.out[j] = out[j];
        J.M[j] = M[j];
        J.boff[j] = total;
        total += (M[j] + 31) / 32;
    }
    J.boff[NJOB] = total;
    k_gemm_q8_tile64<NJOB><<<total, 256, lds, s>>>(J, (const int8_t *)Aq, (const __half *)Ad, nblk);
}

inline void launch_gemm_q8_tile64_multi(const void * const Wq[], const void * const Wd[],
                                        float * const out[], const int M[], int nblk, int nj,
                                        const void * Aq, const void * Ad, hipStream_t s) {
    if (nj == 1) launch_gemm_q8_tile64_multi_arm<1>(Wq, Wd, out, M, Aq, Ad, nblk, s);
    else if (nj == 2) launch_gemm_q8_tile64_multi_arm<2>(Wq, Wd, out, M, Aq, Ad, nblk, s);
    else if (nj == 3) launch_gemm_q8_tile64_multi_arm<3>(Wq, Wd, out, M, Aq, Ad, nblk, s);
    else if (nj == 4) launch_gemm_q8_tile64_multi_arm<4>(Wq, Wd, out, M, Aq, Ad, nblk, s);
    else launch_gemm_q8_tile64_multi_arm<5>(Wq, Wd, out, M, Aq, Ad, nblk, s);
}

inline void launch_gemm_q8_tile64(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                  float * out, int M, int nblk, hipStream_t s) {
    const void * wqs[1] = {Wq};
    const void * wds[1] = {Wd};
    float * outs[1] = {out};
    int ms[1] = {M};
    launch_gemm_q8_tile64_multi(wqs, wds, outs, ms, nblk, 1, Aq, Ad, s);
}

// R131: T=128 tile for small-K dense shapes (nblk <= 16): 64 groups of LPR=4 lanes cover 16 rows x 4
// 32-token groups.  The weight slice (16 rows x 4 blocks) is staged once for all four groups and the
// activation slice is 128 x 4 blocks (20.7 KB LDS total).  Same per-output LPR=4 reduction and block
// order as the T=32/T=64 tiles, so bit-identical; measured 19% faster per token on 8192x8 and 5% on
// 2048x16, with half the launches.
__global__ __launch_bounds__(256, 2)
void k_gemm_q8_tile128(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                       const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                       float * __restrict__ out, int M, int nblk) {
    constexpr int T = 128, LPR = 4, ROWS = 16, NT = 256, GTOK = 4;
    const int ll = (int)(threadIdx.x % LPR);
    const int grp = (int)(threadIdx.x / LPR);
    const int rloc = grp % ROWS;
    const int tg = grp / ROWS;
    const int row0 = (int)blockIdx.x * ROWS;
    const int row = row0 + rloc;

    extern __shared__ int8_t smem[];
    int4 * s_alo = reinterpret_cast<int4 *>(smem);                       // T * LPR
    int4 * s_ahi = s_alo + (size_t)T * LPR;
    float * s_d = reinterpret_cast<float *>(smem + (size_t)T * LPR * 32);
    int4 * s_wlo = reinterpret_cast<int4 *>(smem + (size_t)T * LPR * 36);
    int4 * s_whi = s_wlo + ROWS * LPR;
    float * s_wd = reinterpret_cast<float *>(s_whi + ROWS * LPR);

    float acc[32];
#pragma unroll
    for (int t = 0; t < 32; ++t) acc[t] = 0.f;
    (void)GTOK;
    for (int b0 = 0; b0 < nblk; b0 += LPR) {
        const int nb = min(LPR, nblk - b0);
        if (nb == LPR) {
            for (int i = (int)threadIdx.x; i < T * LPR; i += NT) {
                const int t = i >> 2, b = i & 3;
                const size_t si = (size_t)t * LPR + b;
                const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * QK8_0) + 2 * (b0 + b);
                s_alo[si] = ap[0];
                s_ahi[si] = ap[1];
                s_d[si] = __half2float(Ad[(size_t)t * nblk + b0 + b]);
            }
        } else {
            for (int i = (int)threadIdx.x; i < T * nb; i += NT) {
                const int t = i / nb, b = i - t * nb;
                const size_t si = (size_t)t * LPR + b;
                const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * QK8_0) + 2 * (b0 + b);
                s_alo[si] = ap[0];
                s_ahi[si] = ap[1];
                s_d[si] = __half2float(Ad[(size_t)t * nblk + b0 + b]);
            }
        }
        for (int idx = (int)threadIdx.x; idx < ROWS * LPR; idx += NT) {
            const int rw = idx >> 2, l = idx & 3;
            const int rr = row0 + rw;
            if (rr < M && l < nb) {
                const int blk = b0 + l;
                const int4 * wp = reinterpret_cast<const int4 *>(Wq + (size_t)rr * nblk * QK8_0);
                s_wlo[idx] = wp[blk];
                s_whi[idx] = wp[nblk + blk];
                s_wd[idx] = __half2float(Wd[(size_t)rr * nblk + blk]);
            } else {
                s_wlo[idx] = make_int4(0, 0, 0, 0);
                s_whi[idx] = make_int4(0, 0, 0, 0);
                s_wd[idx] = 0.f;
            }
        }
        __syncthreads();
        if (row < M && ll < nb) {
            const int wi = rloc * LPR + ll;
            const int4 w0 = s_wlo[wi], w1 = s_whi[wi];
            const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const float ws = s_wd[wi];
#pragma unroll
            for (int t = 0; t < 32; ++t) {
                const size_t si = (size_t)(tg * 32 + t) * LPR + ll;
                const int4 a0 = s_alo[si], a1 = s_ahi[si];
                const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                acc[t] += ws * s_d[si] * (float)dot8_seq(w, a);
            }
        }
        __syncthreads();
    }
    if (row < M) {
#pragma unroll
        for (int t = 0; t < 32; ++t) {
            float v = acc[t];
#pragma unroll
            for (int step = 1; step < LPR; step *= 2) v += __shfl_xor(v, step, LPR);
            if (ll == 0) out[(size_t)(tg * 32 + t) * (size_t)M + row] = v;
        }
    }
}

inline void launch_gemm_q8_tile128(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                   float * out, int M, int nblk, hipStream_t s) {
    constexpr size_t lds = (size_t)128 * 4 * 36 + (size_t)16 * 4 * 36;
    k_gemm_q8_tile128<<<(M + 15) / 16, 256, lds, s>>>((const int8_t *)Wq, (const __half *)Wd,
                                                       (const int8_t *)Aq, (const __half *)Ad, out, M, nblk);
}

// R127: the K-loop tile over several independent jobs that share one packed activation (the same
// `GemvJobs` contract as k_gemv_q8s_deep_multi).  Block offsets are computed on the host and passed by
// value, so one launch covers every job's row groups: qkvz + beta_alpha, q/k/v, router + shared expert.
template <int NJOB>
struct TileJobs {
    const int8_t * wq[NJOB];
    const __half * wd[NJOB];
    float * out[NJOB];
    int M[NJOB];
    int boff[NJOB + 1];
};

template <int T, int RPW, int NJOB, int LPR = 16, int NT = 256>
__global__ __launch_bounds__(NT, 2)
void k_gemm_q8_tile_multi(TileJobs<NJOB> J, const int8_t * __restrict__ Aq,
                          const __half * __restrict__ Ad, int nblk) {
    constexpr int NGRP = NT / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;

    int j = 0;
#pragma unroll
    for (int jj = 1; jj < NJOB; ++jj)
        if ((int)blockIdx.x >= J.boff[jj]) j = jj;
    const int M = J.M[j];
    const int row0 = ((int)blockIdx.x - J.boff[j]) * (NGRP * RPW);

    extern __shared__ int8_t smem[];
    int4 * s_alo = reinterpret_cast<int4 *>(smem);
    int4 * s_ahi = s_alo + (size_t)T * LPR;
    float * s_d = reinterpret_cast<float *>(smem + (size_t)T * LPR * 32);

    float acc[RPW][T];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;

    const int8_t * Wq = J.wq[j];
    const __half * Wd = J.wd[j];
    constexpr int LPR_LOG = LPR == 16 ? 4 : (LPR == 8 ? 3 : (LPR == 4 ? 2 : (LPR == 2 ? 1 : 0)));
    for (int b0 = 0; b0 < nblk; b0 += LPR) {
        const int nb = min(LPR, nblk - b0);
        if (nb == LPR) {
            for (int i = threadIdx.x; i < T * LPR; i += NT) {
                const int t = i >> LPR_LOG, b = i & (LPR - 1);
                const size_t si = (size_t)t * LPR + b;
                const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * QK8_0) + 2 * (b0 + b);
                s_alo[si] = ap[0];
                s_ahi[si] = ap[1];
                s_d[si] = __half2float(Ad[(size_t)t * nblk + b0 + b]);
            }
        } else {
            for (int i = threadIdx.x; i < T * nb; i += NT) {
                const int t = i / nb, b = i - t * nb;
                const size_t si = (size_t)t * LPR + b;
                const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * QK8_0) + 2 * (b0 + b);
                s_alo[si] = ap[0];
                s_ahi[si] = ap[1];
                s_d[si] = __half2float(Ad[(size_t)t * nblk + b0 + b]);
            }
        }
        __syncthreads();
        if (ll < nb) {
            const int blk = b0 + ll;
            const int8_t * wrow[RPW];
            const __half * drow[RPW];
            float ws[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const int row = row0 + grp + r * NGRP;
                wrow[r] = row < M ? Wq + (size_t)row * nblk * QK8_0 : nullptr;
                drow[r] = row < M ? Wd + (size_t)row * nblk : nullptr;
                ws[r] = row < M ? __half2float(drow[r][blk]) : 0.f;
            }
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (!wrow[r]) continue;
                const int4 * wp = reinterpret_cast<const int4 *>(wrow[r]);
                const int4 w0 = wp[blk], w1 = wp[nblk + blk];
                const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const size_t si = (size_t)t * LPR + ll;
                    const int4 a0 = s_alo[si], a1 = s_ahi[si];
                    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    acc[r][t] += ws[r] * s_d[(size_t)t * LPR + ll] * (float)dot8_ilp4(w, a);
                }
            }
        }
        __syncthreads();
    }

    float * out = J.out[j];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int row = row0 + grp + r * NGRP;
        if (row >= M) continue;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int step = 1; step < LPR; step *= 2) v += __shfl_xor(v, step, LPR);
            if (ll == 0) out[(size_t)t * M + row] = v;
        }
    }
}

// 32 rows a CTA is 235 blocks at the 7520-row shapes (four waves a CU) and 32 at a 1024-row one, so the
// caller decides whether the grid is worth it -- R123 measured the arm losing wherever it is not.
//
// R126: rows a CTA and T are separate knobs, and the bench says the deepest one wants the smallest CTA --
// T=32 with **one** row a lane group (16 rows a CTA, `RPW = 1`) beats T=16 with two on every shape the arm
// takes: qkvz 5.59 -> 4.65 us a token, ssm_out 2.55 -> 1.96, wo 5.20 -> 4.02, hc_up 2.45 -> 1.86,
// mixdown 5.46 -> 2.71, sh_gate 1.78 -> 0.92; the 248320-row head is untouched (131.0 against 132.7, it is
// at 243 GB/s and byte-bound).  Half the registers (`acc[1][32]` against `acc[2][16]` is the same 32, but
// only one weight block is live) and twice the blocks is what buys it, not depth alone: T=32 with two rows
// a lane group is still 6.27/2.87/168.9 and T=16 with one is 6.00/2.74/154.  So the rule is: depth 16 ->
// (T=16, RPW=2), depth 32 -> (T=32, RPW=1).
template <int T, int RPW = 2>
inline void launch_gemm_q8_tile(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                float * out, int M, int nblk, hipStream_t s) {
    // R131: LPR/NT dispatch from the tile bench after the split-half LDS/weight layouts: nblk <= 8 wants
    // LPR4/NT128; nblk 16/128 want LPR8/NT256; M12288 nblk64 (qkvz) wants LPR4/NT128; M8192 nblk64
    // (attn q) wants LPR8/NT256.  Forced RPW=1 (the shipped T32 form).
#define GFX906_QWEN4_TILE_ARM(LP, NTH)                                                                     \
    do {                                                                                              \
        constexpr size_t lds = (size_t)T * (LP) * 36;                                                 \
        constexpr int rows = ((NTH) / (LP)) * RPW;                                                    \
        const int bx = (M + rows - 1) / rows;                                                         \
        k_gemm_q8_tile<T, RPW, LP, NTH><<<bx, NTH, lds, s>>>(                                         \
            (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); \
        return;                                                                                       \
    } while (0)
    if (nblk <= 8) { GFX906_QWEN4_TILE_ARM(4, 128); }
    if (nblk <= 16 || nblk >= 96) { GFX906_QWEN4_TILE_ARM(8, 256); }
    if (M >= 11000) { GFX906_QWEN4_TILE_ARM(4, 128); }
    if (M >= 4096) { GFX906_QWEN4_TILE_ARM(8, 256); }
    GFX906_QWEN4_TILE_ARM(16, 256);
#undef GFX906_QWEN4_TILE_ARM
}

template <int T, int RPW, int NJOB, int LPR, int NT>
inline void launch_gemm_q8_tile_multi_arm(const void * const Wq[NJOB], const void * const Wd[NJOB],
                                          float * const out[NJOB], const int M[NJOB], const void * Aq,
                                          const void * Ad, int nblk, int total_rows, hipStream_t s) {
    constexpr size_t lds = (size_t)T * LPR * 36;
    constexpr int NGRP = NT / LPR;
    constexpr int rows = NGRP * RPW;
    TileJobs<NJOB> J;
    int total = 0;
#pragma unroll
    for (int j = 0; j < NJOB; ++j) {
        J.wq[j] = (const int8_t *)Wq[j];
        J.wd[j] = (const __half *)Wd[j];
        J.out[j] = out[j];
        J.M[j] = M[j];
        J.boff[j] = total;
        total += (M[j] + rows - 1) / rows;
    }
    J.boff[NJOB] = total;
    (void)total_rows;
    k_gemm_q8_tile_multi<T, RPW, NJOB, LPR, NT><<<total, NT, lds, s>>>(
        J, (const int8_t *)Aq, (const __half *)Ad, nblk);
}

template <int T, int RPW, int NJOB>
inline void launch_gemm_q8_tile_multi(const void * const Wq[NJOB], const void * const Wd[NJOB],
                                      float * const out[NJOB], const int M[NJOB], const void * Aq,
                                      const void * Ad, int nblk, hipStream_t s) {
    int total_rows = 0;
#pragma unroll
    for (int j = 0; j < NJOB; ++j) total_rows += M[j];
    if (total_rows >= 11000)
        launch_gemm_q8_tile_multi_arm<T, RPW, NJOB, 4, 128>(Wq, Wd, out, M, Aq, Ad, nblk, total_rows, s);
    else if (total_rows >= 4096)
        launch_gemm_q8_tile_multi_arm<T, RPW, NJOB, 8, 256>(Wq, Wd, out, M, Aq, Ad, nblk, total_rows, s);
    else
        launch_gemm_q8_tile_multi_arm<T, RPW, NJOB, 16, 256>(Wq, Wd, out, M, Aq, Ad, nblk, total_rows, s);
}

template <int BATCH, bool DOT4>
inline void launch_gemv_soa_deep(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                 float * out, int M, int nblk, hipStream_t s) {
    switch (deep_rows_for(M)) {                       // the table, applied
        case 1:  launch_gemv_soa_deep_rows<BATCH, DOT4, 1>(Wq, Wd, Aq, Ad, out, M, nblk, s); break;
        case 2:  launch_gemv_soa_deep_rows<BATCH, DOT4, 2>(Wq, Wd, Aq, Ad, out, M, nblk, s); break;
        default: launch_gemv_soa_deep_rows<BATCH, DOT4, 4>(Wq, Wd, Aq, Ad, out, M, nblk, s); break;
    }
}

// Deep + split-K: `part` holds KSPLIT * BATCH * M floats, then the same reduce as the other split.
// LPR (R116) is the depth knob as in `launch_gemv_soa_deep_rows`.  R117 changed what KSPLIT splits: each
// split now stages and walks a *contiguous* `nblk/KSPLIT`-block slice of the row, so the LDS falls with
// KSPLIT instead of staying at BATCH*nblk*36 -- which is the whole point for the deep, few-row shapes
// (260 rows x 8192 is 72 KB at depth 8 without a split, i.e. it cannot run at all; 8 splits x 32 blocks is
// 9 KB and 8x the blocks).
// R119: the first version of this `break`ed out of the loop as soon as one split did not fit the LDS, which
// is backwards -- the LDS *falls* as the split grows (each split stages nblk/k blocks), so the only splits
// that fit are the large ones.  For the 260-row x 8192 shapes (BATCH 8, nblk 256) k = 2 is 36.9 KB and the
// loop stopped there: the split never ran on the shapes it was written for, and the arm R117 measured as
// "slower" was the router's, not the hyper-connection's.
inline int gemv_split_for(int M, int nblk, int BATCH, int maxsplit = 16) {
    int best = 0;
    for (int k = 2; k <= maxsplit; k *= 2) {
        if (nblk % k) continue;
        const size_t lds = (size_t)BATCH * (size_t)(nblk / k) * 36u;
        if (lds > 21845u) continue;               // 3 blocks a CU, which is where the deep arm wins
        int bx = (M + 31) / 32;
        if (bx < 1) bx = 1;
        if (bx > 240) bx = 240;
        if ((size_t)bx * k > 720u) continue;      // past 12 blocks a CU the split only adds partials
        best = k;
    }
    return best;
}

template <int BATCH, bool DOT4, int KSPLIT, int LPR = WAVE>
inline void launch_gemv_soa_deep_split(const void * Wq, const void * Wd, const void * Aq,
                                       const void * Ad, float * part, float * out, int M, int nblk,
                                       hipStream_t s) {
    if (!gemv_soa_deep_ok(nblk) || KSPLIT < 2 || (nblk % KSPLIT)) {
        fprintf(stderr, "gemv_soa_deep_split: nblk %d KSPLIT %d\n", nblk, KSPLIT);
        abort();
    }
    const size_t lds = (size_t)BATCH * (size_t)(nblk / KSPLIT) * 36u;
    constexpr int NT = (LPR == WAVE || LPR <= 8) ? 256 : 512;
    constexpr int RPW = WAVE / LPR;
    const int nwave = NT / WAVE;
    int bx = (M + nwave * RPW - 1) / (nwave * RPW);
    if (bx < 1) bx = 1;
    if (bx > 240) bx = 240;
    if constexpr (LPR == WAVE) bx = gemv_blocks(M, 4);
    k_gemv_q8s_deep<BATCH, DOT4, KSPLIT, 1, LPR><<<bx * KSPLIT, NT, lds, s>>>(
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, part, M, nblk);
    const int threads = 128;
    const int n = BATCH * M;
    k_reduce_splitk<BATCH, KSPLIT><<<(n + threads - 1) / threads, threads, 0, s>>>(part, out, M);
}

// R131: batched split-K for a chunk deeper than 32 tokens.  The 260 x 8192 mixers used to issue one
// split+reduce pair per 32-token subtile (8 reduces a projection at chunk 256); here all subtiles write
// their `(split, token, row)` partials into one buffer and a single reduce kernel sums them in the same
// per-output `s=0..KSPLIT-1` order, so the arithmetic is bit-identical and 7 launches per projection go.
template <int BATCH, bool DOT4, int KSPLIT, int LPR>
inline void launch_gemv_soa_deep_split_kernel_only(const void * Wq, const void * Wd, const void * Aq,
                                                   const void * Ad, float * part, int M, int nblk,
                                                   hipStream_t s) {
    if (!gemv_soa_deep_ok(nblk) || KSPLIT < 2 || (nblk % KSPLIT)) {
        fprintf(stderr, "gemv_soa_deep_split: nblk %d KSPLIT %d\n", nblk, KSPLIT);
        abort();
    }
    const size_t lds = (size_t)BATCH * (size_t)(nblk / KSPLIT) * 36u;
    constexpr int NT = (LPR == WAVE || LPR <= 8) ? 256 : 512;
    constexpr int RPW = WAVE / LPR;
    const int nwave = NT / WAVE;
    int bx = (M + nwave * RPW - 1) / (nwave * RPW);
    if (bx < 1) bx = 1;
    if (bx > 240) bx = 240;
    if constexpr (LPR == WAVE) bx = gemv_blocks(M, 4);
    k_gemv_q8s_deep<BATCH, DOT4, KSPLIT, 1, LPR><<<bx * KSPLIT, NT, lds, s>>>(
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, part, M, nblk);
}

template <int KSPLIT>
__global__ void k_reduce_splitk_chunks(const float * __restrict__ part, float * __restrict__ out,
                                       int M, int nt) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= nt * M) return;
    const int t = i / M, row = i - t * M;
    const int ch = t >> 5, tt = t & 31;
    const float * p = part + ((size_t)ch * KSPLIT + 0) * (size_t)32 * M + (size_t)tt * M + row;
    float v = 0.f;
#pragma unroll
    for (int s = 0; s < KSPLIT; ++s) v += p[(size_t)s * 32 * M];
    out[i] = v;
}

inline void launch_gemv_soa_deep_split_batched(const void * Wq, const void * Wd, const int8_t * Aq,
                                               const __half * Ad, float * part, float * out, int M,
                                               int nblk, int BATCH, int ks, hipStream_t s) {
    const size_t chunk_elems = (size_t)ks * 32 * (size_t)M;
    for (int t0 = 0; t0 < BATCH; t0 += 32) {
        float * pch = part + (size_t)(t0 / 32) * chunk_elems;
        const int8_t * aqt = Aq + (size_t)t0 * nblk * 32;
        const __half * adt = Ad + (size_t)t0 * nblk;
        switch (ks) {
            case 16: launch_gemv_soa_deep_split_kernel_only<32, true, 16, 8>(Wq, Wd, aqt, adt, pch, M, nblk, s); break;
            case 8:  launch_gemv_soa_deep_split_kernel_only<32, true, 8, 8>(Wq, Wd, aqt, adt, pch, M, nblk, s); break;
            case 4:  launch_gemv_soa_deep_split_kernel_only<32, true, 4, 8>(Wq, Wd, aqt, adt, pch, M, nblk, s); break;
            default: launch_gemv_soa_deep_split_kernel_only<32, true, 2, 8>(Wq, Wd, aqt, adt, pch, M, nblk, s); break;
        }
    }
    const int threads = 128, n = BATCH * M;
    const int grid = (n + threads - 1) / threads;
    switch (ks) {
        case 16: k_reduce_splitk_chunks<16><<<grid, threads, 0, s>>>(part, out, M, BATCH); break;
        case 8:  k_reduce_splitk_chunks<8><<<grid, threads, 0, s>>>(part, out, M, BATCH); break;
        case 4:  k_reduce_splitk_chunks<4><<<grid, threads, 0, s>>>(part, out, M, BATCH); break;
        default: k_reduce_splitk_chunks<2><<<grid, threads, 0, s>>>(part, out, M, BATCH); break;
    }
}

// the same, with the split chosen at runtime from `gemv_split_for`
inline void launch_gemv_soa_deep_split_any(const void * Wq, const void * Wd, const void * Aq,
                                          const void * Ad, float * part, float * out, int M, int nblk,
                                          int BATCH, int ksplit, hipStream_t s) {
#define GFX906_QWEN4_SPLIT_CASE(KS)                                                                        \
    if (BATCH == 32) return launch_gemv_soa_deep_split<32, true, KS, 8>(Wq, Wd, Aq, Ad, part, out, M, nblk, s); \
    if (BATCH == 16) return launch_gemv_soa_deep_split<16, true, KS, 8>(Wq, Wd, Aq, Ad, part, out, M, nblk, s); \
    if (BATCH == 8)  return launch_gemv_soa_deep_split<8, true, KS, 8>(Wq, Wd, Aq, Ad, part, out, M, nblk, s); \
    if (BATCH == 4)  return launch_gemv_soa_deep_split<4, true, KS, 8>(Wq, Wd, Aq, Ad, part, out, M, nblk, s); \
    if (BATCH == 2)  return launch_gemv_soa_deep_split<2, true, KS, 8>(Wq, Wd, Aq, Ad, part, out, M, nblk, s); \
    return launch_gemv_soa_deep_split<1, true, KS, 8>(Wq, Wd, Aq, Ad, part, out, M, nblk, s);
    switch (ksplit) {
        case 16: GFX906_QWEN4_SPLIT_CASE(16)
        case 8:  GFX906_QWEN4_SPLIT_CASE(8)
        case 4:  GFX906_QWEN4_SPLIT_CASE(4)
        default: GFX906_QWEN4_SPLIT_CASE(2)
    }
#undef GFX906_QWEN4_SPLIT_CASE
}

// One entry point for any row length, which is what a runner wants: the register-resident kernel
// when the row fits its two slots (nblk <= 128, i.e. K <= 4096), the LDS-staged deep one above.
// 28.9% of this model's dense bytes take the second path (R34).
// The three regimes, picked by nblk alone (each boundary is a measurement):
//   1..16    narrow: LPR 16, four rows per wave (K=320: 229 -> 596-607 GB/s, R43)
//   17..32   narrow: LPR 32, two rows per wave  (K=640: 273 -> 397, R43)
//   ..128    the register-resident lane-per-block kernel (R5/R38)
//   above    the deep kernel, row in LDS (R34/R37)
template <int BATCH, bool DOT4>
inline void launch_gemv_soa_any(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                float * out, int M, int nblk, hipStream_t s) {
    if (nblk <= 16)       launch_gemv_soa_narrow<BATCH, 16>(Wq, Wd, Aq, Ad, out, M, nblk, s);
    else if (nblk <= 32)  launch_gemv_soa_narrow<BATCH, 32>(Wq, Wd, Aq, Ad, out, M, nblk, s);
    // R108: a *short* row count is ramp-bound, not bandwidth-bound, and the deep arm (activation staged in
    // LDS, one row a wave, so fewer blocks with a longer serial run each) is 1.20x at 256 rows and 1.06x at
    // 512 while being 0.83x at 2048 -- all three arms are **bit-identical** on every shape (measured in
    // `r30_levers`, max|d| = 0), so this is a dispatch choice, not an arithmetic one.  BATCH 1 only: the
    // batch arms were measured on the `soa` path and are left alone.
    else if (BATCH == 1 && M <= 512 && gemv_soa_deep_ok(nblk))
        launch_gemv_soa_deep<BATCH, DOT4>(Wq, Wd, Aq, Ad, out, M, nblk, s);
    // R159: M=2048, nblk=128 (ssm_out / wo, 40 launches a token) is 26.5 us on the register/SLOTS
    // kernel against 19.5 us on the LDS-staged deep arm (r59 microbench); same per-lane block order
    // and same butterfly reduction, verified bit-identical.
    else if (gemv_soa_ok(nblk) &&
             !(BATCH == 1 && M > 512 &&
               (nblk > 64 || (nblk == 64 && M <= 8192))))
        launch_gemv_soa<BATCH, DOT4>(Wq, Wd, Aq, Ad, out, M, nblk, s);
    else if (BATCH <= 1 || (size_t)BATCH * (size_t)nblk * 36u <= 65536u)
        launch_gemv_soa_deep<BATCH, DOT4>(Wq, Wd, Aq, Ad, out, M, nblk, s);
    else {
        // The deep arm stages BATCH activation rows in LDS (`BATCH*nblk*36` bytes) and gfx906 has 64 KB
        // of it: a launch that does not fit is an error the caller cannot see, and r29_batch measured it
        // as 5120 GB/s because the work simply did not happen.  Row at a time instead: still correct,
        // and the row is the only thing this arm ever amortises anyway.
        for (int t = 0; t < BATCH; ++t)
            launch_gemv_soa_deep<1, DOT4>(Wq, Wd, (const int8_t *)Aq + (size_t)t * nblk * 32,
                                          (const __half *)Ad + (size_t)t * nblk,
                                          out + (size_t)t * M, M, nblk, s);
    }
}


// Union launcher.  Row blocks sized so that blocks_x * nassign is at least one
// full GPU pass (60 CU x 4 SIMT), without over-subscribing past ~4 blocks/CU.
inline void launch_gemv_moe_union(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                  float * out, const int2 * assign, int rows, int nblk, int nassign,
                                  hipStream_t s) {
    if (!gemv_soa_ok(nblk)) { fprintf(stderr, "moe_union: nblk %d outside 1..%d\n", nblk, 2 * WAVE); abort(); }
    if (nassign < 1) { fprintf(stderr, "moe_union: nassign %d\n", nassign); abort(); }
    const int row_blocks = (rows + 3) / 4;
    int bx = (60 * 4) / nassign;
    if (bx < 1) bx = 1;
    if (bx > row_blocks) bx = row_blocks;
    dim3 grid(bx, nassign);
    k_gemv_moe_union<2><<<grid, 256, 0, s>>>(
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad,
        out, assign, rows, nblk);
}

// weight[a] may be a device buffer (router probabilities) -- same kernel.  R130: when the assignments
// are rank-major per token (nassign == ntok*KTOP) the tuple's rank sum is direct, with no scan over A.
inline void launch_moe_combine(const float * part, const float * weight, const int2 * assign,
                               float * out, int nassign, int rows, int ntok, hipStream_t s) {
    const int threads = 128;
    dim3 grid((rows + threads - 1) / threads, ntok);
    if (nassign == ntok * 8) {
        k_moe_combine_rank<8><<<grid, threads, 0, s>>>(part, weight, out, rows, ntok);
        return;
    }
    k_moe_combine<<<grid, threads, 0, s>>>(part, weight, assign, out, nassign, rows, ntok);
}

// The same sum, but as the consumer that was going to run anyway (residual add).
inline void launch_moe_ring1_add(const float * part, const float * weight, const int2 * assign,
                                 const float * residual, float * out,
                                 int nassign, int rows, int ntok, hipStream_t s) {
    const int threads = 128;
    dim3 grid((rows + threads - 1) / threads, ntok);
    k_moe_ring1_add<<<grid, threads, 0, s>>>(part, weight, assign, residual, out, nassign, rows, ntok);
}


// Fused down+combine: zeroes the accumulator, then one launch over all experts.
// Compare with launch_gemv_moe_union + launch_moe_combine (two dispatches and a
// nassign x rows scratch round-trip).
inline void launch_gemv_moe_down_fused(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                       float * out, const int2 * assign, const float * weight,
                                       int rows, int nblk, int nassign, int ntok, hipStream_t s) {
    if (!gemv_soa_ok(nblk)) { fprintf(stderr, "moe_down: nblk %d outside 1..%d\n", nblk, 2 * WAVE); abort(); }
    hipMemsetAsync(out, 0, sizeof(float) * (size_t)rows * ntok, s);
    const int row_blocks = (rows + 3) / 4;
    int bx = (60 * 4) / nassign;
    if (bx < 1) bx = 1;
    if (bx > row_blocks) bx = row_blocks;
    dim3 grid(bx, nassign);
    k_gemv_moe_down_fused<2><<<grid, 256, 0, s>>>(
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad,
        out, assign, weight, rows, nblk);
}


// Arithmetic ceiling probes: use launch_sdot_rate / launch_fma16_rate from a
// benchmark.  Each reports lane-MACs; divide by elapsed time outside.
inline void launch_sdot_rate(int blocks, int iters, int * sink, hipStream_t s) {
    k_sdot_rate<8><<<blocks, 256, 0, s>>>(iters, sink);
}

// Batch-tiled launcher.  LDS is BATCH*nblk*36 bytes; at batch 8 and nblk 80 that
// is 23 KB per block, so blocks per CU is capped at 2 rather than rounding up
// occupancy onto a shrinking shared-memory budget.
inline void launch_gemv_soa_batch(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                  float * out, int M, int nblk, int batch, hipStream_t s,
                                  int blocks_cap = 60 * 2, int threads = 0) {
    if (!gemv_soa_ok(nblk)) { fprintf(stderr, "gemv_soa_batch: nblk %d outside 1..%d\n", nblk, 2 * WAVE); abort(); }
    const size_t lds = (size_t)batch * nblk * 32 + (size_t)batch * nblk * sizeof(float);
    int bx = (M + 3) / 4;                     // row groups, 4 rows per wave
    if (bx > blocks_cap) bx = blocks_cap;
    // Threads per block: enough waves to cover the row groups, not more.  A wave
    // with no rows still pays the per-row prologue (both slots' weight loads), and
    // profiled at 512 threads on a 512-row shape that showed up as +9% VALU and
    // +32% LDS for 2x the waves.  Four waves of work per wave launched is where
    // the 512-thread config starts winning: measured better at 2560, 2304 and
    // 6144 rows, worse at 1280 and 512.
    if (threads == 0) threads = ((M + 3) / 4 >= 4 * bx) ? 512 : 256;
    if (bx < 1) bx = 1;
    // Same LDS per block no matter how many threads it has, so more threads per
    // block is free occupancy: 2 blocks/CU is the LDS limit, and 512 threads
    // makes those two blocks 16 waves instead of 8.
    switch (batch) {
        case 2: k_gemv_q8s_batch<2><<<bx, threads, lds, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        case 4: k_gemv_q8s_batch<4><<<bx, threads, lds, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        case 8: k_gemv_q8s_batch<8><<<bx, threads, lds, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        default: fprintf(stderr, "gemv_soa_batch: batch %d not instantiated (2, 4, 8)\n", batch); abort();
    }
}

// v2 launcher: same shape of call, payload-only LDS, so the default block cap is
// 60 * 3 (20 KB per block at batch 8 / nblk 80) and it can be pushed to 4 for
// smaller nblk.  Pass blocks_cap/threads explicitly when measuring.
inline void launch_gemv_soa_batch_v2(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                     float * out, int M, int nblk, int batch, hipStream_t s,
                                     int blocks_cap = 60 * 3, int threads = 0) {
    if (!gemv_soa_ok(nblk)) { fprintf(stderr, "gemv_soa_batch_v2: nblk %d outside 1..%d\n", nblk, 2 * WAVE); abort(); }
    const size_t lds = (size_t)batch * nblk * 32;
    int bx = (M + 3) / 4;
    if (bx > blocks_cap) bx = blocks_cap;
    if (threads == 0) threads = ((M + 3) / 4 >= 4 * bx) ? 512 : 256;
    if (bx < 1) bx = 1;
    switch (batch) {
        case 2: k_gemv_q8s_batch_v2<2><<<bx, threads, lds, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        case 4: k_gemv_q8s_batch_v2<4><<<bx, threads, lds, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        case 8: k_gemv_q8s_batch_v2<8><<<bx, threads, lds, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        default: fprintf(stderr, "gemv_soa_batch_v2: batch %d not instantiated (2, 4, 8)\n", batch); abort();
    }
}

// v3 launcher: 256 threads only (the launch_bounds the kernel was tuned with).
inline void launch_gemv_soa_batch_v3(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                     float * out, int M, int nblk, int batch, hipStream_t s,
                                     int blocks_cap = 60 * 2, int rows = 4) {
    if (!gemv_soa_ok(nblk)) { fprintf(stderr, "gemv_soa_batch_v3: nblk %d outside 1..%d\n", nblk, 2 * WAVE); abort(); }
    const size_t lds = (size_t)batch * nblk * 32 + (size_t)batch * nblk * sizeof(float);
    int bx = (M + rows - 1) / rows;
    if (bx > blocks_cap) bx = blocks_cap;
    if (bx < 1) bx = 1;
    switch (batch * 10 + rows) {
        case 22: k_gemv_q8s_batch_v3<2, 2><<<bx, 256, lds, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        case 28: k_gemv_q8s_batch_v3<2, 8><<<bx, 256, lds, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        case 42: k_gemv_q8s_batch_v3<4, 2><<<bx, 256, lds, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        case 48: k_gemv_q8s_batch_v3<4, 8><<<bx, 256, lds, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        case 82: k_gemv_q8s_batch_v3<8, 2><<<bx, 256, lds, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        case 88: k_gemv_q8s_batch_v3<8, 8><<<bx, 256, lds, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        case 24: k_gemv_q8s_batch_v3<2, 4><<<bx, 256, lds, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        case 44: k_gemv_q8s_batch_v3<4, 4><<<bx, 256, lds, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        case 84: k_gemv_q8s_batch_v3<8, 4><<<bx, 256, lds, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        default: fprintf(stderr, "gemv_soa_batch_v3: batch %d not instantiated (2, 4, 8)\n", batch); abort();
    }
}

// v4 launcher.  out is either the result (KSPLIT 1) or a scratch buffer of
// KSPLIT * BATCH * M floats; pass `reduce_out` to get the summed version.
inline void launch_gemv_row_lane(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                 float * out, float * reduce_out, int M, int nblk, int batch,
                                 int ksplit, hipStream_t s, int waves_per_block = 1) {
    const int rows_per_wave = WAVE;
    const int tiles = (M + rows_per_wave - 1) / rows_per_wave;
    // a K that does not divide evenly gets the largest split that fits, rather
    // than an abort: K=640 (expert down) has only 20 blocks.
    while (ksplit > 1 && (nblk % ksplit || nblk / ksplit < 2)) ksplit >>= 1;
    const int nb = nblk / ksplit;
    const int waves = tiles * ksplit;
    const int bx = (waves + waves_per_block - 1) / waves_per_block;
    const size_t lds = (size_t)batch * nb * 32 + (size_t)batch * nb * sizeof(float);
    const int threads = 64 * waves_per_block;
#define RL(B, K) k_gemv_row_lane<B, K><<<bx, threads, lds, s>>>((const int8_t *)Wq, (const __half *)Wd, \
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk)
    switch (batch * 100 + ksplit) {
        case 101: RL(1, 1); break;
        case 102: RL(1, 2); break;
        case 104: RL(1, 4); break;
        case 108: RL(1, 8); break;
        case 116: RL(1, 16); break;
        case 132: RL(1, 32); break;
        case 201: RL(2, 1); break;
        case 202: RL(2, 2); break;
        case 204: RL(2, 4); break;
        case 208: RL(2, 8); break;
        case 216: RL(2, 16); break;
        case 232: RL(2, 32); break;
        case 401: RL(4, 1); break;
        case 402: RL(4, 2); break;
        case 404: RL(4, 4); break;
        case 408: RL(4, 8); break;
        case 416: RL(4, 16); break;
        case 432: RL(4, 32); break;
        case 801: RL(8, 1); break;
        case 802: RL(8, 2); break;
        case 804: RL(8, 4); break;
        case 808: RL(8, 8); break;
        case 816: RL(8, 16); break;
        case 832: RL(8, 32); break;
        default: fprintf(stderr, "row_lane: batch %d split %d not instantiated\n", batch, ksplit); abort();
    }
#undef RL
    if (ksplit > 1) {
        if (!reduce_out) { fprintf(stderr, "row_lane: split %d needs a reduce buffer\n", ksplit); abort(); }
        const int n = batch * M;
        const int rbx = (n + 255) / 256;
        switch (batch * 100 + ksplit) {
            case 102: k_reduce_splitk<1, 2><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 104: k_reduce_splitk<1, 4><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 108: k_reduce_splitk<1, 8><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 116: k_reduce_splitk<1, 16><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 132: k_reduce_splitk<1, 32><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 202: k_reduce_splitk<2, 2><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 204: k_reduce_splitk<2, 4><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 208: k_reduce_splitk<2, 8><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 216: k_reduce_splitk<2, 16><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 232: k_reduce_splitk<2, 32><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 402: k_reduce_splitk<4, 2><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 404: k_reduce_splitk<4, 4><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 408: k_reduce_splitk<4, 8><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 416: k_reduce_splitk<4, 16><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 432: k_reduce_splitk<4, 32><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 802: k_reduce_splitk<8, 2><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 804: k_reduce_splitk<8, 4><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 808: k_reduce_splitk<8, 8><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 816: k_reduce_splitk<8, 16><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            case 832: k_reduce_splitk<8, 32><<<rbx, 256, 0, s>>>(out, reduce_out, M); break;
            default: break;
        }
    }
}

// v6 launcher: same LDS footprint and block cap as v3 (it is v3 plus a packed
// tail), the FULL/TAILC pair chosen from nblk so that
//     64 * FULL + 64 (the tail's lane budget) covers nblk with the fewest
//     dots per (row, token): 8*FULL + TAILC.
inline void launch_gemv_soa_batch_v6(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                     float * out, int M, int nblk, int batch, hipStream_t s,
                                     int blocks_cap = 60 * 2) {
    if (!gemv_soa_ok(nblk)) { fprintf(stderr, "gemv_soa_batch_v6: nblk %d outside 1..%d\n", nblk, 2 * WAVE); abort(); }
    const size_t lds = (size_t)batch * nblk * 32 + (size_t)batch * nblk * sizeof(float);
    int bx = (M + 3) / 4;
    if (bx > blocks_cap) bx = blocks_cap;
    if (bx < 1) bx = 1;
    const int tc = tail_chunk(nblk);
    const int full = tc ? nblk / WAVE                       // whole slots + packed tail
                        : (nblk + WAVE - 1) / WAVE;         // whole slots, last one guarded
    if (full > 2 || (full == 0 && tc == 0)) {
        fprintf(stderr, "gemv_soa_batch_v6: nblk %d has no packing (full %d tail %d)\n", nblk, full, tc);
        abort();
    }
#define V6(B, F, T, R) k_gemv_q8s_batch_v6<B, F, T, R><<<bx, 256, lds, s>>>( \
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out, M, nblk)
#define V6_T(B, F, T) V6(B, F, T, 4)
#define V6_FT(B) do { \
        switch (full * 10 + tc) { \
            case  1: V6_T(B, 0, 1); break; \
            case  2: V6_T(B, 0, 2); break; \
            case  4: V6_T(B, 0, 4); break; \
            case 10: V6_T(B, 1, 0); break; \
            case 11: V6_T(B, 1, 1); break; \
            case 12: V6_T(B, 1, 2); break; \
            case 14: V6_T(B, 1, 4); break; \
            case 20: V6_T(B, 2, 0); break; \
            default: \
                fprintf(stderr, "gemv_soa_batch_v6: nblk %d (full %d tail %d) not instantiated\n", \
                        nblk, full, tc); \
                abort(); \
        } } while (0)
    switch (batch) {
        case 2: V6_FT(2); break;
        case 4: V6_FT(4); break;
        case 8: V6_FT(8); break;
        default: fprintf(stderr, "gemv_soa_batch_v6: batch %d not instantiated (2, 4, 8)\n", batch); abort();
    }
#undef V6_FT
#undef V6_T
#undef V6
}

// v7 launcher: LPR from row_split(nblk), BPL = ceil(nblk / LPR).  Same LDS
// footprint and block cap as v3/v6; rows per wave is 64 / LPR, so the block cap
// is in blocks of 4 waves as usual.
inline void launch_gemv_soa_batch_v7(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                     float * out, int M, int nblk, int batch, hipStream_t s,
                                     int blocks_cap = 60 * 2, int lpr_force = 0) {
    if (!gemv_soa_ok(nblk)) { fprintf(stderr, "gemv_soa_batch_v7: nblk %d outside 1..%d\n", nblk, 2 * WAVE); abort(); }
    const int lpr = lpr_force ? lpr_force : row_split(nblk);
    const int bpl = (nblk + lpr - 1) / lpr;
    if (bpl > 5) { fprintf(stderr, "gemv_soa_batch_v7: nblk %d lpr %d needs bpl %d\n", nblk, lpr, bpl); abort(); }
    const int rw = WAVE / lpr;
    const size_t lds = (size_t)batch * nblk * 32 + (size_t)batch * nblk * sizeof(float);
    int bx = (M + rw - 1) / rw;          // row groups (rw rows per wave)
    if (bx > blocks_cap) bx = blocks_cap;
    if (bx < 1) bx = 1;
    // 256 threads per block, i.e. 4 waves: with 2 blocks per CU that is 8 waves, 2
    // per SIMD.  512 threads would double it, but the kernel is declared
    // __launch_bounds__(256, 2) and launching outside that is UB (R8: it gives a
    // wrong answer, which is how this was found).
#define V7(B, L, P) k_gemv_q8s_batch_v7<B, L, P><<<bx, 256, lds, s>>>( \
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out, M, nblk)
#define V7_P(B, L) do { \
        switch (bpl) { \
            case 1: V7(B, L, 1); break; \
            case 2: V7(B, L, 2); break; \
            case 3: V7(B, L, 3); break; \
            case 4: V7(B, L, 4); break; \
            case 5: V7(B, L, 5); break; \
            default: fprintf(stderr, "gemv_soa_batch_v7: nblk %d bpl %d not instantiated\n", nblk, bpl); \
                     abort(); \
        } } while (0)
#define V7_L(B) do { \
        switch (lpr) { \
            case 4: V7_P(B, 4); break; \
            case 8: V7_P(B, 8); break; \
            case 16: V7_P(B, 16); break; \
            default: V7_P(B, 32); break; \
        } } while (0)
    switch (batch) {
        case 2: V7_L(2); break;
        case 4: V7_L(4); break;
        case 8: V7_L(8); break;
        default: fprintf(stderr, "gemv_soa_batch_v7: batch %d not instantiated (2, 4, 8)\n", batch); abort();
    }
#undef V7_L
#undef V7_P
#undef V7
}

#ifdef GFX906_QWEN4_ABLATION
// The R8 ablation arms.  Each one is a real instantiation of v7 with a piece
// removed, so the pieces can be timed separately instead of argued about:
//   1 = no cross-lane reduction, 2 = activation from a register constant (no LDS
//   read), 4 = weights from a register constant (no DRAM read of the weights).
// They compute the wrong answer by construction, so they are behind a build flag
// that only bench/r3_focus.hip sets.  Timing them is what produced the R8 table.
inline void launch_gemv_soa_batch_v7_abl(const void * Wq, const void * Wd, const void * Aq,
                                         const void * Ad, float * out, int M, int nblk, int batch,
                                         hipStream_t s, int abl, int blocks_cap = 60 * 2) {
    if (!gemv_soa_ok(nblk)) { fprintf(stderr, "gemv_soa_batch_v7_abl: nblk %d outside 1..%d\n", nblk, 2 * WAVE); abort(); }
    const int lpr = row_split(nblk);
    const int bpl = (nblk + lpr - 1) / lpr;
    const int rw = WAVE / lpr;
    const size_t lds = (size_t)batch * nblk * 32 + (size_t)batch * nblk * sizeof(float);
    int bx = (M + rw - 1) / rw;
    if (bx > blocks_cap) bx = blocks_cap;
    if (bx < 1) bx = 1;
#define V7A(B, L, P, A) k_gemv_q8s_batch_v7<B, L, P, A><<<bx, 256, lds, s>>>( \
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out, M, nblk)
#define V7A_P(B, L) do { \
        switch (bpl) { \
            case 1: V7A(B, L, 1, 0); break; \
            case 2: V7A(B, L, 2, 0); break; \
            case 3: V7A(B, L, 3, 0); break; \
            case 4: V7A(B, L, 4, 0); break; \
            default: V7A(B, L, 5, 0); break; \
        } } while (0)
#define V7A_B(B) do { \
        switch (abl) { \
            case 1: k_gemv_q8s_batch_v7<B, 32, 3, 1><<<bx, 256, lds, s>>>((const int8_t *)Wq, \
                (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break; \
            case 2: k_gemv_q8s_batch_v7<B, 32, 3, 2><<<bx, 256, lds, s>>>((const int8_t *)Wq, \
                (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break; \
            case 4: k_gemv_q8s_batch_v7<B, 32, 3, 4><<<bx, 256, lds, s>>>((const int8_t *)Wq, \
                (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break; \
            case 7: k_gemv_q8s_batch_v7<B, 32, 3, 7><<<bx, 256, lds, s>>>((const int8_t *)Wq, \
                (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break; \
            default: V7A_P(B, 32); break; \
        } } while (0)
    switch (batch) {
        case 4: V7A_B(4); break;
        case 8: V7A_B(8); break;
        default: fprintf(stderr, "gemv_soa_batch_v7_abl: batch %d (use 4 or 8)\n", batch); abort();
    }
#undef V7A_B
#undef V7A_P
#undef V7A
}
#endif  // GFX906_QWEN4_ABLATION

// v5 launcher: no dynamic LDS at all, so occupancy is VGPR/LDS-free; the block
// cap is the row-group count (2 blocks per CU keeps the launch_bounds honest).
inline void launch_gemv_soa_batch_v5(const void * Wq, const void * Wd, const void * Aq, const void * Ad,
                                     float * out, int M, int nblk, int batch, hipStream_t s,
                                     int blocks_cap = 60 * 2) {
    if (!gemv_soa_ok(nblk)) { fprintf(stderr, "gemv_soa_batch_v5: nblk %d outside 1..%d\n", nblk, 2 * WAVE); abort(); }
    int bx = (M + 3) / 4;
    if (bx > blocks_cap) bx = blocks_cap;
    if (bx < 1) bx = 1;
    switch (batch) {
        case 2: k_gemv_q8s_batch_v5<2><<<bx, 256, 0, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        case 4: k_gemv_q8s_batch_v5<4><<<bx, 256, 0, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        case 8: k_gemv_q8s_batch_v5<8><<<bx, 256, 0, s>>>((const int8_t *)Wq, (const __half *)Wd,
                    (const int8_t *)Aq, (const __half *)Ad, out, M, nblk); break;
        default: fprintf(stderr, "gemv_soa_batch_v5: batch %d not instantiated (2, 4, 8)\n", batch); abort();
    }
}

} // namespace gfx906_qwen4
