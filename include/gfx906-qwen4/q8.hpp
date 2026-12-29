// Q8_0 block formats, shared by host and device.
//
// Layout matches llama.cpp so existing GGUF checkpoints can be consumed without
// transcoding: 32 int8 values plus one fp16 scale.  The *_x4 form interleaves
// four consecutive blocks so a lane reads 136 contiguous bytes instead of four
// 34-byte records, which is what the dp4a kernels want.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <hip/hip_fp16.h>

namespace gfx906_qwen4 {

constexpr int QK8_0 = 32;

struct alignas(2) q8_block {
    __half d;              // scale
    int8_t qs[QK8_0];      // quantised values
};
static_assert(sizeof(q8_block) == 34, "q8_block must stay 34 bytes (GGUF layout)");

struct alignas(8) q8_block_x4 {
    __half d[4];
    // alignas(8) is load-bearing, not cosmetic: qs starts at byte offset 8, and
    // without the hint LLVM cannot prove it, so every int2 group load is
    // scalarised into two dword loads (measured: 34 loads per 136-byte record
    // instead of 17).  136 is a multiple of 8, so the array stride keeps it.
    alignas(8) int8_t qs[4][QK8_0];   // 136 bytes
};
static_assert(sizeof(q8_block_x4) == 136, "q8_block_x4 must stay 136 bytes");

// ------------------------------------------------------------------ host side
inline void quantize_q8(const float * x, q8_block * out, size_t n) {
    const size_t nblk = n / QK8_0;
    for (size_t b = 0; b < nblk; ++b) {
        const float * src = x + b * QK8_0;
        float amax = 0.f;
        for (int i = 0; i < QK8_0; ++i) amax = fmaxf(amax, fabsf(src[i]));
        const float d = amax / 127.f;
        const float inv = d != 0.f ? 1.f / d : 0.f;
        out[b].d = __float2half(d);
        for (int i = 0; i < QK8_0; ++i)
            out[b].qs[i] = (int8_t)lrintf(src[i] * inv);
    }
}

// Reference: one row of q8 weights dotted with one q8 activation vector.
inline float dot_q8_q8_ref(const q8_block * w, const q8_block * a, size_t nblk) {
    float acc = 0.f;
    for (size_t b = 0; b < nblk; ++b) {
        int32_t isum = 0;
        for (int i = 0; i < QK8_0; ++i) isum += (int32_t)w[b].qs[i] * (int32_t)a[b].qs[i];
        acc += (float)__half2float(w[b].d) * (float)__half2float(a[b].d) * (float)isum;
    }
    return acc;
}


// ------------------------------------------------------- kernel-native layout
// GGUF stores q8_0 as 34-byte records (fp16 scale then 32 int8).  That layout is
// wrong for a GEMV on gfx906: the payload starts at byte offset 2, so no legal
// vector load exists, and mapping one record per lane makes every load
// instruction straddle 17 cache lines.  Measured cost of the alternative
// (136-byte 4-block interleave, qs at offset 8): 142-395 GB/s of a 790 GB/s
// stream, because a wave then uses only ngrp of 64 lanes.
//
// At model load each tensor is repacked into SoA, once, per tensor:
//     qs[row][blk][32]   int8, 32-byte aligned, blocks contiguous per row
//     d [row][blk]       fp16
// One 32-value block is then one aligned 32-byte read plus one scale, and a
// lane-per-block mapping keeps all 64 lanes busy: a wave reads 2 KB contiguous
// per instruction.  GGUF files are untouched, so checkpoints stay portable.
// Pack one row into SoA.  Chunked at 256 blocks (8192 values) so any row length works: the scratch
// used to be a fixed 256-block local and the function returned silently past it, which quietly
// dropped 193 of this model's 10240-wide BF16 tensors out of every load-path measurement (R33).
inline void pack_q8_soa_row(const float * x, int8_t * qs, __half * d, int n) {
    const int nblk = n / QK8_0;
    q8_block tmp[256];
    for (int base = 0; base < nblk; base += 256) {
        const int cnt = std::min(256, nblk - base);
        quantize_q8(x + (size_t)base * QK8_0, tmp, (size_t)cnt * QK8_0);
        for (int b = 0; b < cnt; ++b) {
            for (int i = 0; i < QK8_0; ++i) qs[(size_t)(base + b) * QK8_0 + i] = tmp[b].qs[i];
            d[base + b] = tmp[b].d;
        }
    }
}

// Reference in SoA terms: one row of weights dotted with one activation vector.
inline float dot_q8_soa_ref(const int8_t * wq, const __half * wd,
                            const int8_t * aq, const __half * ad, int nblk) {
    float acc = 0.f;
    for (int b = 0; b < nblk; ++b) {
        int32_t isum = 0;
        for (int i = 0; i < QK8_0; ++i)
            isum += (int32_t)wq[b * QK8_0 + i] * (int32_t)aq[b * QK8_0 + i];
        acc += (float)__half2float(wd[b]) * (float)__half2float(ad[b]) * (float)isum;
    }
    return acc;
}

// bytes a SoA row occupies, and the alignment the kernel relies on
inline size_t q8_soa_row_bytes(int n) { return (size_t)(n / QK8_0) * QK8_0; }
inline constexpr int Q8_SOA_ALIGN = 32;

// R120: the MoE union GEMV's `grid.x`.  Every union kernel walks its rows with a *strided* loop
// (`r0 += gridDim.x * NGRP * ROWS`), so `bx` is a schedule and not a result -- any value computes every
// row exactly once, which is what makes this a one-line change per format.
//
// The old rule (`240 / nassign`, 60 CUs x 4 blocks) was tuned where it was measured: nassign = 8, i.e. the
// decode path, where the best of R85's nine arms was 240 blocks of 4 rows/iter.  A prefill chunk is
// nassign = 8 x the chunk (64 at chunk 8, and the expert-grouping plan wants more), and there the same
// rule asks for **3** blocks a row group -- `bench/r28_union` measures that at **341 GB/s against 499** for
// twice the budget (65.3 us against 84.5 for 28.8 MB), because more blocks is more memory-level
// parallelism when every block reads a different expert's slab.  R120 doubled the budget once nassign was
// past the depth the old rule was measured at (see the R126 note below), which leaves the decode arms
// (nassign <= 8) exactly where they were.
// R126: the budget is a flat 480 blocks up to nassign 64 and then **seven blocks an assignment**, because a
// flat cap collapses `bx` as the chunk grows: at nassign 256 (chunk 32) 480/256 asks for **one** block a row
// group and measures **277 tok/s against 295-298** for bx 3-12 (3664-token prompt, interleaved pairs) -- a
// cliff, not a slope.  bx 7 is the top of the chunk-16 curve too (284 against 278 at bx 3 and 278 at bx 15).
// The decode arms (nassign <= 8) keep R85's 240 blocks untouched.
// R126 probe: `> 0` overrides the block budget above (the whole grid is `cap` blocks, spread over
// `nassign` assignment rows).  Set from `GFX906_QWEN4_UNION_CAP`; 0 keeps the shipped rule.
inline int moe_union_cap = 0;
inline int moe_group_bx = 0;            // R129: block rows per expert slot in the grouped union (0 = default)
inline int moe_group_ng_max = 0;        // R131: host upper bound on group count (grid.y), G=4
inline int moe_group_ng_max8 = 0;       // R138: same bound for the G=8 descriptor list
// R138: per-format assignments a grouped CTA keeps in registers/LDS.  IQ3_S wins at G=8 (staged LDS,
// stride 12 ints); IQ2_S and IQ2_XXS win at G=4 (staged LDS, SoA int4); IQ2_XS/IQ3_XXS tie at G=4/G=8
// in the mixed profile and use G=4 (staged LDS, stride 12 ints) with the smaller LDS footprint.
inline int moe_group_g_iq3s = 8;
inline int moe_group_g_iq2s = 4;
inline int moe_group_g_iq2xxs = 4;
inline int moe_group_g_iq2xs = 4;
inline int moe_group_g_iq3xxs = 4;

inline int moe_union_bx(int rows, int nassign, int rows_per_iter = 4, int ngrp = 1) {
    const int n = nassign > 0 ? nassign : 1;
    const int cap = moe_union_cap > 0 ? moe_union_cap : (nassign >= 32 ? (7 * n > 480 ? 7 * n : 480) : 240);
    int bx = cap / n;
    // R159: a block covers ngrp groups x rows_per_iter rows per stride; do not launch row blocks that
    // have no rows at all (they would still build the format's shared dequant tables and stage the
    // activation).  At nassign 8 the old cap launched 30 blocks for the IQ3_S down shape where the
    // LPR=8 kernel has NGRP=32 and only 16 blocks carry work: 26.7 us -> 16.4 us in the union bench.
    const int row_blocks = (rows + rows_per_iter - 1) / rows_per_iter;
    const int work_blocks = (rows + rows_per_iter * ngrp - 1) / (rows_per_iter * ngrp);
    if (bx < 1) bx = 1;
    if (bx > row_blocks) bx = row_blocks;
    if (bx > work_blocks) bx = work_blocks;
    if (bx < 1) bx = 1;
    return bx;
}

// R136: the grouped MoE kernel wants fewer row blocks than the ungrouped union rule gives at large
// chunks (2-3 blocks a group cut ~100 ms on the register kernels).  R139: the staged-LDS kernels
// have ~60 VGPRs (4 CTAs/CU where LDS fits) and can use 8 row blocks a group; measured over the
// 3664-token prompt at chunk 256/128/64/32/16/8, bx=8 beats the R136 per-format defaults in every
// case (chunk 8 249 -> 285 tok/s, 64 743 -> 775, 256 0.5-0.6% faster).  The old dflt/small_def
// arguments are kept for the `GFX906_QWEN4_GROUP_BX` override and call-site compatibility.
inline int moe_group_bx_pick(int rows, int nassign, int dflt, int small_def = 0) {
    (void)nassign; (void)dflt; (void)small_def;
    if (moe_group_bx > 0) return moe_group_bx;
    const int row_blocks = (rows + 3) / 4;
    return row_blocks < 8 ? row_blocks : 8;
}

} // namespace gfx906_qwen4
