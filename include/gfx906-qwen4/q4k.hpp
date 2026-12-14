// Q4_K: the pack Mini actually ships (UD-Q4_K_XL), read natively.
//
// R15 is the reason this exists: our Q8 SoA repack is 1.0625 B/value against Q4_K's
// 0.5625, so repacking an expert doubles both the arena (slots) and the tier's movement
// (17 ms -> 41 ms per token at 0.86 hit).  The expert GEMV has to decode the pack.
//
// Layout is llama.cpp's, unchanged, so the GGUF is read in place (see
// engine/third_party/strata-llama/ggml/src/ggml-common.h and ggml-quants.c):
//
//   block_q4_K:  __half d, __half dmin, uint8_t scales[12], uint8_t qs[128]   = 144 B
//                256 values per block, 0.5625 B/value
//   scales[12]:  8 six-bit scales and 8 six-bit mins, packed (get_scale_min_k4)
//   qs[128]:     256 nibbles; for sub-block j of 32 values, the nibbles come from
//                qs[(j/2)*32 .. +32], low half for even j, high half for odd j
//
// Dequantisation is, for sub-block j:  v = d * sc_j * q - dmin * m_j
//
// and the dot against a Q8 activation with its own per-32-block scale ad_j is
//
//   sum_j ad_j * [ d*sc_j * sum_i q_i a_i  -  dmin*m_j * sum_i a_i ]
//
// i.e. one int8 dot per 32 values (V_DOT4, `q` is 0..15 and fits int8) plus a scalar
// correction that needs only the *activation's* per-block sum -- which does not depend
// on the row, so it is computed per block and reused for every row.
//
// Include *after* kernels/q8_gemv.hip: the device half uses WAVE and wave_sum from there.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include "gfx906-qwen4/q8.hpp"

namespace gfx906_qwen4 {

constexpr int QK_K = 256;                 // super-block size
constexpr int K_SCALE_SIZE = 12;
constexpr int Q4K_SUB = 32;               // sub-block: one Q8 block, one lane

struct alignas(2) q4k_block {
    __half d;
    __half dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(q4k_block) == 144, "q4k_block must stay 144 bytes (GGUF layout)");

// six-bit scale and min of sub-block j (0..7) -- llama.cpp's get_scale_min_k4.
// __host__ __device__: the kernel needs it and so does the reference.
__host__ __device__ inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

// ---------------------------------------------------------------- host side

// Host-side packer for the benches: one 6-bit scale/min quantiser over 32-value sub-blocks.
// Not llama.cpp's iterative one -- the benches are about layout and decode cost, and the
// references dequantise whatever is in the block, so any valid block works.  Fixing the
// *format* is what matters, not the quantiser's quality.
//
// The 6-bit sub-block scale and min are 63 (max) here, so the super-block d/dmin carry the
// range: dequant is d*63*q - dmin*63, hence the /63.  (Getting this wrong is why R16's first
// run reported the two packs "agreeing to 4.5e+01" -- the format was right, the quantiser was
// not.)
inline void pack_q4k_rows(const float * x, q4k_block * out, int nsuper) {
    for (int sb = 0; sb < nsuper; ++sb) {
        q4k_block & blk = out[sb];
        float amax = 0.f, amin = 0.f;
        for (int j = 0; j < QK_K; ++j) {
            amax = std::max(amax, x[sb * QK_K + j]);
            amin = std::min(amin, x[sb * QK_K + j]);
        }
        const float d = (amax - amin) / (15.f * 63.f), dm = -amin / 63.f;
        blk.d = __float2half(d != 0.f ? d : 1.f);
        blk.dmin = __float2half(dm);
        const float deq = d * 63.f, meq = dm * 63.f;
        // Every sub-block gets sc = m = 63, and 63 is six bits: sub-blocks 0..3 keep theirs in the
        // low 6 bits of scales[j]/scales[j+4], sub-blocks 4..7 keep the low 4 bits there and the
        // top 2 in the top 2 bits of scales[j-4]/scales[j].  Writing those twelve bytes as 0xFF is
        // the only encoding that decodes to 63 on *both* paths -- the old 63 / (63|(3<<6)|(3<<4))
        // pair left the top 2 bits clear, so get_scale_min_k4 returned 15 for sub-blocks 4..7 and
        // half of every packed row was quantised with a step 4.2x too coarse (R52).
        std::fill(blk.scales, blk.scales + 12, 0xFF);
        std::fill(blk.qs, blk.qs + QK_K / 2, 0);
        for (int j = 0; j < 8; ++j) {
            for (int l = 0; l < 32; ++l) {
                const float v = x[sb * QK_K + j * 32 + l];
                int q = (int)lrintf((v + meq) / deq);
                q = std::max(0, std::min(15, q));
                uint8_t & byte = blk.qs[(j / 2) * 32 + l];
                if (j & 1) byte = (uint8_t)((byte & 0xF) | (q << 4));
                else       byte = (uint8_t)((byte & 0xF0) | q);
            }
        }
    }
}

inline void dequantize_row_q4k(const q4k_block * y, float * x, int k) {
    const int nb = k / QK_K;
    for (int i = 0; i < nb; ++i) {
        const float d = __half2float(y[i].d);
        const float dm = __half2float(y[i].dmin);
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(j / 32, y[i].scales, &sc, &m);
            const float d1 = d * sc, m1 = dm * m;
            get_scale_min_k4(j / 32 + 1, y[i].scales, &sc, &m);
            const float d2 = d * sc, m2 = dm * m;
            const uint8_t * q = &y[i].qs[j / 2];
            for (int l = 0; l < 32; ++l) {
                x[i * QK_K + j + l] = d1 * (q[l] & 0xF) - m1;
                x[i * QK_K + j + l + 32] = d2 * (q[l] >> 4) - m2;
            }
        }
    }
}

// Reference dot of one Q4_K row against a Q8 SoA activation (nblk 32-value blocks).
inline float dot_q4k_q8_ref(const q4k_block * w, const int8_t * aq, const __half * ad, int nblk) {
    float acc = 0.f;
    for (int b = 0; b < nblk; ++b) {
        const q4k_block & blk = w[b / 8];
        const int j = b % 8;
        uint8_t sc, m;
        get_scale_min_k4(j, blk.scales, &sc, &m);
        const float d = __half2float(blk.d), dm = __half2float(blk.dmin);
        const float adf = __half2float(ad[b]);
        const uint8_t * q = &blk.qs[(j / 2) * 32];
        int isum = 0, asum = 0;
        for (int l = 0; l < 32; ++l) {
            const int nib = (j & 1) ? (q[l] >> 4) : (q[l] & 0xF);
            isum += nib * (int)aq[b * QK8_0 + l];
            asum += (int)aq[b * QK8_0 + l];
        }
        acc += adf * ((d * sc) * (float)isum - (dm * m) * (float)asum);
    }
    return acc;
}

// ---------------------------------------------------------------- device side
// One lane per 32-value sub-block: it reads the 32 packed nibble bytes of its
// sub-block pair (shared with its neighbour, one takes the low half and one the high),
// unpacks 8 int8 words, and dots them against the activation's Q8 block.  The
// activation's per-block sum is 7 adds, so no extra kernel and no extra memory.
// Unpack one packed word (4 bytes = 4 low nibbles + 4 high nibbles) into an int8x4.
// The first version did this per value (shift, mask, repack: ~4 ops per value, ~32 per
// sub-block); masking the whole word is 1-2 ops per *word*, i.e. per 4 values:
//     lo = w & 0x0F0F0F0F          hi = (w >> 4) & 0x0F0F0F0F
// A sub-block is 8 such words (32 bytes hold two sub-blocks: the low nibbles are one and
// the high nibbles the other), so the cost drops from ~32 ops to ~16 for 32 values.
__device__ inline int dot32_q4k(const uint8_t * q4, int half, const int * a) {
    int isum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {              // 8 words = 32 bytes = 32 nibbles of this half
        const uint32_t w = *reinterpret_cast<const uint32_t *>(q4 + 4 * i);
        const int pk = half ? (int)((w >> 4) & 0x0F0F0F0Fu) : (int)(w & 0x0F0F0F0Fu);
        isum = __builtin_amdgcn_sdot4(pk, a[i], isum, false);
    }
    return isum;
}

// The batch-1 GEMV shape the expert path uses: rows x K, one wave per row,
// SLOTS sub-blocks per lane as in k_gemv_q8s.  SLOTS = ceil(nblk / WAVE): 1 for K <= 2048,
// 2 for K <= 4096, 3 for K <= 6144 -- the last one is the model's down_proj (2560 x 6144,
// 192 sub-blocks), which R20 left unimplemented.
template <int SLOTS>
__global__ void k_gemv_q4k(const q4k_block * __restrict__ W, const int8_t * __restrict__ Aq,
                           const __half * __restrict__ Ad, float * __restrict__ out, int M, int nblk) {
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int stride = gridDim.x * nwave;

    // this lane's activation blocks (one 32-value block per sub-block)
    int aq[SLOTS][8];
    float asc[SLOTS];
    int asum[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int b = lane + s * WAVE;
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
        int t = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            // sum of the 4 bytes of one int8 word
            const int w = aq[s][i];
            t += (int)(int8_t)(w & 0xff) + (int)(int8_t)((w >> 8) & 0xff) +
                 (int)(int8_t)((w >> 16) & 0xff) + (int)(int8_t)((w >> 24) & 0xff);
        }
        asum[s] = t;
    }

    // row layout: nblk sub-blocks per row, i.e. nblk/8 super-blocks of 144 B
    const int super_row = nblk / 8;
    for (int r = (blockIdx.x * nwave + wave); r < M; r += stride) {
        const q4k_block * wr = W + (size_t)r * super_row;
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const int b = lane + s * WAVE;
            if (b >= nblk) continue;           // predicated, not a wave exit
            const q4k_block & blk = wr[b / 8];
            const int j = b % 8;
            uint8_t sc, m;
            get_scale_min_k4(j, blk.scales, &sc, &m);
            const float d = __half2float(blk.d), dm = __half2float(blk.dmin);
            const uint8_t * q4 = &blk.qs[(j / 2) * 32];
            const int isum = dot32_q4k(q4, j & 1, aq[s]);
            acc += asc[s] * ((d * sc) * (float)isum - (dm * m) * (float)asum[s]);
        }
        const float v = wave_sum(acc, lane);
        if (lane == 0) out[r] = v;
    }
}

inline void launch_gemv_q4k(const void * W, const void * Aq, const void * Ad, float * out, int M,
                            int nblk, hipStream_t s) {
    if (nblk % 8 || nblk > 3 * WAVE) { fprintf(stderr, "gemv_q4k: nblk %d\n", nblk); abort(); }
    const int slots = (nblk + WAVE - 1) / WAVE;
    const int bx = std::min(60 * 4, std::max(1, M));
    switch (slots) {
        case 1: k_gemv_q4k<1><<<bx, 256, 0, s>>>((const q4k_block *)W, (const int8_t *)Aq,
                                                 (const __half *)Ad, out, M, nblk); break;
        case 2: k_gemv_q4k<2><<<bx, 256, 0, s>>>((const q4k_block *)W, (const int8_t *)Aq,
                                                 (const __half *)Ad, out, M, nblk); break;
        default: k_gemv_q4k<3><<<bx, 256, 0, s>>>((const q4k_block *)W, (const int8_t *)Aq,
                                                  (const __half *)Ad, out, M, nblk); break;
    }
}

// --------------------------- the expert union on Q4_K (the path R16 asks for)
//
// Same decomposition as k_gemv_moe_union: one wave per (row group, assignment), the
// assignment's activation blocks held in registers across the rows, lane l owns sub-blocks
// l and l+64 (a Q8 block and a Q4_K sub-block are both 32 values, so the mapping is
// unchanged).  What changes is the weight side: 32 packed bytes per lane instead of two
// 32-byte Q8 blocks, i.e. half, and the decode R16 priced at +10% of instructions.
//
// The `-dmin*m_j*sum_i a_i` correction reuses the activation's per-block sums, which are
// loop-invariant for the assignment, so they are computed once per lane before the rows.
template <int SLOTS>
__global__ void k_gemv_moe_union_q4k(const q4k_block * __restrict__ W,
                                     const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                                     float * __restrict__ out, const int2 * __restrict__ assign,
                                     int rows, int nblk) {
    constexpr int ROWS = 4;
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int stride = gridDim.x * nwave;
    const int a = blockIdx.y;

    const int2 sel = assign[a];                  // .x = expert, .y = token
    const int super_row = nblk / 8;
    const q4k_block * wbase = W + (size_t)sel.x * rows * super_row;
    float * obase = out + (size_t)a * rows;

    int aq[SLOTS][8];
    float asc[SLOTS];
    int asum[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int b = lane + s * WAVE;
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
        int t = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int w = aq[s][i];
            t += (int)(int8_t)(w & 0xff) + (int)(int8_t)((w >> 8) & 0xff) +
                 (int)(int8_t)((w >> 16) & 0xff) + (int)(int8_t)((w >> 24) & 0xff);
        }
        asum[s] = t;
    }

    for (int r0 = (blockIdx.x * nwave + wave) * ROWS; r0 < rows; r0 += stride * ROWS) {
#pragma unroll 1
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= rows) break;                       // wave-uniform
            const q4k_block * wr = wbase + (size_t)row * super_row;
            float acc = 0.f;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const int b = lane + s * WAVE;
                if (b >= nblk) continue;                  // predicated, not a wave exit
                const q4k_block & blk = wr[b / 8];
                const int j = b % 8;
                uint8_t sc, m;
                get_scale_min_k4(j, blk.scales, &sc, &m);
                const float d = __half2float(blk.d), dm = __half2float(blk.dmin);
                const int isum = dot32_q4k(&blk.qs[(j / 2) * 32], j & 1, aq[s]);
                acc += asc[s] * ((d * sc) * (float)isum - (dm * m) * (float)asum[s]);
            }
            const float v = wave_sum(acc, lane);
            if (lane == 0) obase[row] = v;
        }
    }
}

// -------------------------------- rows shorter than a wave: LPR in the Q4_K union (R53)
//
// R52 measured Qwen4's down projection (K=512, nblk 16) at 40.0 us for 4.6 MB -- **118 GB/s**, the
// worst phase in the layer -- and named the cause: SLOTS=1 means a lane-per-block wave holds 16
// useful lanes and 48 idle ones, exactly the "dot that adds zero is not free" R6/R43 priced on the
// plain GEMV.  The fix is the same table too: give a row LPR lanes and put WAVE/LPR rows in the
// wave, so every lane's sub-block belongs to some row.
//
// The activation is per *group* here, not per wave (each group owns a different row of the same
// token, so the blocks are the same for all of them -- a broadcast read, not four reads).  The row
// index is per group, so the loop bound cannot depend on it (R22): the wave walks a uniform base and
// each group clamps its row, skipping only the store.
template <int SLOTS, int LPR>
__global__ void k_gemv_moe_union_q4k_narrow(const q4k_block * __restrict__ W,
                                            const int8_t * __restrict__ Aq,
                                            const __half * __restrict__ Ad, float * __restrict__ out,
                                            const int2 * __restrict__ assign, int rows, int nblk) {
    constexpr int RW = WAVE / LPR;                // rows per wave
    const int lane = threadIdx.x % WAVE;
    const int me = lane % LPR;                    // my sub-block within the row
    const int grp = lane / LPR;                   // my row within the wave
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int stride = gridDim.x * nwave;
    const int a = blockIdx.y;

    const int2 sel = assign[a];
    const int super_row = nblk / 8;
    const q4k_block * wbase = W + (size_t)sel.x * rows * super_row;
    float * obase = out + (size_t)a * rows;

    int aq[SLOTS][8];
    float asc[SLOTS];
    int asum[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        const int b = me + s * LPR;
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
        int t = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int w = aq[s][i];
            t += (int)(int8_t)(w & 0xff) + (int)(int8_t)((w >> 8) & 0xff) +
                 (int)(int8_t)((w >> 16) & 0xff) + (int)(int8_t)((w >> 24) & 0xff);
        }
        asum[s] = t;
    }

    for (int base = (blockIdx.x * nwave + wave) * RW; base < rows; base += stride * RW) {
        const int want = base + grp;
        const int row = want < rows ? want : rows - 1;   // clamped, never a wave exit
        const q4k_block * wr = wbase + (size_t)row * super_row;
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const int b = me + s * LPR;
            if (b >= nblk) continue;                    // predicated
            const q4k_block & blk = wr[b / 8];
            const int j = b % 8;
            uint8_t sc, m;
            get_scale_min_k4(j, blk.scales, &sc, &m);
            const float d = __half2float(blk.d), dm = __half2float(blk.dmin);
            const int isum = dot32_q4k(&blk.qs[(j / 2) * 32], j & 1, aq[s]);
            acc += asc[s] * ((d * sc) * (float)isum - (dm * m) * (float)asum[s]);
        }
        const float v = lpr_sum<LPR>(acc);
        if (me == 0 && want < rows) obase[row] = v;
    }
}

// R7/R43's table, applied to the union: 16 lanes while a row fits a quarter wave, 32 up to half,
// 64 above.  nblk must be a multiple of 8 (super-block mapping) and at most 2*LPR.
inline int q4k_union_lpr_for(int nblk) { return nblk <= 16 ? 16 : (nblk <= 32 ? 32 : 64); }

template <int LPR>
inline void launch_gemv_moe_union_q4k_narrow(const void * W, const void * Aq, const void * Ad,
                                             float * out, const int2 * assign, int rows, int nblk,
                                             int nassign, hipStream_t s) {
    if (nblk % 8 || nblk > 2 * LPR) {
        fprintf(stderr, "moe_union_q4k_narrow: nblk %d does not fit lpr %d\n", nblk, LPR);
        abort();
    }
    const int slots = (nblk + LPR - 1) / LPR;
    const int RW = WAVE / LPR;
    dim3 grid(moe_union_bx(rows, nassign, RW), nassign);   // R120: see q8.hpp
    switch (slots) {
        case 1: k_gemv_moe_union_q4k_narrow<1, LPR><<<grid, 256, 0, s>>>(
                    (const q4k_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, rows, nblk);
                break;
        default: k_gemv_moe_union_q4k_narrow<2, LPR><<<grid, 256, 0, s>>>(
                    (const q4k_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, rows, nblk);
                break;
    }
}

inline void launch_gemv_moe_union_q4k(const void * W, const void * Aq, const void * Ad, float * out,
                                      const int2 * assign, int rows, int nblk, int nassign,
                                      hipStream_t s) {
    if (nblk % 8 || nblk > 3 * WAVE) { fprintf(stderr, "moe_union_q4k: nblk %d\n", nblk); abort(); }
    const int slots = (nblk + WAVE - 1) / WAVE;
    dim3 grid(moe_union_bx(rows, nassign), nassign);   // R120: see q8.hpp
    switch (slots) {
        case 1: k_gemv_moe_union_q4k<1><<<grid, 256, 0, s>>>(
                    (const q4k_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, rows, nblk);
                break;
        case 2: k_gemv_moe_union_q4k<2><<<grid, 256, 0, s>>>(
                    (const q4k_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, rows, nblk);
                break;
        default: k_gemv_moe_union_q4k<3><<<grid, 256, 0, s>>>(
                    (const q4k_block *)W, (const int8_t *)Aq, (const __half *)Ad, out, assign, rows, nblk);
                break;
    }
}

// The entry point a runner calls: pick the arm from nblk alone, the way launch_gemv_soa_any does.
inline void launch_gemv_moe_union_q4k_any(const void * W, const void * Aq, const void * Ad, float * out,
                                          const int2 * assign, int rows, int nblk, int nassign,
                                          hipStream_t s) {
    const int lpr = q4k_union_lpr_for(nblk);
    if (lpr == 16)      launch_gemv_moe_union_q4k_narrow<16>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
    else if (lpr == 32) launch_gemv_moe_union_q4k_narrow<32>(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
    else                launch_gemv_moe_union_q4k(W, Aq, Ad, out, assign, rows, nblk, nassign, s);
}

} // namespace gfx906_qwen4
