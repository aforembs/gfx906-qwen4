// QSA: the query-selective attention indexer -- the part of a Qwen4 full-attention layer that decides
// *which* 2051 cells a token attends to, and the one phase whose cost grows with the context.
//
// The plan's keystone says a 256K token costs 22.3 MB of KV attention.  That is the attention kernel's
// bill.  The indexer's bill is separate and it is the *scan*: every full-attention layer scores every
// pooled key block in the context on every step, whether or not any of them are selected.  At 256K
// that is 262144/4 = 65536 blocks of 128 values = 16.8 MB per layer, 168 MB per token over 10 layers;
// at the 1M tokens the file declares it is 67 MB per layer and **671 MB per token**, which is 30x the
// gathered attention it selects.
//
// The reference is `ggml_compute_forward_lightning_indexer` (src/ggml-cpu/ops.cpp) and
// `qwen4exp.cpp`'s `build_qsa_sel`, and there is one detail worth stating because it is what makes the
// scan as cheap as it is: the pooled key is a **single** 128-vector per block, shared by all four
// indexer heads (the graph reshapes it to `[idx_dim, 1, n_pool]`).  Four heads cost four dots over
// the same bytes, not four times the bytes.
//
//   score[b] = sum_{h<4} max(0, q_h . pooled[b]) * 1/sqrt(128)      (+ the mask, -inf if invisible)
//   top_k    = the best 512 blocks (`indexer_top_k / kpool` = 2048/4), unordered
//   sel      = the 4 cells of each selected block, in block order, then the 3 tail cells = 2051
//
// Three kernels, because between them they are a scan, a selection and an index expansion:
//
//   k_qsa_score    the scan: one lane per 16 pooled keys, 8 blocks a wave, q staged in LDS
//   k_qsa_topk     an exact top-512 by radix threshold (histogram, one-thread scan, one atomic per
//                  candidate, then the boundary bin ranked by score) -- no sort of 65536 elements, and
//                  unordered the way ggml's is
//   k_qsa_expand   blocks -> cells (+ the tail), which is 2048 indices for 8 kB
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include "gfx906-qwen4/q8.hpp"

namespace gfx906_qwen4 {

struct qsa_shape {
    int n_heads;        // 4    indexer.head_count
    int head_dim;       // 128  indexer.key_length
    int kpool;          // 4    compress_ratio (cells per pooled block)
    int top_k;          // 2048 indexer.top_k in *cells*; 512 blocks
    int tail;           // 3    kpool - 1 cells that are never pooled
    int n_blocks_of(int ctx_cells) const { return (ctx_cells + 1) / kpool; }   // ceil(n/4)
    int n_select() const { return top_k + tail; }                             // 2051
};

inline constexpr qsa_shape QSA_QWEN4{4, 128, 4, 2048, 3};

// ---------------------------------------------------------------- CPU references

// One pooled key block per index: pooled[b][i] fp16, i < head_dim.  score[b] = sum_h max(0, q.k)*scale.
inline void qsa_score_ref(const float * q, const __half * pooled, float * score, int n_pool,
                          const qsa_shape & Q, float scale = 0.088388348f /* 1/sqrt(128) */) {
    for (int b = 0; b < n_pool; ++b) {
        float s = 0.f;
        for (int h = 0; h < Q.n_heads; ++h) {
            const float * qh = q + (size_t)h * Q.head_dim;
            const __half * kb = pooled + (size_t)b * Q.head_dim;
            double acc = 0.0;
            for (int i = 0; i < Q.head_dim; ++i) acc += (double)qh[i] * __half2float(kb[i]);
            s += fmaxf(0.f, (float)acc) * scale;
        }
        score[b] = s;
    }
}

// The top-n blocks by score, unordered (the reference's ggml_top_k is unordered too, and downstream only
// the *set* matters: the attention gathers by index).
inline void qsa_topk_ref(const float * score, int * out, int n_pool, int n_top) {
    std::vector<int> idx(n_pool);
    for (int i = 0; i < n_pool; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + n_top, idx.end(),
                      [&](int a, int b) { return score[a] != score[b] ? score[a] > score[b] : a < b; });
    for (int i = 0; i < n_top; ++i) out[i] = idx[i];
}

// Blocks -> the cells they pool, in block order, then the tail cells.
inline void qsa_expand_ref(const int * top, int n_top, const int * pool_idxs, const int * tail,
                           int * sel, const qsa_shape & Q) {
    int n = 0;
    for (int t = 0; t < n_top; ++t)
        for (int m = 0; m < Q.kpool; ++m) sel[n++] = pool_idxs[top[t] * Q.kpool + m];
    for (int i = 0; i < Q.tail; ++i) sel[n++] = tail[i];
}

// ---------------------------------------------------------------- kernels

// The scan.  The first version gave 8 lanes to a block and 16 keys to a lane, and had each lane
// compute all four heads' partials: 64 FMAs and a 3-step tree *per head* (12 shuffles) for 32 bytes of
// key.  It ran at 158 GB/s -- instruction bound, not bandwidth bound -- so the layout is transposed:
// a block gets 32 lanes, lane j takes head j%4 and the 16-key column group j/4, and the four heads'
// partials then live in four lanes that differ in the low bits.  One 3-step butterfly (xors 4, 8, 16)
// reduces all four heads at once, and the last lane of each 4-lane group folds the rectified sums.
//
// 16 FMAs and 3 shuffles per lane per block instead of 64 and 12 -- the same arithmetic spread over 4x
// the lanes, and a quarter of the exchanges.  The four lanes of a group read the same 32 bytes, so the
// load is 4-way redundant and L1-served; staging through LDS would cost a barrier per block.
//
// (The first attempt at this layout gave each head 8 lanes x 4 keys = 32 of the 128 keys and was off by
// 8.6e-01.  8 lanes per head is right; what each lane must own is 128/8 = 16 keys.)
template <int HEADDIM>
__global__ void k_qsa_score(const __half * __restrict__ pooled, const float * __restrict__ q,
                            float * __restrict__ score, int n_pool, float scale) {
    constexpr int NH = 4;                       // indexer heads
    constexpr int LPH = 8;                      // lanes per head
    constexpr int PER = HEADDIM / LPH;          // 16 keys per lane
    constexpr int LANES = NH * LPH;             // 32 lanes cover one block
    __shared__ float sq[NH * HEADDIM];
    for (int i = (int)threadIdx.x; i < NH * HEADDIM; i += (int)blockDim.x) sq[i] = q[i];
    __syncthreads();

    const int lane = (int)(threadIdx.x % LANES);
    const int grp = (int)(threadIdx.x / LANES);
    constexpr int GROUPS = 256 / LANES;         // 8 blocks per block-iteration
    const int stride = (int)gridDim.x * GROUPS;
    const int head = lane % NH;                 // 0..3
    const int col = lane / NH;                  // 0..7: which 16-key slice
    const float * qh = sq + head * HEADDIM + col * PER;
    for (int b = (int)blockIdx.x * GROUPS + grp; b < n_pool; b += stride) {
        const int4 * kp = reinterpret_cast<const int4 *>(pooled + (size_t)b * HEADDIM + col * PER);
        int4 k0 = kp[0], k1 = kp[1];            // 16 halves in two 16-byte loads
        const uint32_t kd[8] = {(uint32_t)k0.x, (uint32_t)k0.y, (uint32_t)k0.z, (uint32_t)k0.w,
                                (uint32_t)k1.x, (uint32_t)k1.y, (uint32_t)k1.z, (uint32_t)k1.w};
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc += qh[2 * i] * __half2float(__ushort_as_half((unsigned short)(kd[i] & 0xffffu)));
            acc += qh[2 * i + 1] * __half2float(__ushort_as_half((unsigned short)(kd[i] >> 16)));
        }
        // the 8 lanes that share this head differ in bits 2..4 of the lane index
        acc += xor_bcast(acc, 4);
        acc += xor_bcast(acc, 8);
        acc += xor_bcast(acc, 16);
        // lane j%4 == 0 holds head 0's reduced sum; the other three are one bcast away.  The fold runs
        // on **every** lane and only the store is masked: a bpermute inside a divergent branch reads a
        // register the branched-around lanes may no longer hold, which is R1's "never leave a wave
        // before a full-mask shuffle" in its quietest form -- it compiled, it ran, and it returned
        // 0.0 for the fold (the reduced values themselves were right).
        const float fold = fmaxf(0.f, acc) + fmaxf(0.f, xor_bcast(acc, 1)) +
                           fmaxf(0.f, xor_bcast(acc, 2)) + fmaxf(0.f, xor_bcast(acc, 3));
        if (head == 0) score[b] = fold * scale;
    }
}

// Top-k over non-negative floats, by threshold.  ggml_top_k sorts the whole array; selecting 512 from
// 65536-262144 does not need to, and a GPU sort at that size would cost more than the scan that
// produced the scores.
//
// Two histogram rounds, because one is not enough: the scores are rectified sums that cluster near the
// top (at 4096 blocks the best 512 span 2.4% of the range), so 256 linear bins put *hundreds* of
// candidates in the boundary bin.  Round 1 narrows the k-th score to one bin of `max/256`; round 2
// histograms `[thr1, max)` into 256 more, so the bin is `(max - thr1)/256` wide -- 0.029 at 960 pools,
// which still holds hundreds of candidates.  More rounds would not fix that, and R84 is the measurement:
//
// **Both rounds' counts are measured in a window whose top is the absolute maximum.**  The first version
// accumulated "how many are above this bin" across the rounds, and that drifts: the rounding of
// `lo + bin*w` in one round is not the inverse of `(v - lo)/w` in the next, so a candidate on a bin edge
// can leave the window *and* miss the count.  Measured, it lost 4-5 of 512 blocks and left the two emit
// halves disagreeing with the reference by 8-110 indices.  Round 2's window still ends at the maximum, so
// `n_above = sum(hist over the bins above the boundary)` is the whole story and `need = k - n_above`
// follows from it -- nothing to accumulate, nothing to drift.
//
// **The boundary bin is ranked by score, not taken in arrival order (R84).**  The two rounds narrow the
// k-th score to `(max - thr1)/256^2`, which is *not* one candidate wide: at 960 pools the window is
// 0.029 and holds ~400 candidates, so which of them are taken decides hundreds of the 512.  The emit
// therefore does not write the bin at all -- it *collects* it -- and the next launch gives each
// candidate its exact rank inside the bin (`#above`, then `#equal-and-lower-index`), so the selection
// is top-k by (score desc, index asc), which is what `qsa_topk_ref` and `ggml_top_k` return.  That
// costs one launch and O(m^2) comparisons over a candidate list that is hundreds long and already in
// L2: the price of being exact is ~1 us, and it is the only formulation that also fixes *which* member
// of a genuine tie group is kept.
//
// Seven launches, ~2 us each; the last two are the only ones that write.
struct qsa_topk_state {
    float top;           // the maximum score, one ULP up (the window's exclusive top)
    float lo, hi;        // round 2's boundary bin: [thr2, thr2 + w2)
    int n_above;         // how many candidates are at or above round 2's bin
    int need;            // how many of that bin are taken: k - n_above
    int k;               // the selection size
    int cnt_a, cnt_b;    // emit counters (above / collected into the bin list)
    int done[2];         // R159: last-block counters for the fused histogram+threshold launches
};

// How many boundary-bin candidates the scratch can hold.  4096 candidates inside a 0.03-wide window is
// out of reach of the scores this scan produces (a dense cut holds hundreds), but the rank kernel has a
// defined answer if it ever happens: it ranks by index, which is the reference's own tie rule.
constexpr int QSA_TOPK_BIN_CAP = 4096;

// `launch_qsa_topk`'s scratch: the state, then 256 histogram ints, then the bin's candidate list.
inline size_t qsa_topk_scratch_bytes() {
    const size_t st = (sizeof(qsa_topk_state) + sizeof(int) - 1) / sizeof(int);
    return sizeof(int) * (st + 256 + QSA_TOPK_BIN_CAP);
}

__global__ void k_qsa_max(const float * __restrict__ score, int n_pool, qsa_topk_state * __restrict__ st,
                          int n_top, int * __restrict__ hist) {
    __shared__ float sh[256];
    float m = 0.f;
    for (int b = (int)blockIdx.x * blockDim.x + (int)threadIdx.x; b < n_pool;
         b += (int)gridDim.x * (int)blockDim.x)
        m = fmaxf(m, score[b]);
    sh[threadIdx.x] = m;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (threadIdx.x < step) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + step]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        // One ULP above the max: the window's top is exclusive, so a window that ended *at* the max
        // would drop every candidate that scored it.  For non-negative floats the next bit pattern is
        // the next float up.
        atomicMax((int *)&st->top, __float_as_int(sh[0]) + 1);
        st->k = n_top;
        st->lo = 0.f;
        st->n_above = 0;
        st->need = 0;
        st->cnt_a = 0;
        st->cnt_b = 0;
    }
    // R159: the histograms are zeroed in the last block of each hist_thresh round and never in the
    // scratch memset; make round 1 start from zero without a copy-engine memset.
    if (blockIdx.x == 0 && threadIdx.x < 256) hist[threadIdx.x] = 0;
}

// 256 bins over [st->lo, st->top); the histogram itself is zeroed by `thresh`, so there is no memset
// launch per round.
__global__ void k_qsa_hist_thresh(const float * __restrict__ score, int n_pool,
                                  qsa_topk_state * __restrict__ st, int * __restrict__ hist,
                                  int round) {
    // R159: histogram and threshold in one launch.  Every block builds its shared histogram, adds it
    // to the global hist, fences, and bumps st->done[round-1]; the last block copies the global hist
    // to shared, runs the exact same threshold scan as k_qsa_thresh, and the other threads zero the
    // global hist in parallel for the next round.  Saves one launch pair and the 16-us serial global
    // scan/zero kernel per layer.
    __shared__ int sh[512];
    __shared__ int is_last;
    const int tid = (int)threadIdx.x;
    sh[tid] = 0;
    __syncthreads();
    const float lo = st->lo, hi = st->top;
    const float inv = 256.f / (hi > lo ? hi - lo : 1.f);
    for (int b = (int)blockIdx.x * (int)blockDim.x + tid; b < n_pool;
         b += (int)gridDim.x * (int)blockDim.x) {
        const float v = score[b];
        if (v < lo || v >= hi) continue;
        int bin = (int)((v - lo) * inv);
        if (bin > 255) bin = 255;
        if (bin < 0) bin = 0;
        atomicAdd(&sh[bin], 1);
    }
    __syncthreads();
    if (sh[tid]) atomicAdd(&hist[tid], sh[tid]);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int d = atomicAdd(&st->done[round - 1], 1);
        is_last = (d == (int)gridDim.x - 1);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    sh[tid] = hist[tid];
    hist[tid] = 0;
    __syncthreads();
    // R159: suffix sum over the 256 bins in parallel (Hillis-Steele, integer additions exact), then
    // every lane finds the unique bin with S[bin] >= k > S[bin+1].  The old single thread scanning
    // 256 bins serially on the GPU cost ~15 us; this is ~8 shared barriers.
    int * cur = sh;
    int * alt = sh + 256;
    alt[tid] = cur[tid];
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        const int v = (tid + off < 256) ? alt[tid + off] : 0;
        const int nv = alt[tid] + v;
        __syncthreads();
        cur[tid] = nv;
        __syncthreads();
        int * t = cur; cur = alt; alt = t;
    }
    __shared__ int sbin, sabove;
    if (alt[tid] >= st->k && (tid == 255 || alt[tid + 1] < st->k)) {
        sbin = tid;
        sabove = (tid == 255) ? 0 : alt[tid + 1];
    }
    __syncthreads();
    if (tid == 0) {
        const float w = (st->top - st->lo) / 256.f;
        const int above = sabove, bin = sbin;
        if (round == 1) {
            st->lo = st->lo + bin * w;
        } else {
            st->n_above = above;
            st->need = st->k - above;
            const float thr2 = st->lo + bin * w;
            st->lo = thr2;
            st->hi = thr2 + w;
        }
        st->done[round - 1] = 0;
    }
}

// Both emits in one pass over the scores, because they are disjoint halves of the same window: `v >= hi`
// is above the boundary bin and goes straight to its slot (slots `[0, n_above)` are exactly this half's,
// and their order is as unordered as the reference's), and a candidate *inside* the bin is collected for
// the ranking that follows.  Nothing here needs `cnt_a`'s final value, so the two can run in one launch.
__global__ void k_qsa_emit_split(const float * __restrict__ score, int n_pool,
                                 qsa_topk_state * __restrict__ st, int * __restrict__ top,
                                 int * __restrict__ cand) {
    const float lo = st->lo, hi = st->hi;
    for (int b = (int)blockIdx.x * blockDim.x + (int)threadIdx.x; b < n_pool;
         b += (int)gridDim.x * (int)blockDim.x) {
        const float v = score[b];
        if (v >= hi) {
            // slots [0, n_above): this half's count is fixed before the launch, so it needs no base and
            // no second pass.  The guard is not decoration -- a candidate on a bin edge can be counted
            // into a bin above the boundary and still miss `hi` by one rounding step, and `top` is
            // only `k` ints long.
            const int slot = atomicAdd((int *)&st->cnt_a, 1);
            if (slot < st->k) top[slot] = b;
        } else if (v >= lo) {
            const int slot = atomicAdd((int *)&st->cnt_b, 1);
            if (slot < QSA_TOPK_BIN_CAP) cand[slot] = b;
        }
    }
}

// The boundary bin, ranked exactly: one thread per collected candidate counts how many of the bin it
// loses to and writes itself at `n_above + rank` if that rank is inside the k.  This is the reference's
// own predicate, so the emitted set is its set, ties included, and the order inside the above-set stays
// unordered as ggml's is.
//
// The comparison key bakes the tie rule in: `(float bits << 32) | ~index` orders a *non-negative* score
// descending and, inside an exact tie, the lower index first -- which is `qsa_topk_ref`'s predicate and
// `ggml_top_k`'s.  Scores can be non-negative here because round 1 opens the window at 0 and the bin is
// inside that window; the -1e30 the graph masks padding with never reaches it.
//
// Staging those keys in LDS is most of the cost of this kernel (R84): `score[cand[i]]` in the loop is a
// *dependent* global load, so a scan of the list stalls ~180 cycles per candidate and the kernel scales
// at 0.13 us/candidate -- 153 us at 1158 candidates, 540 at 4096.  From LDS the same loop is 52 and 131
// (the sweep that names it is 24/192/512/1158/4096 candidates), and the four accumulators are there
// because `rank +=` alone is a 4-cycle dependency chain.
__global__ void k_qsa_rank_bin(const float * __restrict__ score, const qsa_topk_state * __restrict__ st,
                               const int * __restrict__ cand, int * __restrict__ top) {
    __shared__ unsigned long long sk[QSA_TOPK_BIN_CAP];
    const bool ovf = st->cnt_b > QSA_TOPK_BIN_CAP;
    const int m = ovf ? QSA_TOPK_BIN_CAP : st->cnt_b;
    const int need = st->need, base = st->n_above;
    const int t = (int)(blockIdx.x * blockDim.x + (int)threadIdx.x);
    for (int i = (int)threadIdx.x; i < m; i += (int)blockDim.x) {
        const int c = cand[i];
        // an overflowing list is missing candidates and cannot rank by score, so it ranks by index --
        // still deterministic, and the only case where the set is not the reference's
        sk[i] = ovf ? (unsigned long long)(unsigned)(~c)
                    : (((unsigned long long)__float_as_uint(score[c]) << 32) | (unsigned)(~c));
    }
    __syncthreads();
    if (t >= m) return;
    const unsigned long long mine = sk[t];
    int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
    int i = 0;
    for (; i + 3 < m; i += 4) {
        r0 += (sk[i] > mine);
        r1 += (sk[i + 1] > mine);
        r2 += (sk[i + 2] > mine);
        r3 += (sk[i + 3] > mine);
    }
    for (; i < m; ++i) r0 += (sk[i] > mine);
    const int rank = r0 + r1 + r2 + r3;
    if (rank < need) top[base + rank] = cand[t];
}

// Blocks -> cells (+ the tail).  One thread per output index.
__global__ void k_qsa_expand(const int * __restrict__ top, const int * __restrict__ pool_idxs,
                             const int * __restrict__ tail, int * __restrict__ sel, int n_top,
                             int kpool, int n_tail) {
    const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int n_cells = n_top * kpool;
    if (i < n_cells) sel[i] = pool_idxs[top[i / kpool] * kpool + (i % kpool)];
    else if (i < n_cells + n_tail) sel[i] = tail[i - n_cells];
}

// ---------------------------------------------------------------- launchers

inline void launch_qsa_score(const void * pooled, const float * q, float * score, int n_pool,
                             hipStream_t s, const qsa_shape & Q = QSA_QWEN4) {
    const int groups = 256 / 32;
    int bx = (n_pool + groups - 1) / groups;
    if (bx > 240) bx = 240;
    k_qsa_score<128><<<bx, 256, 0, s>>>((const __half *)pooled, q, score, n_pool,
                                        1.f / sqrtf((float)Q.head_dim));
}

// The selection, start to finish: seven launches (max, two histogram+threshold pairs, the split emit and
// the bin ranking).  `scratch` is `qsa_topk_scratch_bytes()`; the caller owns it and it is zeroed here.
inline void launch_qsa_topk(const float * score, int n_pool, int n_top, int * top, int * scratch,
                            hipStream_t s) {
    qsa_topk_state * st = (qsa_topk_state *)scratch;
    const int st_ints = (int)((sizeof(qsa_topk_state) + sizeof(int) - 1) / sizeof(int));
    int * hist = scratch + st_ints;
    int * cand = hist + 256;
    // R159: k_qsa_max writes every state field except `top` (atomicMax) and the histograms/cand list
    // are produced or overwritten by the following kernels, so only the 4-byte max accumulator needs
    // zeroing -- not the 17.5 KB scratch (whose copy-engine memset was a launch a layer).
    if (hipMemsetAsync(st, 0, sizeof(qsa_topk_state), s) != hipSuccess) {
        fprintf(stderr, "qsa_topk: memset failed\n");
        abort();
    }
    int bx = (n_pool + 1023) / 1024;
    if (bx < 1) bx = 1;
    if (bx > 240) bx = 240;
    k_qsa_max<<<bx, 256, 0, s>>>(score, n_pool, st, n_top, hist);
    k_qsa_hist_thresh<<<bx, 256, 0, s>>>(score, n_pool, st, hist, 1);
    k_qsa_hist_thresh<<<bx, 256, 0, s>>>(score, n_pool, st, hist, 2);
    k_qsa_emit_split<<<bx, 256, 0, s>>>(score, n_pool, st, top, cand);
    k_qsa_rank_bin<<<(QSA_TOPK_BIN_CAP + 255) / 256, 256, 0, s>>>(score, st, cand, top);
}

// R155: 512-index bitonic sort, used to give the multi-block top-k (`launch_qsa_topk`) the same
// ascending block order the fused single-token kernel emits, so decode selection is byte-for-byte
// the same list at every context size.
__global__ void k_qsa_sort512(int * __restrict__ top) {
    // R159: 512 threads, one key a thread, instead of 256 threads with a 2-iteration inner loop.
    __shared__ int v[512];
    const int i = (int)threadIdx.x;
    if (i < 512) v[i] = top[i];
    __syncthreads();
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = i ^ j;
            if (ixj > i) {
                const bool asc = (i & k) == 0;
                if ((v[i] > v[ixj]) == asc) {
                    const int tmp = v[i];
                    v[i] = v[ixj];
                    v[ixj] = tmp;
                }
            }
            __syncthreads();
        }
    }
    if (i < 512) top[i] = v[i];
}

// R160: single-block top-k for short contexts (n_pool <= 1024): max, two histogram rounds, split
// emit, boundary-bin ranking and the ascending 512 sort in one launch, all state in shared memory.
// The arithmetic and selection predicates are the same as k_qsa_max + two k_qsa_hist_thresh +
// k_qsa_emit_split + k_qsa_rank_bin + k_qsa_sort512; the final sorted list is identical.
__device__ inline int qsa_wave_suffix_scan(int v, int lane) {
    // R162: inclusive suffix sum of 64 lanes with shuffles (exact integer adds, same values).
#pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        int nv = __shfl_down(v, off);
        if (lane + off >= 64) nv = 0;
        v += nv;
    }
    return v;
}
__device__ inline void qsa_hist_round_sb(const float * __restrict__ score, int n_pool, int tid,
                                         qsa_topk_state & st, int * sh, int round, int * out_above) {
    // R162: the 256-bin suffix scan is a 4-wave shuffle scan instead of an 8-stage shared Hillis-
    // Steele; thresholds and bin counts are bit-identical.  Same 2 histogram passes as before.
    if (tid < 256) sh[tid] = 0;
    __syncthreads();
    const float lo = st.lo, hi = st.top;
    const float inv = 256.f / (hi > lo ? hi - lo : 1.f);
    for (int b = tid; b < n_pool; b += 512) {
        const float v = score[b];
        if (v < lo || v >= hi) continue;
        int bin = (int)((v - lo) * inv);
        if (bin > 255) bin = 255;
        if (bin < 0) bin = 0;
        atomicAdd(&sh[bin], 1);
    }
    __syncthreads();
    const int wave = tid >> 6, lane = tid & 63;
    int suff = 0;
    if (tid < 256) suff = qsa_wave_suffix_scan(sh[tid], lane);
    __shared__ int wsum[4];
    if (tid < 256 && lane == 0) wsum[wave] = suff;
    __syncthreads();
    if (tid < 256) {
        int add = 0;
#pragma unroll
        for (int w = 1; w < 4; ++w) if (wave + w < 4) add += wsum[wave + w];
        sh[tid] = suff + add;
    }
    __syncthreads();
    __shared__ int sbin, sabove;
    if (tid < 256 && sh[tid] >= st.k && (tid == 255 || sh[tid + 1] < st.k)) {
        sbin = tid;
        sabove = (tid == 255) ? 0 : sh[tid + 1];
    }
    __syncthreads();
    if (tid == 0) {
        const float w = (st.top - st.lo) / 256.f;
        const int above = sabove, bin = sbin;
        if (round == 1) {
            st.lo = st.lo + bin * w;
        } else {
            st.n_above = above;
            st.need = st.k - above;
            const float thr2 = st.lo + bin * w;
            st.lo = thr2;
            st.hi = thr2 + w;
            *out_above = above;
        }
    }
    __syncthreads();
}

__global__ void k_qsa_topk_single_block(const float * __restrict__ score, int n_pool, int n_top,
                                        int * __restrict__ top) {
    // R162: one block of 512 threads for short-context decode top-k (n_pool <= 2048, n_top = 512).
    // Selection is the same max, two histogram rounds and boundary-bin ranking as the multi-block
    // path; the final ascending block order is emitted by counting 64-bit ballot masks per wave
    // (up to 4 chunks of 512 pool indices) instead of the 45-stage shared bitonic sort.  Output is
    // identical to launch_qsa_topk + k_qsa_sort512.
    __shared__ qsa_topk_state st;
    __shared__ int sh[512];
    __shared__ unsigned long long sk[2048];
    __shared__ int sc[2048];
    __shared__ float sf[512];
    __shared__ unsigned char sel[2048];
    const int tid = (int)threadIdx.x;
    float m = 0.f;
    for (int b = tid; b < n_pool; b += 512) m = fmaxf(m, score[b]);
    const int lane = tid & 63, wave = tid >> 6;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
    __shared__ float wm[8];
    if (lane == 0) wm[wave] = m;
    __syncthreads();
    if (tid == 0) {
        float r = wm[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) r = fmaxf(r, wm[w]);
        st.top = __int_as_float(__float_as_int(r) + 1);
        st.k = n_top;
        st.lo = 0.f;
        st.hi = 0.f;
        st.n_above = 0;
        st.need = 0;
        st.cnt_a = 0;
        st.cnt_b = 0;
    }
    __syncthreads();
    int dummy = 0;
    qsa_hist_round_sb(score, n_pool, tid, st, sh, 1, &dummy);
    qsa_hist_round_sb(score, n_pool, tid, st, sh, 2, &dummy);
    const float lo = st.lo, hi = st.hi;
    for (int b = tid; b < n_pool; b += 512) {
        const float v = score[b];
        if (v >= hi) {
            sel[b] = 1;
        } else {
            sel[b] = 0;
            if (v >= lo) {
                const int slot = atomicAdd(&st.cnt_b, 1);
                if (slot < 2048) sc[slot] = b;
            }
        }
    }
    __syncthreads();
    const int m2 = st.cnt_b;
    for (int i = tid; i < m2; i += 512) {
        const int c = sc[i];
        sk[i] = ((unsigned long long)__float_as_uint(score[c]) << 32) | (unsigned)(~c);
    }
    __syncthreads();
    const int need = st.need;
    for (int i = tid; i < m2; i += 512) {
        const unsigned long long mine = sk[i];
        int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        int j = 0;
        for (; j + 3 < m2; j += 4) {
            r0 += (sk[j + 0] > mine);
            r1 += (sk[j + 1] > mine);
            r2 += (sk[j + 2] > mine);
            r3 += (sk[j + 3] > mine);
        }
        for (; j < m2; ++j) r0 += (sk[j] > mine);
        const int rank = r0 + r1 + r2 + r3;
        if (rank < need) sel[sc[i]] = 1;
    }
    __syncthreads();
    __shared__ unsigned long long sb[32];
    __shared__ int wcnt[32];
    const int nch = (n_pool + 511) / 512;
    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch * 512 + tid;
        const int fl = (b < n_pool) ? (int)sel[b] : 0;
        const unsigned long long mask = __ballot(fl);
        if (lane == 0) {
            sb[ch * 8 + wave] = mask;
            wcnt[ch * 8 + wave] = __builtin_popcountll(mask);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int j = 0; j < nch * 8; ++j) {
            const int c = wcnt[j];
            wcnt[j] = acc;
            acc += c;
        }
    }
    __syncthreads();
    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch * 512 + tid;
        if (b >= n_pool || !sel[b]) continue;
        const unsigned long long mask = sb[ch * 8 + wave];
        const int local = __builtin_popcountll(mask & ((1ULL << lane) - 1));
        top[wcnt[ch * 8 + wave] + local] = b;
    }
    (void)sf;
}

// R155: the multi-block top-k for one token (all CUs, ~37 us at 256K pools) + ascending sort, vs the
// single-block fused kernel (one CU, ~200 us at 256K pools).  The selected set and emitted order are
// identical to `k_qsa_topk_fused`; prefill chunks (ntok > 1) keep the fused kernel because its one
// block per token fills the card without extra launches.
inline void launch_qsa_topk_sorted(const float * score, int n_pool, int n_top, int * top, int * scratch,
                                   hipStream_t s) {
    if (n_pool <= 2048 && n_top == 512) {
        k_qsa_topk_single_block<<<1, 512, 0, s>>>(score, n_pool, n_top, top);
        return;
    }
    launch_qsa_topk(score, n_pool, n_top, top, scratch, s);
    k_qsa_sort512<<<1, 512, 0, s>>>(top);
}

inline void launch_qsa_expand(const int * top, const int * pool_idxs, const int * tail, int * sel,
                              int n_top, hipStream_t s, const qsa_shape & Q = QSA_QWEN4) {
    const int n = n_top * Q.kpool + Q.tail;
    k_qsa_expand<<<(n + 255) / 256, 256, 0, s>>>(top, pool_idxs, tail, sel, n_top, Q.kpool, Q.tail);
}

// ---------------------------------------------------------------- R135 batched prefill indexer
// One launch for a whole chunk instead of one per token: score (`grid.y` = token), fused exact top-512
// (one block per token, 8-pass 64-bit radix selection over (score bits, ~index)), and block->cell
// expansion for tokens whose position is known (tail cells are `pos, pos-1, ...`).
template <int HEADDIM>
__global__ void k_qsa_score_nt(const __half * __restrict__ pooled, const float * __restrict__ q,
                               float * __restrict__ score, int T0, int max_pool, int ntok) {
    constexpr int NH = 4, LPH = 8, PER = HEADDIM / LPH, LANES = NH * LPH, GROUPS = 256 / LANES;
    const int z = (int)blockIdx.y;
    const int pos = T0 + z;
    const int n_pool = (pos + 1) / 4;
    __shared__ float sq[NH * HEADDIM];
    const float * qz = q + (size_t)z * (size_t)NH * HEADDIM;
    for (int i = (int)threadIdx.x; i < NH * HEADDIM; i += (int)blockDim.x) sq[i] = qz[i];
    __syncthreads();
    const int lane = (int)(threadIdx.x % LANES);
    const int grp = (int)(threadIdx.x / LANES);
    const int head = lane % NH;
    const int col = lane / NH;
    const float * qh = sq + head * HEADDIM + col * PER;
    float * sc = score + (size_t)z * (size_t)max_pool;
    const int stride = (int)gridDim.x * GROUPS;
    const float scale = 1.f / sqrtf((float)HEADDIM);
    for (int b = (int)blockIdx.x * GROUPS + grp; b < n_pool; b += stride) {
        const int4 * kp = reinterpret_cast<const int4 *>(pooled + (size_t)b * HEADDIM + col * PER);
        int4 k0 = kp[0], k1 = kp[1];
        const uint32_t kd[8] = {(uint32_t)k0.x, (uint32_t)k0.y, (uint32_t)k0.z, (uint32_t)k0.w,
                                (uint32_t)k1.x, (uint32_t)k1.y, (uint32_t)k1.z, (uint32_t)k1.w};
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc += qh[2 * i] * __half2float(__ushort_as_half((unsigned short)(kd[i] & 0xffffu)));
            acc += qh[2 * i + 1] * __half2float(__ushort_as_half((unsigned short)(kd[i] >> 16)));
        }
        acc += xor_bcast(acc, 4);
        acc += xor_bcast(acc, 8);
        acc += xor_bcast(acc, 16);
        const float fold = fmaxf(0.f, acc) + fmaxf(0.f, xor_bcast(acc, 1)) +
                           fmaxf(0.f, xor_bcast(acc, 2)) + fmaxf(0.f, xor_bcast(acc, 3));
        if (head == 0) sc[b] = fold * scale;
    }
}

__device__ inline unsigned long long qsa_key64(float v, int b) {
    return ((unsigned long long)__float_as_uint(v) << 32) | (unsigned)(~b);
}

__global__ void k_qsa_topk_fused(const float * __restrict__ score, int * __restrict__ top,
                                 int T0, int max_pool, int ntok) {
    const int z = (int)blockIdx.x;
    if (z >= ntok) return;
    const int pos = T0 + z;
    const int n_pool = (pos + 1) / 4;
    const float * sc = score + (size_t)z * (size_t)max_pool;
    __shared__ int hist[256];
    __shared__ unsigned long long sprefix;
    __shared__ int srem, scount;
    const int tid = (int)threadIdx.x;
    if (tid == 0) { sprefix = 0; srem = 512; scount = 0; }
    __syncthreads();
    for (int pass = 7; pass >= 0; --pass) {
        const int shift = pass * 8;
        hist[tid] = 0;
        __syncthreads();
        for (int b = tid; b < n_pool; b += 256) {
            const unsigned long long key = qsa_key64(sc[b], b);
            const bool elig = (pass == 7) || ((key >> (shift + 8)) == sprefix);
            if (elig) atomicAdd(&hist[(key >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            const unsigned long long pre = sprefix;
            const int rem = srem;
            int above = 0, byte = 0;
            for (int j = 255; j >= 0; --j) {
                if (above + hist[j] >= rem) { byte = j; break; }
                above += hist[j];
            }
            sprefix = (pre << 8) | (unsigned long long)byte;
            srem = rem - above;
        }
        __syncthreads();
    }
    int * out = top + (size_t)z * 512;
    const unsigned long long thr = sprefix;
    extern __shared__ unsigned int sbits[];
    const int nwords = (n_pool + 31) >> 5;
    for (int w = tid; w < nwords; w += 256) sbits[w] = 0;
    __syncthreads();
    for (int b = tid; b < n_pool; b += 256) {
        if (qsa_key64(sc[b], b) >= thr) atomicOr(&sbits[b >> 5], 1u << (b & 31));
    }
    __syncthreads();
    // Emit in ascending block order: prefix-count the bitset words, then each thread writes its words'
    // set bits in order.  This makes the selected cell list ascending (and deterministically ordered).
    const int wpb = (nwords + 255) / 256;
    const int w0 = tid * wpb;
    const int w1 = w0 + wpb < nwords ? w0 + wpb : nwords;
    int cnt = 0;
    for (int w = w0; w < w1; ++w) cnt += __popc(sbits[w]);
    hist[tid] = cnt;
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int i = 0; i < 256; ++i) { const int c = hist[i]; hist[i] = acc; acc += c; }
    }
    __syncthreads();
    int at = hist[tid];
    for (int w = w0; w < w1; ++w) {
        unsigned int mask = sbits[w];
        while (mask) {
            const int bit = __ffs(mask) - 1;
            if (at < 512) out[at++] = w * 32 + bit;
            mask &= mask - 1;
        }
    }
}

__global__ void k_qsa_expand_pos(const int * __restrict__ top, int * __restrict__ sel,
                                 int T0, int max_sel) {
    const int z = (int)blockIdx.y;
    const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int pos = T0 + z;
    const int n_tail = (pos + 1) & 3;
    int * out = sel + (size_t)z * (size_t)max_sel;
    if (i < 2048) {
        const int b = top[(size_t)z * 512 + (i >> 2)];
        out[i] = b * 4 + (i & 3);
    } else if (i < 2048 + n_tail) {
        out[i] = pos - n_tail + 1 + (i - 2048);
    }
}

inline void launch_qsa_score_nt(const void * pooled, const float * q, float * score, int T0,
                                int max_pool, int ntok, hipStream_t s, const qsa_shape & Q = QSA_QWEN4) {
    int nvis = (T0 + ntok) / 4;
    int groups = 256 / 32;
    int bx = (nvis + groups - 1) / groups;
    if (bx < 1) bx = 1;
    if (bx > 240) bx = 240;
    dim3 grid((unsigned)bx, (unsigned)ntok);
    k_qsa_score_nt<128><<<grid, 256, 0, s>>>((const __half *)pooled, q, score, T0, max_pool, ntok);
}

inline void launch_qsa_topk_fused(const float * score, int * top, int T0, int max_pool, int ntok,
                                  hipStream_t s, int max_npool = 65536) {
    const int words = (max_npool + 31) / 32;
    k_qsa_topk_fused<<<(unsigned)ntok, 256, (size_t)words * sizeof(unsigned int), s>>>(
        score, top, T0, max_pool, ntok);
}

inline void launch_qsa_expand_pos(const int * top, int * sel, int T0, int max_sel, int ntok,
                                  int nsel_row, hipStream_t s) {
    dim3 grid((unsigned)((nsel_row + 255) / 256), (unsigned)ntok);
    k_qsa_expand_pos<<<grid, 256, 0, s>>>(top, sel, T0, max_sel);
}


} // namespace gfx906_qwen4
