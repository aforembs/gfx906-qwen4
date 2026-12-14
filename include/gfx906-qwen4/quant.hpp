// Quantising an *activation* on the device.
//
// Every GEMV in this engine reads a Q8_0 SoA row (`pack_q8_soa_row`'s layout: 32 int8 values then a
// fp16 scale, both planes separated).  Until now every caller packed on the **host**, because every
// caller in the harness already had the activation in a `std::vector<float>` — it was the natural
// place to put it.  An engine cannot: `mixed` is produced by a kernel, read by five GEMVs, and
// shipping it to the host and back costs a stream sync (~20-30 us) for 8 kB of traffic.  Measured in
// `r27_runner`, that was nine of the ten host round trips a block makes — the whole loop was
// dominated by them, not by the 3.2 GB of weights a token actually reads.
//
// This is `pack_q8_soa_row` as a kernel: same rounding (`lrintf(x / (amax/127))`), same block size,
// same two-plane layout, so a row packed here and a row packed on the host are byte-identical.  That
// is the check (`quant_q8_ref` is the host function, called on the same bytes), and it is exact
// rather than approximate — the tolerances below are 0.
#pragma once

#include "gfx906-qwen4/q8.hpp"
// Include *after* kernels/q8_gemv.hip: WAVE and xor_bcast live there.

namespace gfx906_qwen4 {

// One block per token, `threads/64` waves, two lanes per Q8 block, each lane owning 16 of the block's
// 32 values — the same shape as `k_rmsnorm_q8_block` minus the norm, so the two agree about rounding.
// `NB` passes of `NB * (threads/64) * 32` blocks cover the row; the launcher picks the smallest that
// fits.  Idle passes skip their loads but every wave still reaches the barrier: the v3 hang rule.
template <int NB>
__global__ void k_quant_q8_soa(const float * __restrict__ x, int8_t * __restrict__ qs,
                               __half * __restrict__ d, int nblk, int ntok) {
    const int lane = (int)(threadIdx.x % WAVE);
    const int wave = (int)(threadIdx.x / WAVE);
    const int nwave = (int)(blockDim.x / WAVE);
    const int t = (int)blockIdx.x;
    const bool live = t < ntok;
    // a row is `nblk` blocks and both planes are strided by it.  Until R83 only `x` was: every caller
    // packed one row (ntok = 1), where the omission is invisible, and the eight routed slots that want
    // one launch found it -- rows 1..7 wrote over row 0's.
    x += (size_t)(live ? t : 0) * nblk * QK8_0;
    qs += (size_t)(live ? t : 0) * nblk * QK8_0;
    d += (size_t)(live ? t : 0) * nblk;
    const int sub = lane & 1;                      // which half of the block this lane owns
    const int per = (WAVE / 2) * nwave;            // blocks per pass over the whole block
    if (!live) return;                             // block-uniform, so no barrier is skipped

#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int blk = wave * (WAVE / 2) + (lane >> 1) + b * per;
        if (blk >= nblk) continue;
        const float * xp = x + (size_t)blk * QK8_0 + sub * 16;
        float v[16];
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) { v[i] = xp[i]; amax = fmaxf(amax, fabsf(v[i])); }
        amax = fmaxf(amax, xor_bcast(amax, 1));     // the block's amax over both halves
        const float dd = amax / 127.f;
        const float rcp = dd != 0.f ? 1.f / dd : 0.f;
        if (sub == 0) d[blk] = __float2half(dd);
        int8_t * q = qs + (size_t)blk * QK8_0 + sub * 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) q[i] = (int8_t)lrintf(v[i] * rcp);
    }
}

// ntok > 1 packs *ntok* consecutive rows of `nblk` blocks: `x` and `d` are both strided by the row, which
// `d` was not until R83 -- with ntok = 1 (every caller until then) every row's scales landed on row 0's,
// so the bug was invisible and the multi-row launch that the eight routed slots need found it at once.
// R101 (reverted): widening this launch so `ntok = 1` packs a row with more than four waves was worth
// 1% of the token and **moved the harness's own KL from under its 1e-2 gate to 1.082e-02** (544/545
// rungs), because the block's arithmetic is not independent of its width -- the wave count feeds the
// per-block reduction.  The 3.5 us a pack stays until that kernel is properly re-derived; a 1% win is
// not worth an arithmetic change the gate rejects.
inline void launch_quant_q8(const float * x, int8_t * qs, __half * d, int nblk, int ntok,
                            hipStream_t s, int threads = 256) {
    const int nwave = threads / WAVE;
    const int cover = nwave * (WAVE / 2);
    if (nblk > cover * 4) { fprintf(stderr, "quant_q8: nblk %d > %d\n", nblk, cover * 4); abort(); }
    if (nblk <= cover)          k_quant_q8_soa<1><<<ntok, threads, 0, s>>>(x, qs, d, nblk, ntok);
    else if (nblk <= cover * 2) k_quant_q8_soa<2><<<ntok, threads, 0, s>>>(x, qs, d, nblk, ntok);
    else                        k_quant_q8_soa<4><<<ntok, threads, 0, s>>>(x, qs, d, nblk, ntok);
}

// The host definition, called on the same bytes: `pack_q8_soa_row` is it.
inline void quant_q8_ref(const float * x, int8_t * qs, __half * d, int n) {
    pack_q8_soa_row(x, qs, d, n);
}

} // namespace gfx906_qwen4
