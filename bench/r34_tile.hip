// r34_tile: does a K-loop GEMM -- one weight block feeding 16 tokens from an accumulator in registers --
// beat the shipped walk, which stages a whole activation row and keeps `BATCH` accumulators a lane?
//
// R122 read the dense half per shape and found every launch ~28 us whether it reads 2.2 MB or 26 MB, at
// 3% of the card's int8 issue rate and 10% of its bandwidth at the same time: the shipped kernel is
// latency-bound on per-lane work (one 34-byte weight block, one row and one token a lane), and depth makes
// it *worse* per byte because the token loop is inside the block loop.  The alternative is the classic
// shape, and the one Citron's `qwen4_dense_wmma` uses on this same model:
//
//   * a CTA owns RM rows and T tokens; the accumulator (RM x T) lives in registers across the K walk;
//   * one K-slice of the *activation* (T x LPR blocks) is staged in LDS, so the LDS is
//     `T*LPR*36` bytes -- 9 KB at T=16, 18 KB at T=32 -- and does not grow with `nblk`;
//   * each lane owns one block of the slice for 2 rows and dots it against all T tokens,
//     so a weight block is read once and used T times, and its cost per token falls with T.
//
// What this does *not* fix is the grid: rows are the x dimension, so a 260-row shape is 9 blocks of 240
// however deep the K loop is (that shape needs its K split, which the runner now does by default, R122).
//
//   ./build/r34_tile [--passes N]
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <functional>
#include <utility>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static void * dalloc_bytes(size_t n) {
    void * p = nullptr;
    HIPCHK(hipMalloc(&p, n));
    return p;
}
static float frand() { return (float)((rand() % 2001) - 1000) / 1000.f; }

static int g_last_ns = 1;          // the K-split an arm used, for the report
static int g_last_tokens = 64;     // tokens this arm actually wrote (T<64 arms leave the rest stale)

static double time_ms(hipStream_t s, int passes, const std::function<void()> & body) {
    double best = 1e9;
    for (int rep = 0; rep < 3; ++rep) {
        HIPCHK(hipStreamSynchronize(s));
        hipEvent_t e0, e1;
        HIPCHK(hipEventCreate(&e0));
        HIPCHK(hipEventCreate(&e1));
        HIPCHK(hipEventRecord(e0, s));
        for (int i = 0; i < passes; ++i) body();
        HIPCHK(hipEventRecord(e1, s));
        HIPCHK(hipEventSynchronize(e1));
        float ms = 0.f;
        HIPCHK(hipEventElapsedTime(&ms, e0, e1));
        best = std::min(best, (double)ms / passes);
        HIPCHK(hipEventDestroy(e0));
        HIPCHK(hipEventDestroy(e1));
    }
    return best;
}

// The K-loop arm: RM = 2 rows a lane group x 16 groups = 32 rows a CTA, T tokens, one accumulator a token
// a row in registers, one K-slice (LPR blocks = 512 values) of the activation in LDS.
template <int T, int RPW = 2, int NT = 256>
__global__ __launch_bounds__(NT, 2)
void k_gemm_q8_tile_bench(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                    const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                    float * __restrict__ out, int M, int nblk) {
    constexpr int LPR = 16;                 // lanes a row = blocks a K-slice (one block a lane)
    constexpr int NGRP = NT / LPR;          // lane groups a CTA
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;

    extern __shared__ int8_t smem[];
    int8_t * s_a = smem;                                    // T * LPR * 32
    float  * s_d = reinterpret_cast<float *>(smem + (size_t)T * LPR * 32);

    float acc[RPW][T];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;

    const int row0 = blockIdx.x * (NGRP * RPW);
    for (int b0 = 0; b0 < nblk; b0 += LPR) {
        const int nb = min(LPR, nblk - b0);
        for (int i = threadIdx.x; i < T * nb; i += NT) {
            const int t = i / nb, b = i - t * nb;
            const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * QK8_0) + 2 * (b0 + b);
            int4 * sp = reinterpret_cast<int4 *>(s_a + ((size_t)t * LPR + b) * QK8_0);
            sp[0] = ap[0];
            sp[1] = ap[1];
            s_d[(size_t)t * LPR + b] = __half2float(Ad[(size_t)t * nblk + b0 + b]);
        }
        __syncthreads();
        if (ll < nb) {
            const int blk = b0 + ll;
            const int4 * wp = nullptr;
            int w[8];
            float ws[RPW];
            const int8_t * wrow[RPW];
            const __half * drow[RPW];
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
                wp = reinterpret_cast<const int4 *>(wrow[r]) + 2 * blk;
                const int4 w0 = wp[0], w1 = wp[1];
                w[0] = w0.x; w[1] = w0.y; w[2] = w0.z; w[3] = w0.w;
                w[4] = w1.x; w[5] = w1.y; w[6] = w1.z; w[7] = w1.w;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int4 * ap = reinterpret_cast<const int4 *>(s_a + ((size_t)t * LPR + ll) * QK8_0);
                    const int4 a0 = ap[0], a1 = ap[1];
                    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    acc[r][t] += ws[r] * s_d[(size_t)t * LPR + ll] * (float)dot8_ilp4(w, a);
                }
            }
        }
        __syncthreads();
    }

    // one reduction a (row, token): LPR partials, log2(LPR) steps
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

// The K-split twin of `k_gemm_q8_tile_bench`: `blockIdx.y` picks one of `gridDim.y` interleaved slices of the
// K walk (`b0 += LPR * gridDim.y`), so the slices are balanced without aligning to anything and every CTA
// computes each row/token pair exactly once.  Partials go to `part[(slice * T + t) * M + row]`.
template <int T, int RPW = 2, int NT = 256>
__global__ __launch_bounds__(NT, 2)
void k_gemm_q8_tile_ks(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                       const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                       float * __restrict__ out, int M, int nblk) {
    constexpr int LPR = 16;
    constexpr int NGRP = NT / LPR;
    const int ll = threadIdx.x % LPR;
    const int grp = threadIdx.x / LPR;
    const int ns = gridDim.y, slice = blockIdx.y;

    extern __shared__ int8_t smem[];
    int8_t * s_a = smem;
    float  * s_d = reinterpret_cast<float *>(smem + (size_t)T * LPR * 32);

    float acc[RPW][T];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;

    const int row0 = blockIdx.x * (NGRP * RPW);
    for (int b0 = slice * LPR; b0 < nblk; b0 += LPR * ns) {
        const int nb = min(LPR, nblk - b0);
        for (int i = threadIdx.x; i < T * nb; i += NT) {
            const int t = i / nb, b = i - t * nb;
            const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * QK8_0) + 2 * (b0 + b);
            int4 * sp = reinterpret_cast<int4 *>(s_a + ((size_t)t * LPR + b) * QK8_0);
            sp[0] = ap[0];
            sp[1] = ap[1];
            s_d[(size_t)t * LPR + b] = __half2float(Ad[(size_t)t * nblk + b0 + b]);
        }
        __syncthreads();
        if (ll < nb) {
            const int blk = b0 + ll;
            float ws[RPW];
            const int8_t * wrow[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const int row = row0 + grp + r * NGRP;
                wrow[r] = row < M ? Wq + (size_t)row * nblk * QK8_0 : nullptr;
                ws[r] = row < M ? __half2float(Wd[(size_t)row * nblk + blk]) : 0.f;
            }
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (!wrow[r]) continue;
                const int4 * wp = reinterpret_cast<const int4 *>(wrow[r]) + 2 * blk;
                const int4 w0 = wp[0], w1 = wp[1];
                const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int4 * ap = reinterpret_cast<const int4 *>(s_a + ((size_t)t * LPR + ll) * QK8_0);
                    const int4 a0 = ap[0], a1 = ap[1];
                    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    acc[r][t] += ws[r] * s_d[(size_t)t * LPR + ll] * (float)dot8_ilp4(w, a);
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
            if (ll == 0) out[((size_t)slice * T + t) * M + row] = v;
        }
    }
}

// Sum `ns` partials per (token, row).  One thread a row, `T` tokens unrolled: `ns*T` floats a row is
// 256-1024 B, i.e. coalesced on the token axis only if M is the stride, so the loop order is (t, slice).
template <int T>
__global__ void k_reduce_partials(const float * __restrict__ part, float * __restrict__ out, int M, int ns) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        float v = 0.f;
        for (int s = 0; s < ns; ++s) v += part[((size_t)s * T + t) * M + row];
        out[(size_t)t * M + row] = v;
    }
}

template <int T, int RPW = 2, int NT = 256>
static double arm_tile(const void * Wq, const void * Wd, const void * Aq, const void * Ad, float * o,
                       int M, int nblk, hipStream_t s, int passes, double * dmax) {
    const size_t lds = (size_t)T * 16 * 36;
    const int rows = (NT / 16) * RPW;
    const int bx = (M + rows - 1) / rows;
    g_last_ns = 1; g_last_tokens = T;
    double us = time_ms(s, passes, [&] {
        k_gemm_q8_tile_bench<T, RPW, NT><<<bx, NT, lds, s>>>((const int8_t *)Wq, (const __half *)Wd,
                                                       (const int8_t *)Aq, (const __half *)Ad, o, M, nblk);
    }) * 1000.0;
    return us / T;
}

template <int T, int NS, int RPW = 2, int NT = 256>
static double arm_tile_split(const void * Wq, const void * Wd, const void * Aq, const void * Ad, float * o,
                             int M, int nblk, hipStream_t s, int passes, double * dmax) {
    g_last_tokens = T;
    // stream-K, done the cheap way: `NS` CTAs per row group walk interleaved K-slices and write partials,
    // then one reduce kernel sums them.  This is the shape that fixes a *grid*, not a kernel -- the same
    // inner loop as `arm_tile`, so the only difference is blocks in flight (and one extra read+write of
    // `NS*M*T` floats, which is why it must be timed with its reduce included).
    const size_t lds = (size_t)T * 16 * 36;
    const int rows = (NT / 16) * RPW;
    const int bx = (M + rows - 1) / rows;
    g_last_ns = NS;
    float * part = (float *)dalloc_bytes(sizeof(float) * (size_t)NS * T * M);
    double us = time_ms(s, passes, [&] {
        k_gemm_q8_tile_ks<T, RPW, NT><<<dim3(bx, NS), NT, lds, s>>>(
            (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, part, M, nblk);
        const int thr = 256;
        k_reduce_partials<T><<<(M + thr - 1) / thr, thr, 0, s>>>(part, o, M, NS);
    }) * 1000.0;
    HIPCHK(hipFree(part));
    return us / T;
}

// The arm the engine could ship: NS is chosen from the row count so the grid lands near 4 blocks a CU.
template <int T, int MAXNS, int RPW = 2, int NT = 256>
static double arm_tile_auto(const void * Wq, const void * Wd, const void * Aq, const void * Ad, float * o,
                            int M, int nblk, hipStream_t s, int passes, double * dmax) {
    g_last_tokens = T;
    const int rows = (NT / 16) * RPW;
    const int bx = (M + rows - 1) / rows;
    static int ns_seen = 0;
    int ns = (240 + bx - 1) / bx;                     // fill 240 blocks
    if (ns < 1) ns = 1;
    if (ns > MAXNS) ns = MAXNS;
    if (ns > nblk / 16) ns = nblk / 16 > 0 ? nblk / 16 : 1;
    if (ns <= 1) { g_last_ns = 1; return arm_tile<T, RPW, NT>(Wq, Wd, Aq, Ad, o, M, nblk, s, passes, dmax); }
    ns_seen = ns;
    g_last_ns = ns;
    const size_t lds = (size_t)T * 16 * 36;
    float * part = (float *)dalloc_bytes(sizeof(float) * (size_t)ns * T * M);
    double us = time_ms(s, passes, [&] {
        k_gemm_q8_tile_ks<T, RPW, NT><<<dim3(bx, ns), NT, lds, s>>>(
            (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, part, M, nblk);
        k_reduce_partials<T><<<(M + 255) / 256, 256, 0, s>>>(part, o, M, ns);
    }) * 1000.0;
    HIPCHK(hipFree(part));
    return us / T;
}

template <int T, int RPW, int LPR, int NT = 256>
static double arm_lpr(const void * Wq, const void * Wd, const void * Aq, const void * Ad, float * o,
                      int M, int nblk, hipStream_t s, int passes, double * dmax) {
    constexpr size_t lds = (size_t)T * LPR * 36;
    constexpr int rows = (NT / LPR) * RPW;
    const int bx = (M + rows - 1) / rows;
    g_last_ns = 1; g_last_tokens = T;
    double us = time_ms(s, passes, [&] {
        k_gemm_q8_tile<T, RPW, LPR, NT><<<bx, NT, lds, s>>>(
            (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, o, M, nblk);
    }) * 1000.0;
    return us / T;
}

template <int T, int D = 8>
static double arm_shipped(const void * Wq, const void * Wd, const void * Aq, const void * Ad, float * o,
                          int M, int nblk, hipStream_t s, int passes, double * dmax) {
    // the shipped shape: one launch a D-token group, which is what the runner issues at chunk 16/32 --
    // and D is 4 when 8 * nblk * 36 does not fit the LDS, which is the runner's own rule
    const int d = (size_t)D * (size_t)nblk * 36u <= 65536u ? D : 4;
    g_last_tokens = T;
    double us = time_ms(s, passes, [&] {
        for (int t = 0; t < T; t += d)
            launch_gemv_soa_lpr<D, true>((const int8_t *)Wq, (const __half *)Wd,
                                         (const int8_t *)Aq + (size_t)t * nblk * QK8_0,
                                         (const __half *)Ad + (size_t)t * nblk, o + (size_t)t * M, M, nblk, s);
    }) * 1000.0;
    return us / T;
}

struct Shape { const char * name; int M, K; };

int main(int argc, char ** argv) {
    int passes = 20;
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--passes") && i + 1 < argc) passes = atoi(argv[++i]);
    hipStream_t one;
    HIPCHK(hipStreamCreate(&one));

    const Shape shapes[] = {{"qkvz    ", 7520, 2048}, {"ssm_out ", 2048, 2048}, {"head    ", 248320, 2048},
                            {"mixdown ", 260, 8192}, {"hc_up   ", 8192, 256},  {"sh_gate ", 512, 2048},
                            {"wo      ", 2048, 4096}};
    const int MAXB = 64;              // R126: T=64 is the depth a chunk-64 would ask for

    struct Arm { const char * name; double (*fn)(const void *, const void *, const void *, const void *,
                                                 float *, int, int, hipStream_t, int, double *); };
    const Arm arms[] = {{"shipped lpr16 d8 d16", arm_shipped<16>}, {"tile T16 32r 256t", arm_tile<16, 2, 256>},
                        {"tile T16 16r 512t", arm_tile<16, 1, 512>}, {"tile T16 32r 512t", arm_tile<16, 2, 512>},
                        {"shipped lpr16 d8 d32", arm_shipped<32>}, {"tile T32 32r 512t", arm_tile<32, 2, 512>},
                        {"tile T32 16r 256t", arm_tile<32, 1, 256>},
                        {"tile T16 16r 256t", arm_tile<16, 1, 256>},
                        {"tile T32 32r 512t r1", arm_tile<32, 1, 512>},
                        {"tile T64 16r 256t", arm_tile<64, 1, 256>},
                        {"tile T64 32r 256t", arm_tile<64, 2, 256>},
                        {"tile T64 lpr8 32r", arm_lpr<64, 1, 8>},
                        {"tile T64 lpr4 64r", arm_lpr<64, 1, 4>},
                        {"tile T32 lpr8 32r", arm_lpr<32, 1, 8>},
                        {"tile T32 lpr4 64r", arm_lpr<32, 1, 4>},
                        {"tile T32 lpr4 128t", arm_lpr<32, 1, 4, 128>},
                        {"tile T32 lpr8 128t", arm_lpr<32, 1, 8, 128>},
                        {"tile T16 lpr4 128t", arm_lpr<16, 1, 4, 128>},
                        {"tile T16 lpr8 128t", arm_lpr<16, 1, 8, 128>},
                        {"tile T16 lpr4 256t", arm_lpr<16, 1, 4, 256>},
                        {"tile T16 lpr8 256t", arm_lpr<16, 1, 8, 256>},
                        {"tile T16 lpr16 128t", arm_lpr<16, 1, 16, 128>},
                        {"tile T64 lpr4 128t", arm_lpr<64, 1, 4, 128>},
                        {"tile T64 lpr8 128t", arm_lpr<64, 1, 8, 128>},
                        {"tile T64 lpr4 256t", arm_lpr<64, 1, 4, 256>},
                        {"tile T16 32r splitk2", arm_tile_split<16, 2>},
                        {"tile T16 32r splitk4", arm_tile_split<16, 4>},
                        {"tile T16 32r splitk8", arm_tile_split<16, 8>},
                        {"tile T16 32r autok", arm_tile_auto<16, 8>}};

    printf("r34_tile: us PER TOKEN.  A tile arm pays for one weight read per T tokens; the shipped arm pays\n"
           "          one per 8.  The trailing column is the tile arm's max |d| against the reference.\n");
    for (const Shape & sh : shapes) {
        const int nblk = sh.K / QK8_0;
        const size_t nq = (size_t)sh.M * nblk * QK8_0;
        int8_t * Wq = (int8_t *)dalloc_bytes(nq);
        __half * Wd = (__half *)dalloc_bytes(sizeof(__half) * (size_t)sh.M * nblk);
        int8_t * Aq = (int8_t *)dalloc_bytes((size_t)MAXB * (size_t)nblk * 32);
        __half * Ad = (__half *)dalloc_bytes(sizeof(__half) * (size_t)MAXB * nblk);
        float * o = (float *)dalloc_bytes(sizeof(float) * (size_t)MAXB * (size_t)sh.M);
        if (!Wq || !Wd || !Aq || !Ad || !o) { printf("%-8s out of memory, skipped\n", sh.name); continue; }
        std::vector<int8_t> hq(nq);
        for (auto & v : hq) v = (int8_t)((rand() % 255) - 127);
        std::vector<__half> hd((size_t)sh.M * nblk);
        for (auto & v : hd) v = (__half)(0.25f + 0.001f * (float)(rand() % 100));
        HIPCHK(hipMemcpy(Wq, hq.data(), nq, hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(Wd, hd.data(), sizeof(__half) * hd.size(), hipMemcpyHostToDevice));
        std::vector<int8_t> aq((size_t)MAXB * nblk * QK8_0);
        std::vector<__half> ad((size_t)MAXB * nblk);
        for (int t = 0; t < MAXB; ++t) {
            std::vector<float> x((size_t)sh.K);
            for (auto & v : x) v = frand();
            pack_q8_soa_row(x.data(), aq.data() + (size_t)t * nblk * QK8_0, ad.data() + (size_t)t * nblk, sh.K);
        }
        HIPCHK(hipMemcpy(Aq, aq.data(), aq.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(Ad, ad.data(), sizeof(__half) * ad.size(), hipMemcpyHostToDevice));
        std::vector<float> ref((size_t)MAXB * (size_t)sh.M);
        for (int t = 0; t < MAXB; ++t)
            launch_gemv_soa_deep<1, true>(Wq, Wd, (const int8_t *)Aq + (size_t)t * nblk * 32,
                                          Ad + (size_t)t * nblk, o + (size_t)t * sh.M, sh.M, nblk, one);
        HIPCHK(hipStreamSynchronize(one));
        HIPCHK(hipMemcpy(ref.data(), o, sizeof(float) * ref.size(), hipMemcpyDeviceToHost));

        const double mb = (double)sh.M * nblk * 32.0 / 1e6;
        const int bx = (sh.M + 31) / 32;
        printf("\n%s %dx%d  (weights %.1f MB, tile grid %d blocks)\n", sh.name, sh.M, sh.K, mb, bx);
        printf("%-20s | %7s %7s | %s\n", "arm", "us/tok", "GB/s", "max|d| vs B=1");
        for (const Arm & A : arms) {
            double d = 0.0;
            double us = A.fn(Wq, Wd, Aq, Ad, o, sh.M, nblk, one, passes, &d);
            // the comparison is against the reference for token 0 of the depth the arm just wrote
            HIPCHK(hipStreamSynchronize(one));
            std::vector<float> got((size_t)MAXB * (size_t)sh.M);
            HIPCHK(hipMemcpy(got.data(), o, sizeof(float) * got.size(), hipMemcpyDeviceToHost));
            double dm = 0.0;
            const int ncmp = std::min(MAXB, g_last_tokens);
            for (int t = 0; t < ncmp; ++t)
                for (int r = 0; r < sh.M; ++r)
                    dm = std::max(dm, (double)fabs(got[(size_t)t * sh.M + r] - ref[(size_t)t * sh.M + r]));
            const double per_token = mb / 16.0;               // the 16-token prompt every arm is timed on
            char note[32] = "";
            if (g_last_ns > 1) snprintf(note, sizeof(note), "  (K split %d)", g_last_ns);
            printf("%-22s | %7.2f %7.0f | %.1e%s\n", A.name, us, per_token / us * 1000.0, dm, note);
        }
        HIPCHK(hipFree(Wq)); HIPCHK(hipFree(Wd)); HIPCHK(hipFree(Aq)); HIPCHK(hipFree(Ad)); HIPCHK(hipFree(o));
    }
    HIPCHK(hipStreamDestroy(one));
    printf("\nA tile arm is worth the rewrite where its us/token is below the shipped arm's at the grid it\n"
           "can fill: rows are the x dimension, so a 260-row shape stays 9 blocks whatever the depth.\n");
    return 0;
}
