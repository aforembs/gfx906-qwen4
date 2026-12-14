// r32_deep: why does the deep arm get *slower per token* past BATCH 4?  (R112/R114 left it at 8)
//
// `r31_tile` reproduced the shape of the problem on the engine's own matrices (per token, head 248320x2048):
// deep B=1 721 us, B=4 227, B=8 273, B=16 770.  B=8 reads half the bytes of B=4 and is 20% slower, so past
// depth 4 the kernel is not limited by memory at all -- something in the loop stops scaling.
//
// This bench varies one thing at a time on a copy of the kernel:
//   A. the token loop's unroll (`#pragma unroll` N) -- full unroll keeps 8 token load sets live
//   B. `__launch_bounds__` (1 or 2 blocks per CU) -- the compiler's VGPR budget, and whether it spills
//   C. the LDS stride of the staged activation row (32 B as shipped, 48 B padded, 40 B)
//   D. rows per wave, with the same depth
//
// All arms are checked against the single-row arm (bit for bit: the residue walk and the reduction are
// untouched, so anything that differs is a bug in the arm, not a reassociation).
//
//   ./build/r32_deep [--passes N]
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <functional>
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

static double time_ms(hipStream_t s, int passes, const std::function<void()> & body) {
    double best = 1e9;
    for (int rep = 0; rep < 3; ++rep) {
        HIPCHK(hipStreamSynchronize(s));
        hipEvent_t e0, e1;
        HIPCHK(hipEventCreate(&e0));
        HIPCHK(hipEventCreate(&e1));
        HIPCHK(hipEventRecord(e0, s));
        for (int p = 0; p < passes; ++p) body();
        HIPCHK(hipEventRecord(e1, s));
        HIPCHK(hipEventSynchronize(e1));
        float ms = 0.f;
        HIPCHK(hipEventElapsedTime(&ms, e0, e1));
        HIPCHK(hipGetLastError());
        best = std::min(best, (double)ms / passes);
        HIPCHK(hipEventDestroy(e0));
        HIPCHK(hipEventDestroy(e1));
    }
    return best;
}

// The deep arm, with three knobs.  UNROLL = 0 means "the shipped full unroll"; STRIDE is the LDS bytes a
// staged activation block occupies (32 = shipped; > 32 pads, which changes the bank pattern a wave sees).
template <int BATCH, int UNROLL, int BPCU, int STRIDE, int MODE = 0>
__global__ __launch_bounds__(256, BPCU) void k_deep_var(const int8_t * __restrict__ Wq,
                                                        const __half * __restrict__ Wd,
                                                        const int8_t * __restrict__ Aq,
                                                        const __half * __restrict__ Ad,
                                                        float * __restrict__ out, int M, int nblk) {
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int npass = (nblk + WAVE - 1) / WAVE;

    extern __shared__ int8_t smem[];
    int8_t * s_a = smem;                                    // BATCH*nblk*STRIDE
    float  * s_d = reinterpret_cast<float *>(smem + (size_t)BATCH * nblk * STRIDE);

    for (int t = 0; t < BATCH; ++t) {
        for (int i = threadIdx.x; i < nblk; i += blockDim.x) {
            const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * 32) + 2 * i;
            int4 * sp = reinterpret_cast<int4 *>(s_a + ((size_t)t * nblk + i) * STRIDE);
            sp[0] = ap[0];
            sp[1] = ap[1];
            s_d[(size_t)t * nblk + i] = __half2float(Ad[(size_t)t * nblk + i]);
        }
    }
    __syncthreads();

    const int stride = gridDim.x * nwave;
    for (int row = blockIdx.x * nwave + wave; row < M; row += stride) {
        float acc[BATCH];
#pragma unroll
        for (int t = 0; t < BATCH; ++t) acc[t] = 0.f;

        const int8_t * wrow = Wq + (size_t)row * nblk * 32;
        const __half * drow = Wd + (size_t)row * nblk;
#pragma unroll 1
        for (int p = 0; p < npass; ++p) {
            const int blk = p * WAVE + lane;
            if (blk >= nblk) continue;
            const int4 * wp = reinterpret_cast<const int4 *>(wrow) + 2 * blk;
            const int4 w0 = wp[0];
            const int4 w1 = wp[1];
            const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const float ws = __half2float(drow[blk]);
            if constexpr (MODE == 4) {                 // full arithmetic, no 64-lane reduction
#pragma unroll
                for (int t = 0; t < BATCH; ++t) {
                    const int4 * ap = reinterpret_cast<const int4 *>(s_a + ((size_t)t * nblk + blk) * STRIDE);
                    const int4 a0 = ap[0], a1 = ap[1];
                    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    acc[t] += ws * s_d[(size_t)t * nblk + blk] * (float)dot8_ilp4(w, a);
                }
            } else if constexpr (MODE == 2) {                 // weights only: sum the block, no activation
#pragma unroll
                for (int t = 0; t < BATCH; ++t) acc[t] += ws * (float)(w[0] + w[1] + w[7]);
            } else if constexpr (MODE == 3) {          // LDS only: a fixed block, read per row
                const int4 * ap = reinterpret_cast<const int4 *>(s_a + ((size_t)0 * nblk + blk) * STRIDE);
                const int4 a0 = ap[0], a1 = ap[1];
                const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                for (int t = 0; t < BATCH; ++t) acc[t] += ws * (float)dot8_ilp4(w, a);
            } else if constexpr (UNROLL == 0) {
#pragma unroll
                for (int t = 0; t < BATCH; ++t) {
                    const int4 * ap = reinterpret_cast<const int4 *>(s_a + ((size_t)t * nblk + blk) * STRIDE);
                    const int4 a0 = ap[0], a1 = ap[1];
                    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    acc[t] += ws * s_d[(size_t)t * nblk + blk] * (float)dot8_ilp4(w, a);
                }
            } else {
#pragma unroll UNROLL
                for (int t = 0; t < BATCH; ++t) {
                    const int4 * ap = reinterpret_cast<const int4 *>(s_a + ((size_t)t * nblk + blk) * STRIDE);
                    const int4 a0 = ap[0], a1 = ap[1];
                    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    acc[t] += ws * s_d[(size_t)t * nblk + blk] * (float)dot8_ilp4(w, a);
                }
            }
        }
        if constexpr (MODE == 4) {
#pragma unroll
            for (int t = 0; t < BATCH; ++t)
                if (lane == 0) out[(size_t)t * M + row] = acc[t];
        } else {
#pragma unroll
            for (int t = 0; t < BATCH; ++t) {
                const float v = wave_sum(acc[t], lane);
                if (lane == 0) out[(size_t)t * M + row] = v;
            }
        }
    }
}

template <int BATCH, int UNROLL, int BPCU, int STRIDE, int MODE = 0>
static void launch_deep_var(const void * Wq, const void * Wd, const void * Aq, const void * Ad, float * out,
                            int M, int nblk, hipStream_t s) {
    const size_t lds = (size_t)BATCH * nblk * STRIDE + (size_t)BATCH * nblk * sizeof(float);
    int bx = (M + 1) / 2;
    if (bx < 1) bx = 1;
    if (bx > 240) bx = 240;
    k_deep_var<BATCH, UNROLL, BPCU, STRIDE, MODE><<<bx, 256, lds, s>>>(
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out, M, nblk);
}

// A wave can hold more than one row.  LPR lanes own a row (LPR divides the 64-lane wave, so 64/LPR rows
// run in one wave); the reduction is then log2(LPR) shuffled steps that serve 64/LPR rows at once, instead
// of 6 steps serving one.  It reassociates that row's sum -- the terms are the same, their grouping is not
// -- so this arm is *not* bit-identical to the single-row arm, and the bench prints it as non-exact on
// purpose: the question is what that costs against the 2.13x the reduction is worth at depth 8.
//
// Blocks per lane: residue `lane % LPR`, walk `p*LPR + residue`, so a wave reads LPR *consecutive* blocks
// per row (LPR=16: 512 B a row, four rows in flight).
template <int BATCH, int LPR, int STRIDE>
__global__ __launch_bounds__(256) void k_lpr(const int8_t * __restrict__ Wq, const __half * __restrict__ Wd,
                                             const int8_t * __restrict__ Aq, const __half * __restrict__ Ad,
                                             float * __restrict__ out, int M, int nblk) {
    constexpr int RPW = WAVE / LPR;                  // rows per wave
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = blockDim.x / WAVE;
    const int rsub = lane / LPR;                     // row within the wave
    const int bres = lane - rsub * LPR;              // block residue within the group
    const int npass = (nblk + LPR - 1) / LPR;

    extern __shared__ int8_t smem[];
    int8_t * s_a = smem;
    float  * s_d = reinterpret_cast<float *>(smem + (size_t)BATCH * nblk * STRIDE);
    for (int t = 0; t < BATCH; ++t)
        for (int i = threadIdx.x; i < nblk; i += blockDim.x) {
            const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * 32) + 2 * i;
            int4 * sp = reinterpret_cast<int4 *>(s_a + ((size_t)t * nblk + i) * STRIDE);
            sp[0] = ap[0];
            sp[1] = ap[1];
            s_d[(size_t)t * nblk + i] = __half2float(Ad[(size_t)t * nblk + i]);
        }
    __syncthreads();

    const int stride = gridDim.x * nwave * RPW;
    for (int r0 = (blockIdx.x * nwave + wave) * RPW + rsub; r0 < M; r0 += stride) {
        const int row = r0;
        float acc[BATCH];
#pragma unroll
        for (int t = 0; t < BATCH; ++t) acc[t] = 0.f;
        const int8_t * wrow = Wq + (size_t)row * nblk * 32;
        const __half * drow = Wd + (size_t)row * nblk;
#pragma unroll 1
        for (int p = 0; p < npass; ++p) {
            const int blk = p * LPR + bres;
            if (blk >= nblk) continue;
            const int4 * wp = reinterpret_cast<const int4 *>(wrow) + 2 * blk;
            const int4 w0 = wp[0], w1 = wp[1];
            const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const float ws = __half2float(drow[blk]);
#pragma unroll
            for (int t = 0; t < BATCH; ++t) {
                const int4 * ap = reinterpret_cast<const int4 *>(s_a + ((size_t)t * nblk + blk) * STRIDE);
                const int4 a0 = ap[0], a1 = ap[1];
                const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                acc[t] += ws * s_d[(size_t)t * nblk + blk] * (float)dot8_ilp4(w, a);
            }
        }
#pragma unroll
        for (int t = 0; t < BATCH; ++t) {
            float v = acc[t];
#pragma unroll
            for (int off = LPR / 2; off > 0; off >>= 1) v += xor_bcast(v, off);
            if (bres == 0) out[(size_t)t * M + row] = v;
        }
    }
}

template <int BATCH, int LPR, int STRIDE = 32>
static void launch_lpr(const void * Wq, const void * Wd, const void * Aq, const void * Ad, float * out,
                       int M, int nblk, hipStream_t s) {
    const size_t lds = (size_t)BATCH * nblk * STRIDE + (size_t)BATCH * nblk * sizeof(float);
    const int rpw = WAVE / LPR;
    int bx = (M + rpw - 1) / rpw;
    if (bx < 1) bx = 1;
    if (bx > 240) bx = 240;
    k_lpr<BATCH, LPR, STRIDE><<<bx, 256, lds, s>>>(
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out, M, nblk);
}

// ---- one row of the table: depth B, every variant, checked against the B=1 reference
struct Ctx {
    const void * Wq; const void * Wd; const void * Aq; const void * Ad;
    float * o; int M, nblk; hipStream_t s; int passes;
    const std::vector<float> * ref;
};

template <int B, int U, int BPCU, int STRIDE>
static double time_variant(const Ctx & c, double * dmax) {
    if ((size_t)B * (size_t)c.nblk * (STRIDE + 4) > 65536u) { *dmax = 0.0; return 1e9; }
    const double ms = time_ms(c.s, std::max(1, c.passes / std::max(1, B / 4)), [&] {
        launch_deep_var<B, U, BPCU, STRIDE>(c.Wq, c.Wd, c.Aq, c.Ad, c.o, c.M, c.nblk, c.s);
    });
    // exactness: every token against the single-row reference
    HIPCHK(hipStreamSynchronize(c.s));
    launch_deep_var<B, U, BPCU, STRIDE>(c.Wq, c.Wd, c.Aq, c.Ad, c.o, c.M, c.nblk, c.s);
    HIPCHK(hipStreamSynchronize(c.s));
    std::vector<float> got((size_t)B * (size_t)c.M);
    HIPCHK(hipMemcpy(got.data(), c.o, sizeof(float) * got.size(), hipMemcpyDeviceToHost));
    *dmax = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
        *dmax = std::max(*dmax, (double)fabsf(got[i] - (*c.ref)[i]));
    return 1e3 * ms / B;                     // us per token
}

template <int B>
static void table_row(const Ctx & c) {
    const int NV = 8;
    double us[NV], dm[NV];
    us[0] = time_variant<B, 0, 0, 32>(c, &dm[0]);
    us[1] = time_variant<B, 1, 0, 32>(c, &dm[1]);
    us[2] = time_variant<B, 2, 0, 32>(c, &dm[2]);
    us[3] = time_variant<B, 4, 0, 32>(c, &dm[3]);
    us[4] = time_variant<B, 0, 1, 32>(c, &dm[4]);
    us[5] = time_variant<B, 0, 2, 32>(c, &dm[5]);
    us[6] = time_variant<B, 0, 0, 48>(c, &dm[6]);
    us[7] = time_variant<B, 1, 0, 48>(c, &dm[7]);
    int bi = 0;
    for (int i = 1; i < NV; ++i) if (us[i] < us[bi]) bi = i;
    printf("B=%-6d |", B);
    for (int i = 0; i < NV; ++i) printf(" %7.1f%c", us[i], dm[i] == 0.0 ? ' ' : '!');
    printf(" | %5.1f us/token\n", us[bi]);
}

// what limits a depth: the same loop with the dot removed (weights only), with the weight read replaced
// by a constant block (LDS only), and as shipped.  Not exact -- a decomposition, not a candidate.
template <int B>
static void partition(const Ctx & c) {
    const int passes = std::max(1, c.passes / std::max(1, B / 4));
    auto th = [&](auto mode_tag) {
        constexpr int M0 = decltype(mode_tag)::value;
        return 1e3 * time_ms(c.s, passes, [&] {
            launch_deep_var<B, 0, 0, 32, M0>(c.Wq, c.Wd, c.Aq, c.Ad, c.o, c.M, c.nblk, c.s);
        }) / B;
    };
    const double all = th(std::integral_constant<int, 0>{});
    const double wonly = th(std::integral_constant<int, 2>{});
    const double lonly = th(std::integral_constant<int, 3>{});
    const double nored = th(std::integral_constant<int, 4>{});
    const double gb = (double)c.M * (double)c.nblk * 32.0 / 1e9;
    printf("%-8d | %7.1f %7.1f %7.1f %7.1f | no-reduction %.2fx faster, %.0f GB/s of weights\n", B, all,
           wonly, lonly, nored, all / nored, gb / (all / 1e3));
}

// The price of the exact 64-lane reduction: `k_gemv_row_lane` gives a lane a whole row, so the sum never
// leaves the lane and there is no `wave_sum` per (row, token) -- at the cost of a different summation
// order (and, on some shapes, a K split that needs a second reduce launch).  Timed per token at depth
// 1..8, and diffed against the deep arm: the diff is what "reassociation" looks like in logits.
template <int B>
static void row_lane_row(const Ctx & c, double * dmax) {
    float * part = (float *)dalloc_bytes(sizeof(float) * (size_t)16 * (size_t)B * (size_t)c.M);
    double bestv = 1e9; int bestk = 1;
    for (int k : {1, 2, 4, 8}) {
        if (c.nblk % k || c.nblk / k < 2) continue;
        const double us = 1e3 * time_ms(c.s, std::max(1, c.passes / std::max(1, B / 4)), [&] {
            launch_gemv_row_lane(c.Wq, c.Wd, c.Aq, c.Ad, k == 1 ? c.o : part, c.o, c.M, c.nblk, B, k, c.s);
        }) / B;
        if (us < bestv) { bestv = us; bestk = k; }
    }
    launch_gemv_row_lane(c.Wq, c.Wd, c.Aq, c.Ad, bestk == 1 ? c.o : part, c.o, c.M, c.nblk, B, bestk, c.s);
    HIPCHK(hipStreamSynchronize(c.s));
    std::vector<float> got((size_t)B * (size_t)c.M);
    HIPCHK(hipMemcpy(got.data(), c.o, sizeof(float) * got.size(), hipMemcpyDeviceToHost));
    *dmax = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
        *dmax = std::max(*dmax, (double)fabsf(got[i] - (*c.ref)[i]));
    printf("B=%-6d |%7.1f (ksplit %d)%s\n", B, bestv, bestk, *dmax == 0.0 ? " exact!" : "");
    HIPCHK(hipFree(part));
}

template <int B, int LPR>
static double lpr_one(const Ctx & c, double * dmax) {
    if ((size_t)B * (size_t)c.nblk * 36u > 65536u) return 1e9;
    const double us = 1e3 * time_ms(c.s, std::max(1, c.passes / std::max(1, B / 4)), [&] {
        launch_lpr<B, LPR>(c.Wq, c.Wd, c.Aq, c.Ad, c.o, c.M, c.nblk, c.s);
    }) / B;
    launch_lpr<B, LPR>(c.Wq, c.Wd, c.Aq, c.Ad, c.o, c.M, c.nblk, c.s);
    HIPCHK(hipStreamSynchronize(c.s));
    std::vector<float> got((size_t)B * (size_t)c.M);
    HIPCHK(hipMemcpy(got.data(), c.o, sizeof(float) * got.size(), hipMemcpyDeviceToHost));
    *dmax = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
        *dmax = std::max(*dmax, (double)fabsf(got[i] - (*c.ref)[i]));
    return us;
}

static void lpr_table(const Ctx & c) {
    double d;
    const double a1 = lpr_one<4, 64>(c, &d), a2 = lpr_one<4, 32>(c, &d), a3 = lpr_one<4, 16>(c, &d),
                 a4 = lpr_one<4, 8>(c, &d);
    const double b1 = lpr_one<8, 64>(c, &d), b2 = lpr_one<8, 32>(c, &d), b3 = lpr_one<8, 16>(c, &d),
                 b4 = lpr_one<8, 8>(c, &d);
    const double c1 = lpr_one<16, 64>(c, &d), c2 = lpr_one<16, 32>(c, &d), c3 = lpr_one<16, 16>(c, &d),
                 c4 = lpr_one<16, 8>(c, &d);
    const double e1 = lpr_one<24, 64>(c, &d), e2 = lpr_one<24, 32>(c, &d), e3 = lpr_one<24, 16>(c, &d),
                 e4 = lpr_one<24, 8>(c, &d);
    double dm8 = 0.0;
    lpr_one<8, 16>(c, &dm8);
    printf("%-8s | %7.1f %7.1f %7.1f %7.1f | lpr 64\n", "lpr64", a1, b1, c1, e1);
    printf("%-8s | %7.1f %7.1f %7.1f %7.1f | lpr 32\n", "lpr32", a2, b2, c2, e2);
    printf("%-8s | %7.1f %7.1f %7.1f %7.1f | lpr 16, max|d| %.2e at B=8\n", "lpr16", a3, b3, c3, e3, dm8);
    printf("%-8s | %7.1f %7.1f %7.1f %7.1f | lpr 8\n", "lpr8", a4, b4, c4, e4);
}

struct Shape { const char * name; int M, K; };

int main(int argc, char ** argv) {
    int passes = 20;
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--passes") && i + 1 < argc) passes = atoi(argv[++i]);
    hipStream_t one;
    HIPCHK(hipStreamCreate(&one));

    const Shape shapes[] = {{"qkvz    ", 7520, 2048}, {"ssm_out ", 2048, 2048}, {"head    ", 248320, 2048}};
    const int MAXB = 28;

    printf("r32_deep: the deep arm at depth, one knob at a time -- us PER TOKEN (lower is better)\n"
           "          uN = token loop unrolled N; bpcuN = __launch_bounds__(256, N); strN = LDS stride N B\n");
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

        printf("\n%s %dx%d\n%-8s | %7s %7s %7s %7s %7s %7s %7s %7s | \n", sh.name, sh.M, sh.K, "depth",
               "full u", "u1", "u2", "u4", "bpcu1", "bpcu2", "str48", "u1 s48");
        Ctx c{Wq, Wd, Aq, Ad, o, sh.M, nblk, one, passes, &ref};
        table_row<4>(c);
        table_row<8>(c);
        table_row<16>(c);
        table_row<24>(c);
        table_row<28>(c);
        printf("%-8s | %7s %7s %7s %7s |\n", "depth", "both", "w-only", "lds-only", "no-reduce");
        partition<4>(c);
        partition<8>(c);
        printf("%-8s | %7s %7s %7s %7s | %s\n", "lpr", "B=4", "B=8", "B=16", "B=24", "max|d| at B=8");
        lpr_table(c);
        printf("%-8s | %7s %7s |\n", "row_lane", "us/tok", "max|d|");
        double dm = 0.0;
        row_lane_row<1>(c, &dm);
        row_lane_row<2>(c, &dm);
        row_lane_row<4>(c, &dm);
        row_lane_row<8>(c, &dm);
        HIPCHK(hipFree(Wq)); HIPCHK(hipFree(Wd)); HIPCHK(hipFree(Aq)); HIPCHK(hipFree(Ad)); HIPCHK(hipFree(o));
    }
    HIPCHK(hipStreamDestroy(one));
    printf("\n'!' after a number means max|d| against the single-row arm is not zero (an arithmetic change).\n");
    return 0;
}
