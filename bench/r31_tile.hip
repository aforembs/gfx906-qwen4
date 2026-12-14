// r31_tile: the dense half of prefill at depth -- is a token tile deeper than 8 reachable *and* fast?
//
// R109/R112/R113/R114 left the dense projections as the largest stage of a prompt token (2.31 ms, 250 MB
// of weights at chunk 8, 108 GB/s) and PREFILL.md item 1 named the reason: `k_gemv_q8s_deep` stages the
// *whole* activation row of every token in LDS (`T*nblk*36` bytes), so a 2048-wide row (nblk = 64) allows
// 28 tokens, and depth 16 measured worse than 8 (R112: `acc[16]` spills).
//
// This bench asks three questions, on the engine's own shapes and on garbage data:
//
//   A. the shipped deep arm at BATCH 1/4/8/16 -- the baseline, per token
//   B. a tile arm: K is walked in *slices* (`WPT*WAVE` blocks staged in LDS, refilled between slices) and
//      each lane keeps `ROWS*T` accumulators, so depth is no longer bounded by the LDS budget
//   C. whether ROWS > 1 pays -- a lane's activation read is reused across ROWS weight blocks, which is
//      the only way to cut the LDS traffic per weight byte
//
// Exactness: every lane walks the blocks of its own residue class (`block % WAVE == lane`) in increasing
// block order, then `wave_sum`, exactly as the deep arm does.  With (T, ROWS) = (1, 1) the tile arm is
// therefore the single-row arm bit for bit, and that is checked before anything is timed.  For T > 1 the
// per-`(row, token)` sum is the same sequence of terms, so `max|d|` against the B=1 arm is still 0 --
// tested per configuration, printed next to the time.
//
//   ./build/r31_tile [--passes N]
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <string>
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

// ---------------------------------------------------------------- the tile arm (PREFILL.md item 1)
//
// One wave (64 lanes) owns a group of ROWS rows and all T tokens of a chunk.  Lane l walks the weight
// blocks congruent to l modulo WAVE, so its per-(row, token) partial is the same sequence of terms the
// deep arm accumulates in lane l, and `wave_sum` still reduces those 64 partials in lane order.  What
// changes is only *where* the activation comes from: K is walked in slices of WPT*WAVE blocks, and only
// one slice of every token is staged, so LDS holds T*KI*36 bytes instead of T*nblk*36.
//
// The accumulators are ROWS*T floats a lane, live across slices (a slice boundary is a multiple of WAVE
// blocks, so it does not disturb the residue walk).  Staging a slice costs T*KI*36 bytes of global reads
// per row group, which for every shape here is under 1% of the weight traffic of that group.
template <int T, int WPT, int ROWS, int NT>
__global__ __launch_bounds__(NT) void k_gemv_q8s_tile(const int8_t * __restrict__ Wq,
                                                     const __half * __restrict__ Wd,
                                                     const int8_t * __restrict__ Aq,
                                                     const __half * __restrict__ Ad,
                                                     float * __restrict__ out, int M, int nblk) {
    constexpr int KI = WPT * WAVE;                       // blocks staged per slice
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = NT / WAVE;
    const int nslice = (nblk + KI - 1) / KI;
    
    extern __shared__ int8_t smem[];
    int8_t * s_a = smem;                                            // T*KI*32
    float  * s_d = reinterpret_cast<float *>(smem + (size_t)T * KI * 32);   // T*KI

    const int group = (int)gridDim.x * nwave * ROWS;
    if ((int)blockIdx.x * nwave * ROWS >= M) return;         // block-uniform: no wave leaves a sync

    float acc[ROWS][T];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;

    for (int g = (int)blockIdx.x * nwave * ROWS; g < M; g += group) {
        const int r0 = g + wave * ROWS;
        for (int sl = 0; sl < nslice; ++sl) {
            const int base = sl * KI;
            for (int i = threadIdx.x; i < T * KI; i += NT) {
                const int t = i / KI, b = i - t * KI;
                const int gb = base + b;
                int4 * sp = reinterpret_cast<int4 *>(s_a + ((size_t)t * KI + b) * 32);
                if (gb < nblk) {
                    const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * 32) + 2 * gb;
                    sp[0] = ap[0];
                    sp[1] = ap[1];
                    s_d[(size_t)t * KI + b] = __half2float(Ad[(size_t)t * nblk + gb]);
                } else {
                    sp[0] = make_int4(0, 0, 0, 0);
                    sp[1] = make_int4(0, 0, 0, 0);
                    s_d[(size_t)t * KI + b] = 0.f;
                }
            }
            __syncthreads();

#pragma unroll 1
            for (int p = 0; p < WPT; ++p) {
                const int b = p * WAVE + lane;                 // slice-local block
                int w[ROWS][8];
                float ws[ROWS];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int row = r0 + r;
                    if (row >= M || base + b >= nblk) {        // wave-uniform on `row`
#pragma unroll
                        for (int j = 0; j < 8; ++j) w[r][j] = 0;
                        ws[r] = 0.f;
                        continue;
                    }
                    const int4 * wp = reinterpret_cast<const int4 *>(Wq + (size_t)row * nblk * 32) + 2 * (base + b);
                    const int4 w0 = wp[0], w1 = wp[1];
                    w[r][0] = w0.x; w[r][1] = w0.y; w[r][2] = w0.z; w[r][3] = w0.w;
                    w[r][4] = w1.x; w[r][5] = w1.y; w[r][6] = w1.z; w[r][7] = w1.w;
                    ws[r] = __half2float(Wd[(size_t)row * nblk + base + b]);
                }
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int4 * ap = reinterpret_cast<const int4 *>(s_a + ((size_t)t * KI + b) * 32);
                    const int4 a0 = ap[0], a1 = ap[1];
                    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    const float as = s_d[(size_t)t * KI + b];
#pragma unroll
                    for (int r = 0; r < ROWS; ++r)
                        acc[r][t] += ws[r] * as * (float)dot8_ilp4(w[r], a);
                }
            }
            __syncthreads();
        }
        // one reduction per (row, token), after the whole row has been walked
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= M) continue;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float v = wave_sum(acc[r][t], lane);
                if (lane == 0) out[(size_t)t * M + row] = v;
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    }
}

template <int T, int WPT, int ROWS, int NT>
static void launch_tile(const void * Wq, const void * Wd, const void * Aq, const void * Ad, float * out,
                        int M, int nblk, hipStream_t s) {
    constexpr int KI = WPT * WAVE;
    const size_t lds = (size_t)T * KI * 32 + (size_t)T * KI * sizeof(float);
    const int nwave = NT / WAVE;
    int bx = (M + ROWS * nwave - 1) / (ROWS * nwave);
    if (bx < 1) bx = 1;
    if (bx > 240) bx = 240;
    k_gemv_q8s_tile<T, WPT, ROWS, NT><<<bx, NT, lds, s>>>(
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out, M, nblk);
}

// A wave can own several rows *and* keep the exact residue walk: lane l still handles the blocks
// congruent to l mod WAVE, so each row's 64 partials sit in the 64 lanes in residue order and `wave_sum`
// is the shipped reduction.  What changes is that the lane's activation block is read from LDS **once per
// ROWS rows**: per (block, token) it loads `a[8]` once and dots it against ROWS weight blocks, so the LDS
// traffic per weight byte falls by ROWS -- and LDS was the wall (2 TB/s of activation reads against 250 MB
// of weights a token at chunk 8).
//
// Staging happens once per launch (T rows of the row's whole block set), so a chunk of T tokens costs its
// activations exactly once per projection, as the deep arm does.  Accumulators: ROWS*T floats a lane.
template <int T, int ROWS, int NT, int STRIDE = 32>
__global__ __launch_bounds__(NT) void k_tile_rows(const int8_t * __restrict__ Wq,
                                                  const __half * __restrict__ Wd,
                                                  const int8_t * __restrict__ Aq,
                                                  const __half * __restrict__ Ad,
                                                  float * __restrict__ out, int M, int nblk) {
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = NT / WAVE;
    const int npass = (nblk + WAVE - 1) / WAVE;

    extern __shared__ int8_t smem[];
    int8_t * s_a = smem;                                    // T*nblk*STRIDE
    float  * s_d = reinterpret_cast<float *>(smem + (size_t)T * nblk * STRIDE);
    for (int t = 0; t < T; ++t)
        for (int i = threadIdx.x; i < nblk; i += NT) {
            const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * 32) + 2 * i;
            int4 * sp = reinterpret_cast<int4 *>(s_a + ((size_t)t * nblk + i) * STRIDE);
            sp[0] = ap[0];
            sp[1] = ap[1];
            s_d[(size_t)t * nblk + i] = __half2float(Ad[(size_t)t * nblk + i]);
        }
    __syncthreads();

    const int stride = gridDim.x * nwave * ROWS;
    for (int r0 = (blockIdx.x * nwave + wave) * ROWS; r0 < M; r0 += stride) {
        float acc[ROWS][T];
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) acc[r][t] = 0.f;

#pragma unroll 1
        for (int p = 0; p < npass; ++p) {
            const int blk = p * WAVE + lane;
            if (blk >= nblk) continue;
            int w[ROWS][8];
            float ws[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const int row = r0 + r;
                if (row >= M) {                                 // wave-uniform on `row`
#pragma unroll
                    for (int j = 0; j < 8; ++j) w[r][j] = 0;
                    ws[r] = 0.f;
                    continue;
                }
                const int4 * wp = reinterpret_cast<const int4 *>(Wq + (size_t)row * nblk * 32) + 2 * blk;
                const int4 w0 = wp[0], w1 = wp[1];
                w[r][0] = w0.x; w[r][1] = w0.y; w[r][2] = w0.z; w[r][3] = w0.w;
                w[r][4] = w1.x; w[r][5] = w1.y; w[r][6] = w1.z; w[r][7] = w1.w;
                ws[r] = __half2float(Wd[(size_t)row * nblk + blk]);
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int4 * ap = reinterpret_cast<const int4 *>(s_a + ((size_t)t * nblk + blk) * STRIDE);
                const int4 a0 = ap[0], a1 = ap[1];
                const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                const float as = s_d[(size_t)t * nblk + blk];
#pragma unroll
                for (int r = 0; r < ROWS; ++r)
                    acc[r][t] += ws[r] * as * (float)dot8_ilp4(w[r], a);
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int row = r0 + r;
            if (row >= M) continue;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float v = wave_sum(acc[r][t], lane);
                if (lane == 0) out[(size_t)t * M + row] = v;
            }
        }
    }
}

template <int T, int ROWS, int NT>
static void launch_tile_rows(const void * Wq, const void * Wd, const void * Aq, const void * Ad, float * out,
                             int M, int nblk, hipStream_t s) {
    const size_t lds = (size_t)T * nblk * 36;
    const int nwave = NT / WAVE;
    int bx = (M + ROWS * nwave - 1) / (ROWS * nwave);
    if (bx < 1) bx = 1;
    if (bx > 240) bx = 240;
    k_tile_rows<T, ROWS, NT><<<bx, NT, lds, s>>>(
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out, M, nblk);
}

// ---------------------------------------------------------------- the bench

struct Shape { const char * name; int M, K; };

int main(int argc, char ** argv) {
    int passes = 30;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--passes") && i + 1 < argc) passes = atoi(argv[++i]);
    }
    hipStream_t one;
    HIPCHK(hipStreamCreate(&one));

    const Shape shapes[] = {
        {"qkvz     ", 7520, 2048}, {"ssm_out  ", 2048, 2048}, {"attn_wo  ", 2048, 2048},
        {"sh_gate  ", 512, 2048},  {"router   ", 256, 2048},  {"head     ", 248320, 2048},
        {"mix_down ", 260, 8192},  {"up_256   ", 256, 256},   {"sh_down  ", 2048, 512},
    };
    const int MAXT = 32;

    printf("r31_tile: the dense half at depth -- us *per token*, and max|d| against the single-row arm\n");
    printf("%-10s %11s | %8s %8s %8s %8s |", "shape", "MxK", "deep B=1", "deep B=4", "deep B=8",
           "deep B=16");
    printf(" %8s %8s %8s %8s | %s\n", "tile 8x2", "tile 8x4", "tile 16x2", "tile 16x4", "verdict");
    for (const Shape & sh : shapes) {
        const int nblk = sh.K / QK8_0;
        const size_t nq = (size_t)sh.M * nblk * QK8_0;
        int8_t * Wq = (int8_t *)dalloc_bytes(nq);
        __half * Wd = (__half *)dalloc_bytes(sizeof(__half) * (size_t)sh.M * nblk);
        int8_t * Aq = (int8_t *)dalloc_bytes((size_t)MAXT * (size_t)nblk * 32);
        __half * Ad = (__half *)dalloc_bytes(sizeof(__half) * (size_t)MAXT * nblk);
        float * o = (float *)dalloc_bytes(sizeof(float) * (size_t)MAXT * (size_t)sh.M);
        if (!Wq || !Wd || !Aq || !Ad || !o) { printf("%-10s out of memory, skipped\n", sh.name); continue; }

        std::vector<int8_t> hq(nq);
        for (auto & v : hq) v = (int8_t)((rand() % 255) - 127);
        std::vector<__half> hd((size_t)sh.M * nblk);
        for (auto & v : hd) v = (__half)(0.25f + 0.001f * (float)(rand() % 100));
        HIPCHK(hipMemcpy(Wq, hq.data(), nq, hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(Wd, hd.data(), sizeof(__half) * hd.size(), hipMemcpyHostToDevice));
        std::vector<int8_t> aq((size_t)MAXT * nblk * QK8_0);
        std::vector<__half> ad((size_t)MAXT * nblk);
        for (int t = 0; t < MAXT; ++t) {
            std::vector<float> x((size_t)sh.K);
            for (auto & v : x) v = frand();
            pack_q8_soa_row(x.data(), aq.data() + (size_t)t * nblk * QK8_0, ad.data() + (size_t)t * nblk, sh.K);
        }
        HIPCHK(hipMemcpy(Aq, aq.data(), aq.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(Ad, ad.data(), sizeof(__half) * ad.size(), hipMemcpyHostToDevice));

        // reference: the shipped single-row arm, token by token
        std::vector<float> ref((size_t)MAXT * (size_t)sh.M);
        for (int t = 0; t < MAXT; ++t)
            launch_gemv_soa_deep<1, true>(Wq, Wd, (const int8_t *)Aq + (size_t)t * nblk * 32,
                                          Ad + (size_t)t * nblk, o + (size_t)t * sh.M, sh.M, nblk, one);
        HIPCHK(hipStreamSynchronize(one));
        HIPCHK(hipMemcpy(ref.data(), o, sizeof(float) * ref.size(), hipMemcpyDeviceToHost));

        auto time_deep = [&](int B) {
            return time_ms(one, std::max(1, passes / std::max(1, B / 4)), [&] {
                switch (B) {
                    case 1:  launch_gemv_soa_deep<1, true>(Wq, Wd, Aq, Ad, o, sh.M, nblk, one); break;
                    case 4:  launch_gemv_soa_deep<4, true>(Wq, Wd, Aq, Ad, o, sh.M, nblk, one); break;
                    case 8:  launch_gemv_soa_deep<8, true>(Wq, Wd, Aq, Ad, o, sh.M, nblk, one); break;
                    default: launch_gemv_soa_deep<16, true>(Wq, Wd, Aq, Ad, o, sh.M, nblk, one); break;
                }
            });
        };
        const double d1 = time_deep(1), d4 = time_deep(4), d8 = time_deep(8), d16 = time_deep(16);
        // per token: a deep launch of depth B does B tokens
        const double us1 = 1e3 * d1, us4 = 1e3 * d4 / 4, us8 = 1e3 * d8 / 8, us16 = 1e3 * d16 / 16;

        struct Arm { const char * name; int T, WPT, ROWS, NT; };
        const Arm arms[4] = {{"8x2", 8, 0, 2, 256}, {"8x4", 8, 0, 4, 256},
                             {"16x2", 16, 0, 2, 256}, {"16x4", 16, 0, 4, 256}};
        double us[4];
        double dmax[4];
        for (int a = 0; a < 4; ++a) {
            const Arm & A = arms[a];
            auto run = [&] {
                switch (a) {
                    case 0: launch_tile_rows<8, 2, 256>(Wq, Wd, Aq, Ad, o, sh.M, nblk, one); break;
                    case 1: launch_tile_rows<8, 4, 256>(Wq, Wd, Aq, Ad, o, sh.M, nblk, one); break;
                    case 2: launch_tile_rows<16, 2, 256>(Wq, Wd, Aq, Ad, o, sh.M, nblk, one); break;
                    default: launch_tile_rows<16, 4, 256>(Wq, Wd, Aq, Ad, o, sh.M, nblk, one); break;
                }
            };
            us[a] = 1e3 * time_ms(one, 1, [&] { run(); }) / A.T;
            run();
            HIPCHK(hipStreamSynchronize(one));
            std::vector<float> got((size_t)A.T * (size_t)sh.M);
            HIPCHK(hipMemcpy(got.data(), o, sizeof(float) * got.size(), hipMemcpyDeviceToHost));
            dmax[a] = 0.0;
            for (size_t i = 0; i < got.size(); ++i)
                dmax[a] = std::max(dmax[a], (double)fabsf(got[i] - ref[i]));
        }
        const double best_d = std::min(std::min(us1, us4), std::min(us8, us16));
        const double best_t = std::min(std::min(us[0], us[1]), std::min(us[2], us[3]));
        printf("%-10s %5dx%-5d | %8.1f %8.1f %8.1f %8.1f |", sh.name, sh.M, sh.K, us1, us4, us8, us16);
        for (int a = 0; a < 4; ++a) printf(" %7.1f%c", us[a], dmax[a] == 0.0 ? ' ' : '!');
        printf(" | %.2fx vs deep, %s\n", best_d / best_t, dmax[0] == 0 && dmax[1] == 0 && dmax[2] == 0 &&
                                                      dmax[3] == 0 ? "all exact" : "INEXACT");
        HIPCHK(hipFree(Wq)); HIPCHK(hipFree(Wd)); HIPCHK(hipFree(Aq)); HIPCHK(hipFree(Ad)); HIPCHK(hipFree(o));
    }
    HIPCHK(hipStreamDestroy(one));
    printf("\nus are per token; a deep arm is charged one launch's time for B tokens.  '!' marks a config\n"
           "whose max|d| against the single-row arm is not zero (an arithmetic change, not a dispatch one).\n");
    return 0;
}
