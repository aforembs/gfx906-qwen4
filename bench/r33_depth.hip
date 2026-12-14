// r33_depth: what depth can the dense half actually run at, and what does it cost per token?
//
// R115 left the dense stage at 2.15 ms a prompt token (chunk 8, 235-token prompt) and measured why deeper
// chunks do not pay yet: `k_gemv_q8s_deep` stages `BATCH*nblk*36` bytes of activation, so 16 tokens is
// 36 KB -- one block a CU -- and depth 16 measured 423 us/token on the head against 270 at depth 8.
//
// Depth is the whole gap to llama.cpp (it runs ub 512 and reads 28.5 MB a token, we read 250 MB at depth
// 8), so this bench asks the one question that decides whether a chunk of 16 or 24 is reachable:
//
//   * does a *wider* block fix the occupancy loss?  A 36 KB block at 256 threads is 8 waves on one CU
//     (2 a SIMD16); at 512 or 1024 threads it is 16 or 32 waves (4 or 8 a SIMD16), which is the same LDS
//     footprint and four times the latency hiding.
//   * how much of the per-token cost is the 64-lane reduction at each depth?  Two arms: the shipped
//     reduction (exact) and one where a wave holds LPR rows and reduces `log2(LPR)` steps for all of them
//     (2 or 4 rows at once, not exact -- `max|d|` printed).
//   * does a lane carrying two weight blocks a pass (WPT 2) help the small shapes, which are ramp-bound?
//
// Everything is per *token*, so a deeper arm that is no slower per token is a straight win: it reads the
// weights once for BATCH tokens instead of once each.
//
//   ./build/r33_depth [--passes N]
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

// A depth is only a candidate if the staged activation fits the 64 KB of LDS -- that is the constraint this
// whole table is about, so a depth that does not fit prints as "-" rather than as a number.
static inline bool lds_fits(int B, int nblk) { return (size_t)B * (size_t)nblk * 36u <= 65536u; }

// ---- exact: the shipped walk (lane l owns blocks congruent to l mod WAVE, then `wave_sum`, which is what
// makes it bit-identical to the single-row arm), with the number of waves a block a knob.
template <int BATCH, int NT>
__global__ __launch_bounds__(NT) void k_depth_exact(const int8_t * __restrict__ Wq,
                                                    const __half * __restrict__ Wd,
                                                    const int8_t * __restrict__ Aq,
                                                    const __half * __restrict__ Ad,
                                                    float * __restrict__ out, int M, int nblk) {
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = NT / WAVE;
    const int npass = (nblk + WAVE - 1) / WAVE;

    extern __shared__ int8_t smem[];
    int8_t * s_a = smem;
    float  * s_d = reinterpret_cast<float *>(smem + (size_t)BATCH * nblk * 32);
    for (int t = 0; t < BATCH; ++t)
        for (int i = threadIdx.x; i < nblk; i += NT) {
            const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * 32) + 2 * i;
            int4 * sp = reinterpret_cast<int4 *>(s_a + ((size_t)t * nblk + i) * 32);
            sp[0] = ap[0];
            sp[1] = ap[1];
            s_d[(size_t)t * nblk + i] = __half2float(Ad[(size_t)t * nblk + i]);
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
            const int4 w0 = wp[0], w1 = wp[1];
            const int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const float ws = __half2float(drow[blk]);
#pragma unroll
            for (int t = 0; t < BATCH; ++t) {
                const int4 * ap = reinterpret_cast<const int4 *>(s_a + ((size_t)t * nblk + blk) * 32);
                const int4 a0 = ap[0], a1 = ap[1];
                const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                acc[t] += ws * s_d[(size_t)t * nblk + blk] * (float)dot8_ilp4(w, a);
            }
        }
#pragma unroll
        for (int t = 0; t < BATCH; ++t) {
            const float v = wave_sum(acc[t], lane);
            if (lane == 0) out[(size_t)t * M + row] = v;
        }
    }
}

// ---- LPR rows a wave: `LPR` lanes own a row, so a wave covers WAVE/LPR rows and the reduction is
// log2(LPR) steps serving all of them.  WPT blocks a lane a pass, in increasing block order (the sum's
// terms and their order are the shipped ones; only the grouping of the 64 partials changes).
template <int BATCH, int LPR, int WPT, int NT>
__global__ __launch_bounds__(NT) void k_depth_lpr(const int8_t * __restrict__ Wq,
                                                  const __half * __restrict__ Wd,
                                                  const int8_t * __restrict__ Aq,
                                                  const __half * __restrict__ Ad,
                                                  float * __restrict__ out, int M, int nblk) {
    constexpr int RPW = WAVE / LPR;
    const int lane = threadIdx.x % WAVE;
    const int wave = threadIdx.x / WAVE;
    const int nwave = NT / WAVE;
    const int rsub = lane / LPR;
    const int bres = lane - rsub * LPR;
    const int npass = (nblk + LPR * WPT - 1) / (LPR * WPT);

    extern __shared__ int8_t smem[];
    int8_t * s_a = smem;
    float  * s_d = reinterpret_cast<float *>(smem + (size_t)BATCH * nblk * 32);
    for (int t = 0; t < BATCH; ++t)
        for (int i = threadIdx.x; i < nblk; i += NT) {
            const int4 * ap = reinterpret_cast<const int4 *>(Aq + (size_t)t * nblk * 32) + 2 * i;
            int4 * sp = reinterpret_cast<int4 *>(s_a + ((size_t)t * nblk + i) * 32);
            sp[0] = ap[0];
            sp[1] = ap[1];
            s_d[(size_t)t * nblk + i] = __half2float(Ad[(size_t)t * nblk + i]);
        }
    __syncthreads();

    const int stride = gridDim.x * nwave * RPW;
    for (int row = (blockIdx.x * nwave + wave) * RPW + rsub; row < M; row += stride) {
        float acc[BATCH][WPT];
#pragma unroll
        for (int t = 0; t < BATCH; ++t)
#pragma unroll
            for (int j = 0; j < WPT; ++j) acc[t][j] = 0.f;
        const int8_t * wrow = Wq + (size_t)row * nblk * 32;
        const __half * drow = Wd + (size_t)row * nblk;
#pragma unroll 1
        for (int p = 0; p < npass; ++p) {
            int w[WPT][8];
            float ws[WPT];
#pragma unroll
            for (int j = 0; j < WPT; ++j) {
                const int blk = (p * WPT + j) * LPR + bres;
                if (blk >= nblk) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) w[j][i] = 0;
                    ws[j] = 0.f;
                    continue;
                }
                const int4 * wp = reinterpret_cast<const int4 *>(wrow) + 2 * blk;
                const int4 w0 = wp[0], w1 = wp[1];
                w[j][0] = w0.x; w[j][1] = w0.y; w[j][2] = w0.z; w[j][3] = w0.w;
                w[j][4] = w1.x; w[j][5] = w1.y; w[j][6] = w1.z; w[j][7] = w1.w;
                ws[j] = __half2float(drow[blk]);
            }
#pragma unroll
            for (int t = 0; t < BATCH; ++t) {
#pragma unroll
                for (int j = 0; j < WPT; ++j) {
                    const int blk = (p * WPT + j) * LPR + bres;
                    if (blk >= nblk) continue;
                    const int4 * ap = reinterpret_cast<const int4 *>(s_a + ((size_t)t * nblk + blk) * 32);
                    const int4 a0 = ap[0], a1 = ap[1];
                    const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    acc[t][j] += ws[j] * s_d[(size_t)t * nblk + blk] * (float)dot8_ilp4(w[j], a);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < BATCH; ++t) {
            float v = acc[t][0];
#pragma unroll
            for (int j = 1; j < WPT; ++j) v += acc[t][j];
#pragma unroll
            for (int off = LPR / 2; off > 0; off >>= 1) v += xor_bcast(v, off);
            if (bres == 0) out[(size_t)t * M + row] = v;
        }
    }
}

template <int BATCH, int NT>
static void launch_exact(const void * Wq, const void * Wd, const void * Aq, const void * Ad, float * out,
                         int M, int nblk, hipStream_t s) {
    const size_t lds = (size_t)BATCH * nblk * 36;
    int bx = (M + NT / WAVE - 1) / (NT / WAVE);
    if (bx < 1) bx = 1;
    if (bx > 240) bx = 240;
    k_depth_exact<BATCH, NT><<<bx, NT, lds, s>>>(
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out, M, nblk);
}

template <int BATCH, int LPR, int WPT, int NT>
static void launch_lpr(const void * Wq, const void * Wd, const void * Aq, const void * Ad, float * out,
                       int M, int nblk, hipStream_t s) {
    const size_t lds = (size_t)BATCH * nblk * 36;
    const int rpw = WAVE / LPR;
    int bx = (M + rpw - 1) / rpw;
    if (bx < 1) bx = 1;
    if (bx > 240) bx = 240;
    k_depth_lpr<BATCH, LPR, WPT, NT><<<bx, NT, lds, s>>>(
        (const int8_t *)Wq, (const __half *)Wd, (const int8_t *)Aq, (const __half *)Ad, out, M, nblk);
}

// ---- the table ---------------------------------------------------------------------------------
struct Ctx {
    const void * Wq; const void * Wd; const void * Aq; const void * Ad;
    float * o; int M, nblk; hipStream_t s; int passes; const std::vector<float> * ref;
};

static double score(const Ctx & c, double * dmax, const std::function<void()> & run, int tokens) {
    const double us = 1e3 * time_ms(c.s, std::max(1, c.passes / std::max(1, tokens / 4)), run) / tokens;
    run();
    HIPCHK(hipStreamSynchronize(c.s));
    std::vector<float> got((size_t)tokens * (size_t)c.M);
    HIPCHK(hipMemcpy(got.data(), c.o, sizeof(float) * got.size(), hipMemcpyDeviceToHost));
    *dmax = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
        *dmax = std::max(*dmax, (double)fabsf(got[i] - (*c.ref)[i]));
    return us;
}

// one arm at one depth: the switch is on depth alone, so a mistyped key cannot silently run another arm
template <int NT>
static double arm_exact(const Ctx & c, int B, double * d) {
    if (!lds_fits(B, c.nblk)) return NAN;
    auto run = [&] {
        switch (B) {
            case 4:  launch_exact<4, NT>(c.Wq, c.Wd, c.Aq, c.Ad, c.o, c.M, c.nblk, c.s); break;
            case 8:  launch_exact<8, NT>(c.Wq, c.Wd, c.Aq, c.Ad, c.o, c.M, c.nblk, c.s); break;
            case 12: launch_exact<12, NT>(c.Wq, c.Wd, c.Aq, c.Ad, c.o, c.M, c.nblk, c.s); break;
            case 16: launch_exact<16, NT>(c.Wq, c.Wd, c.Aq, c.Ad, c.o, c.M, c.nblk, c.s); break;
            default: launch_exact<24, NT>(c.Wq, c.Wd, c.Aq, c.Ad, c.o, c.M, c.nblk, c.s); break;
        }
    };
    return score(c, d, run, B);
}

template <int LPR, int WPT, int NT>
static double arm_lpr(const Ctx & c, int B, double * d) {
    if (!lds_fits(B, c.nblk)) return NAN;
    auto run = [&] {
        switch (B) {
            case 4:  launch_lpr<4, LPR, WPT, NT>(c.Wq, c.Wd, c.Aq, c.Ad, c.o, c.M, c.nblk, c.s); break;
            case 8:  launch_lpr<8, LPR, WPT, NT>(c.Wq, c.Wd, c.Aq, c.Ad, c.o, c.M, c.nblk, c.s); break;
            case 12: launch_lpr<12, LPR, WPT, NT>(c.Wq, c.Wd, c.Aq, c.Ad, c.o, c.M, c.nblk, c.s); break;
            case 16: launch_lpr<16, LPR, WPT, NT>(c.Wq, c.Wd, c.Aq, c.Ad, c.o, c.M, c.nblk, c.s); break;
            default: launch_lpr<24, LPR, WPT, NT>(c.Wq, c.Wd, c.Aq, c.Ad, c.o, c.M, c.nblk, c.s); break;
        }
    };
    return score(c, d, run, B);
}

// depth with the staged activation cut by KSPLIT: 16 tokens staged over half the row is 18 KB, i.e. the
// LDS footprint of depth 8 -- 3 blocks a CU -- which is the one thing between depth 16 and its 424 us.
template <int LPR, int KSPLIT>
static double arm_split(const Ctx & c, int B, double * d) {
    float * part = (float *)dalloc_bytes(sizeof(float) * (size_t)KSPLIT * B * (size_t)c.M);
    if (B < 8) { HIPCHK(hipFree(part)); return NAN; }   // split-K is a depth arm; B=4 is not instantiated
    if (!lds_fits(B, c.nblk)) { HIPCHK(hipFree(part)); return NAN; }   // the split stages all B tokens
    auto run = [&] {
        switch (B) {
            case 8:  launch_gemv_soa_deep_split<8, true, KSPLIT, LPR>(c.Wq, c.Wd, c.Aq, c.Ad, part, c.o, c.M, c.nblk, c.s); break;
            case 12: launch_gemv_soa_deep_split<12, true, KSPLIT, LPR>(c.Wq, c.Wd, c.Aq, c.Ad, part, c.o, c.M, c.nblk, c.s); break;
            case 16: launch_gemv_soa_deep_split<16, true, KSPLIT, LPR>(c.Wq, c.Wd, c.Aq, c.Ad, part, c.o, c.M, c.nblk, c.s); break;
            default: launch_gemv_soa_deep_split<24, true, KSPLIT, LPR>(c.Wq, c.Wd, c.Aq, c.Ad, part, c.o, c.M, c.nblk, c.s); break;
        }
    };
    const double us = score(c, d, run, B);
    HIPCHK(hipFree(part));
    return us;
}

struct Shape { const char * name; int M, K; };

int main(int argc, char ** argv) {
    int passes = 20;
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--passes") && i + 1 < argc) passes = atoi(argv[++i]);
    hipStream_t one;
    HIPCHK(hipStreamCreate(&one));

    const Shape shapes[] = {{"qkvz    ", 7520, 2048}, {"ssm_out ", 2048, 2048}, {"head    ", 248320, 2048},
                            {"mixdown ", 260, 8192}, {"sh_gate ", 512, 2048}};
    const int MAXB = 28;

    struct Arm { const char * name; double (*fn)(const Ctx &, int, double *); };
    const Arm arms[] = {
        {"exact 256t (shipped)", arm_exact<256>}, {"exact 512t", arm_exact<512>},
        {"exact 1024t", arm_exact<1024>},         {"lpr16 wpt1 256t", arm_lpr<16, 1, 256>},
        {"lpr16 wpt1 512t", arm_lpr<16, 1, 512>}, {"lpr32 wpt1 512t", arm_lpr<32, 1, 512>},
        {"lpr16 wpt2 512t", arm_lpr<16, 2, 512>}, {"lpr8  wpt1 512t", arm_lpr<8, 1, 512>},
        {"lpr16 ksplit2", arm_split<16, 2>}, {"lpr8 ksplit2", arm_split<8, 2>},
    };
    const int NA = (int)(sizeof(arms) / sizeof(arms[0]));

    printf("r33_depth: us PER TOKEN against depth, per arm; a deeper arm at the same us/token reads the\n"
           "           weights once per chunk instead of once per token, i.e. it is the whole win.\n");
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
        Ctx c{Wq, Wd, Aq, Ad, o, sh.M, nblk, one, passes, &ref};

        const double mb = (double)sh.M * nblk * 32.0 / 1e6;      // MB of weights, read once a chunk
        printf("\n%s %dx%d  (weights %.1f MB)\n", sh.name, sh.M, sh.K, mb);
        printf("%-22s | %7s %7s %7s %7s %7s | %s\n", "arm", "B=4", "B=8", "B=12", "B=16", "B=24",
               "max|d| vs B=1 at B=16");
        for (const Arm & A : arms) {
            double us[5], dm = 0.0, dm16 = 0.0;
            int i = 0;
            for (int B : {4, 8, 12, 16, 24}) {
                double d = 0.0;
                us[i++] = A.fn(c, B, &d);
                if (B == 16) dm16 = d;
            }
            (void)dm;
            char cell[5][9];
            for (int k = 0; k < 5; ++k) {
                if (us[k] != us[k]) snprintf(cell[k], sizeof(cell[k]), "      -");
                else snprintf(cell[k], sizeof(cell[k]), "%7.1f", us[k]);
            }
            if (us[3] != us[3]) printf("%-22s | %s %s %s %s %s |    -\n", A.name, cell[0], cell[1], cell[2], cell[3], cell[4]);
            else printf("%-22s | %s %s %s %s %s | %.1e%s\n", A.name, cell[0], cell[1], cell[2], cell[3], cell[4],
                        dm16, dm16 == 0.0 ? " (exact)" : "");
        }
        printf("%-22s | %7.1f %7.1f %7.1f %7.1f %7.1f | MB a token if that depth is taken\n", "MB/token",
               mb / 4, mb / 8, mb / 12, mb / 16, mb / 24);
        HIPCHK(hipFree(Wq)); HIPCHK(hipFree(Wd)); HIPCHK(hipFree(Aq)); HIPCHK(hipFree(Ad)); HIPCHK(hipFree(o));
    }
    HIPCHK(hipStreamDestroy(one));
    printf("\nA depth is worth taking when us/token stops falling before the LDS budget does: the arm that\n"
           "flattens last is the chunk size to build for.\n");
    return 0;
}
