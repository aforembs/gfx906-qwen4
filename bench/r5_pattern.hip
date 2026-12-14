// r5_pattern: what the two GEMV weight layouts actually cost in GB/s.
//
// The same bytes, read by the same number of lanes, only with a different
// mapping of lane -> address:
//
//   block   lane reads K-block `lane` of one row     (2 KB contiguous per wave)
//   row     lane reads K-block `b` of row `lane`     (64 sectors, 2.5 KB apart)
//   linear  lane reads a plain contiguous slab       (upper bound)
//
// k_gemv_q8s_batch_v3 uses `block`, k_gemv_row_lane needs `row`.  The kernels
// differ in much more than layout, so this test exists to answer the layout
// question on its own: it is the reason v4 loses and the reason the engine keeps
// the lane-per-block mapping even though it forces a cross-lane reduction.
//
//   ./build/r5_pattern [rows] [K] [iters]
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include "gfx906-qwen4/q8.hpp"

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

using namespace gfx906_qwen4;

// One wave (64 lanes) walks a row tile; each arm reads ROWS rows worth of K per
// wave iteration and accumulates into an int so the loads cannot be removed.
__global__ void k_pattern(const int4 * __restrict__ W, int rows, int nblk, int mode, int * sink) {
    const int lane = threadIdx.x % 64;
    const int wave = threadIdx.x / 64;
    const int nwave = blockDim.x / 64;
    const int wid  = blockIdx.x * nwave + wave;
    const int nw   = gridDim.x * nwave;
    int acc = 0;
    const int row_step4 = nblk * 2;                 // int4 words per row

    for (int r = wid; r < rows; r += nw) {
        const int4 * base = W + (size_t)r * row_step4;
        if (mode == 0) {                            // block: 64 blocks x 32 B, contiguous
            for (int b = lane; b < nblk; b += 64) {
                int4 a = base[b * 2], c = base[b * 2 + 1];
                acc += a.x + a.y + a.z + a.w + c.x + c.y + c.z + c.w;
            }
        } else if (mode == 1) {                     // row: this lane owns row r, walks K
            for (int b = 0; b < nblk; ++b) {
                int4 a = base[b * 2], c = base[b * 2 + 1];
                acc += a.x + a.y + a.z + a.w + c.x + c.y + c.z + c.w;
            }
        } else {                                    // linear: no row structure at all
            const int4 * p = W + (size_t)r * row_step4 + lane * 2;
            for (int b = lane; b < nblk; b += 64, p += 128) {
                int4 a = p[0], c = p[1];
                acc += a.x + a.y + a.z + a.w + c.x + c.y + c.z + c.w;
            }
        }
    }
    if (acc == 0x7fffffff) *sink = acc;
}

int main(int argc, char ** argv) {
    const int rows  = argc > 1 ? atoi(argv[1]) : 1280;
    const int K     = argc > 2 ? atoi(argv[2]) : 2560;
    const int iters = argc > 3 ? atoi(argv[3]) : 200;
    const int nblk  = K / 32;
    const size_t bytes = (size_t)rows * nblk * 32;

    hipStream_t s; HIPCHK(hipStreamCreate(&s));
    int4 * W; HIPCHK(hipMalloc(&W, bytes));
    HIPCHK(hipMemsetAsync(W, 1, bytes, s));
    int * sink; HIPCHK(hipMalloc(&sink, 4));

    const int blocks = 120, threads = 256;          // 8 waves per block
    const char * names[] = {"block   (lane -> K-block of one row)",
                            "row     (lane -> whole row, K sequential)",
                            "linear  (lane -> contiguous slab)"};
    printf("weights %zu B (%d rows x %d), grid %dx%d, %d iters\n", bytes, rows, K, blocks, threads, iters);
    for (int mode = 0; mode < 3; ++mode) {
        k_pattern<<<blocks, threads, 0, s>>>((const int4 *)W, rows, nblk, mode, sink);
        HIPCHK(hipStreamSynchronize(s));
        hipEvent_t a, b; HIPCHK(hipEventCreate(&a)); HIPCHK(hipEventCreate(&b));
        HIPCHK(hipEventRecord(a, s));
        for (int i = 0; i < iters; ++i) k_pattern<<<blocks, threads, 0, s>>>((const int4 *)W, rows, nblk, mode, sink);
        HIPCHK(hipEventRecord(b, s));
        HIPCHK(hipEventSynchronize(b));
        float ms = 0.f; HIPCHK(hipEventElapsedTime(&ms, a, b));
        const double t = ms / 1000.0 / iters;
        printf("  %-40s %7.1f GB/s\n", names[mode], bytes / t / 1e9);
        hipEventDestroy(a); hipEventDestroy(b);
    }
    return 0;
}
