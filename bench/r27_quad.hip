// r27_quad: three ways to sum a 4-lane group on gfx906, and which one is actually a sum.
//
// Why this exists: k_hc_pre (include/gfx906-qwen4/hc.hpp) collapsed Qwen4's four hyper-connection streams
// with
//
//     v + xor_bcast(v, 1) + xor_bcast(v, 2)
//
// which reads like "myself plus the two lanes that complete my quad" and is not.  From lane 0's seat
// those three terms are lanes 0, 1 and 2 -- lane 3 only ever reaches lane 0 through a *second* exchange
// whose input is the *result* of the first.  The kernel was silently 0.57 of the right answer on every
// element, and every one of its numbers looked like a plausible gated mean.  R58.
//
// The fix is the butterfly every wave_sum in this repo already uses: each exchange consumes the previous
// one's result, so the population doubles each step (1, 2, 4).  Verified here on exact integers, where a
// missing lane cannot hide in a tolerance:
//
//   A  v + __shfl_xor(v,1) + __shfl_xor(v,2)      3 lanes   <- what hc.hpp had, in the CUDA spelling
//   B  v + xor_bcast(v,1)  + xor_bcast(v,2)       3 lanes   <- and in ours
//   C  v += xor_bcast(v,1); v += xor_bcast(v,2)   4 lanes   <- correct
//   D  B with an s_waitcnt(lgkmcnt(0)) between     3 lanes  <- so it is NOT a missing-wait or a CSE
//   E  two permutes of two different values       correct    <- two exchanges in one expression are fine
//
// D and E are the arms that kill the tempting story.  The ISA of A is unambiguous: two
// `ds_bpermute_b32` with the right addresses, one wait, three adds -- the machine did exactly what the
// source said, and the source was wrong.  (Checked with --save-temps, per the repo rule "watch the
// generated code, not the source"; the first diagnosis of this bug blamed the compiler, and that theory
// is what D and E are here to refute.)
//
//   ./build/r27_quad
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"

using namespace gfx906_qwen4;

#define CK(x) do { hipError_t e=(x); if(e){printf("HIP %s %d\n",hipGetErrorString(e),__LINE__);return 1;} } while(0)

__device__ __forceinline__ float qa(float v) { return v + __shfl_xor(v, 1) + __shfl_xor(v, 2); }
__device__ __forceinline__ float qb(float v) { return v + xor_bcast(v, 1) + xor_bcast(v, 2); }
__device__ __forceinline__ float qc(float v) { v += xor_bcast(v, 1); v += xor_bcast(v, 2); return v; }
__device__ __forceinline__ float qd(float v) {
    const float a = xor_bcast(v, 1);
    __builtin_amdgcn_s_waitcnt(0);                             // lgkmcnt(0)
    const float b = xor_bcast(v, 2);
    return v + a + b;
}

template <int ARM>
__global__ void k_quad(const float * __restrict__ in, float * __restrict__ out) {
    const int lane = (int)threadIdx.x & (WAVE - 1);
    const float v = in[blockIdx.x * WAVE + lane];
    float s;
    if (ARM == 0) s = qa(v);
    else if (ARM == 1) s = qb(v);
    else if (ARM == 2) s = qc(v);
    else if (ARM == 3) s = qd(v);
    else s = xor_bcast(v, 1) + xor_bcast(v * 2.f, 2);           // two exchanges, two sources
    if (lane % 4 == 0) out[blockIdx.x * (WAVE / 4) + lane / 4] = s;
}

int main() {
    const int NB = 32, NE = NB * (WAVE / 4);
    std::vector<float> in(NB * WAVE), want(NE), wantE(NE), got(NE);
    for (int b = 0; b < NB; ++b)
        for (int l = 0; l < WAVE; ++l) in[b * WAVE + l] = (float)(b * 100 + l);   // exact in fp32
    for (int e = 0; e < NE; ++e) {
        const int b = e / (WAVE / 4), q = e % (WAVE / 4), l0 = b * 100 + q * 4;
        want[e] = (float)(l0 + l0 + 1 + l0 + 2 + l0 + 3);       // the whole quad
        wantE[e] = (float)(l0 + 1) + 2.f * (l0 + 2);            // arm E: v(lane^1) + 2*v(lane^2)
    }
    float *di, *do_;
    CK(hipMalloc(&di, sizeof(float) * in.size()));
    CK(hipMalloc(&do_, sizeof(float) * got.size()));
    CK(hipMemcpy(di, in.data(), sizeof(float) * in.size(), hipMemcpyHostToDevice));
    const char * names[5] = {"A __shfl_xor, one expr", "B bpermute,  one expr",
                             "C butterfly           ", "D bpermute + waitcnt  ",
                             "E two permutes/2 vals "};
    printf("quad sum over %d quads, exact integers (want the sum of the quad's four lane values;\n"
           "arm E wants v(lane^1) + 2*v(lane^2), which needs no butterfly)\n", NE);
    int bad = 0;
    bool wrong[5] = {false, false, false, false, false};
    for (int arm = 0; arm < 5; ++arm) {
        CK(hipMemset(do_, 0, sizeof(float) * got.size()));
        switch (arm) {
            case 0: k_quad<0><<<NB, WAVE>>>(di, do_); break;
            case 1: k_quad<1><<<NB, WAVE>>>(di, do_); break;
            case 2: k_quad<2><<<NB, WAVE>>>(di, do_); break;
            case 3: k_quad<3><<<NB, WAVE>>>(di, do_); break;
            default: k_quad<4><<<NB, WAVE>>>(di, do_); break;
        }
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(got.data(), do_, sizeof(float) * got.size(), hipMemcpyDeviceToHost));
        const float * w = arm == 4 ? wantE.data() : want.data();
        int n = 0, first = -1;
        for (int e = 0; e < NE; ++e) if (got[e] != w[e]) { if (first < 0) first = e; ++n; }
        printf("  %s : %3d/%d wrong", names[arm], n, NE);
        if (first >= 0) printf(", first %d got %.0f want %.0f  (3 of the quad's 4 lanes)",
                               first, got[first], w[first]);
        printf("\n");
        bad += n;
        wrong[arm] = n != 0;
    }
    printf("%d wrong\n", bad);
    // The expectation is inverted from a normal bench: A, B and D are the wrong answers this file
    // exists to remember, and the build is only sound if they are still wrong and C and E still right.
    const bool shape_ok = wrong[0] && wrong[1] && wrong[3] && !wrong[2] && !wrong[4];
    printf("%s\n", shape_ok
        ? "OK: the three-term forms (A, B, D) add three lanes, the butterfly (C) adds four."
        : "FAIL: the arms no longer separate -- re-read this file's header before trusting a reduction.");
    CK(hipFree(di)); CK(hipFree(do_));
    return shape_ok ? 0 : 1;
}
