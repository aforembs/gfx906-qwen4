// throwaway: ways to sum a 4-lane quad on gfx906, and what each one compiles to.
//   A  v + __shfl_xor(v,1) + __shfl_xor(v,2)        (the expression hc.hpp used)
//   B  v + xor_bcast(v,1) + xor_bcast(v,2)          (same shape, the repo's bpermute)
//   C  v += xor_bcast(v,1); v += xor_bcast(v,2)     (the butterfly wave_sum does)
//   D  B with an explicit lgkmcnt(0) between the two permutes
//   E  two permutes of two different values, no data dependence between them
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cmath>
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
    __builtin_amdgcn_s_waitcnt(0);                 // lgkmcnt(0)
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
    else s = xor_bcast(v, 1) + xor_bcast(v * 2.f, 2);       // two permutes, two sources
    if (lane % 4 == 0) out[blockIdx.x * (WAVE / 4) + lane / 4] = s;
}

int main() {
    const int NB = 32, NE = NB * (WAVE / 4);
    std::vector<float> in(NB * WAVE), want(NE), wantE(NE), got(NE);
    for (int b = 0; b < NB; ++b)
        for (int l = 0; l < WAVE; ++l) in[b * WAVE + l] = (float)(b * 100 + l);
    for (int e = 0; e < NE; ++e) {
        const int b = e / (WAVE / 4), q = e % (WAVE / 4), l0 = b * 100 + q * 4;
        want[e] = (float)(l0 + l0 + 1 + l0 + 2 + l0 + 3);
        wantE[e] = (float)(l0 + 1) + 2.f * (l0 + 2);       // arm E: v^1 + 2*v^2
    }
    float *di, *do_;
    CK(hipMalloc(&di, sizeof(float) * in.size()));
    CK(hipMalloc(&do_, sizeof(float) * got.size()));
    CK(hipMemcpy(di, in.data(), sizeof(float) * in.size(), hipMemcpyHostToDevice));
    const char * names[5] = {"A __shfl_xor v+x+x ", "B bp, one expr   ", "C butterfly      ",
                             "D bp + waitcnt   ", "E two bp, 2 vals "};
    printf("quad sum, %d quads, exact integers (want the sum of the quad's 4 lane values;\n"
           "arm E wants v(lane^1) + 2*v(lane^2))\n", NE);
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
        int bad = 0, first = -1;
        for (int e = 0; e < NE; ++e) if (got[e] != w[e]) { if (first < 0) first = e; ++bad; }
        printf("  %s : %3d/%d wrong", names[arm], bad, NE);
        if (first >= 0) printf(", first %d got %.0f want %.0f", first, got[first], w[first]);
        printf("\n");
    }
    CK(hipFree(di)); CK(hipFree(do_));
    return 0;
}
