// MXFP4 (ggml GGML_TYPE_MXFP4, type 39) block layout and reference decode.
//
// NemoChonk's Unsloth pack stores its 512-expert routed weights in MXFP4 (17 bytes per 32
// values, 0.53125 B/value); the dense/shared weights are Q8_0.  Layout is llama.cpp's
// `block_mxfp4` (ggml-common.h): one E8M0 scale byte then 16 nibble bytes.
//
//   qs[j] & 0xF  -> value j       (j = 0..15)
//   qs[j] >> 4   -> value j + 16  (j = 0..15)
//
// E2M1 code table is doubled (0,1,2,3,4,6,8,12) and the E8M0 scale is halved, so the product
// equals E2M1_float * 2^(e-127); e=128 is scale 1.0 for the doubled table.
#pragma once
#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define MXFP4_HD __host__ __device__
#define MXFP4_DINLINE __device__ inline
#else
#define MXFP4_HD
#define MXFP4_DINLINE inline
#endif

namespace gfx906_qwen4 {

constexpr int QK_MXFP4 = 32;

struct alignas(1) mxfp4_block {
    uint8_t e;                 // E8M0 scale
    uint8_t qs[QK_MXFP4 / 2];  // 16 bytes, low nibble = lower 16 values, high = upper 16
};
static_assert(sizeof(mxfp4_block) == 17, "mxfp4_block must stay 17 bytes (GGUF layout)");

// llama.cpp kvalues_fp4: e2m1 values doubled (sign bit is the high nibble's bit 3).
MXFP4_HD inline int8_t mxfp4_code(int nibble) {
    static constexpr int8_t t[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    return t[nibble & 15];
}

// 2^(e-128): E8M0 exponent minus one, matching ggml_e8m0_to_fp32_half and the doubled table.
MXFP4_HD inline float mxfp4_e8m0_half(uint8_t e) {
    uint32_t bits;
    if (e < 2) {
        bits = 0x00200000u << e;      // 2^-128 * 2^e
    } else {
        bits = (uint32_t)(e - 1) << 23; // normalized exponent e-1
    }
    union { uint32_t u; float f; } v;
    v.u = bits;
    return v.f;
}

MXFP4_HD inline void dequantize_row_mxfp4(const mxfp4_block * y, float * x, int k) {
    const int nb = k / QK_MXFP4;
    for (int i = 0; i < nb; ++i) {
        const float d = mxfp4_e8m0_half(y[i].e);
        for (int j = 0; j < QK_MXFP4 / 2; ++j) {
            x[i * QK_MXFP4 + j] = (float)mxfp4_code(y[i].qs[j] & 15) * d;
            x[i * QK_MXFP4 + j + QK_MXFP4 / 2] = (float)mxfp4_code(y[i].qs[j] >> 4) * d;
        }
    }
}

// Device-side reference for a single 32-value block decoded into registers (for the M1 smoke
// harness; the production GEMV will decode nibbles directly into int8 dot products).
MXFP4_DINLINE void dequantize_block_mxfp4(const mxfp4_block & b, float * out) {
    const float d = mxfp4_e8m0_half(b.e);
    for (int j = 0; j < QK_MXFP4 / 2; ++j) {
        out[j] = (float)mxfp4_code(b.qs[j] & 15) * d;
        out[j + QK_MXFP4 / 2] = (float)mxfp4_code(b.qs[j] >> 4) * d;
    }
}

} // namespace gfx906_qwen4
