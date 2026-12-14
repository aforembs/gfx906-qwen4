// The other implementation: llama.cpp's own dequantize_row_* on the same bytes.
//
// R32's rule is "two implementations, or none" -- every decoder in include/gfx906-qwen4/loader.hpp has
// to be diffed against the production one on real file bytes, because a decoder's own error test
// (the kernel's 7.9e-08 in R32) cannot see a scale read as the wrong type.  R32 did that by hand
// for Q6_K; this file makes it a harness.
//
// The vendored tree is compiled as-is into build/ggml_quants.o and linked with the bench; this
// shim exists so the bench needs no ggml headers and only one symbol:
//
//   gfx906_qwen4_ref_dequant(type, src, out, K) -> 1 if llama.cpp has a decoder for `type`
//
// ggml-quants.c also references three ggml.c utilities and ggml_abort (all inside quantisers the
// benches never call), so those are stubbed at the bottom.  Build: see the LLAMACPP block in the
// Makefile; if the tree is not there, r17 reports the reference arm as unavailable instead of
// quietly trusting one implementation.
//
//   gcc -O2 -c bench/ggml_ref.c -I $(LLAMACPP)/ggml/include -I $(LLAMACPP)/ggml/src

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "ggml.h"
#include "ggml-quants.h"

int gfx906_qwen4_ref_dequant(uint32_t type, const void * src, float * out, long long K);

int gfx906_qwen4_ref_dequant(uint32_t type, const void * src, float * out, long long K) {
    switch (type) {
        case GGML_TYPE_Q8_0:   dequantize_row_q8_0((const block_q8_0 *)src, out, K);   return 1;
        case GGML_TYPE_Q4_K:   dequantize_row_q4_K((const block_q4_K *)src, out, K);   return 1;
        case GGML_TYPE_Q5_K:   dequantize_row_q5_K((const block_q5_K *)src, out, K);   return 1;
        case GGML_TYPE_Q6_K:   dequantize_row_q6_K((const block_q6_K *)src, out, K);   return 1;
        case GGML_TYPE_IQ4_XS: dequantize_row_iq4_xs((const block_iq4_xs *)src, out, K); return 1;
        case GGML_TYPE_IQ1_M:  dequantize_row_iq1_m((const block_iq1_m *)src, out, K);   return 1;
        default: return 0;
    }
}

// ---------------------------------------------------------------- stubs for ggml-quants.c
// Only the quantisers and ggml_validate_row_data reach these; nothing in the dequantise paths the
// bench takes does.  Left as aborts rather than silently returning 0, so a future arm that does
// reach one fails loudly.

void ggml_abort(const char * file, int line, const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "ggml_abort %s:%d: ", file, line);
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    abort();
}

size_t ggml_type_size(enum ggml_type type) {
    size_t s = 0;
    switch (type) {
        case GGML_TYPE_Q8_0:   s = sizeof(block_q8_0);   break;
        case GGML_TYPE_Q4_K:   s = sizeof(block_q4_K);   break;
        case GGML_TYPE_Q5_K:   s = sizeof(block_q5_K);   break;
        case GGML_TYPE_Q6_K:   s = sizeof(block_q6_K);   break;
        case GGML_TYPE_IQ4_XS: s = sizeof(block_iq4_xs); break;
        case GGML_TYPE_IQ1_M:  s = sizeof(block_iq1_m);  break;
        default: break;
    }
    return s;
}

size_t ggml_row_size(enum ggml_type type, int64_t ne) {
    return (size_t)(ne / 256) * ggml_type_size(type);
}

const char * ggml_type_name(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:   return "Q8_0";
        case GGML_TYPE_Q4_K:   return "Q4_K";
        case GGML_TYPE_Q5_K:   return "Q5_K";
        case GGML_TYPE_Q6_K:   return "Q6_K";
        case GGML_TYPE_IQ4_XS: return "IQ4_XS";
        case GGML_TYPE_IQ1_M:  return "IQ1_M";
        default: return "?";
    }
}
