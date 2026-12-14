// The loader: real model bytes into the kernels.
//
// Every bench in this repo before R32 ran on synthetic weights, because building a valid quantised
// row by hand is what made the measurements cheap.  That leaves one question open until the engine
// exists: does the chain (GGUF -> the row's own format -> a kernel) work on the bytes the file
// actually ships?  This header answers the load half of it:
//
//   * GgufShard mmaps a shard and hands out tensor data by name (the reader in gguf.hpp parses the
//     header, the metadata and the tensor table, and by design never reads the data section);
//   * dequant_row() turns one row of the formats this model's dense tensors use into floats, which
//     is the loader's job for weights the kernels do not read in place (BF16, F32, Q6_K, Q4_K);
//   * the formats a kernel *does* read in place (IQ3_S, IQ2_XXS, IQ4_NL, Q2_0) need no conversion
//     at all -- the file's bytes go straight into the kernel, which is the point of those rounds.
//
// What is deliberately not here: the tokenizer, the KV cache and the scheduler.  P1's runner is
// GGUF load, tokenizer, scheduling and KV write, and this is the first of the four.
//
// R33 closed the two gaps R32 named: the three decoders the dense tensors still needed (Q4_K,
// Q5_K, IQ4_XS -- 127 of the file's 1079 dense tensors, 1.27 GB) and the load path, which was
// 0.27 GB/s on one thread.  Every decoder here is checked against llama.cpp's own
// dequantize_row_* on real file bytes by `bench/r17_dense.hip`; that is the rule R32 paid for.
//
// Include *after* include/gfx906-qwen4/gguf.hpp (and after kernels/q8_gemv.hip for the q8 types).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <thread>
#include <algorithm>
#include <chrono>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include "gfx906-qwen4/gguf.hpp"
#include "gfx906-qwen4/q8.hpp"
#include "gfx906-qwen4/iq1m.hpp"   // the one format only the expert packs use (R73)

namespace gfx906_qwen4 {

struct GgufShard {
    GgufFile file;
    void * base = nullptr;
    size_t size = 0;
    int fd = -1;

    ~GgufShard() { close(); }
    GgufShard() = default;
    GgufShard(const GgufShard &) = delete;
    GgufShard & operator=(const GgufShard &) = delete;

    // `want_vocab` parses `tokenizer.ggml.*` into the file's vocab (the runner needs it for the
    // tokenizer; the benches do not, and the metadata is ~4 MB of strings)
    bool open(const std::string & path, std::string & err, bool verbose = false, bool want_vocab = false) {
        if (!file.open(path, err, want_vocab)) return false;
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "open failed"; return false; }
        struct stat st {};
        if (fstat(fd, &st) != 0) { err = "fstat failed"; return false; }
        size = (size_t)st.st_size;
        base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { base = nullptr; err = "mmap failed"; return false; }
        int problems = file.check_layout(size, first_problem);
        if (problems && verbose) fprintf(stderr, "loader: %d layout problem(s), first: %s\n",
                                         problems, first_problem.c_str());
        return problems == 0;
    }

    void close() {
        if (base) munmap(base, size);
        base = nullptr;
        if (fd >= 0) ::close(fd);
        fd = -1;
    }

    const GgufTensor * tensor(const std::string & name) const {
        for (const auto & t : file.tensors()) if (t.name == name) return &t;
        return nullptr;
    }

    // The tensor's bytes, wherever they are in the mapping (touching them is what faults the pages
    // in, which is why the load time is measured around the first read rather than around open()).
    const uint8_t * data(const GgufTensor & t) const {
        return (const uint8_t *)base + file.data_offset() + t.offset;
    }

    std::string first_problem;
};

// ------------------------------------------------------------------ row dequantisers (host)
//
// Scalars on purpose: these run once per weight at load, and a load that is 5% slower than the
// best possible is irrelevant next to the 47 GB of I/O it sits behind.

inline float bf16_to_float(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// fp16 as well as bf16: the *block* scales are fp16 (ggml_half) in every K-quant and IQ format,
// while BF16 is only a *tensor* type.  Reading a fp16 scale as bf16 multiplies the block by a
// wrong power of two -- 1e30 in one direction and 1e-27 in the other -- which is how R32's first
// Q6_K run produced both inf and 0.000 in the same row.
inline float f16_to_float(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    float v;
    if (e == 0) v = (float)m * 5.9604644775390625e-08f;
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = __builtin_ldexpf((float)(1024 + m), (int)e - 25);
    return s ? -v : v;
}

// Q6_K, llama.cpp's layout: 210 bytes per 256 values.
//   uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; __half d
//   value = d * scale[ib] * (q - 32) with q a 6-bit two's-complement-ish code assembled from ql/qh
//
// **d is the last field, not the first.**  Q4_K and Q5_K put their two fp16 scales at the front, so
// it is natural to assume every K-quant does; Q6_K, Q3_K, Q2_K and IQ1_M put d at the end.  R32's
// version of this function read it at offset 0 and shifted ql/qh by the same two bytes, which
// decodes every block from the wrong bytes -- and passed R32's own check, because the check
// compared the kernel against a Q8 repack of *that* decode (1.5e-03, a plausible quantisation
// error) rather than against llama.cpp.  r17_dense's arm 2 is that comparison, and it is exact
// zero now.
inline void dequant_row_q6k(const uint8_t * src, float * out, int K) {
    const int nblk = K / 256;
    for (int b = 0; b < nblk; ++b) {
        const uint8_t * blk = src + (size_t)b * 210;
        const float d = f16_to_float(*(const uint16_t *)(blk + 208));
        // **ql and qh are unsigned**: they hold packed bit fields, and reading them as int8_t makes
        // every `>> 4` an arithmetic shift (0xCE >> 4 = -4 instead of 12).  Only `scales` is signed.
        // The cross-check against llama.cpp's dequantize_row_q6_K is what caught this (R32).
        const uint8_t * ql = blk;
        const uint8_t * qh = blk + 128;
        const int8_t * sc = (const int8_t *)(blk + 192);
        float * o = out + b * 256;
        for (int half = 0; half < 2; ++half) {          // 128 values each
            for (int l = 0; l < 32; ++l) {
                const int is = 8 * half + l / 16;
                const int q1 = ((ql[half * 64 + l] & 0xF) | (((qh[half * 32 + l] & 3) << 4))) - 32;
                const int q2 = ((ql[half * 64 + l + 32] & 0xF) | (((qh[half * 32 + l] >> 2 & 3) << 4))) - 32;
                const int q3 = ((ql[half * 64 + l] >> 4) | (((qh[half * 32 + l] >> 4 & 3) << 4))) - 32;
                const int q4 = ((ql[half * 64 + l + 32] >> 4) | (((qh[half * 32 + l] >> 6 & 3) << 4))) - 32;
                float * r = o + half * 128;    // the block's base, not the row's
                r[l + 0]  = d * (float)sc[is + 0] * (float)q1;
                r[l + 32] = d * (float)sc[is + 2] * (float)q2;
                r[l + 64] = d * (float)sc[is + 4] * (float)q3;
                r[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
        }
    }
}

// Q4_K, llama.cpp's layout: 144 bytes per 256 values.
//   __half d; __half dmin; uint8_t scales[12]; uint8_t qs[128]
//   value = d * sc[j] * q - dmin * m[j], j = the 32-value sub-block
// scales[12] holds eight 6-bit scales and eight 6-bit mins, packed (get_scale_min_k4 below, which
// is llama.cpp's).  include/gfx906-qwen4/q4k.hpp has a device-side twin of this for the in-place
// kernel; the two disagreeing would be a bug in one of them, so r17 checks both against the C
// reference on the file's own rows.
inline void scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

inline void dequant_row_q4k(const uint8_t * src, float * out, int K) {
    const int nblk = K / 256;
    for (int b = 0; b < nblk; ++b) {
        const uint8_t * blk = src + (size_t)b * 144;
        const float d = f16_to_float(*(const uint16_t *)blk);
        const float dmin = f16_to_float(*(const uint16_t *)(blk + 2));
        const uint8_t * scales = blk + 4;
        const uint8_t * qs = blk + 16;
        float * o = out + b * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            scale_min_k4(is + 0, scales, &sc, &m);
            const float d1 = d * sc, m1 = dmin * m;
            scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * sc, m2 = dmin * m;
            const uint8_t * q = qs + j / 2;
            for (int l = 0; l < 32; ++l) {
                o[j + l]      = d1 * (float)(q[l] & 0xF) - m1;
                o[j + l + 32] = d2 * (float)(q[l] >> 4)  - m2;
            }
            is += 2;
        }
    }
}

// Q5_K: 176 bytes per 256 values.  Same scales/min as Q4_K, plus a 5th bit per value taken from
// a 32-byte qh, one bit plane per 64-value group:
//   __half d; __half dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]
// `u1`/`u2` walk the qh bit planes (1,2 then 4,8 then 16,32 then 64,128), so the same qh byte
// serves every group -- the plane index moves, the pointer does not.
inline void dequant_row_q5k(const uint8_t * src, float * out, int K) {
    const int nblk = K / 256;
    for (int b = 0; b < nblk; ++b) {
        const uint8_t * blk = src + (size_t)b * 176;
        const float d = f16_to_float(*(const uint16_t *)blk);
        const float dmin = f16_to_float(*(const uint16_t *)(blk + 2));
        const uint8_t * scales = blk + 4;
        const uint8_t * qh = blk + 16;
        const uint8_t * qs = blk + 48;
        float * o = out + b * 256;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            scale_min_k4(is + 0, scales, &sc, &m);
            const float d1 = d * sc, m1 = dmin * m;
            scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * sc, m2 = dmin * m;
            const uint8_t * q = qs + j / 2;
            for (int l = 0; l < 32; ++l) {
                o[j + l]      = d1 * (float)((q[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                o[j + l + 32] = d2 * (float)((q[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
            }
            is += 2;
            u1 = (uint8_t)(u1 << 2); u2 = (uint8_t)(u2 << 2);
        }
    }
}

// IQ4_XS: 136 bytes per 256 values -- IQ4_NL's 16-entry table with 6-bit scales, so it is the
// cheapest of the three to decode (one table lookup per nibble, no arithmetic per value):
//   __half d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]
// 8 sub-blocks of 32 values; scale = (4 bits of scales_l | 2 bits of scales_h) - 32, signed.
static const int8_t kvalues_iq4nl_k[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline void dequant_row_iq4xs(const uint8_t * src, float * out, int K) {
    const int nblk = K / 256;
    for (int b = 0; b < nblk; ++b) {
        const uint8_t * blk = src + (size_t)b * 136;
        const float d = f16_to_float(*(const uint16_t *)blk);
        const uint16_t sh = *(const uint16_t *)(blk + 2);
        const uint8_t * sl = blk + 4;
        const uint8_t * qs = blk + 8;
        float * o = out + b * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            const float dl = d * (float)(ls - 32);
            const uint8_t * q = qs + ib * 16;
            for (int j = 0; j < 16; ++j) {
                o[ib * 32 + j]      = dl * (float)kvalues_iq4nl_k[q[j] & 0xF];
                o[ib * 32 + j + 16] = dl * (float)kvalues_iq4nl_k[q[j] >> 4];
            }
        }
    }
}

// Any row this model's dense tensors use -> floats.  Returns false for a format the loader does not
// know yet -- after R33 there is none left among this file's 1079 dense tensors.
inline bool dequant_row(uint32_t type, const uint8_t * src, float * out, int K) {
    switch (type) {
        case GGML_TYPE_F32:
            memcpy(out, src, sizeof(float) * (size_t)K);
            return true;
        case GGML_TYPE_F16: {
            const uint16_t * h = (const uint16_t *)src;
            for (int i = 0; i < K; ++i) out[i] = f16_to_float(h[i]);
            return true;
        }
        case GGML_TYPE_BF16: {
            const uint16_t * h = (const uint16_t *)src;
            for (int i = 0; i < K; ++i) out[i] = bf16_to_float(h[i]);
            return true;
        }
        case GGML_TYPE_Q6_K:
            dequant_row_q6k(src, out, K);
            return true;
        case GGML_TYPE_Q4_K:
            dequant_row_q4k(src, out, K);
            return true;
        case GGML_TYPE_Q5_K:
            dequant_row_q5k(src, out, K);
            return true;
        case GGML_TYPE_IQ4_XS:
            dequant_row_iq4xs(src, out, K);
            return true;
        case GGML_TYPE_IQ1_M:                     // R73: blk.1's expert gate|up on the current file
            iq1m_dequant_row(src, out, K);
            return true;
        case GGML_TYPE_Q8_0: {
            const int nb = K / QK8_0;
            for (int b = 0; b < nb; ++b) {
                const q8_block * blk = (const q8_block *)src + b;
                const float d = __half2float(blk->d);
                for (int i = 0; i < QK8_0; ++i) out[b * QK8_0 + i] = d * (float)blk->qs[i];
            }
            return true;
        }
        default:
            return false;
    }
}

// ------------------------------------------------------------------ the load path, threaded
//
// R32 measured 0.27-0.29 GB/s for dequantise+pack on one thread, i.e. ~14 s for this model's
// 4.12 GB of dense weights -- the runner's real load problem, since the parse is 22 ms.  The work
// is embarrassingly parallel per row, so the open question was only what the box's 31 GB/s of RAM
// across four dies leaves after contention.  `bench/r17_dense.hip` sweeps the thread count on the
// real dense set; MEASUREMENTS.md R33 has the answer.  This is the mechanism it drives.

// A worker per contiguous chunk of rows, one spawn per tensor, no allocation once they exist.
// Deliberately not std::async or a pool: a load is one bulk job and the row loop is the only thing
// that has to be concurrent.
//
// One tensor: dequantise every row out of the mapping and pack it into the kernel's Q8 SoA layout,
// `threads` rows at a time.  This is the whole loop a `load_dense()` needs, minus the VRAM copy.
struct DenseLoadStats {
    double secs = 0;
    uint64_t src_bytes = 0;
    uint64_t packed_bytes = 0;
    uint64_t rows = 0;
    double src_gbs() const { return secs > 0 ? (double)src_bytes / (1e9 * secs) : 0.0; }
};

// `ablate` is the diagnostic R8 asks for, because "the load path is slow" is not a diagnosis:
//   0 = dequantise + pack (the real path)   1 = dequantise only   2 = pack only
// The pieces are additive or they are not, and which one dominates says whether the next lever is
// an AVX2/the GPU dequant or an AVX2/the GPU quantiser.
inline DenseLoadStats load_tensor_q8soa(const GgufTensor & t, const uint8_t * src, int threads,
                                        int8_t * wq, __half * wd, int ablate = 0) {
    DenseLoadStats st;
    const int K = (int)t.dims[0];
    if (K % QK8_0) return st;                         // a row must be whole Q8 blocks
    const int M = (int)(t.n_elements() / t.dims[0]);
    const int nblk = K / QK8_0;
    const size_t in_row_bytes = (size_t)t.n_bytes() / (size_t)M;   // one row's bytes on disk

    std::vector<float> row((size_t)K);
    // One row body shared by the serial and threaded paths so an ablation cannot drift from the
    // real path.
    auto one = [&](float * r, int r_idx) {
        // A Q8_0 source is already exactly what the kernels read, so it is *copied*, not repacked
        // (R73): dequantise-then-requantise re-derives the block scale as max|x|/127, which is the
        // file's scale only when a block happens to contain a +-127.  Where it does not, the requant
        // costs ~0.4% per row -- invisible on the old reference file's Q8_0 tensors (rung 18 agreed
        // at 7.6e-06 there) and 5e-02 on the new file's, which is why this path exists.
        if (t.type == GGML_TYPE_Q8_0 && ablate == 0) {
            const q8_block * src_row = (const q8_block *)(src + (size_t)r_idx * in_row_bytes);
            int8_t * q = wq + (size_t)r_idx * (size_t)nblk * QK8_0;
            __half * d = wd + (size_t)r_idx * (size_t)nblk;
            for (int b = 0; b < nblk; ++b) {
                memcpy(q + (size_t)b * QK8_0, src_row[b].qs, QK8_0);
                d[b] = src_row[b].d;
            }
            return;
        }
        if (ablate != 2) dequant_row(t.type, src + (size_t)r_idx * in_row_bytes, r, K);
        if (ablate == 1) { wq[r_idx] = (int8_t)r[0]; return; }  // one distinct slot per row: no
                                                                // race, and the decode cannot be elided
        pack_q8_soa_row(r, wq + (size_t)r_idx * (size_t)nblk * QK8_0,
                        wd + (size_t)r_idx * (size_t)nblk, K);
    };
    const auto t0 = std::chrono::steady_clock::now();
    if (threads <= 1) {
        for (int r = 0; r < M; ++r) one(row.data(), r);
    } else {
        // one scratch row per thread, so the inner loop touches no shared state at all
        std::vector<std::vector<float>> rows((size_t)threads, std::vector<float>((size_t)K));
        std::vector<std::thread> pool;
        pool.reserve((size_t)threads);
        const int chunk = (M + threads - 1) / threads;
        for (int th = 0; th < threads; ++th) {
            const int lo = th * chunk, hi = std::min(M, lo + chunk);
            if (lo >= hi) break;
            pool.emplace_back([&, th, lo, hi] {
                float * rw = rows[(size_t)th].data();
                for (int r = lo; r < hi; ++r) one(rw, r);
            });
        }
        for (auto & th : pool) th.join();
    }
    const auto t1 = std::chrono::steady_clock::now();
    st.secs = std::chrono::duration<double>(t1 - t0).count();
    st.src_bytes = t.n_bytes();
    st.packed_bytes = (uint64_t)M * (uint64_t)nblk * (QK8_0 + 2);
    st.rows = (uint64_t)M;
    return st;
}

} // namespace gfx906_qwen4
