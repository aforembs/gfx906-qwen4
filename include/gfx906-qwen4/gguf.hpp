// GGUF reader: just enough of the format to plan a load.
//
// The runner needs four things from a GGUF file before it touches a byte of weights: how many
// blocks and experts the architecture has, which quant each tensor uses, how big each tensor is
// on disk, and where the data section starts.  That is all this reads -- the header, the
// metadata it cares about, and the tensor infos.  It never maps or reads the data section, so
// opening a 47 GB shard costs a few hundred kB of I/O.
//
// The format (ggml/src/gguf.cpp is the reference):
//
//   magic "GGUF" | u32 version | u64 n_tensors | u64 n_kv
//   n_kv      * (gguf_str key, u32 type, value)
//   n_tensors * (gguf_str name, u32 n_dims, u64 dims[n_dims], u32 type, u64 offset)
//   pad to general.alignment (default 32)  <-- tensor data starts here
//
// gguf_str is u64 length + bytes, not NUL-terminated.  Tensor `offset`s are relative to the
// data section and already satisfy ggml's own alignment, so a loader maps the file and adds
// data_offset -- it must not re-lay-out the tensors.

#pragma once

#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace gfx906_qwen4 {

// ggml tensor types we may meet.  Values are ggml's and must not be renumbered.
enum ggml_type_t : uint32_t {
    GGML_TYPE_F32 = 0, GGML_TYPE_F16 = 1, GGML_TYPE_Q4_0 = 2, GGML_TYPE_Q4_1 = 3,
    GGML_TYPE_Q5_0 = 6, GGML_TYPE_Q5_1 = 7, GGML_TYPE_Q8_0 = 8, GGML_TYPE_Q8_1 = 9,
    GGML_TYPE_Q2_K = 10, GGML_TYPE_Q3_K = 11, GGML_TYPE_Q4_K = 12, GGML_TYPE_Q5_K = 13,
    GGML_TYPE_Q6_K = 14, GGML_TYPE_Q8_K = 15, GGML_TYPE_IQ2_XXS = 16, GGML_TYPE_IQ2_XS = 17,
    GGML_TYPE_IQ3_XXS = 18, GGML_TYPE_IQ1_S = 19, GGML_TYPE_IQ4_NL = 20, GGML_TYPE_IQ3_S = 21,
    GGML_TYPE_IQ2_S = 22, GGML_TYPE_IQ4_XS = 23, GGML_TYPE_I8 = 24, GGML_TYPE_I16 = 25,
    GGML_TYPE_I32 = 26, GGML_TYPE_I64 = 27, GGML_TYPE_F64 = 28, GGML_TYPE_IQ1_M = 29,
    GGML_TYPE_BF16 = 30, GGML_TYPE_TQ1_0 = 34, GGML_TYPE_TQ2_0 = 35,
    GGML_TYPE_MXFP4 = 39, GGML_TYPE_NVFP4 = 40, GGML_TYPE_Q1_0 = 41,
    GGML_TYPE_Q2_0 = 42, GGML_TYPE_F8_E4M3 = 43, GGML_TYPE_COUNT = 44,
};

// (bytes per block, values per block).  Q4_K = 144 bytes per 256 values is the pack in
// include/gfx906-qwen4/q4k.hpp -- if these ever disagree, one of the two is wrong.
struct ggml_type_traits_t { uint32_t type_size; uint32_t blck_size; const char * name; };

inline const ggml_type_traits_t * ggml_traits(uint32_t type) {
    static const ggml_type_traits_t t[] = {
        {  4,   1, "F32" }, {  2,   1, "F16" }, { 18,  32, "Q4_0" }, { 20,  32, "Q4_1" },
        { 22,  32, "Q5_0" }, { 24,  32, "Q5_1" }, { 34,  32, "Q8_0" }, { 36,  32, "Q8_1" },
        { 84, 256, "Q2_K" }, { 110, 256, "Q3_K" }, { 144, 256, "Q4_K" }, { 176, 256, "Q5_K" },
        { 210, 256, "Q6_K" }, { 292, 256, "Q8_K" }, { 66, 256, "IQ2_XXS" }, { 74, 256, "IQ2_XS" },
        { 98, 256, "IQ3_XXS" }, { 50, 256, "IQ1_S" }, { 18, 32, "IQ4_NL" }, { 110, 256, "IQ3_S" },
        { 82, 256, "IQ2_S" }, { 136, 256, "IQ4_XS" }, { 1, 1, "I8" }, { 2, 1, "I16" },
        { 4, 1, "I32" }, { 8, 1, "I64" }, { 8, 1, "F64" }, { 56, 256, "IQ1_M" }, { 2, 1, "BF16" },
        { 54, 256, "TQ1_0" }, { 66, 256, "TQ2_0" }, { 17, 32, "MXFP4" }, { 36, 64, "NVFP4" },
        { 18, 128, "Q1_0" }, { 18, 64, "Q2_0" }, { 1, 1, "F8_E4M3" },
    };
    switch (type) {
        case GGML_TYPE_F32: return &t[0];   case GGML_TYPE_F16: return &t[1];
        case GGML_TYPE_Q4_0: return &t[2];  case GGML_TYPE_Q4_1: return &t[3];
        case GGML_TYPE_Q5_0: return &t[4];  case GGML_TYPE_Q5_1: return &t[5];
        case GGML_TYPE_Q8_0: return &t[6];  case GGML_TYPE_Q8_1: return &t[7];
        case GGML_TYPE_Q2_K: return &t[8];  case GGML_TYPE_Q3_K: return &t[9];
        case GGML_TYPE_Q4_K: return &t[10]; case GGML_TYPE_Q5_K: return &t[11];
        case GGML_TYPE_Q6_K: return &t[12]; case GGML_TYPE_Q8_K: return &t[13];
        case GGML_TYPE_IQ2_XXS: return &t[14]; case GGML_TYPE_IQ2_XS: return &t[15];
        case GGML_TYPE_IQ3_XXS: return &t[16]; case GGML_TYPE_IQ1_S: return &t[17];
        case GGML_TYPE_IQ4_NL: return &t[18];  case GGML_TYPE_IQ3_S: return &t[19];
        case GGML_TYPE_IQ2_S: return &t[20];   case GGML_TYPE_IQ4_XS: return &t[21];
        case GGML_TYPE_I8: return &t[22];      case GGML_TYPE_I16: return &t[23];
        case GGML_TYPE_I32: return &t[24];     case GGML_TYPE_I64: return &t[25];
        case GGML_TYPE_F64: return &t[26];     case GGML_TYPE_IQ1_M: return &t[27];
        case GGML_TYPE_BF16: return &t[28];
        case GGML_TYPE_TQ1_0: return &t[29]; case GGML_TYPE_TQ2_0: return &t[30];
        case GGML_TYPE_MXFP4: return &t[31]; case GGML_TYPE_NVFP4: return &t[32];
        case GGML_TYPE_Q1_0: return &t[33];  case GGML_TYPE_Q2_0: return &t[34];
        case GGML_TYPE_F8_E4M3: return &t[35];
        default: return nullptr;
    }
}

struct GgufTensor {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> dims;      // dims[0] is ggml's ne[0]: the contiguous axis
    uint64_t offset = 0;             // relative to the data section
    uint64_t n_elements() const {
        uint64_t n = 1;
        for (uint64_t d : dims) n *= d;
        return n;
    }
    uint64_t n_bytes() const {
        const ggml_type_traits_t * tr = ggml_traits(type);
        if (!tr) return 0;
        const uint64_t n = n_elements();
        return n / tr->blck_size * tr->type_size;
    }
};

// The architecture facts the runner needs; every field is -1 if absent.
struct GgufModelInfo {
    std::string architecture;
    std::string name;
    int64_t block_count = -1;
    int64_t embedding_length = -1;
    int64_t headline_dims = -1;          // attention.*.head_count * key_length, when present
    int64_t expert_count = -1;
    int64_t expert_used_count = -1;
    int64_t vocab_size = -1;
    int64_t alignment = 32;
};

// The tokenizer tables.  They are the largest thing in a GGUF that is not a weight (248320 token
// strings and ~250k merges in this file, a few MB), and until R36 the reader skipped them on
// purpose: a loader that only plans a memory layout does not need them.  A runner does, so they are
// captured into two flat blobs plus offset arrays rather than 500k std::strings -- 6-8 MB instead of
// ~40, and `token(i)` is a pointer, not an allocation.  Everything is opt-in (`open(..., want_vocab)`)
// so the memory benches keep parsing a shard without touching them.
struct GgufVocab {
    std::string model;                  // "gpt2" / "llama" -- which tokenizer family
    std::string pre;                    // "qwen35" -- which pre-tokenizer (the regex choice)
    std::string blob;                   // all token texts, NUL-terminated, back to back
    std::vector<uint32_t> tok_off;      // n_tokens + 1 offsets into blob
    std::vector<int32_t> tok_type;      // 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused...
    std::string mblob;                  // merges, same layout ("a b" pairs)
    std::vector<uint32_t> merge_off;
    int64_t bos = -1, eos = -1, pad = -1;
    bool add_bos = false;
    bool loaded = false;

    size_t n_tokens() const { return tok_off.empty() ? 0 : tok_off.size() - 1; }
    const char * token(size_t i) const { return blob.data() + tok_off[i]; }
    // the offsets carry the NUL that terminates each string, so a length is the gap minus one
    size_t token_len(size_t i) const { return tok_off[i + 1] - tok_off[i] - 1; }
    size_t n_merges() const { return merge_off.empty() ? 0 : merge_off.size() - 1; }
    const char * merge(size_t i) const { return mblob.data() + merge_off[i]; }
    size_t merge_len(size_t i) const { return merge_off[i + 1] - merge_off[i] - 1; }
};

class GgufFile {
public:
    bool open(const std::string & path, std::string & err) { return open(path, err, false); }

    bool open(const std::string & path, std::string & err, bool want_vocab) {
        want_vocab_ = want_vocab;
        f_ = fopen(path.c_str(), "rb");
        if (!f_) { err = "cannot open " + path; return false; }
        char magic[4];
        if (!rd(magic, 4) || memcmp(magic, "GGUF", 4) != 0) { err = "not a GGUF file"; return false; }
        uint32_t ver; uint64_t nt, nkv;
        if (!rd(&ver, 4) || !rd(&nt, 8) || !rd(&nkv, 8)) { err = "truncated header"; return false; }
        version_ = ver;
        if (ver < 2 || ver > 3) { err = "unsupported GGUF version " + std::to_string(ver); return false; }
        if (nt > (uint64_t)1 << 20 || nkv > (uint64_t)1 << 20) { err = "implausible counts"; return false; }

        for (uint64_t i = 0; i < nkv; ++i) {
            std::string key;
            if (!rd_str(key)) { err = "truncated metadata"; return false; }
            uint32_t t;
            if (!rd(&t, 4)) { err = "truncated metadata"; return false; }
            std::string s; int64_t n;
            if (!rd_val(key, t, s, n)) { err = "bad metadata type " + std::to_string(t); return false; }
            apply_kv(key, s, n);
        }
        tensors_.reserve((size_t)nt);
        for (uint64_t i = 0; i < nt; ++i) {
            GgufTensor t;
            if (!rd_str(t.name)) { err = "truncated tensor info"; return false; }
            uint32_t nd;
            if (!rd(&nd, 4) || nd > 8) { err = "bad tensor ndims"; return false; }
            t.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) if (!rd(&t.dims[d], 8)) { err = "truncated dims"; return false; }
            if (!rd(&t.type, 4) || !rd(&t.offset, 8)) { err = "truncated tensor info"; return false; }
            if (!ggml_traits(t.type)) { err = "unknown quant type " + std::to_string(t.type) + " on " + t.name; return false; }
            tensors_.push_back(std::move(t));
        }
        const long pos = ftell(f_);
        if (pos < 0) { err = "ftell failed"; return false; }
        const uint64_t a = (uint64_t)(info_.alignment > 0 ? info_.alignment : 32);
        data_offset_ = (uint64_t)pos + ((a - (uint64_t)pos % a) % a);
        if (want_vocab_) {
            if (vocab_.n_tokens() == 0) { err = "no tokenizer.ggml.tokens in this file"; return false; }
            vocab_.loaded = true;
        }
        return true;
    }
    ~GgufFile() { if (f_) fclose(f_); }
    GgufFile() = default;
    GgufFile(const GgufFile &) = delete;
    GgufFile & operator=(const GgufFile &) = delete;

    uint32_t version() const { return version_; }
    const std::vector<GgufTensor> & tensors() const { return tensors_; }
    const GgufModelInfo & info() const { return info_; }
    const GgufVocab & vocab() const { return vocab_; }
    uint64_t data_offset() const { return data_offset_; }
    uint64_t kv_count() const { return kv_count_; }

    // Structural checks a loader can rely on: every tensor inside the data section, offsets
    // aligned to 32, no two tensors overlapping.  Returns the number of problems.
    int check_layout(uint64_t file_size, std::string & first) const {
        struct R { uint64_t a, b; std::string n; };
        std::vector<R> r;
        int bad = 0;
        for (const auto & t : tensors_) {
            if (t.offset % 32) { if (bad++ == 0) first = "unaligned offset: " + t.name; }
            const uint64_t end = data_offset_ + t.offset + t.n_bytes();
            if (file_size && end > file_size) { if (bad++ == 0) first = "past EOF: " + t.name; }
            r.push_back({t.offset, t.offset + t.n_bytes(), t.name});
        }
        std::sort(r.begin(), r.end(), [](const R & x, const R & y) { return x.a < y.a; });
        for (size_t i = 1; i < r.size(); ++i)
            if (r[i].a < r[i - 1].b) { if (bad++ == 0) first = "overlap: " + r[i - 1].n + " / " + r[i].n; }
        return bad;
    }

private:
    bool rd(void * p, size_t n) { return fread(p, 1, n, f_) == n; }
    bool rd_str(std::string & s) {
        uint64_t n;
        if (!rd(&n, 8) || n > (uint64_t)1 << 24) return false;
        s.resize((size_t)n);
        return n == 0 || rd(&s[0], (size_t)n);
    }
    // Read one value of gguf type t.  Only the scalar/string cases are kept; arrays and the
    // rest are validated and skipped (they carry tokenizer tables we do not load).
    bool rd_val(const std::string & key, uint32_t t, std::string & s, int64_t & n) {
        n = 0;
        switch (t) {
            case 0: case 1: { uint8_t v;  if (!rd(&v, 1)) return false; n = (t == 1) ? (int8_t)v : v; return true; }
            case 2: case 3: { uint16_t v; if (!rd(&v, 2)) return false; n = (t == 3) ? (int16_t)v : v; return true; }
            case 4: case 5: { uint32_t v; if (!rd(&v, 4)) return false; n = (t == 5) ? (int32_t)v : v; return true; }
            case 6: { float v; if (!rd(&v, 4)) return false; n = (int64_t)v; return true; }
            case 7: { uint8_t v; if (!rd(&v, 1)) return false; n = v; return true; }
            case 8: return rd_str(s);
            case 9: {   // array: u32 element type, u64 count, then raw elements
                uint32_t et; uint64_t cnt;
                if (!rd(&et, 4) || !rd(&cnt, 8)) return false;
                if (want_vocab_ && et == 8 && key == "tokenizer.ggml.tokens")
                    return rd_str_array(cnt, vocab_.blob, vocab_.tok_off);
                if (want_vocab_ && et == 8 && key == "tokenizer.ggml.merges")
                    return rd_str_array(cnt, vocab_.mblob, vocab_.merge_off);
                if (want_vocab_ && (et == 4 || et == 5) && key == "tokenizer.ggml.token_type") {
                    vocab_.tok_type.resize(cnt);
                    return rd(vocab_.tok_type.data(), cnt * 4);
                }
                if (et == 8) { for (uint64_t i = 0; i < cnt; ++i) { std::string tmp; if (!rd_str(tmp)) return false; } return true; }
                const uint32_t esz = elem_size(et);
                if (!esz) return false;
                if (!skip(cnt * esz)) return false;
                return true;
            }
            case 10: { uint64_t v; if (!rd(&v, 8)) return false; n = (int64_t)v; return true; }
            case 11: { int64_t v;  if (!rd(&v, 8)) return false; n = v; return true; }
            case 12: { double v;  if (!rd(&v, 8)) return false; n = (int64_t)v; return true; }
            default: return false;
        }
    }
    static uint32_t elem_size(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    }
    bool skip(uint64_t n) { return fseek(f_, (long)n, SEEK_CUR) == 0; }

    // A strings array into the flat blob the vocab reads: offsets, not std::strings.
    bool rd_str_array(uint64_t cnt, std::string & blob, std::vector<uint32_t> & off) {
        if (cnt > (uint64_t)1 << 24) return false;
        off.clear();
        off.reserve((size_t)cnt + 1);
        off.push_back(0);
        uint64_t n;
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!rd(&n, 8) || n > (uint64_t)1 << 20) return false;
            const size_t at = blob.size();
            blob.resize(at + (size_t)n + 1);
            if (n && !rd(&blob[at], (size_t)n)) return false;
            blob[at + (size_t)n] = '\0';
            off.push_back((uint32_t)(at + (size_t)n + 1));
        }
        return true;
    }

    void apply_kv(const std::string & key, const std::string & s, int64_t n) {
        ++kv_count_;
        const std::string pre = info_.architecture.empty() ? std::string() : info_.architecture + ".";
        if (key == "general.architecture") info_.architecture = s;
        else if (key == "general.name") info_.name = s;
        else if (key == "general.alignment") info_.alignment = n;
        else if (key == pre + "block_count") info_.block_count = n;
        else if (key == pre + "embedding_length") info_.embedding_length = n;
        else if (key == pre + "expert_count") info_.expert_count = n;
        else if (key == pre + "expert_used_count") info_.expert_used_count = n;
        else if (key == pre + "vocab_size") info_.vocab_size = n;
        else if (key == pre + "attention.head_count") head_count_ = n;
        else if (key == pre + "attention.key_length") key_length_ = n;
        else if (key == "tokenizer.ggml.model") vocab_.model = s;
        else if (key == "tokenizer.ggml.pre") vocab_.pre = s;
        else if (key == "tokenizer.ggml.bos_token_id") vocab_.bos = n;
        else if (key == "tokenizer.ggml.eos_token_id") vocab_.eos = n;
        else if (key == "tokenizer.ggml.padding_token_id") vocab_.pad = n;
        else if (key == "tokenizer.ggml.add_bos_token") vocab_.add_bos = n != 0;
        if (head_count_ > 0 && key_length_ > 0) info_.headline_dims = head_count_ * key_length_;
    }

    FILE * f_ = nullptr;
    uint32_t version_ = 0;
    uint64_t kv_count_ = 0;
    bool want_vocab_ = false;
    uint64_t data_offset_ = 0;
    int64_t head_count_ = -1, key_length_ = -1;
    GgufModelInfo info_;
    std::vector<GgufTensor> tensors_;
    GgufVocab vocab_;
};

} // namespace gfx906_qwen4
