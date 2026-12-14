// The tokenizer: GGUF vocab -> ids, the way llama.cpp does it, so the two can be diffed.
//
// P1's runner is "GGUF load, tokenizer, scheduling and KV write".  Three of those are done
// (R32/R33/R35); this is the second.  The file ships a GPT-2 byte-level BPE (`tokenizer.ggml.model
// = gpt2`) with a Qwen pre-tokenizer (`tokenizer.ggml.pre = qwen35`), 248320 tokens and ~250k
// merges, so the work is in three pieces that each have to be exactly right or the ids differ:
//
//   * the byte encoder -- GPT-2 maps each of the 256 bytes to a printable codepoint so that BPE can
//     work on text instead of bytes; the vocab and the merges are stored in that space;
//   * the pre-tokenizer -- a Unicode regex that decides where BPE is allowed to merge across.  This
//     mirrors llama.cpp's unicode_regex_split_custom_qwen35 branch step for step (it is a specialised
//     scanner, not a general regex engine, and reproducing its order of tests is the whole job);
//   * BPE -- repeatedly merge the adjacent pair with the lowest rank, leftmost on ties, which is
//     what llama.cpp's priority queue reduces to.
//
// The file this engine runs declares `tokenizer.ggml.pre = qwen4`, which llama.cpp maps to the same
// QWEN35 regex **plus `ignore_merges = true`** (src/llama-vocab.cpp:2586).  That flag short-circuits
// the merge: if a whole pre-tokenized piece is already in the vocab it is emitted as one token, which
// is what makes `qwen4` differ from `qwen35` at all -- so the alias is not cosmetic (R77).
//
// Everything here works in *raw byte* space: the token and merge tables are decoded once at load
// (the byte encoder is a per-codepoint bijection, so decoded token texts are unique), and the text
// is split on codepoints and then merged as bytes.  That keeps `id_of` a plain map from the bytes
// the model actually sees to their id -- which is also what `decode()` has to concatenate.
//
// tools/tokenize.cpp is the diff harness against llama-tokenize; tools/gen_unicode_class.py produced
// the classification tables.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>

#include "gfx906-qwen4/gguf.hpp"
#include "gfx906-qwen4/unicode_class.hpp"

namespace gfx906_qwen4 {

// ---------------------------------------------------------------- codepoint helpers
struct UcFlags {
    bool letter = false, mark = false, number = false, space = false;
};

inline UcFlags uc_flags(uint32_t c) {
    UcFlags f;
    f.letter = uc_is_letter(c);
    f.mark = uc_is_mark(c);
    f.number = uc_is_number(c);
    f.space = uc_is_space(c);
    return f;
}

// UTF-8 -> codepoints, plus the byte offset of each (and of the end, so a piece can be sliced out
// of the original string without re-encoding anything).
inline void cpts_from_utf8(const std::string & s, std::vector<uint32_t> & cpts,
                           std::vector<uint32_t> & off) {
    cpts.clear();
    off.clear();
    cpts.reserve(s.size());
    off.reserve(s.size() + 1);
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char b = (unsigned char)s[i];
        uint32_t c = b;
        size_t n = 1;
        if (b >= 0xF0) { c = b & 0x07; n = 4; }
        else if (b >= 0xE0) { c = b & 0x0F; n = 3; }
        else if (b >= 0xC0) { c = b & 0x1F; n = 2; }
        for (size_t k = 1; k < n && i + k < s.size(); ++k)
            c = (c << 6) | ((unsigned char)s[i + k] & 0x3F);
        off.push_back((uint32_t)i);
        cpts.push_back(c);
        i += n;
    }
    off.push_back((uint32_t)s.size());
}

// ---------------------------------------------------------------- GPT-2 byte encoder
// bytes_to_unicode() from the original GPT-2 code: the printable ranges map to themselves and
// everything else (control characters, space, the five unused holes) maps into 0x100..0x143, so
// every byte has a codepoint and no byte is lost to UTF-8.  The vocab is stored in that space, so
// the reverse map is what turns a token's stored text back into bytes.
struct Gpt2Bytes {
    std::string enc[256];             // utf8 of the codepoint each byte maps to
    int32_t dec[512];                 // codepoint -> byte, -1 if not in the table

    Gpt2Bytes() {
        for (int i = 0; i < 512; ++i) dec[i] = -1;
        bool used[256] = {false};
        int n = 0;
        auto add = [&](int b, uint32_t c) {
            used[b] = true;
            char tmp[4];
            size_t k = 0;
            if (c < 0x80) { tmp[k++] = (char)c; }
            else if (c < 0x800) { tmp[k++] = (char)(0xC0 | (c >> 6)); tmp[k++] = (char)(0x80 | (c & 0x3F)); }
            else { tmp[k++] = (char)(0xE0 | (c >> 12)); tmp[k++] = (char)(0x80 | ((c >> 6) & 0x3F));
                   tmp[k++] = (char)(0x80 | (c & 0x3F)); }
            enc[b].assign(tmp, k);
            dec[c] = b;
        };
        for (uint32_t c : ranges_first()) {
            add((int)c, c);
        }
        for (int b = 0; b < 256; ++b) {
            if (!used[b]) { add(b, (uint32_t)(256 + n)); ++n; }
        }
    }

    // The three printable ranges, as bytes.
    static std::vector<uint32_t> ranges_first() {
        std::vector<uint32_t> v;
        for (uint32_t b = '!'; b <= '~'; ++b) v.push_back(b);
        for (uint32_t b = 0xA1; b <= 0xAC; ++b) v.push_back(b);
        for (uint32_t b = 0xAE; b <= 0xFF; ++b) v.push_back(b);
        return v;
    }

    // One stored token/merge string (UTF-8 of mapped codepoints) -> the bytes it stands for.
    std::string to_bytes(const char * s, size_t n) const {
        std::string out;
        out.reserve(n);
        size_t i = 0;
        while (i < n) {
            const unsigned char b = (unsigned char)s[i];
            uint32_t c = b;
            size_t k = 1;
            if (b >= 0xF0) { c = b & 0x07; k = 4; }
            else if (b >= 0xE0) { c = b & 0x0F; k = 3; }
            else if (b >= 0xC0) { c = b & 0x1F; k = 2; }
            for (size_t j = 1; j < k && i + j < n; ++j) c = (c << 6) | ((unsigned char)s[i + j] & 0x3F);
            out.push_back((char)(c < 512 && dec[c] >= 0 ? dec[c] : (int32_t)(c & 0xFF)));
            i += k;
        }
        return out;
    }
};

// ---------------------------------------------------------------- the qwen35 pre-tokenizer
// llama.cpp's unicode_regex_split_custom_qwen35, test for test.  The regex is
//
//   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
//   |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ |\p{N} | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* |\s*[\r\n]+ |\s+(?!\S) |\s+
//
// and the alternatives are tried in that order at each position, which is why this is a scanner and
// not a regex: the branches overlap (`\s+` also matches a newline run) and the *first* one that
// matches wins.
inline std::vector<uint32_t> pre_tokenize_qwen35(const std::vector<uint32_t> & cpts) {
    static const uint32_t OUT_OF_RANGE = 0xFFFFFFFF;
    const size_t n = cpts.size();
    std::vector<uint32_t> lens;
    auto cpt = [&](size_t i) -> uint32_t { return i < n ? cpts[i] : OUT_OF_RANGE; };
    auto flg = [&](size_t i) -> UcFlags { return i < n ? uc_flags(cpts[i]) : UcFlags{}; };
    auto lower = [](uint32_t c) -> uint32_t { return (c >= 'A' && c <= 'Z') ? c + 32 : c; };

    size_t prev = 0;
    auto add = [&](size_t end) { if (end > prev) lens.push_back((uint32_t)(end - prev)); prev = end; };

    for (size_t pos = 0; pos < n;) {
        const uint32_t c = cpt(pos);
        const UcFlags f = flg(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c == '\'' && pos + 1 < n) {
            const uint32_t c1 = lower(cpt(pos + 1));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { pos += 2; add(pos); continue; }
            if (pos + 2 < n) {
                const uint32_t c2 = lower(cpt(pos + 2));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    pos += 3; add(pos); continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!(c == '\r' || c == '\n' || f.number)) {
            if (f.letter || f.mark || flg(pos + 1).mark || flg(pos + 1).letter) {
                ++pos;
                while (flg(pos).letter || flg(pos).mark) ++pos;
                add(pos);
                continue;
            }
        }

        // \p{N}
        if (f.number) { ++pos; add(pos); continue; }

        //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        UcFlags f2 = (c == ' ') ? flg(pos + 1) : f;
        if (!(f2.space || f2.letter || f2.mark || f2.number) && (c != 0)) {
            pos += (c == ' ') ? 1 : 0;
            while (!(f2.space || f2.letter || f2.mark || f2.number)) {
                f2 = flg(++pos);
                if (pos >= n) break;
            }
            uint32_t c2 = cpt(pos);
            while (c2 == '\r' || c2 == '\n') c2 = cpt(++pos);
            add(pos);
            continue;
        }

        size_t nws = 0, last_rn = 0;
        while (flg(pos + nws).space) {
            const uint32_t c2 = cpt(pos + nws);
            if (c2 == '\r' || c2 == '\n') last_rn = pos + nws + 1;
            ++nws;
        }

        // \s*[\r\n]+
        if (last_rn > 0) { pos = last_rn; add(pos); continue; }
        // \s+(?!\S)
        if (nws > 1 && cpt(pos + nws) != OUT_OF_RANGE) { pos += nws - 1; add(pos); continue; }
        // \s+
        if (nws > 0) { pos += nws; add(pos); continue; }

        // nothing matched (should not happen: every codepoint is one of the classes or falls to the
        // `[^\s\p{L}\p{M}\p{N}]+` branch) -- take one codepoint, as llama.cpp does
        add(++pos);
    }
    return lens;
}

// ---------------------------------------------------------------- the tokenizer
class Tokenizer {
public:
    bool load(const GgufVocab & v, std::string & err, bool verbose = false) {
        if (!v.loaded || v.n_tokens() == 0) { err = "vocab not loaded (open the GGUF with want_vocab)"; return false; }
        if (v.model != "gpt2") { err = "tokenizer model '" + v.model + "' is not implemented (only gpt2 BPE)"; return false; }
        if (!v.pre.empty() && v.pre != "qwen35" && v.pre != "qwen2" && v.pre != "qwen4") {
            err = "pre-tokenizer '" + v.pre + "' is not implemented (qwen35/qwen2/qwen4 only)";
            return false;
        }
        // `qwen4` is `qwen35` + llama.cpp's ignore_merges (src/llama-vocab.cpp:2586)
        ignore_merges_ = (v.pre == "qwen4");
        enc_ = Gpt2Bytes();
        const size_t n = v.n_tokens();
        tok_.resize(n);
        id_of_.reserve(n * 2);
        for (size_t i = 0; i < n; ++i) {
            tok_[i] = enc_.to_bytes(v.token(i), v.token_len(i));
            // first id wins: a byte-level vocab has unique decoded texts, and if two ever collide the
            // lower id is the one llama.cpp's map keeps (it inserts with `=` in id order)
            if (!id_of_.count(tok_[i])) id_of_[tok_[i]] = (int32_t)i;
        }
        // token_type: 2 unknown, 3 control, 4 user-defined are matched literally in the text.
        specials_.clear();
        for (size_t i = 0; i < n; ++i) {
            const int32_t t = i < v.tok_type.size() ? v.tok_type[i] : 1;
            if (t == 2 || t == 3 || t == 4) specials_.push_back((int32_t)i);
        }
        std::stable_sort(specials_.begin(), specials_.end(), [&](int32_t a, int32_t b) {
            return tok_[(size_t)a].size() > tok_[(size_t)b].size();   // longest match first
        });
        for (int32_t id : specials_) by_first_[(unsigned char)tok_[(size_t)id][0]].push_back(id);

        // merges: rank of the pair (rawX, rawY), keyed by rawX + '\1' + rawY
        const size_t nm = v.n_merges();
        rank_.reserve(nm * 2);
        for (size_t i = 0; i < nm; ++i) {
            const char * m = v.merge(i);
            const size_t len = v.merge_len(i);
            const char * sp = (const char *)memchr(m, ' ', len);
            if (!sp) continue;
            const std::string a = enc_.to_bytes(m, (size_t)(sp - m));
            const std::string b = enc_.to_bytes(sp + 1, len - (size_t)(sp - m) - 1);
            rank_.emplace(a + '\1' + b, (int)i);
        }
        if (verbose)
            fprintf(stderr, "tokenizer: %zu tokens (%zu special), %zu merges, model %s, pre %s\n",
                    tok_.size(), specials_.size(), rank_.size(), v.model.c_str(), v.pre.c_str());
        return true;
    }

    size_t n_tokens() const { return tok_.size(); }
    const std::string & token_text(size_t id) const { return tok_[id]; }

    // text -> ids.  Special tokens are matched literally (llama.cpp's parse_special), the rest is
    // pre-tokenized, merged, and looked up.
    void encode(const std::string & text, std::vector<int32_t> & ids) const {
        ids.clear();
        size_t i = 0;
        size_t plain = 0;
        while (i < text.size()) {
            const int32_t sp = match_special(text, i);
            if (sp >= 0) {
                if (i > plain) encode_plain(text, plain, i, ids);
                ids.push_back(sp);
                i += tok_[(size_t)sp].size();
                plain = i;
            } else {
                ++i;
            }
        }
        if (plain < text.size()) encode_plain(text, plain, text.size(), ids);
    }

    std::string decode(const std::vector<int32_t> & ids) const {
        std::string out;
        for (int32_t id : ids) if (id >= 0 && (size_t)id < tok_.size()) out += tok_[(size_t)id];
        return out;
    }

private:
    int32_t match_special(const std::string & s, size_t at) const {
        auto it = by_first_.find((unsigned char)s[at]);
        if (it == by_first_.end()) return -1;
        for (int32_t id : it->second) {
            const std::string & t = tok_[(size_t)id];
            if (t.size() <= s.size() - at && memcmp(s.data() + at, t.data(), t.size()) == 0) return id;
        }
        return -1;
    }

    // BPE over one run of text: pre-tokenize into pieces, then merge each.
    void encode_plain(const std::string & text, size_t from, size_t to, std::vector<int32_t> & ids) const {
        static thread_local std::vector<uint32_t> cpts, off;
        static thread_local std::unordered_map<std::string, std::vector<int32_t>> cache;
        const std::string sub = text.substr(from, to - from);
        auto hit = cache.find(sub);
        if (hit != cache.end()) { ids.insert(ids.end(), hit->second.begin(), hit->second.end()); return; }

        const size_t first = ids.size();
        cpts_from_utf8(sub, cpts, off);
        const std::vector<uint32_t> lens = pre_tokenize_qwen35(cpts);
        size_t cp = 0;
        for (uint32_t len : lens) {
            const std::string piece = sub.substr(off[cp], off[cp + len] - off[cp]);
            cp += len;
            // ignore_merges: a piece that is already a token needs no merge at all (llama.cpp's
            // `vocab.get_ignore_merges() && vocab.text_to_token(word)` branch, llm_tokenizer_bpe::
            // tokenize).  Note the test is on the *whole* piece, not on a symbol inside it.
            auto whole = ignore_merges_ ? id_of_.find(piece) : id_of_.end();
            if (whole != id_of_.end()) { ids.push_back(whole->second); continue; }
            bpe_piece(piece, ids);
        }
        cache.emplace(sub, std::vector<int32_t>(ids.begin() + first, ids.end()));
    }

    // GPT-2 BPE over one piece: start with one symbol per byte and repeatedly merge the adjacent
    // pair with the lowest rank (leftmost on ties).  That is llama.cpp's priority-queue version
    // reduced to its semantics: the queue is (rank, left) ordered and stale entries are skipped
    // because their symbol sizes no longer add up.
    //
    // The first version of this scanned every pair on every merge, which is exact but **quadratic
    // in the piece length** -- and a piece is whatever the pre-tokenizer allows, so a 5000-character
    // rule of dashes took 377 ms (0.01 MB/s) against 5.8 MB/s on prose.  The queue removes the
    // cliff: 3.9 ms for the same 5000 dashes, and prose is unchanged.
    void bpe_piece(const std::string & piece, std::vector<int32_t> & ids) const {
        struct bigram {
            int rank;
            uint32_t left, right, size;      // size = len(left)+len(right) when it was queued
            bool operator<(const bigram & o) const {
                return rank > o.rank || (rank == o.rank && left > o.left);   // min-heap on (rank, left)
            }
        };
        const size_t n = piece.size();
        if (n == 0) return;
        // Reused buffers: a piece is a few bytes, so allocating five vectors per piece (40k pieces
        // for 200 KB) cost more than the merges did -- 20% of the prose timing.  Zero allocation in
        // steady state; the arrays are sized for the piece in hand.
        static thread_local std::vector<uint32_t> arena;
        static thread_local std::vector<char> deadv;
        static thread_local std::vector<bigram> heap;
        arena.resize(n * 4);
        deadv.assign(n, 0);
        uint32_t * start = arena.data(), * len = start + n, * prev = len + n, * next = prev + n;
        char * dead = deadv.data();
        for (size_t i = 0; i < n; ++i) {
            start[i] = (uint32_t)i;
            len[i] = 1;
            prev[i] = i ? (uint32_t)i - 1 : UINT32_MAX;
            next[i] = i + 1 < n ? (uint32_t)i + 1 : UINT32_MAX;
        }
        std::string key;
        auto rank_of = [&](size_t a, size_t b) -> int {
            key.assign(piece, start[a], len[a]);
            key.push_back('\1');
            key.append(piece, start[b], len[b]);
            auto it = rank_.find(key);
            return it == rank_.end() ? -1 : it->second;
        };
        heap.clear();
        if (heap.capacity() < n * 2 + 2) heap.reserve(n * 2 + 2);
        auto push = [&](size_t a, size_t b) {
            if (a == SIZE_MAX || b == SIZE_MAX || dead[a] || dead[b]) return;
            const int r = rank_of(a, b);
            if (r < 0) return;
            heap.push_back(bigram{r, (uint32_t)a, (uint32_t)b, len[a] + len[b]});
            std::push_heap(heap.begin(), heap.end());
        };
        for (size_t i = 1; i < n; ++i) push(i - 1, i);
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end());
            const bigram bg = heap.back();
            heap.pop_back();
            const uint32_t l = bg.left, r = bg.right;
            if (dead[l] || dead[r] || len[l] + len[r] != bg.size) continue;   // stale
            len[l] += len[r];                       // merge right into left
            dead[r] = 1;
            next[l] = next[r];
            if (next[r] != UINT32_MAX) prev[next[r]] = l;
            push(prev[l] == UINT32_MAX ? SIZE_MAX : prev[l], l);
            push(l, next[l] == UINT32_MAX ? SIZE_MAX : next[l]);
        }
        for (size_t i = 0; i < n; ++i) {
            if (dead[i]) continue;
            auto it = id_of_.find(piece.substr(start[i], len[i]));
            if (it != id_of_.end()) {
                ids.push_back(it->second);
            } else {
                // byte fallback, as a byte-level BPE does when a merged piece is not in the vocab
                for (size_t k = 0; k < len[i]; ++k) {
                    auto bt = id_of_.find(std::string(1, piece[start[i] + k]));
                    ids.push_back(bt != id_of_.end() ? bt->second : 0);
                }
            }
        }
    }

    Gpt2Bytes enc_;
    bool ignore_merges_ = false;
    std::vector<std::string> tok_;
    std::unordered_map<std::string, int32_t> id_of_;
    std::unordered_map<std::string, int> rank_;
    std::vector<int32_t> specials_;
    std::unordered_map<unsigned char, std::vector<int32_t>> by_first_;
};

} // namespace gfx906_qwen4
