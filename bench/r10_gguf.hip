// r10_gguf: open a real GGUF and print what a loader needs to know, then cross-check it.
//
// This is the first piece of P1 that has to agree with the outside world rather than with an
// earlier measurement of mine: the numbers below must match `tools/gguf_check.py` (gguf-py, the
// reference in llama.cpp) on the same files.  If they disagree, one of us is misreading the
// format and no amount of kernel tuning matters.
//
//   ./build/r10_gguf ~/Sw/Strata-data/models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-0000N-of-00002.gguf
//   python3 tools/gguf_check.py <same file>          # must print the same facts

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "gfx906-qwen4/gguf.hpp"

using namespace gfx906_qwen4;

static uint64_t file_size(FILE * f) {
    const long p = ftell(f);
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, p, SEEK_SET);
    return (uint64_t)n;
}

int main(int argc, char ** argv) {
    if (argc < 2) { printf("usage: r10_gguf FILE.gguf...\n"); return 2; }
    int bad = 0;
    for (int a = 1; a < argc; ++a) {
        GgufFile g;
        std::string err;
        if (!g.open(argv[a], err)) { printf("%s: %s\n", argv[a], err.c_str()); ++bad; continue; }
        FILE * raw = fopen(argv[a], "rb");
        const uint64_t fsz = raw ? file_size(raw) : 0;
        if (raw) fclose(raw);

        std::string first;
        const int layout = g.check_layout(fsz, first);
        const auto & in = g.info();
        printf("%s\n", argv[a]);
        printf("  gguf %u, %zu tensors, %" PRIu64 " kv, data at %" PRIu64 " (align %" PRId64 ")\n",
               g.version(), g.tensors().size(), g.kv_count(), g.data_offset(), in.alignment);
        printf("  arch %s  name '%s'\n", in.architecture.c_str(), in.name.c_str());
        printf("  blocks %" PRId64 "  embd %" PRId64 "  dims %" PRId64 "  vocab %" PRId64
               "  experts %" PRId64 "  used %" PRId64 "\n",
               in.block_count, in.embedding_length, in.headline_dims, in.vocab_size,
               in.expert_count, in.expert_used_count);

        // bytes by quant: this is what decides whether the model fits and how it must be repacked
        std::map<uint32_t, std::pair<int, uint64_t>> by_type;
        uint64_t total = 0;
        for (const auto & t : g.tensors()) { by_type[t.type].first++; by_type[t.type].second += t.n_bytes(); total += t.n_bytes(); }
        for (const auto & kv : by_type) {
            const auto * tr = ggml_traits(kv.first);
            printf("  type %-8s %5d tensors %10.3f GB  (%.4f B/value)\n", tr->name, kv.second.first,
                   (double)kv.second.second / 1e9,
                   (double)tr->type_size / (double)tr->blck_size);
        }
        printf("  total %.3f GB of tensor data, file %.3f GB, layout %d problem(s)%s%s\n",
               (double)total / 1e9, (double)fsz / 1e9, layout, layout ? ": " : "", first.c_str());
        // a vocab-only file has no data section, so only demand room for it when it has tensors
        if (layout || (fsz && total && g.data_offset() + total > fsz)) ++bad;
        printf("\n");
    }
    printf("%s\n", bad ? "MISMATCH/INVALID" : "ok");
    return bad ? 1 : 0;
}
