// gfx906-qwen4-tokenize: the tokenizer, on a real GGUF, in the same shape as llama-tokenize.
//
//   ./build/gfx906-qwen4-tokenize -m model.gguf [-p TEXT | -f FILE | --stdin] [--ids] [--no-bos]
//                            [--show-count] [--roundtrip] [--timing]
//
// The point is the diff: `tools/tok_diff.py` runs this and llama.cpp's own `llama-tokenize` over a
// corpus and compares the id lists, so "the tokenizer works" is a count of matching prompts rather
// than an impression.  Output with --ids is the same Python-parseable list llama-tokenize prints.
//
//   ./build/gfx906-qwen4-tokenize -m model.gguf -p "Hello, world!" --ids --no-bos
//   [9419, 11, 1814, 0, 220, 19, 17, 10885, 13]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>

#include "gfx906-qwen4/gguf.hpp"
#include "gfx906-qwen4/tokenizer.hpp"

using namespace gfx906_qwen4;

static double now_ms() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(C::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    const char * model = nullptr;
    const char * prompt = nullptr;
    const char * file = nullptr;
    bool ids_only = false, no_bos = false, show_count = false, roundtrip = false, timing = false;
    std::string text;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) model = argv[++i];
        else if (a == "-p" && i + 1 < argc) prompt = argv[++i];
        else if (a == "-f" && i + 1 < argc) file = argv[++i];
        else if (a == "--ids") ids_only = true;
        else if (a == "--no-bos") no_bos = true;
        // accepted and ignored: this tool never decodes escapes (a runner feeds raw bytes), and the
        // flag exists so one command line works against both it and llama-tokenize (tools/tok_diff.py).
        else if (a == "-e" || a == "--escape" || a == "--no-escape") {}
        else if (a == "--show-count") show_count = true;
        else if (a == "--roundtrip") roundtrip = true;
        else if (a == "--timing") timing = true;
        else if (a == "--stdin") {
            char buf[4096];
            while (fgets(buf, sizeof buf, stdin)) text += buf;
        } else if (a == "-h" || a == "--help") {
            printf("usage: %s -m model.gguf [-p TEXT | -f FILE | --stdin] [--ids] [--no-bos] "
                   "[--show-count] [--roundtrip] [--timing]\n", argv[0]);
            return 0;
        } else {
            fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (!model) { fprintf(stderr, "-m model.gguf is required\n"); return 2; }
    if (prompt) text = prompt;
    if (file) {
        FILE * f = fopen(file, "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", file); return 2; }
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
        fclose(f);
    }

    GgufFile gguf;
    std::string err;
    const double t0 = now_ms();
    if (!gguf.open(model, err, true)) { fprintf(stderr, "gguf: %s\n", err.c_str()); return 1; }
    const double t_parse = now_ms() - t0;
    const GgufVocab & v = gguf.vocab();

    Tokenizer tok;
    const double t1 = now_ms();
    if (!tok.load(v, err, true)) { fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 1; }
    const double t_load = now_ms() - t1;
    if (timing) fprintf(stderr, "parse+vocab %.1f ms, tokenizer build %.1f ms (%zu tokens)\n", t_parse,
                        t_load, tok.n_tokens());

    std::vector<int32_t> ids;
    const double t2 = now_ms();
    tok.encode(text, ids);
    const double t_enc = now_ms() - t2;
    if (!no_bos && v.add_bos && v.bos >= 0) ids.insert(ids.begin(), (int32_t)v.bos);

    if (ids_only) {
        printf("[");
        for (size_t i = 0; i < ids.size(); ++i) printf("%s%d", i ? ", " : "", ids[i]);
        printf("]\n");
    } else {
        for (int32_t id : ids) printf("%d ", id);
        printf("\n");
    }
    if (show_count) fprintf(stderr, "%zu tokens\n", ids.size());
    if (timing) fprintf(stderr, "encode %.3f ms (%.2f MB/s)\n", t_enc, text.size() / (1000.0 * t_enc + 1e-9));
    if (roundtrip) {
        const std::string back = tok.decode(ids);
        printf("%s\n", back == text ? "roundtrip: identical" : ("roundtrip: DIFFERS\n--- got ---\n" + back +
                                                               "\n--- want ---\n" + text).c_str());
        if (back != text) return 1;
    }
    return 0;
}
