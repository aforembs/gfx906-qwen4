// Context-size profiles, and what a token costs in KV at each of them.
//
// This is the one place the context size is defined, so the bench, the projection
// tools and (later) the runner cannot disagree about what "256K" means.  The
// numbers are the ones MEASUREMENTS.md already rests on:
//
//   Mini   Q8 KV at 256K = 8 slots x 262144 cells x 2176 B + 40 SWA x 1024 cells
//                         = 4.56 GB + 0.09 GB = 4.65 GB
//   Qwen   Q8 KV at 256K = 12 layers x 262144 cells x 1088 B = 3.42 GB resident,
//                         but the indexer hands each step only ~2051 cells, so the
//                         per-step working set is 12 x 2051 x 1088 B = 27 MB
//   Qwen4  Q8 KV at 256K = 10 full-attention layers x 262144 cells x 1088 B = 2.85 GB
//                         resident, 10 x 2051 x 1088 B = 22.3 MB per step -- and the file
//                         declares 1048576 tokens, where resident is 11.41 GB and a step is
//                         still 22.3 MB (R52)
//
// **The 2102 B this file used for Qwen is not Q8** (R45): the model's own metadata says 2 kv heads
// x 256 dim, so a Q8 cell is 2 sides x 2 heads x 8 blocks x 34 B = 1088 B, while fp16 is 2048 and
// the engine's measured 2102 is fp16 plus 55 B of per-cell bookkeeping.  Mini's 2176 *is* Q8
// (2 x 8 x 136), so the two rows were quoting different formats without saying so.  Both are here
// now: `kv_cell_bytes` is the engine's (fp16) figure, `kv_cell_bytes_q8` the packed one, and the
// memory tables below can be asked for either.
//
// The keystone is unchanged in kind and smaller in size: at 256K a token must touch 27 MB of Q8 KV
// (52 MB as fp16), not 3.4 GB.  `step_kv_bytes` is that number, and it is what a decode step is
// allowed to spend; `resident_kv_bytes` is the tiering problem.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace gfx906_qwen4 {

struct ctx_size {
    const char * name;      // "64k"
    int tokens;             // 65536
};

inline constexpr ctx_size CTX_64K  {"64k",   65536};
inline constexpr ctx_size CTX_128K {"128k", 131072};
inline constexpr ctx_size CTX_256K {"256k", 262144};
inline constexpr ctx_size CTX_SIZES[] = {CTX_64K, CTX_128K, CTX_256K};

// "64k" / "64K" / "65536" -> tokens; anything else -> -1 (caller reports it).
inline int parse_ctx_tokens(const char * s) {
    if (!s || !*s) return -1;
    for (const ctx_size & c : CTX_SIZES)
        if (strcasecmp(s, c.name) == 0) return c.tokens;
    char * end = nullptr;
    const long v = strtol(s, &end, 10);
    if (end && *end == '\0' && v >= 128) return (int)v;
    return -1;
}

// The parts of a model's shape that the context interacts with.  Everything else
// (hidden size, heads, expert count) lives in the bench's own arguments.
struct model_kv {
    const char * name;
    int layer_slots;        // layer-executions per token (Mini's loop core repeats)
    int global_slots;       // slots that see the whole context
    int swa_slots;          // sliding-window slots
    int swa_window;
    int qsa_cells;          // indexer budget; 0 = dense attention over the context
    int kv_cell_bytes;      // K+V for one cell of one kv head-set, as the engine stores it (fp16)
    int kv_cell_bytes_q8;   // the same cell packed Q8_0 (32-value blocks, 34 B each)
    int kv_heads, kv_dim;   // the geometry the two figures above come from
};

// Q8_0 K+V for one cell: two sides, `heads` heads, `dim` values each, 32 values per 34-byte block.
inline constexpr int kv_cell_q8_bytes(int heads, int dim) {
    return 2 * heads * ((dim / 32) * 34);
}
// fp16 K+V for the same cell (no scales, no blocks): 2 sides x heads x dim x 2 B.
inline constexpr int kv_cell_f16_bytes(int heads, int dim) {
    return 2 * heads * dim * 2;
}

// Mini: 24 physical layers, core [6,18) run 3x -> 48 slots, 8 of them global;
// KV cell = 2 x 8 kv heads x 128 dim = 2176 B, and the engine already stores it Q8 (R45).
inline constexpr model_kv MODEL_MINI{"inkling2-mini", 48, 8, 40, 1024, 0, 2176,
                                     kv_cell_q8_bytes(8, 128), 8, 128};
// Qwen: 36 GDN layers (no KV read) + 12 full-attention layers behind the QSA
// indexer (budget 2048 -> 2051 cells).  kv_cell_bytes is what the engine keeps today -- fp16,
// 2048 B plus 55 B of per-cell bookkeeping, measured at 0.77 GiB for 32768 cells over 12 layers
// -- and kv_cell_bytes_q8 is the 1088 B cell this engine's kernels write (R35).
inline constexpr model_kv MODEL_QWEN{"qwen3.8-flash-next", 48, 12, 0, 0, 2051, 2102,
                                     kv_cell_q8_bytes(2, 256), 2, 256};

// Qwen4-35B-A3B (`qwen4exp`, the file this box runs: UD-Q3_K_XL + an IQ4_NL PLE table + an
// MTP head).  Read out of its own metadata (R52): 41 blocks of which 40 are the trunk and one
// is the MTP head (block 40); `full_attention_interval` 4 and a `recurrent_layers` mask that is
// false on every fourth block give **30 GDN layers and 10 full-attention ones** (the MTP block
// is the 11th full-attention block, off the per-token path until it drafts).  The indexer budget is
// `top_k` 2048 cells in pooled blocks of `compress_ratio` 4 plus a 3-cell tail, i.e. the same
// **2051 cells** Qwen3.8 selects, over 2 kv heads x 256 dim -> the same 1088 B Q8 cell.
// kv_cell_bytes is the fp16 cell (2 x 2 x 256 x 2 = 2048 B; no engine bookkeeping to add, this
// model has never run in the old engine).  Context: the file declares 1048576 tokens --
// 10 x 1048576 x 1088 B = 11.41 GB of Q8 KV resident, still 22.3 MB per decode step.
inline constexpr model_kv MODEL_QWEN4{"qwen4-35b-a3b", 40, 10, 0, 0, 2051,
                                      kv_cell_f16_bytes(2, 256), kv_cell_q8_bytes(2, 256), 2, 256};

// Cells of KV one layer-slot touches per token at this context.
inline int global_cells(const model_kv & m, int ctx) {
    return m.qsa_cells ? (ctx < m.qsa_cells ? ctx : m.qsa_cells) : ctx;
}
inline int swa_cells(const model_kv & m, int ctx) {
    if (!m.swa_slots) return 0;
    return ctx < m.swa_window ? ctx : m.swa_window;
}
// Bytes a decode step must read: the working set, not the resident set.  `q8` picks the packed cell
// (what this engine writes) instead of the fp16 one the current engine keeps.
inline double step_kv_bytes(const model_kv & m, int ctx, bool q8 = false) {
    const double cell = q8 ? m.kv_cell_bytes_q8 : m.kv_cell_bytes;
    return (double)m.global_slots * global_cells(m, ctx) * cell +
           (double)m.swa_slots * swa_cells(m, ctx) * cell;
}
// Bytes the KV occupies if the whole context is kept in VRAM.
inline double resident_kv_bytes(const model_kv & m, int ctx, bool q8 = false) {
    const double cell = q8 ? m.kv_cell_bytes_q8 : m.kv_cell_bytes;
    return (double)m.global_slots * ctx * cell +
           (double)m.swa_slots * swa_cells(m, ctx) * cell;
}

} // namespace gfx906_qwen4
