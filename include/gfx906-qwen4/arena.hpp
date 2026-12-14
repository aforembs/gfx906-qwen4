// The expert arena: which expert is in which VRAM slot, and what to evict.
//
// R14 decided the policy from this machine's own profile (static rank start, adaptation as
// a bounded correction, global slot budget is fair because the hot set is spread evenly
// over layers).  R15 measured the movement (14.1 GB/s, 41x the compute it feeds, so the
// fetch must be issued layers early).  This is the bookkeeping those two answers imply:
// a flat slot pool, a per-layer cap, a residency set seeded from the profile, and a
// victim choice by observed heat.
//
// It owns no memory: the caller hands it the number of slots and does the copies.  That is
// deliberate -- the runner will own the VRAM, and a cache that allocates its own is a cache
// that cannot share a budget with the KV.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>
#include <tuple>

namespace gfx906_qwen4 {

struct arena_stats {
    uint64_t hits = 0, misses = 0, evictions = 0, fetches = 0;
    double hit_rate() const { return hits + misses ? (double)hits / (double)(hits + misses) : 0.0; }
};

// STRP v1 (Strata's expert profile): magic, version, n_layers, n_expert, n_ranked, n_ranked,
// then n_ranked (layer, expert) uint16 pairs by descending frequency, then a rank table.
// Only the order is used: the file has no counts (R14).
inline bool read_strp(const char * path, int & n_layers, int & n_experts,
                      std::vector<std::pair<uint16_t, uint16_t>> & ranked) {
    FILE * f = fopen(path, "rb");
    if (!f) return false;
    char magic[4];
    uint32_t hdr[5];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "STRP", 4) != 0 ||
        fread(hdr, 4, 5, f) != 5 || hdr[0] != 1) {
        fclose(f);
        return false;
    }
    n_layers = (int)hdr[1];
    n_experts = (int)hdr[2];
    const uint32_t nrank = hdr[3];
    ranked.clear();
    ranked.reserve(nrank);
    for (uint32_t i = 0; i < nrank; ++i) {
        uint16_t le[2];
        if (fread(le, 2, 2, f) != 2) { fclose(f); return false; }
        ranked.emplace_back(le[0], le[1]);
    }
    fclose(f);
    return true;
}

class ExpertArena {
public:
    enum Mode { Static, Heat };

    ExpertArena(int layers, int experts, int slots, Mode mode = Heat)
        : nl_(layers), ne_(experts), slots_(std::max(1, slots)), mode_(mode),
          // ceil, not floor: with floor, 6005 slots over 48 layers caps at 125 and 5 slots
          // arealways unused -- the cross-check against the Python simulator found it
          cap_(std::max(1, (slots + layers - 1) / std::max(1, layers))),
          slot_of_((size_t)layers * experts, -1), heat_((size_t)layers * experts, 0),
          last_((size_t)layers * experts, 0), owner_(slots, -1), per_layer_(layers, 0),
          used_(slots, 0) {}

    // Seed the residency from the profile's rank order: the top `slots_` pairs, respecting
    // the per-layer cap (R14: the hot set is spread evenly, so the cap costs nothing).
    void seed(const std::vector<std::pair<uint16_t, uint16_t>> & ranked) {
        int s = 0;
        for (const auto & le : ranked) {
            if (s >= slots_) break;
            const int l = le.first, e = le.second;
            if (l >= nl_ || e >= ne_) continue;
            if (per_layer_[l] >= cap_) continue;
            slot_of_[key(l, e)] = s;
            owner_[s] = (int32_t)key(l, e);
            ++per_layer_[l];
            ++s;
        }
    }

    // Is (layer, expert) resident?  On a hit the caller copies nothing and we age nothing;
    // heat is a miss/route count, so every touch counts.
    int slot(int layer, int expert) {
        const size_t k = key(layer, expert);
        heat_[k] += 1;
        last_[k] = ++clock_;
        const int s = slot_of_[k];
        if (s >= 0) { ++st_.hits; used_[s] = clock_; return s; }
        ++st_.misses;
        return -1;
    }

    // Where a miss should land: a free slot, else the coldest expert of the same layer
    // (keeping the per-layer cap), else the coldest expert of any layer.
    int victim_slot(int layer, int expert) {
        // Candidate order: coldest by the mode's key, then least recently used, then the
        // *highest* slot index.  The last term is not cosmetic: slot index follows the
        // profile rank (slot 0 is the hottest pair), so breaking a tie by lowest index
        // evicts the hottest experts -- with thousands of seeded pairs tied at heat 0 that
        // cost 1.5 points of hit rate (R17).
        auto keyof = [&](int s) {
            const int32_t o = owner_[s];
            const int64_t h = (mode_ == Heat) ? heat_[(size_t)o] : (int64_t)used_[s];
            return std::make_tuple(h, used_[s], -s);
        };
        for (int s = 0; s < slots_; ++s)
            if (owner_[s] < 0) return s;
        int best = -1;
        if (per_layer_[layer] >= cap_) {              // this layer is full: recycle its own
            for (int s = 0; s < slots_; ++s) {
                if (owner_[s] / ne_ != layer) continue;
                if (best < 0 || keyof(s) < keyof(best)) best = s;
            }
            if (best >= 0) return best;
        }
        // Under its cap: its own coldest, or a capped layer's, whichever is colder -- a
        // short layer should be able to grow rather than recycle (R17).
        for (int s = 0; s < slots_; ++s) {
            const int32_t o = owner_[s];
            if (o / ne_ != layer && per_layer_[o / ne_] < cap_) continue;
            if (best < 0 || keyof(s) < keyof(best)) best = s;
        }
        (void)expert;
        return best;
    }

    // Record that (layer, expert) now lives in `s`, evicting whatever was there.
    void fill(int s, int layer, int expert) {
        const int32_t o = owner_[s];
        if (o >= 0) {
            slot_of_[(size_t)o] = -1;
            --per_layer_[o / ne_];
            ++st_.evictions;
        }
        slot_of_[key(layer, expert)] = s;
        owner_[s] = (int32_t)key(layer, expert);
        ++per_layer_[layer];
        used_[s] = clock_;
        ++st_.fetches;
    }

    const arena_stats & stats() const { return st_; }
    int slots() const { return slots_; }
    int cap_per_layer() const { return cap_; }
    int resident_count() const {
        int n = 0;
        for (int32_t o : owner_) n += (o >= 0);
        return n;
    }
    // The resident set, for a caller that has to fill VRAM before the first token.
    const std::vector<int32_t> & owners() const { return owner_; }
    const std::vector<int32_t> & slot_table() const { return slot_of_; }

private:
    size_t key(int l, int e) const { return (size_t)l * ne_ + e; }
    int nl_, ne_, slots_;
    Mode mode_;
    int cap_;
    std::vector<int32_t> slot_of_;    // [layer][expert] -> slot or -1
    std::vector<int64_t> heat_;       // routings seen, per pair
    std::vector<int64_t> last_;       // LRU clock, per pair
    std::vector<int32_t> owner_;      // [slot] -> layer*ne+expert or -1
    std::vector<int> per_layer_;      // slots used per layer, sized lazily
    std::vector<int64_t> used_;       // per slot, for the Static mode's eviction order
    int64_t clock_ = 0;
    arena_stats st_;
};

} // namespace gfx906_qwen4
