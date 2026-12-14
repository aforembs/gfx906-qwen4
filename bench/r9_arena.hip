// r9_arena: the arena's bookkeeping against real bytes, and against the Python simulator.
//
// R14 decided the policy, R15 priced the movement, R16 put the pack in place.  This drives
// `ExpertArena` over a routing trace with actual copies: a small slab per expert in pinned
// host memory, a slot pool in VRAM, an upload on a copy stream when the arena says miss,
// and a check that the bytes in the slot are the expert the arena thinks is there.
//
// It also writes the trace out, so `tools/expert_plan.py --trace FILE` can simulate the
// same policies over the same routings: two implementations of one policy agreeing on the
// hit rate is the only reason to believe either.
//
//   ./build/r9_arena [slots] [positions] [slab_kb] [--trace PATH]
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <vector>
#include "gfx906-qwen4/arena.hpp"

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

static const char * kDefaultProfile = "/home/andrzej/Sw/Strata/terminal/data/expert-profile.bin";

int main(int argc, char ** argv) {
    const int slots  = argc > 1 ? atoi(argv[1]) : 6005;
    const int pos    = argc > 2 ? atoi(argv[2]) : 200;
    const size_t slab = (size_t)(argc > 3 ? atoi(argv[3]) : 64) * 1024;
    const char * trace_path = nullptr;
    for (int i = 4; i + 1 < argc; ++i)
        if (!strcmp(argv[i], "--trace")) trace_path = argv[i + 1];

    int nl = 0, ne = 0;
    std::vector<std::pair<uint16_t, uint16_t>> ranked;
    if (!gfx906_qwen4::read_strp(kDefaultProfile, nl, ne, ranked)) {
        printf("arena: cannot read %s\n", kDefaultProfile);
        return 2;
    }
    const int topk = 10;
    printf("arena: %d layers x %d experts, profile %zu pairs, %d slots x %.0f kB, %d positions\n",
           nl, ne, ranked.size(), slots, slab / 1024.0, pos);

    const bool static_only = (argc > 4 && !strcmp(argv[4], "static"));
    gfx906_qwen4::ExpertArena arena(nl, ne, slots,
                               static_only ? gfx906_qwen4::ExpertArena::Static
                                           : gfx906_qwen4::ExpertArena::Heat);
    arena.seed(ranked);
    printf("      seeded %d slots (per-layer cap %d), profile-ranked, policy %s\n",
           arena.resident_count(), arena.cap_per_layer(), static_only ? "static" : "heat");

    {   // the seed's fingerprint: if the two implementations disagree here, everything after
        // is comparing different starting states.  FNV-1a over (slot, layer, expert).
        uint64_t h = 1469598103934665603ull;
        const auto & tab = arena.slot_table();
        for (size_t k = 0; k < tab.size(); ++k) {
            const int32_t sl = tab[k];
            if (sl < 0) continue;
            const uint32_t v[3] = {(uint32_t)sl, (uint32_t)(k / ne), (uint32_t)(k % ne)};
            for (uint32_t w : v) { h ^= w; h *= 1099511628211ull; }
        }
        printf("      seed fingerprint %016llx (%d pairs)\n", (unsigned long long)h,
               arena.resident_count());
    }

    // ---- expert slabs in pinned host memory, and the VRAM slot pool
    uint8_t * host = nullptr, * vram = nullptr;
    HIPCHK(hipHostMalloc((void **)&host, slab * ne, hipHostMallocDefault));
    HIPCHK(hipMalloc((void **)&vram, slab * (size_t)slots));
    for (int e = 0; e < ne; ++e)                         // a recognisable pattern per expert
        for (size_t i = 0; i < slab; i += 4096)
            memset(host + (size_t)e * slab + i, (e * 31 + (int)(i / 4096)) & 0xff, 4096);

    hipStream_t copy;
    HIPCHK(hipStreamCreate(&copy));
    // fill every seeded slot on the host side of the copy path, so the pool starts consistent
    for (int s = 0; s < slots && s < arena.slots(); ++s) {
        const int32_t o = arena.owners()[s];
        if (o < 0) continue;
        const int e = o % ne;
        HIPCHK(hipMemcpyAsync(vram + (size_t)s * slab, host + (size_t)e * slab, slab,
                              hipMemcpyHostToDevice, copy));
    }
    HIPCHK(hipStreamSynchronize(copy));

    // ---- the trace: positions x layers x top-k, sampled from the profile's ranks.
    // Inverse-CDF over each layer's ranked pairs with a Zipf weight (s=1.6: sharper than
    // R14's fitted 1.2, i.e. a harder test for the static seed), deduplicated per position.
    std::vector<std::vector<std::vector<uint16_t>>> trace;
    {
        uint64_t rng = 88172645463325252ull;
        auto next = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
        std::vector<std::vector<double>> cum(nl);
        std::vector<std::vector<uint16_t>> exps(nl);
        for (int l = 0; l < nl; ++l) {
            double t = 0;
            for (size_t r = 0; r < ranked.size(); ++r) {
                if (ranked[r].first != l) continue;
                t += 1.0 / pow((double)(cum[l].size() + 1), 1.6);
                cum[l].push_back(t);
                exps[l].push_back(ranked[r].second);
            }
        }
        trace.resize(pos);
        for (int i = 0; i < pos; ++i)
            for (int l = 0; l < nl; ++l) {
                std::vector<uint16_t> chosen;
                int guard = 0;
                while ((int)chosen.size() < topk && guard < topk * 8) {
                    const double x = (double)(next() >> 11) / 9007199254740992.0 * cum[l].back();
                    const int idx = (int)(std::lower_bound(cum[l].begin(), cum[l].end(), x) - cum[l].begin());
                    const uint16_t e = exps[l][std::min<int>(idx, (int)exps[l].size() - 1)];
                    if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) chosen.push_back(e);
                    ++guard;
                }
                while ((int)chosen.size() < topk) chosen.push_back((uint16_t)chosen.size());
                trace[i].push_back(chosen);
            }
    }
    if (trace_path) {
        FILE * f = fopen(trace_path, "wb");
        if (!f) { printf("arena: cannot write %s\n", trace_path); return 2; }
        const uint32_t hdr[3] = {(uint32_t)nl, (uint32_t)pos, (uint32_t)topk};
        fwrite(hdr, 4, 3, f);
        for (auto & p : trace)
            for (auto & l : p)
                fwrite(l.data(), 2, topk, f);
        fclose(f);
        printf("      trace written to %s (%d x %d x %d uint16)\n", trace_path, nl, pos, topk);
    }

    // ---- pipeline inputs: the trace slab is a stand-in, so take the real expert slab and
    // the measured per-layer compute time from the command line (R13/R15) as well.
    double real_slab_mb = 1.62, layer_us = 230.0, bw_gbs = 14.1;
    for (int i = 4; i + 1 < argc; ++i) {
        if (!strcmp(argv[i], "--slab-mb"))  real_slab_mb = atof(argv[i + 1]);
        if (!strcmp(argv[i], "--layer-us")) layer_us = atof(argv[i + 1]);
        if (!strcmp(argv[i], "--bw"))       bw_gbs = atof(argv[i + 1]);
    }

    // ---- run it, moving bytes on the copy stream
    const bool dump = getenv("ARENA_DUMP") != nullptr;
    int di = 0;
    uint64_t moved = 0;
    std::vector<std::vector<uint32_t>> miss_bytes(trace.size(), std::vector<uint32_t>(nl, 0));
    for (auto & p : trace)
        for (int l = 0; l < nl; ++l)
            for (uint16_t e : p[l]) {
                const int s = arena.slot(l, e);
                if (dump) fprintf(stderr, "%d %d %d %d ", di, l, (int)e, s);
                if (s >= 0) { if (dump) fprintf(stderr, "hit\n"); ++di; continue; }
                const int v = arena.victim_slot(l, (int)e);
                if (dump) fprintf(stderr, "%d\n", v);
                ++di;
                HIPCHK(hipMemcpyAsync(vram + (size_t)v * slab, host + (size_t)e * slab, slab,
                                      hipMemcpyHostToDevice, copy));
                arena.fill(v, l, (int)e);
                moved += slab;
                miss_bytes[&p - trace.data()][l] += (uint32_t)slab;
            }
    HIPCHK(hipStreamSynchronize(copy));

    // ---- every resident slot must hold the expert the arena claims
    int bad = 0;
    std::vector<uint8_t> got(slab);
    for (int s = 0; s < arena.slots(); ++s) {
        const int32_t o = arena.owners()[s];
        if (o < 0) continue;
        const int e = o % ne;
        HIPCHK(hipMemcpy(got.data(), vram + (size_t)s * slab, slab, hipMemcpyDeviceToHost));
        if (memcmp(got.data(), host + (size_t)e * slab, slab) != 0) ++bad;
    }
    const auto & st = arena.stats();
    printf("\n  routings   %llu  hits %llu  misses %llu  evictions %llu\n",
           (unsigned long long)(st.hits + st.misses), (unsigned long long)st.hits,
           (unsigned long long)st.misses, (unsigned long long)st.evictions);
    printf("  hit rate   %.4f   (slots %d of %d pairs)\n", st.hit_rate(), arena.slots(), nl * ne);
    printf("  movement   %.3f GB fetched, %d resident slabs, %d differ from the host copy\n",
           moved / 1e9, arena.resident_count(), bad);
    if (bad) return 1;
    {   // ---- can the fetches hide under compute?  Steady state is max(fetch, compute) per
        // token, but only if layer L's routing is known d layers early, so the interesting
        // number is d = worst layer's fetch time / per-layer compute time.
        double tot_mb = 0, worst_layer_ms = 0, sum_layer_ms = 0;
        const double mb = real_slab_mb, bw = bw_gbs;            // GB/s == MB/ms
        for (auto & p : miss_bytes) {
            double tok_mb = 0;
            for (int l = 0; l < nl; ++l) {
                const double m = (double)p[l] / (double)slab * mb;   // trace slots -> real MB
                tok_mb += m;
                const double ms = m / bw;
                sum_layer_ms += ms;
                if (ms > worst_layer_ms) worst_layer_ms = ms;
            }
            tot_mb += tok_mb;
        }
        const double tok_fetch = sum_layer_ms / (double)miss_bytes.size();
        const double tok_comp = layer_us * nl / 1e3;
        const int d = (int)ceil(worst_layer_ms / (layer_us / 1e3));
        printf("  pipeline   %.1f MB/token fetched (%.2f MB/expert), %.2f ms/token at %.1f GB/s\n",
               tot_mb / (double)miss_bytes.size(), mb, tok_fetch, bw_gbs);
        printf("             compute %.2f ms/token (%d layers x %.0f us) -> steady state %.2f ms "
               "(%.1f tok/s) if overlapped\n", tok_comp, nl, layer_us,
               tok_fetch > tok_comp ? tok_fetch : tok_comp,
               1000.0 / (tok_fetch > tok_comp ? tok_fetch : tok_comp));
        const double mean_layer_mb = tot_mb / (double)miss_bytes.size() / nl;
        printf("             lookahead needed: d = %d layers (worst layer %.2f ms of fetches), "
               "%.1f MB in flight\n", d, worst_layer_ms, d * mean_layer_mb);
    }

    printf("\n  cross-check: python3 tools/expert_plan.py --trace %s --slots %d\n",
           trace_path ? trace_path : "TRACE", arena.slots());
    return 0;
}
