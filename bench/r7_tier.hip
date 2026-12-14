// r7_tier: the expert tier's movement path -- slot arena, upload, evict, overlap.
//
// P2's arena is three tiers (VRAM slots over pinned RAM over SSD).  R14 answered the
// *policy* question with the profile (rank order, static start, hit vs slots); this
// answers the *movement* question, which is the one that decides whether the tier can
// be transparent:
//
//   * a miss must copy one expert slab (gate|up + down) into a VRAM slot -- 1.62 MB for
//     Qwen's IQ3_XXS expert, 4.5 MB for Mini's Q4, and 8.5 MB if the kernels read a Q8
//     repack, which is the difference R15 is about;
//   * it goes on a copy stream, so it should hide behind the compute stream's work on
//     the slot it is replacing (PLAN 3.3: one copy stream + events, per-layer);
//   * the copy is PCIe 3.0 x16, measured 12.7-14.2 GB/s host->device (MEASUREMENTS).
//
// The bench runs the real thing: pinned host slabs, a VRAM slot pool, `hipMemcpyAsync`
// on a copy stream, an event per upload, a GEMV on the compute stream that waits for it.
// It reports the achieved GB/s, the overlap factor (serial sum / measured), the per-token
// movement at a realistic hit rate for three slab sizes, and it checks every uploaded slab
// byte for byte against the host copy -- a tier that moves bytes wrongly is worse than one
// that moves them slowly.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>
#include "gfx906-qwen4/q8.hpp"
#include "kernels/q8_gemv.hip"

using namespace gfx906_qwen4;

#define HIPCHK(x) do { hipError_t _e = (x); if (_e) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); exit(1); } } while (0)

int main(int argc, char ** argv) {
    const int slots    = argc > 1 ? atoi(argv[1]) : 8;      // VRAM slots
    const int experts  = argc > 2 ? atoi(argv[2]) : 128;    // experts the arena can see
    const int layers   = argc > 3 ? atoi(argv[3]) : 48;
    const int topk     = argc > 4 ? atoi(argv[4]) : 10;
    const int iters    = argc > 5 ? atoi(argv[5]) : 3;
    // one expert slab: gate|up 2*moe_inter x K, then down H x moe_inter (Mini-shaped)
    const int H = 2304, moe_inter = H / 2;
    const int rows_up = 2 * moe_inter, rows_dn = H;
    const int nblk_up = H / QK8_0, nblk_dn = moe_inter / QK8_0;
    const size_t up_q = (size_t)rows_up * nblk_up * QK8_0, dn_q = (size_t)rows_dn * nblk_dn * QK8_0;
    const size_t up_d = (size_t)rows_up * nblk_up * sizeof(__half), dn_d = (size_t)rows_dn * nblk_dn * sizeof(__half);
    const size_t slab = up_q + dn_q + up_d + dn_d;
    printf("tier: %d slots x %.2f MB, %d experts, %d layers x top-%d = %d routings, %d iters\n",
           slots, slab / 1e6, experts, layers, topk, layers * topk, iters);
    printf("      slab = gate|up %dx%d + down %dx%d, Q8 SoA\n", rows_up, H, rows_dn, moe_inter);

    hipStream_t comp, copy;
    HIPCHK(hipStreamCreate(&comp));
    HIPCHK(hipStreamCreate(&copy));

    // ---- pinned host slabs, one per expert (what the RAM tier would hold)
    uint8_t * host = nullptr;
    HIPCHK(hipHostMalloc((void **)&host, slab * experts, hipHostMallocDefault));
    {
        std::vector<float> row(std::max(H, moe_inter));
        for (int e = 0; e < experts; ++e) {
            uint8_t * p = host + (size_t)e * slab;
            int8_t * q = (int8_t *)p;
            __half * d = (__half *)(p + up_q + dn_q);
            for (int r = 0; r < rows_up; ++r) {
                for (int i = 0; i < H; ++i)
                    row[i] = 0.4f * sinf((float)(((e * 31 + r) * 17 + i * 3) % 10007) * 0.0013f);
                pack_q8_soa_row(row.data(), q + (size_t)r * nblk_up * QK8_0, d + (size_t)r * nblk_up, H);
            }
            for (int r = 0; r < rows_dn; ++r) {
                for (int i = 0; i < moe_inter; ++i)
                    row[i] = 0.4f * cosf((float)(((e * 29 + r) * 23 + i * 5) % 10009) * 0.0011f);
                pack_q8_soa_row(row.data(), q + up_q + (size_t)r * nblk_dn * QK8_0,
                                d + up_d / sizeof(__half) + (size_t)r * nblk_dn, moe_inter);
            }
        }
    }

    // ---- VRAM: the slot pool, plus one activation and one output
    uint8_t * vram = nullptr;
    HIPCHK(hipMalloc((void **)&vram, slab * slots));
    int8_t * aq; __half * ad; float * out;
    HIPCHK(hipMalloc(&aq, (size_t)nblk_up * QK8_0));
    HIPCHK(hipMalloc(&ad, sizeof(__half) * nblk_up));
    HIPCHK(hipMalloc(&out, sizeof(float) * rows_up));
    {
        std::vector<float> x(H), q((size_t)nblk_up * QK8_0);
        std::vector<int8_t> qs((size_t)nblk_up * QK8_0);
        std::vector<__half> ds(nblk_up);
        for (int i = 0; i < H; ++i) x[i] = 0.5f * cosf((float)(i * 7 % 4001) * 0.001f);
        pack_q8_soa_row(x.data(), qs.data(), ds.data(), H);
        HIPCHK(hipMemcpy(aq, qs.data(), qs.size(), hipMemcpyHostToDevice));
        HIPCHK(hipMemcpy(ad, ds.data(), ds.size() * sizeof(__half), hipMemcpyHostToDevice));
    }

    // ---- residency table: expert -> slot, and the slot's last use
    std::vector<int> slot_of(experts, -1), used_at(slots, -1);
    std::vector<hipEvent_t> ready(slots);
    for (auto & e : ready) HIPCHK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
    hipEvent_t up_done; HIPCHK(hipEventCreate(&up_done));

    double upload_bytes = 0, upload_us = 0, total_us = 0, compute_us = 0;
    int misses = 0, hits = 0;
    long clock = 0;
    unsigned u = 12345u;

    hipEvent_t t0, t1; HIPCHK(hipEventCreate(&t0)); HIPCHK(hipEventCreate(&t1));
    // one pass: the routings of `layers` layers x top-k, in the order the router gives
    auto pass = [&](bool time_it) {
        for (int L = 0; L < layers; ++L) {
            for (int k = 0; k < topk; ++k) {
                // a profile-ish spread: skewed towards a hot head, with a different
                // ordering per layer (the profile rank is per layer).  A uniform pick
                // never hits in 8 slots, which made the first version's hit rate 0.000
                // and its "overlap factor" meaningless.
                u = (u * 1103515245u + 12345u);
                const double uu = ((u >> 8) & 0xffff) / 65535.0;
                const int e = std::min(experts - 1, (int)(experts * std::pow(uu, 2.4)));
                ++clock;
                int s = slot_of[e];
                if (s < 0) {                                    // miss: fetch into a slot
                    ++misses;
                    int victim = 0;
                    for (int i = 1; i < slots; ++i) if (used_at[i] < used_at[victim]) victim = i;
                    // evicting means the old expert leaves the table
                    for (int x = 0; x < experts; ++x) if (slot_of[x] == victim) slot_of[x] = -1;
                    if (time_it) HIPCHK(hipEventRecord(up_done, copy));
                    HIPCHK(hipMemcpyAsync(vram + (size_t)victim * slab, host + (size_t)e * slab, slab,
                                          hipMemcpyHostToDevice, copy));
                    HIPCHK(hipEventRecord(ready[victim], copy));
                    HIPCHK(hipStreamWaitEvent(comp, ready[victim], 0));
                    slot_of[e] = victim;
                    s = victim;
                    upload_bytes += (double)slab;
                } else {
                    ++hits;
                }
                used_at[s] = clock;
                // the consumer: the gate|up union for this one expert (real kernel, real bytes)
                const uint8_t * base = vram + (size_t)s * slab;
                int2 one = make_int2(0, 0);
                (void)one;
                launch_gemv_soa<1, true>(base, base + up_q + dn_q, aq, ad, out, rows_up, nblk_up, comp);
            }
        }
        HIPCHK(hipStreamSynchronize(comp));
    };

    // ---- correctness first: every slot must equal the host slab of the expert it holds
    pass(false);
    {
        int bad = 0;
        for (int e = 0; e < experts; ++e) {
            const int s = slot_of[e];
            if (s < 0) continue;
            std::vector<uint8_t> got(slab);
            HIPCHK(hipMemcpy(got.data(), vram + (size_t)s * slab, slab, hipMemcpyDeviceToHost));
            if (memcmp(got.data(), host + (size_t)e * slab, slab) != 0) ++bad;
        }
        printf("  residency    %d/%d resident, %d slab(s) differ from the host copy, "
               "%d hits %d misses\n", slots, experts, bad, hits, misses);
        if (bad) return 1;
        if (hits + misses != layers * topk) return 1;
    }

    // ---- time it: the same pass, then the two halves in isolation
    misses = hits = 0; clock = 0;
    std::fill(slot_of.begin(), slot_of.end(), -1);
    std::fill(used_at.begin(), used_at.end(), -1);
    upload_bytes = 0;
    HIPCHK(hipEventRecord(t0, comp));
    pass(true);
    HIPCHK(hipEventRecord(t1, comp));
    HIPCHK(hipEventSynchronize(t1));
    float ms = 0; HIPCHK(hipEventElapsedTime(&ms, t0, t1));
    total_us = ms * 1e3;

    // uploads alone
    HIPCHK(hipEventRecord(t0, copy));
    for (int i = 0; i < iters; ++i)
        for (int e = 0; e < experts; ++e)
            HIPCHK(hipMemcpyAsync(vram + (size_t)(e % slots) * slab, host + (size_t)e * slab, slab,
                                  hipMemcpyHostToDevice, copy));
    HIPCHK(hipEventRecord(t1, copy));
    HIPCHK(hipEventSynchronize(t1));
    HIPCHK(hipEventElapsedTime(&ms, t0, t1));
    const double up_only_us = ms * 1e3 / (iters * experts);

    // compute alone (all hits)
    HIPCHK(hipEventRecord(t0, comp));
    for (int i = 0; i < iters; ++i)
        for (int e = 0; e < experts; ++e)
            launch_gemv_soa<1, true>(vram + (size_t)(e % slots) * slab,
                                     vram + (size_t)(e % slots) * slab + up_q + dn_q, aq, ad, out,
                                     rows_up, nblk_up, comp);
    HIPCHK(hipEventRecord(t1, comp));
    HIPCHK(hipEventSynchronize(t1));
    HIPCHK(hipEventElapsedTime(&ms, t0, t1));
    const double comp_only_us = ms * 1e3 / (iters * experts);

    const double n = layers * topk;
    const double hit = 1.0 - (double)misses / n;
    // The slab that moves is the *packed* expert, not a Q8 repack -- unless the kernels
    // decode the pack in place, which the Q8-only MoE path does not.  Both sizes, because
    // the difference is the whole argument:
    const double vals = (double)rows_up * H + (double)rows_dn * moe_inter;
    const double q8_slab = vals * 1.0625;                 // what this bench moves
    const double iq3_slab = vals * 0.4375;                // Qwen IQ3_XXS-ish, 3.5 bits
    const double q4_slab = vals * 0.5625;                 // Mini UD-Q4_K_XL
    const double bw = upload_bytes / (total_us * 1e3);    // achieved, GB/s
    printf("\n  movement     %d misses of %d routings (hit %.3f), %.2f GB moved, %.2f GB/s of slab\n",
           misses, layers * topk, hit, upload_bytes / 1e9, bw);
    printf("  pieces       upload alone %.1f us/slab (%.1f GB/s), compute alone %.1f us/expert\n",
           up_only_us, slab / (up_only_us * 1e3), comp_only_us);
    printf("  overlapped   %.0f us measured, serial sum %.0f us -> factor %.2f\n", total_us,
           misses * up_only_us + n * comp_only_us, (misses * up_only_us + n * comp_only_us) / total_us);

    // per token, at a *useful* hit rate, and against the layer's compute
    printf("\n  per token (48 layers x top-10 = 480 routings, compute %.1f ms of GEMV at this\n"
           "  shape), the miss path must move (1-h) x 480 x slab:\n", 480 * comp_only_us / 1e3);
    printf("    %-22s %10s %10s %10s %10s\n", "slab", "0.86 hit", "0.82 hit", "0.70 hit", "GB/s");
    const char * names[] = {"Q8 SoA (this bench)", "Mini UD-Q4_K_XL", "Qwen IQ3_XXS"};
    const double slabs[] = {q8_slab, q4_slab, iq3_slab};
    for (int i = 0; i < 3; ++i) {
        printf("    %-22s", names[i]);
        for (double h : {0.86, 0.82, 0.70}) {
            const double gb = (1.0 - h) * 480 * slabs[i] / 1e9;
            printf(" %7.2f ms", gb / bw * 1000);
        }
        printf(" %8.1f MB/slab\n", slabs[i] / 1e6);
    }
    const double comp_tok_ms = n * comp_only_us / 1e3;      // all 480 routings computed
    const double q8_tok_ms = (1 - 0.86) * 480 * q8_slab / 1e9 / bw * 1000;
    const double iq3_tok_ms = (1 - 0.86) * 480 * iq3_slab / 1e9 / bw * 1000;
    printf("  => at 0.86 hit the on-demand fetch of a Q8 slab is %.1fx the layer's compute\n"
           "     (%.0f ms against %.1f ms); the packed slab is %.1fx.  So the tier is only\n"
           "     transparent with a *lookahead* (PLAN 3.6: issue the fetch 1-2 layers early),\n"
           "     and with the kernels decoding the pack rather than a repack.\n",
           q8_tok_ms / comp_tok_ms, q8_tok_ms, comp_tok_ms, iq3_tok_ms / comp_tok_ms);
    printf("     A Q8 repack of that expert is %.1fx the packed bytes: the same factor on the\n"
           "     arena's movement and on its slot count, i.e. the expert GEMV needs an IQ3/IQ4\n"
           "     decode path, not the Q8 SoA the union kernel reads today.\n",
           q8_slab / iq3_slab);
    return 0;
}
