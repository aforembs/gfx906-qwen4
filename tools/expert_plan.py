#!/usr/bin/env python3
"""Expert-tier planner: slots, hit rate, and where a token's expert bytes come from.

P2's deliverable is an arena (VRAM expert slots over pinned RAM over SSD) and the
gate is "82%+ hit" at Mini's 8K.  What decides the arena is arithmetic plus one
distribution, and this tool is both:

  * the arena arithmetic is exact -- dense weights, the KV classes, runtime scratch
    and the slot size all come from measured numbers (include/gfx906-qwen4/ctx.hpp,
    MEASUREMENTS.md, tools/roofline.py);
  * the distribution is *not* fully measured.  A routing trace is what would settle
    it (`strata --dump-routing FILE` writes one), and until this repo can produce one
    the frequency model below is calibrated to the one anchor that was measured on this
    machine: 6005 slots -> 0.82 hit (MEASUREMENTS: "expert cache 6005 slots, 9.72 GiB,
    82% hit").  MEASUREMENTS R2's risk is exactly that this calibration is wrong, so
    every number that depends on it is printed as `modelled`.

What the tool answers, in the order the arena needs it:

    python3 tools/expert_plan.py                    # slots vs hit, 4 capacities (R2's test)
    python3 tools/expert_plan.py --profile PATH     # use a real STRP profile for the order
    python3 tools/expert_plan.py --arena both       # VRAM split and ms/token at 64k/128k/256k
    python3 tools/expert_plan.py --packs            # the same, priced at the measured decode rate

The hit rates here are *modelled* (one anchor, R14/R2).  A real trace -- `strata generate
--dump-routing`, replayed by tools/trace_hit.py -- puts the anchor at 0.868 measured against 0.823
modelled on this machine (R31), i.e. this tool's miss path is ~24% pessimistic.  Prefer the
measured curve where a trace exists; keep this one for the shape and for capacities nobody has
traced.

The two ms/token reports differ by design: --arena prices the hot half at HBM bandwidth and
assumes the decode is free (the original model), --packs uses the measured union rate for each
format and the measured slab size, which is what the kernels actually deliver (R21-R26).  Prefer
--packs for anything that decides a pack or a slot budget; --arena is kept for continuity with
R14/R18.
"""
import argparse
import math
import struct
from pathlib import Path

GB = 1e9

# ------------------------------------------------------------------ measured
VRAM_GB = 16.0            # 16368 MiB
VRAM_BW = 750.0           # GB/s, MEASUREMENTS
RAM_BW = 31.0             # GB/s
SSD_BW = 2.9              # GB/s, O_DIRECT
RUNTIME_GB = 1.0          # activations, logits, graph scratch (roofline.py)
ANCHOR_SLOTS = 6005       # the one measured operating point
ANCHOR_HIT = 0.82

# Packs and shapes (MEASUREMENTS "Models", roofline.py MODELS)
MODELS = {
    "mini": dict(name="inkling-2-mini UD-Q4_K_XL", pack=17.63, dense_frac=0.15, layers=48,
                 experts=128, topk=8, slot_mb=1.62 / 1.0 * 0.0 or 1.62,
                 kv_cell=2176, kv_global=8, kv_swa=40, swa=1024, qsa=0),
    "qwen": dict(name="qwen3.8-flash-next IQ3_XXS", pack=47.03, dense_frac=0.088, layers=48,
                 experts=512, topk=10, slot_mb=1.62,
                 kv_cell=2102, kv_global=12, kv_swa=0, swa=0, qsa=2051),
}
# One slot is the (gate|up + down) pair of one expert, 2 MB aligned; 1.62 MB is the
# measured figure roofline.py has used since the first plan.
SLOT_GB = 1.62 / 1000.0

# ------------------------------------------------------------------ the expert packs (R21-R25)
# Every expert format in the file now has a measured decode, so the tier can be priced at the
# rate the kernels actually reach instead of at HBM bandwidth.  `gate`/`down` are GB/s from the
# 10-experts-one-token union at the model's two shapes (640 x 2560 and 2560 x 640), 2 rows per
# wave; `bpv` is bytes per value.  Q8 is the SoA repack this plan used to assume; the others are
# the layouts the model ships.  Where a format's own shape was not measured, the family's
# representative stands in and the entry says so.
PACKS = {
    #      gate|up GB/s  down GB/s   B/value            source
    "q8":    dict(gate=543.0, down=497.0, bpv=1.0625, note="SoA repack, R23/R25"),
    "iq4nl": dict(gate=363.0, down=363.0, bpv=0.5625, note="18 of the 48 down tensors, R21"),
    "q20":   dict(gate=None,  down=227.0, bpv=0.2812, note="30 of the 48 down tensors, R23"),
    "iq3":   dict(gate=177.0, down=None,  bpv=0.3828, note="IQ3_XXS, R24"),
    "iq3s":  dict(gate=218.0, down=None,  bpv=0.4297, note="IQ3_S, R29"),
    "iq2s":  dict(gate=182.0, down=None,  bpv=0.3203, note="IQ2_S, R30"),
    "iq2xs": dict(gate=115.0, down=None,  bpv=0.2891, note="IQ2_XS, R30"),
    "iq2":   dict(gate=154.0, down=None,  bpv=0.2578, note="IQ2_XXS, R25"),
}

# The shipped mix, weighted by bytes (R19/R22): gate/up are 13.24 GB of IQ3_S/IQ3_XXS at the 4-value
# grid rate and 14.12 GB of IQ2_S/IQ2_XS/IQ2_XXS at the 8-value grid rate; down is 8.49 GB of
# IQ4_NL and 7.08 GB of Q2_0.  The weighted rate is bytes / sum(bytes / rate).
def _mix(pairs):
    b = sum(x[0] for x in pairs)
    return b / sum(x[0] / x[1] for x in pairs)


# gate/up, every format at its own measured rate since R30 -- no stand-ins left.  The byte weights
# are the per-projection totals from R19: IQ3_S 9.37 GB, IQ3_XXS 3.87, IQ2_S 5.38, IQ2_XS 4.84,
# IQ2_XXS 3.89 (27.35 GB over both projections).
SHIPPED = dict(
    gate=_mix([(9.37, PACKS["iq3s"]["gate"]), (3.87, PACKS["iq3"]["gate"]),
               (5.38, PACKS["iq2s"]["gate"]), (4.84, PACKS["iq2xs"]["gate"]),
               (3.89, PACKS["iq2"]["gate"])]),
    down=_mix([(8.49, PACKS["iq4nl"]["down"]), (7.08, PACKS["q20"]["down"])]),
    gate_bpv=_mix([(13.24, 0.4297), (14.12, 0.2891)]),      # IQ3 family / IQ2 family bytes/value
    down_bpv=_mix([(8.49, 0.5625), (7.08, 0.2812)]),
)

# Expert values per layer: gate and up are 640 x 2560 each, down is 2560 x 640 (R22).
GATE_VALUES = 640 * 2560
DOWN_VALUES = 2560 * 640


def slab_mb(gate_bpv, down_bpv):
    """One expert's three projections, in MB -- the unit the arena allocates."""
    return (2 * GATE_VALUES * gate_bpv + DOWN_VALUES * down_bpv) / 1e6


def kv_gb(m, ctx):
    g = min(ctx, m["qsa"]) if m["qsa"] else ctx
    return (m["kv_global"] * g + m["kv_swa"] * min(ctx, m["swa"])) * m["kv_cell"] / GB


# ------------------------------------------------------------------ the profile
def read_profile(path, n_expert=512):
    """STRP v1 (Strata's format, read here for the *ordering* only).

    `STRP`, then version, n_layers, n_expert, n_ranked, n_ranked (uint32), then
    n_ranked (layer, expert) uint16 pairs by descending frequency, then a
    n_layers x n_expert int32 rank table.  There are no counts in the file, which is
    the whole reason the frequency model below exists.
    """
    blob = Path(path).read_bytes()
    if blob[:4] != b"STRP":
        raise SystemExit(f"{path}: not an STRP profile")
    ver, nl, ne, nrank, _ = struct.unpack_from("<5I", blob, 4)
    if ver != 1:
        raise SystemExit(f"{path}: STRP version {ver}")
    pairs = [struct.unpack_from("<HH", blob, 24 + 4 * i) for i in range(nrank)]
    return nl, ne, pairs


def read_trace(path):
    """A trace from bench/r9_arena.hip: nl, positions, topk (uint32), then per position and
    layer the topk expert ids (uint16).  Reading the *same* routings the C++ arena ran is
    what makes the two hit rates comparable at all."""
    blob = Path(path).read_bytes()
    nl, pos, topk = struct.unpack_from("<3I", blob, 0)
    body = memoryview(blob)[12:]
    trace = []
    o = 0
    for _ in range(pos):
        tok = []
        for _ in range(nl):
            tok.append(list(struct.unpack_from("<%dH" % topk, body, o)))
            o += 2 * topk
        trace.append(tok)
    return nl, pos, topk, trace


def layer_spread(pairs, slots, n_layers):
    """How the top `slots` pairs distribute over layers: a global budget is only right
    if the hot set is not concentrated in a few layers."""
    from collections import Counter
    c = Counter(l for l, _ in pairs[:slots])
    vals = [c.get(l, 0) for l in range(n_layers)]
    return min(vals), max(vals), sum(vals) / n_layers


# ------------------------------------------------------------------ frequencies
def fit_exponent(n_pairs, slots, hit, topk):
    """Solve the Zipf exponent that reproduces the measured anchor.

    Weights are w_r = 1/(r+1)^s over the profile's rank order; holding the top
    `slots` gives hit = sum_{r<slots} w_r / sum_all w_r.  One measurement, one
    parameter -- and R2 exists because a single parameter may not describe the tail.

    The hit rate rises with s (uniform at s=0 gives slots/n_pairs, a steep Zipf gives
    ~1), so the bisection must move *up* when the modelled hit is below the anchor.  It
    was written the other way round first: it returned s=3, where the distribution is so
    peaked that the sampler could not find k distinct experts and the tool hung.
    """
    def hit_for(s):
        num = sum(1.0 / (r + 1) ** s for r in range(slots))
        den = sum(1.0 / (r + 1) ** s for r in range(n_pairs))
        return num / den
    lo, hi = 0.0, 2.0
    if hit_for(hi) < hit:                     # the anchor is steeper than a Zipf can be
        return hi, hit_for
    for _ in range(60):
        mid = (lo + hi) / 2
        if hit_for(mid) < hit:
            lo = mid
        else:
            hi = mid
    s = (lo + hi) / 2
    return s, hit_for


def fit_by_simulation(order, n_layers, n_expert, topk, tokens, policy="heat"):
    """Calibrate the exponent *through the simulation*, not analytically.

    The anchor (6005 slots -> 0.82) is a measured hit rate over *routing events*, and a
    router picks k distinct experts, which flattens the distribution: fitting the
    exponent so the top 6005 weights sum to 0.82 gave 0.73 in the simulation.  So solve
    for the exponent that reproduces the anchor under the policy it was measured with --
    a profile start plus adaptive swaps, which is `heat` here.
    """
    def hit_for(s):
        w = weights(len(order), s)
        return simulate(policy, order, make_trace(order, w, n_layers, n_expert, tokens, topk),
                        ANCHOR_SLOTS, n_layers)
    lo, hi = 0.0, 2.0
    if hit_for(hi) < ANCHOR_HIT:
        return hi
    for _ in range(7):                        # 7 simulations, ~4 s: a coarse but 1-D root
        mid = (lo + hi) / 2
        if hit_for(mid) < ANCHOR_HIT:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def weights(n_pairs, s):
    w = [1.0 / (r + 1) ** s for r in range(n_pairs)]
    tot = sum(w)
    return [x / tot for x in w]


# ------------------------------------------------------------------ the trace
def make_trace(order, w, n_layers, n_expert, tokens, topk, seed=7):
    """A synthetic routing trace: per token, every layer routes `topk` distinct experts.

    One trace, replayed by every policy and capacity -- generating it inside the
    simulation made the tool take minutes for no reason, and a shared trace is also the
    only way the policies are comparable.

    Sampling is inverse-CDF per layer (the layer's experts, ordered by rank, with their
    weights) plus a bounded redraw: after topk*4 tries the remaining slots are filled
    from the layer's highest-ranked experts not yet chosen, so this always terminates.
    A pure rejection loop does not: at a steep exponent the same expert is drawn forever
    and a set never grows.
    """
    import random
    rng = random.Random(seed)
    per_layer = [[] for _ in range(n_layers)]
    for r, (l, e) in enumerate(order):
        per_layer[l].append((r, e))
    cum = []
    for l in range(n_layers):
        cw, exps, tot = [], [], 0.0
        for r, e in per_layer[l]:
            tot += w[r]
            cw.append(tot)
            exps.append(e)
        cum.append((cw, exps, tot))

    trace = []
    for _ in range(tokens):
        tok = []
        for l in range(n_layers):
            cw, exps, tot = cum[l]
            chosen = []
            seen = set()
            tries = 0
            while len(chosen) < topk and tries < topk * 4:
                x = rng.random() * tot
                lo, hi = 0, len(cw) - 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    if cw[mid] < x:
                        lo = mid + 1
                    else:
                        hi = mid
                e = exps[lo]
                if e not in seen:
                    seen.add(e)
                    chosen.append(e)
                tries += 1
            for e in exps:                       # bounded fill, highest rank first
                if len(chosen) >= topk:
                    break
                if e not in seen:
                    seen.add(e)
                    chosen.append(e)
            tok.append(chosen)
        trace.append(tok)
    return trace


# ------------------------------------------------------------------ policies
def _victim_key(kind, heat, used, last, owner, slot):
    """static = insertion order, lru = last touch, heat = routings seen; then least recently
    used, then the *highest* slot index.

    The last term is load-bearing: slot index follows the profile rank (slot 0 is the hottest
    pair), so breaking a tie by lowest index evicts the hottest experts.  With thousands of
    seeded pairs tied at heat 0 that cost 1.5 points of hit rate in the C++ arena and 2.3 in
    this simulator, and the two disagreed because their tie-breaks did (R17)."""
    if kind == "static":
        k = used[slot]
    elif kind == "lru":
        k = last.get(owner, 0)
    else:
        k = heat.get(owner, 0)
    return (k, used[slot], -slot)


def simulate(kind, order, trace, slots, n_layers, n_experts=None):
    """Hit rate of a residency policy on a trace -- an exact mirror of `ExpertArena`.

    That matters: the first version of this function modelled residency as per-layer sets
    with no *global* budget, so with cap = ceil(slots/layers) it could hold 6048 pairs in a
    6005-slot pool and reported 0.918 where the C++ arena measured 0.901.  Two
    implementations of one policy agreeing on the same trace is the point of the exercise,
    so this one follows `ExpertArena::slot/victim_slot/fill` step for step:

      free slot -> this layer's coldest (only if the layer is at its cap) -> globally coldest
      'static' mode changes the victim ordering to insertion order, nothing else
    """
    cap = max(1, (slots + n_layers - 1) // n_layers)          # as ExpertArena::cap_
    n_experts = n_experts or (max((e for _, e in order)) + 1)
    slot_of = {}                                              # (layer, expert) -> slot
    owner = [-1] * slots                                      # slot -> (layer, expert)
    per_layer = [0] * n_layers
    layer_slots = [set() for _ in range(n_layers)]            # so a layer's scan is its own
    free = []                                                 # stack of free slots (filled seed)
    heat = {}
    last = {}
    used = [0] * slots
    clock = 0
    hits = misses = 0

    def seed():
        nonlocal slot_of, owner, per_layer
        n = 0
        s = 0
        for l, e in order:
            if n >= slots:
                break
            if per_layer[l] >= cap:
                continue
            slot_of[(l, e)] = s
            owner[s] = (l, e)
            per_layer[l] += 1
            layer_slots[l].add(s)
            n += 1
            s += 1
        return n

    seeded = seed()
    free = list(range(slots - 1, seeded - 1, -1))              # only what the seed left over
    for tok in trace:
        for l, chosen in enumerate(tok):
            for e in chosen:
                clock += 1
                heat[(l, e)] = heat.get((l, e), 0) + 1
                last[(l, e)] = clock
                if (l, e) in slot_of:
                    hits += 1
                    used[slot_of[(l, e)]] = clock
                    continue
                misses += 1
                if free:
                    v = free.pop()
                elif per_layer[l] >= cap:                     # this layer's coldest
                    best = None
                    for i in layer_slots[l]:
                        k = _victim_key(kind, heat, used, last, owner[i], i)
                        if best is None or k < best[0]:
                            best = (k, i)
                    v = best[1]
                else:                                         # globally coldest
                    best = None
                    for i in layer_slots[l]:                  # prefer this layer anyway
                        k = _victim_key(kind, heat, used, last, owner[i], i)
                        if best is None or k < best[0]:
                            best = (k, i)
                    for ll in range(n_layers):
                        if ll == l or per_layer[ll] <= cap - 1:
                            continue                          # only steal from a layer at cap
                        for i in layer_slots[ll]:
                            k = _victim_key(kind, heat, used, last, owner[i], i)
                            if k < best[0]:
                                best = (k, i)
                    v = best[1]
                old = owner[v]
                if old != -1:
                    slot_of.pop(old, None)
                    per_layer[old[0]] -= 1
                    layer_slots[old[0]].discard(v)
                    free.append(v) if False else None          # the slot is reused at once
                owner[v] = (l, e)
                slot_of[(l, e)] = v
                per_layer[l] += 1
                layer_slots[l].add(v)
                used[v] = clock
    return hits / max(1, hits + misses)


# ------------------------------------------------------------------ arena
def arena(key, ctx, kv_mode="working"):
    """Slots and spare VRAM at a context.

    kv_mode "working" is the plan's keystone: only the cells the indexer hands this step
    are resident (Qwen 52 MB), so the KV does not eat the arena.  kv_mode "full" is the
    honest alternative -- keep the whole context resident -- and it is printed beside the
    working set, because that is the choice the arena makes.
    """
    m = MODELS[key]
    dense = m["pack"] * m["dense_frac"]
    kv = kv_gb(m, ctx) if kv_mode == "working" else \
        (m["kv_global"] * ctx + m["kv_swa"] * min(ctx, m["swa"])) * m["kv_cell"] / GB
    spare = VRAM_GB - dense - kv - RUNTIME_GB
    slots = max(0, int(spare / SLOT_GB))
    return dense, kv, spare, slots


def tier_row(key, pairs, nl, ne, ctx, gate_rate, down_rate, gate_bpv, down_bpv, tokens):
    """Slots, hit rate and the expert phase's ms/token for one pack choice.

    The slot size changes with the pack, so the hit rate changes with it -- that coupling is
    the whole point: a Q8 repack triples the slab and buys itself a smaller arena.
    """
    m = MODELS[key]
    dense = m["pack"] * m["dense_frac"]
    kv = kv_gb(m, ctx)
    spare = VRAM_GB - dense - kv - RUNTIME_GB
    slab = slab_mb(gate_bpv, down_bpv) / 1000.0          # GB per expert
    slots = max(0, int(spare / slab))
    s = fit_by_simulation(pairs, nl, ne, m["topk"], max(40, tokens // 3))
    w = weights(len(pairs), s)
    trace = make_trace(pairs, w, nl, ne, tokens, m["topk"])
    h = simulate("heat", pairs, trace, slots, nl)
    # per token: every layer routes topk experts, and the GEMV reads all of them (a miss was
    # uploaded, it still has to be decoded)
    gate_gb = m["layers"] * m["topk"] * 2 * GATE_VALUES * gate_bpv / 1e9
    down_gb = m["layers"] * m["topk"] * DOWN_VALUES * down_bpv / 1e9
    decode = (gate_gb / gate_rate + down_gb / down_rate) * 1000.0
    cold = (gate_gb + down_gb) * (1 - h)
    miss = cold / RAM_BW * 1000.0
    return dict(slots=slots, slab=slab, hit=h, gate_gb=gate_gb, down_gb=down_gb,
                decode=decode, miss=miss, total=decode + miss, bytes=gate_gb + down_gb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=str(Path.home() /
                    "Sw/Strata/terminal/data/expert-profile.bin"))
    ap.add_argument("--arena", default="qwen", help="qwen | mini | both (all three contexts)")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--trace", default=None, help="a trace from bench/r9_arena.hip to replay")
    ap.add_argument("--slots", type=int, default=None, help="with --trace: the slot count it ran")
    ap.add_argument("--packs", action="store_true",
                    help="price the expert tier at the measured decode rates (R21-R25)")
    args = ap.parse_args()

    prof = None
    if Path(args.profile).exists():
        nl, ne, pairs = read_profile(args.profile)
        prof = (nl, ne, pairs)
        print(f"profile: {args.profile} ({nl} layers x {ne} experts, {len(pairs)} ranked)")
        mn, mx, avg = layer_spread(pairs, ANCHOR_SLOTS, nl)
        print(f"  top {ANCHOR_SLOTS} pairs sit {mn}..{mx} per layer (mean {avg:.0f} of "
              f"{ne}) -- a global slot budget is fair to every layer")
    else:
        nl, ne, pairs = 48, 512, [(l, e) for l in range(48) for e in range(512)]
        print("profile: none (using a uniform order; the ranking is what makes the "
              "static policy good)")

    if args.trace:
        nl, pos, topk, tr = read_trace(args.trace)
        slots = args.slots or ANCHOR_SLOTS
        print(f"\ntrace {args.trace}: {pos} positions x {nl} layers x top-{topk}, "
              f"{slots} slots")
        print(f"  {'policy':>8} {'hit rate':>9}   (the C++ arena ran `heat`; the two must agree)")
        for kind in ("static", "lru", "heat"):
            print(f"  {kind:>8} {simulate(kind, pairs, tr, slots, nl):9.4f}")
        return

    # ---- slot capacity vs hit rate, at the four capacities R2 asks for
    print(f"\nexpert slots vs hit rate (modelled: Zipf fitted so {ANCHOR_SLOTS} -> "
          f"{ANCHOR_HIT:.2f}; a real trace measured 0.868 at that anchor, R31)")
    calib_tokens = max(40, args.tokens // 3)
    for key in ("mini", "qwen"):
        m = MODELS[key]
        s = fit_by_simulation(pairs, nl, ne, m["topk"], calib_tokens)
        w = weights(len(pairs), s)
        print(f"  {m['name']}  (top-{m['topk']} of {m['experts']}, zipf s={s:.3f}, "
              f"calibrated so heat@{ANCHOR_SLOTS} = {ANCHOR_HIT:.2f})")
        trace = make_trace(pairs, w, nl, ne, args.tokens, m["topk"])
        print(f"    {'slots':>6} {'static':>7} {'lru':>7} {'heat':>7} {'GB VRAM':>8}"
              f"   (heat@{ANCHOR_SLOTS} is the measured anchor by construction)")
        for slots in (1500, 3000, ANCHOR_SLOTS, 12000):
            row = [simulate(kind, pairs, trace, slots, nl) for kind in ("static", "lru", "heat")]
            print(f"    {slots:6d} {row[0]:7.3f} {row[1]:7.3f} {row[2]:7.3f} "
                  f"{slots * SLOT_GB:8.2f}")
        print(f"    all {len(pairs)} pairs resident would be 1.000: the ceiling is the "
              f"trace and the RAM tier, not the slot count")

    # ---- the expert tier at the measured decode rates (R21-R25)
    if args.packs:
        options = [
            ("as shipped", SHIPPED["gate"], SHIPPED["down"],
             SHIPPED["gate_bpv"], SHIPPED["down_bpv"]),
            ("all IQ2_XXS", PACKS["iq2"]["gate"], PACKS["iq2"]["gate"], 0.2578, 0.2578),
            ("all Q8 repack", PACKS["q8"]["gate"], PACKS["q8"]["down"], 1.0625, 1.0625),
        ]
        pack_keys = ["mini", "qwen"] if args.arena == "both" else [args.arena]
        for ctx in (65536, 262144):
            print(f"\nexpert tier at {ctx // 1024}k, priced at the measured decode rate "
                  f"(R21-R25; hit rate modelled, R2's open question)")
            for key in pack_keys:
                if key not in MODELS:
                    raise SystemExit(f"--packs {key}: qwen, mini or both")
                m = MODELS[key]
                print(f"  {m['name']}  (top-{m['topk']} of {m['experts']}, {m['layers']} layers)")
                print(f"    {'pack':>13} {'slab MB':>7} {'slots':>6} {'hit':>5} "
                      f"{'GB/tok':>6} {'decode ms':>9} {'miss ms':>7} {'total ms':>8}  {'tok/s':>6}")
                for name, gr, dr, gb, db in options:
                    r = tier_row(key, pairs, nl, ne, ctx, gr, dr, gb, db, args.tokens)
                    tps = 1000.0 / r["total"] if r["total"] > 0 else 0.0
                    print(f"    {name:>13} {r['slab'] * 1000:7.2f} {r['slots']:6d} "
                          f"{r['hit']:5.3f} {r['bytes']:6.2f} {r['decode']:9.2f} "
                          f"{r['miss']:7.2f} {r['total']:8.2f}  {tps:6.1f}")
                print(f"    (decode = routed bytes / measured union rate; miss = the cold "
                      f"fraction at {RAM_BW:.0f} GB/s of RAM)")

    # ---- the arena at each context
    keys = ["mini", "qwen"] if args.arena == "both" else [args.arena]
    for ctx in (65536, 131072, 262144):
        print(f"\narena at {ctx // 1024}k (VRAM {VRAM_GB:.0f} GB, slot {SLOT_GB * 1000:.2f} MB)")
        for key in keys:
            if key not in MODELS:
                raise SystemExit(f"--arena {key}: qwen, mini or both")
            m = MODELS[key]
            dense, kv, spare, slots = arena(key, ctx)
            s = fit_by_simulation(pairs, nl, ne, m["topk"], calib_tokens)
            w = weights(len(pairs), s)
            trace = make_trace(pairs, w, nl, ne, args.tokens, m["topk"])
            h = simulate("heat", pairs, trace, slots, nl)
            # per token: the routed experts of every layer, once hit once miss
            routed_gb = m["layers"] * m["topk"] * SLOT_GB
            hot = routed_gb * h / VRAM_BW * 1000
            cold_gb = routed_gb * (1 - h)
            cold = cold_gb / RAM_BW * 1000
            print(f"  {m['name']}")
            print(f"    dense {dense:5.2f} GB + KV {kv:5.2f} GB + scratch {RUNTIME_GB:.1f} GB"
                  f" -> {slots} slots ({slots * SLOT_GB:.2f} GB), hit {h:.3f} (modelled)")
            print(f"    routed {routed_gb:.2f} GB/token: {hot:5.2f} ms from VRAM, "
                  f"{cold:5.2f} ms from RAM ({cold_gb:.2f} GB at {RAM_BW:.0f} GB/s)")
            print("    (hot priced at HBM bandwidth, decode assumed free: see --packs for the "
                  "measured version)")
            print(f"    => expert tier {hot + cold:5.2f} ms/token; the RAM half is "
                  f"{100 * cold / max(1e-9, hot + cold):.0f}% of it")
            if m["kv_global"] * ctx * m["kv_cell"] / GB > kv + 0.01:
                d2, kv2, sp2, sl2 = arena(key, ctx, "full")
                h2 = simulate("heat", pairs, trace, sl2, nl)
                r2 = m["layers"] * m["topk"] * SLOT_GB
                cold2 = r2 * (1 - h2) / RAM_BW * 1000
                print(f"    if the whole KV were resident instead ({kv2:.2f} GB): "
                      f"{sl2} slots, hit {h2:.3f}, RAM misses {cold2:.2f} ms/token "
                      f"(+{cold2 - cold:.2f})")
    print("\nmodelled, not measured: the frequency model is one anchor (R2).  A real trace\n"
          "(`strata --dump-routing FILE`) replaces it and this tool should be re-run --\n"
          "Strata's own note is that a ranking read as a frequency curve claimed 94.9%\n"
          "where 69.2% was measured at 5805 slots, so expect the numbers above to fall.")


if __name__ == "__main__":
    main()
