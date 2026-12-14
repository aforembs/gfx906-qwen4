#!/usr/bin/env python3
"""Roofline for the gfx906 box: bytes/token, KV size, projected tok/s.

Constants are measured on this machine (see MEASUREMENTS.md) or read from the
model's own config/GGUF.  The Qwen row is calibrated against the 42 tok/s the
existing Strata build already reaches at 65K, so the projections are anchored in
a real number.  Run: python3 tools/roofline.py
"""
import math
import sys

GB = 1e9

HW = {
    "vram_gb": 16.0,     # 16368 MiB reported by HIP
    "vram_bw": 750.0,    # GB/s: torch uint8 copy 691, fp32 triad 767
    "ram_gb": 56.0,      # 62 GiB installed, 6 GiB left to the page cache
    "ram_bw": 31.0,      # GB/s: torch fp32 triad, 32 threads, 4-die 2990WX
    "ssd_bw": 2.9,       # GB/s: dd O_DIRECT, 970 EVO Plus holding the packs
    "pcie_bw": 13.0,     # GB/s host->device (engine probe: 14.2)
    "runtime_gb": 1.0,   # activations, logits, graph scratch
}

MODELS = {
    # The model this box runs (`serve.sh qwen4`): qwen4exp, GSQ-RCO IQ3_XXS (a non-uniform type per
    # tensor) + a Q8_0 n-gram table as the model's second file + an MTP head.  Every number here is
    # read out of the GGUF's own tensor table (R73).
    "qwen4-35b-a3b GSQ-RCO IQ3_XXS": dict(
        packs=[14.03],             # on GPU: 1.92 GB dense + 12.11 GB of expert packs (blk.0..39)
        dense_frac=1.921 / 14.03,  # measured: the file's non-expert tensor bytes, token_embd excluded
        routed_frac=8 / 256,       # 256 experts, top-8 (expert_used_count)
        pairs=40 * 256,            # 10240 (layer, expert) slabs in the trunk
        slot_gb=1.183 / 1000,      # mean (layer, expert) slab; the file ships 0.729-1.352 MB
        kv_cell=1088,              # 2 sides * 2 kv heads * (256/32 blocks * 34 B), Q8
        kv_cell_f16=2048,          # what an fp16 cache would cost, the same cell
        kv_global=10, kv_swa=0, swa=0,   # 30 GDN layers + 10 full-attention (ratio 4)
        kv_work_gb=0.0223,         # 10 layers * 2051 selected cells * 1088 B -- the QSA budget
        engram_gb=21.76,           # Q8_0 n-gram table: 16 rows of 128 values per token = 2176 B
        overhead_ms=4.62,          # = R53's 9.18 ms/token minus dense + experts at 750/31 GB/s
        anchor=None,               # no measured tok/s yet; R52 is a phase table, not an engine
    ),
    "qwen3.8-flash-next IQ3_XXS": dict(
        packs=[47.03],             # engram table (28.8 GB) stays on SSD
        dense_frac=0.088,          # measured: 4.12 of 47.03 GB is non-expert
        routed_frac=10 / 512,
        pairs=48 * 512,            # 24576 -- the set R31 traced
        slot_gb=1.62 / 1000,       # one hot expert (48x512 pair) in IQ2/IQ3, measured
        kv_cell=1088,              # 2 sides * 2 kv heads * (256/32 blocks * 34 B), Q8 -- what R35 writes
        # the engine this repo replaces keeps fp16 instead: 0.77 GiB / (32768 * 12) = 2102 B, i.e.
        # 6.61 GB at 256K against 3.42 packed (R45).  Both numbers are in ctx.hpp.
        kv_cell_f16=2102,
        kv_global=12, kv_swa=0, swa=0,
        kv_work_gb=0.027,          # 12 layers * 2051 selected cells * 1088 B (Q8; 0.052 as fp16)
        engram_gb=28.8,
        overhead_ms=12.8,          # calibrated to reproduce the measured 42 tok/s at 65K
        anchor=(65536, 9.72, 42.0),
    ),
}

CONTEXTS = [8192, 32768, 65536, 131072, 262144]
# The three sizes the engine ships as a switch; the same names r6_layer --ctx takes.
# 1m is not a switch (ctx.hpp stops at 256k) but Qwen4-35B-A3B declares 1048576, so it can be
# asked for by name here: `python3 tools/roofline.py --ctx 1m`.
CTX_NAMES = {65536: "64k", 131072: "128k", 262144: "256k", 1048576: "1m"}
SLOT_GB = 1.62 / 1000          # one hot expert (48x512 pair) in IQ2/IQ3, measured (qwen3.8's)


def kv_gb(m, ctx, q8=False):
    cell = m.get("kv_cell_q8", m["kv_cell"]) if q8 else m["kv_cell"]
    return (m["kv_global"] * ctx + m["kv_swa"] * min(ctx, m["swa"])) * cell / GB


# R31's measured coverage curve, as a function of how much of the expert *set* is
# resident: 24576 (layer, expert) pairs for Qwen3.8 with 1500/3000/6005/12000 slots is
# 6.1/12.2/24.4/48.8% of the set and covers 50/69/89/99.8% of the routed traffic, and the
# token-weighted hit at 24.4% measured 0.868 (LRU) / 0.887 (profile-static).  Hit is
# coverage minus ~2 points, so the curve is anchored in four measured points rather than
# in one point and a guess -- which matters for Qwen4, whose 58% residency is a different
# place on this curve entirely.
R31 = [(0.061, 0.500), (0.122, 0.690), (0.244, 0.890), (0.488, 0.998)]
HIT_GAP = 0.022


def hit_rate(slots, pairs):
    """Token-weighted expert hit for `slots` resident of `pairs` possible (R31)."""
    r = slots / float(pairs)
    cov = R31[-1][1]
    if r <= R31[0][0]:
        cov = R31[0][1] * (r / R31[0][0]) ** 0.5
    elif r < R31[-1][0]:
        for (r0, c0), (r1, c1) in zip(R31, R31[1:]):
            if r0 <= r <= r1:                      # log-linear between adjacent anchors
                t = (math.log(r) - math.log(r0)) / (math.log(r1) - math.log(r0))
                cov = c0 + t * (c1 - c0)
                break
    return min(0.995, max(0.0, cov - HIT_GAP))


def plan(m, w_gb, ctx, kv_in_vram, overhead_ms=None):
    """The engine's VRAM policy: dense -> KV -> expert slots."""
    dense = w_gb * m["dense_frac"]
    routed = w_gb * (1 - m["dense_frac"]) * 0 + (w_gb * (1 - m["dense_frac"]))  # placeholder
    kv = kv_gb(m, ctx)
    kv_res = kv if kv_in_vram else min(kv, 1.5)
    eg = HW["vram_gb"] - dense - kv_res - HW["runtime_gb"]
    slots = max(200, int(eg / m.get("slot_gb", SLOT_GB)))
    return dense, kv, kv_res, eg, slots


def step_ms(m, dense, hit, kv_res, kv, overhead_ms=None, batch=1):
    # batching amortises dense reads and the fixed overhead, but the expert
    # union of B streams grows ~2.2x for B=4 (measured on comparable engines)
    union = 1.0 if batch == 1 else 2.2
    dense_t = dense / HW["vram_bw"] * 1000
    hot = m["routed"] * union * hit / HW["vram_bw"] * 1000
    cold = m["routed"] * union * (1 - hit) / HW["ram_bw"] * 1000
    stream_gb = max(0.0, kv - kv_res) if m["kv_work_gb"] is None else min(
        max(0.0, kv - kv_res), m["kv_work_gb"])
    kv_t = stream_gb / HW["ram_bw"] * 1000
    return dense_t + hot + cold + kv_t + (m["overhead_ms"] if overhead_ms is None else overhead_ms)


def report(name, m):
    print(f"== {name}")
    print(f"   routed bytes/token {m['routed']:.2f} GB, dense {m['dense']:.2f} GB, "
          f"engram on SSD")
    print(f"   {'ctx':>7} {'KV GB':>6} {'slots':>6} {'hit':>5} {'KVinVRAM':>9} "
          f"{'ms/tok':>7} {'tok/s':>6} {'B=4 agg':>8}")
    print(f"   (* = under 1 GB of expert arena left after dense + KV + 1 GB of scratch)")
    for ctx in CONTEXTS:
        for kv_in_vram in (False, True):
            dense, kv, kv_res, eg, slots = plan(m, m["w_gb_used"], ctx, kv_in_vram)
            if kv_in_vram and eg <= 0:
                print(f"   {ctx:>7} {kv:6.2f} {'-':>6} {'-':>5} {'does not fit':>9}")
                continue
            h = hit_rate(slots, m["pairs"])
            t = step_ms(m, dense, h, kv_res, kv)
            t4 = step_ms(m, dense, h, kv_res, kv, overhead_ms=m["overhead_ms"] * 1.2, batch=4)
            # an arena under 1 GB still runs, but it is where "context or experts" starts to bite
            note = "*" if kv_in_vram and eg < 1.0 else " "
            print(f"   {ctx:>7} {kv:6.2f} {slots:6d} {h:5.2f} {str(kv_in_vram):>9} "
                  f"{t:7.2f} {1000 / t:6.1f} {4 * 1000 / t4:8.1f}{note}")
    print()


def main():
    contexts = CONTEXTS
    if len(sys.argv) > 1:                    # --ctx 64k|128k|256k[, ...]
        want = sys.argv[2] if sys.argv[1] == "--ctx" and len(sys.argv) > 2 else sys.argv[1]
        by_name = {v: k for k, v in CTX_NAMES.items()}
        contexts = []
        for tok in want.split(","):
            tok = tok.strip()
            if tok in by_name:
                contexts.append(by_name[tok])
            elif tok.isdigit():
                contexts.append(int(tok))
            else:
                sys.exit(f"ctx: {tok} is not 64k, 128k or 256k")
        globals()["CONTEXTS"] = contexts
    print(f"hardware: {HW['vram_gb']:.0f} GB VRAM @ {HW['vram_bw']:.0f} GB/s | "
          f"{HW['ram_gb']:.0f} GB RAM @ {HW['ram_bw']:.0f} GB/s | "
          f"SSD {HW['ssd_bw']} GB/s | PCIe {HW['pcie_bw']} GB/s\n")
    for name, m in MODELS.items():
        for w in m["packs"]:
            m["w_gb_used"] = w
            m["dense"] = w * m["dense_frac"]
            m["routed"] = w * (1 - m["dense_frac"]) * m["routed_frac"]
            report(f"{name}" + (f" | {w:.1f} GB" if len(m["packs"]) > 1 else ""), m)
        if m["anchor"]:
            ctx, budget, measured = m["anchor"]
            t = step_ms(m, m["dense"], hit_rate(int(budget / m.get("slot_gb", SLOT_GB)), m["pairs"]),
                        min(kv_gb(m, ctx), 1.5),
                        kv_gb(m, ctx))
            print(f"   anchor check: {1000 / t:.1f} tok/s modelled vs {measured} measured at 65K\n")


if __name__ == "__main__":
    main()
