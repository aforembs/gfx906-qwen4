#!/usr/bin/env python3
"""Repeat r3_focus runs and report the best block cap per variant.

One r3_focus number is not a measurement: this card's boost clock moves the same
launch by 10-25% between runs (MEASUREMENTS.md R5 said v3 was repeatable to 1 us,
which held for one session, not across sessions).  So: R repeats per (shape,
variant, block cap), keep the minimum per block cap, then the minimum over block
caps, and print the ratio between two variants of the same shape.

    python3 tools/sweep.py 1280 2560 8 2 10
    python3 tools/sweep.py --rows 6144 --blocks 90,120,180 6144 2560 8 2 10
"""
import argparse
import re
import subprocess
import sys

MS = re.compile(r"([0-9.]+) ms/call")


def run(binary, rows, k, batch, iters, blocks, variant, rows_v=None):
    cmd = [binary, str(rows), str(k), str(batch), str(iters), str(blocks), "0", str(variant)]
    if rows_v:
        cmd.append(str(rows_v))
    out = subprocess.run(cmd, capture_output=True, text=True)
    if "WRONG" in out.stdout or MS.search(out.stdout) is None:
        return None, out.stdout.strip().splitlines()[:2]
    return float(MS.search(out.stdout).group(1)) * 1e3, None      # us/call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", type=int)
    ap.add_argument("k", type=int)
    ap.add_argument("batch", type=int)
    ap.add_argument("variants", type=int, nargs="+", help="r3_focus variants, e.g. 2 10")
    ap.add_argument("--blocks", default="60,90,120,180,240,360")
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--rows-variant", type=int, default=None, help="v6/v3 ROWS split (2/4/8)")
    ap.add_argument("--binary", default="./build/r3_focus")
    a = ap.parse_args()

    caps = [int(b) for b in a.blocks.split(",")]
    best = {}
    for v in a.variants:
        per_cap = []
        for cap in caps:
            vals = []
            for _ in range(a.reps):
                us, err = run(a.binary, a.rows, a.k, a.batch, a.iters, cap, v, a.rows_variant)
                if err:
                    print(f"  variant {v} cap {cap}: FAILED\n    " + "\n    ".join(err))
                    break
                vals.append(us)
            else:
                per_cap.append((min(vals), cap, sorted(vals)[len(vals) // 2]))
        if per_cap:
            b = min(per_cap)
            best[v] = b
            print(f"  variant {v:2d}  rows {a.rows} K {a.k} b{a.batch}: "
                  f"best {b[0]:7.2f} us @ {b[1]} blocks   "
                  f"(per cap: " + " ".join(f"{cap}={t:.1f}" for t, cap, _ in per_cap) + ")")
    if len(best) == 2:
        (v0, b0), (v1, b1) = list(best.items())
        print(f"  -> v{v1} is {b0[0] / b1[0]:.3f}x of v{v0} "
              f"({b0[0]:.1f} -> {b1[0]:.1f} us/call)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
