#!/usr/bin/env python3
"""Join the runner's dense-shape log with rocprofv3's per-launch durations.

`GFX906_QWEN4_GEMV_LOG=<file>` makes `r27_runner` write one "rows nblk" line per
`gemv_b`/`gemv_multi` call, in launch order.  `rocprofv3 --kernel-trace -f csv`
records every dispatch's start/end, also in issue order on one stream, but with
the other kernels (packs, norms, unions) interleaved.  Taking the profile's
`gemv_q8s*` rows in time order and zipping them with the log lines gives the
per-shape cost that a per-template aggregate hides -- which is the number that
decides whether a shape is worth a new decomposition.

  GFX906_QWEN4_GEMV_LOG=/tmp/shapes.txt ./build/r27_runner ... --prefill-chunk 16
  rocprofv3 --kernel-trace -f csv -o /tmp/pf -- ./build/r27_runner ... (same args)
  python3 tools/gemv_join.py /tmp/shapes.txt /tmp/pf_kernel_trace.csv [tokens]

The third argument is the prompt-token count, for a per-token column.
"""

import csv
import sys
from collections import defaultdict


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    shapes = [tuple(int(x) for x in line.split())
              for line in open(argv[1]) if line.strip()]
    tokens = int(argv[3]) if len(argv) > 3 else 0

    rows = [r for r in csv.DictReader(open(argv[2]))
            if r["Kind"] == "KERNEL_DISPATCH" and "gemv_q8s" in r["Kernel_Name"]]
    rows.sort(key=lambda r: int(r["Start_Timestamp"]) if r["Start_Timestamp"].isdigit()
              else float(r["Start_Timestamp"]))

    if len(rows) != len(shapes):
        print(f"warning: {len(rows)} gemv launches, {len(shapes)} log lines; "
              f"joining the first {min(len(rows), len(shapes))}")

    per = defaultdict(lambda: [0, 0.0])
    total = 0.0
    for r, sh in zip(rows, shapes):
        m, nblk, batch = sh
        us = (float(r["End_Timestamp"]) - float(r["Start_Timestamp"])) / 1000.0
        per[(m, nblk, batch)][0] += 1
        per[(m, nblk, batch)][1] += us
        total += us

    print(f"{len(shapes)} dense launches, {total / 1000:.2f} ms of GPU"
          + (f", {total / 1000 / tokens:.3f} ms a prompt token" if tokens else ""))
    print(f"{'M':>7} {'nblk':>5} {'K':>6} {'depth':>5} {'launches':>9} {'ms':>8} {'us/launch':>10} "
          f"{'GB/s':>7}" + (f" {'us/token':>9}" if tokens else ""))
    for (m, nblk, batch), (c, us) in sorted(per.items(), key=lambda kv: -kv[1][1])[:26]:
        mb = m * nblk * 32 * 1.0625 / 1e6           # Q8 SoA bytes of one weight read
        gbs = mb / (us / c) * 1000 if us else 0
        line = (f"{m:7d} {nblk:5d} {nblk * 32:6d} {batch:5d} {c:9d} {us / 1000:8.2f} "
                f"{us / c:10.1f} {gbs:7.0f}")
        if tokens:
            line += f" {us / tokens:9.3f}"
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
