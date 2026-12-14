#!/usr/bin/env python3
"""Merge several `r1_dot` (or `r6_layer`) sweeps into one best-per-arm table (R38).

    ./build/r1_dot > /tmp/a.log    (three times, on an idle GPU)
    python3 tools/best_of.py /tmp/a.log /tmp/b.log /tmp/c.log > build/r1_dot.log

Why this exists: a single sweep is not a measurement.  R38 found the single-token GEMV arms
occasionally printing exactly double their steady state (0.056 against 0.025 ms for the same arm,
same binary) and the batch arms swinging 1.4-2x, so a table quoted from one run is a table of the
GPU's mood.  The minimum per arm is what "this is what the kernel can do" means; the spread across
runs is worth keeping, so it is printed too.

The input format is the fixed-width one r1_dot prints:

   <shape, 26 chars><arm, 15+ chars><ms/call><GB/s><TFLOP/s><x f16>

Lines that do not parse are passed through once, in the order the first file had them.
"""
import re
import sys

SHAPE_W = 26
SHAPE_RE = re.compile(r"^\S.*\d+x\d+\s*$")     # a table row's left column is "<name> <M>x<K>"


def parse(path):
    rows = []
    header = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if len(line) > SHAPE_W and not line.lstrip().startswith("#"):
                if not SHAPE_RE.match(line[:SHAPE_W]):
                    header.append(line)
                    continue
                shape = line[:SHAPE_W].strip()
                rest = line[SHAPE_W:]
                # the arm name ends where the first number run begins
                cut = len(rest)
                for i in range(1, len(rest)):
                    if rest[i] in "0123456789" and rest[i - 1] == " ":
                        cut = i
                        break
                arm = rest[:cut].strip()
                nums = rest[cut:].split()
                if shape and arm and len(nums) >= 3:
                    try:
                        rows.append((shape, arm, float(nums[0]), nums))
                        continue
                    except ValueError:
                        pass
            header.append(line)
    return header, rows


def main(paths):
    if not paths:
        print(__doc__)
        return 2
    headers, all_rows = [], []
    for p in paths:
        h, r = parse(p)
        headers.append(h)
        all_rows.append(r)
    best = {}
    order = []
    for run in all_rows:
        for shape, arm, ms, nums in run:
            key = (shape, arm)
            if key not in best:
                best[key] = (ms, nums)
                order.append(key)
            elif ms < best[key][0]:
                best[key] = (ms, nums)

    # pass through the first file's non-table lines, with a note about what was merged
    for line in headers[0]:
        print(line)
    if len(paths) > 1:
        print(f"\n# best of {len(paths)} runs per arm (tools/best_of.py): the minimum ms, since a single")
        print("# sweep is a sample of the boost clock as much as of the kernel (R38)")
    for shape, arm in order:
        ms, nums = best[(shape, arm)]
        spread = [x for run in all_rows for (s, a, x, _) in run if (s, a) == (shape, arm)]
        ratio = (max(spread) / min(spread)) if min(spread) > 0 else 1.0
        print(f"{shape:<{SHAPE_W}}{arm:<20}{'  '.join(nums):>34}   spread {ratio:.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
