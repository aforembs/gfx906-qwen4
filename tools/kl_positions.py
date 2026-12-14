#!/usr/bin/env python3
"""Per-position KL between two `--dump-logits` dumps from `bench/r27_runner.hip`.

The gate is measured on one column -- llama.cpp's `result_output` dump is `[vocab,1,1,1]`, the last
position of the prompt -- and one position of a 40-block chain is dominated by whichever single router
pick happened to sit near its 8th-vs-9th tie (MEASUREMENTS R80/R81/R83).  This compares two arms of the
engine *position by position* on the same forced token sequence, which is the cheapest way to see whether
a difference is one event or a distribution:

    ./build/r27_runner MODEL NGRAM --ids 1,2,3,... --tokens 1 --dump-logits /tmp/a.bin [flags]
    ./build/r27_runner MODEL NGRAM --ids 1,2,3,... --tokens 1 --dump-logits /tmp/b.bin --device-ffn
    python3 tools/kl_positions.py /tmp/a.bin /tmp/b.bin

`--dump-logits` writes 248320 float32 per position, in step order; the `.txt` sidecar beside it has
`<step> <token>` per line.  KL is computed on the softmax in float64 (nats), and the table also reports
each position's argmax and whether the ordered top-5 agreed -- the two things a sampler actually sees.
"""
import sys

import numpy as np

VOCAB = 248320


def load(path):
    a = np.fromfile(path, dtype=np.float32)
    if a.size % VOCAB:
        sys.exit(f"{path}: {a.size} floats is not a multiple of {VOCAB}")
    return a.reshape(-1, VOCAB)


def kl(p, q):
    lp = p - p.max()
    lq = q - q.max()
    sp = np.exp(lp)
    sp /= sp.sum()
    sq = np.exp(lq)
    sq /= sq.sum()
    return float(np.sum(sp * (np.log(sp + 1e-300) - np.log(sq + 1e-300))))


def main(pa, pb):
    a, b = load(pa), load(pb)
    if a.shape[0] != b.shape[0]:
        sys.exit(f"positions differ: {a.shape[0]} vs {b.shape[0]}")
    print(f"{'pos':>4} {'KL(a||b)':>11} {'KL(b||a)':>11} {'max|d|':>9} {'argmax a/b':>12}  top5")
    ka, kb = [], []
    same_argmax = same_top5 = 0
    for i in range(a.shape[0]):
        k1, k2 = kl(a[i], b[i]), kl(b[i], a[i])
        ka.append(k1)
        kb.append(k2)
        am_a, am_b = int(a[i].argmax()), int(b[i].argmax())
        t5 = np.argsort(-a[i])[:5].tolist() == np.argsort(-b[i])[:5].tolist()
        same_argmax += am_a == am_b
        same_top5 += bool(t5)
        print(f"{i:4d} {k1:11.3e} {k2:11.3e} {float(np.abs(a[i] - b[i]).max()):9.3e} "
              f"{am_a:6d}/{am_b:<6d}  {'same' if t5 else 'diff'}")
    ka, kb = np.array(ka), np.array(kb)
    n = len(ka)
    print(f"\nKL(a||b) over {n} positions: min {ka.min():.3e}  median {np.median(ka):.3e}  "
          f"max {ka.max():.3e}")
    print(f"KL(b||a): min {kb.min():.3e}  median {np.median(kb):.3e}  max {kb.max():.3e}")
    print(f"above 1e-3: {(ka > 1e-3).sum()}; above 1e-2: {(ka > 1e-2).sum()}; "
          f"exactly zero: {(ka == 0).sum()}")
    print(f"argmax agrees at {same_argmax}/{n}, ordered top-5 at {same_top5}/{n}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
