#!/usr/bin/env python3
"""Which 8-bit KV cell, priced against the reference's own dump (R75).

At block 3 of Qwen4-35B-A3B a cell is `2 kv heads x 256 dim`, K and V each: 1088 B in Q8 (34 B per
32 values) or 2048 B in f16 (2048 total vs 1088).  This engine writes Q8 *without* a rotation, and
`MEASUREMENTS.md` R62/R65 attributed the ~1e-2 gap against the dump to "the reference's rotated q8
cache".  Both halves of that are wrong:

* the dumps were made without `-ctk/-ctv`, and llama.cpp's default is **f16** (`llama-context.cpp`,
  context params), so the reference has no rotation at all -- `attn_rot_k` is only enabled when the
  cache is quantised -- and its cell is 16-bit;
* `attn_pregate-3` at token 0 has one cell, so the softmax is 1 and the value is the cache's V.  That
  value sits 2.6e-04 from `f16(Vcur-3)` and 6.6e-03 from `q8_0(Vcur-3)`: the reference is f16.

So the ~1e-2 is *our* cache's error, and the question is which cell to spend bytes on.  This script
computes `attn_pregate-3` on the host from the dump's own Qcur/Kcur/Vcur under a grid of cells and
prints the error and the bytes each side costs at 256K context (262144 cells x 10 layers).

    python3 tools/kv_cell_probe.py [--golden build/golden_qwen4_layer3.txt]

The rotation is the 64-value orthonormal Walsh-Hadamard at `src/llama-kv-cache.cpp:23`
(`ggml_gen_hadamard`), applied as `rot @ x`; it is its own inverse, so K and q are rotated before the
quantised write and the attention output is rotated back for V.
"""
import argparse

import numpy as np

K = 256          # head dim
NH = 16          # q heads
NKV = 2
NCTX = 262144    # the 256K cell count, for the bytes column
NLAYER = 10      # full-attention layers in Qwen4-35B-A3B


def load(path):
    g = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split()
            g[p[0]] = ([int(v) for v in p[1].split(",")],
                       np.fromiter((float(t) for t in p[2:]), dtype=np.float32))
    return g


def hadamard(n):
    """ggml_gen_hadamard: orthonormal Walsh-Hadamard, res^2 == I."""
    h = np.zeros((n, n), dtype=np.float32)
    h[0, 0] = 1.0 / np.sqrt(n)
    s = 1
    while s < n:
        for i in range(s):
            for j in range(s):
                v = h[i, j]
                h[i + s, j] = v
                h[i, j + s] = v
                h[i + s, j + s] = -v
        s *= 2
    return h


H64 = hadamard(64)
H256 = hadamard(256)


def rot(x, n):
    h = H64 if n == 64 else H256
    return np.concatenate([h @ x[i:i + n] for i in range(0, x.size, n)])


def q8_0(x, bs=32):
    """ggml's quantize_row_q8_0: one fp16 scale per 32 values, scale = amax/127, then round."""
    n = x.size // bs
    b = x[:n * bs].reshape(n, bs)
    amax = np.abs(b).max(axis=1)
    d = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float16)
    q = np.clip(np.rint(b / d.astype(np.float32)[:, None]), -127, 127)
    return (q * d.astype(np.float32)[:, None]).reshape(-1)


def f16(x):
    return x.astype(np.float16).astype(np.float32)


def q8(x, bs=32):
    return q8_0(x, bs)


# A cell kind = (transform as the kernel sees it, bytes per side per cell, what it is).  bytes are
# 2 kv heads x 256 values.  K is rotated by folding the rotation into an effective key -- q is rotated
# in fp32 and the stored key is q8(rot(k)), so what multiplies q is rot(q8(rot(k))).  V is stored
# rotated and the attention output is rotated back, so its transform is the store alone and `inv`
# says to un-rotate the sum.
KCELLS = {
    "exact":   (lambda x: x,                        4096, 0,   "no quantiser at all (the 1.6e-03 floor)"),
    "f16":     (f16,                                2048, 0,   "what llama.cpp's default dump holds"),
    "q8":      (q8,                                  544, 0,   "what k_kv_write does today"),
    "q8+H64":  (lambda x: rot(q8(rot(x, 64)), 64),   544, 0,   "same bytes, one 64-value rotation"),
    "q8+H256": (lambda x: rot(q8(rot(x, 256)), 256), 544, 0,   "the reference's own n_rot_k, on K"),
    "q8/16sc": (lambda x: q8(x, bs=16),             1088, 0,   "per-16 block scales, no rotation"),
}
VCELLS = {
    "exact":   (lambda x: x,                        4096, 0,   "no quantiser at all"),
    "f16":     (f16,                                2048, 0,   "what llama.cpp's default dump holds"),
    "q8":      (q8,                                  544, 0,   "what k_kv_write does today"),
    "q8+H64":  (lambda x: q8(rot(x, 64)),            544, 64,  "rotate 64-blocks, quantise, undo after"),
    "q8+H256": (lambda x: q8(rot(x, 256)),           544, 256, "as above with the whole head"),
    "q8/16sc": (lambda x: q8(x, bs=16),             1088, 0,   "per-16 block scales"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="build/golden_qwen4_layer3.txt")
    a = ap.parse_args()
    g = load(a.golden)

    qc = g["Qcur-3"][1].reshape(-1, NH, K)
    kc = g["Kcur-3#2"][1].reshape(-1, NKV, K)       # post norm, post rope
    vc = g["Vcur-3"][1].reshape(-1, NKV, K)
    want = g["attn_pregate-3"][1].reshape(-1, NH, K)
    scale = 1.0 / np.sqrt(float(K))

    print(f"{'K cell':8s} {'V cell':8s} {'bytes/cell':>10s} {'at 256K':>9s} {'eps':>9s} {'|d| max':>9s}")
    print(f"  eps = |ours - dump| / max(|want|, 1) over 16 heads x 10 tokens, the harness's own")
    print(f"  normalisation; 'at 256K' is {NLAYER} layers x {NCTX} cells of that cell")
    for kn, (kf, kb, _, _) in KCELLS.items():
        for vn, (vf, vb, vinv, _) in VCELLS.items():
            worst = eps = 0.0
            for t in range(10):
                for h in range(NH):
                    kvh = h * NKV // NH
                    ks = np.stack([kf(kc[c, kvh]) for c in range(t + 1)])
                    vs = np.stack([vf(vc[c, kvh]) for c in range(t + 1)])
                    p = qc[t, h] @ ks.T * scale
                    p = np.exp(p - p.max())
                    p /= p.sum()
                    y = p @ vs
                    if vinv:
                        y = rot(y, vinv)
                    d = np.abs(y - want[t, h])
                    worst = max(worst, float(d.max()))
                    eps = max(eps, float(d.max()) / max(float(np.abs(want[t, h]).max()), 1.0))
            gb = NLAYER * NCTX * (kb + vb) / 2**30
            print(f"{kn:8s} {vn:8s} {kb + vb:10d} {gb:8.2f}G {eps:9.2e} {worst:9.2e}")
    print("\n  K cell meanings:")
    for k, (_, b, _, why) in KCELLS.items():
        print(f"    {k:8s} {b:5d} B/side  {why}")


main()
