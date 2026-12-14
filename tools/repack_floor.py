#!/usr/bin/env python3
"""What a "vs the dump" check can and cannot measure on the GSQ-RCO file (R74).

The harness compares its own GEMV output against llama.cpp's dumped tensor.  That comparison has a
floor, and on this file the floor is ~1e-2 -- not because of the kernel, but because the two sides
quantise the *activation* differently:

    dump   : w_file[k]      * x_q8K[k]      llama.cpp, for a non-Q8_0 weight type (vec_dot_*_q8_K,
                                            one scale per 256 values)
    engine : w_repacked[k]  * x_q8_0[k]     this engine (one fp16 scale per 32 values)

Both are quantisation noise draws around the exact dot, so the gap cannot be closed by a better
kernel; on the previous reference file it did not exist because every dense tensor there was Q8_0,
and llama.cpp uses Q8_0 activations of the same 32-value blocks for Q8_0 weights.

This script reproduces the floor on the file's own rows and the harness's own activations, and
splits it into its two halves so nobody has to guess which side is responsible:

    python3 tools/repack_floor.py [--model FILE] [--golden-dir DIR]

`floor` is |ours - dump| / max(|want|, 1) -- the same normalisation `check()` prints as "over eps"
-- so a row here can be read straight against a rung's tolerance.  `ideal` is the exact fp32 dot
with the file's weights: if `ideal` sits at the same distance from the dump as `ours` does, the
gap is the dump's activation quantisation and no weight-side change can remove it.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.expanduser("~/Sw/llama.cpp/gguf-py"))
from gguf import GGUFReader              # noqa: E402
from gguf.quants import dequantize      # noqa: E402

HOME = os.path.expanduser("~")
DEFAULT_MODEL = f"{HOME}/Sw/models/Qwen4-ISTA/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"

# weight, golden file, activation node, dump node (None = no dump for this layer), tokens, why.
# The activation is the one the harness feeds that weight; for a tensor from a layer the harness
# has no dump for, blk.0's activation of the same width stands in (marked "proxy").
CASES = [
    ("blk.0.ssm_out.weight", "golden_qwen4_layer0x10.txt", "final_output-0", "linear_attn_out-0", 10,
     "[9],[24] linear_attn_out"),
    ("blk.0.attn_qkv_gate.weight", "golden_qwen4_layer0x10.txt", "hc_mixed-0",
     "linear_attn_qkvz-0", 10, "[3],[24] qkvz"),
    ("blk.0.ffn_gate_inp.weight", "golden_qwen4_layer0.txt", "hc_mixed-0#2", "ffn_moe_logits-0", 1,
     "[14] router"),
    ("blk.0.ssm_beta_alpha.weight", "golden_qwen4_layer0.txt", "hc_mixed-0", "beta_alpha-0", 1,
     "[4] beta_alpha"),
    ("blk.8.attn_qkv_gate.weight", "golden_qwen4_layer0x10.txt", "hc_mixed-0", None, 1,
     "Q5_K, no blk.8 dump (proxy)"),
    ("blk.1.attn_qkv_gate.weight", "golden_qwen4_layer0x10.txt", "hc_mixed-0", None, 1,
     "IQ4_XS, no blk.1 dump (proxy)"),
]


def q8_0_pack(x, bs=32):
    """The engine's pack: one fp16 scale per 32 values, scale = max|x|/127."""
    n = x.size // bs
    b = x[:n * bs].reshape(n, bs)
    amax = np.abs(b).max(axis=1)
    d = np.where(amax > 0, amax / 127.0, 1.0)
    q = np.clip(np.rint(b / d[:, None]), -127, 127)
    return (q * d[:, None]).reshape(-1)


def q8_K_pack(x, bs=256):
    """ggml's quantize_row_q8_K: one scale per 256 values, iscale = -128/max, d = 1/iscale."""
    n = x.size // bs
    b = x[:n * bs].reshape(n, bs)
    amax = np.abs(b).max(axis=1)
    iscale = np.where(amax > 0, -128.0 / np.where(amax > 0, amax, 1.0), 0.0)
    d = np.where(iscale != 0, 1.0 / np.where(iscale != 0, iscale, 1.0), 0.0)
    q = np.clip(np.rint(b * iscale[:, None]), -127, 127)
    return (q * d[:, None]).reshape(-1)


def load_golden(path):
    """name -> (shape, values) in ggml order (ne[0] fastest), as tools/golden_extract.py writes."""
    g = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split()
            g[p[0]] = ([int(v) for v in p[1].split(",")],
                       np.fromiter((float(t) for t in p[2:]), dtype=np.float32))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--golden-dir", default="build")
    a = ap.parse_args()

    golds = {}
    reader = GGUFReader(a.model, "r")
    tensors = {t.name: t for t in reader.tensors}

    print(f"{'weight':28s} {'type':7s} {'act':14s} {'rows':>5s} "
          f"{'floor':>9s} {'w-half':>9s} {'a-half':>9s} {'ideal':>9s}  what it explains")
    print("  floor = |ours - dump| / max(|want|,1): read it against the rung's tolerance.  w-half is")
    print("  our dequantise-then-requantise to Q8; a-half is Q8_0/32 vs the dump's Q8_K/256.")
    for name, gfile, aname, dname, ntok, why in CASES:
        if gfile not in golds:
            golds[gfile] = load_golden(os.path.join(a.golden_dir, gfile))
        gold = golds[gfile]
        t = tensors[name]
        K = int(t.shape[0])
        rows_total = int(np.prod(t.shape)) // K
        w = dequantize(t.data, t.tensor_type).astype(np.float32).reshape(rows_total, K)
        ashape, av = gold[aname]
        vshape, want = gold[dname] if dname else gold[aname]
        wq8 = np.stack([q8_0_pack(r) for r in w])
        worst = {"floor": 0.0, "w": 0.0, "a": 0.0, "ideal": 0.0}
        scale = 1.0
        for tok in range(min(ntok, ashape[1] if len(ashape) > 1 else 1)):
            x = av[tok * K:(tok + 1) * K]
            x8, x8k = q8_0_pack(x), q8_K_pack(x)
            ours, wonly, aonly, ideal = wq8 @ x8, wq8 @ x8k, w @ x8, w @ x
            if dname:
                ref = want if not dname.endswith(("-0",)) else want
                # the dump's own vector for this token: ne[0] fastest, one row per token
                row = 2048 if len(vshape) == 1 else vshape[0]
                ref = want[tok * row:(tok + 1) * row]
                if ref.size != ours.size:
                    ref = want[:ours.size] if ntok == 1 else ref
                scale = max(float(np.abs(ref).max()), 1.0)
                worst["floor"] = max(worst["floor"], float(np.abs(ours - ref).max()) / scale)
                worst["w"] = max(worst["w"], float(np.abs(wonly - ref).max()) / scale)
                worst["a"] = max(worst["a"], float(np.abs(aonly - ref).max()) / scale)
                worst["ideal"] = max(worst["ideal"], float(np.abs(ideal - ref).max()) / scale)
            else:
                pass
        rows = f"{rows_total}x{K}"
        if dname:
            print(f"{name:28s} {t.tensor_type.name:7s} {aname:14s} {rows:>11s} "
                  f"{worst['floor']:9.2e} {worst['w']:9.2e} {worst['a']:9.2e} {worst['ideal']:9.2e}"
                  f"  {why}")
        else:
            print(f"{name:28s} {t.tensor_type.name:7s} {aname:14s} {rows:>11s} "
                  f"{'--':>9s} {'--':>9s} {'--':>9s} {'--':>9s}  {why}")


main()
