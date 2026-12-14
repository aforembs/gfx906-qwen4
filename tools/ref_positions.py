#!/usr/bin/env python3
"""Reference logits at *every* position of a prompt, from llama.cpp.

`llama-eval-callback` evaluates one graph and dumps one column (`result_output {vocab,1,1,1}` -- the last
token), so a per-position golden needs one run per position.  Token prefixes of a text *are* token
prefixes as long as no BPE merge crosses the cut, which is checked here rather than assumed: the pieces
come from the tokenizer's own output, each prefix is re-tokenized, and a prefix whose ids are not the first
k ids of the whole text aborts the run (a `-p` prefix would otherwise silently be a different sequence).
Eleven seconds a position on this box, most of it model load.

    python3 tools/ref_positions.py 'The quick brown fox jumps over the lazy dog.' --keep 10 \
        --model ~/Sw/models/Qwen4-ISTA/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
        --out /tmp/ref.bin

writes `<out>` (keep x 248320 float32, position order) and `<out>.txt` (`<pos> <token>` per line), which is
the same layout `--dump-logits` writes, so `tools/kl_positions.py <out> /tmp/arm.bin` is the gate.

The model must be loadable by llama.cpp: the first shard names its sibling, and the PLE/ngram GGUF *is*
that sibling (`split.no = 1`), so a symlink is required (R90):

    ln -sfn ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf <dir>/...-00002-of-00002.gguf
"""
import argparse
import ast
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

VOCAB = 248320
TOKL = re.compile(r"^\s*(\d+) -> ('.*')\s*$")
EXTRACT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_extract.py")


def tool(name, default):
    return os.environ.get(name.upper(), default)


def tokenize(model, text, tok_bin):
    """the ids and the piece text of each token, from llama-tokenize's own output"""
    out = subprocess.run([tok_bin, "-m", model, "-p", text], capture_output=True, text=True)
    ids, pieces = [], []
    for line in out.stdout.splitlines():
        m = TOKL.match(line)
        if not m:
            continue
        ids.append(int(m.group(1)))
        pieces.append(ast.literal_eval(m.group(2)))
    if not ids:
        sys.exit(f"llama-tokenize gave no tokens for {text!r}:\n{out.stderr[-500:]}")
    return ids, pieces


def dump_one(model, text, dump_bin, workdir):
    log = os.path.join(workdir, "dump.log")
    env = dict(os.environ, LLAMA_DEBUG_N=str(VOCAB + 16), LLAMA_DEBUG_PREC="1",
               LLAMA_DEBUG_FILTER="result_output")
    with open(log, "w") as f:
        rc = subprocess.run([dump_bin, "-m", model, "-p", text, "-n", "1", "-ngl", "0"],
                            stdout=f, stderr=subprocess.DEVNULL, env=env).returncode
    if rc:
        sys.exit(f"llama-eval-callback failed on {text!r} (rc {rc})")
    got = subprocess.run([sys.executable, EXTRACT, log, "result_output"],
                         capture_output=True, text=True)
    line = (got.stdout.strip().splitlines() or [""])[-1]
    if not line.startswith("result_output"):
        sys.exit(f"no result_output in {log}: {got.stderr[-500:]}")
    head, shape, *vals = line.split(" ")
    if shape != f"{VOCAB},1,1,1":
        sys.exit(f"{log}: result_output is {shape}, expected {VOCAB},1,1,1")
    v = np.array([float(x) for x in vals if x], dtype=np.float32)
    if v.size != VOCAB:
        sys.exit(f"{log}: {v.size} values, expected {VOCAB}")
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--keep", type=int, default=0, help="positions to dump (default: the whole text)")
    ap.add_argument("--model", default=os.path.expanduser(
        "~/Sw/models/Qwen4-ISTA/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin-dir", default=os.path.expanduser("~/Sw/llama.cpp/build/bin"))
    a = ap.parse_args()

    tok_bin = os.path.join(a.bin_dir, "llama-tokenize")
    dump_bin = os.path.join(a.bin_dir, "llama-eval-callback")
    ids, pieces = tokenize(a.model, a.text, tok_bin)
    keep = min(a.keep or len(ids), len(ids))
    print(f"{len(ids)} token(s) in the text, dumping {keep} position(s)")

    rows = []
    with tempfile.TemporaryDirectory() as wd:
        for k in range(1, keep + 1):
            prefix = "".join(pieces[:k])
            pid, _ = tokenize(a.model, prefix, tok_bin)
            if pid != ids[:k]:
                sys.exit(f"prefix {k} tokenizes to {pid}, not {ids[:k]} -- the cut crossed a merge; "
                         f"choose another text or a smaller --keep")
            rows.append(dump_one(a.model, prefix, dump_bin, wd))
            print(f"  position {k - 1}/{keep - 1}: {ids[k - 1]} ({pieces[k - 1]!r}), "
                  f"argmax {int(rows[-1].argmax())}", flush=True)

    a_out = np.stack(rows)
    a_out.tofile(a.out)
    with open(a.out + ".txt", "w") as f:
        for i, t in enumerate(ids[:keep]):
            f.write(f"{i} {t}\n")
    print(f"wrote {a.out}: {a_out.shape[0]} positions x {a_out.shape[1]} logits; ids in {a.out}.txt")


if __name__ == "__main__":
    main()
