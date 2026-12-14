#!/usr/bin/env python3
"""Diff our tokenizer against llama.cpp's, prompt by prompt (R36).

    python3 tools/tok_diff.py [-m MODEL.gguf] [-c tools/tok_corpus.txt] [-v]

The corpus file is a list of prompts separated by lines that are exactly `-----`.  Empty prompts and
`#` comment lines are skipped, so the file can carry notes about what each case is testing.  Both
tokenizers are run with `--ids --no-bos` and their id lists compared exactly; a prompt that differs
is reported with the first diverging id, the pieces either side, and the text each side turned into.

This is the gate for the tokenizer: "it works" means every prompt in the corpus matches, and the
count is the number that goes in MEASUREMENTS.md.
"""
import argparse
import os
import shlex
import subprocess
import sys

CORPUS_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tok_corpus.txt")
MODEL_DEFAULT = os.path.expanduser(
    "~/Sw/Strata-data/models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
REF_DEFAULT = os.path.expanduser("~/Sw/llama.cpp/build/bin/llama-tokenize")
OURS_DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "build", "gfx906-qwen4-tokenize")


# The corpus writes controls as escapes so it stays readable and one-prompt-per-block: \n, \t, \r
# and \\ are decoded here and the *real* bytes go to both tokenizers (with --no-escape on the
# reference, so llama-tokenize does not decode them twice).
def unescape(text):
    out = []
    i = 0
    while i < len(text):
        c = text[i]
        if c == "\\" and i + 1 < len(text):
            n = text[i + 1]
            if n == "n":
                out.append("\n"); i += 2; continue
            if n == "t":
                out.append("\t"); i += 2; continue
            if n == "r":
                out.append("\r"); i += 2; continue
            if n == "\\":
                out.append("\\"); i += 2; continue
        out.append(c)
        i += 1
    return "".join(out)


def load(path):
    cases = []
    cur = []
    with open(path, encoding="utf-8") as f:
        for line in f.read().split("\n"):
            if line.rstrip() == "-----":
                cases.append("\n".join(cur))
                cur = []
            else:
                cur.append(line)
    if cur:
        cases.append("\n".join(cur))
    out = []
    for c in cases:
        if not c.strip() or all(not l.strip() or l.lstrip().startswith("#") for l in c.split("\n")):
            continue
        out.append(unescape(c))
    return out


def run(cmd, text):
    p = subprocess.run(cmd + ["-p", text, "--ids", "--no-bos", "--no-escape"], capture_output=True, text=True)
    if p.returncode != 0:
        return None, p.stderr
    line = p.stdout.strip().split("\n")[-1]
    try:
        return [int(x) for x in line.strip("[]").split(",") if x.strip()], p.stderr
    except ValueError:
        return None, p.stdout + p.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", default=MODEL_DEFAULT)
    ap.add_argument("-c", "--corpus", default=CORPUS_DEFAULT)
    ap.add_argument("-r", "--ref", default=REF_DEFAULT)
    ap.add_argument("-o", "--ours", default=OURS_DEFAULT)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    cases = load(args.corpus)
    if not cases:
        print("no prompts in", args.corpus)
        return 2
    print(f"corpus {args.corpus}: {len(cases)} prompts")
    print(f"reference {args.ref}")
    print(f"ours      {args.ours}")

    ok = 0
    bad = []
    for i, text in enumerate(cases):
        a, ea = run([args.ref, "-m", args.model], text)
        b, eb = run([args.ours, "-m", args.model], text)
        if a is None or b is None:
            bad.append((i, text, a, b, ea or eb))
            continue
        if a == b:
            ok += 1
            if args.verbose:
                print(f"  [{i:2d}] ok      {len(a):3d} ids  {text[:50]!r}")
        else:
            bad.append((i, text, a, b, ""))
            k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
            print(f"  [{i:2d}] DIFF    {text[:50]!r}")
            print(f"           at id {k}: ref {a[k:k+4]} len {len(a)} vs ours {b[k:k+4]} len {len(b)}")
    print(f"\n{ok}/{len(cases)} prompts tokenize identically ({100.0 * ok / len(cases):.1f}%)")
    return 0 if ok == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
