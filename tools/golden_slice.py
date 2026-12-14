#!/usr/bin/env python3
"""Keep one token out of a golden tensor (R71).

    python3 tools/golden_slice.py in.golden out.golden NAME:TOKEN[,NAME:TOKEN...]

A dump is per *tensor*, so a context-length prompt gives every tensor all of its positions -- and at
3921 tokens a score matrix is 60 MB of text for the one column a rung actually needs (the last token's,
because a selection is only interesting where the context is longest).  This keeps one token's slice of
the named tensors and copies everything else through untouched.

ggml's memory order is token-major for the shapes here ({per, ..., n_tokens, 1}), so the token axis is
the last dim that is not 1, the slice is `v[t*per:(t+1)*per]`, and the shape keeps the other dims with the
token axis set to 1.  Floats and ints
are both written the way `golden_extract.py` writes them, so the result loads unchanged.
"""
import sys


def main(src, dst, specs):
    keep = {}
    for s in specs.split(","):
        name, _, tok = s.rpartition(":")
        keep[name] = int(tok)
    out = 0
    with open(src) as f, open(dst, "w") as o:
        o.write("# sliced by tools/golden_slice.py: " + " ".join(specs.split(",")) + "\n")
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            name, shape = parts[0], [int(x) for x in parts[1].split(",")]
            vals = parts[2:]
            if name in keep:
                t = keep[name]
                # the token axis is the last dim that is not 1: ggml shapes carry trailing ones
                # ({128, 4, 3921, 1}), so `shape[-1]` is not it
                ax = len(shape) - 1
                while ax > 0 and shape[ax] == 1:
                    ax -= 1
                per = 1
                for i, d in enumerate(shape):
                    if i != ax:
                        per *= d
                if len(vals) != per * shape[ax]:
                    sys.exit("%s: %d values for shape %s" % (name, len(vals), shape))
                vals = vals[t * per:(t + 1) * per]
                shape[ax] = 1
                o.write("%s %s %s\n" % (name, ",".join(str(x) for x in shape), " ".join(vals)))
            else:
                o.write(line)
                out += 1
    print("  sliced %d tensor(s), copied %d unchanged" % (len(keep), out))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
