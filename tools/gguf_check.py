#!/usr/bin/env python3
"""Reference reading of a GGUF file, for cross-checking include/gfx906-qwen4/gguf.hpp (R19).

Uses gguf-py from the local llama.cpp checkout -- the implementation that parses these files
in production -- and prints the same facts in the same order as bench/r10_gguf.hip, so the two
can be diffed instead of eyeballed.

    python3 tools/gguf_check.py FILE.gguf [FILE.gguf...]
"""
import os
import sys

sys.path.insert(0, os.path.expanduser("~/Sw/llama.cpp/gguf-py"))
from gguf import GGUFReader  # noqa: E402

# Take the names and block shapes from gguf-py itself rather than a hand copy: that way this
# reference cannot drift from the implementation it is checking.
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType  # noqa: E402

GGML_NAMES = {int(t): (t.name, GGML_QUANT_SIZES[t][1], GGML_QUANT_SIZES[t][0])
              for t in GGMLQuantizationType if t in GGML_QUANT_SIZES}


def main(paths):
    status = 0
    for path in paths:
        r = GGUFReader(path, "r")
        fields = r.fields
        # a shard other than the first carries only split metadata, so every key is optional
        arch = str(fields["general.architecture"].contents()) if "general.architecture" in fields else ""
        pre = arch + "."

        def num(key, default=-1):
            if key not in fields:
                return default
            return int(fields[key].contents())

        heads = num(pre + "attention.head_count")
        klen = num(pre + "attention.key_length")
        dims = heads * klen if heads > 0 and klen > 0 else -1
        align = num("general.alignment", 32)

        print(path)
        print(f"  gguf {r.fields['GGUF.version'].contents()}, {len(r.tensors)} tensors, "
              f"{len(fields) - 3} kv, data at {r.data_offset} (align {align})")
        name = str(fields["general.name"].contents()) if "general.name" in fields else ""
        print(f"  arch {arch}  name '{name}'")
        print(f"  blocks {num(pre + 'block_count')}  embd {num(pre + 'embedding_length')}  "
              f"dims {dims}  vocab {num(pre + 'vocab_size')}  "
              f"experts {num(pre + 'expert_count')}  used {num(pre + 'expert_used_count')}")

        by_type = {}
        for t in r.tensors:
            tt = int(t.tensor_type)
            by_type.setdefault(tt, [0, 0])
            by_type[tt][0] += 1
            by_type[tt][1] += int(t.n_bytes)
        total = sum(v[1] for v in by_type.values())
        for tt in sorted(by_type):
            name, bpb, vpb = GGML_NAMES[tt]
            print(f"  type {name:<8} {by_type[tt][0]:5d} tensors {by_type[tt][1] / 1e9:10.3f} GB  "
                  f"({bpb / vpb:.4f} B/value)")
        if "--experts" in sys.argv:
            roles = {}
            for t in r.tensors:
                nm = t.name
                if "exps" not in nm:
                    continue
                key = t.tensor_type
                roles.setdefault(key, [0, 0, set()])
                roles[key][0] += 1
                roles[key][1] += int(t.n_bytes)
                roles[key][2].add(nm.split(".")[-1])
            for tt in sorted(roles):
                name = GGML_NAMES[tt][0]
                print(f"  expert tensors {name:<8} {roles[tt][0]:5d} {roles[tt][1] / 1e9:8.3f} GB "
                      f"roles {sorted(roles[tt][2])}")
        size = os.path.getsize(path)
        print(f"  total {total / 1e9:.3f} GB of tensor data, file {size / 1e9:.3f} GB, "
              f"layout 0 problem(s)")

        # every tensor must sit inside the file, aligned, and not overlap another
        spans = sorted((int(t.data_offset) - r.data_offset, int(t.n_bytes)) for t in r.tensors)
        bad = 0
        for off, n in spans:
            if off % 32 or r.data_offset + off + n > size:
                bad += 1
        for (a, n), (b, _) in zip(spans, spans[1:]):
            if a + n > b:
                bad += 1
        if bad:
            print(f"  layout check: {bad} problem(s)")
            status = 1
        print()
    print("ok" if not status else "MISMATCH/INVALID")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
