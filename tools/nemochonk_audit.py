#!/usr/bin/env python3
"""Audit a NemoChonk GGUF shard set: architecture, layer pattern, tensor checks, byte budget.

Usage:
  tools/nemochonk_audit.py [MODEL_DIR|SHARD...]
  tools/nemochonk_audit.py --mtp mtp-Q8_0.gguf SHARD...
Stdlib only; reads metadata/tensor info only (never the tensor data section).
"""
from __future__ import annotations
import os, re, struct, sys
from collections import Counter, defaultdict

TYPE_NAMES = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 14: "Q6_K", 39: "MXFP4"}
TYPE_BLOCK = {0: (4, 1), 1: (2, 1), 8: (34, 32), 12: (144, 256), 14: (210, 256), 39: (17, 32)}

class Gguf:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF": raise ValueError(f"{path}: not GGUF")
            ver = struct.unpack("<I", f.read(4))[0]
            if ver not in (2, 3): raise ValueError(f"{path}: GGUF version {ver}")
            nt, nkv = struct.unpack("<QQ", f.read(16))
            def rstr():
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", "replace")
            def skip_val(t):
                if t in (0, 1, 7): f.seek(1, 1)
                elif t in (2, 3): f.seek(2, 1)
                elif t in (4, 5, 6): f.seek(4, 1)
                elif t in (10, 11, 12): f.seek(8, 1)
                elif t == 8: rstr()
                elif t == 9:
                    et = struct.unpack("<I", f.read(4))[0]
                    n = struct.unpack("<Q", f.read(8))[0]
                    if et == 8:
                        for _ in range(n): rstr()
                    elif et == 9:
                        for _ in range(n): skip_val(9)
                    else:
                        sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[et]
                        f.seek(n * sz, 1)
                else:
                    raise ValueError(f"bad GGUF value type {t}")
            def rval(t):
                if t in (0, 1, 7, 2, 3, 4, 5, 6, 10, 11, 12):
                    fmt = {0:"<B",1:"<b",7:"<?",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",10:"<Q",11:"<q",12:"<d"}[t]
                    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
                if t == 8: return rstr()
                if t == 9:
                    et = struct.unpack("<I", f.read(4))[0]
                    n = struct.unpack("<Q", f.read(8))[0]
                    if n > 64: skip_val(9) if False else None
                    if n > 64:
                        # we already read et/n; skip payload
                        if et == 8:
                            for _ in range(n): rstr()
                        else:
                            sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[et]
                            f.seek(n * sz, 1)
                        return f"<array:{et}x{n}>"
                    return [rval(et) for _ in range(n)]
                raise ValueError(t)
            self.kv = {}
            for _ in range(nkv):
                k = rstr(); t = struct.unpack("<I", f.read(4))[0]; self.kv[k] = rval(t)
            self.tensors = {}
            for _ in range(nt):
                name = rstr(); nd = struct.unpack("<I", f.read(4))[0]
                dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
                typ, off = struct.unpack("<IQ", f.read(12))
                self.tensors[name] = {"dims": dims, "type": typ, "offset": off}

    def bytes(self, name):
        t = self.tensors[name]; ts, bs = TYPE_BLOCK.get(t["type"], (0, 1))
        n = 1
        for d in t["dims"]: n *= d
        return n // bs * ts

def classify(prefix):
    base = prefix.rsplit(".", 1)[0] if prefix.endswith((".weight", ".bias")) else prefix
    if base.startswith("ssm_"):
        return "gdp"
    if "indexer" in base or base in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_gate"):
        return "attn"
    if "exps" in base or "shexp" in base or base in (
            "ffn_latent_down", "ffn_latent_up", "ffn_routed_norm",
            "ffn_gate_inp", "exp_probs_b", "ffn_pre_exp_norm", "hc_moe_read"):
        return "moe"
    if base in ("ffn_up", "ffn_down"):
        return "ffn_dense"
    if base in ("attn_norm", "ffn_norm"):
        return "norm"
    if base.startswith("hc_"):
        return "hc"
    return "other"

def main(argv):
    mtp_path = None
    args = []
    i = 0
    while i < len(argv):
        if argv[i] == "--mtp":
            mtp_path = argv[i + 1]; i += 2
        else:
            args.append(argv[i]); i += 1
    if not args:
        d = os.path.expanduser("~/Sw/models/NemoChonk")
        args = sorted(os.path.join(d, f) for f in os.listdir(d)
                      if f.startswith("NemoChonk-") and f.endswith(".gguf"))
    if len(args) == 1 and os.path.isdir(args[0]):
        d = args[0]
        args = sorted(os.path.join(d, f) for f in os.listdir(d)
                      if f.startswith("NemoChonk-") and f.endswith(".gguf"))
    if not args: raise SystemExit("no shards found")
    ggufs = [Gguf(p) for p in args]
    arch = ggufs[0].kv.get("general.architecture")
    print(f"architecture: {arch}")
    print(f"shards: {len(ggufs)}")
    all_t = {}
    for g in ggufs:
        sn, sc = g.kv.get("split.no", 0), g.kv.get("split.count", 1)
        print(f"  {os.path.basename(os.path.realpath(g.path))}: tensors={len(g.tensors)} split={sn}/{sc}")
        for n, t in g.tensors.items():
            if n in all_t: raise SystemExit(f"duplicate tensor {n} across shards")
            all_t[n] = t
    expected_total = ggufs[0].kv.get("split.tensors.count")
    if expected_total is not None and expected_total != len(all_t):
        raise SystemExit(f"tensor total {len(all_t)} != split.tensors.count {expected_total}")
    kv = ggufs[0].kv
    nblk = kv["nemochonk.block_count"]; embd = kv["nemochonk.embedding_length"]
    nhead = kv["nemochonk.attention.head_count"]
    hd = kv["nemochonk.attention.key_length"]
    nexp = kv["nemochonk.expert_count"]; nk = kv["nemochonk.expert_used_count"]
    shared = kv["nemochonk.expert_shared_count"]
    latent = kv["nemochonk.moe_latent_size"]
    dk = kv["nemochonk.ssm.state_size"]; hg = kv["nemochonk.ssm.group_count"]
    conv = kv["nemochonk.ssm.conv_kernel"]; inner = kv["nemochonk.ssm.inner_size"]
    hc = kv["nemochonk.hyper_connection.count"]
    print(f"geometry: embd={embd} blocks={nblk} attn_heads={nhead} head_dim={hd} "
          f"experts={nexp} top={nk} shared={shared} latent={latent} "
          f"gdp(groups={hg}, state={dk}, conv={conv}, inner={inner}) hc_streams={hc} vocab={kv['nemochonk.vocab_size']}")
    print(f"tensors: {len(all_t)}; bytes={sum(g.bytes(n) for g in ggufs for n in g.tensors)/1e9:.2f} GB")
    # per-block classification from tensor names
    blocks = defaultdict(dict)
    for name in all_t:
        m = re.match(r"blk\.(\d+)\.(.+)", name)
        if m: blocks[int(m.group(1))][m.group(2)] = name
    kinds = {}
    for b in range(nblk):
        t = blocks[b]
        has_gdp = any(k.startswith("ssm_") for k in t)
        has_attn = "attn_q.weight" in t
        has_moe = "ffn_up_exps.weight" in t
        has_ffn = "ffn_up.weight" in t
        kind = ("G" if has_gdp else "A" if has_attn else "?") + ("E" if has_moe else "D" if has_ffn else "-")
        kinds[b] = kind
    pattern = "".join(kinds[b] for b in range(nblk))
    print(f"layer pattern: {pattern}")
    counts = Counter(kinds.values())
    print("layer kinds:", dict(sorted(counts.items())))
    # inventory by category/type
    bycat = defaultdict(lambda: [0, 0])
    bytype = Counter()
    for name, t in all_t.items():
        if name.startswith("blk."):
            pre = name.split(".", 2)[2]
            cat = classify(pre)
        else:
            cat = "global"
        b = sum(g.bytes(name) for g in ggufs if name in g.tensors)
        bycat[cat][0] += 1; bycat[cat][1] += b
        bytype[t["type"]] += b
    for cat in sorted(bycat):
        n, b = bycat[cat]
        print(f"  {cat:10s} tensors={n:4d} bytes={b/1e9:7.3f} GB")
    print("  by type:", ", ".join(f"{TYPE_NAMES.get(t,t)}={b/1e9:.3f}GB" for t, b in sorted(bytype.items())))
    # shape checks per block
    errs = []
    def want(b, suffix, dims=None, typ=None):
        name = f"blk.{b}.{suffix}"
        if name not in all_t:
            errs.append(f"missing {name}"); return
        t = all_t[name]
        got = list(t["dims"])
        while len(got) > 1 and got[-1] == 1:
            got.pop()
        if dims is not None and got != list(dims):
            errs.append(f"{name}: dims {t['dims']} != {dims}")
        if typ is not None and t["type"] != typ:
            errs.append(f"{name}: type {t['type']} != {typ}")
    gdp_blocks = [b for b in range(nblk) if kinds[b][0] == "G"]
    attn_blocks = [b for b in range(nblk) if kinds[b][0] == "A"]
    moe_blocks = [b for b in range(nblk) if kinds[b][1] == "E"]
    dense_blocks = [b for b in range(nblk) if kinds[b][1] == "D"]
    for b in gdp_blocks:
        want(b, "ssm_conv1d.weight", [conv, hg*(dk + 3*(dk + inner//hg))], 0)
        want(b, "ssm_alpha.weight", [embd, hg], 8)
        want(b, "ssm_beta.weight", [embd, hg*3], 8)
        want(b, "ssm_a.weight", [hg], 0)
        want(b, "ssm_dt.bias", [hg], 0)
        want(b, "ssm_norm.weight", [inner], 0)
        want(b, "attn_q.weight", [embd, dk*hg], 8)
        want(b, "attn_k.weight", [embd, dk*hg*3], 8)
        want(b, "attn_v.weight", [embd, (inner//hg)*hg*3], 8)
        want(b, "attn_output.weight", [inner, embd], 8)
        want(b, "attn_gate.weight", [embd, inner], 8)
    for b in attn_blocks:
        want(b, "attn_q.weight", [embd, nhead*hd], 8)
        want(b, "attn_k.weight", [embd, hd], 8)
        want(b, "attn_v.weight", [embd, hd], 8)
        want(b, "attn_output.weight", [nhead*hd, embd], 8)
        want(b, "indexer.attn_q_b.weight", [embd, kv["nemochonk.attention.indexer.head_count"]*kv["nemochonk.attention.indexer.key_length"]], 8)
        want(b, "indexer.attn_k.weight", [embd, kv["nemochonk.attention.indexer.key_length"]], 8)
        want(b, "indexer.proj.weight", [embd, kv["nemochonk.attention.indexer.head_count"]], 0)
    for b in moe_blocks:
        want(b, "ffn_up_exps.weight", [latent, kv["nemochonk.expert_feed_forward_length"][b], nexp], 39)
        want(b, "ffn_down_exps.weight", [kv["nemochonk.expert_feed_forward_length"][b], latent, nexp], 39)
        want(b, "ffn_up_shexp.weight", [embd, kv["nemochonk.expert_feed_forward_length"][b]], 8)
        want(b, "ffn_down_shexp.weight", [kv["nemochonk.expert_feed_forward_length"][b], embd], 8)
        want(b, "ffn_latent_down.weight", [embd, latent], 8)
        want(b, "ffn_latent_up.weight", [latent, embd], 8)
        want(b, "ffn_routed_norm.weight", [latent], 0)
        want(b, "ffn_gate_inp.weight", [embd, nexp], 0)
        want(b, "exp_probs_b.bias", [nexp], 0)
        want(b, "hc_moe_read.weight", [hc], 0)
    for b in dense_blocks:
        f = kv["nemochonk.feed_forward_length"][b]
        want(b, "ffn_up.weight", [embd, f], 8)
        want(b, "ffn_down.weight", [f, embd], 8)
    # shared HC tensors on every block
    for b in range(nblk):
        want(b, "attn_norm.weight", [embd], 0)
        want(b, "hc_attn_read.weight", [hc], 0)
        want(b, "hc_attn_write.weight", [hc], 0)
        want(b, "hc_attn_mix.weight", [hc, hc], 0)
        if b in moe_blocks or b in dense_blocks:
            want(b, "ffn_norm.weight", [embd], 0)
            want(b, "hc_ffn_read.weight", [hc], 0)
            want(b, "hc_ffn_write.weight", [hc], 0)
            want(b, "hc_ffn_mix.weight", [hc, hc], 0)
    if errs:
        print(f"CHECK FAILED: {len(errs)} error(s)")
        for e in errs[:40]: print("  -", e)
        return 1
    print(f"CHECK OK: {len(all_t)} tensors; GDP={len(gdp_blocks)} attn={len(attn_blocks)} "
          f"dense_ffn={len(dense_blocks)} moe={len(moe_blocks)}")
    if mtp_path:
        g = Gguf(mtp_path)
        print(f"mtp: {os.path.basename(mtp_path)} tensors={len(g.tensors)} "
              f"blocks={g.kv.get('nemochonk.block_count')} bytes={sum(g.bytes(n) for n in g.tensors)/1e9:.2f} GB")
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
