#!/usr/bin/env python3
"""Diagnose the r26_forward rungs against llama.cpp's own dump, in python, before touching a kernel.

Rung 5 (conv), 6 (q/k L2) and 8 (gated norm) are all fed the dump's own tensors, so their mismatch is
fully reproducible without a GPU: the inputs are in build/golden_qwen4_layer0.txt and the three weights
are f32 in the shard.  This prints which hypothesis the dump actually agrees with.
"""
import sys, os
import numpy as np

sys.path.insert(0, os.path.expanduser("~/Sw/llama.cpp/gguf-py"))
from gguf import GGUFReader                                    # noqa: E402

GOLDEN = "build/golden_qwen4_layer0.txt"
SHARD1 = os.path.expanduser("~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/"
                            "snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q3_K_XL/"
                            "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf")

G = {}
for line in open(GOLDEN):
    p = line.split()
    G[p[0]] = np.array([float(x) for x in p[2:]], dtype=np.float32)

r = GGUFReader(SHARD1, mode="r")


def w(name):
    t = next(t for t in r.tensors if t.name == name)
    a = np.frombuffer(bytes(t.data), dtype=np.float32)
    return a, [int(d) for d in t.shape]          # ggml order: shape[0] is the fastest axis


def err(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    d = np.abs(a - b)
    return d.max(), int(np.argmax(d))


print("== rung 5: conv, cold state, so out[c] = w_newest[c] * x[c]")
x = G["linear_attn_qkv_mixed-0"]
raw = G["conv_output_raw-0"]
wk, wshape = w("blk.0.ssm_conv1d.weight")
print("   ssm_conv1d.weight ggml ne =", wshape, "->", wk.size, "floats")
CH, CK = 8192, wshape[0]
print("   channels", CH, "taps", CK)
cand = {"[c][t] channel-major, tap 3 newest": wk[3::4],
        "[t][c] tap-major,   tap 3 newest":   wk[3 * CH:4 * CH],
        "[c][t] channel-major, tap 0 newest": wk[0::4]}
for k, v in cand.items():
    if v.size != CH:
        print(f"   {k:34s} (wrong size {v.size})"); continue
    print(f"   {k:34s} max|w*x - raw| = {err(v * x, raw)[0]:.3e}")

print("\n== rung 6: L2 norm per 128, eps variants, over the dump's own conv_output_silu")
y = G["conv_output_silu-0"]
for eps in (0.0, 1e-6, 1e-6 / 128):
    for name, off, n in (("q", 0, 2048), ("k", 2048, 2048), ("v", 4096, 4096)):
        blk = y[off:off + n].reshape(-1, 128)
        s = (blk.astype(np.float64) ** 2).sum(1)
        ref = blk / np.sqrt(s + eps)[:, None]
        e, i = err(ref.ravel(), G[f"{name}_conv_predelta-0"])
        print(f"   eps {eps:<9.3g} {name}: max|d| {e:.3e} at {i}")

print("\n== rung 8: gated RMSNorm of node_68[:4096], per 128, * sigmoid(z)")
o = G["node_68"][:4096]
z = G["z-0"]
nw, nwshape = w("blk.0.ssm_norm.weight")
print("   ssm_norm.weight shape", nwshape, "flat", nw.size)
for eps in (1e-6, 1e-5):
    b = o.reshape(-1, 128)
    rms = np.sqrt((b.astype(np.float64) ** 2).mean(1) + eps)[:, None]
    g_sig = 1 / (1 + np.exp(-z.astype(np.float64)))
    g_silu = z.astype(np.float64) / (1 + np.exp(-z.astype(np.float64)))
    for gate, gname in ((g_sig, "sigmoid"), (g_silu, "silu")):
        for wg, wname in ((nw[:4096].astype(np.float64), "w[:4096]"),
                          (np.ones(4096), "w=1")):
            ref = (b / rms * wg.reshape(-1, 128)).ravel() * gate
            print(f"   eps {eps:<7.0e} gate={gname:8s} {wname:9s} max|d| "
                  f"{err(ref, G['final_output-0'])[0]:.3e}")
print("\n== ratio diagnostics: is the dump's tensor our formula times a per-head scalar?")
for name, off, n in (("q", 0, 2048), ("k", 2048, 2048)):
    blk = y[off:off + n].reshape(-1, 128)
    want = G[f"{name}_conv_predelta-0"].reshape(-1, 128)
    s = (blk.astype(np.float64) ** 2).sum(1)
    c_ours = 1 / np.sqrt(s + 1e-6)
    c_dump = (want / blk).mean(1)                       # per-head implied factor
    print(f"   {name}: per-head max|d| of the ratio spread and of c_dump vs c_ours")
    for h in range(16):
        r = want[h] / blk[h]
        print(f"      head {h:2d}  c_dump {c_dump[h]:.6f}  c_ours {c_ours[h]:.6f}  "
              f"ratio spread {r.max() - r.min():.2e}  "
              f"blk head {h} sum {s[h]:.4f}")
        if h > 2:
            break

print("\n== rung 8 per-head ratio")
b = o.reshape(-1, 128)
want = G["final_output-0"].reshape(-1, 128)
for h in range(4):
    rms = np.sqrt((b[h].astype(np.float64) ** 2).mean() + 1e-6)
    ours = (b[h] / rms) * nw.astype(np.float64)
    gate = 1 / (1 + np.exp(-z[h * 128:(h + 1) * 128].astype(np.float64)))
    r = want[h] / np.where(np.abs(ours * gate) > 1e-9, ours * gate, np.nan)
    print(f"   head {h}: max|d| {np.abs(want[h] - ours * gate).max():.3e}  "
          f"ratio min {np.nanmin(r):.4f} max {np.nanmax(r):.4f}  "
          f"o max {np.abs(b[h]).max():.4f}  z min {z[h*128:(h+1)*128].min():.2f}")

print("\n== rung 8: is it a permutation of o, or different o values?")
want = G["final_output-0"].astype(np.float64)
gate = 1 / (1 + np.exp(-z.astype(np.float64)))
u = want / gate                                  # what the norm has to produce, / w
u = u / np.tile(nw.astype(np.float64), 32)       # gamma removed (it is [128], broadcast per head)


def rmsn(a, groups):
    b = a.reshape(groups, -1)
    return (b / np.sqrt((b ** 2).mean(1, keepdims=True) + 1e-6)).ravel()


h_o = rmsn(o.astype(np.float64), 32)                       # per head, contiguous
h_dim = rmsn(o.astype(np.float64).reshape(128, 32).T.ravel(), 32)   # [dim][head] -> per head
h_all = rmsn(o.astype(np.float64), 1)                      # one group over 4096
for nm, hv in (("per head, contiguous", h_o), ("[dim][head] then per head", h_dim),
               ("one group over 4096", h_all)):
    print(f"   {nm:26s} max|d| {np.abs(u - hv).max():.3e}")
print("   sorted multisets: max|d| %.3e (a permutation would make this ~0)" %
      np.abs(np.sort(u) - np.sort(h_o)).max())
print("   u per head rms (should be 1 if u is a normed vector): ",
      np.round(np.sqrt((u.reshape(32, 128) ** 2).mean(1))[:6], 4))
print("   and the same for the o head rms: ",
      np.round(np.sqrt((o.astype(np.float64).reshape(32, 128) ** 2).mean(1))[:6], 6))

print("\n== which grouping of the dump's final_output/sigmoid(z) has one common rms across groups?")
g_sig = 1 / (1 + np.exp(-z.astype(np.float64)))
for gate_nm, gv in (("sigmoid(z)", g_sig), ("1", np.ones(4096))):
    u = (want / gv) / np.tile(nw.astype(np.float64), 32)
    cont = np.sqrt((u.reshape(32, 128) ** 2).mean(1))
    strd = np.sqrt((u.reshape(128, 32).T.reshape(32, 128) ** 2).mean(1))
    print(f"   gate {gate_nm:11s} contiguous-head rms: {np.round(cont[:5],4)} ... spread "
          f"{cont.max()/max(cont.min(),1e-9):.1f}x")
    print(f"   gate {gate_nm:11s} strided-head   rms: {np.round(strd[:5],4)} ... spread "
          f"{strd.max()/max(strd.min(),1e-9):.1f}x")
    u2 = (want / gv)
    cont2 = np.sqrt((u2.reshape(32, 128) ** 2).mean(1))
    strd2 = np.sqrt((u2.reshape(128, 32).T.reshape(32, 128) ** 2).mean(1))
    print(f"   {'':16s} no gamma, contiguous: {np.round(cont2[:5],4)}  strided: {np.round(strd2[:5],4)}")

print("\n== rung 7's o: read the dump's OWN state and see what read-out reproduces node_68 row 0")
st = G["node_68"][4096:].astype(np.float64).reshape(32, 128, 128)   # [h][j][i]
o0 = G["node_68"][:4096].astype(np.float64)
qn = G["q_conv_predelta-0"].astype(np.float64).reshape(16, 128)
qh = qn[[h % 16 for h in range(32)]]                     # v head h reads k head h % 16
mine = np.einsum('hji,hi->hj', st, qh).ravel()
sc = o0 / np.where(np.abs(mine) > 1e-12, mine, np.nan)
print("   o0 vs (S q):  max|d| %.3e   ratio median %.5f  (a scale factor shows up here)" %
      (np.abs(o0 - mine).max(), np.nanmedian(sc)))
mine_t = np.einsum('hij,hi->hj', st, qh).ravel()
print("   o0 vs (S^T q): max|d| %.3e" % np.abs(o0 - mine_t).max())
for s in (1.0, 1 / np.sqrt(128.0), np.sqrt(128.0)):
    print("      scale %8.5f -> max|d| %.3e" % (s, np.abs(o0 - mine * s).max()))
print("   o0 per-head max: ", np.round([np.abs(o0[h*128:(h+1)*128]).max() for h in range(4)], 5))
print("   (S q) per-head max:", np.round([np.abs(mine[h*128:(h+1)*128]).max() for h in range(4)], 5))

print("\n== solve for the gate: g = final_output / (rmsnorm(o) * gamma), then find which z it is")
gamma = np.tile(nw.astype(np.float64), 32)
n_cont = rmsn(o.astype(np.float64), 32)
den = n_cont * gamma
ok = np.abs(den) > 1e-6
g = np.full(4096, np.nan)
g[ok] = want[ok] / den[ok]
print("   g over %d/4096 usable elements: range [%.4f, %.4f] (a sigmoid lives in (0,1))"
      % (ok.sum(), np.nanmin(g), np.nanmax(g)))
zg = z.astype(np.float64)
maps = {
    "z as is":                         zg,
    "z read [head][dim] as [dim][head]": zg.reshape(32, 128).T.ravel(),
    "z read [dim][head] as [head][dim]": zg.reshape(128, 32).T.ravel(),
}
for nm, zz in maps.items():
    sg = 1 / (1 + np.exp(-zz))
    sil = zz / (1 + np.exp(-zz))
    print("   %-32s max|g - sigmoid| %.3e   max|g - silu| %.3e" %
          (nm, np.nanmax(np.abs(g - sg)), np.nanmax(np.abs(g - sil))))
print("   sorted multisets g vs sigmoid(z): max|d| %.3e" %
      np.abs(np.sort(g[ok]) - np.sort((1 / (1 + np.exp(-zg)))[ok])).max())

print("\n== rung 6: slide a 128-window over the conv row and find which one each dumped head is")
def find_head(vec, row, step=1, tag=""):
    best = []
    v = vec.astype(np.float64)
    for o in range(0, len(row) - 128 + 1, step):
        w = row[o:o + 128].astype(np.float64)
        m = np.abs(w) > 1e-5
        if m.sum() < 100:
            continue
        r = v[m] / w[m]
        sp = np.abs(r - np.median(r)).max()          # spread of the implied scale: 0 = same window
        best.append((sp, o, float(np.median(r))))
    best.sort()
    print(f"   {tag}: best offsets " + ", ".join(f"(o={o}, spread={s:.1e}, scale={c:.4f})"
                                                 for s, o, c in best[:3]))


row = y.astype(np.float64)
find_head(G["q_conv_predelta-0"][:128], row, 1, "q head 0")
find_head(G["q_conv_predelta-0"][128:256], row, 1, "q head 1")
find_head(G["k_conv_predelta-0"][:128], row, 1, "k head 0")
find_head(G["k_conv_predelta-0"][128:256], row, 1, "k head 1")
raw = G["conv_output_raw-0"].astype(np.float64)
find_head(G["k_conv_predelta-0"][:128], raw, 1, "k head 0 (from raw)")
