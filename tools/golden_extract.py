#!/usr/bin/env python3
"""Turn a llama-eval-callback dump into the flat golden file bench/r26_forward.hip reads.

    LLAMA_DEBUG_N=8192 LLAMA_DEBUG_PREC=1 LLAMA_DEBUG_FILTER='ple_embd;hc_.*-0;...' \
        llama-eval-callback -m SHARD1.gguf -p Hello -n 1 -ngl 0 > dump.txt
    python3 tools/golden_extract.py dump.txt > build/golden_qwen4_layer0.txt

One line per tensor: `name ne0,ne1,ne2,ne3 v0 v1 ...` -- values in ggml memory order (ne[0] fastest),
which is what the bench compares against.  `--names -` keeps every tensor the dump holds; the default
list is layer 0 of Qwen4-35B-A3B's recurrent path, i.e. the rungs of r26_forward.

The dump's own `sum = ` line is used as a check: the extracted values must add to it, so a parser that
quietly drops a value cannot pass.  With LLAMA_DEBUG_PREC=1 the printed value is the exact fp32; without
it every value carries +-5e-5 of printf rounding, which the R58 write-up explains.
"""
import re
import sys

DEFAULT = [
    "ple_embd", "model.input_embed",
    "hc_norm-0", "hc_gate-0", "hc_mixed-0", "hc_inject-0", "hc_combine-0",
    # the ffn half re-runs the same mixer under the same names; #2 is the second run, i.e. the ffn
    # half of the prompt pass (R60)
    "hc_norm-0#2", "hc_gate-0#2", "hc_mixed-0#2", "hc_inject-0#2", "hc_combine-0#2",
    # the mixer's low-rank tail: node_12 is `hc_down_inject @ xn` raw (260 rows = 256 of `lo` plus
    # the 4 stream injections), node_13 is that /hc, node_15 is silu of its first 256.  The names
    # appear twice per layer (attention and ffn); the extractor keeps the first, which is the
    # attention half -- the same half hc_norm-0/hc_gate-0 above come from.
    "node_12", "node_13", "node_15",
    # the ffn half's mixer (R60): node_89 is `hc_ffn_down_inject @ xn` raw, node_90 that /hc, node_92
    # silu of its first 256.  The ffn half reuses the same tensor *names* as the attention half
    # (hc_norm-0, hc_gate-0, hc_mixed-0, hc_inject-0), and the extractor keeps the first of each -- so
    # the ffn mixer's own outputs are not in the golden, only its injection (node_90's tail).
    "node_89", "node_90", "node_92",
    # the ffn half (R60): the router, its selection, the 8 routed experts' four matmuls, the shared
    # expert and the layer output.  layer 0's names carry the "-0" suffix, so these only match the
    # first block even though the dump ran the whole model.
    "ffn_moe_logits-0", "ffn_moe_probs-0", "ffn_moe_argsort-0", "ffn_moe_topk-0",
    "ffn_moe_weights-0", "ffn_moe_weights_norm-0",
    "ffn_moe_gate-0", "ffn_moe_up-0", "ffn_moe_swiglu-0", "ffn_moe_down-0",
    "ffn_moe_weighted-0", "ffn_moe_out-0",
    "ffn_gate-0", "ffn_up-0", "ffn_swiglu-0", "ffn_shexp-0",
    "shared_expert_gate-0", "shared_expert_gate_sigmoid-0", "ffn_shexp_gated-0",
    "ffn_out-0", "l_last-0",
    "conv_state_at-0", "linear_attn_qkvz-0", "linear_attn_qkv_mixed-0",
    "conv_output_raw-0", "conv_output_silu-0",
    "q_conv_predelta-0", "k_conv_predelta-0", "v_conv_predelta-0",
    "beta_alpha-0", "a_softplus-0", "gate-0", "beta_sigmoid-0",
    "state_predelta-0", "node_68", "z-0", "final_output-0", "linear_attn_out-0",
]

# Layer 3 -- the model's first full-attention block (`recurrent_layers` is false at 3, 7, ..., 39):
# the same mixer and ffn, plus q/k/v, the per-head norms, the partial rope and the indexer.  Dumped
# with a **ten-token** prompt ("The quick brown fox jumps over the lazy dog.") so the last token
# arrives at position 9 -- the rope is not the identity and the cache has ten cells, so the KV write
# and the attention can be run over a real multi-cell cache (R61/R62).  Extracted from that dump
# alone; the tensors are {...,10} there.
LAYER3 = [
    "hc_norm-3", "hc_gate-3", "hc_mixed-3", "hc_combine-3", "l_last-3",
    "Qcur_full-3", "Qcur_reshaped-3", "Qcur_normed-3", "Qcur-3",
    "Kcur-3", "Kcur-3#2", "Kcur_normed-3", "Vcur-3",
    "indexer_k_raw-3", "indexer_q-3", "indexer_k-3", "indexer_score-3",
    "attn_pregate-3", "gate_reshaped-3", "gate_sigmoid-3", "attn_gated-3", "attn_output-3",
    # R65: the ffn half of block 3, and the residual block 3 *reads* (l_last-2), so the attention
    # path can be run residual to residual instead of starting mid-layer.  The ffn half re-runs the
    # mixer under the same names, so `#2` is its pass, as at layer 0 (R60).
    "hc_norm-3#2", "hc_gate-3#2", "hc_mixed-3#2", "hc_inject-3#2",
    "ffn_moe_logits-3", "ffn_moe_topk-3", "ffn_moe_weights_norm-3",
    "ffn_moe_gate-3", "ffn_moe_up-3", "ffn_moe_swiglu-3", "ffn_moe_down-3", "ffn_moe_out-3",
    "ffn_gate-3", "ffn_up-3", "ffn_swiglu-3", "ffn_shexp-3",
    "shared_expert_gate-3", "shared_expert_gate_sigmoid-3", "ffn_shexp_gated-3",
    "ffn_out-3", "l_last-2",
]

# Layer 0 again, but from the same **ten-token** prompt layer 3 uses, so every per-token tensor has a
# second dimension of 10 and the recurrent path can be driven position by position with the conv
# window and the delta-rule state carried (R63).  Read it with `layer0x10`:
#
#   LLAMA_DEBUG_N=8192 LLAMA_DEBUG_PREC=1 LLAMA_DEBUG_FILTER='ple_embd;model.input_embed;hc_norm-0;\
#     hc_gate-0;hc_mixed-0;linear_attn_qkvz-0;conv_output_raw-0;conv_output_silu-0;\
#     q_conv_predelta-0;k_conv_predelta-0;v_conv_predelta-0;beta_alpha-0;a_softplus-0;gate-0;\
#     beta_sigmoid-0;z-0;final_output-0;linear_attn_out-0;conv_state_at-0' \
#     llama-eval-callback -m ...-00001-of-00002.gguf \
#       -p 'The quick brown fox jumps over the lazy dog.' -n 1 -ngl 0 -t 32 > dump0x10
#   python3 tools/golden_extract.py dump0x10 layer0x10 > build/golden_qwen4_layer0x10.txt
LAYER0X10 = [
    "hc_norm-0", "hc_gate-0", "hc_mixed-0",
    "linear_attn_qkvz-0", "conv_state_at-0", "conv_output_raw-0", "conv_output_silu-0",
    "q_conv_predelta-0", "k_conv_predelta-0", "v_conv_predelta-0",
    "beta_alpha-0", "a_softplus-0", "gate-0", "beta_sigmoid-0", "z-0",
    "final_output-0", "linear_attn_out-0",
]

# Layer 1 -- the *next* recurrent layer, dumped with the one-token prompt so a chain can be checked:
# `l_last-0` is the residual layer 1 reads and `l_last-1` the one it hands on, so layer 1 can be run on
# the dump's own input (isolated) and on this engine's layer 0 (chained).  Read with `layer1`.
LAYER1 = [
    "l_last-0",
    "hc_norm-1", "hc_gate-1", "hc_mixed-1", "hc_mixed-1#2", "hc_combine-1",
    "linear_attn_out-1", "conv_output_silu-1", "final_output-1",
    "ffn_moe_topk-1", "ffn_out-1", "l_last-1",
    # the engram insert layer 1 owns (ple.layers [1]), which a two-layer chain has to run (R66)
    "ple_gate-1", "ple_gated_value-1", "ple_conv_out-1",
]

# Layer 4 -- the *next* recurrent layer after the attention block, dumped with the ten-token prompt so
# the chain runs block 3 -> block 4 across ten tokens with the recurrent state carried (R67).  `l_last-3`
# is the residual layer 4 reads; the rest is what it produces.  Read with `layer4`.
LAYER4 = [
    "l_last-3", "hc_norm-4", "hc_mixed-4", "hc_mixed-4#2", "hc_combine-4",
    "conv_output_silu-4", "final_output-4", "linear_attn_out-4",
    "ffn_moe_topk-4", "ffn_out-4", "l_last-4",
]

# Layer 5 -- the second recurrent layer in the chain, so block 3 -> 4 -> 5 can be run across ten tokens
# and the question "does a chain's error saturate" gets a second data point (R68).  Read with `layer5`.
LAYER5 = [
    "l_last-4", "hc_norm-5", "hc_mixed-5", "hc_combine-5",
    "conv_output_silu-5", "final_output-5", "linear_attn_out-5",
    "ffn_moe_topk-5", "ffn_out-5", "l_last-5",
]

# Layer 1 from the *ten-token* prompt: `l_last-0` per token in, layer 1's tensors out, so the engram's
# conv finally sees a history (R69).  Read with `layer1x10`.
LAYER1X10 = [
    "model.input_embed",          # the ten-token prompt's own embedding -- the whole-model rung's input
    "ple_embd",                   # 16 heads x 10 tokens x 128: the engram rows the same prompt gathers
    "l_last-0",
    "ple_gate-1", "ple_gated_value-1", "ple_conv_out-1",
    "hc_norm-1", "hc_mixed-1", "hc_combine-1",
    "ffn_moe_topk-1", "ffn_out-1", "l_last-1",
]

# The head: layer 39's residual in, `result_norm` (the final mixer, which is the output norm) and the
# 248320-way `result_output` logits out -- the last piece above the 40-layer chain that the KL gate needs
# (R70).  Read with `head`.
HEAD_LIST = ["l_last-39", "result_norm", "result_output"]
# the same logits from the *ten-token* prompt: ten positions of KL instead of one (R71)
HEAD10_LIST = ["result_output"]

# `common_debug_cb_eval:  NAME = (f32)  OP(src{ne}, src{ne}) = {ne}` -- the name may itself hold a
# " (reshaped)" suffix, and the op's own src list is full of braces, so the shape is the LAST brace group.
HEAD = re.compile(r"common_debug_cb_eval:\s+(.+?)\s+=\s+\((\w+)\).*\{([0-9, ]*)\}\s*$")
NUM = re.compile(r"-?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?")


def main(path, keep):
    if keep == "layer3":                 # python3 tools/golden_extract.py dump layer3
        keep = ",".join(LAYER3)
    if keep == "layer0x10":              # python3 tools/golden_extract.py dump layer0x10
        keep = ",".join(LAYER0X10)
    if keep == "layer1":                 # python3 tools/golden_extract.py dump1 layer1
        keep = ",".join(LAYER1)
    if keep == "layer4":                 # python3 tools/golden_extract.py dump4 layer4
        keep = ",".join(LAYER4)
    if keep == "layer5":                 # python3 tools/golden_extract.py dump5 layer5
        keep = ",".join(LAYER5)
    if keep == "layer1x10":              # python3 tools/golden_extract.py dump1x10 layer1x10
        keep = ",".join(LAYER1X10)
    if keep == "head":                   # python3 tools/golden_extract.py dumphead head
        keep = ",".join(HEAD_LIST)
    if keep == "head10":                 # python3 tools/golden_extract.py dumph10 head10
        keep = ",".join(HEAD10_LIST)
    want = None if keep == "-" else set(keep.split(","))
    name, ne, vals, sum_line = None, None, [], None
    seen = {}
    nth = {}

    def flush():
        if name is None or vals is None:
            return
        # A tensor is dumped once per graph eval, and `-n 1` runs two (the prompt, then one decode
        # step).  Keep the FIRST: it is the whole prompt pass, and mixing the second eval's hc_mixed
        # with the first eval's qkvz -- which is what "keep the last" does when the run is cut off
        # mid-graph -- gives a golden that cannot be reproduced by any single forward.
        #
        # A *repeat inside* the first eval is a different thing: qwen4exp runs the mixer twice per
        # layer (attention half, then ffn half) under the same names, so `hc_mixed-0` is dumped twice
        # per eval and only the first is reachable by name.  A requested repeat is kept as `name#2`
        # in dump order, which puts the ffn half's values in `hc_mixed-0#2` (R60); unrequested ones
        # are dropped, so the golden only grows where a rung asks for them.
        nth[name] = nth.get(name, 0) + 1
        key = name if nth[name] == 1 else f"{name}#{nth[name]}"
        if want is not None and key not in want:
            if nth[name] > 1:
                sys.stderr.write(f"  {name} repeated; not keeping {key}\n")
            return
        if sum_line is not None and vals:
            got = sum(vals)
            if abs(got - sum_line) > 1e-3 * max(1.0, abs(sum_line)):
                sys.stderr.write(f"  !! {key}: values sum {got:.6f}, dump says {sum_line:.6f}"
                                 f" ({len(vals)} of {ne}) -- a value was dropped\n")
        n = 1
        for d in ne:
            n *= d
        if n != len(vals):
            sys.stderr.write(f"  !! {key}: {len(vals)} values for shape {ne}\n")
        seen[key] = f"{key} {','.join(str(d) for d in ne)} " + " ".join(repr(v) for v in vals)

    for line in open(path):
        m = HEAD.match(line)
        if m:
            flush()
            name, ne, vals, sum_line = m.group(1).strip(), [int(x) for x in m.group(3).split(",") if x], [], None
            continue
        if name is None:
            continue
        if "..." in line:
            sys.stderr.write(f"  !! {name}: the dump sampled this tensor (LLAMA_DEBUG_N too small)\n")
            vals = None
            continue
        if line.strip().startswith("sum ="):
            sum_line = float(line.split("=")[1])
            continue
        if vals is None:
            continue
        vals.extend(float(x) for x in NUM.findall(line.replace("[", " ").replace("]", " ")))
    flush()

    out = list(seen.values())
    print(f"# {len(out)} tensors from {path}", file=sys.stderr)
    for line in out:
        print(line)
    have = set(seen)
    if want is not None:
        for w in keep.split(","):
            if w not in have and "#" not in w:
                sys.stderr.write(f"  the dump has no {w}\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ",".join(DEFAULT))
