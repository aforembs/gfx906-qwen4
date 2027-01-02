# NemoChonk-Nano-95B-A7B port — architecture survey (M0, started 2027-01-02)

Status: **M0 survey/audit done; M1 quant-format groundwork started; no inference yet.**  This is a separate
architecture from `qwen4exp`, not a re-baseline.  The local reference is llama.cpp's
`src/models/nemochonk.cpp` + `conversion/nemochonk.py`; the Unsloth GGUF and MTP head are
on disk under `~/Sw/models/NemoChonk/`.

## Local artifacts and audit

```sh
python3 tools/nemochonk_audit.py \
  --mtp ~/Sw/models/NemoChonk/mtp-Q8_0.gguf \
  ~/Sw/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  ~/Sw/models/NemoChonk/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf
```

Audit result (2027-01-02):

- `general.architecture = nemochonk`; 2 shards, **1048 tensors**, **53.36 GB** tensor data.
- Formats: **MXFP4 47.916 GB** (52 routed-expert tensors), Q8_0 5.261 GB (dense + shared
  experts + embedding/head), F32 0.187 GB (norms, tiny tensors).  No Q4_K/Q6_K in this
  particular Unsloth UD-Q4_K_XL pack: the XL recipe put the routed experts in MXFP4.
- MTP is a separate GGUF, `mtp-Q8_0.gguf`: 29 tensors, 3.51 GB, `block_count=41`
  (`blk.40.*`, `nextn.*`, 2 MXFP4 expert tensors, 13 Q8_0, 14 F32).
- GEOMETRY (`nemochonk.*`): `block_count=40`, `embedding_length=3072`,
  `vocab_size=262144` (Tekken pre-tokenizer), `attention.head_count=16`,
  `head_count_kv` is 1 on the 8 attention layers and 0 on recurrent layers,
  `key_length=value_length=256`, RMS eps `1e-5`, layer eps `1e-6`, rope base 10000.
  MoE: `expert_count=512`, `expert_used_count=10`, `expert_shared_count=1`,
  `expert_feed_forward_length=4096`, `moe_latent_size=768`,
  `expert_weights_scale=3.16`, `expert_weights_norm=true`, gating sigmoid,
  router bias space `score`.
  GDP/SSM: `group_count=24`, `state_size=128`, `conv_kernel=4`,
  `time_step_rank=24`, `inner_size=1536`, Householder count 3 (fixed by reference).
  Hyper-connection: 3 streams (`hyper_connection.count=3`), read/write/mix per mixer.
  DSA indexer: 4 heads x 128, `top_k=2048`, `norm_eps=1e-6`.
- Layer pattern (`G`=GDP recurrent, `A`=MQA attention, `D`=dense FFN, `E`=latent MoE,
  `-`=no FFN):

```text
0 GD  1 GD  2 G-  3 AE  4 GE  5 GE  6 G-  7 AE
8 GE  9 GE 10 GE 11 G- 12 AE 13 GE 14 GE 15 GE
16 G- 17 AE 18 GE 19 GE 20 GE 21 G- 22 AE 23 GE
24 GE 25 GE 26 G- 27 AE 28 GE 29 GE 30 GE 31 G-
32 AE 33 GE 34 GE 35 G- 36 AE 37 GE 38 GD 39 GD
```

  Totals: 32 GDP blocks, 8 attention blocks, 28 MoE blocks, 4 dense-FFN blocks,
  8 GDP-only blocks; 3-stream HC is present on every block and an FFN HC is present
  on blocks with `ffn_norm`.

## Reference graph (llama.cpp `llama_model_nemochonk`)

1. **Hyper-connection trunk.**  Start with `x = token_embd[token]`, replicate into 3
   streams (`streams[s] = x`).  Each block computes a read `cur = rmsnorm(sum_s read[s] *
   streams[s], attn_norm)` (linear read, not qwen4's gated 4-stream update), runs the
   GDP or attention mixer, then `streams = mix[3][3]*streams + write[3]*cur`.  If the block
   has FFN, it reads a second vector with `hc_ffn_read`/`ffn_norm`, and for MoE also reads
   `routed = rmsnorm(sum_s hc_moe_read[s]*streams[s], ffn_pre_exp_norm)`, runs the FFN/MoE,
   and writes it back with `hc_ffn_mix`/`hc_ffn_write`.  The final head reads
   `hc_head_read` + `output_norm`.
2. **GDP mixer (32 blocks).**  Convolution `conv_kernel=4` over concatenated channels
   `[q (3072), k (3*3072), v (3*1536)] = 16896`, then SiLU.  Per head (24 groups, state
   128, value width 1536/24=64): L2-normalize q/k (eps 1e-6), beta = sigmoid(W_beta x),
   g = clamp(softplus(W_alpha x + dt_bias) * ssm_a, decay_min?, 0).  Run **3 Householder
   delta-net updates** (q padded to 3, k has 3 passes, value padded from 64 to state 128,
   decay applied on first update and read on last); take the last value slice
   (64 = state 128 padded), gate by `silu(W_gate x)`, per-head RMSNorm + `ssm_norm`,
   then `attn_output`.  State is `24 x 128 x 128` FP32 per GDP block (~1.5 MiB/block,
   ~49 MiB all 32 blocks).
3. **MQA + DSA indexer (8 blocks).**  Q 16 heads x 256, K/V 1 head x 256, output
   projection 4096->3072, scale `1/sqrt(256)`.  Indexer: K = LayerNorm(W_k x) 128-dim,
   Q = LayerNorm(W_q x) 3072 -> 4x128, head weights `W_proj x` scaled by
   `1/sqrt(128*4)`, lightning-indexer dot scores against cached indexer keys, top-2048
   when cache > 2048; the selected cells feed the main attention.  Attention/trunk does
   **not** carry an output gate tensor (unlike Qwen4's attn_gate).
4. **MoE (28 blocks).**  `logits = W_gate_inp @ routed`; `latent = W_latent_down @ routed`
   (768).  Top-10 of 512 by sigmoid + per-expert `exp_probs_b` (bias in score space),
   normalized weights, scale 3.16.  Expert MLP on latent: up 768->4096 (MXFP4),
   **ReLU^2** (`LLM_FFN_RELU_SQR`, clamp 16), down 4096->768 (MXFP4), weighted combine,
   RMSNorm (`ffn_routed_norm` 768).  Shared expert: 4096-wide Q8_0 up/down on `x`
   (ReLU^2), added to `latent_up` (768->3072 Q8_0) of routed output.
5. **Dense FFN (4 blocks, 0/1/38/39) and no-FFN blocks (2/6/11/16/21/26/31/35).**
   12288-wide Q8_0 up/down with ReLU^2 for the 4 dense blocks; GDP-only blocks skip the
   FFN write.
6. **MTP (separate draft GGUF).**  Block 40 is an attention+MoE layer with `nextn.eh_proj`
   (6144->3072 Q8_0) concatenating normalized embedding and hidden state, Megatron norms,
   plus `nextn.shared_head_norm`; load separately (`--mtp` equivalent later).

## Memory budget on the 14/16 GB card

- Non-MXFP tensors (dense/shared/norms/embedding/head): **5.44 GB** — this is the part
  that can stay resident beside ~1 GB desktop reserve and KV/state.
- Routed MXFP4 experts: **47.916 GB** (14336 experts x ~3.34 MB: up 768x4096 + down
  4096x768, 17 B / 32 values).  It cannot be resident; the port needs the same expert
  arena/hybrid-residency strategy as qwen4, or a host-mapped cache.  At 16 GB only a
  small fraction of the 512 experts per block fit in VRAM; first correctness brings up
  with a staging buffer / `--no-gather` and measures hit rate before optimizing.
- KV: attention is only on 8 layers, one KV head x 256 dims; tiny compared with Qwen4.
  GDP states ~49 MiB total.  MTP adds 3.51 GB (Q8_0) if loaded.

## Reuse / new work map

| Area | Reuse | New for NemoChonk |
| --- | --- | --- |
| GGUF/tokenizer | `gguf.hpp`, `tokenizer.hpp` (Tekken pre-tokenizer needs a check vs qwen35) | `tools/nemochonk_audit.py` done |
| Q8_0 GEMV | `q8_gemv.hip` + existing Q8_0 arms | shapes are 3072/4096/768, mostly standard |
| MXFP4 experts | none (only 52 large expert tensors; no Q4_K here) | `mxfp4.hpp` layout/dequant + GPU dot/union arm; E8M0 scale, 17 B/32 |
| Dense/shared/norms | existing RMSNorm/F32/Q8 helpers | 3-stream HC read/mix/write, block layout |
| GDP | GDN conv/L2/step ideas | 3 Householder delta-net updates + 16896-channel conv + per-head output norm/gate |
| Attention | QSA/split4g patterns | MQA (1 KV head, 16 q heads, 256) + lightning indexer (4x128, norm+bias, top-2048); no attn gate |
| MoE | router/top-k/shared-expert patterns | 768 latent shortcut, sigmoid+bias score-space top-10, scale 3.16, ReLU^2 clamp 16, 512 MXFP4 experts |
| MTP | qwen4 MTP state/snapshot patterns | separate `mtp-Q8_0.gguf`, block-40 `eh_proj`/Megatron norms |

## Milestones

- **M0 (done):** shard + MTP audit, tensor shape checks, layer pattern, byte budget,
  reference graph mapped (`tools/nemochonk_audit.py`, this file).
- **M1 (in progress):** `include/gfx906-qwen4/mxfp4.hpp` adds the 17-byte block layout,
  E8M0 half-scale (`e=128` -> 1.0) and host/device reference decode; local smoke
  `/tmp/test_mxfp4.hip` passes (nibble order + `e=127` half-scale case).
  `include/gfx906-qwen4/nemochonk.hpp` adds the independent geometry contract
  (40-layer pattern, GDP 24x128 state, 3-householder widths, MXFP4 expert byte formula)
  and reproduces the audit's `GDGDG-AEGEGEG...` pattern and 47.916 GB expert total in
  `/tmp/test_nemochonk_cfg.hip`.  Next: GGUF metadata -> Config loader, Tekken tokenizer
  check, and a one-block CPU/hip reference forward against a llama.cpp golden dump.
- **M2:** single-token GPU decode for one GDP block, one attention block, one MoE block
  (all-dense/one-expert smoke first); then full 40-block forward with staged experts.
- **M3:** residency/arena plan (dense 5.44 GB resident, MXFP4 expert cache/staging),
  decode/prefill perf, QSA/indexer selection reuse.
- **M4:** MTP head, greedy parity gate vs llama.cpp, serving/batch adaptation.

No inference code or golden dumps for NemoChonk have been added to the tree yet; M1 is
the next session's entry point.
