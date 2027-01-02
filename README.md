# gfx906-qwen4

MoE inference engine for **AMD gfx906** (Radeon Pro VII, 16 GB) targeting
**Qwen4-35B-A3B** (`qwen4exp`: 40 hybrid GDN/attention blocks, 256 experts
top-8, PLE/engram, Q8 KV cache). `PLAN.md` is the design and gates;
`MEASUREMENTS.md` is every measured rung and rejected experiment (R1-R162);
`PREFILL.md` is the prefill/serving plan.  The second-model target is **NemoChonk**
(Mistral 5 NemoChonk-Nano-95B-A7B-Preview, 95.2B total / 6.7B active, `nemochonk`),
replacing the earlier Qwen3.8 scale-target references; it is a separate port target,
not yet implemented in this qwen4exp runner.  NemoChonk survey M0 is started in
`NEMOCHONK.md` + `tools/nemochonk_audit.py` (1048 tensors/53.36 GB, 47.9 GB MXFP4 experts,
MTP head separate 3.51 GB); M1 groundwork `include/gfx906-qwen4/mxfp4.hpp` +
`include/gfx906-qwen4/nemochonk.hpp`; inference not yet ported.

## Status (R162)

- **Correctness**: `r26_forward` checks the real GGUF forward pass against
  llama.cpp dumps (37 rungs, **549 checks**). Runner prompt gate:
  argmax **198**, max |dlogit| **1.152e+00**, KL **5.937e-03** nats.
- **Prefill**: chunked shared-state prefill, **939 tok/s** on the 3664-token
  prompt (ctx 4096) and **904 tok/s** on 29.3K tokens (ctx 32768) at full
  residency; repeated chunks 64/128/256 produce bit-identical logits.  Long
  context hybrid prefill groups consecutive tokens into chunk-MoE groups over a
  spare-expert LRU cache; with the R154 host-KV tier p4080 at ctx 262144 is
  **627 tok/s** (was 355 hybrid / 178 before hot cache), and a full
  **234560-token prompt** at ctx 262144 completed in 643.4 s = **365 tok/s**.
  R158: fused producer+packs and single-token `gemv_multi1`/combine+shared
  fusions raise 4K p2100 decode **58.7 -> 66.6 tok/s** and chunk-64 prefill
  **732 -> 770 tok/s**.  R159 (decode latency pass): attention prefetch/grid,
  router bitonic top-k, deep-GEMV dispatch, `moe_union_bx` grid cap,
  producer→Q8-pack fusions and QSA histogram/parallel suffix raise 4K p2100
  decode **66.5 -> ~82-83 tok/s** (median 14.76 -> ~12.0 ms/token) and the
  **236625-token prompt** at ctx 262144 now prefills in **491.3 s = 482 tok/s**
  (R160: 498.7 s = 474 tok/s, drift) and decodes **77.1 tok/s** (R160: **79.5
  tok/s**, median 12.31 ms/token); chunk 64/128/256 logits remain bit-identical.  R160 (decode pass 2: warp-shuffle router top-k, flat
  multi-job deep-GEMV grids, fused HC up-GEMV+pre-quant, attention
  micro-fusions, QSA single-block top-k for `n_pool <= 2048`, HC-down 52x320
  grid) raises 4K p2100 decode **~81-82 -> ~85-87 tok/s** (median ~12.0 ->
  ~11.2-11.3 ms/token), with chunk logits still bit-identical after fixing
  shared sort barriers.  R161 (decode pass 3: device head + final-sync timing,
  device PLE persistent ring + shared-staged gate + bit-exact glibc expf port,
  router/shared swiglu fusion, attention K-rotate/write, qg+qnorm+rope+Hadamard,
  and selected-attention combine+post-gate fusions) raises 4K p2100 decode
  **~86 -> 89-90 tok/s** (median ~11.5 -> **~11.0-11.2 ms/token**, p90 ~11.5),
  with chunk 64/128/256, hybrid p275 and state-load logits bit-identical to R160.
  R162 raises 4K p2100 decode **89.2-89.8 -> 94.9-95.3 tok/s** (chunk-64 and state-load
  logits bit-identical): QSA single-block 512-thread short-context top-k + 4-wave shuffle
  suffix scan, router grid overlaps shared-expert swiglu blocks and the shared-down GEMV
  (with a launch-time guard that aborts on a swiglu-less down launch instead of spinning),
  shuffle router reductions, ROWS-3 single-token MoE union grids, IQ3_S lane-offset hoist,
  deep Q8 GEMV dispatch for `M <= 8192` / `nblk 64`, HC-down 65x256 and HC-up 1024-thread
  variants, and PLE key/value `gemv_multi1`.  Rejected: 32-split selected attention (+2
  tok/s but changed logits -> reverted), gsz=2 attention (no gain).
- **Decode**: device FFN + expert arena + hybrid residency + host-resident KV
  tier (auto at ctx >= 131072) with a VRAM mirror of cells < 2048 and a
  direct-mapped hot cache of QSA-selected blocks.  **~77-90 tok/s** single-seq
  at 4K-256K (R161 89-90 at 4K, R160 ~85-87, R159 82.0 ctx 8192 and R160 79.5 on the 236K prompt;
  R158 was 66.6/66.9/64.5; R154's pre-R156 236K number was 45.2), **114.1 tok/s
  aggregate** batch 4 p1820 ctx 256K, **106.8 tok/s aggregate** batch 2 fox
  ctx 256K (was 35.2).  Host-KV
  and VRAM-KV logits are byte-identical.  VRAM budget fixed (`state_bytes` 2x
  overcount removed, server/batch omit unused global KV, **always >=1 GB free**
  VRAM headroom (`GFX906_QWEN4_VRAM_RESERVE_MB` override, clamped >=256 MB) +
  pre_n slice reserve; ctx 256K max-batch 4 + mtp4 and ctx 1M max-batch 2 now
  start.  R162 measured p2100 decode peak 11.76 GB used on the 17.16 GB card
  (R161 binary 13.85 GB), leaving ~5 GB free while the desktop runs).  R156: single-token decode uses multi-block QSA
  top-k + sorted 512-index list (identical set/order) instead of the fused
  single-CU kernel: 678 -> 62.5 us/layer at 65536 pools (10.8x).  R158 fused
  the launch-gap producers/packs (`hc_norm/pre/tail`, swiglu, post+norm,
  combine+shared+post, router+shared GEMVs), removing ~630 launches/token and
  making the 236K decode 45.2 -> 64.5 tok/s after R156/R158.  R159 (attention
  8-cell prefetch + single-token grid, router 256-key bitonic top-k with wave
  syncs, deep-GEMV dispatch + prefetch, `moe_union_bx` cap, producer→Q8 fusions,
  QSA `n_pool>=512` sorted path with fused histogram/parallel suffix) raises
  4K decode to ~82-83 tok/s and 236K decode to 77.1 tok/s; dense
  GEMV/attention/GDN compute still keeps the 110 tok/s target open.  Dense
  stream-K is closed (R157: do not ship; tile arms win on saturated grids,
  shipped deep K-split wins the starved small-row shapes).  Optional T32
  LPR4/NT128 large-row dispatch was evaluated in R159 and not shipped
  (re-associates chunk32 sums, no end-to-end gain).
- **Serving**: persistent HTTP server (`--serve`) with continuous batching
  (`--max-batch 4`), exact session prefix cache (async snapshot copies, atomic
  RAM/disk spill, disk metadata indexed across restarts, shared-prefix reuse,
  bounded memory), mixed prefill+decode passes, SSE streaming with client
  cancellation, OpenAI `/v1/completions`, `/v1/chat/completions`, `/v1/models`,
  structured error/health/stats. Chat completions render the pack's Qwen4
  `chat_template.jinja` (effort header, tools envelope, reasoning/tool history;
  matches 15/15 Strata golden cases), split generated `<think>` into
  `reasoning_content`, parse Qwen3-Coder XML `tool_calls` in non-stream and SSE
  responses, stop on Qwen4 EOS with `finish_reason` stop/tool_calls/length, and
  the `qwen` alias now defaults to this native engine (`QWEN4_ENGINE=llama`
  fallback). Cached 3664-token extension: 3.957 s ->
  **0.215 s** wall; 30 s soak 213 requests / 0 errors / stable fds (8 h soak
  still open).  Lone vs two concurrent requests produced identical greedy
  output texts in the R154 determinism check (snapshots replay stored state,
  not a recomputation; arbitrary mixed-schedule bit-identical logits are not
  promised).  MTP snapshots carry a block-40 trailer (restored with `--mtp`,
  clean miss without it); 2560 -> 3154 token prefill 4.469 -> **0.954 s
  (3308 tok/s)**; server MTP prefix reuse works.  Batched multi-sequence MTP
  verify is opt-in via `GFX906_QWEN4_MTP_BATCH=1` (default VRAM unchanged).
- **Multi-sequence / batch**: `--batch N --prefill-chunk P` shares dense/MoE
  projections across sequences (~950 tok/s aggregate prefill, ~156 tok/s
  aggregate decode at batch 4 on short prompts); power-of-two schedules.
- **Speculative decode**: `--mtp 2|4` uses the model's own block-40 MTP head
  (Q4_K) with prompt KV capture, draft/verify (exact single-token arithmetic
  at both depths), and GDN-only rollback on mismatch. Greedy output matches
  non-MTP bit-for-bit; measured **1.39-1.67x** on a README/code prompt
  (mtp2/mtp4) and **1.91x** with mtp4 on the repeated fox prompt; p240b 96 tok
  is 1.19x with mtp2 (1.08x mtp4). Wired into `--batch N` (per-sequence
  states, exact, sequential rounds) and `--serve` (per-slot MTP state, mixed
  pass KV sync; greedy requests speculate, non-greedy fall back; block-40 KV
  snapshots restored from the state trailer, suffix extension re-runs only
  block 40; opt-in batched multi-sequence verify `GFX906_QWEN4_MTP_BATCH=1`). Works with the QSA
  indexer active (ctx > 2048 / long prompts): trunk verify rollback restores
  and replays indexer ring/pool state, and block-40 draft indexer state is
  snapshotted/replayed on rejects; measured 2.06x on a 3501-token repetitive
  prompt and 1.93x on a 2041-token prompt crossing the indexer threshold, both
  exact. Low-acceptance text adapts draft depth 4 -> 2 -> off after two
  `kept <= 1` rounds (p4080 random 16 tokens recovers 35.9 -> **59.0 tok/s**
  vs 61.9 non-MTP; repetitive prompt stays 121.8 tok/s, 1.97x; exact output).
  Rejected for non-greedy `--batch`/single runs and `--prefill-chunk` below
  `mtp_k` (plus serve chunk below max-batch).

## Build

```sh
make                    # kernel benches + r26_forward + r27_runner
make smoke              # one bounded launch per kernel vs CPU reference
make versions           # toolchain / arch flags
```

Model paths used below:

```sh
S=$HOME/Sw/models/Qwen4-ISTA
M=$S/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
N=$S/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf
A=$HOME/Sw/Strata-data/routing/qwen_iq3xxs_372pos.bin
```

## Correctness gates

```sh
# Whole-model/layer harness (549 checks, ~21 s):
./build/r26_forward $M $N \
  build/golden_qwen4_layer0.txt build/golden_qwen4_layer3.txt \
  build/golden_qwen4_layer0x10.txt build/golden_qwen4_layer1.txt \
  build/golden_qwen4_layer4.txt build/golden_qwen4_layer5.txt \
  build/golden_qwen4_layer1x10.txt build/golden_qwen4_head.txt \
  build/golden_qwen4_head10.txt build/golden_qwen4_indexer3.txt \
  build/golden_qwen4_attnctx.txt

# Runner logits gate:
./build/r27_runner $M $N --ctx 1024 --prefill-chunk 8 --device-ffn \
  --arena $A --no-gather --verify build/golden_qwen4_head10.txt
# expect: argmax 198, max |dlogit| 1.152e+00, KL 5.937e-03
```

## Runner

Single prompt + decode (greedy):

```sh
./build/r27_runner $M $N --ctx 1024 --prefill-chunk 256 --device-ffn \
  --arena $A --no-gather --prompt-file /tmp/fox.txt --tokens 32 --temp 0
```

MTP speculative decode (greedy, single sequence, needs `--prefill-chunk`):

```sh
./build/r27_runner $M $N --ctx 1024 --prefill-chunk 64 --device-ffn \
  --arena $A --no-gather --prompt-file /tmp/p240b.txt --tokens 32 --temp 0 --mtp 2
```

Multi-sequence chunked batch (`--prompt-file` can be repeated N times):

```sh
./build/r27_runner $M $N --ctx 2048 --batch 4 --prefill-chunk 64 \
  --device-ffn --arena $A --no-gather --prompt-file /tmp/p240b.txt --tokens 8 --temp 0
```

Persistent server (continuous batching, prefix cache, disk spill):

```sh
./build/r27_runner $M $N --ctx 2048 --prefill-chunk 256 --max-batch 4 \
  --device-ffn --arena $A --no-gather --serve 8086 --temp 0 \
  --cache-mem-mb 512 --cache-dir /tmp/q4cache
```

Endpoints: `GET /health`, `POST /completion`, `POST /v1/completions`.
Request fields: `prompt` or `ids`, `n_predict`/`max_tokens`,
`temperature`, `top_p`, `session`/`cache_key`.

Key flags:
- `--ctx N`, `--tokens N`, `--temp T`, `--top-p P`, `--ids a,b,...`
- `--device-ffn`, `--arena FILE`, `--arena-slabs N`, `--no-gather`
- `--prefill-chunk 2|4|8|16|32|64|128|256`, `--batch N` (1-4)
- `--serve PORT`, `--max-batch N`, `--cache-mem-mb MB`, `--cache-dir DIR`
- `--state-save-prompt FILE`, `--state-save FILE`, `--state-load FILE`
- `--mtp 2|4`, `--verify GOLDEN`, `--dump-logits FILE`, `--profile`, `--trace FILE`
- MTP env: `GFX906_QWEN4_MTP_BATCH=1` (batched verify; opt-in VRAM), `GFX906_QWEN4_EXACT_GEMV=1`
- GEMV log: `GFX906_QWEN4_GEMV_LOG=FILE` (per-launch shape log, now includes single-token `gemv_dev`)
- VRAM reserve: `GFX906_QWEN4_VRAM_RESERVE_MB=N` (default 1024 MB, minimum 256 MB)

## Layout

- `bench/r27_runner.hip` -- the inference engine + server.
- `bench/r26_forward.hip` -- layer/model verification harness.
- `include/gfx906-qwen4/` -- quant formats, attention/indexer, GDN, PLE, HC.
- `kernels/` -- layer and GEMV kernels.
- `MEASUREMENTS.md` -- measured rungs, gates, and rejected experiments.
- `PLAN.md` -- architecture, gates, and remaining work.
