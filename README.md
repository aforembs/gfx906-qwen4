# gfx906-qwen4

MoE inference engine for **AMD gfx906** (Radeon Pro VII, 16 GB) targeting
**Qwen4-35B-A3B** (`qwen4exp`: 40 hybrid GDN/attention blocks, 256 experts
top-8, PLE/engram, Q8 KV cache). `PLAN.md` is the design and gates;
`MEASUREMENTS.md` is every measured rung and rejected experiment (R1-R146);
`PREFILL.md` is the prefill/serving plan.

## Status (R146)

- **Correctness**: `r26_forward` checks the real GGUF forward pass against
  llama.cpp dumps (37 rungs, **549 checks**). Runner prompt gate:
  argmax **198**, max |dlogit| **1.152e+00**, KL **5.937e-03** nats.
- **Prefill**: chunked shared-state prefill, **~950 tok/s** on the 3664-token
  prompt at full expert residency (ctx 4096, chunk 256); repeated chunks
  64/128/256 produce bit-identical logits.
- **Decode**: device FFN + expert arena + hybrid residency; **~73 tok/s** at
  4K, ~67 at 128K/256K (model-dependent; full residency at 4K-32K).
- **Serving**: persistent HTTP server (`--serve`) with continuous batching
  (`--max-batch 4`), exact session prefix cache (RAM + optional disk spill),
  deferred snapshots, cross-session shared-prefix reuse, and mixed
  prefill+decode passes. Cached 3664-token extension: 3.957 s -> **0.215 s** wall.
- **Multi-sequence / batch**: `--batch N --prefill-chunk P` shares dense/MoE
  projections across sequences (~950 tok/s aggregate prefill, ~156 tok/s
  aggregate decode at batch 4 on short prompts); power-of-two schedules.
- **Speculative decode**: `--mtp 2` uses the model's own block-40 MTP head
  (Q4_K) with prompt KV capture, 2-token draft/verify, and rollback.
  Greedy output matches non-MTP bit-for-bit; measured **1.15-1.35x** decode
  speedup depending on prompt acceptance (rejected if not greedy or on
  server/batch paths).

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
- `--mtp 2`, `--verify GOLDEN`, `--dump-logits FILE`, `--profile`, `--trace FILE`

## Layout

- `bench/r27_runner.hip` -- the inference engine + server.
- `bench/r26_forward.hip` -- layer/model verification harness.
- `include/gfx906-qwen4/` -- quant formats, attention/indexer, GDN, PLE, HC.
- `kernels/` -- layer and GEMV kernels.
- `MEASUREMENTS.md` -- measured rungs, gates, and rejected experiments.
- `PLAN.md` -- architecture, gates, and remaining work.
