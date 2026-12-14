# gfx906-qwen4

An MoE inference engine for gfx906 (Radeon Pro VII, 60 CU, 16 GB) with 256K of
Q8 context, written for **Qwen4-35B-A3B** -- the model this box serves -- and its
larger sibling Qwen3.8-Flash-Next.  Both are `qwen4exp`: a hybrid of GDN layers
and indexer-gathered full-attention layers, 256/512 experts top-8/top-10.
`PLAN.md` is the design and the gates; `MEASUREMENTS.md` is every number it rests
on, with the experiment that produced it. Read the second one before changing a
kernel.  Inkling-2-Mini was dropped as a target on 2026-12-05 (R52); R1-R51 remain
its record.

No engine yet -- **the model runs correctly in the harness, not in a runner**, and PLAN.md's P1
runner is the next milestone (§7 there is the ordered short list: the KV cell's format, the
indexer top-k's exactness, then the runner, then prefill).  What exists is the kernel
bench, the harnesses that decide whether a kernel is worth keeping, the loader,
the tokenizer, and the decode path's phases (norm, attention, KV write, router,
experts, residual, sampler) with their numbers.  Since R58 there is also the thing
a phase table cannot give: **`bench/r26_forward.hip` computes a real layer from the
file's own bytes and checks it value by value against llama.cpp's own forward pass,
dumped at exact precision.  Both layer classes are covered: layer 0 (a GDN layer, 30 of
the 40) end to end, and layer 3 (the attention class, 10 of the 40) through its q/k/v,
its per-head norm, its partial rope, its output gate, and the KV write plus the attention
over a ten-cell cache -- and, since R63, the one thing a single-token dump cannot show: **ten tokens
through the recurrent path with the conv window and the delta-rule state carried from token to token,
twice (the dump's own qkvz and this engine's own Q8 GEMV), at 1e-06 on the chained arm's every
position, with a control arm that drops the window and is 4.79 off.  24 rungs, 227 checks, all
passing in 0.70 s** -- and since R64 rung 25 closes the layer: **the token embedding in, `l_last`
out, 28 launches with no dumped intermediate, 4.5e-03 of the reference** (4.8e-07 through the
attention half, exact on the router's top-8, and the 4.5e-03 is the expert packs' Q8_K-vs-Q8_0 floor,
which is the number a KL gate starts from) -- and R65 closes the other layer class the same way: **block 3
from `l_last-2` to `l_last-3`, ten tokens in order, each attended over the cells the engine's own writer
had written, 4e-03 of the reference** (1.6e-03 through the attention half, 2.4e-07 on the ffn mixer, the
routing set exact at 10/10) -- and R66 chains two layers, which needed the **engram insert** (`build_ple`
is not a gather: two BF16 projections repacked Q8, three grouped norms, a signed-sqrt gate and a dilated
depthwise conv) because layer 1 is the `ple.layers` layer: **1.8e-03 isolated, 4.3e-03 two layers deep**
-- the composition error does not compound, which is what makes a 40-layer KL gate plausible.  R67 then
crosses the layer classes: **block 3 -> block 4, ten tokens, state carried, 1.9e-02** -- block 3's
residual is 4.0e-03 (this engine's Q8 KV cell against the dump's f16 one, R75) and the recurrent layer
multiplies it by ~5x through its
norm, i.e. the chain is as good as its worst layer times the next one's amplification -- and R68 adds a
third link, **block 5 on block 4's own residual**: worst element 1.66e-02, the same as two links, so the
chain's error **saturates** at the worst-cached layer instead of compounding (4.3e-03 -> 1.9e-02 ->
1.7e-02).  That is what makes a 40-layer KL budget a cache-format problem, not a chain-length one.  R69 finally carries the
**engram's conv history** (4 taps × dilation 3 = 9 tokens of state) through layer 1 across ten tokens
(3.0e-04 on the conv), and R70 closes the top of the graph: the **LM head** — the final mixer is qwen4exp's
output norm (7.8e-08) and `output.weight` is 248320 rows — gives **1.7e-02 on the logits with the exact
argmax and the exact ordered top-5**.  **36 rungs, 545 checks** -- and the last rung is the model: forty blocks, ten tokens, embedding to logits,
**KL 9.127e-03 nats (1.317e-02 bits) at the last position with the exact argmax** on the current
reference file, against llama.cpp's own `result_output` from the same file -- **through the P1 gate
(0.01)**, which it missed by 1.3x until R76.  One token is 1.5e-03, so the growth was the **Q8 KV cell**
and nothing else; R75 measured that the reference's own dump holds an **f16** cache, that our Q8 **K** carries
3x the error of our Q8 **V**, and that a 64-value rotation on both is **2.3x for zero bytes** -- R76
put it in, and that is what took the KL through the gate.  R72 then puts the indexer at a **rejecting** context -- 3921 cells, 980 pools, 512 kept -- where
**the exact selection is llama.cpp's 512 of 512** and the GPU top-k (`launch_qsa_topk`) is exact against
it too since R84 (0 of 512 at zero tolerance: the boundary bin is ranked by score instead of taken in
arrival order, for one extra launch).  Most of what it checks is at float
rounding (1e-07), the PLE gather, the delta rule's
returned state, the grouped RMSNorms, the router's sigmoid and the attention gate
**bit-identical**, the projections to 1e-06, and the only large numbers in the table are
the ones that are not kernels: the expert path's **Q8_0-vs-Q8_K activation** difference
(0.5%) and the BF16/F32 dense rows the engine repacks to Q8 (2e-03).  That harness
found seven real bugs (a 3-of-4-lane quad sum in the hyper-connection mix, the conv
weight read transposed, host code writing device memory, the injection indexed per
element instead of per stream, a union slot passed as its own activation row, `iq4xs_block.d`
declared `uint16_t`, and a swapped `launch_head_rmsnorm(x, w, out)` that wrote into the residual), one
layout the file disagreed with our documentation about (the mixer's fused 260-row
`hc_*_down_inject`), two measurement floors (the dump's own printf precision, and `LLAMA_DEBUG_N`
truncating a tensor silently -- 248320 logits need `N=300000`) and one number for the KL gate to be
measured against.  At Qwen4's own geometry, on the
expert packs that file ships, those phases come to **195.1-197.8 us/layer and
110-111 tok/s** at 256K once the token is counted as *two* layer classes -- 30
recurrent at 209-214 us and 10 attention at 200-212 us, with the GDN step priced on
a cold state (R52-R54) -- and **~95 tok/s** once the indexer is added
(R55/R57: 0.84 ms/token at 256K, 1.93 at 1M, after a 3x on the scan's layout and another on the
top-k's launches), and the PLE layer adds 0.04 ms on one layer of the 40 (R56).  A phase sum, not an
engine -- **every phase of a Qwen4 token now has a measured kernel**, and since R58 the real model is *verified*
against the reference forward rather than only against our own CPU reference -- since R71 as a whole
model, forty blocks, with a KL.  What is missing is the runner that issues them.

## Build and run

```sh
make                 # bench/*.hip -> build/   (~45 s: r3_focus carries the ablation arms)
make smoke           # one bounded launch per kernel, every arm vs a CPU reference
make log             # full sweep -> build/r1_dot.log   (one run per arm: use it to spot
                     # a regression, not to quote a number)
make versions        # hipcc/arch/flags the numbers were taken with

python3 tools/sweep.py 6144 2560 8 2 10 11    # the numbers in MEASUREMENTS.md:
                     # repeats per block cap, min of 3, one line per variant
./build/r6_layer 2304 1024 48 300             # one layer's phase breakdown (R10)
./build/r6_layer --qwen4 --ctx 256k 2048 2051 41 30
                     # Qwen4-35B-A3B at its own geometry (R52-R54): 195.1-197.8 us/layer on the
                     # packs the file ships (IQ3_S gate|up, Q4_K down), 30 GDN + 10 attention
                     # classes -> 110-111 tok/s, 256K ctx
./build/r23_gdn 30 200       # the gated delta-net step alone (R54): 2.10 MB of fp32 state per
                     # layer, 12.6 us cold / 8.8 warm, five kernels each checked against
                     # llama.cpp's recurrence and an ablation ladder that splits stream from ALU
S=$HOME/Sw/models/Qwen4-ISTA
./build/r26_forward $S/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
                    $S/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
                    build/golden_qwen4_layer0.txt
                     # **R76 (2026-12-08): 545 of 545.**  R74 got the 95 failures back to green by
                     # measuring the dump's floor; R76 put the KV cell's 64-value rotation in, which
                     # took the model's KL to 9.13e-3, through P1's gate.  The reference
                     # file changed to GSQ-RCO IQ3_XXS and every golden here was re-dumped from it (the
                     # old set is archived in build/ref-UD-Q3_K_XL/).  What R73 could not know is that
                     # the new file's dense tensors are no longer Q8_0, so llama.cpp no longer quantises
                     # this engine's activations the same way: a `vs the dump` check on a Q4_K/Q5_K/
                     # Q6_K/IQ4_XS weight has a measured floor of 1.0e-2..1.4e-2 that no kernel change
                     # removes, and those tolerances are measured values now (R74; tools/repack_floor.py
                     # reproduces them).  The kernel-level arms -- `vs dot_*_ref` -- are still 1e-5.
                     # **layer 0 of the real model against llama.cpp's own forward pass** (R58): the PLE
                     # gather, the hyper-connection mix, the two Q8_0 projections, gate/beta, conv+silu,
                     # the q/k L2 norms, the delta rule and its state, the gated RMSNorm, the mixer's
                     # low-rank tail, the combine and the grouped norm, the router, 8 of 256 routed
                     # experts (the shipped IQ3_S/Q4_K blocks, staged per slab), the shared expert and
                     # the layer's output residual -- 18 rungs, 68 checks (R58-R60), 0.38 s, each
                     # fed the dump's own input tensor so a failure names one kernel.  No tuning, no GPU/CPU question
./build/r26_forward $S/...-00001-of-00002.gguf $S/...-00002-of-00002.gguf \
                    build/golden_qwen4_layer0.txt build/golden_qwen4_layer3.txt
                     # the attention layer class too (block 3, a ten-token prompt: the rope is not the
                     # identity and the cache has ten cells): q/k/v, the per-head RMSNorm with a
                     # broadcast gamma, the partial NEOX rope over 64 of 256 values at pos 9, the
                     # indexer's projections, the output gate, the out projection, and the KV write
                     # plus attention over the cells it wrote -- 23 rungs, 105 checks (R61/R62)
./build/r26_forward $S/...-00001-of-00002.gguf $S/...-00002-of-00002.gguf \
                    build/golden_qwen4_layer0.txt build/golden_qwen4_layer3.txt \
                    build/golden_qwen4_layer0x10.txt
                     # and the same ten-token prompt through *layer 0* with the recurrent state carried
                     # (R63): conv window + delta-rule state carried across ten tokens, checked at every
                     # position against the dump, twice (the dump's own qkvz and our Q8 GEMV from
                     # hc_mixed), plus a control arm that drops the window -- 227 checks, 0.70 s
./build/r26_forward $S/...-00001-of-00002.gguf $S/...-00002-of-00002.gguf \
                    build/golden_qwen4_layer0.txt \
                    build/golden_qwen4_layer1.txt    # + layer 1 and its engram insert (R66)
                     # **the layer as one function** (R64, always runs, no extra dump): the token
                     # embedding in, l_last out, 28 launches and 5 host elementwise ops, no dumped
                     # intermediate -- hc_mixed 4.8e-07, hc_combine 8.2e-06, the router's own top-8
                     # exact, ffn_out 4.1e-03 and l_last 4.5e-03 (the Q8_K/Q8_0 expert floor)
# everything, which is the state this document describes -- 36 rungs, 545 checks, 21 s:
./build/r26_forward $S/...-00001-of-00002.gguf $S/...-00002-of-00002.gguf \
                    build/golden_qwen4_layer0.txt   build/golden_qwen4_layer3.txt \
                    build/golden_qwen4_layer0x10.txt build/golden_qwen4_layer1.txt \
                    build/golden_qwen4_layer4.txt   build/golden_qwen4_layer5.txt \
                    build/golden_qwen4_layer1x10.txt build/golden_qwen4_head.txt \
                    build/golden_qwen4_head10.txt   build/golden_qwen4_indexer3.txt
                     # argument 4 (layer 3) adds the attention class (R61/R62/R65) and each argument
                     # after it adds, in order: layer 0 across ten tokens with its state carried (R63),
                     # layer 1 and the engram insert (R66), the chain block 3 -> block 4 (R67), block 5
                     # chained on that (R68), layer 1 with the engram's conv history (R69), the LM head
                     # (R70), the **whole model** -- forty blocks, ten tokens, KL 9.127e-03 nats, argmax
                     # exact (R71/R76) -- and the **indexer's selection** at 3921 cells (R72).  A rung only
                     # runs if the golden that feeds it was given, so the short command above is the
                     # fast arm (211 checks, 1.1 s).  The harness's own header documents the ten dump
                     # commands that produce these goldens.
./build/r27_runner $S/...-00001-of-00002.gguf $S/ngram/...-ngram-Q8_0.gguf \
    --prompt 'The quick brown fox jumps over the lazy dog.' --tokens 8 --ctx 512 --profile
                     # **the engine** (R78/R80/R116/R125/R126/R132): prefill ~700 tok/s on the
                     # 274-token prompt at --prefill-chunk 256 (0.388-0.392 s; R126's 304-308 at
                     # 4096 tokens, chunk 32, was the last full-prompt baseline before R127-R132),
                     # decode 73 at 4K / 67 at 128K and 256K; GFX906_QWEN4_EXACT_GEMV=1 runs the
                     # exact GEMV arms (bit-identical chunked prefill), the default takes the depth arm;
                     # GFX906_QWEN4_NO_ATTN_NT / GFX906_QWEN4_NO_STACK_ATTN restore the per-token attention pair and
                     # the per-token Hadamard/gate/pack (R120's two arms);
                     # GFX906_QWEN4_NO_LPR8 restores the 32-lane expert `down` grouping (KL 8.997e-03, 190)
                     # **23.0 tok/s at 4K with the expert arena -- one warm
                     # run writes the profile (--dump-routing), the next loads it (--arena).  --verify
                     # GOLDEN re-checks the ten-token prompt against rung 34's own golden: argmax 198,
                     # max |dlogit| 1.152e+00 and KL 5.937e-03 after R131b/R132 device PLE + mapped GDN
                     # LPR8 (earlier arms 1.257e-02 / 9.064e-03; the golden itself is 9.127e-03
                     # away).  --prefill-chunk accepts 2|4|8|16|32|64|128|256.  --margins shows how many expert picks are near-ties
./build/r35_group 256 8 100     # is the union's re-issue worth a grouped kernel?  No (R126): the grouped
                     # arm reads 36% fewer DRAM bytes and takes 1.4-1.7x longer, because the shipped union
                     # already issues 115 MB in 205 us -- 556 GB/s of issued bytes, 55-63% of it from L2
./build/r28_union 8 200      # the MoE union GEMV at top-8, on the runner's own two shapes: 64 experts packed
                     # (28.8 MB, so the sweep reads cold slabs), rows/iteration x block-cap swept, every
                     # arm diffed against dot_iq3s_q8_ref.  gate|up is at 256 GB/s and the launcher's own
                     # 16-working-block grid is the fastest of nine; down is 1.20x off with rows/iter 1 (R85)
./build/r29_batch            # what batching buys, shape by shape: the same weight block read once for BATCH
                     # activation rows, checked exact against the single-row arm.  BATCH 2 is 1.7-1.9x the
                     # per-token throughput on every shape; BATCH 4 reaches 2.0-2.7x on the large ones and
                     # collapses on the 512-row shared expert; BATCH 8 spills everywhere.  It also found two
                     # silent kernel bugs: the narrow arm ignored BATCH (wrote one row, garbage in the rest)
                     # and a deep launch over 64 KB of LDS staged nothing at all (R103)
./build/r30_levers     # prices the token's tail (R106): the small kernels of a step (packs at three sizes,
                     # hc_norm/hc_post/hc_tail) one launch vs four streams -- which separates a fixed launch
                     # cost from a launch that cannot fill 60 CUs, and the answer is the former (four packs on
                     # four streams take as long as four on one; one ntok=4 launch costs one launch, 3.4x).
                     # Then the dense GEMVs on pairs of *different* shapes from the file: 1.49-2.52x on two
                     # streams, and 1.00x on the head, which already runs at 716 GB/s.  R107 then built the
                     # fusion this suggested (mixer tail + pack, one launch, bit-identical) and measured it
                     # at 63.3 vs 63.2 tok/s -- dependent kernels cannot be fused for time, only independent
                     # work can be put in one grid, so the tail's answer is batching, not fusion.  Part D
                     # (R108) then compares the three GEMV arms the dispatcher chooses between: they are
                     # bit-identical on every shape, `soa2` is half the speed (correctly dead), and `deep`
                     # is 1.20x at 256 rows / 1.06x at 512 but 0.83x at 2048 -- which is now the dispatch
./build/r31_tile      # the dense half of prefill at depth (R115): the shipped deep arm at BATCH 1/4/8/16
                     # against a K-sliced tile (staging per row group) and a rows-per-wave arm, every
                     # arm diffed against the single-row one -- the answer is that the 64-lane reduction,
                     # not the weight bytes, is what depth 8 pays for
./build/r33_depth     # the dense arm against depth (R116): the shipped exact walk at 256/512/1024
                     # threads against the 16-lanes-a-row (LPR) arms and a split-K family, on the five
                     # shapes the prefill half ends in -- LPR16 at 512 threads is 2.2x on the head at
                     # depth 16, split-K is worse at every depth, and the tables are per *token* so a
                     # chunk is the row a caller wants
./build/r32_deep      # one knob at a time on the deep arm (R115): token-loop unroll, launch bounds, LDS
                     # stride, and a mode decomposition (weights only / LDS only / no reduction) that
                     # prices the reduction at 2.13x on the head; also the LPR<64 arms that recover it
                     # at the cost of reassociating the sum
./build/r27_quad       # three ways to sum a 4-lane group, and which one is a sum (R58): the three-term
                     # `v + xor(v,1) + xor(v,2)` form adds three lanes and says nothing about it
ln -sfn ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf $S/...-00002-of-00002.gguf
                     # llama.cpp will not load the model without this: the PLE/ngram file *is* GGUF
                     # shard 1 of 2 (`split.no = 1`), and the loader wants the seconds hard-coded in the
                     # first shard's name.  Without the link it dies with "failed to open GGUF file
                     # '...-00002-of-00002.gguf'", which looks like a missing download and is not (R90)
LLAMA_DEBUG_N=8192 LLAMA_DEBUG_PREC=1 LLAMA_DEBUG_FILTER='ple_embd;hc_.*-0;...' \
  llama-eval-callback -m $S/...-00001-of-00002.gguf -p Hello -n 1 -ngl 0 > /tmp/dump.log
python3 tools/golden_extract.py /tmp/dump.log > build/golden_qwen4_layer0.txt
                     # regenerate the golden (LLAMA_DEBUG_PREC is not optional: %12.4f cannot check a
                     # normalisation -- see R58); python3 tools/golden_probe.py diagnoses a rung in
                     # numpy, on the dump alone, with no GPU involved
LLAMA_DEBUG_N=8192 LLAMA_DEBUG_PREC=1 \
  LLAMA_DEBUG_FILTER='indexer_q-3;indexer_k-3;indexer_top_k-3' \
  llama-eval-callback -m $S/...-00001-of-00002.gguf -f <3080-word prompt> -n 1 -ngl 0 -t 32 \
                      -b 4096 -ub 4096 -c 4096 > /tmp/dumpidx.log          # 524 MB, tens of minutes
python3 tools/golden_extract.py /tmp/dumpidx.log 'indexer_q-3,indexer_k-3,indexer_top_k-3' > /tmp/gidx
python3 tools/golden_slice.py /tmp/gidx build/golden_qwen4_indexer3.txt 'indexer_q-3:3920'
                     # the indexer golden (R72): `-b/-ub/-c 4096` because the default ubatch is 2048 and
                     # get_sub_batch aborts on a longer prompt; the slice keeps the last token's 4 heads
                     # of q out of a {128,4,3921,1} tensor (13 MB instead of 60 MB).  LLAMA_DEBUG_N caps
                     # values *per tensor*, silently -- 248320 logits need N=300000
./build/r24_qsa 262144 30    # the QSA indexer at the context the file declares (R55): the scan
                     # reads every pooled key on every step -- 67 MB per layer at 1M,
                     # 1.93 ms per token, 30x the gathered attention it selects
./build/r25_ple 2048 1 100   # the n-gram table (R56): 16 random rows out of 21.76 GB -- 7.6 us a
                     # token at batch 1, 0.11 us batched.  R56 measured the previous file's IQ4_NL
                     # table (72 B rows); the current file ships it at Q8_0 (136 B rows) and both arms
                     # are in ple.hpp, chosen from the tensor (R73) -- rung 1 of r26 is bit-exact
./build/r6_layer 2560 2051 48 100 --qwen      # the same at the file's own geometry -- Qwen3.8's
                     # 24 q / 2 kv x 256, 512 experts top-10, 248320 vocab -- which is the
                     # first Qwen-sized projection: 67.1 tok/s at the indexer's cell budget,
                     # every phase the file names counted (R41-R43)
./build/r6_layer --ctx 64k|128k|256k          # the same layer at a named context, plus
                     # what a token costs in KV there, for both models (R12)
python3 tools/roofline.py --ctx 64k,128k,256k # the memory plan at the same three sizes
./build/r11_iq 2560 640 60                    # the expert pack the model ships: IQ4_NL down,
                     # 20 blocks -- both decode arms, both lanes-per-row arms, CPU-checked (R21/R22)
./build/r11_iq 640 2560 60                    # the same for a gate|up projection (80 blocks)
./build/r12_q20 2560 640 60                   # Q2_0 vs IQ4_NL on that same projection: the
                     # file ships it in both packs, 30 layers as Q2_0 and 18 as IQ4_NL (R23)
./build/r13_iq3 640 2560 40                   # the gate|up codebook family against a Q8 repack and
                     # IQ4_NL: 2.78x fewer bytes, 4-16% slower (R24)
./build/r14_iq2 640 2560 40                   # the family's smallest member: 4.12x fewer bytes than
                     # a Q8 repack *and* 1.16x faster, the best format measured (R25)
./build/r15_iq3s 640 2560 30                  # the whole family side by side, including IQ3_S, the
                     # largest share of the shipped gate|up bytes (R29)
./build/r16_loader                            # real model bytes: BF16 router, in-place IQ3_S gate,
                     # Q6_K projection, all checked against the file's own data (R32)
./build/r17_dense                            # the dense load path: every decoder diffed against
                     # llama.cpp's dequantize_row_* on real rows, Q4_K read in place, and the
                     # whole 4.12 GB dense set timed at 1..32 threads (R33; needs $(LLAMACPP))
./build/r18_wide                             # the rows no launcher could run: K=6144 and K=10240
                     # (29% of the dense bytes) through the split-K path, the new deep kernel
                     # and deep+split, all on real tensors (R34)
./build/r19_kv 1024 48                       # the KV write: one cell per launch vs 48 in one, the
                     # byte-store and 16-byte-store writers side by side, the host fill it replaces,
                     # and a write->attention round trip that has to agree with CPU attention on the
                     # written bytes (R35, R48).  `--qwen` is the file's own geometry (12 slots,
                     # 2 kv heads x 256, a 1088 B cell)
./build/r22_narrow                           # rows shorter than a wave: K=320 and K=640 at 1, 2 and 4
                     # rows per wave -- 229 -> 596-607 GB/s at K=320 (R43)
./build/r20_router --nexp 512               # the router and its top-k as one op: the butterfly, the
                     # ballot, the fused last-block variant, interleaved so the clock cannot
                     # decide the winner (R39)
./build/gfx906-qwen4-tokenize -m MODEL -p "text" --ids   # the tokenizer (R36)
python3 tools/tok_diff.py                # the same prompts through llama-tokenize, ids compared
                                         # exactly: 28/28 (R36)
```

Toolchain the numbers come from: hipcc 7.2.53211-3d9ef42 (ROCm 7.2), gfx906,
`-O3 -Wno-deprecated-declarations`. gfx906 is unofficial in ROCm 7.2 (R5), so
re-run `make smoke` before believing any timing after a toolchain change.

## Map

| path | what it is |
| --- | --- |
| `include/gfx906-qwen4/q8.hpp` | Q8_0 block formats (GGUF 34-byte and the kernel-native SoA repack) |
| `include/gfx906-qwen4/gguf.hpp` | GGUF v2/v3 reader: header, the metadata a loader needs, tensor infos, per-quant byte sizes -- never reads the data section (R19) -- and, opted in, the tokenizer tables into flat blobs (`GgufVocab`, R36) |
| `include/gfx906-qwen4/arena.hpp` | the expert arena: slot pool, per-layer cap, profile seed, heat eviction, counters -- owns no memory (R17) |
| `include/gfx906-qwen4/loader.hpp` | the runner's first quarter: mmap a GGUF shard, hand out tensor data, dequantise the dense formats the kernels cannot read in place (BF16, F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS -- every one diffed against llama.cpp's decoders on real bytes), say which formats are read in place instead, and run the dequantise+pack loop on the box's 16-thread load path (R32/R33) |
| `include/gfx906-qwen4/iq.hpp` | IQ4_NL read in place, **and since R71 IQ4_XS** (136-byte blocks, the same 16-entry table with a 6-bit sub-scale per 32 values -- the format Qwen4's blk.24..39 ship for their expert gate\|up, which the whole-model rung found by producing NaN at exactly layer 24 and nowhere else): 18-byte and 136-byte blocks, the 16-entry table, reference dot, and two GEMV decode arms -- `V_PERM_B32` on the table in registers plus `sdot4` (the one that wins, R21) and the LDS gather it replaced (kept as the counter-example); both with a MoE union and lanes-per-row 32/64 (R22) |
| `include/gfx906-qwen4/q20.hpp` | `block_q2_0` read in place (the other half of the expert down projection): 18-byte blocks, the 256-entry byte->int8x4 table built in LDS, a batch-1 GEMV and the MoE union at lanes-per-row 32/64 (R23) |
| `include/gfx906-qwen4/iq3xxs.hpp` | IQ3_XXS read in place -- the representative of the gate|up codebook family: 98-byte blocks, the 1 KB grid and the 128-entry sign table in LDS, a batch-1 GEMV and the MoE union at lanes-per-row 32/64 (R24) |
| `include/gfx906-qwen4/iq2xs.hpp` | IQ2_XS read in place: 74-byte blocks, one 16-bit word per 8 values carrying a 9-bit grid index and 7 sign bits, a 512-entry grid as two dword halves in LDS (R30).  Templated on the block layout (`iq2xs_block4`/`iq2xs_block8`, padded so the index words are dword/qword-aligned) and on the grid's LDS stride (R49, which refuted three explanations), on an ablation ladder inside the
inner dot, and on `SOA`: `iq2xs_q72` (72 B of qword-aligned index words) plus a row-major scale-byte
array, bit-identical to the ggml layout and 1.25x on the union, because one byte load per sub-block was
44% of the kernel (R50); also on a split LDS sign table and on reading a whole grid entry in one 64-bit
load, both bit-identical and both worth nothing, which is how the bank-conflict theory died (R51) |
| `include/gfx906-qwen4/iq2s.hpp` | IQ2_S read in place: 82-byte blocks, a 10-bit index (2 bits from `qh`), a full sign byte per 8 values, a 1024-entry grid as two dword halves (R30) |
| `include/gfx906-qwen4/iq3s.hpp` | IQ3_S read in place -- the largest share of the gate|up bytes: 110-byte blocks, a 2 KB grid with a 9th index bit from `qh`, the raw 8-bit sign table, a batch-1 GEMV and the MoE union at lanes-per-row 32/64 (R29) |
| `include/gfx906-qwen4/iq2xxs.hpp` | IQ2_XXS read in place -- the smallest expert pack (0.2578 B/value) and the fastest format measured: 66-byte blocks, an 8-value grid entry per lookup, the grid and sign tables in LDS, a batch-1 GEMV and the MoE union at lanes-per-row 32/64 (R25) |
| `include/gfx906-qwen4/q4k.hpp` | `block_q4_K` read in place: host reference, a batch-1 GEMV and the MoE union on Q4_K -- **Qwen4's down pack**, and since R53 the union's best arm: `k_gemv_moe_union_q4k_narrow<SLOTS, LPR>` puts 16 lanes on a K=512 row and four rows in a wave, **14.3 us for 4.6 MB (330 GB/s) against the 64-lane arm's 40.0 (118)**, bit-identical, via `launch_gemv_moe_union_q4k_any` -- and the format R16 benchmarked and R19 disproved; its 3-slot variant spilling is the register-file lesson.  R52 fixed its host packer's 6-bit scale/min encoding (sub-blocks 4-7 decoded to 15 instead of 63) |
| `include/gfx906-qwen4/tokenizer.hpp` | the tokenizer: GPT-2 byte encoder, llama.cpp's qwen35 pre-tokenizer as a scanner, BPE as a (rank, left) priority queue, special tokens matched literally, and decode -- all in raw byte space so `id_of` stays unambiguous (R36) |
| `include/gfx906-qwen4/unicode_class.hpp` | generated (by `tools/gen_unicode_class.py`) tables for `\p{L}`, `\p{M}`, `\p{N}` and the Unicode White_Space property, 1142 ranges (R36) |
| `include/gfx906-qwen4/gdn.hpp` | the gated delta-net step -- **30 of Qwen4's 40 trunk layers, written and verified in R54**: conv+silu, qk L2 norm, gate/beta, the step (32 lanes per 128-value state row, 8 rows a block), gated RMSNorm, and the CPU references each is checked against.  The 2.10 MB fp32 state per layer is the kernel: 590 GB/s read+write warm, 335 cold, and the arithmetic is 19% of the time |
| `include/gfx906-qwen4/qsa.hpp` | the QSA indexer -- **the phase whose cost grows with context** (R55): the scan over every pooled key block (`k_qsa_score`, verified to 2.4e-07, **384-440 GB/s** -- 3x over its first layout, which spent 12 shuffles on 32 bytes of key), a top-512 selection by two-round histogram plus an exact ranking of the boundary bin (**31-36 us a layer** after R57 fused ten launches into six and R84 added the ranking launch, **exact by (score desc, index asc)** -- 0 of 512 ids differ from the CPU reference at 16k/64k/256k/1M, where the pre-R84 emit differed in 107-511 of 512 on tie-dense scores), and the block->cell expansion (verified cell for cell).  67 MB per layer at 1M against 22.3 MB of gathered attention |
| `include/gfx906-qwen4/attn.hpp` | the attention layer's two elementwise kernels (R61): `k_head_rmsnorm` -- a per-head RMSNorm whose gamma is **broadcast** over the heads (`build_norm` on a 4-D tensor), one wave per (token, head) -- and `k_rope_neox`, the **partial** NEOX rotation of the first 64 of each head's 256 values with `theta_j = pos * freq_base^(-2j/64)` accumulated iteratively in float the way ggml's `ggml_rope_cache_init` does it, base 1e7 from the file.  `qwen4exp` is `LLAMA_ROPE_TYPE_IMROPE`, whose four sections turn out to be a **no-op for text** (all four position components are the same number), so the whole interface is one `pos`.  Both are checked against layer 3's dump at 1.2e-07 and 1.8e-07, and the rope is checked *at position 1* -- at position 0 it is the identity and a rung that cannot fail is not a rung |
| `include/gfx906-qwen4/hc.hpp` | the hyper-connections -- **four parallel residual streams, the mix that collapses them, the scatter that adds a block back** (R58/R59): `k_hc_pre` is the gated 4-stream mean (one wave per 16 elements, a quad *butterfly*, so one element's four streams cost two exchanges), `k_hc_post` the `2*sigmoid(inject[h])` scatter (**one weight per stream**, not per element -- R59), `k_hc_norm` the grouped RMSNorm that reduces over one stream at a time, and three CPU references.  Rungs 2 and 11-13 of r26_forward run all of it against the model's own dump (bit-exact on the norm, 4.8e-07 on the whole chained mix, 6e-08 on the combine); the first version of the butterfly was a 3-of-4-lane sum and every number it made was plausible |
| `include/gfx906-qwen4/ple.hpp` | the per-layer n-gram table (Qwen4's "engram"), **written in R56**: the hash (16 64-bit mul/xor/mod chains a token, 0 of 1024 indices differ from the reference including the EOS-cut rule), the IQ4_NL gather (16 rows of 72 B out of **11.52 GB**, bit-exact), and the CPU references both are checked against.  It is a latency phase: an 8 MB table costs what a 2 GB one does, 110 ns a token batched, 1.6 ms if it came off the SSD -- and it **stays on the SSD, mmap'd and unpinned**, because bringing 21.76 GB into RAM would evict the expert slabs to serve 2176 B a token (PLAN §3.8, decision 2026-12-08).  **The current reference ships this table at Q8_0 (21.76 GB, rows of 136 B) and `launch_ple_gather_typed` picks the arm from the tensor (R73) -- rung 1 of r26 is 0.00e+00 against the dump** |
| `include/gfx906-qwen4/ctx.hpp` | the context switch: 64k / 128k / 256k, KV per cell in **both formats** (the engine's fp16 and this engine's Q8 -- Qwen is 1088 B/cell packed against 2102 fp16, R45), the per-step working set and the resident set, for both models |
| `kernels/q8_gemv.hip` | every GEMV variant plus the arithmetic-ceiling probes: header comment is the hang post-mortem, then one block per experiment. Its `k_gemv_q8s_deep` is the one that reads rows longer than 128 Q8 blocks (K 6144/10240) at 602-632 GB/s, one row per wave, with `launch_gemv_soa_any` as the entry point a runner calls for any K (R34, R37) |
| `bench/r1_dot.hip` | weight layouts, batch arms, split-K, `--smoke` reference check |
| `bench/r2_moe.hip` | expert union vs per-expert, combine vs atomics vs folded residual |
| `bench/r3_focus.hip` | one shape, one variant, profiler-friendly; `variant` selects v0/v2/v3/v5/v6/v7 and the row-lane splits, 60-63 are the v7 ablation arms (reduction / LDS / weight loads off, for timing the pieces) |
| `bench/r5_pattern.hip` | GB/s of the two candidate weight layouts, no arithmetic |
| `kernels/layer.hip` | the decode path that is not a GEMV: rmsnorm+quantise -- `k_rmsnorm_q8` (one
  wave per token, the reference), `k_rmsnorm_q8_block` (one **block** per token, two lanes per
  32-value block, 1.45-1.50x with identical packed bytes, R46) and `k_rmsnorm_q8_add_block` (the
  residual add folded in: `xout = a + res`, then the norm of it, with each lane's 16 sums kept in
  registers across the barrier -- 1.14-1.17x over the interleaved pair, R47) plus their launchers,
  which pick the thread count and pass count by `nblk`, the Q8 KV write (`k_kv_write` / `k_kv_write_jobs`, R35, and `k_kv_write_vec` /
  `k_kv_write_jobs_vec` -- `kv_pack_block` with two 16-byte stores instead of 32 byte stores, 1.7-1.9x
  per cell and 3.3-3.9x batched with bit-identical bytes, R48), Q8 GQA attention, the router (`launch_router`: ballot top-k, fused into the GEMV above 256 experts, R39), residual add, sampler. Attention carries its counter-examples as arms -- the grouped-head rewrite and Q-in-registers both lost, and `ABL` ablates the V read and the QK dot (R27) |
| `bench/r10_gguf.hip` | opens real GGUFs and prints blocks/experts/quants/bytes plus a layout check; agrees with gguf-py on all three files on this disk (R19) |
| `bench/r11_iq.hip` | IQ4_NL vs Q4_K vs Q8 on the same rows and bytes: the three packs, CPU references, both decode arms and both lanes-per-row arms, on the three shapes the real GGUF has (R21, R22) |
| `bench/r12_q20.hip` | Q2_0 vs IQ4_NL vs Q8 on the same rows and K -- the model's only clean A/B, since its 48 expert down tensors ship in two packs on one shape (R23) |
| `bench/r13_iq3.hip` | IQ3_XXS vs IQ4_NL vs Q8: what the codebook family the gate|up projections ship costs per byte and per token (R24) |
| `bench/r14_iq2.hip` | IQ2_XXS vs IQ3_XXS vs IQ4_NL vs Q8: why decode time is not monotone in bits, and what the gate|up projections cost per token (R25) |
| `bench/r15_iq3s.hip` | every shipped expert format on one shape -- IQ2_S, IQ2_XS, IQ3_S, IQ2_XXS, IQ3_XXS, IQ4_NL against the Q8 repack, which is the table `tools/expert_plan.py --packs` is built from (R29, R30).  Its last block is the
IQ2_XS inquiry: three layouts (74 B word / 76 B dword / 80 B qword index loads) x two grid strides, a
uniform-random index stream and a uniform-index control, plus IQ2_XXS measured with its grid padded to
4 KB and 8 KB -- all bit-identical to the shipped layout, all refuting an explanation (R49) -- and then
the ablation ladder that found it: seventeen arms deleting or re-placing one thing each in `dot32_iq2xs`
and `dot32_iq2xxs` -- the scale byte load and its arithmetic separately, `negate4`'s ALU alone, the sign and
grid lookups at lane-invariant addresses, a conflict-free split sign table and a 64-bit grid read as
bit-identical controls -- plus a device-side scale patterner, `k_repack_iq2xs_soa`, and the differing-element
count that turns "MISMATCH" into a diagnosis (R50, R51) |
| `bench/r17_dense.hip` | the dense load path on real bytes: the 1079 dense tensors in three buckets (read in place / dequantised at load / missing a decoder), every decoder diffed against llama.cpp's `dequantize_row_*` (linked in from `bench/ggml_ref.c` + `$(LLAMACPP)/ggml/src/ggml-quants.c`), Q4_K through its kernel in place, and dequantise+pack timed at 1..32 threads with a dequantise-only / pack-only ablation (R33) |
| `bench/r6_layer.hip` (graph arm) | R40 lives here: the layer's 9 chosen launches are issued twice, once dispatched and once as one HIP graph, with the output checked against itself and a second arm measuring 16 two-microsecond kernels as a proxy for the dispatch floor.  R46 added `timeit_vs`, which alternates the two arms in batches (R47 uses it to price a fold: adding row times overstates a two-launch sequence by ~0.7 us, because consecutive launches overlap their ramps) -- back-to-back arms measured the same graph as 60 us slower in one log and 32 us faster in another, and interleaved the answer is 0.0-0.4 us |
| `bench/r23_gdn.hip` | the GDN step: five phases against their CPU references, an ablation ladder that needed a *live-store* twin because the first arm's store was dead code (R50's lesson again), a 30-state cold walk because one layer's 2.10 MB fits the 8 MB L2 (474 vs 333 GB/s), and a rows-per-block sweep (R54) |
| `bench/r24_qsa.hip` | the indexer at 16k/65k/262k pooled blocks: the scan against its reference, a host simulation of the selection algorithm next to the device's (which is how two of its three bugs were found), the top-k against `qsa_topk_ref` **as a set, index for index** -- the check that went to zero when R84 ranked the boundary bin instead of taking it in arrival order -- and the expand (R55) |
| `bench/r25_ple.hip` | the n-gram table: the hash against its reference with the EOS cut derived independently, the gather bit-exact on the same bytes, and a sweep over table size (8 MB -> 2 GB) and batch (1 -> 32 tokens) that separates launch latency from memory latency (R56) |
| `bench/r26_forward.hip` | **the correctness harness**: the real shard's layers, rung by rung, against llama.cpp's own forward pass -- layer 0 (GDN) from the prompt "Hello" (R58-R60), and layer 3 (attention) from a ten-token prompt (R61/R62), longer than one token because at one token the rope is the identity and the cache holds one cell.  Each rung is fed the dump's own input tensor, so a mismatch names one kernel; the GEMV rungs are *also* checked against `dot_q8_soa_ref`/`dot_iq3s_q8_ref`/`dot_q4k_q8_ref` over the identical bytes, which separates "the kernel is wrong" from "the engine quantises".  Then, from a second ten-token dump of the same prompt through *layer 0* (R63), **ten tokens with the conv window and the delta-rule state carried** -- conv+silu, gate/beta, the delta rule and the gated norm issued ten times in a row, checked at every position twice (the dump's own qkvz, and this engine's Q8 GEMV from the dump's hc_mixed), plus a control arm that zeroes the window and is 4.79 off.  Plus, from the always-present one-token golden, **the layer as one function** (R64): the embedding in, `l_last` out, 28 launches and five host ops, no dumped intermediate -- 4.8e-07 on `hc_mixed`, 6.6e-07 on the whole GDN block, exact on the router's own top-8, 4.1e-03 on `ffn_out` and **4.5e-03 on `l_last`**, the per-layer composition error and the number a KL gate starts from; and from the layer-3 dump, **the attention layer as one function** (R65) -- `l_last-2` to `l_last-3`, ten tokens, each attending over the cells written before it: 2.4e-07 on the mixer, 8.9e-08 on the gate, 4.99e-03 at `attn_pregate` (this engine's Q8 cell against the dump's f16 one, with the cell's 64-value rotation in place since R76), 2.1e-03 on `l_last`.  and, from a third dump, **two layers chained** (R66) -- layer 1 on our layer 0, through the engram insert `build_ple` (two BF16 projections repacked Q8, three grouped norms, a per-stream signed-sqrt gate, a dilated depthwise conv): 1.3e-04 on the gate, 1.1e-03 on the gated value, **1.8e-03 on `l_last-1` isolated and 4.3e-03 two layers deep** -- so the per-layer error does not compound; and a chain across the layer classes (R67), **block 3 -> block 4, ten tokens with the recurrent state carried**: 3.4e-03..4.2e-02 on the mixer, the routing set exact, **4.5e-03..1.9e-02 on `l_last-4`** -- block 3's 4.0e-03 times block 4's ~5x norm amplification; then a third link (R68) on block 4's own residual, **1.66e-02 worst element, i.e. the same as two links: the error saturates**.  layer 1 across ten tokens with the engram's **conv history** carried (R69): 3.0e-04 on the conv, 1.0e-04 on the gate, 3.9e-03 on `l_last-1`; and **the LM head** (R70): the final mixer at 7.8e-08 and all 248320 logits at 1.7e-02 with the **argmax and the ordered top-5 exactly the reference's**.  the **whole model** (R71): ten tokens through 40 blocks -- both layer classes, the engram with its state, forty per-stream state carries and ten KV caches -- with the chain checked at `l_last-0`, -1, -3, -4 and -5 per token (2.0e-03..5.0e-02), **KL 1.30e-02 nats at the last position and the exact argmax**, and the **IQ4_XS expert union** (blk.24..39 ship IQ4_XS, not IQ3_S: NaN at exactly layer 24 is what found it) checked at 5.6e-09 against its CPU reference over the file's own bytes.  the **indexer's selection at a rejecting context** (R72): 3921 cells, 980 pools, 512 kept -- the scan at 9.5e-07 and **the exact selection 512/512 == llama.cpp's**, with the top-k kernel held to that selection at zero tolerance since R84 (the boundary bin was taken in arrival order until then: 168 of 512 at R72's geometry).  **36 rungs, 545 checks, 545 pass, on the current reference file** (the previous file was 35 rungs and 543 checks, all passing; R74 is what the file change costs a `vs the dump` tolerance) in 21 s: bit-exact on the PLE gather, the delta rule's returned state, the grouped RMSNorms, the router's sigmoid and the attention gate, 1e-08 on the combine, 1e-07 on the conv/norms/head norms/rope, 1e-06 on the Q8_0 projections, 3.6e-07 on the last token's attention over the cells our own writer produced, 1e-06 at every one of ten carried-state positions (the window bit-exact, the chained arm's `linear_attn_out` at 7e-07), and 0.5%/1.3% on the routed experts and our own 8-bit KV cell -- the two quantisation differences, measured rather than tolerated.  Its header documents all ten dump commands |
| `bench/r27_runner.hip` | **the engine** (R78): every dense tensor staged once, the three state structs resident, tokenizer, embedding and n-gram gathers, head, argmax, detokenise.  Reproduces rung 34's logits exactly (KL 9.127e-03, max |dlogit| 1.333, argmax 198) from a second implementation, with an **expert arena** filled from a routing profile (R80): **26.8 tok/s at 4K, 23.0 at 128K, 18.5 at 256K** (interleaved medians, R82/R83), 28.4 at 4K with `--device-swiglu` (R85) and **64.5 at 4K / 64.6 at 32K / 60.3 at 128K / 58.1 at 256K with `--device-ffn`**, and **`--batch 2` runs two independent sequences through the same 40 blocks for 95 aggregate at 4K / 73.2 at 32K / 71.4 at 128K** (`--batch 4`: **121 / 85.0** -- R109 took its projections to the tiled arm, R111 batched its FFN half, R112 the hyper-connections, R113 the routed experts, R114 merged the independent projections), and **chunked prefill runs the prompt in chunks against one shared state -- **R132: `--prefill-chunk 256` at ~700 tok/s (0.388-0.392 s) on the 274-token prompt**; R126's full-prompt ladder was 304-308 tok/s at 4096 tokens (chunk 32) and 297-298 at 235, and was not re-run after R127-R132. R127-R132 added GDN global q/k reads, chunk 64/128/256, the LPR/NT dense tile and shared-weight T=64/T=128 tiles, grouped MoE unions for all five quant formats (G=4, descriptor work list, capped grid), dense 16 B halves and flattened deep reduction, the HC rewrite, device-side PLE, and the mapped GDN exact-tree LPR8 step (603 -> 410 us). The decode logits are bit-identical to the sequential run under `GFX906_QWEN4_EXACT_GEMV=1` (R115 removed the padded KV prefix: the attention kernel takes the cache's cell stride, so the four whole-prefix `hipMemcpy2DAsync` a token a layer -- 0.18 ms and an O(ctx) term -- are gone and the second KV layout is never allocated; R116-R121 took the rest of the per-token remainder: the attention block's host round trip, its 11 per-token prep launches, its per-token attention/combine/Hadamard/gate/pack to one *chunk*, the union GEMV's grid, the depth policy that made chunk 16 the fastest, and the K-loop tile (R125: one weight block feeding 16 tokens from an accumulator in registers instead of a whole activation row staged in LDS, +4% at chunk 16 and +6% at 32; R126 then took the tile to **T=32 with one row a lane group** for the depth-32 chunk, +4%, and the union's grid from a flat 480 blocks to **seven blocks an assignment**, +10% at chunk 32)) (llama.cpp on this card does 914-922 tok/s at that depth and decodes at 57.8 against this engine's 73, i.e. **3.0x behind on prefill and 25% ahead on decode** -- R110/R125/R126) (R109: the prompt goes through the *block* loop, so the chunk's projections are one launch; only the `gemv_b` stages amortise, which is why it is +25% and not 3.3x) (R105: the dense projections and the 508 MB head are issued once for both tokens; the MoE unions and the state kernels stay per token.  It does not fit past 128K on 16 GB -- the second sequence's KV, both layouts, is 5.7 GB at 256K) (R102's hybrid residency: only the experts the arena lacks are gathered, into spare slabs, and the device chain then runs at every context -- the long arms used to be 32-40% slower than 4K and are now 8%).  The engine reads 2.79 GB a token and runs at 188 GB/s, i.e. 77-95% of this card's 199-243 GB/s ceiling (44.6 / 43.6 with `--device-swiglu`; R99 moved the shared expert and the residual off the host, which is what the long-context arms were paying for) (R86-R88: the FFN half and both mixer tails on the device; **R95 removed the block's last sync** -- the residual stays on the device, one D2D copy a block -- and R96 took that to 128K/256K; the MoE half itself needs all 256 experts resident, i.e. 4K-32K) -- the first speed numbers here that are not a phase sum.  R85 split the `--profile` table by hand and found the FFN's 10.4 ms is 2.0 ms of union kernels and 8.5 ms of host: the union GEMV at top-8 runs at 256 GB/s (`bench/r28_union`), and R83's device arm had been fetching 32 KB a block it never read.  R86 then took the host out: `--device-ffn` builds the assignments and the weights on the device from the router's own logits (`launch_moe_setup`), and R87 moved the shared expert after it, so the FFN half has **no sync at all** and the block has one, and R88 moved the two hyper-connection mixer tails (silu of 260 values, behind a sync and two copies, twice a block) -- **26.0 -> 46.0 -> 48.8 -> 58.5 tok/s**: R94's launch shape (`k_hc_norm` `<<<4,256>>>`, +6%) and R95's device-side residual (+20%, no sync between blocks), with `--verify` in the 9.7e-03-1.6e-02 band the single-column check resolves to -- one draw of the distribution R89/R91 measured (the host arm is 9.127e-03).  R96 extends the same win above 32K (128K 32.6 / 256K 33.5).  `--verify`, `--arena`/`--dump-routing`, `--arena-slabs`, `--profile` (per-stage wall time), `--trace FILE` (block 0's internals vs a dump -- **must carry the dump's own prompt**: the block-0 golden is `-p Hello`, so add `--ids 9419` or the diff is meaningless, R92), `--margins`, `--device-swiglu`, `--device-ffn`, `--check-swiglu`, `--no-gather`, `--pin-gather`, `--dump-logits FILE` (every position's 248320 logits, for `tools/kl_positions.py`; R89), `--batch N` (N independent sequences, R105), `--prefill-chunk 2|4|8|16|32|64|128|256` (the prompt in chunks against one shared state, R109/R121/R128) |
| `tools/ref_positions.py` | reference logits at *every* position of a prompt (`--out ref.bin`), one `llama-eval-callback` run per position because the tool dumps one column; re-tokenizes each prefix and aborts if the cut crossed a BPE merge, and writes the same layout `--dump-logits` does so `kl_positions.py` can compare them directly.  11 s a position, mostly model load; reproduces R90's hand-built reference to 0.0 (R91) |
| `tools/kl_positions.py` | per-position KL between two `--dump-logits` dumps: KL both ways, argmax and ordered top-5 per position, and the counts above 1e-3 / 1e-2.  R89 used it to show that the gate's single column reads one draw from a distribution whose median is 4.75e-04 and whose tail is 6.25e-02 -- and that the two arms are not ordered (host-vs-device 1.1e-2 at the position where host-vs-reference is 9.1e-3) |
| `tools/gemv_join.py` | **the dense half read per shape** (R122): `GFX906_QWEN4_GEMV_LOG=<file>` in `r27_runner` writes one `rows nblk depth` line per dense *launch*, in issue order -- per `gemv_b` call would not line up, since a depth-16 call is two launches and a shape that misses the LDS splits further -- and this joins those lines onto rocprofv3's `--kernel-trace` durations, so a shape's cost a prompt token is visible instead of an average over templates.  That table is what says the dense half is latency-bound (28 us a launch at 20-78 GB/s, 3% of the card's int8 issue rate) rather than depth-starved, and it is why R122's per-shape split threshold was falsified before it was shipped. |
| `bench/r34_tile.hip` | the arm that landed as `k_gemm_q8_tile` (R125): 16 lane groups x 2 rows = 32 rows a CTA, one block a lane a K-slice (LPR blocks = 512 values staged, so the LDS is `T*16*36` and not `T*nblk*36`), `acc[2][16]` in registers across the K walk, one reduction a (row, token) -- swept against the shipped `lpr16` arm at depth 8/16/32, at 256 and 512 threads, on the shapes the runner actually launches.  Measured: **1.34-1.7x on the grid-rich shapes** (qkvz 7.45 -> 5.58 us a token, ssm_out 3.92 -> 2.56, wo 8.73 -> 5.20), *nothing* on the 248320-row head (127.6 against 132.2), nothing from 512 threads -- so the dense half's remaining worth is +5-7%, not a 3x.  R126 added the arms that closed the rest of it: **T=32 with one row a lane group (16 rows a CTA, 256 threads)** beats R125's form on every shape it takes (qkvz 4.63, ssm_out 1.96, wo 4.02, hc_up 1.86, sh_gate 0.92, mixdown 2.71; head 130.6 unchanged) and is what depth 32 now ships, while the *old row-block-doubling* **T=64 loses 2x** and a **K-split plus reduce kernel loses everywhere** (splitk2/4/8 on wo 5.88/6.40/8.65 against 5.20) -- so the stream-K rewrite has to keep the accumulator in the CTA that finishes last, not go through a workspace.  R131b's shared-weight `k_gemm_q8_tile64` / `k_gemm_q8_tile128` (one weight slice in LDS shared by 2/4 token groups) are a different design and are wins (chunk 256 0.398-0.412 s). |
| `bench/r35_group.hip` | **is the union's re-issue worth a grouped kernel?**  No (R126): one CTA per (row block, *distinct* expert), the weight block in registers while it walks the `G` assignments that named it, activations staged in LDS, the assignment list sorted on the host, 256 assignments over 256 experts (164 distinct, the runner's own duplicate rate).  Both arms agree with `dot_iq3s_q8_ref`; the grouped one reads **36% fewer DRAM bytes and takes 1.4-1.7x longer** (gate\|up 354/420 us against the shipped 205-207 us), because the shipped union already issues 115 MB in 205 us -- **556 GB/s of issued bytes** with 55-63% of it served by L2.  That is R124's byte argument and R126's re-issue argument both gone. |
| `bench/r28_union.hip` | the MoE union GEMV at the shape the runner launches (gate|up 512 x 2048, down 2048 x 512, top-8), swept over rows per thread-group iteration and the block cap, each arm checked against `dot_iq3s_q8_ref` -- and the two traps that made the first answer wrong: a pool that fits in L2 (every grid then measures 264 GB/s, including the one that idles 44 of 60 CUs) and a launcher whose `240 / nassign` asks for 30 blocks when only 16 can have work (R85) |
| `bench/r27_quad.hip` | the four-lane sum, five ways, on exact integers (R58): `v + xor(v,1) + xor(v,2)` is **three** lanes and gets 512/512 wrong with a plausible number in every one of them, the butterfly gets 0 wrong, and the two arms that refute "the compiler merged my permutes" (an explicit `lgkmcnt(0)`; two permutes of two different values) are here too |
| `bench/r22_narrow.hip` | rows shorter than a wave -- the mixer's K=320 and the shared expert's K=640 -- at one, two and four rows per wave, interleaved and each verified against the packed bytes; 229 -> 615-617 GB/s at K=320 (R43).  Also the inject fusion and its ablations: 10.9 us as two launches against 37 us folded in, of which the barrier is 30 (R44) |
| `bench/r20_router.hip` | the router and its top-k as one op on the file's own `blk.0.ffn_gate_inp` (128 or 512 experts): GEMV alone, the index butterfly, the ballot selection, and the fused last-block variant, timed in interleaved passes and each verified against a host sort (R39) |
| `bench/r19_kv.hip` | the KV write: the cell the runner has to produce (2 x 8 x 136 B at Mini's geometry = `ctx.hpp`'s 2176, 1088 at Qwen's) priced as a launch rather than as bytes -- 6.4 us per cell with byte stores, **3.4 us with two 16-byte stores**, 19.8 us for 48 in one launch against **5.1 us** vectorised, 26-34 us per cell on the host -- plus a write-then-attend round trip checked against CPU attention over the written bytes, and the two writers required to produce the same bytes (R35, R48) |
| `bench/r18_wide.hip` | the dense rows longer than the GEMV's slot contract -- 48 tensors at K=6144 and 193 at K=10240, 1.19 GB and every one on the token path -- through the split-K path, the LDS-staged `k_gemv_q8s_deep`, deep+split and a rows-per-wave sweep (1/2/4), each verified against both the packed bytes and the file's decode; rows/wave 1 now takes the bucket to 3.1 ms/token (R34, R37) |
| `bench/r16_loader.hip` | the first bench on real model bytes: three tensors from the Qwen shard through their kernels (BF16 router, in-place IQ3_S gate, Q6_K projection), each checked against a CPU reference on the file's own data, plus the dense-set coverage summary (R32; its Q6_K arm was decoding from the wrong offset until R33) |
| `bench/r9_arena.hip` | drives the arena with real bytes: upload per miss on a copy stream, every resident slot verified, the trace written for the Python cross-check, and the fetch/compute pipeline (`d` layers of lookahead) computed from it (R17, R18) |
| `bench/r8_q4k.hip` | the expert GEMV and the union on Q4_K against the Q8 repack: same rows, half the bytes, and what the decode costs (R16) |
| `bench/r7_tier.hip` | the expert tier's movement: slot arena, upload/evict on a copy stream with events, byte-for-byte verification, achieved PCIe GB/s and the overlap factor (R15) |
| `bench/r6_layer.hip` | one layer end to end on model-shaped synthetic weights -- norm, qkv, attention, the KV write of the new cell (R48), out-proj, router+top-k, expert union, combine, residual, sampler, LM head -- every phase timed and checked against a CPU reference (0.173-0.175 ms/layer, 109-112 tok/s at Mini's geometry
after R38's rows-per-wave change, R46's block-per-token norm and R47's fold of the residual add into it;
227-228 us and 285-286 us/layer = 68.6-69.1 tok/s at Qwen3.8's geometry with `--qwen`, every phase the file names
included, R41-R43; **195.1-197.8 us/layer = 108-113 tok/s at Qwen4-35B-A3B's with `--qwen4`** -- 16 q / 2 kv x 256,
256 experts top-8, 2048 hidden, the query+output-gate rows in the qkv phase, and the expert phase on the packs that
file ships (IQ3_S gate|up, Q4_K down, the latter at 330 GB/s once R53 gave it lanes-per-row), R52/R53; and R40's graph arm -- the same launches (8 of them since R47's fold, 9 before) captured into a HIP
graph -- for the dispatch question, which it answers "0%" once the arms are interleaved (R46)); the MoE phase runs the *shipped* packs -- IQ3_S/Q4_K for `--qwen4` (R52), IQ2_XXS/Q2_0 for the other shapes (R28) -- with the Q8 repack kept as the comparison arm, its KV cache is pinned to the write kernel's bytes (R35) and sized for the largest context `--ctx` asks a slot class to read (R46), a `the fold:` line that prices a fusion with the two arms interleaved rather than by adding row times
(R47), and `--ctx 64k/128k/256k` for the context plan, printed in the Q8 cell (R45) |
| `tools/tokenize.cpp` | the tokenizer as a tool (`build/gfx906-qwen4-tokenize`), same `--ids/--no-bos/--show-count` surface as `llama-tokenize` so the two can be diffed, plus `--timing` and `--roundtrip` (R36) |
| `tools/tok_diff.py` | runs llama.cpp's tokenizer and ours over `tools/tok_corpus.txt` and compares id lists exactly, prompt by prompt (R36) |
| `tools/tok_corpus.txt` | the 28-prompt corpus the diff runs on: prose, code, JSON, markdown, contractions, number/letter adjacency, newline/tab/space runs, CJK, Greek/Cyrillic, Devanagari marks, ZWJ emoji, a dash rule, base64, CRLF, special tokens |
| `tools/gen_unicode_class.py` | generates `unicode_class.hpp` from Python's unicodedata, so the tables are a reviewable diff rather than a copy of someone's blob (R36) |
| `tools/best_of.py` | merges several `r1_dot`/`r6_layer` sweeps into a best-per-arm table and prints each arm's spread across runs -- one sweep is a sample of the boost clock as much as of the kernel (R38) |
| `tools/prof.py` | summarise a rocprofv3 result db, one line per kernel dispatch |
| `tools/sweep.py` | repeat `r3_focus` per block cap and report the best per variant (one number is not a measurement: the boost clock moves a launch 10-25% between runs) |
| `tools/trace_hit.py` | replays a real Strata `--dump-routing` trace (one record per (position, layer) dispatch) through LRU and profile-static, and prints hit vs slots and the coverage curve -- the measured counterpart to expert_plan.py's modelled one (R31) |
| `tools/golden_extract.py` | turn a `llama-eval-callback` dump into the flat golden file r26 reads (name lists: layer 0's default, `layer3`, `layer0x10` -- layer 0 from the ten-token prompt, R63 -- `layer1` (the next layer plus its engram insert, R66) and `layer4` (the next recurrent layer after the attention block, R67) `layer5` (one more link in the chain, R68), `layer1x10` (layer 1 from the ten-token prompt, R69) `head` (layer 39's residual, the final mixer and the logits, R70) `head10` (the ten-token prompt's logits, R71) and `indexer3` (block 3's indexer at 3921 cells -- sliced to the last token by `tools/golden_slice.py`, R72)): one line per tensor, values in ggml memory order, with the dump's own `sum = ` line used to prove the parser dropped nothing, the *first* eval of each tensor kept (a `-n 1` run dumps the prompt *and* a decode step -- keeping the last builds a golden out of two different forwards), and a name that repeats *inside* one eval kept as `name#2` (the ffn half of the mixer, R60).  Reproducible from the compressed dump in `build/` to the byte |
| `tools/golden_slice.py` | keep one token of a golden tensor (R72): at context length a score matrix is 60 MB of text for the one column a rung needs, and the token axis is the last dim that is not 1, not `shape[-1]` -- getting that wrong writes an empty row and the loader reads it as 0 values |
| `tools/golden_probe.py` | diagnose a failing r26 rung in numpy, from the dump and the shard's f32 weights, with no GPU and no rebuild (R58): it is what read the conv weight's real layout off `conv_output_raw / x`, and what showed a "4.5e-02 error" was the dump's own printf rounding divided by the rms |
| `tools/gguf_check.py` | reference reading of a GGUF with gguf-py, printing the same facts as `bench/r10_gguf.hip` so the two can be diffed (R19) |
| `tools/expert_plan.py` | the P2 arena: reads this machine's STRP expert profile, fits and simulates the residency policies, prints slots vs hit rate and the VRAM split at 64k/128k/256k (R14) -- and with `--packs` prices the expert tier at the measured decode rate, so pack -> slab -> slots -> hit -> ms/token is one chain (R26) |
| `tools/roofline.py` | bytes/token, KV size and tok/s for a context length; `--ctx 64k|128k|256k|1m`, one row per model (`qwen4-35b-a3b` first, R52), and `hit_rate()` on R31's four measured coverage anchors rather than one point and a guess |
| `attic/` | the kernels that lost, kept as counter-examples with their numbers: the one that hung the GPU, the prefetch buffer (v8), the 16-byte units (v9), the read-hoisting and row-tile variants (v10/v11) |

## Kernel rules (each one cost a reboot, a wrong answer or a day)

* Never leave a wave before a full-mask shuffle. A `break` must depend on
  blockIdx or the wave only; idle lanes take a guarded path and contribute zero.
* Run `make smoke` after every kernel change: one bounded launch, every row
  against the CPU reference.
* Watch the generated code, not the source. `--save-temps`, then check
  `.amdhsa_private_segment_fixed_size` (non-zero = spill = 3-10x) and `next_free_vgpr`.
* Never reduce across a wave with `__shfl_xor_sync` on a hot path (~16
  instructions per step). Use `wave_sum` (`__builtin_amdgcn_ds_bpermute`, 3 per
  step) and group independent reductions so one wait covers several exchanges.
* The kernel is usually issue bound, not occupancy bound. Raising blocks per CU
  costs registers, and the register file is the smaller budget.
* Lane-per-block (one wave reads 64 consecutive K-blocks) is ~12x the bandwidth
  of lane-per-row for 2500-wide rows. Any layout that gives a lane a whole row
  has to go through LDS.
* A dot that adds zero still costs an instruction: pack the last partial slot of
  64 lanes (v6) and keep 32 lanes per row so the wave sum is 5 steps, not 6 (v7).
  Together they are 1.2-2.3x on every batch>=4 shape.
* Ablate before optimizing. The kernel takes a diagnostic template parameter that
  removes the reduction, the LDS reads or the weight loads at compile time
  (`r3_focus` variants 60-63), and it refuted six of the seven guesses the numbers
  suggested. Never launch outside `__launch_bounds__` either -- 512 threads on a
  256-thread kernel returns garbage, not an error.
* The batch kernel's limit is the **register file** (R9): at 128 VGPRs a lane holds one
  row group's weight tile plus the accumulators, and anything more (a prefetch
  buffer, a second token, a second row) spills and costs 3-7x. Check
  `.amdhsa_private_segment_fixed_size` before writing any variant.
* A cross-lane reduction has to be a **butterfly**: `v + xor(v,1) + xor(v,2)` is
  three lanes, not four (`r27_quad`, R58). Each exchange must consume the previous
  one's result, so the population doubles 1, 2, 4. The three-term form returns a
  plausible number in every lane.
* Never write a `hipMalloc` pointer from host code (R58). It does not fault here --
  the KFD mapping is host-visible -- it just gives numbers that look like
  quantisation error. Pack on the host, copy explicitly.
* When a reference agrees with *itself* but not with the file, the file wins: check
  a layout against the model's own bytes (`conv_output_raw / x` at a cold conv state
  *is* the newest tap; the conv weight is `[c][t]`, R58).
* A reference's print precision is a measurement floor (R58): `%12.4f` is +-5e-5 per
  value, and a normalisation divides that by the vector's rms. Dump with
  `LLAMA_DEBUG_PREC=1` before interpreting a small mismatch as a kernel bug.
* A sorted elementwise comparison of two sets counts **positions, not members** (R84): one
  unwritten slot in a 512-int list read as 341 differences for 1 wrong id. Count the ids
  outside the set, and the duplicates, before believing a big diff.
* A loop that reads `score[cand[i]]` per step is a dependent load and costs ~180 cycles a
  step (R84: 292 us for a scan of 1158 candidates). Stage the keys in LDS and it is the
  same loop for 36 us. Sounds trivial; measured twice.
