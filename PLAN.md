# gfx906-qwen4 — an MoE inference engine for gfx906 with 256K of Q8 context

Status: plan, revised 2026-12-09 after R1-R84. P0 is done; P1-P3 are kernel-complete and
**P1's forward pass is verified end to end on the current reference file, through the correctness
gate** (R76: forty blocks, ten tokens, **KL 9.127e-03 nats**, argmax exact, 545 of 545 harness
checks) **and there is now an engine**: `bench/r27_runner.hip` stages the weights once, carries the
state, tokenises, decodes and detokenises, and reproduces rung 34's logits exactly (R78).  Its speed
is measured rather than projected: **26.5 tok/s at 4K, 23.0 at 128K, 18.5 at 256K** with the expert
arena in (R80, method in R82, host path in R83), against llama.cpp's **56.0 tok/s** on the same card and Strata's **49.2** (66.9
pipelined) on two -- so P1's 110 tok/s gate is ~2x the reference implementations (R79) and the 2x that
is actually left is the host-side loops (R80's item d).
`MEASUREMENTS.md` holds every hardware/model number this document rests on; `tools/roofline.py`
reproduces the projections; `tools/repack_floor.py` reproduces R74's tolerances and
`tools/kv_cell_probe.py` R75's cell table; `bench/r26_forward.hip` (36 rungs, 545 checks) is what a
change has to keep passing; `bench/r27_runner.hip` is the engine, and its `--verify` gate is the same
golden rung 34 uses.

**The reference file changed on 2026-12-08: `unsloth/Qwen4-35B-A3B UD-Q3_K_XL` ->
`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO IQ3_XXS` (R73).**  Everything below measured on the old file still
describes the *kernels* correctly (those are format-level numbers), but the model-level accounting --
trunk size, slab size, residency, the n-gram table's bytes, and every golden r26 compares against --
is now R73's, and the old goldens are archived in `build/ref-UD-Q3_K_XL/`.  The engine **reproduces
the new file** (R74): r26 is 545 of 545, the KL is now 9.127e-03 nats at ten tokens with the exact
argmax (R76: the cell's rotation), and the price the file change charged the harness is a measured
floor on every `vs the dump` check
whose weight is Q4_K/Q5_K/Q6_K/IQ4_XS (llama.cpp quantises those activations to Q8_K, this engine to
Q8_0).  That floor is a property of the comparison, not of the engine.

## 0. Verdict first

**The target is not a memory problem, it is a scheduling problem, and it is reachable
with 16 GB.**  The shipped `qwen4exp` target is **Qwen4-35B-A3B**, the file this
box actually serves (R52).  The planned second model was **Qwen3.8** (historical R41-R45 numbers); on
2026-12-20 it was replaced as the other-model target by **Mistral 5
NemoChonk-Nano-95B-A7B-Preview** (95.2B total / 6.7B
active, `nemochonk` architecture: 40 fused blocks = 72 sublayers, 32 GDP
recurrence, 8 DSA sparse-attention, 28 latent-shortcut MoE + 4 dense, 512
experts top-10, 3-stream wide residual, 262144 Tekken vocab).  NemoChonk is a
separate architecture and port target, not a `qwen4exp` re-baseline and not yet
implemented in this runner.  Inkling-2-Mini was dropped on 2026-12-05; its
numbers stay in R1-R51 as history.

* **Qwen4-35B-A3B**: 30 GDN layers + **10** full-attention layers out of 40 (the
  41st block is the MTP head), a QSA indexer that hands each step **2051 cells**,
  and 2 kv heads x 256 dim -> a 1088 B Q8 cell.  Q8 KV at 256K = **2.85 GB** and
  the *gathered* working set is 10 x 2051 x 1088 B = **22.3 MB**.  At the 1048576
  tokens the file declares, KV is **11.41 GB** -- it fits -- and the gathered read
  is *still* 22.3 MB (R52).
* **But the indexer's scan grows with the context, and it is not the attention**
  (R55): the score pass reads one 256 B pooled key per block of 4 cells, every
  step, so the layer's real per-step read is 22.3 MB (gathered) **+ 16.8 MB at 256K
  and 67 MB at 1M per layer** -- 168 MB and 671 MB per token.  Measured, after the
  layout fix that took the scan from 158 to **384-440 GB/s**, that is **1.45 ms/token
  at 256K and 2.55 ms at 1M**.  The bytes are the finding and they scale with the
  context; the Q8 pooled-key format would halve them.
* **NemoChonk-Nano-95B-A7B-Preview (replacement other-model target)**: a different
  hybrid architecture, not `qwen4exp`: 40 fused blocks / 72 sublayers (32 GDP
  gated delta product with 24 heads, 8 DSA MQA layers with 16Q/1KV d=256 and a
  4-head top-2048 indexer, 28 latent-shortcut MoE blocks with 512 experts top-10
  and latent 768/inter 4096, 4 dense).  Local Unsloth UD-Q4_K_XL GGUF is
  **49.72 GiB** (49.505 GB tensor data: F32 541, Q8_0 359, MXFP4 52 tensors;
  40 blocks, embd 3072, dims 4096, vocab 262144); native BF16+MXFP4 is 63.33 GB.
  It cannot fit 16 GB VRAM and needs a MXFP4/Q4_K port plus host/SSD expert tier.

That last line is the design's keystone: at 256K the attention kernel must touch
22-27 MB per token, not gigabytes.  Stream the latter and you get 5 tok/s; gather
the former out of a small VRAM block-LRU and 256K costs the same as 8K.  The engine
exists to make that true, and to spend the VRAM the KV no longer needs on experts.

**The Q8 that matters is the KV cache, not the weights.**  The former Qwen3.8
scale case at Q8 would have been 188 GB; NemoChonk's local UD-Q4_K_XL is 49.72 GiB
and its native BF16+MXFP4 checkpoint is 63.33 GB -- neither is a single-16-GB
deployment.  **Qwen4-35B-A3B is the deployment the plan is written against**:
14.03 GB on the GPU
(1.92 dense + 12.11 experts; the 1.02 GB BF16 token embedding and the 0.49 GB MTP head
stay out of it) fits the *disk* trivially and at 256K leaves 10.2 GB of VRAM for
**8644 of its 10240 expert slabs (84%)** -- at 64K the expert set is *entirely* resident
(R73, `tools/roofline.py`).  Its 21.76 GB Q8_0 n-gram table stays **on the SSD, mmap'd and
unpinned** (§3.8): 16 rows of 128 values = 2176 B in random reads per token, and the page cache is
the only cache that pays.

Realistic ceiling after this plan, single stream / B=4 aggregate:

| Workload | Today | After |
| --- | --- | --- |
| **Qwen4-35B-A3B GSQ-RCO IQ3_XXS, 256K** | no engine support (`llama.cpp` only) | **100 tok/s as a phase sum with every phase measured** (R52-R57: two layer classes, the GDN step priced cold, the indexer, the PLE layer); 200+ @ B=4 projected.  *The phase sum is the previous file's kernels; this file's byte-driven projection is 125 tok/s (R73)* |
| Qwen4-35B-A3B, **1M** (declared) | not enabled anywhere | **90 tok/s** as built (1.93 ms of indexer on a 9.1 ms trunk), ~96 with Q8 pooled keys; **55** with all 11.41 GB of KV resident (R55/R57) |
| NemoChonk-Nano-95B-A7B-Preview, UD-Q4_K_XL | not implemented here (Strata CUDA reference only) | **new port target**: 49.72 GiB / 95B total, 6.7B active; requires MXFP4/Q4_K kernels + host/SSD expert tier (no gfx906 estimate yet) |
| Prefill | 144-242 tok/s | 500-800 tok/s |

The Qwen4 row is a *phase sum*, not an engine run: **30 recurrent layers at
209-214 us and 10 attention layers at 200-212 us** (both counted with the shared
expert and the hyper-connection mixer, the GDN step priced on a cold state) plus the
LM head, **8.98-9.11 ms/token** all told -- and the indexer, which the attention
class does not include, adds **0.084 ms/layer at 256K** (R55/R57) and the PLE layer
0.04 ms on one layer of the 40 (R56), for **9.94-10.07 ms = 99-101 tok/s** as built.
That number is the honest 256K figure, and every term in it is a measured kernel.  Two years of the plan's assumptions were that every layer costs the same; R54
measured the two classes and they differ by 5%, so the token had been right by luck.  Read it as "the kernels already support this",
not "this ships" -- every phase is now a measured kernel (R52-R56) and the whole model
runs correctly end to end (R71), but nothing issues them in order yet, and the phases run at
**199-243 GB/s effective** against a 750 GB/s ceiling.  The correctness side has a number
now: **KL 9.127e-03 nats (1.317e-02 bits) over llama.cpp at ten tokens, argmax exact** on the current
file -- **through P1's 0.01 gate**, which it missed by 1.3x until R76.  The fix was not a kernel and not
more bytes: R75 measured that the reference's own dump holds an **f16** KV cache, that our Q8 **K**
carries 3x the error of our Q8 **V**, and that a 64-value rotation on both is **2.3x for zero bytes** --
so the cell stayed at 1088 B/cell and its *write path* changed (R76: `attn_pregate` 1.4e-02 -> 4.99e-03,
KL 1.340e-02 -> 9.127e-03, 100 us a token for the four launches).  The next number to move is not
correctness; it is P1's throughput -- and the runner that produces it now exists (R78), so the
number is measured instead of projected: **8.8 tok/s**, of which the per-block expert gather from the
file is 70 of the 114 ms, and **26.0 tok/s** with that gather skipped.  llama.cpp gets **56.0** on this
card and Strata **49.2** (66.9 pipelined) on two, so the 110 tok/s gate is ~2x the reference
implementations and the 2x that is actually available is the one R79's table names: the expert arena,
overlapping the gather with the block, and taking the host steps out of the token.

**All of these phase numbers are the previous reference file's kernels** (UD-Q3_K_XL: IQ3_S
``gate|up``, Q4_K ``down``, Q8_0 dense).  The new file ships a *different* expert type per layer
(gate|up: IQ3_S on 18 layers, IQ2_S on 9, IQ2_XXS on 5, IQ2_XS on 4, IQ3_XXS on 3, IQ1_M on 1;
``down`` differs on some layers too -- R73), and the per-format rates in R29 are not
interchangeable: the same slab size in IQ2_XXS and IQ3_S reads at different GB/s, so the
195-198 us/layer phase sum has to be re-run per format before the projection means anything again.

## 1. Machine summary (full numbers in `MEASUREMENTS.md`)

16 GB HBM2 @ ~750 GB/s, 60 CU, wave64, MFMA fp16 + int8 dot, no bf16/FP8.
62 GB DDR4 @ 31 GB/s across 2 memory-bearing dies of a 4-die 2990WX (AVX2 only).
2x NVMe @ 2.9 GB/s. PCIe 3.0 x16 @ 13-14 GB/s.

Ratios that drive the whole design: **VRAM : RAM : SSD = 24 : 1 : 0.09** in
bandwidth. Compute is never the limit at batch <= 64 (top-10 of 512 experts is
~0.84 GB of weights against 2 x 0.84 GMAC) — this engine is a memory mover with
kernels attached.

## 2. Where today's 24 ms/token goes

The current build does 42 tok/s = 23.8 ms/token at 65K. Splitting that with the
measured 82% hit rate and 31 GB/s RAM:

| Phase | ms | Note |
| --- | --- | --- |
| dense weight read (4.1 GB @ 750) | 5.5 | unavoidable, already optimal |
| expert hit reads (0.69 GB @ 750) | 0.9 | |
| expert **miss** reads (0.15 GB @ 31) | 4.9 | 18% of routed traffic |
| attention + GDN + routers + launches | **12.8** | residual: this is the target |

Two thirds of the budget is not weight streaming. That residual is where the
custom engine earns its keep: 48 layer-executions x (router GEMV + 36 GDN
layers with fp32 state + 12 gathered QSA attention calls + KV traffic + ~10
kernel launches each). A fused, launch-light graph should take it to 6-7 ms.

## 3. Architecture

### 3.1 Non-goals

* No bf16/FP8 path, no WMMA — gfx906 has neither and emulating them costs memory.
* No tensor-parallel multi-GPU for v1 (PCIe 13 GB/s makes it a loss at this
  scale); multi-GPU = independent replicas or expert-sharded layers, later.
* No training, no LoRA hot-swap, no vision tower in v1 (both models ship one;
  the mmproj files are small and can come later).
* Not a general model zoo. One architecture (`qwen4_exp`) in two sizes --
  Qwen4-35B-A3B as the target, NemoChonk-Nano-95B-A7B-Preview as the replacement
  other-model port target (formerly Qwen3.8) -- plus the
  existing Strata build as the regression baseline.  Inkling-2-Mini is out (R52).

### 3.1.1 Kernel rules (all learned the hard way, 2026-11-25)

The first real kernel hung the GPU on its first launch and cost a reboot. What
that turned into, now enforced by `bench/r1_dot.hip --smoke`:

* **Never leave a wave before a full-mask `__shfl_*_sync`.** Exited lanes are not
  ignored by the mask: the reduction waits for them and the wavefront never
  completes, which wedges the whole GPU (ring gfx timeout, compositor gone).
  Idle lanes take a guarded path and contribute zero; `break` may only depend on
  blockIdx/wave.
* **Smoke before timing.** `--smoke` runs one bounded launch per arm and checks
  every row against a CPU reference. A hang then costs one launch, not the
  timing loop's thousands.
* **Watch the generated code, not the source.** The same kernel ran at 41 GB/s
  because a 136-byte struct local was SROA'd into scratch (440 B/thread) and at
  149 GB/s after `alignas(8)` stopped scalarising the loads. Check
  `.amdhsa_private_segment_fixed_size` in `hipcc --save-temps` output; non-zero
  means a spill and a 3-10x regression.
* **`V_DOT4` is full rate on gfx906** -- measured 20-25 TMAC/s, 4.6 MAC/lane-cycle,
  twice packed fp16 (R3). int8 is the right instruction; do not go looking for
  MFMA to fix instruction throughput. Budget int8 for the bytes (1.06 vs 2.0),
  and expect the batch path to be limited by *feeding* the machine.
* **Weights are repacked SoA at load** (`qs[row][blk][32]` 32-byte aligned, plus
  a separate `d[row][blk]`). One 32-value block per lane keeps all 64 lanes
  busy at any K and was worth +42-56% over the 4-block interleave without
  touching GGUF on disk. Layout is a bigger lever than the instruction set.
* ~~**Budget 1.6 µs per dispatch, 5-8 µs per small kernel call.** 48 layers x ~10
  launches is 3 ms/token of pure overhead, which is why the graph is built once
  and replayed rather than enqueued per layer.~~  **Refuted by R40** and then by R46, which found the harness was timing the clock: nine launches
  queued back-to-back are 172.4-173.6 us and the same nine nodes one graph launch 171.1-171.7 (1%),
  and even 16 kernels of 2 us save only 0.22 us each.  Measured with the two arms **interleaved** the
  saving is 0.0-0.4 us for the layer (-0.2 to +0.4 across geometries), because R40 timed arm A to
  completion and then arm B, and the card's clocks fall inside a run -- the same binary otherwise
  reported the graph as 60 us slower in one log and 32 us faster in another.  **0%, not 1%.**  The
  queue hides the dispatch; what the phase tables show as launch cost is the kernel's ramp (a 0.3 MB
  router at 11-19 us, R39).  Graph for
  determinism and for a host that works between launches; fuse small kernels for the ramp.
* **Union the routed experts into one launch** (1.3-4.3x, R2). Fold the ring-1
  combine into the *consumer* (residual add), never into the producer with
  `atomicAdd`: accumulation through atomics was 21-30% slower at B=4, while the
  folded version costs what the combine always cost and gives back a dispatch.
* **A dot that adds zero is not free** (2026-11-28). One lane per K-block wastes
  `64 - nblk % 64` lanes on the last 64-lane slot: at K=2560 that is 37.5% of the
  V_DOT4 instructions computing nothing. Repack only the tail at 2/4/8 ints per
  lane, keeping the block mapping (R6, 1.06-1.15x).
* **The reduction's depth is log2(lanes per row), and the register budget sets
  the lanes per row** (R7). 32 lanes per row (2 rows per wave, 24 ints of weights
  per lane, 5 steps) measured best for every K >= 640, 16 lanes below that; 8 and
  below need 80-160 VGPRs of weights and do not fit two blocks per CU. Worth
  1.2-2.3x over the 64-lane version. When several row groups share a wave, stage
  the LDS activation from one group only, and never let a per-group row index
  break the wave -- clamp the row and skip the store.
* **Ablate before optimizing, and never launch outside `__launch_bounds__`**
  (2026-11-28). The batch kernel takes a compile-time diagnostic parameter that
  removes the reduction / the LDS reads / the weight loads, which is how R8
  measured 22 us weights + 19 us LDS + 8 us reduction + 11 us dots as *additive*
  pieces. Three of the four optimizations that breakdown suggested then lost: a
  prefetch buffer (+37 VGPRs, no gain), 16-byte units (+17% instructions for -17%
  dots), a third block per CU (no change). Launching 512 threads on a
  `__launch_bounds__(256, 2)` kernel returns garbage rather than an error.
* **The batch kernel's limit is the register file** (2026-11-28, R9). At 2 blocks per
  CU a lane has 128 VGPRs and the Q8 batch kernel spends 62 on one row group's
  weight tile plus the accumulators. Six attempts to hold one more live value (a
  prefetch buffer, a second token, a second row, a 16-byte unit tile) either
  spilled (3-7x) or added more instructions than they removed. Read
  `private_segment_fixed_size` before writing any variant of this kernel; the
  measured state is 155-283 GB/s against a 555 GB/s pattern ceiling, and the MoE
  union path is already at 523 of 554.
* **Batch > 2 needs LDS-staged activations and one scalar accumulator per
  (row, token)** (`k_gemv_q8s_batch`). Accumulator arrays that outlive a rolled
  loop land in the private segment and cost 2-2.6x; measured 2.4x per-token gain
  from batching once this was right, 0.85x before.
* **Small GEMVs are latency bound, not occupancy bound** -- a 1.4 MB router GEMV
  is 8 µs against 1.7 µs of ideal streaming, and split-K made it worse on every
  shape. Merge small ops (experts of one layer in one launch) instead of adding
  parallelism inside one small op.
* **A cross-lane sum is not free, and `__shfl_xor_sync` is the expensive way to
  do it** (2026-11-28). On a hot path it is ~16 instructions per butterfly step
  (6 VALU of address math + 8 SALU of exec-mask save/restore + 2 branches); the
  batch kernel was 42% SALU until it was replaced with
  `__builtin_amdgcn_ds_bpermute`, 3 instructions per step. Group independent
  reductions so one `s_waitcnt` covers several exchanges. Never write the
  `ds_bpermute` as inline asm: without the wait it reads stale registers and
  returns a wrong sum.
* **Occupancy is the wrong lever while the kernel is issue bound** (2026-11-28).
  Dropping the batch kernel's LDS from 23 KB to 20 KB to fit 3 blocks per CU
  needs 16 more registers, and at 4 blocks/CU of 256 threads the budget is 64
  VGPRs against 62 already in use -- so it spilled and was 20% slower. Check
  `.amdhsa_private_segment_fixed_size` before arguing about blocks per CU.
* **Lane-per-block is worth ~12x of memory throughput** over lane-per-row
  (554 vs 50 GB/s on `bench/r5_pattern.hip`, no arithmetic involved). One lane
  per row is the reduction-free decomposition and it loses by an order of
  magnitude: 64 lanes reading 64 blocks 2560 B apart destroys DRAM locality.
  Keep the lane-per-block mapping and make the reduction cheap instead.

### 3.2 Build vs extend (decide in week 1, revisit at G2)

Reuse, do not rewrite: the GGUF reader, tokenizer, chat templates and the
quantised block formats (`Q8_0`, `IQ2/IQ3/IQ4` decode tables) come from the
vendored `llama.cpp` tree already on this machine — it has `qwen4exp.cpp` (and
`inkling2.cpp`, which the plan no longer uses), so model *support* is free. `gfx906-qwen4`
takes: its own memory planner, its own stream scheduler, its own HIP kernels and
its own KV tiering. That is ~70% of the code and 100% of the performance
question. Forking Strata instead is the honest alternative if the goal drifts to
"make the existing engine faster" — the gates below are what decide it, and
either way they are the same gates.

### 3.3 Execution model

```
host:  scheduler (continuous batching, chunked prefill, prefix cache, MTP verify)
        |
        +-- device graph per (batch, phase): one command buffer per layer
        |
        +-- tier manager: VRAM arena | pinned RAM arena (2MB hugepages) | SSD (io_uring)
```

* One HIP stream for compute, two copy streams (weights-in, KV-in/out) with
  events; the layer pipeline overlaps layer L's expert upload with layer L's
  attention. At 42 tok/s a layer is ~0.5 ms — plenty of time to hide a 2 MB
  upload, and this is why per-layer, not per-tensor, scheduling matters.
* Graph is built once per (arch, phase) shape and replayed; 48 layers x ~10
  kernels is 500 launches/token and launch overhead is a measurable slice of the
  residual. Target < 150 launches/token by fusing router+topk+gather and
  norm+residual+gate.  (Norm and residual are one launch now, R47.)
* All counters (bytes per tier, hit rates, prefetch precision, ms per phase)
  are first-class output, because every later decision is a bandwidth decision.

### 3.4 Memory planner (the part that makes 256K fit)

VRAM is allocated in this order, and the trade-off is explicit (Qwen4-35B-A3B's
numbers; the former Qwen3.8 comparison used 4.12 GB dense and 1.62 MB slabs, while
NemoChonk is a different 95B/6.7B-active architecture (49.72 GiB UD-Q4_K_XL local);

```
1. dense weights        1.92 GB (Qwen4 GSQ-RCO IQ3_XXS); NemoChonk UD-Q4_K_XL tensor data is 49.505 GB total - always resident
2. KV, two classes      indexer-gathered set | GDN recurrent state   (Q8: 2.85 GB at 256K for
                        Qwen4 -- against 21.5 GB as fp16 at 1M, R45/R52)
3. expert slots         whatever is left / 1.183 MB per (layer, expert) slab, mean -- the file
                        ships 0.729 MB to 1.352 MB because each layer's experts get their own type
4. runtime scratch      ~1 GB (logits over 248K vocab is 1 MB in fp16, fine)
```

At 256K that leaves 10.2 GB = **8644 of Qwen4's 10240 slabs (84%)**; at 64k, 10240
(100% -- the whole expert set is resident); at the 1M tokens its file declares, keeping
all 11.41 GB of KV resident leaves 1412 slabs (14%, hit 0.70, **89.6 tok/s**) while
tiering it (1.5 GB pinned, 22.3 MB gathered per step) leaves 9787 (96%, the curve's
ceiling, **115 tok/s**) for the same per-step read.  Those rows are R52's own arithmetic on
R31's measured coverage curve with R73's geometry, and they are the planner's whole
argument: the `--ctx` knob has to price a residency policy, not refuse the request.

KV classes, because treating them alike is what kills 256K:

| class | who | storage | cost |
| --- | --- | --- | --- |
| indexer-gathered | 10 slots (Qwen4) / 8 DSA layers (NemoChonk) | paged blocks of 256 cells, Q8, LRU in VRAM with async copy-in | **22.3 MB/step** gathered (Qwen4), 2.85 GB resident at 256K; Qwen4 R154 puts it in pinned host RAM + VRAM hot cache |
| indexer **scan** | the same 10 slots | one fp16 pooled key per 4 cells, resident | **16.8 MB/layer at 256K, 67 MB at 1M** -- read *every* step, 3x the gathered bytes at 256K and 30x at 1M (R55) |
| recurrent | 30 GDN layers (Qwen4) / 32 GDP layers (NemoChonk) | fp32 state, resident, snapshotted for the prefix cache | **62.9 MB** (Qwen4: 32 heads x 128x128 fp32, R54); NemoChonk GDP 24 heads dk128 dv64 + Householder-3 |

There is no sliding-window class any more: neither Qwen has one, and the SWA ring
left with Inkling (R52).

Eviction policy: block-LRU keyed by (layer, block id), refreshed by the indexer
selection, plus a hard pin on the last 4K cells of every stream (the pooled
attention tail is always reused). The `--kv-resident` idea is right; the
difference is that the resident set should be the *selected* blocks, not the
first N cells.

**The cell's format is a correctness decision, not only a bytes one -- and R75 priced it.** The
1088 B Q8 cell this table prices costs 1.4e-02 on one attention layer's pre-gate activation at ten
cells and 4.0e-03 on that layer's output residual at ten tokens; through a whole model that is **KL
1.340e-02 nats (1.933e-02 bits) against 1.5e-03 at a single token**, i.e. the entire
context-dependent part of the model's error is this cell, and it is 1.3x over P1's 0.01 gate.  R75's
measurements settle which way to spend: the reference's dump holds an **f16** cell (R62's "rotated
q8" was read off a code path the dumps do not take), so the error is *ours* and a better cell moves
us toward the reference; **K carries 3x the error of V** (K q8 + exact V 1.59e-02 vs exact K + q8 V
5.00e-03); and a **64-value Hadamard rotation on K and V is 2.3x for zero bytes** (6.79e-03 at the
same 1088 B).  f16 would double the set to 5.36 GB and take the resident expert set from 84% to
~55%; per-16 scales cost 1.5x the bytes for 1.1x the error.  So the cell stays 1088 B and the *write
path* gains the rotation -- done in R76, and it is what put the KL through the gate (1.340e-02 ->
9.127e-03 nats at ten tokens, `attn_pregate` 1.4e-02 -> 4.99e-03, 100 us a token for the 40 launches).
Two facts keep it cheap: the error *saturates* rather than compounding
across layers (R68), so a better cell buys the whole model's KL at once; and the indexer's own
pooled keys are fp16 and score 9.5e-07 against their reference (R72), so the indexer is not where to
spend bytes.

### 3.5 Quantisation and the instruction that matters

Keep `Q8_0` for KV and for the weights that fit, `IQ3/IQ4` for the rest, and
make `V_DOT4_I32_I8` the inner loop:

* activations quantised per 32-block to int8 with fp16 scale (same blocking as
  the weights, so the scale of a weight block multiplies an int32 accumulator —
  no per-element dequant).  **One correction from the harness (R64): llama.cpp
  quantises the expert path's activation to Q8_K (one scale per 256 values) for
  the IQ3_S/Q4_K packs, and that mismatch -- not the kernel -- is the 0.5% the
  expert rungs sit off the reference, and therefore most of the model's KL.**
  Matching the reference's activation blocking is a quantiser change, not a
  kernel change, and it is the only lever on that 0.5%;**
* `q8 x q8 -> i32` via `V_DOT4`, accumulate 4 MAC/lane/instruction, 64 lanes,
  60 CU => ~26 TOPS peak; the kernel is written to be bandwidth-saturating at
  ~5% of that, i.e. we only need the dot product to be *free*, not peak;
* attention QK^T in int8 as well (Q8 query x Q8 keys), fp32 softmax, PV in fp32
  with per-block scales — PV touches 2051 keys, so it is 4 MB of VRAM traffic;
* an fp16-MFMA path kept behind a flag as the fallback (week-1 microbenchmark
  decides which one is the default, see R1).

Repack at load, do not store as shipped: per expert, `gate|up` concatenated (one
2.3 MB contiguous read instead of two), experts aligned to 2 MB, per-expert
scale and quant-type side table in one 64-byte record. This alone halves the
number of random reads on the miss path.

### 3.6 Expert scheduler

10240 (layer, expert) pairs for Qwen4 (40 x 256) and 14336 for NemoChonk (28 MoE blocks x 512)
(48 x 512).  Three tiers, matching today's working mechanism but with two additions:

1. **Profile-ranked resident set** (already proven: 82% hit) sized by the planner.
2. **Routing lookahead**: after layer L's attention the residual is complete, so
   layer L+1's router GEMV (2048x256, 0.54 MB for Qwen4) can run 1-2 layers early, before
   L's expert compute finishes. Issue speculative fetches on a high threshold,
   track precision (`fetched but not used`), and fall back to on-demand.
3. **Batched union gather**: run one launch per layer over all (stream, expert)
   pairs -- measured 1.3-4.3x over one launch per expert (R2, `MEASUREMENTS.md`).
   **Warning, measured the other way round:** do *not* sort the pairs by expert.
   Expert-major order (tokens of one expert adjacent, weights kept in the 8 MB
   L2) was 2-56% *slower* at B=4 than interleaving the experts, because it
   concentrates every concurrent block on one address range and hot-spots the
   memory path. One grouped GEMM per *layer*, interleaved, not per expert. This
   is where the B=4 aggregate numbers in `tools/roofline.py` come from. The
   per-layer expert path is therefore one union GEMV + one ring-1 sum folded into
   the residual add.

SSD tier is `io_uring` (O_DIRECT, 2 MB aligned, 64-deep, 4-8 worker threads)
rather than a 31-thread `pread` pool — the whole reason is that the miss path is
latency- plus queue-depth-bound, not bandwidth-bound. Only correct if the RAM
copy does not fit: for Qwen4 the 12.11 GB of expert packs and the 21.76 GB n-gram
table would fit in 56 GB beside the dense set, but the table is deliberately *not*
brought into RAM (§3.8: it would evict the expert slabs to serve 2176 B a token), so the
SSD tier is for the expert misses and for running both models warm (R52/R73).

### 3.7 Kernel list (gfx906-specific, wave64)

| kernel | notes |
| --- | --- |
| `gemv_q8_batched` | decode, batch<=8: int8 dot, weights streamed 64 B/lane, one wave per output tile; short rows (nblk <= 32, i.e. K 320/640) take `k_gemv_q8s_narrow` with 4 or 2 rows in a wave -- 229 -> 596-607 GB/s at K=320 (R43); batch>=4 uses `k_gemv_q8s_batch_v7` (v6's packed tail plus 32 lanes per row), 22 us on 1280x2560 batch 8. Rows longer than 128 blocks (K 6144/10240) go through `k_gemv_q8s_deep` -- activation staged in LDS, one accumulator per row, one row per wave, 602-632 GB/s (R34/R37) -- via `launch_gemv_soa_any` |
| `mmq_q8_tile` | prefill: 64x64 int8 tiles, activation reuse in LDS, `V_DOT4` with 8 accumulators.  **Measured, and not the lever (R115)**: `bench/r31_tile.hip`'s K-sliced tile is exact but *staging-bound* (the head 415 us/token against the shipped arm's 270), because one slice of `T` activations costs `T*nblk*36` bytes per row group; the dense half's problem is the 64-lane reduction at depth (2.13x on the head), and `LPR=16` is the arm that recovers it (137 us, at the cost of reassociating the sum). `bench/r32_deep.hip` has the knobs and the mode decomposition |
| `attn_sink` | global layers: split-K flash decoding, Q8 K/V, online softmax, int8 QK |
| `qsa_score` / `qsa_topk` / `qsa_expand` | the indexer, **written (R55)**: the scan at **384-440 GB/s** (verified to 2.4e-07, and to 9.5e-07 on the file's own q/k at 3921 cells (R72); the 32-lane layout that got there is worth 3x over the first one), a top-512 by two-round histogram (**96 us a layer, launch bound** -- 10 kernels that each wait on the previous; measured, **not yet gated**: 8-110 of 512 off at the boundary), and the block->cell expansion (verified cell for cell).  **At 1M the indexer is 2.55 ms/token**; the gathered attention it selects is 0.22 GB |
| `kv_write` | the Q8 cell every layer-slot produces: one lane per 32-value block, serial inside it, the host packer's quantiser byte for byte; `k_kv_write_jobs` takes 48 cells in one launch (R35: 6.4 us per cell, 19 us for 48) |
| `gdn_step` | gated delta-net, **written and verified (R54)**: five kernels in `gdn.hpp` -- conv+silu, qk L2 norm, gate/beta, the step (32 lanes per state row, 8 rows a block, 480 GB/s warm / 335 cold on 4.19 MB), gated RMSNorm.  30 of Qwen4's 40 trunk layers; NemoChonk has 32 GDP recurrent sublayers (24 heads, dk128/dv64, Householder-3).  The step's arithmetic is 19% of its time; the other 81% is the 2.10 MB state, so the next lever is the four ramp-bound launches around it (0.21 ms/token, R54) |
| `router_topk` | 2048x256 (Qwen4) / 2560x512 (former Qwen3.8) GEMV + sigmoid/top-k, one entry point (`launch_router`): the selection uses `__ballot` instead of an index butterfly (+10-15%), and above 256 experts the GEMV's last block runs it in the same launch (1.20x at 512, 0.97x at 128 -- R39); NemoChonk uses a normalized-sigmoid top-10 over 512 experts |
| `experts_grouped` | applies K experts to their token groups, int8 dot, one wave per expert row-block.  For the model this box runs: `k_gemv_moe_union_iq3s` for gate\|up (29.8 us, 242 GB/s, K=2048 -> 64 lanes, no idle ones) and `k_gemv_moe_union_q4k_any` for down (**14.3 us, 330 GB/s**, K=512 -> 16 lanes, four rows per wave, bit-identical to the 64-lane arm, R53); for Qwen3.8's packs `iq2xxs`/`q2_0`/`iq4nl` at 2 rows per wave below 96 blocks (R21-R25).  **Lanes-per-row is still unapplied to `_q20`, `_iq4nl`, `_iq2xxs`, `_iq2xs`** -- their K=640/1152 unions run at 240/211 GB/s with 44-46 of 64 lanes idle (R53).  **On the current reference file this row has to dispatch on the tensor's type per layer** (R73): the unions exist for IQ3_S, IQ2_S, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ4_XS, IQ4_NL, Q4_K and Q2_0, `r26`'s switch knows only two of them, and **IQ1_M has no kernel at all** -- it is blk.1's gate\|up, 2 x 58.7 MB, and nothing else in the file.  **NemoChonk's local UD-Q4_K_XL is MXFP4/Q8_0/F32 (52 MXFP4 tensors) and needs MXFP4/Q4_K grouped-union kernels** |
| `qsa_topk`, exactness | **exact as a set since R84**: the boundary bin is collected and ranked by (score desc, index asc) instead of being taken in atomic-arrival order, so 0 of 512 ids differ from `qsa_topk_ref` at zero tolerance (rung 35, r24 at 16k/64k/256k/1M) -- and the reference's own exact selection is llama.cpp's 512 of 512 (R72).  Cost of the ranking launch: 35.6 -> 36.0 us a layer at 256K, 31.1 -> 36.8 at 1M.  R72's 168-of-512 gap is closed; what remains of the phase is P4's fusion |
| `ple_index` / `ple_gather` | the per-layer n-gram table, **written (R56)**: 16 (64-bit mul, xor, mod) chains a token (4.8-5.0 us; 153 ns/token when 32 are batched) and 16 IQ4_NL rows of 72 B gathered bit-exact from **11.52 GB** (2.8 us a launch, 110 ns a token batched).  It is a latency phase, not a bandwidth one: an 8 MB table costs the same as a 2 GB one, and the SSD tier would make it 1.6 ms/token (17%).  **The current file's table is Q8_0 (21.76 GB, rows of 136 B, 2176 B/token): the Q8_0 gather is the one kernel this phase is missing (R73)** |
| `mtp_verify` | batched forward of 4-8 drafted tokens + acceptance mask |

### 3.8 Engram (the "PLE" table)

Qwen4's is one tensor of **21.76 GB at Q8_0** in the current reference file (11.52 GB as IQ4_NL in the
previous one, R73): 16 heads of ~10 M rows x 128 values (`ple.ngram_size` 3, `heads_per_ngram` 8, so
`(3-1) x 8 = 16` heads), read for one layer only (`ple.layers` [1]).  A token gathers **16 rows of 128
values = 2176 B (Q8_0) or 1152 B (IQ4_NL) in 16 random reads** -- a latency problem in 11-22 GB, not a
bandwidth one.  The former Qwen3.8 engram table was 28.8 GB on SSD; NemoChonk has no PLE/engram table.

So: **the file, mmap'd, on the SSD -- and nothing else (decision, 2026-12-08).**  No pinning, no
pre-load, no LRU of hot rows and no copy into the RAM tier: 2176 B a token touches 16 random rows,
so the working set is the rows a session actually lands on and the page cache already holds them
after the first pass (R56: 110 ns a token batched when hot, 1.6 ms if every row came cold off the
SSD).  Spending 21.76 GB of the 62 GB RAM tier on the *table* would evict the 12.11 GB of expert
slabs that are read *every* step (22.3 MB), i.e. trade a per-step cost for a warm-up -- and R6's
"56 GB holds the experts *or* the table, not both" says the tier is for experts.  What is left is
one dedicated reader thread with its own queue and 1-token lookahead (the next token id is known
before the current step finishes) so a cold row's latency overlaps the step.  Keep it out of VRAM
entirely -- at 256K it would cost the whole expert arena (58% -> 0%).

### 3.9 Speculative decoding

Both models ship an MTP head, so use it rather than a second model: 1 layer each.
Qwen4's is the 41st block -- a full-attention, indexer-compressed block that is a
complete decoder layer plus `nextn` tensors, and the separate
`mtp-Qwen4-35B-A3B-Q8_0.gguf` (32 tensors, 2.00 GB) carries the whole block at Q8_0,
so drafting costs 2 GB of VRAM beside the trunk's 14.03 GB (R73; the GSQ-RCO file
carries the MTP block *inside* the model as blk.40, Q4_K, 0.49 GB).  NemoChonk ships an
external MTP GGUF (`mtp-Q8_0.gguf`) with adaptive depth 1..5; its port is separate.  Draft 4-8
tokens, verify in one batched forward, roll back KV by block. Expected 1.6-2.0x
(**untouched as of R72, and it is not a small add:** the MTP block lives in a second file, so the
loader has to hold two mmaps and resolve `blk.40.nextn.*` from the other one, and the harness needs a
rung that drafts and verifies -- rung 34 does not exercise it.  It is P6's whole remaining item)
at temperature 0 for code, less for prose. Secondary: prompt-lookup n-grams from
the conversation, which costs nothing and helps code badly.

### 3.10 Serving 256K

* Chunked prefill 8192 with KV write-through, so a 256K prompt starts producing
  after the first chunks. A 256K prefill is 7-22 minutes at today's rate; the
  only honest fix is prefill throughput (G4) plus the prefix cache.
* Prefix cache: hash of the token prefix -> KV blocks + GDN state (113 MB) +
  indexer state, dumped to the SSD. Qwen is unusually cheap to snapshot here
  because 75% of its layers are recurrent, not cached.
* Continuous batching with a per-stream page table; a long-context stream must
  not evict a short one's SWA ring.
* OpenAI-compatible HTTP + the same `/v1/chat/completions` surface the existing
  setup exposes, so `serve.sh` and pi keep working.

## 4. Phases and gates

Each gate is a number, measured with the harness from P0, on this machine.

| # | Deliverable | Gate |
| --- | --- | --- |
| P0 (1 wk) | harness: per-phase timers, bytes-per-tier counters, a PyTorch reference for `qwen4_exp`, int8-vs-fp16 microbenchmark | reproduce 42 tok/s with a phase breakdown that accounts for >=90% of the 23.8 ms |
| P1 (2 wk) | single-GPU runner: dense layers, embeddings, sampler, attention, `gemv_q8_batched`; Qwen4 without MoE | Qwen4 8K, temp 0: mean KL < 0.01 vs the reference; >=110 tok/s (the phase sum is 110-111, so the gate is "the runner does not lose the bench"). **The forward pass it wraps is done, its KL is 9.127e-03 at ten tokens (R76, inside the gate), and the runner exists and reproduces it (R78) at 8.8 tok/s (26.0 with the expert gather skipped). The >=110 tok/s half is 2x what llama.cpp (56.0) and Strata (49.2-66.9) achieve on gfx906 (R79), so it is a stretch gate, not a restatement of the bench.** **The KL's remaining 1.3x over the gate came from the KV cell, unless the cell changes first; the runner is what remains, and it is a scheduling exercise now, not a correctness one** |

The context size is a switch from P1 onwards: `include/gfx906-qwen4/ctx.hpp` defines 64k /
128k / 256k with the KV accounting, and both `bench/r6_layer.hip --ctx` and
`tools/roofline.py --ctx` take those names (R12).  At 256k the measured decode path
cost the former Qwen3.8 case 4.2 ms of attention (52 MB per step, because the
indexer keeps the working set at 2051 cells) and Qwen4-35B-A3B **1.03 ms** (22.3 MB
per step, 10 layers) -- the plan's keystone, measured (R45/R52).  The 1M context
Qwen4 declares is the same per-step cost with 11.41 GB of KV resident (R52);
R154 keeps that KV in pinned host RAM with a VRAM hot cache/mirror instead.

P2 status (2026-11-28, R21/R22): the expert GEMV and its union now read the pack the file
actually contains -- IQ4_NL down to 0.5625 B/value in registers, `V_PERM_B32` instead of an LDS
table lookup, 2 rows per wave below 96 blocks -- at 361-402 GB/s with the down projection 2.63x
faster than it started and Q8's repack beaten on both bytes and time.  The geometry was
re-read from the GGUF (expert width 640, so K=640 for the down projection and 2560 for
gate|up; nothing needs a third slot), which also retired R20's question.  The remaining two
packs on the same projection (30 layers are Q2_0 rather than IQ4_NL) are decoded too: Q2_0 is
2x fewer bytes and 1.25-1.37x faster (R23), so 36% of the expert bytes -- every down
projection -- now run from their shipped pack.  The remaining 64% -- the gate/up packs,
IQ2/IQ3_S family with 256-entry codebooks and per-value signs -- is measured too, on two members
(R24/R25).  The result inverted the family's own assumption: IQ2_XXS at 0.2578 B/value is the
fastest expert format measured (154-256 GB/s in the union) and IQ3_XXS at 0.3828 the slowest,
because a grid entry covering 8 values amortises the lookup that a 4-value entry cannot.  So
gate+up is **2.64 ms/token and 403 MB/token** packed (against 3.07 ms and 1.67 GB as a Q8 repack):
the packed form wins on both axes -- 4.12x fewer bytes and faster -- and there is no format
decision left for the three projections.  And the tier is now priced at those rates
(`tools/expert_plan.py --packs`, R26): the expert phase costs **6.5-9.1 ms/token** at 64k and
256k with the shipped packs, against 30.3 ms for a Q8 repack -- which is what R15 predicted and
what the arena arithmetic now shows, since the repack triples the slab and halves the slot count.
So the residual R10 measured is the binding constraint, not this path.

P2 status (2026-11-28, R29/R30): coverage is complete -- every expert format the file ships
(IQ4_NL, Q2_0, IQ2_XXS, IQ2_S, IQ2_XS, IQ3_XXS, IQ3_S) has a kernel and a measured rate, and
`tools/expert_plan.py --packs` prices the tier from all of them with no stand-ins: the shipped mix
is **9.00 ms/token** (4.26 decode + 4.74 miss), all-IQ2_XXS 6.52, a Q8 repack 30.30.  Two results
of that exercise are worth keeping.  First, the *time* barely depends on which of these packs the
model chose -- the shipped gate|up mix decodes at 172 GB/s against 166 for the best single format,
so the case for a repack is a bytes case (1.36x smaller arena for the same token time).  Second,
a 64-bit LDS gather costs two phases where two 32-bit ones do not: storing the wide grids as dword
halves took IQ2_S from 129 to 182 GB/s (R30), which is the kind of thing to check before blaming a
format.  The number that was unexplained (IQ2_XS at 116-135 GB/s, 1.6x behind its structural twin) is now
explained by elimination (R49): not the 2-byte index loads (padded 76/80 B blocks with dword/qword
loads buy 1-3%), not LDS bank conflicts (the packer's stream is 66% one grid entry, and a uniform-index
control costs 2-4%), not the grid's 4 KB footprint (IQ2_XXS is unchanged at 4 KB and 8 KB).  R50 then
found it by ablation: **one 8-bit load per sub-block**, `blk.scales[ib]`, 58 bytes from the index words
the lane already fetched.  Deleting only that load takes the union from 39.22 to 21.78 us (1.80x);
deleting only the arithmetic it feeds takes 0.34 us.  A repack that puts the scale bytes in their own
row-major array, read once per row instead of once per word, recovers 7.7 of those 17.4 us -- **1.25x,
121 -> about 150 GB/s useful** -- and costs 8% more bytes and 7% of the GEMV, so it is an arena layout, not
a wholesale replacement; the rest of the cost is the read itself, since the 16-bit index+sign word has no
spare bit for the scale nibble.  R51 then closed the remaining theory: LDS bank conflicts and read width do
not matter here (two bit-identical LDS relayouts, one conflict-free sign table and one 64-bit grid read,
both under 0.3%), and what is left is `negate4`'s arithmetic -- 34% of IQ2_XS's union and 1% of IQ2_XXS's,
which no layout removes.  Net effect on the pack choice: IQ2_XS goes from 1.42x behind IQ2_XXS's decode rate
to 1.14x behind, so XXS versus XS is now a bytes-and-quality call.  What remains before P2 can close is the arena
driven by these kernels in the engine rather than in the bench.

P2 status (2026-11-28, part 1): the policy is planned from this machine's own expert profile
(rank order, static start beats LRU by 5.6 points, hit vs slots not saturating: R14), and
the movement is measured (14.1 GB/s, byte-exact, but 41x the compute it feeds, so the
fetch must be issued layers early: R15).  The one prerequisite R15 found is not in the
plan's wording: **the expert GEMV must decode the pack (IQ2/IQ3/IQ4), not a Q8 repack**,
because Q8 SoA is 1.9-2.4x the bytes and that is 2.4x the arena and 2.4x the movement.
That decode now exists for the format that carries half the expert bytes -- IQ4_NL down to
3.0 MB per expert slab against 5.6, at 361-402 GB/s, and cheaper in time than the Q8 repack
(R21/R22 above); the Q4_K arm R16 built is the counter-example, since it has no K=640 shape
and spills at 3 slots.

P1 status (2026-11-28): the kernels exist and are measured individually --
`gemv_q8_batched` (`k_gemv_q8s_batch_v7`, R6/R7), `rmsnorm+quantise`, `attn_*`,
residual add and the sampler (R10) -- and `bench/r6_layer.hip` composes them into
one layer with a per-phase breakdown and a CPU reference per phase -- and since R28 on the
*shipped* expert packs (IQ2_XXS gate|up, Q2_0 down) rather than the abandoned Q8 repack, which
puts one Mini-shaped layer at **185.6 us and a 103.7 tok/s projection**, the expert phase being
1.24x faster for 3.2x fewer bytes than the repack -- and **0.173-0.178 ms/layer and 109-111 tok/s**
since R38 set rows-per-wave to 1 on the dense GEMV (qkv 415 -> 523 GB/s, out-proj 404 -> 502).  The runner itself is **one quarter written**: `include/gfx906-qwen4/loader.hpp` +
`bench/r16_loader.hip` mmap a shard, resolve every tensor, dequantise the dense formats the kernels
cannot read (BF16/F32/F16/Q8_0/Q6_K, cross-checked against llama.cpp's decoders on real bytes), and
run three real tensors through their kernels -- the router (BF16, 8.58 us), an in-place IQ3_S
attention gate (40.5 us, 2.0e-07) and a Q6_K projection (35.9 us, 466 GB/s) -- all correct on the
file's own data (R32).  R33 closed the two gaps R32 named: every dense format in the file now has a
decoder (Q4_K, Q5_K, IQ4_XS added; Q4_K's 0.297 GB turn out to need none at all, since `q4k.hpp`'s
kernel reads them in place at 331-342 GB/s), each one diffed against llama.cpp's `dequantize_row_*`
on real rows and exact to the bit -- which is how R32's Q6_K decoder was found to have been reading
from two bytes past the start of every block, so **0 of the dense bytes are missing a decoder and
18.0% need no conversion**; and the load path is threaded to **1.8-2.4 GB/s at 16 workers** (0.38 at
one, and *slower* at 24-32), i.e. **1.4-1.9 s** for the planner's 4.12 GB dense set against R32's 14 s
(`bench/r17_dense`, R33).  Still missing: scheduling, the forward
pass and its KL gate, and an AVX2/the GPU **quantiser** -- the ablation shows the repack is
the load path's hot half (2.6 GB/s against the dequantiser's 3.9).  The wide rows R33 flagged are
done (R34/R37): 1.19 GB of the dense set -- 48 tensors at K=6144 and 193 at K=10240, 29% -- could not
run at all, and `k_gemv_q8s_deep` now reads them at **602-632 GB/s** on the 2560-row shape and
372-382 on the 320-row ones; rows per wave turned out to be the second axis (1 beats 4 on both
shapes, 16% and 1.8x), so the bucket is **3.1 ms/token, 13% of the 23.8 ms breakdown**.  What is
left there is launches, not kernel: 193 tensors x 4 launches is ~772 launches/token, so a layer's
wide rows want one launch (P5/PLAN 3.6's rule).  The KV write -- the cell every layer-slot
produces, which every bench here had been filling from the host -- exists now (R35):
`k_kv_write` / `k_kv_write_jobs`, byte-identical to the host packer, checked by writing 1024 cells
and attending over them (1.6e-07 against CPU attention on those same bytes).  R48 found the cost was
32 single-byte stores per block, not the 2 kB: `k_kv_write_vec` writes the same bytes with two 16-byte
stores in **3.4 us** (1.7-1.9x) and the batched form 48 cells in **5.1 us** (0.1 us/cell, 3.9x), so
the phase is **163-172 us/token for Mini's 48 slots (1.8-1.9%)**, 41 us for Qwen3.8's 12 and
**3.97 us per layer x 10 = 39.7 us for Qwen4's (0.40%, R52)** -- and it is
in the layer's table and its graph now, where the projection had been omitting it since R10.  Buying
the rest back means the attention reading the current cell from its fp32 source (a tail path, ~0.1% of
its bytes) so the packed write can be one launch per token: **5.1 us instead of 163**.  Filling the
cell on the host would cost 1.3-1.6 ms/token.
That last number is the graph's case in one line.  The **tokenizer** is done too (R36): a GPT-2
byte-level BPE with the file's `qwen35` pre-tokenizer and 247587 merges, at **5.5-5.7 MB/s**
(0.18 s for a 256K-token prompt, 0.18 s end to end against llama-tokenize's 0.45 s) and -- the gate
that matters -- **28 of 28 corpus prompts tokenize to identical id lists** against llama.cpp's
tokenizer, plus a 200 KB file and a 133 KB base64 blob.  Two things that cost a rewrite each: the
pre-tokenizer is a scanner whose branch order *is* the specification, and BPE has to be a (rank, left)
priority queue -- a rescan is exact but quadratic in the piece length, which a 5000-character
markdown rule turned into 377 ms against 1.6 ms.  Attention is
measured to its structural limit (R27): the split/4-dim kernel is three additive
pieces of roughly equal size at 256k (K loads + overhead, int8 dots, V reads), and
the grouped-head rewrite the plan had pencilled in is 9% *slower* because the K/V
re-reads it removes are L2-served.  What is left for it is the architecture, not the
kernel: Mini's 4.65 GB of global-slot KV per token was the number to attack then, and
that target is gone with Mini (R52).  For the two Qwens the kernel is already inside the
budget -- Qwen4's attention is 53.3 us of 220 per layer, 24% -- so attention's share of
the token is a *layer count* question, not a kernel one.
| P2 (2 wk) | MoE: router, grouped experts, 3-tier arena, planner; int8 QK attention | Qwen4 GSQ-RCO IQ3_XXS 8K: >=110 tok/s single stream, hit rate measured on a Qwen4 routing trace |
| P3 (2 wk) | the `qwen4exp` half: **GDN step (R54)**, **QSA indexer (R55)**, **PLE read (R56)** -- all three written, and the engram insert `build_ple` composed (R66/R69); NemoChonk replaces Qwen3.8 as the other-model port target (no gate yet) | **Qwen4 8K >= 110 tok/s**, KL < 0.01; NemoChonk port gate TBD. **The indexer's selection is exact at a rejecting context (R72, 512 of 512) and its top-k kernel is exact against that selection since R84 (0 of 512 at zero tolerance, for one launch)** |
| P4 (2 wk) | 256K serving: KV classes, block-LRU, chunked prefill, prefix cache; the ctx-vs-arena knob; R154 host KV + hot cache + mirror | **Qwen4 at 262144 ctx >= 110 tok/s** and NemoChonk port TBD; KV per step <= 25 MB; 1M >= 90 tok/s with the KV tiered.  R154 batch 4 aggregate 114.1 tok/s / batch 2 fox 106.8 tok/s at 262144; single 62.3 tok/s (compute-limited) |
| P5 (2 wk) | launch-light graph, fused router/norm/residual, int8 MMQ prefill | residual (non-weight time) <= 7 ms; prefill >= 500 tok/s at 32K. **`mmq_q8_tile` does not exist yet and every number in `MEASUREMENTS.md` is decode-shaped, so this phase starts from a kernel plus a harness that can measure prefill at all** |
| P6 (2 wk) | batched decode B=4, MTP draft/verify | >= 95 tok/s aggregate at 256K (**MET R154: 114.1 batch4, 106.8 fox**), MTP >= 1.6x on code (1.97x R149/R154), no KL regression; adaptive low-acceptance fallback added R154 |
| P7 (2 wk) | soak + server: 8 h run, RSS/KV stability, OpenAI API, `serve.sh` integration | 8 h, 0 leaks, p99 stable, drop-in for port 8081 |

12-14 weeks part time, ~8 full time, with P0-P4 being the real project and
P5-P7 the payoff.

*Revised 2026-12-07, after R58-R72.*  What the harness changed about these gates: **P1's correctness
work is finished** (R71: the whole model, ten tokens, KL 1.30e-02 nats, argmax exact), so P1 is now a
scheduling job and the remaining 1.3x over its gate is a **KV-cell decision that has to be made before
the runner is written** (§7 item 1) -- the cell is the only term in that KL that grows with context.
**P3's last kernel defect is closed** (R72's `qsa_topk` 168 of 512 at a dense boundary -> R84: 0 of 512
at zero tolerance, the boundary bin ranked instead of taken in arrival order) and its selection is
otherwise exact.  **P5 starts from zero**: `mmq_q8_tile` does not exist and no harness here can time a
prefill.  P6/P7 are unchanged and still gated behind the runner.

### Status against those gates (2026-12-07, R1-R72)

| gate | what it asked for | where it stands |
| --- | --- | --- |
| P0 | harness: per-phase timers, bytes-per-tier counters, int8-vs-fp16 microbench, reproduce 42 tok/s with a >=90% breakdown | **done** (with one defect found and fixed in R46: the `--ctx` plan timed a 262144-cell Mini slot out of a 2051-cell Qwen buffer -- 285 MB past the end -- and its `attn us/tok` column only became a real measurement when the buffers were sized to the largest read): `bench/r1..r9`, the phase breakdown (R10-R13), the int8 ceiling (R3), the tier counters (R14/R15) and the arena trace (R17/R18) |
| P1 | single-GPU runner: dense layers, embeddings, sampler, attention, GEMV; Qwen4 8K KL < 0.01 and >= 110 tok/s | **the correctness side is whole-model and its KL is measured: at ten tokens 1.30e-02 nats (1.87e-02 bits) with the exact argmax, at one token 1.5e-03 (R71)** -- so the gate is missed by 1.3x, and the error is the KV cell's rotated-q8 format (R65/R67), not a kernel; the cache is what has to change, and R68 shows the chain saturates (three links are no worse than two) so 40 layers do not compound it. **kernels done and composed** (`r6_layer`: 0.173-0.178 ms/layer at Mini's geometry (dropped, R52), **292 us at Qwen3.8's own geometry = 67.1 tok/s (R41-R43)** and **195.1-197.8 us at Qwen4-35B-A3B's = 108-113 tok/s on the packs that file ships, R52/R53**, on the shipped expert packs after R38's rows-per-wave change, every phase against a CPU reference); **load path done** (R32/R33: mmap, every dense format decoded and diffed against llama.cpp's decoders on real rows, 18.0% read in place, 4.12 GB dequantised+packed in 1.4-1.9 s on 16 threads); **every row length runnable** (R34/R37: the 1.19 GB of K=6144/K=10240 rows at 602-632 and 372-382 GB/s, one launch, 3.1 ms/token); **KV write done and measured in place** (R35 byte-exact and round-tripped against CPU attention; R48: 3.4 us/cell with 16-byte stores, 5.1 us for 48 cells batched, in the layer's phase table and graph -- 1.8-1.9% of the Mini token, 0.29% of Qwen's); **tokenizer done** (R36: 28/28 prompts identical to llama.cpp's ids, 5.5-5.7 MB/s); **both layer classes agree with a reference forward** (R58-R61: `bench/r26_forward.hip` computes layer 0 of the real shard end to end -- attention path, both mixer passes, the router, 8 of 256 routed experts on the shipped IQ3_S/Q4_K blocks, the shared expert and the residual it hands on -- from its own bytes and compares 18 rungs / 68 values against llama.cpp's own tensor dump of the same token in 0.38 s; all 68 pass, the delta rule's returned state, the PLE gather, both grouped RMSNorms and the router's sigmoid bit-identical, the whole chained ffn mixer at 8.5e-08, and the one large number -- 0.5% on the routed experts -- the Q8_0-vs-Q8_K activation difference, i.e. the KL gate's floor rather than a kernel defect; and R61 adds the **attention layer class** -- block 3's q/k/v, the per-head RMSNorm with a broadcast gamma, the **partial NEOX rope** (a new kernel, and checked at position 1 because at position 0 the rotation is the identity), the indexer's projections, the output gate and the out projection, against a second dump with a ten-token prompt; R62 then composes the two: the last token's attention over the ten cells the **engine's own KV writer** produced, 3.6e-07 against a host decode of those bytes and 8.2e-03 against the reference, whose cache is q8_0 *and* Hadamard-rotated -- a quantisation floor, not a kernel one; R63 then closes the last composition gap a single-token dump cannot show: **ten tokens through the recurrent path with the conv window and the delta-rule state carried**, at 1e-06 on the chained arm's every position, the window bit-exact, plus a control arm that zeroes the window and is 4.79 off; 24 rungs, 227 checks, 0.70 s). R64 then composes a *layer*: rung 25 feeds the token embedding in and reads `l_last` out through 28 launches and five host ops with no dumped intermediate -- 4.8e-07 on `hc_mixed`, 6.6e-07 on the whole GDN block, the router's own top-8 exact, `ffn_out` 4.1e-03 and `l_last` **4.5e-03**, which is the per-layer composition error and the number the KL gate starts from (it is the expert packs' Q8_K-vs-Q8_0 floor, not a kernel); 25 rungs, 234 checks, 0.66 s.  R65 then does the same for the attention class: rung 26 runs block 3's attention path from `l_last-2` to `hc_combine-3` (ten tokens in order, each attended over the cells the engine's own writer had written -- the cell order is the mask), 2.4e-07 on the mixer, 8.9e-08 on the gate, 1.4e-02 at `attn_pregate` (the reference's rotated cache) and 1.6e-03..1.0e-02 on the residual, and rung 27 runs block 3's **ffn half**, which no rung had ever executed (2.4e-07 isolated, the routing set exact 10/10, `ffn_out` 3.4e-03, `l_last` 2.1e-03; chained 2.7e-03..4.0e-03).  R66 then chains two: layer 1 on layer 0's own residual, which is also the first composition of the **engram insert** -- `build_ple` is not the gather R56 verified but `res + gated + conv_out` (two BF16 projections repacked Q8, three grouped norms, a per-stream signed-sqrt gate, a dilated depthwise conv), because layer 1 is the `ple.layers` layer.  The gate is 1.3e-04, the gated value 1.1e-03, `l_last-1` **1.8e-03 isolated and 4.3e-03 two layers deep** -- the composition error does not compound, which is the number a 40-layer KL < 0.01 needed.  R67 then crosses the layer classes: **block 3 -> block 4 across ten tokens with the conv window and the delta-rule state carried** (`gdn_layer` grew a caller-owned `GdnCarry`, so the state belongs to the stream, not the function): 3.4e-03..4.2e-02 on block 4's mixer, the routing set exact, **4.5e-03..1.9e-02 on `l_last-4`** -- block 3's own residual is 4.0e-03 (its rotated 8-bit cache) and the recurrent layer multiplies it by ~5x through its norm, so a chain is as good as its worst layer times the next one's amplification, and the KL budget belongs to the KV format first.  R68 adds a third link (block 5 on block 4's own residual) and answers the question the whole P1 method rests on: **the error saturates rather than compounding** -- 4.3e-03 two recurrent layers, 1.9e-02 across the worst-cached attention block, **1.66e-02 with one more layer**.  The mechanism is `hc_norm` renormalising the residual at every layer boundary, so amplification happens only inside a layer (~3x, R64); 40 layers therefore do not cost 40 x 4.5e-03, and a KL budget is set by the KV cache's *format* (R65's 1.4e-02 at ten cells), not by chain length.  R69 carries the **engram's conv history** (4 taps x dilation 3, nine tokens of state) through layer 1 across ten tokens (3.0e-04 on the conv -- a wrong history would be ~1.0 off), closing the last per-stream state.  R70 closes the top of the graph: the **final mixer** (qwen4exp's output norm) at 7.8e-08 and the **LM head's 248320 logits** at 1.7e-02 (max abs 2.4e-01 on a 14.5 scale) **with the exact argmax and the exact ordered top-5**, so a KL budget is split evenly between the residual chain (1.7e-02, R68) and the head (1.7e-02), and neither alone can move a sampled token.  R71 then runs the **whole model**: forty blocks, ten tokens, embedding to logits, with the chain checked at `l_last-0`, -1, -3, -4 and -5 per token (2.0e-03..5.0e-02) and **KL 1.30e-02 nats (1.87e-02 bits) at the last position, argmax exact**; one token is 1.5e-03, so the growth is the KV cache's rotated q8 cell (R65) and nothing else, and **P1's 0.01 nats gate is missed by 1.3x from the cache format rather than from a kernel**.  Finding that cost one real bug (the file ships **IQ4_XS** gate|up for blk.24..39 and IQ3_S only for blk.0..23 -- NaN at exactly layer 24 -- so `moe_gate_up` now dispatches on the tensor's type and `iq.hpp` has an IQ4_XS union checked at 5.6e-09) and one harness trap (`launch_head_rmsnorm(x, w, out)` writes the batch's output into a 256-float gamma when the pair is swapped, which clobbers whatever the allocator put next: here the layer's residual, right after every other tensor had been verified).  R72 then puts the indexer at a **rejecting** context (3921 cells, 980 pools, 512 kept): the scan is 9.5e-07 against its CPU reference and **the exact selection is llama.cpp's 512 of 512** -- so PLAN R4's recall risk is not a model problem at this context, measured rather than assumed -- while the GPU top-k (`launch_qsa_topk`) gets 168 of 512 wrong, resolving a 1.1e-03 dense boundary bin by index order; that is the one kernel in the harness with a known disagreement, and P4's "top-k needs fusing" (R55) is now also "needs a third refinement round or an exact boundary pass".  Missing: the **runner itself** (scheduling, the sampler, prefill batching) and the prefill-throughput gate -- the correctness side is whole-model and its selection is context-verified |
| P2 | MoE: router, grouped experts, 3-tier arena, planner; Qwen4 >= 100 tok/s, hit rate on its own trace | **kernels and formats complete** -- every pack either model ships has a kernel and a measured rate (R21-R30 for Qwen3.8's seven formats, **R52 for Qwen4's IQ3_S gate\|up at 245 GB/s and Q4_K down at 118 GB/s**); the tier is priced at 9.00 ms/token for Qwen3.8 (R26/R30) and its hit anchor is 0.868 (R31), while Qwen4's arena is 58% resident at 256k and has **no trace yet** (R52). Missing: the arena driven by these kernels inside a runner (the planner is a model, R14/R17/R26) |
| P3 | the `qwen4exp` half: GDN step, QSA indexer + gather, PLE reader; Qwen4 >= 110 tok/s, KL < 0.01 | **complete:** at a rejecting context (3921 cells, 980 pools, 512 kept) the scan is 9.5e-07 and **the exact selection is llama.cpp's 512 of 512** (R72), and the kernel that produces it is exact too since R84 -- 0 of 512 at zero tolerance, one extra launch, the boundary bin ranked instead of taken in arrival order. **complete (R54-R57).** The GDN step (five kernels; 12.6 us/layer cold for a 2.10 MB state, verified to 4e-07 against llama.cpp's recurrence), the indexer (scan at 384-440 GB/s verified to 2.4e-07; top-k exact and 3x faster at 31-36 us a layer; **0.84 ms/token at 256K and 1.93 at 1M**), the PLE read (hash 1024/1024, gather bit-exact, 110-155 ns/token batched). **Every phase of a Qwen4 token now has a measured kernel and a cost** |
| P4 | 256K serving: KV classes, block-LRU, chunked prefill, prefix cache; Qwen4 >= 110, NemoChonk port TBD at 262144 | **mechanisms landed (R137-R154):** hybrid-residency chunked prefill at high ctx, exact session prefix-state cache (async snapshots, atomic RAM/disk spill, persistent disk index), shared-prefix reuse, mixed prefill+decode, continuous batching server, SSE/cancellation/chat API, host-pinned KV + VRAM hot cache/mirror (R154). **R154:** 256K batch2 fox aggregate 106.8 tok/s and batch4 p1820 114.1 tok/s (>=95 aggregate MET); single 62.3 tok/s; full 234560-token prompt at ctx 262144 completed (365 tok/s); ctx 256K max-batch4+mtp4 and 1M max-batch2 now start. Still open: >=110 single (compute-limited) and NemoChonk port. Indexer recall exact at 3921 cells (R72/R84); accounting: Qwen4 KV ~2.85 GB at 256K, 22.3 MB/step. |
| P5 | launch-light graph, fused router/norm/residual, MMQ prefill; residual <= 7 ms, prefill >= 500 tok/s | **prefill numeric gate met (R153):** 4K prompt **939 tok/s**, 29.3K prompt ctx 32768 **904 tok/s** at chunk 256/full residency (R138-R139 got there from 814-840; R150 kept 4K/30K intact). **Graph/fusion:** measured out of the critical path (R40/R46; 0% graph change, router ballot+fuse R39, norm+residual fusion R46/R47). **Still open:** dense tail / per-token remainder / GDN scan vs llama.cpp (PREFILL §3: LPR16 reassociates sums, K-split stream-K unpriced), and 256K hybrid throughput (P4/P6). |
| P6 | batched decode B=4, MTP draft/verify; >= 95 tok/s aggregate, MTP >= 1.6x | **partly landed (R143-R150):** `--batch N --prefill-chunk P` shares dense/MoE projections (~950 tok/s aggregate prefill, ~156 tok/s aggregate decode on short prompts; `--serve --max-batch 4` continuous batching ~985 tok/s aggregate prefill / ~164 tok/s aggregate decode); exact `--mtp 2|4` block-40 self-speculative decode (fox 1.91x, code 1.67x; R147/R149 QSA-indexer rollback 1.93-2.06x) wired into `--batch`/`--serve` (R148) and QSA-active contexts (R149); hybrid prefill grouping + spare LRU (R150) raises 128K/256K prefill 6.2-6.6x. **Still open:** >=95 tok/s aggregate at 256K (R150 batch2 short fox 35.2 tok/s aggregate with 137 resident), MTP throughput on low-acceptance long prompts, batched multi-sequence verify / MTP cache snapshots as optional perf follow-ups. |
| P7 | soak + server: 8 h, 0 leaks, OpenAI API, serve.sh | **server surface landed (R141/R144/R145/R150-R152):** persistent in-process HTTP server `/health`, `/stats`, `/completion`, `/v1/completions`, `/v1/chat/completions`, `/v1/models`, continuous batching, exact bounded session cache with persistent disk metadata, SSE streaming + cancellation, structured OpenAI errors, n_predict ctx clamp. 30 s 3-client mixed soak: 213 requests, 0 errors, stable fds, +46 MB bounded cache. **Chat template / tool calling landed (2027-01-02):** Qwen4 template renderer matches 15/15 Strata golden cases; `/v1/chat/completions` parses `tools`/history `tool_calls`/`role=tool`/`reasoning_effort`/`enable_thinking`/`preserve_thinking`, splits `<think>` into `reasoning_content`, emits OpenAI `tool_calls` in non-stream and SSE, and ends on Qwen4 EOS with `finish_reason` stop/tool_calls/length; `qwen` alias defaults to this engine (`QWEN4_ENGINE=llama` fallback). **Still open:** 8 h leak/RSS soak + p99 latency measurements, auth if exposed beyond loopback. |

So: **P0 is complete, P1's forward pass is verified end to end on the model this box actually serves
(R71: forty blocks, ten tokens, embedding to logits, KL 1.30e-02 nats, argmax exact), and P1-P3 are
kernel-complete with one named defect** -- the KV cell's format is what the KL is made of (1.3x over the
gate, R65/R67/R71); R72's top-k exactness gap is closed (R84: 0 of 512, one launch).
Qwen4-35B-A3B at its own geometry costs 195.1-197.8 us/layer on the packs the file ships; its token is
30 recurrent + 10 attention layers with the GDN step priced on a cold state (R52-R54), plus the
indexer (R55/R57) and the PLE layer (R56), which come to **~10.0 ms/token = 100 tok/s at 256K** and
11.1 ms = 90 at the 1M it declares -- with the load path (R33), every row length (R34), the KV write (R35) and
the tokenizer (R36) done.  **Every phase of a token now has a measured kernel**; what is missing is the
runner that issues them (P1's scheduler and sampler, P4's KV tiering, P5's prefill) and the KL gate's
last 1.3x.
The gate stopped being a method question in R58 and is now a measured number: `bench/r26_forward.hip` +
`tools/golden_extract.py` take
llama.cpp's own forward pass, dumped value by value at exact precision, as the thing to agree with, and
layer 0 of the real model agrees with this repo's kernels to 1e-06 on every rung but the routed experts
(R59 added the mixer, R60 the whole ffn half, R61 the attention class, R62 the KV-write/attention
composition, R63 the recurrent path across ten tokens with its state carried: 24 rungs, 227 checks,
0.70 s -- the two new kernels are the per-head RMSNorm and the partial rope; R64 then the layer as one
composition (25 rungs, 234 checks, 4.5e-03 of the reference) and R65 the attention class the same way
(26/27, ten tokens, 4e-03), R66 then two layers (4.3e-03 two deep) -- 29 rungs, 347 checks, and the
harness's first numbers that are whole layers and chains of them; R67 crosses the layer classes at
1.9e-02 and R68 shows the chain saturates (1.66e-02 at three links), so the number extrapolates; R69/R70 close the
last state and the head, and R71 runs all forty blocks: **KL 1.30e-02 nats at ten tokens, argmax exact**,
1.3x over the gate and set by the KV cell; R72 makes the indexer's selection exact at 3921 cells; R73/R74 move all of it to the GSQ-RCO file
and re-measure).  36 rungs, 545 checks, 21 s.  The expert rungs are 0.5%
off and would stay 0.5% off under any kernel change: llama.cpp quantises the *activation* to Q8_K (one
scale per 256 values) for IQ3_S/Q4_K and this engine stages Q8_0 (per 32), which is the number the KL
gate has to be measured against.  R63 found that this floor does *not* live on the recurrent path --
llama.cpp's vec_dot type for a Q8_0 weight is Q8_0, so the two engines reproduce each other's Q8 path at
1e-06 -- but R74 finds it does live on every dense weight the new file ships as Q4_K/Q5_K/Q6_K/IQ4_XS and
on the F32 router, where it is what moves 3 of 8 experts.  That whole-graph comparison is done
(R71; re-measured on the current file by R74): ten tokens through all forty blocks give **1.340e-02
nats with the exact argmax**, and the growth from one token (1.5e-03) is the KV cell's format, so the
remaining KL work is a *cache-format* decision (Q8 rotated cells, R65) rather than a kernel or a chain
problem.  What is missing for P1 is not the forward pass but the runner around it: a scheduler, a sampler,
chunked prefill, and the 8K prefill+decode loop whose numbers R41-R43/R52/R71 only project.  The
runner itself exists since R78 and is **26 tok/s at 4K on the host arithmetic and 46 tok/s with the FFN
half and the mixer tails on the device** (`--device-ffn`, R86-R88; the MoE half needs all 256 experts
resident, i.e. 4K-32K), 30.2 at 128K and ~27 at 256K with the arena; the host-arm token is 38.5 ms of
which ~8 ms is host wall clock with the GPU idle, and the device-arm token is 21.8 ms against a
11.5-14 ms weight-streaming floor (§7 item 3d).

## 5. Risks and the experiments that kill them early

| risk | why it could hurt | test (when) |
| --- | --- | --- |
| **R1** int8 dot does not beat fp16 on gfx906 | scale folding and int32 accumulators may not reach the 26 TOPS peak; if int8 GEMM is <1.3x fp16 at our shapes, the whole quant plan is wrong | P0 microbenchmark: 2560x640x512 and 2304x1152 GEMM, int8 `V_DOT4` vs fp16 MFMA vs fp16 with Q8 weights dequantised on the fly. 1 day. |
| **R2** expert popularity is not Zipf enough | the 82% hit anchors one capacity point; if coverage saturates flat, more slots buy nothing and B=4 union growth is worse than 2.2x | **measured once (R31)**: on a real 372-position trace the anchor is 0.868 (LRU) / 0.887 (profile-static) against the model's 0.823, and coverage is 50 / 69 / 89 / 99.8% at 1500 / 3000 / 6005 / 12000 slots -- so the model is *conservative*, not optimistic. Remaining risk is variance across workloads: traces from several long sessions, one `--dump-routing` run each |
| **R3** the 12.8 ms residual is something unexpected | if it is really KV spill traffic, the 256K plan changes shape | P0's phase breakdown; `rocprof` on the attention phases |
| **R4** indexer top-k recall at long context | gathering 2051 of 262144 cells is only correct if the indexer is good at 256K; the model was trained to 262144 so it should be, but verify | **measured at 3921 cells (R72): the exact selection is the reference's 512 of 512, and the scan is 9.5e-07 of its CPU reference -- so the recall risk is the selection's *exactness*, and the kernel that produced it is exact too since R84 (0 of 512).** P3: compare 256K output with full (non-sparse) attention on a 32K prompt, KL < 0.02 |
| **R5** gfx906 is unofficial in ROCm 7.2 | toolchain churn (this box already has a downgrade script), MFMA/int8 intrinsics may be untested on Vega20 | pin ROCm + hipcc version in the repo; keep an fp16-only build |
| **R6** RAM tier exhaustion | 56 GB holds Qwen3.8's 40 GB of experts *or* Qwen4's 12.11 + 21.76 GB, not both warm | run one model per process; Qwen4 alone is comfortable (12.11 GB of packs beside 1.92 GB of dense weights, R73) |

## 6. What hardware money would buy (only after G4)

* **2nd Radeon Pro VII / MI50 32 GB (~150 GBP used)** — the best value on this
  box: +32 GB VRAM takes Qwen4 from 84% of its expert slabs at 256K to **100%**
  (12.11 GB of packs beside 2.85 GB of KV and 1.92 GB of dense weights -- it fits
  in 32 GB with room for the 1M KV, R73), which is the difference between an arena with
  a miss path and none at all. Estimate 1.3-1.8x on Qwen4, 1.5-1.8x on Qwen3.8.
  A 2990WX has 64 PCIe 3.0 lanes, so a second slot at x8 costs nothing
  measurable for weight streaming.
* **RAM 62 -> 128 GB** — removes the SSD from the miss path and allows both
  models to be warm at once. Cheaper than a GPU, helps the planner immediately.
* **NemoChonk-Nano-95B-A7B-Preview (49.72 GiB UD-Q4_K_XL / 63.33 GB native
  BF16+MXFP4)** — replaces the former Qwen3.8 scale note; still needs
  host/SSD expert streaming or multi-GPU (6x MI50 class) and is not a single-16-GB
  target.  A gfx906 port needs MXFP4/Q4_K kernels and DSA/GDP state support.
* A faster SSD only helps after RAM is exhausted, so it is last.

## 7. What to do next (rewritten 2026-12-07, after R72)

The old version of this section was a week-1 checklist written before any of the kernels existed.
Four of its five items were done and one was never done, so it is replaced by the list the evidence
actually points at.

*Fate of the original five:* the int8-vs-fp16 microbenchmark (item 3) became R1/R3/R6 and the answer
is in §3.5; the PyTorch parity reference (item 4) was superseded by something much better -- llama.cpp's
own dumped forward pass, value by value at exact precision (R58), which is now the harness's whole
method; the per-phase instrumentation (item 2) became P0's phase table; the 262144 test on the *existing*
engine (item 1) is not recorded as having been run at all: the accounting of R45/R52 (a Q8 cell is 1088 B, so
256K is 2.85 GB and a step reads 22.3 MB) answered the sizing question it was meant to answer, and it is
now the cheapest remaining *external* check rather than a blocker.  Hugepages (item 5) are still `vm.nr_hugepages=0`: free, and it only matters once the
miss path is real.

**The short list, in the order that de-risks the most per hour:**

0. ~~**Re-establish the harness on the new reference file (R73).**~~ **Done, R74** -- the harness
   is 545 of 545 on the new file and the KL is re-measured through the gate (item 1 below, done in
   R76).  Kept for the record:
   the goldens were re-dumped
   (2026-12-08; the old set is archived in `build/ref-UD-Q3_K_XL/`), and r26 against the new file
   failed 13 checks in rungs 1-15 at 1e-2..1e-1, then died in a GPU memory fault before rung 16.
   Three separate causes, cheapest first: (a) **rung 1 is NaN** because `ple.hpp` decodes IQ4_NL and
   the table is Q8_0 (136 B rows, `2176 B`/token in reads, not 1152) -- one gather arm; (b) **the
   dense rungs lost their tolerance** because "dequantise and repack Q8" was lossless only while the
   file shipped Q8_0 dense tensors (`attn_qkv_gate` is Q4_K on blk.0 and IQ4_XS on blk.1, `ssm_out`
   Q6_K/Q5_K) -- either a native-format GEMV per type, or keep the repack and add R62's second
   check against a host decode of the engine's own bytes; (c) `moe_gate_up`'s dispatch and the
   missing IQ1_M union (see §3.7).  Nothing below could be re-measured until (a)-(c) were done.
   (a) is the Q8_0 gather arm; (b) is R74's floor -- the repack stays and the dump tolerances are the
   measured floor -- and (c) is `moe_union` + the IQ1_M kernel, which rung 16b now checks against its
   own dot at 7.2e-07.
   The **indexer golden (rung 35) is re-dumped from a different long prompt** (3768 tokens, 960 pools,
   512 kept) because the original 3921-token prompt was never stored -- the golden is the reference's
   own answer on that prompt, so this is valid, but R72's 980-pools geometry does not repeat exactly.
   rung 34's blk.24 sub-check is also IQ4_XS-specific, and blk.24's gate\|up now ships IQ3_S (so does
   its `down`).

1. **~~Put the 64-value rotation in the cell, then re-measure the KL.~~ DONE (R75 priced it, R76 ran
   it).**  The cell stayed at 1088 B; K and V are rotated by the 64-value Hadamard at the write, q the
   same way, and the output rotated back.  Measured: `attn_pregate` 1.4e-02 -> 4.99e-03 (rung 23) and
   2.13e-02 -> 1.28e-02 chained (rung 26), **KL 1.340e-02 -> 9.127e-03 nats at ten tokens -- through
   the 0.01 gate** -- for 100 us a token (40 launches at 2.4 us) and no bytes.  The kernel is six
   `__shfl_xor` stages per 64 values; the transcribed-loop version is 4x slower for the same
   arithmetic (16 us a launch: the 64-float array spills to scratch), which is why it is a wave per
   block.  Two things this left behind: the KL check's tolerance is now the gate itself, and block 5's
   router flipped **1 of 8 experts** at token 1 on a tie (3.39e-2 on `ffn_out`), so the per-token set
   checks are `check_ids` with a documented gap rather than a `0.0` tolerance.  R74 also leaves one
   excursion unanswered:
   token 8 of the forty-block chain is 9.9e-02 on `l_last-4`/`-5` against an 8e-03 median, and the
   two dumps that would say whether it is an expert pick or a cache cell (`ffn_moe_topk-4`/`-5` at
   token 8) are not in any golden file.
2. **~~Make `launch_qsa_topk` exact as a set.~~ DONE (R84).**  It was the one kernel in the harness with
   a measured disagreement -- 168 of 512 ids at a dense boundary (R72) -- and the plan's guess at the fix
   (a third histogram round) was wrong: the window two rounds leave is `(max - thr1)/256`, 2.93e-02 at
   the harness's own geometry, which still holds hundreds of candidates at a dense cut.  The emit now
   *collects* the boundary bin and a seventh launch ranks it exactly (`(float bits << 32) | ~index`, so
   top-k by score with the reference's index tie-break), which is **0 of 512 at zero tolerance** on rung
   35 and 0 on r24 at 16k/64k/256k/1M.  It also removed a *hole*: one candidate per cut could be counted
   above the boundary bin and miss `hi` by a rounding step, leaving a slot unwritten -- which the sorted
   check reported as 341 differences.  Cost: the seventh launch, 35.6 -> 36.0 us at 256K (inside the
   run-to-run spread) and 31.1 -> 36.8 at 1M.  The first version of the rank loop was 292 us at a
   1158-member bin because `score[cand[i]]` is a dependent global load; the keys are staged in LDS now,
   and if 1M becomes the target the next step is an in-kernel histogram over the collected list (m
   reads) instead of the m^2 rank -- not another launch.
3. **~~The runner, with the harness's own state objects.~~ DONE (R78).**  `bench/r27_runner.hip`:
   weights staged once (2.45 GB of SoA Q8 in 1.5 s), the three state structs resident, tokenizer,
   embedding and n-gram gathers, head, argmax, detokenise -- and it reproduces rung 34's logits
   exactly (KL 9.127e-03, max |dlogit| 1.333, argmax 198), which is the gate it needed.  Its speed:
   **8.8 tok/s**, of which **70 of the 114 ms is the per-block expert gather**; **26.0 tok/s** with
   the gather skipped.  `--pin-gather` was tried and does not help (pinned vs mmap: 68.9 vs 69.7 ms).

   **What that leaves, in the order the measurements rank it** (R79's table, with the reference's own
   numbers beside ours):
   a. **~~The expert arena.~~ DONE (R80).**  A routing profile from a warm run, the top slabs copied
      once into one contiguous buffer per pack, misses gathered -- and **no kernel changed**, because
      the union kernels already index `sel.x * stride` into a flat array.  **6.4-8.8 -> 23.0 tok/s** at
      4K (100% of the slabs resident), 23.1 at 32K, **20.3 at 128K** (85%), **15.9 at 256K** (61%),
      with the harness's logits exactly.  Two things it uncovered, both recorded in R80: the combine's
      summation order has to be pinned to the reference's router rank (the same eight experts in three
      orders report KL 7.45e-3 / 9.13e-3 / 1.22e-2), and **a quarter of all router picks are decided
      within 0.01 of the 8th-vs-9th gap**, i.e. inside our own quantisation noise.
   b. **~~The router's arithmetic.~~ TRIED and measured (R81): the hypothesis was wrong.**  `--router-f32`
      runs the router the way llama.cpp does for an F32 weight, and it removes **17% of the router's own
      error** (3.81e-3 -> 3.15e-3) and 6% of the whole model's worst logit, but only **0.2% of the KL**:
      the picks that go wrong are decided by a 1e-6 difference in the chained residual, not by the
      router's 3e-2.  A quarter of the 8th-vs-9th gaps are simply under 0.01 in the *model*.  So the
      remaining ~9e-3 of KL is discrete near-ties, and the only way below it is bit-exact agreement with
      the reference, which costs the memory budget.  Kept as `--router-f32` (off by default: the
      harness's router is Q8, and one arithmetic on both sides is the rule -- R32).
   c. **Overlap the gather with the block.**  Strata measures **+36%** for `--pipeline-windows 2` on
      gfx906; ours would prefetch block l+1's eight slabs on a second stream while block l computes.
      At 4K there is nothing to overlap any more -- this is a 128K-and-beyond item now.
   d. **Take the host out of the middle of the token.**  Done in part (R83): the syncs (7%), the routed
      swiglu + Q8 pack on the device, the shared expert's three copies merged into one -- **23.7 -> 26.8
      tok/s, +13% paired**.  R83 then read "the device swiglu bought only 1.5%" as "that 12.1 ms was
      kernel time, not host time" and moved this item to the union GEMV.  **R85 falsifies that, both
      halves.**  The union kernel at `nassign = 8` is at **256 GB/s** for gate|up (`bench/r28_union`;
      the launcher's own 16-working-block grid is the fastest of nine arms, and engaging all 60 CUs costs
      18%) and 163 GB/s for the down projection, where `ROWS` 1 is 1.20x = 0.2 ms a token, recorded and
      not landed.  The stage's 10.5 ms is 2.0 ms of kernels and 8.5 ms of host, and R83's 1.5% was an
      artifact: the device arm still fetched `gh`/`uh` (two 16 KB D2H) and still synced, because the
      fetch was unconditional.  Fixed (fetch only when the host swiglu, `--trace` or `--check-swiglu`
      reads them): **26.0 -> 28.4 tok/s, +9% paired**, routed 10.4 -> 7.7 ms, both arms re-verified
      against rung 34 (KL 9.127e-03 host / 1.387e-02 device, unchanged to the last digit).  R85 also
      fixed the stage table, which was counting the FFN twice (59.4 ms of spans in a 38 ms token): the
      block spans are exclusive of the sub-spans inside them now, and the token is 8.5 GDN + 5.4
      attention + 4.4 mixer + 1.6 router + 10.4 routed + 5.3 shared + 0.8 head = 36.4 ms of 38.5.
      **What was left was one shape:** ~8 ms a token of host wall clock with the GPU idle -- a device
      value read on the host for 4-6 kB of scalar work and sent back.  **The routed half is done (R86)**:
      `launch_moe_setup` builds the two assignment arrays and the renormalised weights on the device from
      the router's own logits and picks, the rank permutation disappears (every expert resident means the
      rows are already in the reference's order), and the chain runs with **no sync at all**:
      **26.8 -> 33.9 tok/s, +26.5% paired**, routed stage 10.1 -> 0.8 ms (issue time), at 32K the same
      **34.3**, and `--verify` at **9.127e-03 host-sw / 1.387e-02 device-sw**, i.e. the difference is
      R83's one Q8 byte and the setup kernel moves nothing.  It is behind `--device-ffn` because it needs
      **all 256 experts resident** (a miss must be gathered by expert id, and only the host can `pread`):
      on at 4K-32K, off at 128K (216/256) and 256K (156/256), and off for `--trace`/`--margins`/
      `--dump-routing`, which read the logits.  **The shared expert followed (R87)**, which is the same
      recipe and 25 lines: **25.9 -> 38.0 tok/s, +47% paired** (38.9 at 32K), the block down to **one**
      sync (the 2048-float residual `down(g_xout)` the next host block needs), and the KL at 1.557e-02 --
      one `expf` bit in the shared expert's `sig`, a sixth of R83's Q8 byte.  **The mixer tails followed
      (R88)**, which needed no arena at all: `hc_tail` (silu of 260 values) is two round trips a block,
      twice, for 1.2 kB of arithmetic -- **26.0 -> 46.0 tok/s, +77% paired**, 46.5 at 32K and 30.2 at 128K
      where only the MoE half falls back, with `--verify` **identical to R87 to the digit** (1.557e-02).
      The token is now **21.8 ms** against the **11.5-14 ms** the 2.79 GB of dense weights cost at this
      card's measured stream rate: within 1.6x of the floor, and the floor is batching (one token reuses
      nothing).
      **The open question is the gate, not the kernels**: 46 tok/s with the FFN+mixer arithmetic on the
      device at 1.557e-02 against the reference, or 26 tok/s with the host arithmetic at 9.127e-03, both
      with the exact argmax.  P1's 1e-02 is measured on a **single position** (`result_output
      248320,1,1,1`), where one token is 1.5e-03, and R89/R90 answered it by getting more columns: the
      reference could not be re-dumped because llama.cpp refused the model -- and the reason was a missing
      name, not a missing file: the PLE/ngram
      GGUF *is* shard 1 of 2 (`split.no = 1`), so a 35-byte symlink `...-00002-of-00002.gguf ->
      ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` restores the whole dump path, bit-identically to the stored
      goldens (0.000e+00).  Ten positions of the ten-token prompt, KL(ref‖arm) per position:

      | | host | device |
      | --- | --- | --- |
      | median | 3.31e-03 | **3.07e-03** |
      | range | 7.4e-04 - 2.5e-02 | 5.2e-04 - 1.6e-02 |
      | argmax vs ref | 10/10 | 10/10 |

      So the 9.1e-3-vs-1.56e-2 pair is one draw each from the same distribution, and the device arm is
      the closer of the two at the median -- the trade R88 stated as 26-vs-46 tok/s "for 1.6e-02" is
      really **+77% for a shift in a per-position distribution whose median moves by -7%**.  The
      arm-vs-arm KL (median 4.75e-04) is seven times smaller than either arm's distance to the reference:
      what keeps P1 over its 1e-02 is the engine's *own* Q8 arithmetic (R83), not the FFN's device code.
      Defaults are still the user's call, so `--device-ffn` stays off.  **R91 then showed the number is
      text-dependent by 5x**: a second sentence gives 1.75e-02 (host) / 1.95e-02 (device) as the median,
      vs 3.31e-03 / 3.07e-03 on "The quick brown fox", with the same ordering -- so the arms' equivalence
      replicates while **P1's `KL < 0.01` is a statement about a text, not about the engine**, and the
      ten-token prompt every golden in `build/` came from is the favourable one.  P1's gate needs a fixed
      corpus and a median (tooling now exists: `tools/ref_positions.py` + `tools/kl_positions.py`), and
      the next lever is the error both arms share.  **R92 localized it**: with `--trace` aimed at the right
      prompt (`-p Hello`, not the ten-token one) the runner reproduces the harness's own block-0 numbers to
      the digit (`qkvz 1.002e-01 / 4.183e-03` vs the rung's `1.00e-01 / 4.18e-03`, tol 1e-02), so the
      engine's distance to llama.cpp *is* the accepted Q8 difference -- and the rungs rank it: the mixer and
      the shared expert match the dump to 1e-7, `qkvz` to 4.2e-03, and the routed experts are the worst
      (`down` 1.97e-02 relative, tol 3e-02) because **llama.cpp quantizes that activation to Q8_K while this
      engine packs Q8_0**.  The obvious next move was a Q8_K activation pack for the routed path
      (acceptance = `dot_iq3s_q8_ref`, the 545 rungs, the per-position KL), **but R93 priced it and it is not
      worth building**: on the one
      tensor whose floor decomposes cleanly (the F32 router, dump reproducible to 1.22e-06) the `w-half`
      of the floor is 3.84e-03 and the `a-half` -- the activation format -- only 7.12e-04, and R81 had
      already run the weight half end to end at **0.2% of the KL**; the activation half is therefore a
      sub-0.1% lever for a multi-day kernel job.  The live levers are the **weight repack** trade (R33/R74:
      our Q8 pack of a Q4_K file weight is 7.3e-3 against the file's own 4.6e-3) and the **GDN
      `final_output` rung**, whose `ideal` is 1.44e-02 -- exact f32 cannot reproduce the dump from the
      tensor the harness feeds it, so that rung is a graph/harness question, not a quantisation floor.  Item 5
      below is unblocked by the same symlink.
   e. The negative results, so they are not retried: pinned staging (a), a device quantiser was
      needed and is done (R78), the 16-way attention split costs a fifth of the KL (R78), and **the union
      GEMV is not latency-bound at `nassign = 8`** (R85: 256 GB/s, and more blocks makes it slower).
   f. **A chat template**, which the runner does not apply: greedy continuation of the bare prompt
      emits `<|endoftext|>` forever, exactly as llama.cpp does on the same untemplated text (the
      golden's argmax is 198 too).  The pack ships `tokenizer/chat_template.jinja`; `--chat` is a few
      lines and without it the engine is a completion model, not the one this file is.
   g. **The token is now 20.4 ms wall against 15.34 ms of GPU work -- a 5.1 ms gap (R94).**  `rocprofv3`
      (no source instrumentation) counted **1940 kernels a token** and found the second-largest one to be
      `k_hc_norm` at 28-32 us a call, **13.9% of the token**, because it was launched `<<<4, WAVE>>>`:
      four blocks of one wave, 4 of 60 CUs, 32 dependent strides per stream, twice.  One block of 256
      threads per stream (8 strides + an LDS reduction) took it to 10.3 us -- **46.0 -> 48.8 tok/s (+6%
      paired), 49.6 at 32K**, GPU 15.34 ms/token, and the single-position KL back under P1's gate at
      9.717e-03 (a summation-order draw per R91, not a repair; 545 rungs still pass).  What is left of the
      gap is structural: **40 stream syncs a token** for a redundant `down(g_xout)` -> `upv(cur)` residual
      round trip (twice a block), 95 copies of 32 KB and 1940 launches at ~2 us.  Keeping the residual on
      the device for the **30 GDN blocks** (the attention blocks still interleave q/gate and pack on the
      host mid-block, with one sync of their own) removes 39 of those 40 syncs and ~78 copies: that is the
      measured path from 48.8 to **56+ tok/s**, and it is the next change.
   h. **R95 took the residual off the host: 48.8 -> 58.5 tok/s.**  The 5.1 ms gap in (g) was the residual
      round trip -- `down(g_cur)` -> `upv(cur)` (a no-op) and `down(g_xout)` -> `upv(g_x)`, each behind a
      sync, twice a block.  In the device arm the handoff is now **one D2D copy and no sync**, and the host
      vector is materialised twice a token (block 1's `ple_insert`, `head_forward`): **+113% against the
      host arm (27.5 -> 58.5), +20% on this change**, token 17.1 ms against 15.34 ms of GPU work, and
      `--verify` **bit-identical to R94** (9.717e-03, argmax 198) because it moves data, not sums.  4K 57.9,
      32K 58.5, 128K 30.1, 256K 29.6.  **The 56 tok/s target is met and the token is now GPU-bound with no
      structural slack**: what is left is inside kernels (1.6 ms of packs, 0.88 ms of `router_topk` +
      `moe_setup`, 0.8 ms of the three `hc_*`), the long-context arms (decoupling `g_dev_res` from arena
      residency gives 128K/256K the same ~5 ms back), and **batching (P6)**, the only lever that moves the
      floor.
   i. **R96 decoupled the residual handoff from arena residency** (it needs no arena, only `!trace`), so
      the long-context arms get the same win: **128K 30.1 -> 32.6, 256K 29.6 -> 33.5**, with `--verify` at
      both reporting the host arm's own number (KL 8.903e-03, argmax 198) because above 32K the experts are
      the host path and only the residual moved.  The per-block chain is now sync-free wherever the flag
      applies; what remains is inside kernels (a dozen small ones summing to ~2-3 ms) and batching.
   j. **R97 finished the norm** (`<<<4,1024>>>`, sixteen waves a stream): **58.5 -> 59.6 tok/s**, GPU
      **14.86 ms/token**, and `k_hc_norm` left the profile's top nine.  The remaining 2 ms before the GPU
      time is all bandwidth sits in two overhead-shaped classes, both measured: **135 H2D/D2H copies a
      token at 6.3 us each** (pageable staging; a pinned buffer would be ~2 us, ~0.6 ms) and **283 pack
      launches at 3.5 us** (0.99 ms, the producer could write the Q8 row), plus `router_topk` (12.7 us for
      256 logits, one wave, eight ballot passes).  With those, ~64 tok/s is the ceiling at this format;
      past it only **batching (P6)** moves the floor.
   k. **Long context is the FFN's fallback, not the KV cache (R98).**  The cache *is* Q8_0 (32 int8 + one
      fp16 scale per block, 1088 B a cell for K+V at `NKVH=2, QD=256` = 143 MB at 128K, and two layouts so
      570 MB allocated at 256K), and the whole attention pipeline costs **0.44-0.45 ms a token at both 4K
      and 128K** -- flat, because the indexer reads a fixed number of cells and the per-token re-pack
      touches only new ones.  What costs is the stage table: the FFN half is **1.2 ms on the device at 4K
      and 18.8 ms on the host at 128K** (routed 0.5 -> 10.8, router 0.2 -> 3.1, shared 0.5 -> 4.9), i.e.
      the residency fallback.  `--no-gather` prices the transfer: no effect at 32K or 128K, **+32% at 256K**
      (21.1 -> 27.8 tok/s).  The next long-context change is **hybrid residency**: 216/256 experts are
      resident at 128K, so dispatch hits through the device chain (1.2 ms) and gather only misses -- worth
      3-4x at 128K, and required for 256K.
   l. **R99: the shared expert never needed the arena** -- three dense projections and an add, gated on
      full residency only because the device block was written for `--device-ffn`'s chain.  Gating it on
      the flag instead (`g_dev_sh = g_device_ffn && !trace`, like `g_dev_res`): **128K 34.3 -> 38.0, and
      44.6 with `--device-swiglu`; 256K 34.4 -> 38.2 / 43.6**, `--verify` argmax 198 / KL 1.090e-02 at
      both.  Shared 4.9 -> 0.5 ms and routed 10.8 -> 7.8 (the device swiglu removes the gate|up download).
      Left in the fallback: routed 7.8 (staging uploads + two-buffer unions) and router 3.0 (host top-k +
      the picks download), both of which the hybrid residency split would remove together.
   m. **R100 answers "is 100 tok/s possible?" with the runner's own byte count**: dense 2.45 GB + 0.34 GB of
      experts a token = **2.79 GB**, against 14.86 ms of GPU time = **188 GB/s**, which is 77-95% of this
      card's measured 199-243 GB/s ceiling (R44).  100 tok/s is 279 GB/s -- **above the roofline**, so it
      needs fewer bytes, not a better kernel.  The single-stream ceiling band is **71-87 tok/s** and the
      remaining ~1.5-2 ms of overhead (packs 0.99, `router_topk` 0.51, the three `hc_*` 0.8) is worth
      landing at ~75.  Above that only **batching (P6)**: a B=4 pass reads `2.45 + 4 x 0.34 = 3.81 GB` for
      four tokens = ~190 tok/s aggregate.  Pinned staging for the host copies (this R, +5% at 128K) is the
      last copy win.
   n. **R101: two 1-2% wins were reverted by the gate, and two items were not attempted.**  R97's norm
      width (`<<<4,1024>>>`) was +2% on the runner but moved the **harness's** full-model KL from under its
      1e-2 gate to 1.082e-02 (544/545 rungs) once `r26_forward` was rebuilt -- the summation order is
      arithmetic, so it went back: **4K 58.4-58.5, harness KL 8.90e-03, 545/545**.  The `launch_quant_q8`
      right-sizing measured +1% and is **unproven, not wrong**: its launch width feeds the per-block max, so
      it needs `pack_q8_soa_row`-by-block re-derivation before it can be trusted.  **Batching (P6)** and
      **hybrid residency (R98)** are specified with their measured prizes (~190 tok/s aggregate; 128K ~40 ->
      ~50) and are projects, not session-sized changes -- listed here so the next session starts from the
      design and the numbers rather than from the idea.
   o. **Hybrid residency -- designed, not landed.**  The rerun cost at 128K is `ffn routed 7.8 + ffn
      router 3.0` ms of a 24.6 ms token, and it is *host orchestration*, not bytes: the top-k is already
      device-side (`launch_router_topk`), then the fallback **syncs** to split rows into resident/missed,
      uploads two assignment arrays per block and launches two union groups.  The design that removes all of
      it, using only machinery that exists:
      (1) allocate `nres + KTOP` slots per block, the extra `KTOP` as spares;
      (2) in the fallback, after the picks are on the host (the sync it already pays), for each pick with
          `slot[e] >= nres`: `pread` its three slabs into the existing staging buffer, upload to spare
          `nres + (i % KTOP)`, set `slot[e] = nres + (i % KTOP)`, mark the map dirty;
      (3) upload a block's 1 KB map only when dirty;
      (4) then run the **device** chain unchanged (`launch_moe_setup` + unions + swiglu + down + combine +
          shared) -- i.e. gate the chain on `g_device_ffn` instead of `g_dev_ffn_ok`.
      Acceptance: 4K unchanged (no misses, `--verify` 9.717e-03, 545 rungs), 128K/256K `--verify` argmax
      198 with KL in the 9e-3..1.1e-2 band, and `--no-gather`'s 27.8 tok/s at 256K as the cross-check that
      the gather is no longer on the critical path.  Expected ~40 -> ~50 tok/s at 128K.
   q. **R102 LANDED the hybrid residency of 3o** -- the arena keeps `KTOP` spare slabs a block, a miss is
      gathered into one and the block's map patched, and the device chain then runs verbatim in rank order
      (`g_dev_chain` = the chain with one sync a block; `g_dev_ffn_ok` = the same with no sync at all).
      **128K 39.9 -> 52.6, 256K 38.2 -> 54.1** (4K 58.7 unchanged, median of 3), and `--verify` at both
      long contexts is now **argmax 198 / KL 9.717e-03** -- the 4K arm's own number, where the old fallback
      gave 1.090e-02: the long contexts run the same arithmetic as 4K now, not a parallel one.  The gap
      between 256K and 4K is 8%, was 40%.  The design's one trap (a reused spare slot still claimed by the
      previous token's expert) is guarded by clearing every map entry `>= nres` before assigning.
   p. **Batching (P6) -- designed, not landed.**  The only route past ~75 tok/s single-stream (R100's
      roofline: 2.79 GB a token at 199-243 GB/s).  A B=4 pass reads `2.45 + 4 x 0.34 = 3.81 GB` for four
      tokens = ~190 tok/s aggregate.  Order of work, each step verifiable on its own:
      (1) per-token `State` (`cst[2]`, `ssm`, KV region, indexer) -- the struct already holds one token's
          worth, so it becomes an array indexed by slot;
      (2) the 293 dense calls `gemv_dev` -> the batched variant that already exists from R6/R7
          (`k_gemv_q8s_batch_v7`), B=2 first;
      (3) `k_kv_write_jobs_vec` already takes a job list, so one launch for the batch; the attention split
          kernel takes `ntok` already;
      (4) the routed MoE stays per token (different experts per token) -- it is 0.34 GB of the 3.81, so it
          costs at most 12% of a pass;
      (5) acceptance: a B=2 run must reproduce the *same per-token logits* as two B=1 runs, at the goldens'
          positions; then B=4.
      The plan's 95 tok/s at B=4 is the conservative version of the same arithmetic.
   r. **R103 measured batching before building it, and fixed two silent kernel bugs.**  `bench/r29_batch`
      (new) drives `k_gemv_q8s<BATCH>` on the file's own shapes, weight counted once a launch, every batched
      row checked *exactly* against the single-row arm: **BATCH 2 is 1.71-1.94x a token on every shape**
      (projecting to ~10.2 ms a token, i.e. **~98 tok/s aggregate**); BATCH 4 is 2.0-2.7x on the large
      shapes and 1.01x on `sh_down` (register pressure -- `BATCH <= 2` is the in-register arm); BATCH 8
      spills.  Two streams give **1.96x** on the same shape, which says the GEMVs are latency-limited, not
      byte-limited.  Two bugs found and fixed: `k_gemv_q8s_narrow` ignored BATCH (filled row 0, left the
      other tokens' outputs unwritten) and a deep-arm launch over 64 KB of LDS staged nothing (read as 5120
      GB/s).  Single-token path unchanged: 4K 59.4/59.0, KL 9.717e-03, 545 rungs.  **The runner integration
      is three steps**, each with the invariant that token 0's logits stay bit-identical: (1) move the
      attention half's per-token host round trips to device kernels (the q/gate de-interleave, the
      null-stream cache re-pack, the `kv_job` upload -- also 1-2 ms of the single-token step), (2) the
      stage-token loop (`for block { for stage { for token } }`), (3) the batch dimension on the gemvs,
      `--batch 2` first.
   s. **R104 landed step 1 of 3r**: the attention half's per-token host round trips are gone -- `qg_split` on
      the device (was a 64 KB round trip and a host loop), the KV cell write's job **by value** (was a
      malloc + upload + sync + free, ten times a token), `hipMemcpy2DAsync` for the cache re-pack (was four
      null-stream copies that synchronise every stream), the GDN trace sync gated (was unconditional in 30
      blocks), and one redundant sync between two launches on one stream removed.  **4K 58.7 -> 63.4, 32K
      59.0 -> 63.1, 128K 52.6 -> 58.8, 256K 54.1 -> 58.2**; `--verify` KL 9.717e-03 / argmax 198 and the
      block-0 trace reproduces R92's numbers to the digit (no arithmetic moved); 545 rungs.  **The long
      contexts are now within 8% of 4K.**
   t. **R105 landed steps 2 and 3 of 3r**: `--batch N` -- N slices of every activation buffer, one `State` per
      (token, block), one KV cache a token, and `for block { stage { for token } }` so each stage is one
      kernel for all N.  **N=2: 72.7 aggregate at 4K (from 64.6), 66.7 at 32K (from 63.5), 64.2 at 128K
      (from 59.3), and **N=4 adds another 3%: 74.7 / 68.1** (R103 found BATCH 4 inconsistent *shape by
      shape* -- 1.01x on `sh_down` -- but a token pays the sum over the shapes, and the sum improves);
      `--verify` is argmax 198 / KL 9.717e-03 at all three, and the two sequences are
      bit-identical to each other and to the single-token path.  545 rungs.  The kernel's 1.8x becomes +12%
      because only the dense half is shareable: the eight union GEMVs a block read *different* experts per
      token, the state kernels are per token, and the host arithmetic (q Hadamard, output gate, PLE, head
      tail) stays where the harness owns it.  **The layout rule that costs the most time to learn**: a
      batched GEMV strides activations by `nblk*32`, not by the slice length -- so a per-token pack feeding a
      batched GEMV has to be one `ntok=N` pack, and an output slice has to be exactly the tensor's row count
      (`h_down` 256 vs `hc_attn_down` 260).  Both mistakes leave token 0's logits *correct*, which is why
      the invariant is two-sided.  **N=2 does not fit at 256K**: the batch's KV (5.7 GB a sequence, both
      layouts) has to be reserved before the arena decides, so at 262144 the arena gets nothing and the
      allocation fails cleanly; at 128K the reservation costs 124 slabs a block (208 -> 84) and the gain
      falls to +8%.  The batch's memory cost lands where the arena is scarcest, which is where it is worth
      least -- 4K-32K is its home.
   u. **R106 priced six levers with `bench/r30_levers.hip` and corrected R100's roofline.**  (i) Streams do
      *not* help the tail: four copies of a small kernel on four streams take as long as four on one, while
      **one `ntok=4` launch costs one launch** (5.14 us vs 4 x 5.12) -- so the 4.26 ms in ~1000 launches
      (packs 1.37, `hc_norm` 0.65, copies 0.78, `hc_post` 0.29, `moe_swiglu` 0.32, `router_topk` +
      `moe_setup` 0.85) wants **fusion, +10-13%**, not streams.  (ii) Streams *do* help the dense GEMVs, on
      the engine's own pairs: `down 260x8192 || qkvz 7520x2048` **1.49x** (514 -> 764 GB/s), `up 256x256 ||
      wo 2048x2048` **2.52x** (381 -> 958), `sh_gate || sh_down` **1.72x** -- and the head, the control,
      **1.00x** at 716 GB/s.  (iii) Merging the union launches across a batch lifts gate|up from 213-236
      GB/s at nassign 8 to **356 at nassign 32 (1.67x)**, so `moe_setup` should take a token index and the
      assignment array become 8N.  (iv) **There is no prefill**: 30 prompt tokens run at 61 tok/s, the
      decode rate, one token at a time through the identical chain -- P5's 500 tok/s is a new kernel, not a
      tuning job, and a 32K prompt costs 8.7 minutes today.  (v) **The MTP head is already loaded**: `blk.40`
      holds `nextn.eh_proj`/`hnorm`/`enorm`/`hc_head_*` (7.2 MB) plus block 40's own weights, and `NBLK = 40`
      means it is staged and never run, so P6 is a loop and a rung; a draft costs ~1 ms (one block + the
      417 MB head) and breaks even at ~20% accept for k=1, ~33% for k=2.  (vi) **The roofline correction**:
      2.38 GB a token, not 2.79 (the 1017 MB embedding table is read one 4 KB row), and this card's read
      ceiling is **~750 GB/s** (R44's own line) -- 199-243 was what the engine achieved then.  At 156 GB/s
      the engine is at **~21% of the roofline**, and the 15.26 ms is a launch-occupancy bill, so 100 tok/s
      was never above the ceiling.
   v. **R107 built the fusion R106 priced, measured it at zero, and reverted it.**  `k_hc_tail_pack` (the
      mixer's tail plus the Q8 pack of its 256 values, one launch, the pack body extracted so the arithmetic
      is the same by construction) replaced 80 launches a token and was **bit-identical on all 22 dump
      positions** -- and paired against the unfused binary it was **63.3 vs 63.2 tok/s median: nothing**.  The
      reason retires the lever: the profile's inter-kernel gap is **0.15 ms across 1980 launches** (0.08 us a
      launch), so there is no launch overhead to recover, and separate kernels overlap their ramp/drain while
      a fused kernel with a `__syncthreads()` between phases cannot -- the trade is a saved launch against a
      lost overlap, and both sides are ~0 here.  R106's `ntok=4` pack result (3.4x) is a *different*
      mechanism: independent rows in one grid, which is what batching exploits and a dependent chain cannot.
      **The tail (4.26 ms, ~1000 launches) has no serial fix and no stream fix (R106 A); it needs independent
      work, i.e. a batch.**  Re-ranked: dense-GEMV tuning (5.98 ms at 233-514 GB/s vs the head's 716) **+13%**,
      `nassign 8N` unions **+4% at N=4**, shared-expert/routed overlap **+3%**.
   w. **R108 checked R106's "+13% from tuning the dense GEMVs" and it is not there.**  Per shape, at the
      file's dimensions: `qkvz 7520x2048` already runs at **642 GB/s** against the head's 716 (90%), `ssm_out`
      4.8, `attn_wo` 482 -- the 233-514 "average" was an average over *dissimilar* shapes.  What is slow is
      the *short* ones (`router 256x2048` 98.5 GB/s, 1 MB in a 10 us launch: ramp-bound, not bandwidth-bound)
      and no pipelining fixes a launch smaller than the latency it pays.  The two never-dispatched arms:
      `soa2` is **0.47-0.69x** (correctly dead) and `deep` is 0.83-0.87x on long shapes but **1.20x at 256
      rows and 1.06x at 512** -- and all three arms are **bit-identical** (max|d| = 0.0e+00), so it is a
      dispatch choice.  Landed: `BATCH == 1 && M <= 512` -> deep, worth **+0.5-1.3% end to end** (14 paired
      runs), with every dump position still identical to R105's, KL 9.717e-03 at 4K and 128K, `--batch 2`
      unchanged, 545 rungs.  **Single-stream is down to ~1.5 ms of launch floor** over ~160 micro-launches,
      addressable only by merging *independent* work into one grid (e.g. the shared expert's gate and up as a
      two-job list, ~+2%); the rest of the remaining headroom is prefill and MTP.
4. **Prefill, from scratch.**  **R109 landed the first pass**: `k_gemv_q8s_deep` is a tiled GEMM and was
   never dispatched for nblk <= 128, so it is now `gemv_b`'s arm (**3.1-3.5x a token at BATCH 4, max|d| = 0**
   on six shapes) and `--prefill-chunk 2|4` walks the prompt through the block loop in chunks against a
   *shared* state (a chunk's slots are consecutive tokens of one sequence: `slot_state()` redirects the state
   and the position is `tpos + t`).  **Prefill 61 -> 77 tok/s at 30 tokens, 63 -> 78 at 65 (+25%)**, decode
   logits **bit-identical** to the sequential run, P1 gate unchanged; `--batch 4` also gained 5.4% (74.7 ->
   79.0 at 4K, 69.7 at 32K) from the same arm.  Only the `gemv_b` stages amortise, which is why it is +25%
   and not 3.3x: `ffn_half` (router, shared expert, the eight unions, swiglu, combine, its packs), the GDN
   state kernels and the tail are all per token.  Batching `ffn_half`'s dense part (+~1 ms) and the unions at
   `nassign = 8B` (+0.6 ms) take the ceiling to **~85-90 tok/s**; **P5's 500 tok/s is 6x beyond that and needs
   a chunk-parallel GDN scan and merged unions -- a restructure, not a kernel.**  **R110 puts that against the
   reference**: llama.cpp (build 12994, ROCm, same file, `-ngl 99`) prefills at **890 tok/s (pp512),
   914-922 (pp4096)** and decodes 128 tokens at **57.8**, while this engine prefills at **81 (235 tokens) /
   74 (4096, 55.1 s)** and decodes at **65.7** -- **11-12x slower to prefill, 14% faster to decode**.  At
   pp4096 llama.cpp is at the *expert-read roofline* (0.394 GB a token in 1.08 ms = 363 GB/s, the same rate
   our union kernel reaches at nassign 32), because its dense weights are amortised across the whole ubatch;
   we are at 66 GB/s with a 4-token chunk.  Depth does not fix us (235 -> 81, 4096 -> 74: the indexer scan is
   O(ctx)).  Closing it needs a tiled GEMM 8-16 tokens deep with the weight streamed (a 512-row-activation
   LDS tile would be 1.2 MB), chunk-parallel MoE, and a chunked GDN scan -- none of which has been measured.
   **R111 took the first real step**: the FFN half is now batched (`ffn_half_b` -- mixer prolog, router and
   shared expert once per pass, only the routed experts per token, via the extracted `ffn_moe_device`).
   **Prefill 74 -> 83 tok/s at 4096 tokens, 81 -> 90 at 235; `--batch 2` 72.7 -> 79.6 (4K) / 64.2 -> 71.4
   (128K); `--batch 4` 79.0 -> 87.5 (4K) / 69.7 -> 80.1 (32K); N=1 unchanged and long contexts slightly
   better.**  KL 9.717e-03 everywhere, chunked prefill bit-identical to sequential, `r26_forward` 545/545.
   The gap to llama.cpp is 11x, and what is left is per token by construction: unions 1.67 ms, the GDN/attn
   state kernels, topk+setup and the ~1000-launch tail.  **R112 then took the two cheapest of those**: the
   hyper-connection family is one launch a chunk (`grid.y` = token, four kernels) and `gemv_batch` instantiates
   depth 1/2/4/8/16, splitting into the largest LDS-feasible sub-batch when a shape cannot hold the depth.
   **Prefill 83 -> 94 tok/s at 4096 tokens and 91 -> 102 at 235 (chunk 8); `--batch 2`/`--batch 4` 79.6/87.5
   -> 83.7/94.6; N=1 unchanged at 65.1 with 128K/256K slightly better.**  Depth 16 is worse (`acc[16]`
   spills).  The gap was 9.8x.
   **R113 then did the expert grouping without needing depth 64**: stacking the assignments lets *one* launch
   serve the chunk's `N*KTOP` assignments (`as_g.y` = the token, i.e. its row in the stacked activation;
   `as_d.y` = the assignment index, i.e. its row in the stacked swiglu), so eight launches a token become
   eight a chunk.  **Prefill 94 -> 117 at 4096 tokens (35.1 s), 102 -> 127 at 235; `--batch 4` 94.6 -> 117.6
   (32K 80.1 -> 85.0); `--batch 2` 83.7 -> 91.0.**  Launches a prompt token 1339 -> 662, GPU time 10.2 -> 6.73
   ms, unions 2.34 ms/121 launches -> 1.53 ms/17 (168 -> 257 GB/s).  KL unchanged everywhere, chunked prefill
   bit-identical, harness 545/545.  **Gap to llama.cpp: 7.9x.**  What is left from the new profile: dense
   GEMV/GEMM 2.31 ms -- the small rows are ramp-bound, so the lever is a tile GEMM carrying 16-64 tokens with
   the weight streamed, *not* a bigger chunk (depth 16 spills) -- then GDN state 0.75 ms/151 launches and
   staging copies 0.69 ms/145.  **R114 then merged the independent GEMVs that share one packed activation**
   (`k_gemv_q8s_deep_multi`: `qkvz+beta_alpha`, `wq+wk+wv`, `router+sh_gate+sh_up+sh_coef` -> one launch each,
   6 launches a block fewer): **+3.2% paired on `--batch 4` (121.5 vs 117.7, 7 pairs), +1.4% on prefill at 235
   tokens, neutral at 4096**.  KL 9.717e-03 everywhere, harness 545/545.  The dense group still runs at
   **239 GB/s** (median 13.4 us a launch) because its tile is only 8 tokens deep -- the weight-streamed tile
   GEMM (16-64 token tile, K in tiles so LDS holds a slice, not the row) is now the top of the list. `mmq_q8_tile` does not exist and *every* number in `MEASUREMENTS.md` is
   decode-shaped, so this needs a kernel and a harness that can measure prefill at all before the
   500 tok/s at 32K gate (P5) means anything.  Today's 144-242 tok/s is the existing engine's.
   **R115-R120 then re-priced all of that** (PREFILL.md is the current plan and its header carries the
   numbers): the tile GEMM is *not* the lever (R115: the dense half is limited by the 64-lane reduction, not
   the bytes, floor 0.6-0.9 ms), the chunk alone buys nothing (R116: chunk 16 is 152 against chunk 8's 181),
   and what did pay was the per-token remainder: R116-R118 took the attention block's host round trip and its
   per-token prep to `grid.y`/one launch a chunk (131 -> 198), and R120 batched the attention itself, its
   combine, the Hadamard, the gate and the pack (**217 -> 232-235 at 235 tokens, 193 -> 233 at 4096**, five
   launches a token a layer become five a chunk).  The gap to llama.cpp is **3.9x** on prefill, decode is
   still 25% ahead.  **R121-R123 then closed the depth question in both directions**: a chunk deeper than 8
   is split into 8s because depth doubles the inner loop while the weight loads are hidden either way
   (214-218 -> **264-268**), the dense half read per *shape* is ~28 us a launch at 20-78 GB/s, and the K-loop
   tile that was going to fix it (`bench/r34_tile`) measures **1.3-1.5x on the grid-rich shapes, nothing on
   the head, nothing from T=32 and nothing from 512 threads** -- i.e. -0.15 to -0.2 ms a token (+5-7%), not a
   3x.  **R124 then removed the byte argument for expert grouping**: sorting the assignment list by slot --
   which gives adjacent blocks the same expert and was the cheap half of the same idea -- measures *nothing*
   (255/253, 272/264, 265/265 at 240 tokens; 251/251, 271/271, 265/265 at 4080, three depths), so the union's
   401 GB/s of issued bytes is not DRAM-limited and 393 -> 250 MB is not on the critical path.  The order is
   therefore: **dense tile first**, **kernel fusions** in the per-token remainder (154 launches a token,
   0.5-0.9 ms at 3-7 us each) -- and expert grouping third, behind `bench/r28_union`, because its remaining
   argument (load/store-unit pressure, not bytes) is unmeasured.
   **R125 landed the dense tile**: `k_gemm_q8_tile` (32 rows a CTA, `acc[2][16]` in registers, a 16-block
   K-slice of the activation in LDS) is taken at depth >= 16 for shapes with >= 1024 rows and moved chunk 16
   **275 -> 286** and chunk 32 **263 -> 280**.  The dense half is no longer the open item; the per-token
   remainder is (fusions), then grouping with a bench in front of it.
5. **Longer context in the harness -- the next dump, not the last one.** Unblocked in R90 (the missing
   "shard 2" is the ngram file; a symlink restores `llama-eval-callback`).  The indexer rung is now the
   longest thing here at 3921 cells (a CPU dump that takes tens of minutes).  Going to 16K tests the same selection at 4x
   with the same tooling; going to 262144 needs hours and is only worth it *after* item 1 picks a cell,
   because the cell's error is what grows with the context.
6. **P6's MTP head**, untouched: `mtp-Qwen4-35B-A3B-Q8_0.gguf` is one block plus a head in a separate
   2 GB file, i.e. a new loader path and a new rung, not an extension of rung 34.

## 8. Status after R153 and what is left (2026-12-20)

**Landed since the R72 plan:** runner + expert arena (R78-R102), device FFN/hybrid
residency (R86-R102), batched QSA indexer + prefill path (R109-R139), exact
session prefix-state cache (R140), decode embedding/first-token fixes + persistent
HTTP server (R141), fixed multi-sequence chunked prefill/batched decode (R143),
continuous-batching server (R144), deferred snapshots + shared-prefix cache +
mixed prefill/decode (R145), block-40 MTP self-speculative decode (R146-R149),
hybrid prefill grouping + spare-expert LRU + memory-budget fixes (R150), cache v2
(async snapshot, atomic persistent disk metadata, bounded/no-copy restore, R151),
server productization (SSE, cancellation, chat/models/stats/errors, R152), and
prefill re-measure confirming P5's numeric gate (R153). Current gates:
`r26_forward` 549/549; `--verify` argmax 198, max |dlogit| 1.152, KL 5.937e-03;
`make smoke` rc0; chunk 64/128/256 logits bit-identical. Prefill 939 tok/s at 4K
and 904 at 29.3K full residency, 614/320 tok/s hybrid at ctx 128K/256K; single
decode 60/55.9/43.5 tok/s at ctx 4K/128K/256K; cached session extension 3.957 ->
0.215 s wall.

**Remaining work, in priority order:**

1. **MTP completion (P6) — essentially done; optional follow-ups only.**
   - ~~Exact depth-4 verification, fast GDN rollback, batch/server wiring, QSA-indexer
     rollback/replay.~~ **DONE R147-R149** (exact token identity, 1.67-2.06x on
     repetitive/code prompts; low acceptance on random text is content-limited).
   - Optional: batched multi-sequence verify chunks, cached block-40 KV snapshots,
     improving MTP throughput on low-acceptance long prompts.
2. **Long-context / 256K serving (P4/P6) — cliff fixed, throughput target open.**
   - ~~Close the hybrid-residency cliff.~~ **DONE R150**: grouped chunk-MoE over a
     spare-expert LRU + memory budget repair: 7.3K prompt ctx 128K prefill 93 ->
     614 tok/s (6.6x), decode 43.9 -> 55.9; ctx 256K prefill 52 -> 320 (6.2x),
     decode 31.2 -> 43.5; byte-identical logits on hybrid vs full residency.
   - ~~Budget KV/state reservations for `--max-batch 4`; verify 256K/1M memory plan.~~
     **DONE R150** (`state_bytes` double-count fixed; unused global state pools
     removed in server/batch; headroom includes Bmtp KV; clean VRAM guard; ctx 256K
     max-batch 4 starts 6 resident + 8 spare, ctx 1M max-batch 1 starts 7 + 8,
     ctx 1M max-batch 2 and 256K max-batch 4+MTP reject cleanly).
   - ~~Re-check chunk prefill 7K-30K.~~ **DONE R150/R153**: 29.3K ctx 32768 full
     904 tok/s; 7.3K ctx 128K/256K hybrid 614/320 tok/s.
   - **Still open:** >=95 tok/s aggregate at 256K / >=110 single (batch2 short fox
     at 256K is 35.2 tok/s aggregate with 137 resident; four slots at 256K leave
     only 6 resident, so this needs KV-capacity reduction/paging or a different
     residency/batch trade, not just grouping), and full 128K/256K-token prompt
     support (KV+arena exceeds 16 GB).
3. **Cache/serving v2 (R140-R151 follow-ups) — landed except determinism.**
   - ~~Async D2H snapshots, atomic disk spill, persistent disk metadata, bounded
     host+cache memory.~~ **DONE R151** (69.5 MB snapshot spill/restart index and
     23-token reuse at 38.2 ms; memory capped and no-copy restore).
   - **Still open:** determinism polish — align lone vs concurrent chunk quanta if
     bit-stable concurrency is required; document snapshot-vs-recompute FP caveat.
4. **Server productization (P7) — API/streaming landed, long soak open.**
   - ~~SSE streaming + client cancellation; OpenAI chat/completions compatibility;
     structured error/health/stats.~~ **DONE R152** (streamed text equals
     non-stream, cancellation returns slot, 30 s 3-client soak 213 requests 0
     errors stable fds +46 MB bounded cache).
   - **Still open:** full 8 h leak/RSS soak + p99 latency, `serve.sh` drop-in
     integration/auth.  (Local tests need the GPU free: only one model fits;
     stop other servers before long runs.)
5. **Remaining performance (P2/P5) — numeric gate met, dense tail gap remains.**
   - ~~P5 prefill >=500 tok/s at 32K.~~ **MET R153**: 904 tok/s at 29.3K ctx 32768,
     939 tok/s at 4K chunk 256; PREFILL §3 notes the remaining dense gap vs
     llama.cpp (LPR16 would reassociate sums; K-split stream-K is unpriced).
   - Single-stream decode tail (~1.5 ms launch floor) is exhausted; further gains
     come from batching/speculation, long-context residency, or narrower KV state.
   - Keep regression gates pairwise (same session), no reduction-order changes in
     verified paths, and record rejected experiments in `MEASUREMENTS.md`.
6. **Model coverage / cleanup.**
   - **NemoChonk-Nano-95B-A7B-Preview replaces Qwen3.8** as the
     other-model target (95.2B total / 6.7B active, `nemochonk`, 40 fused blocks,
     49.505 GB tensor data, 512 experts top-10, Tekken
     262144 vocab); it is not implemented here yet (needs a new port, not a
     re-baseline of qwen4exp).
   - Keep `PREFILL.md`/README current with each rung; old `/tmp/ref*.bin` chunk
     refs must be regenerated from the current binary before reuse.

## 9. Status after R154 and what is left (2026-12-20)

**R154 closed the long-context KV/arena and low-acceptance MTP gaps.**  Items 1, 2, 3
and 5 from §8 were worked; item 4's 8 h soak and NemoChonk port remain.

1. **MTP completion (P6) — follow-ups worked.**  Added adaptive low-acceptance
   decoding: draft depth 4 -> 2 after the first `kept <= 1` round and speculation
   off after the second (single/batch use `mtp_quiet`, server routes the job back
   to batched non-MTP decode).  Random p4080 ctx4096 recovered 35.9 -> **59.0 tok/s**
   (non-MTP 61.9); repetitive prompt stays **121.8 vs 61.8 tok/s (1.97x)**; all
   exact.  Batched multi-sequence verify and cached block-40 KV snapshots remain
   optional and unimplemented.
2. **Long-context / 256K serving (P4/P6) — met at aggregate, prompt unblocked.**
   Host-pinned KV at ctx >= 131072 + direct-mapped hot selected-block cache
   (85.8% repeat) + VRAM mirror of cells < 2048 + 256 MB host-KV headroom /
   `pre_n > 128` slice reserve.  Host-KV vs VRAM-KV logits are byte-identical
   (ctx 4096 md5 `74bb44c9…`; ctx 262144 p4080 md5 `bc06ffdf…`).  256K: batch2
   short fox **106.8 tok/s aggregate** (was 35.2), batch4 p1820 **114.1 tok/s
   aggregate** (prefill 710 tok/s agg; was 35.2/210); p4080 **627 tok/s** prefill,
   62.3 decode; 234560-token prompt completed in 643.4 s = **365 tok/s**.
   `--serve --ctx 262144 --max-batch 4 --mtp 4` (229+8) and
   `--ctx 1048576 --max-batch 2` (236+8) now start.  Single-stream >=110 at 256K
   is still open and is compute-floor limited (~62 tok/s at 4K too).
3. **Cache/serving determinism — documented/checked.**  Lone vs two concurrent
   server requests matched output text on p1820/p4080; snapshot restore replays
   stored state, not recomputed arithmetic, and mixed-schedule logits are not
   promised bit-identical (caveat documented in README/MEASUREMENTS).
4. **Server productization (P7) — API landed; 8 h soak still open.**
5. **Remaining performance (P2/P5) — P5 gate met, dense tail untouched.**
   R153's 939 tok/s at 4K and 904 at 29.3K remain; R154 raises long-context
   prefill to 627 tok/s (p4080 ctx 256K).  Dense-tail / K-split stream-K remains
   unpriced; no reduction-order changes were made in verified paths.
6. **Model coverage.**  The earlier Qwen3.8 scale target is replaced by **Mistral 5
   NemoChonk-Nano-95B-A7B-Preview** as the other-model port target (`nemochonk`,
   95.2B total / 6.7B active, 40 fused blocks, 512 experts top-10, local
   UD-Q4_K_XL 49.72 GiB / 49.505 GB tensor data, Tekken 262144 vocab).  It is a
   separate architecture (GDP/DSA/latent-shortcut MoE, MXFP4/Q4_K) and is not
   implemented in this qwen4exp runner yet.

## 10. Status after R155/R156/R157 and what is left (2026-12-29)

**R155 closed the two MTP follow-ups (5a/5b), R156 found and fixed a large 256K decode bottleneck in
QSA top-k, and R157 closed the dense stream-K question (do not ship).**

1. **MTP snapshots + batched verify done.**  Block-40 state now travels in the state-file trailer and is
   restored/replayed by `--state-load` and server snapshots (clean miss when absent; suffix extension
   only re-runs block 40).  Measured 2560 -> 3154 token prefill 4.469 -> **0.954 s (3308 tok/s)** with
   identical text/state files; server `--mtp 4` prefix reuse works.  Batched multi-sequence verify
   (`GFX906_QWEN4_MTP_BATCH=1`, opt-in VRAM) shares one exact verify forward/head for up to 4 jobs
   (`CAP_ROWS=16`); pairwise MTP == non-MTP and 4-concurrent with `GFX906_QWEN4_EXACT_GEMV=1` matches
   non-MTP for all four prompts.  Default-arm 4-concurrent MTP vs non-MTP near-tie differences trace to
   the known approximate R116 LPR16/grouped-MoE chunk arithmetic in non-MTP batched decode, not verify.
2. **QSA top-k fast path (item 3 partial).**  Correct-pool microbenchmark showed the fused single-block
   top-k costing **678 us/layer at 65536 pools** (~6.8 ms/token across 10 layers).  Single-token decode
   now uses multi-block `launch_qsa_topk` + 512-index bitonic sort (identical set/ascending order):
   **62.5 us/layer at 65536 (10.8x)**; integrated for `n_pool >= 1024`, prefill keeps fused.  Projects
   ~16.05 -> ~10 ms/token at 256K (~100 tok/s single-stream), still short of the 110 gate; remaining
   decode gaps: dense GEMV 5.3 ms, quantization launches ~1.5 ms, ~2 ms launch gaps (~1974 launches/tok).
   End-to-end 256K decode needs re-measuring after this change.
3. **Dense stream-K (item 4) closed.**  `r34_tile` shows large-row shapes already fill the grid (tile
   T32 LPR4 128t beats shipped: qkvz 3.09 vs 6.68, head 76.32 vs 114.94 us/token) while grid-starved
   mixdown is already 0.09 us/token with the shipped deep K-split (tile splitk best 2.83).  **Decision:
   no stream-K arm**, no reduction-order changes in verified paths.
4. **Docs/maintenance (item 6) updated** in `MEASUREMENTS.md` R155-R157, `PREFILL.md`, `README.md`.
   Tooling caveats still open: `GFX906_QWEN4_GEMV_LOG` emits 0 lines; `--profile` at chunk 256 aborts
   (`std::length_error`) and the 3664-token chunk-256 profile faulted; `r34_tile` max|d| stale-row
   comparison should be fixed before shipping any tile arm.
5. **Skipped/open**: 8 h soak / p99 explicitly skipped; NemoChonk remains a new port; single-stream
   >=110 tok/s at 256K remains open (compute floor); 256K end-to-end re-measure after R156 pending.


## 11. Status after R158 and what is left (2026-12-29)

**R158 closed the decode launch-gap work and the tooling defects carried from R157; the 236K end-to-end
measurement is now done.**

1. **256K end-to-end decode measured.**  236,625-token prompt at ctx 262144 (host-KV tier): prefill
   **604.239 s = 392 tok/s**, decode 16 tokens **64.5 tok/s** (median **15.52 ms/token**, p90 15.69,
   min 15.30, max 15.81), within ~0.5 ms/token of R158's 4K 15.0 ms figure.  Long-context overhead is
   therefore mostly gone after R156, but the 110 tok/s gate (9.1 ms/token) remains open: profile total
   ~15 ms/token (ffn routed 1.4, mixer 0.4, router 0.2, gdn 0.4, attn 0.6; head span absorbs stream
   wait), so the remainder is dense-GEMV/attention compute, not launch gaps.
2. **Decode launch-gap fusions landed.**  Fused producer+Q8 kernels (`hc_norm/pre/tail`, swiglu,
   hc_post+norm), single-token `gemv_multi1` (GDN qkvz+beta, attention wk/wv/iq/ik, FFN
   router+shared), and `k_moe_combine_shared` (+ hc_post) remove ~630 launches/token (~15/block GDN,
   ~18/block attention).  Measured p2100 ctx4096 chunk64: decode **58.7 -> 66.6 tok/s** (17.0 -> 15.0
   ms/token, +13.5%), prefill **732 -> 770 tok/s** (+5.2%); p3664 ctx8192: prefill 899 -> 908 tok/s,
   decode 62.6 -> 66.9 tok/s.  The `gemv_multi` `g_nb` trap (single decode used the last prefill chunk's
   `g_nb`, nondeterministic at p3155 chunk64) is fixed with `gemv_multi1`; state-load at pos3154 is
   deterministic and bit-identical to R157.
3. **Gates**: verify argmax 198, max |dlogit| 1.152e+00, KL 5.937e-03 unchanged; chunk 64/128/256
   `--dump-logits` cmp-identical to R157; `make smoke` rc 0; `r26_forward` **549/549**; single-MTP vs
   non-MTP text identical.  R158 tooling: GEMV log fixed, prompt>ctx now rc 2 (the R157 profile abort
   case), chunk refs `/tmp/ref{64,128,256}.bin` regenerated, r34_tile stale-row max|d| fixed.
4. **Still open**: single-stream >=110 tok/s at 256K (dense GEMV/attention compute); optional tile
   T32 LPR4 128t for large-row chunk shapes (re-associates sums; needs KL/max-diff gate); 8 h soak /
   p99 latency (skipped); NemoChonk port (separate scope).


## 12. Status after R160 and what is left (2026-12-29)

**R160 is the second single-stream decode-latency pass on top of R159; it raises 4K decode to
~86-87 tok/s (median ~11.2-11.3 ms) and the 110 tok/s gate remains open.**

**R159 history (kept for the step-by-step record):** R159 was the first decode-latency pass on top
of R158; it raised 4K decode ~24% and 236K decode ~20%.

1. **Decode latency (R160, p2100 ctx4096 chunk64 state-load, 32 tokens):** R159 same-command baseline
   **81.2-82.4 tok/s** (median ~12.0 ms) -> final tree **86-87 tok/s** (median **~11.2-11.3 ms**);
   p3155 chunk prefill 772/871/939 tok/s at 64/128/256; p3664 ctx8192 chunk256 prefill 942 tok/s.
   Changes: router warp-shuffle bitonic top-k (`shfl_xor64`/`bitonic64`, 11.90 vs 16.45 us
   microbench); flattened active-block ranges (`GemvJobs.boff[]`) for multi-job deep GEMV plus
   exact small-M deep grids with 360-block cap; fused `k_hc_up_pre_quant` (up GEMV + pre-quant,
   pack-output tail, 64x512); single-token attention micro-fusions (`qg+qnorm+rope`,
   `hadamard+gate_quant`, `hadamard64_pair`); QSA single-block top-k for `n_pool <= 2048`
   (identical set/order); `k_hc_down_tail_quant` 52x320 grid (260 rows exact); full
   `__syncthreads()` in shared-memory sort stages after a chunk-logit catch of the missing
   cross-wave barrier in shared-memory sorts.  Rejected: hc norm/post grid32, grid-cap-only change, shared-stream
   overlap, IQ3_S gate+up pair (77.3 tok/s), hc_up 256/1024 threads, register shuffle sort.
   Still below 110 tok/s; remaining budget is dense GEMV/attention/GDN compute.
2. **Long-context 256K (R160):** 236,625-token prompt at ctx 262144 chunk 256 host-KV tier:
   prefill **498.710 s = 474 tok/s** (R159 482 tok/s, within run drift), decode 16 tokens
   **79.5 tok/s** (median **12.31 ms/token**, p90 13.92, min 12.13, max 13.98; R159 77.1 /
   12.95; R158 64.5 / 15.52).  Stages: gdn 0.2, attn 0.4, ffn mixer 0.3, routed 1.1-1.2, head
   9.5-9.6, router 0.2, in-spans 11.7-11.9 ms.  Generated text matches R159.
3. **R159 history:** baseline R158 **66.5 tok/s** (median 14.76 ms/token) -> **~82-83 tok/s**
   (median **~12.0 ms/token**); long 236K decode **77.1 tok/s** (median 12.95 ms/token, prefill
   491.285 s = 482 tok/s); details in MEASUREMENTS.md R159/R160.  R159's numbered details follow:
   1. **Decode latency (R159):** baseline R158 **66.5
   tok/s** (median 14.76 ms/token) -> **~82-83 tok/s** (median **~12.0 ms/token**).  Changes:
   attention `k_attn_split4g_q8_nt_sel` single-token grid 256 blocks + 8-cell prefetch; router
   `k_router_topk_setup` 256-key shared-memory bitonic sort with wave-local `__syncwarp()` stages and
   parallel division/reduction (microbench 19.69 -> 15.67 us/launch); deep GEMV dispatch for
   M2048/nblk128 (deep arm 26.5 -> 17.1 us per shape bench) + 2-block prefetch; multi-job skip of dead
   blocks before LDS staging; `moe_union_bx` work-block cap (2048x16 bx30 26.74 -> bx16 16.36 us);
   producer→Q8-pack fusions (`gdn_norm_gate_quant`, `attn_gate_quant`, `hadamard64_quant`,
   `hc_down_tail_quant`, `gdn_conv_qk_gate`, `head_rmsnorm_rope`), rewritten `moe_swiglu_quant` and
   `hc_norm/post` grid16 / `hc_pre` grid16; QSA `n_pool >= 512` sorted fast path with fused
   `k_qsa_hist_thresh` and parallel 256-bin suffix scan (single-thread scan was ~15 us).  All changes
   are bit-identical to the arithmetic they replace.
2. **Long-context 256K re-measured (R159):** 236,625-token prompt at ctx 262144 chunk 256 host-KV
   tier: prefill **491.285 s = 482 tok/s** (R158 604.239 s = 392 tok/s), decode 16 tokens **77.1
   tok/s** (median **12.95 ms/token**, p90 13.32; R158 64.5 tok/s / 15.52 ms).  Prefill also benefits
   from the batch-path producer/pack fusions; decode remains below the 110 tok/s gate (~9.1 ms target)
   with the remaining budget in dense GEMV / attention / GDN compute (profile: deep_multi 1.10 ms,
   q8s 0.98, hc_down_tail 0.85, deep 0.74, attn nt_sel 0.69, narrow 0.66, router ~0.45, MoE unions
   ~1.8, hc post/pre 0.71, gdn step 0.33, swiglu 0.30, heads/rope 0.26, QSA ~0.4).
3. **Gates:** `--verify` argmax **198**, max |dlogit| **1.152e+00**, KL **5.937e-03** unchanged;
   `make smoke` rc 0; `r26_forward` **549/549**; chunk 64/128/256 `--dump-logits` p3155 tokens 2
   `cmp` identical to `/tmp/ref{64,128,256}.bin`; hybrid `--arena-slabs 1` p275 chunk8 tokens2 `cmp`
   identical to `/tmp/hy_new.bin`; single-MTP vs non-MTP text identical; state-load p2100 and p3664
   pos5336 generated text identical to R158 (`/tmp/gfxbase`).
4. **Item 2 (optional tile T32 LPR4 128t for large-row chunks) evaluated and closed:** R157's
   r34 comparison was against the old walk arm; the shipped T32 dispatch already picks near-best LPR
   arms and chunk64/128/256 use T64/T128 tiles.  Switching T32 M>=4096 to LPR4/NT128 changed chunk32
   logits with no end-to-end gain (599 -> 597 tok/s on p3155 chunk32); reverted to preserve bit-identity.
5. **Still open:** single-stream >=110 tok/s at 256K (compute floor); 8 h soak / p99 latency (skipped);
   NemoChonk port (separate scope).

## 13. Status after R161 and what is left (2026-12-30)

**R161 is the third single-stream decode-latency pass; it raises 4K decode to 89-90 tok/s
(median ~11.0-11.2 ms) and leaves the 110 tok/s gate open.**

1. **Decode latency (R161, p2100 ctx4096 chunk64 state-load, 32 tokens):** R160 baseline
   `/tmp/r27_r160` (commit `4c88344`) measures **85.7-86.0 tok/s** (median 11.53-11.62 ms/token,
   p90 11.93-11.95) vs final R161 **89.0-90.0 tok/s** (median **10.99-11.22 ms/token**, p90
   11.48-11.61, min 10.73-10.81); R161 moves the per-token timer to include the final sample sync,
   so the gain is conservative.  Changes: decode-loop `g_nb = 1` fix for cached prefill;
   `k_hc_up_pre_quant` 8-lane groups; direct `g_x` residual handoff in `ffn_half`; device-only
   head `head_forward_dev` with no mid-token sync; single-token device PLE persistent circular ring
   (`ple_insert_dev1` + `k_ple_conv_add_ring`) and shared-staged 4-block gate kernel
   (`k_ple_gate_scale_fast`, 107 -> 52.55 us) plus bit-exact glibc `expf` port (`g_expf`, fixes the
   1-ulp device/host `expf` mismatch caught by p275 hybrid logits); router+shared-expert
   swiglu+Q8 fusion (40 fewer launches/token); attention K rotate/write fusion
   (`k_attn_kv_rotate_write`), query qnorm+rope+Hadamard/Q8 fusion (`k_attn_qg_qnorm_rope_had`), and
   selected-attention combine+post-gate fusion (`k_attn_combine_post_gate_quant`).  Rejected/probed:
   hc_down tail grid rewrite (logit diff 0.292), hc_up prefetch, gsz=2 attention, Q-head query hoist,
   host PLE gate variants (worse p90), QSA hybrid bitonic sort (16.27 vs 16.30 us), deep GEMV grid
   300 vs 360 (14.07 vs 14.32 us, ~10 us/token not worth dispatch change), router shuffle-reduction
   candidate (not integrated).  Still below 110 tok/s; remaining budget is dense GEMV / attention /
   GDN compute and the 248320-row head (~0.66-0.72 ms/token).
2. **Gates:** `--verify` argmax **198**, max |dlogit| **1.152e+00**, KL **5.937e-03** unchanged;
   chunk 64/128/256 p3155 `--dump-logits` `cmp` identical to `/tmp/ref{64,128,256}.bin`; hybrid
   `--arena-slabs 1` p275 chunk8 tokens2 identical to `/tmp/hy_new.bin`; p275 chunk 8/16/64 and p2100
   state-load logits match R160 baseline; `make smoke` rc 0; `r26_forward` **549/549**; single-MTP vs
   non-MTP text identical.  Not re-measured: long-context 236K and serve/batch (R160 values above).
3. **Still open:** single-stream >=110 tok/s at 4K and 256K (compute floor; 256K long-context
   re-measure pending); 8 h soak / p99 latency; NemoChonk port.

## 14. Status after R162 and what is left (2027-01-02)

**R162 is the fourth single-stream decode-latency pass and the VRAM/safety hardening pass; it raises
4K decode to 94.9-95.3 tok/s with bit-identical chunk/state logits, and leaves the 110 tok/s gate
open.**

1. **Decode latency (R162, p2100 ctx4096 chunk64 state-load, 32 tokens):** paired against R161:
   89.8/89.2/89.5 -> **95.3/95.0/94.9 tok/s** (~+6%).  Changes: QSA short-context (n_pool <= 2048)
   single-block 512-thread top-k with ballot-mask ascending emission + 4-wave shuffle histogram
   suffix scan; router `k_router_topk_setup` overlaps shared-expert swiglu blocks and the
   shared-down GEMV on the same grid (monotonic flags, no reset race) and uses shuffle max/sum
   reductions; ROWS=3 MoE unions for single-token `nassign < 32` (IQ2_S/IQ2_XS/IQ2_XXS/IQ3_S/
   IQ3_XXS) + IQ3_S hoisted lane offsets; Q8 GEMV deep arm for M <= 8192 / nblk 64; HC-down
   65x256 grid; HC-up 1024 threads (marginal, bit-identical); PLE key/value `gemv_multi1<2>`.
   Rejected: 32-split selected attention (+2 tok/s, changed logits -> reverted); gsz=2 attention
   (no gain).  Remaining budget is still dense GEMV/attention/GDN compute; trace: 795 kernels/step,
   GPU 10.82 ms of 11.11 ms span (2.6% gap), head span ~8 ms dominates decode.
2. **VRAM reserve and GPU safety:** arena headroom is always >= 1 GB
   (`GFX906_QWEN4_VRAM_RESERVE_MB`, default 1024, min 256 MB), so the desktop stays alive on the
   16 GB card (p2100 decode peak 11.76 GB vs R161 binary 13.85 GB, ~5 GB free).  A shared-down
   launch without shared-swiglu args now prints an error and aborts instead of spinning forever on
   the GPU; the swiglu wait loop is guarded (`sw_tasks > 0`).  Cause of the earlier desktop crash
   (experimental `bench_router3` calling `launch_router_topk_setup` with `sd_*` only) is closed.
3. **Gates:** `--verify` argmax **198**, max |dlogit| **1.152e+00**, KL **5.937e-03** unchanged;
   `r26_forward` **549/549**; `make smoke` rc 0; chunk64 p3155 tokens2 `cmp` identical to
   `/tmp/ref64.bin`; p2100 state-load tokens2 `cmp` identical to `/tmp/state_ref.bin`.
4. **Still open:** single-stream >= 110 tok/s at 4K and 256K (compute floor); 8 h soak / p99
   latency; NemoChonk port.  **Deferred re-runs done (2027-01-02):** final R162 tree chunk
   64/128/256 + hybrid p275 bit-identical to R161; batch4 p275 833 tok/s prefill / 176.9 tok/s
   decode aggregate (text identical, R161 829/151.8); serve 4 concurrent requests all exact;
   236625-token ctx262144 chunk256 prefill **515.420 s = 459 tok/s**, decode 16 tokens
   **85.3 tok/s** (median 11.65 ms/token, p90 12.26; R160 474 tok/s, 79.5 tok/s).
   NemoChonk **M0 done, M1 started** (2027-01-02): `tools/nemochonk_audit.py` audits the 2
   shards + MTP (1048 tensors, 53.36 GB: 47.916 GB MXFP4 routed experts, 5.261 GB Q8_0,
   0.187 GB F32; 40 blocks: 32 GDP / 8 MQA+DSA / 28 MoE / 4 dense FFN / 8 GDP-only; 3-stream
   HC; latent 768; sigmoid top-10 scale 3.16); `NEMOCHONK.md` records the reference graph,
   reuse map and M1-M4 milestones; `include/gfx906-qwen4/mxfp4.hpp` (17-byte block layout +
   host/device reference decode, local smoke OK) and `include/gfx906-qwen4/nemochonk.hpp`
   (independent geometry/layer-pattern contract, smoke OK).  No NemoChonk inference yet.
5. **Server chat template / tool calling (done 2027-01-02):** the `qwen` alias defaults to
   the native engine (`serve.sh qwen4`; fallback `QWEN4_ENGINE=llama`).  The server now uses
   `include/gfx906-qwen4/chat.hpp` to implement the pack's `tokenizer/chat_template.jinja`
   semantics: effort header (`xhigh`/`high`/`low`/`off`, implicit `enable_thinking`,
   `preserve_thinking`), `# Tools` envelope, assistant reasoning/tool-call history, text-only
   tool-result ordering, and the `<think>`/`<think></think>` generation prompt.  The renderer
   matches all **15/15** Strata Qwen4 golden cases byte-for-byte.  Generated output is parsed
   incrementally into `content`, `reasoning_content` and Qwen3-Coder XML `tool_calls`
   (schema-aware string/number/object coercion), with deltas kept monotonic across SSE token
   boundaries; EOS (`<|im_end|>`/`<|endoftext|>`) stops before the stop token and sets
   `finish_reason` to `stop`/`tool_calls` (or `length`).  Validation: `build/chat_test`
   (golden rendering, parser, streaming at 1/2/3/7/mid/end cuts, error paths) and
   `tools/test_chat_server.py` against a live 128K server (plain stop, reasoning split
   non-stream + stream, tool call non-stream + SSE, tool-result round trip, rejected
   `reasoning_effort=medium`): all passed.  Server was stopped after the live test; VRAM
   headroom during the run was ~1.8 GB at the 3072 MiB reserve.
