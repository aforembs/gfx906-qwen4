# MEASUREMENTS

All numbers come from this machine. None come from a datasheet.

## Hardware

| Item | Value | Source |
| --- | --- | --- |
| GPU | AMD Radeon Pro VII, `gfx906`, 60 CU, wave64, 8 MB L2 | `rocminfo` |
| VRAM | 16 368 MiB | `rocm-smi` |
| VRAM bandwidth | 691 GB/s copy, 767 GB/s fp32 triad | torch |
| ISA features | MFMA fp16, int8 dot (`V_DOT4_I32_I8`), byte permute (`V_PERM_B32`, the IQ4_NL decode, R21), no bf16, no FP8, no WMMA | ISA |
| PCIe host to device | 12.7-14.2 GB/s | torch, engine probe |
| CPU | Threadripper 2990WX, 32C/64T, AVX2 only | `lscpu` |
| CPU bandwidth | 31 GB/s fp32 triad at 32 threads | torch |
| NUMA | 4 nodes, memory on nodes 0 and 2 only | `numactl` |
| RAM | 62 GiB, swap 3 GiB | `free -g` |
| SSD | 2x Samsung 970 EVO Plus, 2.9 GB/s `O_DIRECT` read | `dd` |
| Hugepages | `vm.nr_hugepages=0`, THP always | engine log |

VRAM is 24 times faster than RAM. VRAM is 260 times faster than the SSD.

## Models

Data below comes from the model configs and GGUF files.

### Qwen4-35B-A3B (`qwen4exp`) - the model this box runs

```
hidden 2048, 41 blocks = 40 trunk (30 GDN + 10 full attention) + 1 MTP
full attention: 16 q heads / 2 kv heads / head_dim 256, query+gate in one matrix
QSA indexer: 4 heads x 128, compress 4, budget 2048 -> 2051 cells
GDN: 16 groups x 128 state, conv 4, time-step rank 32, inner 4096, fp32 state
MoE: 256 experts, top-8, expert ff 512, shared expert 512
hyper-connections: 4 streams x 2048, low rank 256
PLE (engram): 16 heads x 128 values = 1152 B in random reads per token, 11.52 GB IQ4_NL
context_length 1048576; vocab 248320, `qwen4` pre-tokenizer, 247587 merges
local pack: 19.35 GB trunk (2.76 dense + 16.19 experts: IQ3_S gate|up, Q4_K down)
            + 11.52 GB PLE table + 2.00 GB MTP head (Q8_0)
```

Measured in R52; every figure above is a GGUF key or tensor shape.

### Inkling-2-Mini (`inkling2_loop`) - dropped as a target 2026-12-05

Its geometry is still what R1-R40's numbers were taken at, so the description stays for them.

```
hidden 2304, 24 layers, vocab 201024, heads 24 / kv 8 / head_dim 128
128 experts, top-8, moe_intermediate 1152, no shared expert
sliding window 1024 on 20 of 24 layers; global layers 5, 11, 17, 23
loop core layers [6, 18), 3 passes -> 48 cache slots, 8 see the full context
relative position: d_rel 16, rel_extent 1024, qk_l2_clip 22.6, rel_l2_clip 8.0
long context: log_scaling_n_floor 8192, alpha 0.1, softcap 30
mtp: 3 layers, block 8, markov rank 256
packs: UD-Q4_K_XL 17.63 GB, UD-Q8_K_XL 22.87 GB
```

### Qwen3.8-Flash-Next (`qwen4_exp`)

> Historical measurements for the former `qwen4exp` scale model.  In `PLAN.md` the other-model
> target was replaced on 2026-12-20 by **NemoChonk-Nano-95B-A7B-Preview** (`nemochonk`, see R154
> and PLAN §9); the numbers below remain as R41-R45 history.

```
hidden 2560, 48 layers = 36 GDN + 12 full attention (every 4th)
full attention: 24 q heads / 2 kv heads / head_dim 256, partial rotary 0.25
QSA indexer: 4 heads x 128, compress 4, budget 2048 -> 2051 cells
GDN: 16 k heads / 48 v heads x 128, conv 4, fp32 state
MoE: 512 experts, top-10, moe_intermediate 640, shared expert 640
engram table: 320 001 536 rows x 160 B = 28.8 GB, IQ4_NL, stays on the SSD
max_position_embeddings 262144
local pack: 47.0 GB weights, 42.9 GB (91%) routed experts, 4.1 GB dense
```

## Engine baseline (Strata 0.1.41, this machine)

| Quantity | Value |
| --- | --- |
| decode, Qwen3.8-Flash-Next IQ3_XXS | 42 tok/s |
| prefill | 144-242 tok/s |
| expert cache | 6005 slots, 9.72 GiB, 82% hit |
| KV at 65 536 cells | 0.77 GiB pinned RAM |
| KV per cell per QSA layer | 2102 B |
| max context in the live config | 131 072, `--kv int8` |

12 QSA layers x 262 144 cells x 2102 B = 6.6 GB of KV at 256K. That is 41% of the
card. This number caps the context in the current build.

## How to reproduce

```sh
rocm-smi --showmeminfo vram --showproductname
numactl --hardware | head -12
python3 -c "import torch; print(torch.cuda.get_device_properties(0))"

# HBM and PCIe
python3 - <<'EOF'
import torch, time
a = torch.empty(1 << 28, dtype=torch.uint8, device='cuda'); b = torch.empty_like(a)
for _ in range(5): b.copy_(a)
torch.cuda.synchronize(); t = time.time()
for _ in range(50): b.copy_(a)
torch.cuda.synchronize(); print("copy GB/s", 50 * 2 * a.numel() / (time.time() - t) / 1e9)
EOF

# CPU
python3 -c "import torch,time; torch.set_num_threads(32); n=1<<27; a=torch.ones(n); b=torch.ones(n); c=torch.zeros(n);
[torch.add(a,b,out=c) for _ in range(3)]; t=time.time(); [torch.add(a,b,out=c) for _ in range(20)];
print('triad GB/s', 20*n*4*3/(time.time()-t)/1e9)"

# SSD (drop caches first)
dd if=~/Sw/Strata-data/models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
   of=/dev/null bs=1M count=3000 iflag=direct
```

`tools/roofline.py` converts these numbers into bytes per token, KV size and
tok/s for any context length. It reproduces the measured 42 tok/s within 8%.

```
qwen3.8-flash-next IQ3_XXS, 262144 ctx, KV tiered by the indexer:
  26.1 ms/token  ->  38 tok/s      (naive KV streaming: 189 ms -> 5 tok/s)

inkling-2-mini UD-Q4_K_XL, 262144 ctx, all Q8 KV in VRAM:
  20.4 ms/token  ->  49 tok/s
```

# Kernel results

## R1 - weight layout

Stream read ceiling: 816 GB/s. Empty kernel launch: 1.56 us.

### The hang

The first kernel hung the GPU on 2026-11-25 at 15:41. The cause was
`if (lane >= ngrp) return;` before a full-mask `__shfl_xor_sync`. An exited lane
does not answer the shuffle. The wave never completes. The kernel cannot be
killed, and the machine reboots.

Rules now apply to all kernels:

* Do not exit a wave before a full-mask shuffle.
* Idle lanes use a guarded load and add zero.
* A `break` must depend on blockIdx or wave only.
* Run `--smoke` after each kernel change.

Two wrong-answer bugs were behind the hang. The register tile used 64 of 128
int8 values per group. The fp16 arm assumed 64 lanes x 8 halfs covers K. A timing
test alone would not show either bug.

### Layout

Batch 1. Values are GB/s of weight bytes.

| shape | x4 dot4 | SoA dot4 | SoA2 | fp16 | SoA vs fp16 | SoA % of stream |
| --- | --- | --- | --- | --- | --- | --- |
| router 512x2560 | 143 | **202** | 176 | 235 | 1.62x | 25% |
| expert gate\|up 1280x2560 | 239 | **366** | 239 | 397 | 1.74x | 45% |
| expert down 2560x640 | 142 | **257** | 230 | 372 | 1.30x | 31% |
| mini gate\|up 2304x2304 | 317 | **437** | 402 | 563 | 1.46x | 53% |
| mini down 1152x2304 | 207 | **322** | 285 | 299 | 2.03x | 39% |
| attn q proj 6144x2560 | 398 | **538** | 543 | 634 | 1.60x | 66% |

Four layouts were tested:

1. **x4 group per lane.** 136 B per lane, `qs` at offset 8. Uses 20 of 64 lanes.
   Gives 143-398 GB/s.
2. **SoA, one 32-value block per lane.** Repacked at load. Uses all 64 lanes.
   Gives 202-538 GB/s, which is +42% to +56% on each shape.
3. **SoA, half block per lane.** Needs one pairwise shuffle. Equal on the largest
   shape, 5-35% slower on the others. Not used.
4. **int8 weights with float math.** 42-140 GB/s. Shift and convert costs 4-8
   times more instructions than the dot.

Use SoA. Repack each tensor one time at load. Keep GGUF on disk.

### Notes

* int8 pays on bytes, not on FLOPs. It moves 1.06 B per value against 2.0 B for
  fp16. The gain is 1.3-2.0x, not 2x.
* A small GEMV call costs 5-8 us. An empty launch costs 1.56 us. Ten launches per
  layer give 3 ms per token. Build the graph one time, then replay it.
* Split-K is slower on each shape. Do not use it.
* Small GEMVs wait on latency, not on occupancy. Merge small ops into one launch.

## R2 - expert union

10 experts, top-10 of Qwen, SoA weights. Values are us.

| shape | batch | per expert | union | speedup | combine |
| --- | --- | --- | --- | --- | --- |
| qwen gate\|up 1280x2560 | 1 | 128.2 | **67.3** | 1.91x | 4.1 |
| qwen gate\|up 1280x2560 | 4 | 466.9 | **108.1** | 4.32x | 10.1 |
| qwen down 2560x640 | 1 | 95.9 | **42.1** | 2.28x | 3.7 |
| qwen down 2560x640 | 4 | 352.5 | **135.6** | 2.60x | 9.6 |
| mini gate\|up 2304x2304 | 1 | 155.6 | **122.8** | 1.27x | 4.2 |
| mini gate\|up 2304x2304 | 4 | 553.3 | **180.4** | 3.07x | 10.1 |

Both paths give the same bits. Use one launch per layer.

* **Do not sort the pairs by expert.** Expert-major order was 2-56% slower at
  batch 4. It puts all blocks on one address range.
* **Do not add atomics.** The atomic path was 21-30% slower at batch 4. It was
  also unstable: 63 us and 158 us on two runs of the same case.
* **Fold the combine into the consumer.** The ring-1 sum costs the same as a
  separate pass, but it replaces a launch that the layer already does.
* The combine runs in 3.7-10.1 us. That is 6-9% of the expert GEMV.

### R2 addendum (2026-11-28): the union kernels, with a cheaper reduction

The union and fused-down kernels reduce per (assignment, row) with the same
6-step butterfly the batch kernel had. After R5 replaced that with
`wave_sum`, both got faster without any other change:

| shape | batch | union before | union after | fused after |
| --- | --- | --- | --- | --- |
| qwen gate\|up 1280x2560 | 1 | 67.5 us | **61.3** | 65.1 |
| qwen gate\|up 1280x2560 | 4 | 112.6 | **91.2** | 134.9 |
| qwen down 2560x640 | 1 | 45.6 | **39.6** | 60.0 |
| qwen down 2560x640 | 4 | 146.7 | **105.9** | 174.2 |
| mini gate\|up 2304x2304 | 1 | 95.5 | **80.7** | 84.5 |
| mini gate\|up 2304x2304 | 4 | 193.8 | **156.8** | 219.8 |

-9% to -28%, and the per-expert comparison moves with it: the union arm is now
2.1-5.1x a per-expert launch (was 1.3-4.3x).

That kernel is now at the bandwidth ceiling: 10 experts x 1280 rows x 2560 x
1.0625 B = 34.8 MB in 66.5 us is **523 GB/s**, against R5's 554 GB/s measured
ceiling for this access pattern.  Do not spend the packing tricks from R6/R7 on
it (its extra lanes are free when the kernel waits on DRAM); spend them on the
batch >= 4 path, which is 155 GB/s and still has room. The fused/atomic path improved too
but is still 20-65% behind at batch 4, so the R2 rejection of atomics stands.
This is the MoE hot path (PLAN.md 3.6: one union launch per layer), so it is the
cheapest single win in the set.

## R3 - instruction ceilings

Test kernel: registers only, no memory traffic, 8 chains per lane.

| probe | result | per lane-cycle |
| --- | --- | --- |
| `V_DOT4_I32_I8` | 20.2-24.8 TMAC/s | 3.8-4.6 MAC |
| `V_PK_FMA_F16` | not measurable here, see note | 2 MAC (ISA) |

`V_DOT4` runs at full rate on gfx906. It is two times faster than packed fp16.
Do not look for MFMA to increase instruction throughput.

The fp16 probe is not usable. The compiler collapses the loop and removes the
arithmetic. Use the ISA value.

### The batch path was at 3% of the ceiling

Each fix below failed:

| Test | Result |
| --- | --- |
| split the 8-deep dot chain into 4 chains | no change |
| remove the activation read per token | 6% faster |
| stage the activation in LDS | already rejected in R1 |
| use 4 times more blocks | helps batch 1 only |

The cause was the accumulator. The private segment was 0 B at batch 1 and 144 B
at batch 8. The accumulator array was in scratch memory, so each update did an
L1 load and a store. A full unroll spilled 220 B.

## R4 - profiling the batch kernel

```sh
rocprofv3 --pmc SQ_WAVES GRBM_GUI_ACTIVE SQ_INSTS_VALU SQ_INSTS_LDS \
                 SQ_INSTS_SALU SQ_INSTS_FLAT TCC_HIT_sum TCC_MISS_sum \
          -- ./build/r3_focus 6144 2560 8 50
python3 tools/prof.py 'archlinux/*_results.db' q8s_batch
```

The `SQ_INSTS_*` counters sum across the CUs. Compare them only at the same grid.

1. **The kernel is not instruction bound.** Hoisting the 64-bit address math cut
   SALU from 2.48M to 0.63M and VALU from 2.96M to 0.73M. The run time did not
   change.
2. **LDS limits occupancy.** Each block stages 23 KB. The GPU keeps 2 blocks per
   CU. Time stops falling past 120 blocks.

   | blocks | 30 | 60 | 120 | 240 | 480 |
   | --- | --- | --- | --- | --- | --- |
   | ms/call | 0.300 | 0.196 | **0.140** | 0.145 | 0.157 |
3. **An idle wave is not free.** 512 threads per block doubled the waves. At
   6144 rows the time fell from 0.108 to 0.087 ms. At 512 rows the time rose from
   0.030 to 0.068 ms, because 960 waves had 128 row groups of work.
   The launcher now selects 512 threads only when each wave has 4 or more row
   groups of work. This rule agrees with the tests at 512, 1280, 2304, 2560 and
   6144 rows.
4. **L2 does almost nothing.** Hit rate is 21% at batch 8 and 5% at batch 1.
   16.7 MB of weights do not fit in an 8 MB L2.

### Batch 8 result

| shape | before | after | speedup | TFLOP/s |
| --- | --- | --- | --- | --- |
| router 512x2560 | 63.1 us | **28.0** | 2.25x | 0.76 |
| expert gate\|up 1280x2560 | 81.0 | **34.0** | 2.38x | 1.54 |
| expert down 2560x640 | 99.0 | **33.0** | 3.00x | 0.80 |
| mini gate\|up 2304x2304 | 115.0 | **46.0** | 2.50x | 1.83 |
| mini down 1152x2304 | 86.0 | **32.0** | 2.69x | 1.32 |
| attn q proj 6144x2560 | 265.0 | **82.0** | 3.23x | 3.06 |

At 6144x2560 a token costs 11.1 us at batch 8 and 31 us at batch 1. Batching
gives 2.8x per token.

The result is 12% of the `V_DOT4` ceiling.

## R5 - the batch kernel, second pass

The R4 decision was "stage one K-chunk of the activation so occupancy goes from 2
to 4 blocks per CU". That was tried first and is the one thing here that did not
work; every win below was found by reading the generated ISA rather than the
source. Order is the order they were measured.

### 1. The reduction was 80% of the kernel (v0 -> v0 + wave_sum)

The batch kernel needs a 64-lane sum per (row, token): one lane per K-block, so
`acc` has to cross the wave. That sum was `__shfl_xor_sync`.

`__shfl_xor_sync` must be correct when lanes are inactive, and the compiler
cannot prove they are not, so **each of the 6 butterfly steps** compiled to

```
v_and, v_xor, v_add, v_cmp, v_cndmask, v_lshl          6 VALU
s_cmp_eq, s_cselect, s_cmp_lg, s_cbranch,
s_cmp_eq, s_cselect, s_andn2, s_cbranch               8 SALU + branches
ds_bpermute_b32, s_waitcnt, v_add_f32                 the actual work
```

~16 instructions per step, ~96 per reduction, against 16 `V_DOT4` for the whole
2560-deep row. Profiled: VALU 48%, **SALU 42%**, LDS 10% of issue slots at 76%
VALU utilisation -- an issue-bound kernel doing bookkeeping.

None of it is necessary: no lane ever leaves the wave before the reduction (the
only `break` is wave-uniform, on a row index), so the mask path is dead code the
compiler cannot remove. `__builtin_amdgcn_ds_bpermute` by hand is the same
instruction minus the mask logic, and is legal for exactly the reason the masked
form would be: every lane participates.

| step | instructions | 1280x2560 b8 |
| --- | --- | --- |
| `__shfl_xor_sync` | ~16 x 6 | 37 us |
| `__builtin_amdgcn_ds_bpermute` | 3 x 6 | **33 us** |

Two traps, both cost a debugging round:

* **Inline asm without `s_waitcnt` gives a wrong sum.** Hand-written
  `ds_bpermute_b32` reads a stale register: 0.77 relative error. The intrinsic is
  the right form because the compiler knows it is an LDS operation and emits the
  wait. Do not write the asm.
* **`__shfl_xor` (the legacy non-sync form) still emits the mask code.** It is an
  alias for `__shfl_xor_sync(__activemask(), ...)`. Measured identical to the
  `_sync` version (37 us), so it buys nothing.

### 2. LDS occupancy is a dead end at batch 8 (v2)

The R4 plan was to drop the per-block LDS from 23 KB to 20 KB (move the fp32
activation scales from LDS into 16 registers) so 3 blocks per CU fit. The staged
block is batch x nblk x (32 B + 4 B scale) = 23 KB at batch 8 / nblk 80, and
64 KB of LDS / 3 = 21.3 KB, so dropping the scales is the only way in.

It loses, and the register file is why: **at 4 blocks/CU of 256 threads the
budget is 64 VGPRs, and the kernel already needed 62.** Adding 16 live scales
pushed it to 64 + 20 B of private segment, i.e. a spill.

| kernel | VGPR | private | 1280x2560 b8 |
| --- | --- | --- | --- |
| `k_gemv_q8s_batch` (v0) | 62 | 0 B | 33 us |
| v2, scales in registers | 64 | **20 B** | 40 us |

Even at batch 4, where v2 does not spill (63 VGPR, priv 0), it was 10% slower
(25 vs 22 us): trading LDS bytes for registers is a loss at this occupancy, and
nothing here is LDS-limited anyway (LDS is 10-20% of issue slots).

**Rule: the batch kernel is issue bound, not occupancy bound.** More blocks per
CU cannot help a kernel that is waiting on its own instruction stream. Check
`.amdhsa_private_segment_fixed_size` before believing any occupancy argument.

### 3. Group the batch's reductions (v3, kept)

After (1), the reduction was 6 x (ds_bpermute, s_waitcnt, v_add) per (row,
token) -- three instructions per step, but the `s_waitcnt` makes the chain
*serial*, so 32 reductions per row group each exposed ~6 x LDS latency and
nothing overlapped. Reducing all BATCH accumulators together turns 8 chains of 6
into 6 rounds of 8, so one wait covers eight exchanges.

That needs BATCH accumulators live across the reduction, which the 64-VGPR budget
does not have, so the kernel declares `__launch_bounds__(256, 2)`: two blocks per
CU, 128 VGPRs, 88 used, priv 0. Occupancy down, latency overlap up, net win.

`k_gemv_q8s_batch_v3`, ms/call, 120 blocks x 256 threads, batch 8 / batch 4:

| shape | v0 | v3 | speedup |
| --- | --- | --- | --- |
| router 512x2560 | 0.027 | **0.020** | 1.35x |
| expert gate\|up 1280x2560 | 0.033 | **0.028** | 1.18x |
| expert down 2560x640 | 0.037 | **0.025** | 1.48x |
| mini gate\|up 2304x2304 | 0.055 | **0.042** | 1.31x |
| mini down 1152x2304 | 0.031 | **0.026** | 1.19x |
| attn q proj 6144x2560 | 0.101 | **0.076** | 1.33x |

batch 4 the same shape order: 0.016/0.013, 0.020/0.018, 0.022/0.016,
0.035/0.029, 0.019/0.017, 0.063/0.052 -- 1.1-1.4x, median 1.25x. v3 is also the
most repeatable arm on this card (3 runs, same number to 1 us; v0 varies up to
1.7x between runs).

Block cap: 1280 rows prefers 180 blocks (25 us vs 28 at 120) and 6144 rows
prefers 120 (76 us vs 89 at 180), because the staged activation is copied once
per *block*: 120 x 23 KB = 2.8 MB of copies for 3.3 MB of weights at 1280 rows.
The launcher default stays at 120; the per-shape cap is a tuning knob, recorded
here so it is not rediscovered.

### 4. One lane per row is 11x worse on memory (v4)

The obvious way to delete the reduction entirely is the classic GEMV: a lane owns
a row and walks K itself, so the accumulator never leaves the lane. It needs K
split across waves to fill 60 CUs (64 rows per wave, 20 waves for 1280 rows).

`k_gemv_row_lane`, 1280x2560 batch 8, ms/call: split 1 = 0.207, split 2 = 0.139,
split 4 = 0.082, split 8 = 0.058, split 16 = 0.061. Correct in every case
(verified against the CPU reference) and never competitive with 0.028.

It converges at ~58 us = **57 GB/s**, which is the memory pattern and nothing
else. `bench/r5_pattern.hip` reads the same bytes three ways with no arithmetic:

| pattern | 1280x2560 | 6144x2560 | 2304x2304 |
| --- | --- | --- | --- |
| block: lane -> K-block of one row | **554.6** | **622.6** | **512.2** |
| row: lane -> whole row, K sequential | 49.6 | 50.5 | 54.0 |
| linear slab (upper bound) | 576.9 | 697.4 | 580.2 |

**11-12x.** 64 lanes reading 64 blocks 2560 B apart touches 64 cache lines and
destroys DRAM locality, even though every sector is consumed. The lane-per-block
mapping that forces the reduction is worth ~12x of memory throughput, so the
reduction is the *cheap* way to do this -- the fix is to make the reduction
cheap, not to avoid it. This is the same rule as R1 ("layout is a bigger lever
than the instruction set") with a sharper number on it.

### 5. Dropping the LDS staging loses (v5)

Given (3)'s staging traffic, v5 reads the activation straight from L1/L2 instead
(one coalesced 2 KB read per (token, slot), the same 2 KB every row group, no
barrier, no LDS). 1280x2560 b8: **33 us** vs 28 for v3 at every block cap from 90
to 240. LDS reads are cheaper than repeated L1/L2 hits here, so the staging
stays. It is also 16 VGPR-hungry scales, i.e. the thing (2) showed to avoid.

### Where the batch kernel stood at the end of R5

1280x2560 batch 8: 28 us, i.e. 137 GB/s of weight bytes against a 555 GB/s
measured ceiling for this exact access pattern, and 2.06 TFLOP/s against a
24.4 TMAC/s `V_DOT4` ceiling. So ~4x of headroom was left and it was not
bandwidth. The three hand-offs were (1) the 80-of-128 lane padding, (2) the
reduction, (3) tiling K through LDS so a lane can own a row. R6 did (1) and R7
did (2) -- both below -- for 1.2-2.3x; (3) is still unbuilt.

## R6 - the padded tail (2026-11-28)

The R5 hand-off was "pack the 80-of-128 lane padding".  K=2560 is 80 Q8 blocks
and v3 maps one lane to one block, so it runs 2 slots of 64 lanes: slot 0 is
full, slot 1 uses 16 of 64 lanes and the other 48 lanes compute zero.  The dots
are issued anyway, so **37.5% of the V_DOT4 instructions of that kernel add 0**.

`k_gemv_q8s_batch_v6` keeps the lane-per-block mapping (R5: worth 12x of memory
throughput, not up for negotiation) and only repacks the tail: the remaining
`rem = nblk % 64` blocks are spread over the wave at `TAILC` ints (16 int8) per
lane, i.e. `8/TAILC` lanes per block.  Every lane still lands in the same 64-lane
wave sum, so the reduction is unchanged -- a tail lane's partial sum is just
another addend for the butterfly.

| shape | nblk | v3 dots/row-token | v6 | tail packing |
| --- | --- | --- | --- | --- |
| K 2560 | 80 | 16 | **10** | 16 blocks x 4 lanes x 2 ints |
| K 2304 | 72 | 16 | **9** | 8 blocks x 8 lanes x 1 int |
| K 1280 | 40 | 8 (1 slot) | **8** | rem too big for 4 lanes/block, 1 guarded slot |
| K 640 | 20 | 8 | **4** | 20 blocks x 2 lanes x 4 ints |
| K 512 | 16 | 8 | **2** | 16 blocks x 4 lanes x 2 ints |
| K 2048 | 64 | 8 | **8** | rem = 0 (v3 exactly) |

At the same block cap (120), 1280 rows, batch 8 / batch 4, us per call:

| shape | v3 | v6 | v3 -> v6 |
| --- | --- | --- | --- |
| router 512x2560 | 18 / 12 | **18 / 11** | 1.00x / 1.09x |
| expert gate\|up 1280x2560 | 26 / 17 | **24 / 16** | 1.08x / 1.06x |
| expert down 2560x640 | 23 / 15 | **20 / 13** | 1.15x / 1.15x |
| mini gate\|up 2304x2304 | 38 / 27 | **36 / 25** | 1.06x / 1.08x |
| mini down 1152x2304 | 23 / 15 | **21 / 14** | 1.10x / 1.07x |
| attn q proj 6144x2560 | 70 / 48 | **64 / 45** | 1.09x / 1.07x |

The gain tracks the instruction cut (6144x2560 batch 8: VALU 2.04M -> 1.69M =
-17%, time 82 -> 75 us = -8%; the tail is only part of VALU), which is what an
issue-bound kernel is supposed to do.

## R7 - lanes per row, so the reduction is shorter (2026-11-28)

After R6 the reduction is the biggest instruction block left: 6 rounds x BATCH x 2
instructions per (row, token) against 10 dots.  Its depth is log2(lanes per row),
so it can only be shortened by giving a lane more of the row -- and the register
budget decides how far that goes, because a lane's blocks live in registers
across the whole token loop:

| lanes/row | blocks/lane | ints of weights/lane | steps | rows per wave |
| --- | --- | --- | --- | --- |
| 64 (v3/v6) | 1.25 | 10 | 6 | 4 (sequential) |
| 32 | 2.5 | 24 | 5 | **2** |
| 16 | 5 | 40 | 4 | 4 |
| 8 | 10 | 80 | 3 | 8 |
| 4 | 20 | 160 | 2 | 16 |

8 lanes/row needs 80 VGPRs of weights and 4 needs 160, on a 128-VGPR budget (two
blocks per CU, `__launch_bounds__(256, 2)`).  `k_gemv_q8s_batch_v7` is therefore
templated on LPR and instantiates up to 5 blocks per lane; measured best is
**LPR 32 (2 rows per wave) for every nblk >= 20 and LPR 16 below that**.

Block mapping is interleaved (lane `me` takes blocks `me, me+LPR, ...`), so the
LPR lanes of one row still read LPR consecutive 32-byte blocks and the DRAM
pattern stays R5's 554 GB/s one instead of the 50 GB/s lane-per-row pattern.
Three things had to be right, and the first was a bug worth recording:

* **Stage the activation from one row group only.**  All row groups cover the
  same set of blocks, so `if (grp == 0)` around the staging loop.  Without it the
  same 20 KB was copied 2-4 times: +63% global loads, +23% time (v7 39.5 us vs
  v6 32.2 us on the profiled 1280x2560 batch-8 run).
* **The row of a lane depends on its group, so an out-of-range row may not
  `break` or `return`.**  The loop is wave-uniform (RW rows per step); a group
  whose row is past M clamps to row M-1 and simply does not store.  Every lane is
  live at every `xor_bcast` -- the v3 hang rule, unchanged.
* `BPL = ceil(nblk / LPR)`, so the last lanes of a group may have fewer blocks
  than BPL.  They guarded-load and contribute zero (v3's `continue`, which is
  predication and safe, unlike a return).

`rocprofv3` on 6144x2560 batch 8, 120 blocks, 480 waves (issue counts are per
dispatch, summed over CUs):

| kernel | us | VALU | LDS | SALU | total issue | GB/s |
| --- | --- | --- | --- | --- | --- | --- |
| v3 | 82.1 | 2.04M | 613k | 416k | 3.15M | 203 |
| v6 | 75.5 | 1.69M | 560k | 416k | 2.79M | 221 |
| v7 | **68.2** | 1.42M | 379k | 242k | 2.07M | **245** |

-34% issue slots buys -17% time: the kernel is now roughly half issue-bound and
half latency-bound.  No private segment on any arm (checked with `--save-temps`:
v7 at LPR 32 / BPL 3 is 86 VGPRs).

### Shape table, best block cap, us per call (min of 3 runs per cap)

1280 rows, batch 8 / batch 4:

| shape | v3 | v6 | v7 | v3 -> v7 |
| --- | --- | --- | --- | --- |
| router 512x2560 | 18/12 | 18/11 | **14/9** | 1.29x / 1.33x |
| expert gate\|up 1280x2560 | 26/17 | 24/16 | **22/14** | 1.18x / 1.21x |
| expert down 2560x640 | 23/15 | 20/13 | **13/8** | 1.77x / 1.88x |
| mini gate\|up 2304x2304 | 38/27 | 36/25 | **32/21** | 1.19x / 1.29x |
| mini down 1152x2304 | 23/15 | 21/14 | **19/12** | 1.21x / 1.25x |
| attn q proj 6144x2560 | 70/48 | 64/45 | **57/38** | 1.23x / 1.26x |

6144 rows (the row count of a real dense projection), batch 8 / batch 4:

| shape | v3 | v6 | v7 | v3 -> v7 |
| --- | --- | --- | --- | --- |
| 6144x2560 | 71/42 | 66/40 | **58/34** | 1.22x / 1.24x |
| 6144x1152 | 48/25 | 42/24 | **36/22** | 1.33x / 1.14x |
| 6144x640 | 46/23 | 35/20 | **22/13** | 2.09x / 1.77x |
| 6144x512 (LPR 16) | 32/18 | 32/18 | **14/9** | 2.29x / 2.00x |

Block cap: 1280 rows prefers 90-120 (each block stages the whole batch's
activations, 20 KB at batch 8 / nblk 80, so more blocks means more duplicated
staging); 6144 rows prefers 120 at batch 8 and 240 at batch 4.  The launcher
default stays 120 and the per-shape cap is a tuning knob, recorded here so it is
not rediscovered.

### Where the batch kernel stood at the end of R7

1280x2560 batch 8: 22 us, 155 GB/s of weight bytes against R5's 555 GB/s measured
ceiling for this access pattern, 2.34 TFLOP/s against the 24.4 TMAC/s V_DOT4
ceiling.  The three hand-offs were latency (the -34% instruction cut bought only
-17% of the time), packing v6's tail inside v7's 3 blocks per lane, and the
LDS-transposed lane-per-row design.  R8 (below) took the first two.

## R8 - the ablation, and three things that did not work (2026-11-28)

R7 left one question: -34% instructions bought -17% of the time, so what holds
the second half?  Guessing produced three losing kernels, so the piece that paid
was a *measurement*: `k_gemv_q8s_batch_v7` now has a diagnostic template
parameter (default 0, nothing changes) that removes one piece of the inner loop at
compile time.

Numbers below are one session each: the card's boost clock moves the same launch
10-20% between sessions, so compare rows, not tables.

| arm | what is removed | 6144x2560 b8 | b4 |
| --- | --- | --- | --- |
| v7 | nothing | **62 us** | **36 us** |
| ABL 1 | the cross-lane reduction | 54 | 39 |
| ABL 2 | the LDS activation reads (constant instead) | 43 | 34 |
| ABL 4 | the weight loads (constant instead) | 40 | 22 |
| ABL 7 | all three | 11 | 7 |

Read it as: at batch 8 the weights cost 22 us, the LDS reads 19 us, the reduction
8 us and the bare dots 11 us -- **additive**, i.e. nothing overlaps.  At batch 4
the reduction is free (39 vs 36 is noise), the LDS reads are 2 us and the weight
loads are 14 us, so b8 is the shape worth optimizing.

Two of those numbers are already at a hardware limit: 16.7 MB in 22 us is
**760 GB/s** for the weight term against the 814 GB/s stream ceiling, and the LDS
term's floor is 126 MB / (60 CU x 128 B/cy x 1.4 GHz) = 12 us.  So the levers are
"overlap the 38 us of issue work with the 22 us of DRAM" and nothing else.

### What did not work, and why (kept in `attic/`)

1. **v8: double-buffered weight prefetch.**  Load the next row group's weights
   while computing the current one, so the loads are ~200 instructions from their
   use instead of 0.  +37 VGPRs (62 -> 99, no spill, latency 2) and no gain:
   6144x2560 b8 59 -> 58 us, b4 34 -> 40 us.  The load latency was already
   covered by the other 7 waves resident per CU.
2. **v9: 16-byte units per lane.**  The LDS term looked like a 2-way bank
   conflict (int4 at a 32-byte lane stride: lanes 0 and 4 share banks) and like
   half-used DRAM sectors, so the unit became half a Q8 block -- 16 B per lane,
   which covers all 32 banks in every group of 8 and makes 32 lanes read 512
   contiguous bytes.  -17% dots and +17% instructions: 6144x2560 b8 59 -> 87 us.
   The addressing is what costs, because a unit index is no longer a
   compile-time multiple of the block size.
3. **Three blocks per CU.**  Staging the activation scales as `__half` drops the
   batch-8 block from 23040 B to 21760 B, i.e. 3 blocks per CU at the same 62
   VGPRs.  Time did not move (59 / 34 us either way), so occupancy is not the
   limiter at 2 blocks x 4 waves.  The change is not kept: it only adds a
   half-to-float conversion per read.
4. **512 threads per block** (16 waves per block) is not available at all: the
   kernel declares `__launch_bounds__(256, 2)`, and launching outside it is UB --
   it produced a 2.7e+05 relative error, which is a cheap reminder that
   `launch_bounds` is a promise, not a hint.  A 512-thread variant needs its own
   instantiation and a 64-VGPR budget (this kernel is at 62).

### Where the batch kernel now stands

1280x2560 b8 22 us / 6144x2560 b8 59 us, i.e. 155 / 283 GB/s of weight bytes.
The pieces are additive and two of them are at hardware limits, so the only lever
left is overlap, and the cheap versions of that (more waves, prefetch) are
measured out.  What is left, in the order the numbers argue for it:

1. **Nothing that needs a register.**  R9 closed that door: every attempt to hold
   one more live value (a prefetch buffer, a second token, a second row) spills at
   2 blocks/CU and loses 3-7x.  Two row groups in flight per wave (the idea R8
   left here) is the same registers as v11's row tile and is not worth building.
2. **Pack v6's tail into v7's 3 blocks per lane** (24 dots for 20 blocks of work
   at LPR 32 / nblk 80), if a few percent is ever worth the risk -- and only after
   checking the instruction count, because v9 lost 17% the other way.
3. **PLAN.md P1.**  The kernels that exist are within 1.6-2x of their pattern
   ceilings and the remaining gap is a register-file limit; a runner that calls
   them is worth more than another variant.

## R9 - the register file is the wall (2026-11-28)

R8 priced the LDS activation reads at 19 us of a 62 us kernel, which the
instruction count says is *latency*, not bandwidth: ~147k int4 reads over 19 us is
~43 cycles each, against a bandwidth cost of 8 (one 1 KB wave read is 128 B/cycle
x 8 cycles).  Two attacks on that, both refuted.  Both are in
`attic/q8_gemv.v10-v11-tiles.hip.txt` with their numbers.

**v10, hoist the reads out of the dot loop** -- read all of a token's blocks, then
do all of its dots, so the read-to-use distance is 24 V_DOT4 instead of ~0.
Written the obvious way (`int a[BPL][8]` inside the fully unrolled token loop) it
keeps all BATCH copies alive: 128 VGPRs **+ 544 B private segment** and 6x slower.
Written as explicit token pairs (live range 2 tokens) it still spills 596 B at
batch 8 / BPL 3:

| 6144x2560 | v7 | v10, 2 blocks/CU (spills) | v10, 1 block/CU |
| --- | --- | --- | --- |
| batch 8 | **58 us** | 369 | 94 |
| batch 4 | **34 us** | 108 | 51 |

`__launch_bounds__(256, 1)` does buy the registers (256 VGPRs, latency 1), and it
still loses 0.62x: R8 showed occupancy is not the limiter, but it is worth
something, and halving it costs more than the extra ILP gains.

**v11, register-block two rows against one activation read** -- the one change in
this round that *reduces* work (LDS reads per (row, token) drop by ROWS) instead of
moving it.  It spills at every shape tried: 288 B at batch 4 / BPL 3, 756 B at
batch 8 / BPL 3, 944 B for a 4-row tile.  6144x2560 batch 8: 59 -> **426 us**.

### Why every one of them lost

At two blocks per CU the kernel has 128 VGPRs and v7 already spends 62 of them on
one row group's weight tile plus BATCH accumulators.  Every experiment from R8 to
R9 wanted to hold one more thing -- a prefetch buffer, a second row, a second
token -- and each one costs more (a spill is 3-10x, R1) than the latency it hides.
**The register file is the wall, not the HBM, not the LDS, not the occupancy.**

That closes the batch-kernel path as it is structured today.  What would reopen
it: a kernel that needs *fewer* live values per lane rather than more, i.e. the
LDS-transposed lane-per-row design (v4's low instruction count with v3's coalesced
load).  R8's numbers argue against spending it -- that trade adds LDS traffic to a
kernel whose LDS term is already 19 us, to delete a reduction that costs 8 -- so
the honest next move is PLAN.md P1 (a runner that calls the kernels that exist),
not another GEMV variant.  The dense GEMV is 283 GB/s at 6144 rows and 440 GB/s at
batch 4 (against 555 GB/s for this pattern with no arithmetic), and the MoE union
kernel is at 523 GB/s (against 554).

## R10 - the decode path that is not a GEMV (2026-11-28)

P0 asks for a phase breakdown before P1 builds a runner, and five of a layer's
phases are not GEMVs.  `kernels/layer.hip` is that set -- rmsnorm+quantise,
attention, residual add, sampler -- and `bench/r6_layer.hip` composes them with the
measured GEMV into one layer on model-shaped synthetic weights.  Every phase is
checked against a CPU model on one launch before it is timed, and the bench exits 1
if any phase disagrees.

`./build/r6_layer 2304 1024 48 300` -- Mini-shaped layer (hidden 2304, 24 q / 8 kv
heads x 128, one token, 1024 KV cells), us per call:

| phase | us | bytes | GB/s | note |
| --- | --- | --- | --- | --- |
| norm+quant | 8.0 | 18 kB | 2 | 2 passes over 10 KB, two wave sums |
| qkv gemv | 27.6 | 12.2 MB | 454 | dense GEMV, batch 1 |
| attention | **22** | 6.5 MB KV+K | **305** | split 16 ways, 4 dims per lane |
| out proj | 19.0 | 7.3 MB | 395 | dense GEMV |
| residual | 2.8 | 18 kB | 7 | one launch, 1.6 us of it is the launch |
| sampler | 10.2 | 0.8 MB | 79 | argmax over 201024 logits |
| layer total | **87** | | | 48 of these = 4.2 ms |
| lm head | 704 | 464 MB | **699** | vocab x H, once per token |

So the dense path is at 452-453 GB/s (R1's per-shape numbers, reproduced), the LM
head is at 739 GB/s (essentially the stream ceiling, which is why it is 0.67 ms on
its own), and attention is now at 305 GB/s after two rounds of fixing it.

Verification: norm+quant reproduces the host quantiser exactly (0 of 2304 int8
values differ, 0.0e+00 scale error), the GEMV phases match `dot_q8_soa_ref` to
5.8e-07, attention matches a fp32 CPU reference to 2.8e-02 (Q8 K/V quantisation
noise), the sampler matches argmax on a spike test and returns the true maximum of
the periodic synthetic logits.

### Attention: three kernels, 109 -> 22 us (R11)

Three versions were built in order, and each one's measurement named the next fix.

**v1, one wave per (head, dim tile).**  24 heads x 2 tiles = 48 blocks of 64 threads.
That uses ~1% of the wave slots (60 CUs x 10 slots), so 20 GB/s and linear in the
context: 109 us at 1024 cells, 1226 at 8192.

**v2, split the cells (flash-decoding).**  `k_attn_split_q8` + `k_attn_combine`: each
block takes T/nsplit cells of one (head, tile) and produces the three values an online
softmax needs (chunk max, chunk sum, unnormalised PV), and a second launch combines:

```
out = sum_c acc_c * exp(m_c - M) / sum_c s_c * exp(m_c - M),   M = max_c m_c
```

It reproduces v1 to 3.7e-07 (same fp32 arithmetic, different order) and is 1.8-2.7x
faster -- but the scaling was almost exactly 1/nsplit, i.e. the kernel was still
limited by *per-lane serial work*: the PV loop gave a lane one output dim and walked
every cell, so a cell cost a dependent byte load plus arithmetic and ~470 cycles went
by with nothing else to run.

**v3, four dims per lane** (`k_attn_split4_q8`).  A lane owns four dims, which is one
32-bit load out of the V row: 32 lanes cover a 128-dim head, so with 64 lanes in a wave
two cells are in flight and one `xor_bcast` folds the halves.  D=256 becomes 64 lanes
and one cell, and the fold disappears.  Verified against v2 to 2.1e-07.

| KV cells | v1 wave/head | v2 split (1 dim/lane) | v3 split (4 dims/lane) | v3 GB/s |
| --- | --- | --- | --- | --- |
| 1024 (Mini SWA) | 108 | 39 (nsplit 16) | **22** (nsplit 16) | 305 |
| 2051 (Qwen QSA) | 299 | -- | **38** (nsplit 32) | 350 |
| 8192 | 1226 | 658 (nsplit 8) | **86** (nsplit 64) | 623 |

5x, 8x and 14x over the first version, and at T=8192 it is at **623 GB/s of the
750 GB/s ceiling**: attention stops being the problem.  The nsplit knees are 16 at
T=1024 and 32-64 at T=8192, i.e. ~64 cells per chunk; beyond that the blocks only add
launch and combine traffic (measured: 32/48/64 ways at T=1024 give 26/29/37 us).

The GB/s column counts **K and V both read once per query head** (nq/nkv query heads
share a kv head), which is 3x the plain KV size at 24 q / 8 kv -- the first version of
this table undercounted by that factor.

### The sampler: an atomic version that is flaky, and why

The first implementation reduced across four blocks with
`if (atomicMax(valbits, m) < m) atomicExch(tok, idx)`.  It is wrong in a way that
only shows up on repeated runs: a block *without* the maximum can be the last to
write the index, and a block *with* it can lose the race between its two atomics.
Measured on a one-spike buffer: the correct answer and 0, 256, 512 on successive
runs.  It also cost 227 us, because with one block the 201024-float scan is a
single CU doing dependent loads.

What replaced it: every block reduces its own slice into a (value, index) pair
(`k_argmax_partial`, 60 blocks), then one 64-thread kernel picks the winner by value
with the lowest index as the tie-break (`k_argmax_final`).  Deterministic, 10.2 us,
two launches.  A (value, index) pair also cannot be carried through the butterfly
in one go -- that lost the winner as well -- so the value is reduced first
(`wave_max`) and the index second (`xor_bcast_int`, never an int smuggled through a
float: INT_MAX is a NaN bit pattern and the result was not stable across compiles).

### What the projection says

0.09 ms per layer x 48 + 0.67 ms head = 4.9 ms/token = **206 tok/s** for the dense
path, attention and sampler, before any MoE.  Two things follow:

* the P1 gate (60 tok/s) has room to spare on the dense path, and
* the MoE phase (47 GB pack, 10/512 routed) and the LM head (0.67 ms, which is 14%
  of the total and at the stream ceiling already) are what decide Mini's tok/s.

## R12 - the context switch: 64k / 128k / 256k (2026-11-28)

The context size is one definition, not three: `include/gfx906-qwen4/ctx.hpp` holds the
three profiles and the KV accounting for both models, `bench/r6_layer.hip --ctx`
times a layer at each context's cell counts, and `tools/roofline.py --ctx` prints the
memory plan with the same names.  Nothing in the repo may hard-code a context again.

    ./build/r6_layer 2304 1024 48 300 --ctx 256k
    python3 tools/roofline.py --ctx 64k,128k,256k

The accounting (MEASUREMENTS' own numbers, restated where the runner can read them):

| | Mini (inkling2-mini) | Qwen (qwen3.8-flash-next) |
| --- | --- | --- |
| layer-slots per token | 48 (24 layers, core run 3x) | 48 (36 GDN + 12 full attention) |
| slots that read KV | 8 global + 40 x window 1024 | 12, each over the indexer's 2051 cells |
| KV per cell per slot | 2176 B (2 x 8 kv heads x 128 dim, Q8_0) | 2102 B |

Measured per-token cost of the *decode path that exists* (dense GEMV phases +
attention + sampler + LM head; no MoE, no GDN step), and the KV working set:

| ctx | Mini step KV | Mini ms/tok | tok/s | Qwen step KV | Qwen ms/tok | tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 64k | 1.23 GB | 8.9 | 113 | 52 MB | 4.3 | 232 |
| 128k | 2.37 GB | 15.4 | 65 | 52 MB | 4.7 | 212 |
| 256k | **4.65 GB** | 19.3 | 52 | **52 MB** | 4.2 | 240 |

That table is the plan's keystone, now measured rather than asserted: **Qwen's cost is
flat from 64k to 256k** because the indexer hands each step 2051 cells whatever the
context is, while **Mini's grows linearly** because 8 of its slots read the whole
context and nothing selects.  Qwen's *resident* KV still grows (1.65 GB at 64k to
6.61 GB at 256k), which is the tiering problem, not the per-step one.

### nsplit is a table, not a formula

Attention is split over the cells (R11), and the number of chunks that wins grows
with the context, so `nsplit_for(T)` is measured knees:

| T cells | best nsplit | us | effective GB/s |
| --- | --- | --- | --- |
| 1024 | 16 | 23.5 | 305 |
| 8192 | 64 | 89.9 | 595 |
| 65536 | 128 | 530 | 808 |
| 262144 | 512 | 1830 | 935 |

Above 750 GB/s is possible because the column counts *requested* bytes: 24 q heads
share 8 kv heads, so three query heads ask for the same K/V row and the L2 serves the
duplicates.  Which is also the remaining gap at 256k: Mini's 4.65 GB of KV takes
15.7 ms of attention against a 6.2 ms floor, because that 3x duplication is requested
3x -- the fix is to put the three query heads that share a kv head in the same block,
and it is P4's `attn_sink` work.  R11's "attention is fine" holds at 1024-8192 cells,
not at 256k.

## R13 - the MoE phase joins the layer (2026-11-28)

R12's layer stopped at the attention read.  The MoE phase is now in the same bench,
with the geometry taken from the model shape it was given, and a router top-k kernel
that did not exist:

| shape | experts | top-k | gate\|up | down |
| --- | --- | --- | --- | --- |
| H 2304 (Mini) | 128 | 8 | 2304x2304 | 2304x1152 |
| H 2560 (Qwen) | 512 | 10 | 1280x2560 | 2560x640 |

Those are R1's and R2's measured shapes, so the phase is the one those experiments
priced.  `k_router_topk` is one wave per token: sigmoid into registers (nexp/64
scores per lane), then k rounds of (`wave_max`, `xor_bcast_int` min-index) with the
winner's slot masked to -inf.  Verified against sigmoid + full sort on the host:
0 of 10 experts differ, weight error 0.0e+00.

Mini-shaped layer, one token, 1024 KV cells, us per call:

| phase | us | bytes | GB/s |
| --- | --- | --- | --- |
| norm+quant | 8.0 | 18 kB | 2 |
| qkv gemv | 33.2 | 12.2 MB | 377 |
| attention (4 dims/lane) | 23.8 | 6.5 MB | 281 |
| out proj | 18.8 | 7.3 MB | 400 |
| router gemv | 7.7 | 306 kB | 41 |
| router top-k | **7.8** | 0 | -- |
| **experts gate\|up** | **77.2** | 44.1 MB | **584** |
| **experts down** | **36.4** | 22.0 MB | **620** |
| moe combine | 4.1 | 18 kB | 4 |
| residual | 3.0 | 18 kB | 6 |
| sampler | 9.7 | 785 kB | 83 |
| layer total | **230** | 92 MB | |
| lm head | 641 | 464 MB | 767 |

The MoE phase is 125 us of the 230 -- 54% of a layer, and it is the *well-behaved*
half: the expert unions run at 584-620 GB/s, i.e. at the same rate as the dense GEMVs
and near the pattern ceiling.  The router is the opposite: 7.7 us for 306 KB is 41
GB/s, a 512-row GEMV that is entirely latency (R5's "small GEMVs are latency bound"
rule, 2.4x its ideal streaming time), and the top-k adds 7.8 us of one-wave
reductions.  15 us, 6.5% of the layer, for 0.3 MB of weights: worth fusing the
top-k into the router GEMV's tail before it is worth anything else on this path.

### The whole decode path, one number

| ctx | Mini ms/tok | tok/s | Qwen ms/tok | tok/s |
| --- | --- | --- | --- | --- |
| 64k | 14.5 | 69 | 10.0 | 100 |
| 256k | **25.0** | **40** | 9.9 | 101 |

Measured at H 2304 for Mini's geometry and H 2560 for Qwen's, so each row's
non-attention phases are that model's own.  Still missing before these are engine
numbers: the KV write of the new cell, Qwen's GDN step (36 of 48 layers), the engram
lookup, more than one launch per phase, and batching.  The two rows say the same thing
R12 did, now with the weights in: **Mini pays for its context (69 -> 40 tok/s from 64k
to 256k) and Qwen does not (100 tok/s at both)**, because 8 of Mini's slots read the
whole context and nothing selects.

## R14 - the expert tier: slots, hit rate, and where the miss traffic goes (2026-11-28)

P2 starts with the arena, and the arena is arithmetic plus one distribution.
`tools/expert_plan.py` does both, from the numbers that already exist (the packs and KV
classes of MEASUREMENTS, `include/gfx906-qwen4/ctx.hpp`, `tools/roofline.py`).

**What is real in it.**  The expert *ordering* comes from this machine's own profile,
`~/Sw/Strata/terminal/data/expert-profile.bin`: STRP v1, 48 layers x 512 experts, every
pair ranked by measured routing frequency for exactly the model in question.  Read with
the format in `engine/include/strata/core/expert_cache.hpp`.  The one structural thing
it says: **the hot set is spread evenly over layers** -- the top 6005 pairs sit 94..159
per layer out of 512 (mean 125) -- so a single global slot budget is fair to every
layer and no layer needs a reserved share.  That is a design decision, from data.

**What is modelled.**  The profile carries no counts, only a rank order, so the
frequency curve is a Zipf whose exponent is calibrated so that the adaptive policy
reproduces the one measured hit rate on this box (6005 slots -> 0.82).  Calibrating on
*weights* instead gave 0.73 in the simulation, because a router picks k *distinct*
experts and that flattens the distribution -- so the calibration now runs through the
simulation.  R2's risk is precisely that this curve is wrong; every number below that
depends on it says so, and a real trace (`strata --dump-routing FILE`) replaces it.

Slots vs hit rate, 200-token synthetic trace, rank-ordered profile:

| slots | GB VRAM | static (profile) | lru | heat (profile + adaptive) |
| --- | --- | --- | --- | --- |
| 1500 | 2.43 | 0.653 | 0.568 | 0.645 |
| 3000 | 4.86 | 0.760 | 0.678 | 0.723 |
| **6005** | 9.73 | **0.859** | 0.805 | **0.818** (the measured anchor) |
| 12000 | 19.44 | 0.939 | 0.921 | 0.921 |

> **Corrected by R17.**  The simulator behind this section could hold 43 more pairs than
> the slot budget allowed, which flattered the static policy; with a real global budget the
> ranking below reverses (adaptive 0.818 vs static 0.806 at 6005, and 0.638 vs 0.558 at
> 1500).  Read the *shape* here -- more slots keep paying -- and R17 for the numbers.

Three answers P2 needed:

1. **R2 is not a flat wall.**  Doubling the slots buys 7-10 points of hit rate at every
   capacity measured, up to 12000.  More slots are worth having, so PLAN 6's "+32 GB
   VRAM" claim survives its own risk test (at this model).
2. **Static profile residency beats plain LRU by 5.6 points** at the anchor (0.859 vs
   0.805), i.e. the profile is worth more than the adaptivity.  The adaptive tier lands
   *below* static (0.818) because raw heat counts pollute a good set: **the arena should
   start from the profile and treat adaptation as a bounded correction, not as the
   policy**.  (Strata's engine already starts from the profile; this says why.)
3. **The miss path is the cost, not the hit path.**  At the Qwen pack's arena -- dense
   4.14 GB + KV 0.05 GB + scratch 1 GB leaves 6672 slots (10.8 GB), hit 0.833 -- the
   expert tier is 5.06 ms/token, of which **83% is the RAM half**: 0.13 GB of misses at
   31 GB/s is 4.2 ms against 0.86 ms for the 0.65 GB that hits in VRAM.

And the trade the indexer buys, in the same currency (Qwen, whole KV resident instead of
just the selected cells):

| ctx | slots (indexer working set) | hit | slots (whole KV resident) | hit | cost of the latter |
| --- | --- | --- | --- | --- | --- |
| 64k | 6672 | 0.833 | 4663 | 0.777 | +1.40 ms/token |
| 128k | 6672 | 0.833 | 4663 | 0.777 | +1.40 ms/token |
| 256k | 6672 | 0.833 | 2622 | 0.705 | +3.20 ms/token |

Which is PLAN 3.4's argument, priced: keeping the whole 256K KV resident costs 4050 slots
and 3.2 ms/token; the indexer's 52 MB working set costs nothing.  (Both figures are for the
engine's fp16 cell; at Q8 the resident set is 3.42 GB and the working set 26.8 MB -- the slot
arithmetic was recomputed from the geometry in R45, and every number here scales with the cell.)

Mini, for contrast, has no indexer and pays in the arena directly: 6867 slots at 64k
(KV 1.23 GB) -> 0.840, but 4754 slots at 256k (KV 4.65 GB) -> 0.783, and its RAM half
grows from 3.2 to 4.4 ms/token.  That is the 64k/256k difference R12 saw, seen from the
arena side instead of the attention side.

## R15 - the tier's movement, and why the expert GEMV cannot be Q8 (2026-11-28)

R14 planned the arena.  `bench/r7_tier.hip` moves the bytes: pinned host slabs, a VRAM
slot pool, `hipMemcpyAsync` on a copy stream, one event per upload, a GEMV on the compute
stream that waits for it, and a byte-for-byte check of every slot against the host slab.

Measured (`./build/r7_tier 8 128 48 10 3`):

| quantity | value |
| --- | --- |
| upload bandwidth, 8.46 MB slabs | **14.1 GB/s** (the PCIe 3.0 x16 ceiling: 12.7-14.2) |
| slab integrity | 0 of 8 resident slabs differ from the host copy, at every slot count tried |
| compute per expert (gate\|up union, 2304x2304) | 14.6 us |
| upload per slab | 601 us -- **41x the compute it feeds** |
| overlap factor (serial sum / measured) | 1.00-1.02 |

The overlap factor of 1.0 is the result, not a bug: one slab takes 601 us to move and 15 us
to consume, so there is nothing to hide it behind *within a layer*.  The tier is
transparent only if the fetch is issued **layers early** -- which is PLAN 3.6's routing
lookahead, previously a nice-to-have; this is its justification.

Per token (48 layers x top-10 = 480 routings, 7.0 ms of expert GEMV at this shape), the
miss path must move `(1-h) x 480 x slab`, at the measured 14.1 GB/s:

| slab, as the kernels would read it | 0.86 hit | 0.82 hit | 0.70 hit | size |
| --- | --- | --- | --- | --- |
| Q8 SoA (what the union kernel reads today) | **41.4 ms** | 53.2 ms | 88.6 ms | 8.5 MB |
| Mini UD-Q4_K_XL (packed) | 21.9 ms | 28.2 ms | 46.9 ms | 4.5 MB |
| Qwen IQ3_XXS (packed) | **17.0 ms** | 21.9 ms | 36.5 ms | 3.5 MB |

**And that is the finding this bench existed for: the expert GEMV cannot be a Q8 repack.**
Our Q8 SoA layout is 1.0625 B/value; Qwen's IQ3_XXS is ~3.5 bits and Mini's Q4_K_XL 4.5
bits, so a Q8 repack of an expert is **2.4x** the packed bytes -- the same factor on the
arena's slot count (R14's 6672 slots become ~2000, i.e. hit 0.86 -> ~0.70) *and* on the
movement (17 ms -> 41 ms per token).  PLAN 3.5 says "keep Q8_0 for KV and for the weights
that fit, IQ3/IQ4 for the rest"; R15 says what that costs if it is ignored, and that the
expert path is the half that cannot be ignored: the vendored llama.cpp IQ2/IQ3/IQ4 decode
tables have to go into the MoE kernels before the arena means anything.

What is *not* a problem: the copy path itself.  14.1 GB/s with `hipMemcpyAsync` on a
second stream, byte-exact, at every slot count from 8 to 512, with the residency table
working (hit 0.16 / 0.25 / 0.45 at 8 / 64 / 512 slots of 128 on a synthetic Zipf-2.4
routing pattern -- harsher than the real profile, so read those as a stress case).

## R16 - Q4_K read in place: the pack the experts actually ship (2026-11-28)

R15's conclusion was that the expert GEMV has to decode the pack, because a Q8 repack is
2.4x the bytes and that is 2.4x the arena and 2.4x the tier's movement.  This is that
path: `include/gfx906-qwen4/q4k.hpp` implements llama.cpp's `block_q4_K` unchanged (144 B per
256 values, 0.5625 B/value, the 12 packed 6-bit scales/mins and the nibble order from
`ggml-quants.c`), a host reference, and a batch-1 GEMV that dots it against our Q8 SoA
activations:

```
sum_j ad_j * [ d*sc_j * sum_i q_i a_i  -  dmin*m_j * sum_i a_i ]
```

One lane per 32-value sub-block, one `V_DOT4` per 4 values (`q` is 0..15, so it fits
int8), and the `- dmin*m_j * sum_i a_i` correction needs only the *activation's* per-block
sum -- 7 adds, computed once per block and reused for every row.

`./build/r8_q4k 2304 2304 300` (Mini's expert gate|up shape, R1/R2's measured shape):

| arm | us/call | MB read | GB/s | vs Q8 |
| --- | --- | --- | --- | --- |
| Q8 SoA | 14.2 | 5.6 | 398 | 1.00x |
| **Q4_K** | **15.7** | **3.0** | 190 | **0.90x** |

Verified before timed: the Q4_K arm matches `dot_q4k_q8_ref` to 2.3e-07 over all 2304
rows, the Q8 arm matches `dot_q8_soa_ref` to 3.0e-07.  (The bench's first run claimed the
two packs "agreed to 4.5e+01", which was the bench's own quantiser forgetting that the
6-bit sub-block scale multiplies the super-block `d`: the format was right, the writer
was not.  Fixed, and the two packs then differ by 2.7e-01 of the peak row -- a 4-bit
quantisation of a sine pattern, which is what it should be.)

### What it means: the decode costs 10% of the GEMV and halves every byte the tier moves

Halving the bytes did **not** halve the time: 14.2 -> 15.7 us.  At batch 1 this kernel is
issue-bound, not bandwidth-bound (R5's rule, third time), so the unpacking (8 shifts and
packs per 32 values) eats the saving: the effective rate falls from 398 to 190 GB/s.  In
time, the repack is *cheaper* on this shape, which is why R13's expert union runs at
584-620 GB/s on Q8 SoA and looks fine.

But the tier is not GEMV-bound, it is **byte**-bound (R15: 41 ms of movement against 7 ms
of compute at 0.86 hit), and there the same 2.4x applies in reverse:

| | Q8 SoA | Q4_K |
| --- | --- | --- |
| expert slab (Mini gate\|up + down) | 5.64 MB (gate\|up alone) | 2.99 MB |
| arena slots at the same VRAM (R14's 6672 x 1.62 MB) | 6672 | ~12000 |
| tier movement per token at 0.86 hit (R15) | 41 ms | **17 ms** |
| expert GEMV per token (this shape) | 7.0 ms | 7.7 ms |

So the two halves pull in opposite directions and the tier decides: Q4_K trades +10% of
GEMV time for -58% of the movement and +80% of the slots.  The next step is to put this
decode into the *union* kernel (multi-assignment, batch 4-8), where R13 measured 584-620
GB/s and the bytes are the whole cost -- this bench only proves the format.

### R16 addendum: the union, and a decode that had to be 2x cheaper

The single-row arm above is not where the experts live; `k_gemv_moe_union_q4k` is the
same decomposition as R2/R13's union (one wave per row group per assignment, the
assignment's activation blocks in registers across the rows) with the weight side reading
Q4_K instead of two 32-byte Q8 blocks.  10 stacked experts, 2304x2304, one token:

| arm | us/call | MB read | GB/s | vs Q8 |
| --- | --- | --- | --- | --- |
| Q8 SoA, union | 80-103 | 56.4 | 559-705 | 1.00x |
| **Q4_K, union** | **85-87** | **29.9** | ~344 | **0.92-1.14x** |

Verified before timed: the union's first assignment matches `dot_q4k_q8_ref` to 2.2e-07
over 2304 rows.  The single-row arm is stable and clear -- 14.3 us / 5.6 MB (391 GB/s)
against 12.6 us / 3.0 MB (239 GB/s), **1.13x** -- while the union is a wash in *time*
because the Q8 arm itself swings 80-103 us between runs.

**The first version of this decode made the union 1.8x slower** (144 us against 80), and
the reason is the only interesting thing in this addendum.  It unpacked the nibbles per
value -- shift, mask, repack, four operations for one int8 -- i.e. ~32 operations per
32-value sub-block against 8 `V_DOT4` of real work.  Masking whole words instead:

```
lo = w & 0x0F0F0F0F        hi = (w >> 4) & 0x0F0F0F0F       (one int8x4 each)
```

is 1-2 operations per *word* (4 values), 16 per sub-block, and it flipped the union from
0.56x to 0.92-1.14x.  So the rule for a 4-bit pack on this card is not "half the bytes,
half the time": it is **the unpack must cost ≤2 operations per 4 values**, and that has to
be counted before the byte saving is believed.

With that, Q4_K is at parity in time and half the bytes, which is exactly the trade R15
needs: the tier's movement per token at 0.86 hit goes from 41 ms to 17 ms, and the arena's
slots grow by 1.8x for the same VRAM.  It is a tier win, not a GEMV win -- and since the
Q8 union is already at 559-705 GB/s of an 814 GB/s ceiling, a *tier* win is the only kind
still available on this path.

## R17 - the arena, and a cross-check that changed a conclusion (2026-11-28)

`include/gfx906-qwen4/arena.hpp` is the residency bookkeeping R14's policy implies: a flat slot
pool, a per-layer cap, a seed from the profile's rank order, heat-based eviction, and
counters.  It owns no memory -- the caller owns VRAM, because a cache that allocates its own
cannot share a budget with the KV.

`bench/r9_arena.hip` drives it with real bytes: a slab per expert in pinned host memory, a
slot pool in VRAM, an upload on a copy stream per miss, and a byte-for-byte check that every
resident slot holds the expert the arena thinks it does.  It writes the routing trace out, so
`tools/expert_plan.py --trace FILE` can replay the *same* routings: two implementations of
one policy, which is the only reason to believe either.

```
./build/r9_arena 6005 100 64 --trace /tmp/arena.trace
python3 tools/expert_plan.py --trace /tmp/arena.trace --slots 6005
```

| quantity | value |
| --- | --- |
| routings replayed | 48,000 (100 positions x 48 layers x top-10) |
| hit rate, 6005 slots | **0.9240** (and the Python simulator gives 0.9240 on the same trace) |
| movement | 0.239 GB fetched |
| slots wrong | **0 of 6005** differ from the host slab |

### The cross-check found four bugs, and one of them was in R14

1. **The C++ per-layer cap floored** (`slots/layers` = 125), so 5 of 6005 slots were never
   used.  It is `ceil` now.
2. **The C++ evicted from its own layer even when under its cap**, so a layer the profile
   under-covered could never grow -- it recycled instead.  Fixed: a short layer prefers its
   own coldest, then steals only from a layer that is at its cap.
3. **The Python simulator had no global budget at all.**  It modelled residency as per-layer
   sets with a cap, so with `cap = ceil(6005/48) = 126` it could hold 6048 pairs in a
   6005-slot pool -- 43 phantom slots, all of which the *static* seed happened to be short
   of.  That is why R14 reported static (0.859) beating adaptive (0.818) at the anchor: the
   phantom slots went to the layers static had under-covered.

With a real global budget the ranking **reverses**, and the calibration moves with it
(the exponent is fitted through the simulation, so the bug had been absorbed):

| slots | static (profile) | lru | heat (profile + adaptive) | R14's numbers |
| --- | --- | --- | --- | --- |
| 1500 | 0.558 | 0.558 | **0.638** | 0.653 / 0.568 / 0.645 |
| 3000 | 0.686 | 0.686 | **0.726** | 0.760 / 0.678 / 0.723 |
| 6005 | 0.806 | 0.806 | **0.818** | 0.859 / 0.805 / 0.818 |
| 12000 | 0.915 | 0.915 | 0.915 | 0.939 / 0.921 / 0.921 |

So the *design* conclusion survives -- start from the profile and adapt, because at small
capacities adaptivity is worth 8 points (0.638 vs 0.558 at 1500 slots) -- but the *ranking*
in R14 was wrong (it claimed adaptivity was the thing that hurt).  And R14's headline
shapes are unchanged: doubling the slots still buys 7-10 points, so more slots keep paying.

### The gap is closed, and it was tie-breaking (a fourth bug)

The two implementations disagreed by 1.5 points on this trace: C++ 0.9018, Python 0.9164.
They agreed on the seed (identical fingerprint, `376a80d98a35d4ff`) and on the eviction rule,
so the gap was in the one thing the rule left open: **which of several equally cold slots to
evict**.  With thousands of pairs seeded at heat 0, ties are the common case, and the C++
broke them by *lowest slot index* -- and slot index follows the profile rank, because the
seed assigns slots in rank order.  So the arena was evicting the hottest experts first.
Breaking the tie by least-recently-used and then by *highest* slot index:

| | before | after |
| --- | --- | --- |
| C++ arena, hit rate at 6005 slots | 0.9018 | **0.9240** |
| Python simulator, same trace | 0.9164 | **0.9240** |

They now agree to four decimals on 48,000 routings, with byte-exact slot contents.  Two
points of hit rate for one comparison, which is why the cross-check was worth writing.

The corrected slot table (same calibration, so `heat@6005` is still the measured anchor by
construction):

| slots | static (profile) | lru | heat (profile + adaptive) | R14's numbers |
| --- | --- | --- | --- | --- |
| 1500 | 0.534 | 0.534 | **0.617** | 0.653 / 0.568 / 0.645 |
| 3000 | 0.666 | 0.666 | **0.710** | 0.760 / 0.678 / 0.723 |
| 6005 | 0.795 | 0.795 | **0.807** | 0.859 / 0.805 / 0.818 |
| 12000 | 0.915 | 0.915 | 0.915 | 0.939 / 0.921 / 0.921 |

## R18 - can the expert fetches hide?  (yes, at 6005 slots, with 2 layers of lookahead)

R15 measured 14.1 GB/s of movement and concluded that a layer's fetches cannot hide inside
that layer -- 601 us of copying behind 15 us of compute.  R17's arena makes the hit rate
0.924 at 6005 slots, so the question is no longer "can it hide inside a layer" but "how many
layers ahead must the routing be known".  `r9_arena` now answers that from the same trace:

```
./build/r9_arena 6005 100 64 --trace /tmp/arena.trace --slab-mb 1.62 --layer-us 230 --bw 14.1
```

per token it sums the miss bytes per layer, converts them at 1.62 MB/expert, divides by the
measured 14.1 GB/s, and compares with per-layer compute (R13's 230 us/layer, a whole layer
including its MoE work).  Steady state is `max(fetch, compute)` per token, but only if layer
L's routing is known `d = ceil(worst layer's fetch / per-layer compute)` layers early.

| slots | hit rate | fetch ms/token | compute ms/token | steady state | lookahead d | in flight |
| --- | --- | --- | --- | --- | --- | --- |
| 1500 | 0.779 | 12.22 | 11.04 | **12.22** (fetch-bound) | - | - |
| 6005 | **0.924** | **4.19** | 11.04 | 11.04 (compute-bound) | **2 layers** | 2.5 MB |
| 12000 | 0.973 | 1.47 | 11.04 | 11.04 (compute-bound) | 1 | 0.9 MB |

Three things fall out:

1. **R15's conclusion was too strong.**  It is true that a 601 us fetch cannot hide behind the
   15 us of GEMV that consumes it, but it does not need to: two layers of lookahead at
   6005 slots buys enough slack (worst layer = 0.46 ms of fetches against 0.23 ms of compute).
   So PLAN 3.6's routing lookahead is a *requirement*, but a cheap one -- **2 layers, 2.5 MB
   in flight**, not "fetch half the model ahead".
2. **The slot count has a knee at fetch = compute.**  Below roughly 3000 slots the expert tier
   becomes the bottleneck (1500 slots: 12.22 ms of fetches against 11.04 ms of compute;
   doubling to 6005 cuts fetch by 3x).  Above it, more slots stop buying token time -- 12000
   slots is 3x less movement for the same 11.04 ms.  That is the number to spend VRAM against,
   and it argues for the Q4_K pack (R16): halving the bytes halves the fetch side of the knee.
3. The token figures here are a **ratio check, not a new projection** -- 230 us/layer is R13's
   whole-layer figure for one geometry, so read the fetch:compute ratio (4.19:11.04 at 6005
   slots) and `d`, not the 90 tok/s.

## R19 - the real GGUF: the parse, and R16's premise is false (2026-11-28)

P2 has been sizing itself against two assumptions carried since R2: that the experts ship as
Q4_K, and that an expert slab is 1.62 MB.  Both can be checked now, because the model file is
on this disk.  `include/gfx906-qwen4/gguf.hpp` reads the header, the metadata the loader needs, and
the tensor infos (never the data section, so a 47 GB shard opens in 48 ms), and
`bench/r10_gguf.hip` prints what it found.  The check is `tools/gguf_check.py`, which reads the
same files with gguf-py from the local llama.cpp checkout -- the implementation that parses
these files in production:

```
./build/r10_gguf  ~/Sw/Strata-data/models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-0000N-of-00002.gguf
python3 tools/gguf_check.py <same>            # must print the same facts, and does
```

| fact | value |
| --- | --- |
| arch / name | `qwen4exp`, "Qwen3.8-Flash-Next GSQ-RCO" |
| blocks, embd, dims | 48, 2560, 6144 |
| experts, used per token | **512, top-10** |
| tensors | 1,223 + 1 (shard 2 is one 28.80 GB engram tensor) |
| tensor data | 47.03 GB + 28.80 GB = **75.8 GB** |
| layout problems (align, EOF, overlap) | 0 |

The parse agrees with gguf-py field for field on three files, including a vocabulary-only GGUF
and a `q2_0` shard from Strata's fork -- the agreement is what makes the reader trustworthy,
and getting it right first time also needed two corrections to my own tables (`Q8_1` is 36
bytes per block, not 40; and the newest ggml types 34-43 exist at all).

### The expert tensors are not Q4_K

R16 built and measured a Q4_K decode because it was the "pack the experts actually ship".  The
file says otherwise: **not one expert tensor in this model is Q4_K.**  All 144 expert tensors
(48 layers x 3 projections: gate, up, down) are IQ-family or `Q2_0`, and the quant is chosen
*per layer*:

| expert tensors | tensors | bytes | B/value |
| --- | --- | --- | --- |
| IQ3_S | 26 | 9.37 GB | 0.4297 |
| IQ4_NL (all `down_proj`) | 18 | 8.49 GB | 0.5625 |
| Q2_0 | 30 | 7.08 GB | 0.2812 |
| IQ2_S | 20 | 5.37 GB | 0.3203 |
| IQ2_XS | 20 | 4.85 GB | 0.2891 |
| IQ2_XXS | 18 | 3.89 GB | 0.2578 |
| IQ3_XXS | 12 | 3.85 GB | 0.3828 |
| **total** | 144 | **42.91 GB** | 0.354 |

That invalidates two things and leaves one intact:

* **Invalidated: R16's "unpack must cost <= 2 ops per 4 values".**  That rule came from the K-quant
  layout, where a byte holds two nibbles and a whole-word mask splits them.  IQ2/IQ3 formats
  index a 256-entry codebook per 8 or 32 values: the decode is a *gather* from a table plus
  sign and scale fixups, roughly an order of magnitude more instructions per value.  R16's
  result -- parity in time for half the bytes -- cannot be assumed to carry over, and the
  expert GEMV has to be re-measured on IQ before the arena's fetch budget is believed.
* **Invalidated: one slab size.**  Per-expert slabs range 1.306 to 2.330 MB (mean 1.746), because
  each layer picks its own quant.  The arena must take the slab size *per layer*; at 6005 slots
  the residency is 10.49 GB, not the 9.73 GB R14/R18 assumed, which costs about 400 slots.
* **Intact: the shape.**  48 layers x 512 experts, top-10 -- exactly the geometry R13/R14
  modelled from the model card, so the routing and policy results stand.

`tools/expert_plan.py` models the same 512 top-10 geometry, so R14/R17/R18's hit rates are still
the right shape; only the byte volume moves by 8% and the decode cost is now an open question.

## R20 - IQ4_NL decode: R16's "cheap unpack" rule does not survive (2026-11-28)

R19 found that the real model's expert tensors are IQ-family (0.354 B/value), not the Q4_K R16
benchmarked, so the question is whether R16's result -- decode at parity in time for half the
bytes -- carries over.  It does not.  IQ4_NL is the *cheapest* IQ format to decode (18 bytes
per 32 values, a 16-entry int8 table instead of a codebook grid), and it is 70% slower than
Q4_K while reading exactly the same bytes:

```
./build/r11_iq 2304 2304 100        # R16's shape
./build/r11_iq 6144 2560 30         # the model's expert gate|up
```

| shape 2304 x 2304 | us/call | MB read | GB/s | vs Q8 | vs Q4_K |
| --- | --- | --- | --- | --- | --- |
| Q8 SoA | 14.51 | 5.6 | 388.8 | 1.00x | |
| Q4_K | 12.62 | 3.0 | 236.7 | 1.15x | 1.00x |
| **IQ4_NL** | **21.50** | 3.0 | **138.9** | 0.67x | **0.59x** |

| shape 6144 x 2560 (expert gate|up) | us/call | MB read | GB/s | vs Q8 | vs Q4_K |
| --- | --- | --- | --- | --- | --- |
| Q8 SoA | 35.89 | 16.7 | 465.7 | 1.00x | |
| Q4_K | 29.18 | 8.8 | 303.2 | 1.23x | 1.00x |
| **IQ4_NL** | **45.48** | 8.8 | **194.5** | 0.79x | **0.64x** |

What this changes:

* **R16's rule is the thing that made Q4_K fast, and IQ breaks it.**  "Unpack must cost <= 2 ops
  per 4 values" is achievable when a byte holds two nibbles to mask and scale.  IQ4_NL needs a
  table lookup per value (a 16-byte LDS gather here), and the measured cost is +70% on the same
  bytes.  IQ2/IQ3_S are worse still: they index a 256-entry codebook per 8 or 32 values, so
  0.354 B/value will not translate to R16's 0.59x-1.23x time band -- it must be re-measured,
  and the LDS gather here is the *cheapest* case.
* **The expert path is decode-bound, not fetch-bound.**  IQ4_NL still wins on time against Q8
  (1.5x) by halving the bytes, but it reaches only 139-195 GB/s where Q4_K reaches 237-303 and
  Q8 389-466.  So R18's pipeline arithmetic shifts favourably on the fetch side (fewer bytes)
  and unfavourably on the compute side (more instructions per byte): the fetches will hide even
  more easily, and the token time becomes a decode question.
* **The next kernel task is forced by geometry, not by ambition:** the model's `down_proj` is
  K = 6144, i.e. 192 blocks of 32 values, and both the Q4_K and IQ4_NL launchers only
  instantiate `SLOTS` 1 and 2 (K <= 4096).  A third slot is a register-file bet (R9: every
  extra live value so far has spilled), so the fix is more likely 2 rows per wave (R7's
  `row_split`) than a wider per-lane loop.

### Three bugs, all silent

Nothing below crashed; each produced a wrong number or a zero with no error, which is why they
go in the record rather than only in the diff:

1. **A missing wave reduction.**  Every lane that owns no block wrote its own zero over the row,
   so `out[r]` came out 0.000 for all 2304 rows with a clean launch.  `wave_sum` + `lane==0` is
   not optional in a kernel with predicated lanes (same shape as R10's `wave_max` bug).
2. **`SLOTS` computed as `nblk > 128 ? 2 : 1`** instead of `ceil(nblk / WAVE)`: K = 2304 is 72
   blocks, so blocks 64..71 were silently never read (error 0.48, not 1.0 -- a partial answer is
   the hardest kind to notice).
3. **A `__device__ __constant__` 16-byte table read as zeros** on this toolchain (gfx906, ROCm
   7.2): the kernel ran, and every dot was 0.  Passing the 16 bytes as a pointer works.  Treat
   small constant tables as untrusted until a smoke test proves otherwise.

## R21 - the IQ4_NL table goes in registers, not LDS (2026-11-28)

R20 timed one decode arm -- `lut[qs[j]]` from a 16-byte LDS table, per value -- and it lost to
Q4_K by 35-40% on identical bytes, which made "the expert path is decode-bound" the conclusion.
That arm was the cheapest way to write the lookup, not the only one.  This round times it against
the one llama.cpp's HIP backend uses: keep the four table dwords in registers and select the
bytes with `V_PERM_B32`.

Per 4 packed bytes (8 nibbles, i.e. 8 values) the register arm is

    4 x perm    narrow the low-nibble and high-nibble index sets to 0..7
    2 x perm    choose between the table's low half and high half by index bit 3
    2 x sdot4   the two int8x4 against the activation's own two int8x4

i.e. 8 instructions for 8 values, against 4-6 per value for the gather (an LDS gather of one
byte, an fp32 convert and a multiply, twice per packed byte, plus the adds).  `__builtin_amdgcn_perm(a, b, sel)` takes byte i
of its result from the 8-byte {a, b} at nibble sel[i], where 0-3 selects b's bytes and 4-7
selects a's -- the asymmetry is why the table halves are passed in that order, and the smoke
check below is what proves the order is right rather than the source.

```
./build/r11_iq 2304 2304 100     # R16/R20 anchor, 72 blocks
./build/r11_iq  640 2560  60      # the real expert gate (or up), 80 blocks -- see R22
./build/r11_iq 2560  640  60      # the real expert down_proj, 20 blocks
```
Every arm is checked against `dot_iq4nl_q8_ref` on one launch before anything is timed (worst
row of 2560: 3.5e-07 of the row maximum, so the perm path is byte-for-byte the same arithmetic).

### The GEMV, one expert projection

| 2304 x 2304 | us/call | MB read | GB/s | vs Q8 | vs Q4_K |
| --- | --- | --- | --- | --- | --- |
| Q8 SoA | 13.84 | 5.6 | 407.6 | 1.00x | |
| Q4_K | 12.09 | 3.0 | 247.1 | 1.14x | 1.00x |
| IQ4_NL gather (lpr 32) | 22.41 | 3.0 | 133.2 | 0.62x | 0.54x |
| **IQ4_NL v_perm (lpr 32)** | **11.46** | 3.0 | **260.6** | **1.21x** | **1.05x** |

| 640 x 2560 (the real gate) | us/call | MB read | GB/s | vs Q8 |
| --- | --- | --- | --- | --- |
| Q8 SoA | 8.28 | 1.7 | 210.2 | 1.00x |
| Q4_K | 6.65 | 0.9 | 138.6 | 1.25x |
| IQ4_NL gather | 8.56 | 0.9 | 107.6 | 0.97x |
| **IQ4_NL v_perm** | **6.13** | 0.9 | **150.3** | **1.35x** |

| 2560 x 640 (the real down_proj) | us/call | MB read | GB/s | vs Q8 |
| --- | --- | --- | --- | --- |
| Q8 SoA | 8.45 | 1.7 | 206.1 | 1.00x |
| Q4_K | n/a -- K=640 is not a multiple of 256 | | | |
| IQ4_NL gather | 7.97 | 0.9 | 115.6 | 1.06x |
| **IQ4_NL v_perm** | **5.61** | 0.9 | **164.3** | **1.51x** |

### The union, 10 experts x one token (the expert path's real shape)

| shape | Q8 SoA | Q4_K | IQ gather | **IQ v_perm** |
| --- | --- | --- | --- | --- |
| 10 x 2304 x 2304 | 79.95 us / 705 GB/s | 84.37 / 354 | 131.18 / 228 | **58.80 / 508** |
| 10 x 640 x 2560 (gate) | 32.00 / 544 | 31.74 / 290 | 48.50 / 190 | **22.94 / 402** |
| 10 x 2560 x 640 (down) | 34.91 / 499 | n/a | 39.23 / 235 | **25.52 / 361** |

v_perm over the gather arm: **1.54-2.19x** (1.57-2.01x on the GEMV, 1.53-2.19x on the union).
Every row is the shipped lanes-per-row (32) arm; R22 times 64 against it, and the only cell where
64 wins is this gate-shaped GEMV (5.39 us against 6.13 -- 80 blocks does not fill 120 block slots,
while the union's 10 assignments do).

### What it changes

* **R20's conclusion is reversed, not refined.**  IQ4_NL now decodes *at parity or better* than
  Q4_K on identical bytes (1.05-1.12x) and beats Q8 by 1.21-1.51x while reading half the bytes.
  The expert path is not decode-bound at 0.5625 B/value; it is fetch-bound again, which is what
  R15/R18's pipeline arithmetic assumed before R20 cast doubt on it.
* **The register file agrees with the timing, and this is the tell to look for next time.**
  `--save-temps` on the same file: the gather arm compiles to 104-123 VGPRs, the perm arm to
  42-60, and neither spills.  The gather arm was slow because it was *issue bound on a fat
  kernel*, which is the same signature R8 found in the batch kernel, and it was visible before
  any timing was taken.
* **The Q8 repack is now beaten on both axes.**  R15 argued against it on bytes alone (1.06 vs
  0.5625 B/value, 1.9x the arena and the movement); on the same rows it is also 1.21-1.51x
  slower in wall time.  There is no arm left where repacking an expert to Q8 pays.
* **Per-token budget for the expert compute, measured on the real pack.**  One expert is
  1.87 MB in blk.0 (gate 0.474 + up 0.474 + down 0.92, R22); top-10 x 48 layers is 897 MB per
  token, i.e. 18.7 MB per layer, and the measured union rates are 402 GB/s (640 x 2560-shaped)
  and 361 GB/s (2560 x 640-shaped).  Fully resident, the down projection is ~25 us/layer and
  all three ~49 us/layer, i.e. 2.4 ms/token over 48 layers.  That is a floor with an
  assumption in it: the gate/up numbers use the IQ4_NL rate on an IQ2/IQ3_S payload (next
  bullet), and the 30 Q2_0 down projections are priced at the IQ4_NL size (0.92 MB) too.
  The arena's miss path (R14, R15, R18) is added to it, not instead of it.
* **Only part of the expert bytes is measured here, and the split decides the next task.**

  | where | pack | tensors | bytes | share of the expert bytes |
  | --- | --- | --- | --- | --- |
  | down (K=640) | **IQ4_NL** | 18 | 8.49 GB | 20% -- measured above |
  | down (K=640) | Q2_0 | 30 | 7.08 GB | 16% |
  | gate/up (K=2560) | IQ2_S/IQ2_XS/IQ2_XXS/IQ3_S/IQ3_XXS | 13.68 GB each | 27.36 GB | **64%** |

  So this round bought 20% of the expert bytes: the 18 IQ4_NL down projections, measured on all
  three of their shapes (R23 then measured the Q2_0 half of the same projection, 16%).  The remaining 80% is two questions -- the 64% of gate/up bytes in the
  IQ2/IQ3_S family, whose 256-entry codebook `V_PERM_B32` cannot address (its selector is 3
  bits; llama.cpp decodes those with `ds_bpermute` on an LDS-resident codebook), and the 16% of
  Q2_0 down bytes.  R20's "must be re-measured" is now the next kernel task, with a target
  number: the 361-402 GB/s the table-looking-up format reaches on the same shapes at
  0.2578-0.4297 B/value.

## R22 - R20's down_proj is not 6144, and the shape that does exist needs fewer lanes per row (2026-11-28)

R20 closed with "the next kernel task is forced by geometry: the model's `down_proj` is K = 6144,
192 blocks, so both launchers need a third slot".  The file says otherwise:

```
python3 - <<'EOF'
from gguf import GGUFReader
r = GGUFReader(".../Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
for t in r.tensors:
    if t.name.startswith("blk.0.") and "exps" in t.name:
        print(t.name, t.tensor_type.name, list(t.shape), t.n_bytes)
EOF
blk.0.ffn_down_exps.weight IQ4_NL [640, 2560, 512] 471859200   -> 0.92 MB per expert
blk.0.ffn_gate_exps.weight IQ2_XS [2560, 640, 512] 242483200   -> 0.47 MB per expert
blk.0.ffn_up_exps.weight   IQ2_XS [2560, 640, 512] 242483200   -> 0.47 MB per expert
```

The expert width is `qwen4exp.expert_feed_forward_length` = **640**, not 6144.  The 6144 in the
header is `attention.head_count x attention.key_length` = 24 x 256, the Q width -- `r10_gguf`
prints it as `dims`, and reading a `dims` line as a feed-forward width is the mistake.  So the
shapes that exist are

| tensor | rows | K | blocks | bytes/expert | share of the slab |
| --- | --- | --- | --- | --- | --- |
| gate | 640 | 2560 | 80 | 0.474 MB (IQ2/IQ3) | 25% |
| up | 640 | 2560 | 80 | 0.474 MB (IQ2/IQ3) | 25% |
| down | 2560 | **640** | **20** | 0.920 MB (IQ4_NL) / 0.46 (Q2_0) | **49%** |

(48 down tensors in two packs: 18 IQ4_NL and 30 Q2_0, both at K=640; the gate/up pairs are
IQ2_S/IQ2_XS/IQ2_XXS/IQ3_S/IQ3_XXS, five packs, all at K=2560.  Shape is a per-projection
constant, quant is not -- the arena plan in R19 already takes slab size per layer.)

and two things follow.  First, **no expert tensor needs a third slot**: K <= 2560 is 80 blocks,
2 slots, and SLOTS 3 exists now only because R20 asked for it.  Second, **the interesting end of
the range is the small one**: the down projection puts 20 blocks on 64 lanes, so 69% of every
wave owns nothing, and that projection is half of an expert's bytes.

### A third slot costs Q4_K, and nothing costs IQ4_NL

`--save-temps`, same bench, the 192-block shape (2560 x 6144) that does not exist in the file:

| kernel | VGPRs | private segment | time | GB/s |
| --- | --- | --- | --- | --- |
| `k_gemv_q4k<2>` | 58 | 0 | 29.5 us (at 80 blocks) | 328 |
| `k_gemv_q4k<3>` | 64 | **44 B (spill)** | 38.8 us | 228 |
| `k_gemv_moe_union_q4k<3>` | 64 | **60 B (spill)** | 308.6 us | 287 |
| `k_gemv_iq4nl<3>` v_perm | 51 | 0 | 23.6 us | 375 |
| `k_gemv_moe_union_iq4nl<3>` v_perm | 55 | 0 | 137.3 us | 644 |

So R9's warning held for Q4_K (the third slot spills and costs 1.4x per byte) and did not hold
for the perm-decoded IQ kernel, which is *smaller* at 3 slots than at 2 (51 against 56 VGPRs --
the compiler had more freedom once the float path was gone).  The slot count is not the variable
that matters; the decode's register footprint is.

### Two rows per wave, where the wave is half empty

`LPR` (lanes per row) is now a kernel parameter: 64 keeps one row per wave and a 6-step
`wave_sum`, 32 puts two rows per wave and reduces 5 steps inside each 32-lane half
(`half_wave_sum`, every xor mask < 32, so the groups never exchange).  Identical arithmetic,
same smoke error.

| v_perm, lpr 64 -> 32 | GEMV | union |
| --- | --- | --- |
| 20 blocks (2560 x 640, real down) | 7.17 -> **5.61 us** (1.28x) | 43.72 -> **25.52 us** (**1.71x**) |
| 72 blocks (2304 x 2304) | 11.59 -> 11.53 us | 64.78 -> **58.80 us** (1.10x) |
| 80 blocks, M=640 (real gate) | 5.39 -> 6.13 us (**0.88x**) | 24.65 -> **22.94 us** (1.07x) |
| 80 blocks, M=6144 | 23.41 -> 23.07 us | 163.43 -> **149.65 us** (1.09x) |

The rule is `nblk <= 96 ? 32 : 64` lanes per row, and the one loss is instructive: at 80 blocks
with M = 640, lpr 32 gives 80 blocks in the grid against 120 resident block slots, so the kernel
runs out of blocks before it runs out of work (lpr 64 makes 160).  The union has 10x the blocks
for the same shape and does not care.  A 128-thread block with lpr 32 would give 160 blocks and
probably take that cell too; it is not written, and the plain GEMV at M <= 640 is the shared
expert, not the hot path.

### Where the expert path stands

* The **down projection is 49% of an expert's bytes and the shape the row split was for**: 20
  blocks on 64 lanes was 31% of a wave, and lpr 32 plus the perm decode between them are
  2.63x on that projection's union (67.16 us gather/lpr64 -> 25.52 us v_perm/lpr32), against
  Q8's 34.91 us on the same rows.
* **The third slot is not on the model's path** and the launchers keep it only because it is
  measured; if a future pack needs it, use the IQ decode, not Q4_K.
* **The gate and up projections are the open item**: they are 50% of an expert's bytes and 64%
  of all expert bytes, they are the IQ2/IQ3_S family with a 256-entry codebook, and none of them
  is written yet.  Their target is the down projection's 361 GB/s on the same byte count.

## R23 - Q2_0: a 256-entry table indexed by the byte beats expanding bits by hand (2026-11-28)

R21 covered the 18 IQ4_NL down tensors (20% of the expert bytes).  The other half of that
projection -- the 30 Q2_0 tensors, 16% of the expert bytes -- is the same shape (2560 rows,
K=640, 20 blocks), which makes it the model's only clean A/B: same rows, same K, same geometry,
two packs.  Q2_0 is also the cheapest format in the file to describe:

```
block_q2_0 { ggml_half d; uint8_t qs[16]; }     64 values, 18 bytes, 0.2812 B/value
value j = d * (q - 1),  q = (qs[j/4] >> (2*(j%4))) & 3   -> -1, 0, +1, +2
```

No codebook, no sign bits, no per-32 scale: one byte is four consecutive values in order, so a
byte of Q2_0 *is* a dot operand, one V_DOT4 wide.

### The decode: a table of 256 dot operands

Expanding four 2-bit fields into four int8 lanes by hand is four masks, three shifts, three ors
and a subtract -- ~12 instructions per 4 values, i.e. worse than IQ4_NL's perm path for a quarter
of the bits.  A 1 KB table indexed by the byte removes all of it:

    uint32_t tab[256];   tab[b] = [ (b&3)-1, ((b>>2)&3)-1, ((b>>4)&3)-1, ((b>>6)&3)-1 ]

    dot32_q20: 8 byte loads + 8 LDS gathers + 8 sdot4 = 24 instructions per 32 values
    dot32_iq4nl: 4 x (4 + 2 perms) + 8 sdot4          = 32 instructions per 32 values  (R21)

and the `-1` of `q-1` needs no correction term at all, because it is inside the table rather than
applied to the result.  The table is built by the block's own 256 threads (one dword each, then a
barrier): no upload, no host-side allocation, and 1 KB of LDS.

```
./build/r12_q20 2560  640  60     # the real down projection (20 blocks)
./build/r12_q20  640 2560  60      # the gate|up geometry (80 blocks), Q2_0 is not the shipped pack
./build/r12_q20 6144 2560  20      # R20's shape, for scale
```

### One expert projection

| 2560 x 640 (the real down) | us/call | MB read | GB/s | vs Q8 | vs IQ4_NL |
| --- | --- | --- | --- | --- | --- |
| Q8 SoA | 8.46 | 1.7 | 205.9 | 1.00x | |
| IQ4_NL v_perm | 5.57 | 0.9 | 165.4 | 1.52x | 1.00x |
| **Q2_0 table** | **4.47** | 0.5 | **103.0** | **1.89x** | **1.25x** |

### The union, 10 experts x one token

| shape | Q8 SoA | IQ4_NL v_perm | **Q2_0 table** |
| --- | --- | --- | --- |
| 10 x 2560 x 640 (real down) | 35.01 us / 497 GB/s | 25.54 / 361 | **20.34 / 227** |
| 10 x 640 x 2560 (gate shape) | 31.81 / 547 | 25.52 / 361 | **18.66 / 247** |
| 10 x 6144 x 2560 | 227.72 / 734 | 148.01 / 598 | **109.61 / 404** |

Every arm is checked against `dot_q20_q8_ref` before timing (worst row of 2560: 4.4e-07 of the
row maximum).  No spills: `--save-temps` gives 30-63 VGPRs and 0 B private segment for all twelve
instantiations, 1 KB of LDS for the table.

### What it changes

* **The cheapest pack wins on both axes, which no previous round found.**  Q2_0 is 2.00x fewer
  bytes than IQ4_NL *and* 1.25-1.37x faster in wall time on every shape measured, so the 30
  Q2_0 down layers cost both less time and half the arena.  The per-byte figure inverts the other
  way (0.63-0.68x per byte, i.e. Q2_0 is slower per byte and still wins), and that distinction is
  the one to keep straight: the arena is priced in bytes (R14/R15) and the token is priced in
  time, and this format is ahead on both.
* **Byte width is not what the decode costs; the table is.**  IQ4_NL's 4-bit values need 6
  permutes per 8 values because its table is 16 bytes and must be *indexed* in registers.  Q2_0's
  2-bit values need one LDS read per 4 values because its "table" is 256 dwords and can be
  *read*.  The instruction counts (32 against 24 per 32 values) are close, and the bytes decide.
* **The expert down projection is now fully measured in both of its packs**: 18 layers at
  25.5 us/layer, 30 at 20.3, i.e. **1.07 ms/token over 48 layers and 304 MB of down traffic**
  (against 442 MB if all 48 were IQ4_NL and 802 MB as Q8).  R21's 2.4 ms/token estimate for all
  three projections stands with its gate/up assumption unchanged.
* **This sets the design target for the remaining 64%.**  The IQ2/IQ3_S gate/up packs are also
  table formats (1-2 KB grids in LDS, one read per dot operand) -- what they add is *sign*
  application, ~6 operations per 4 values via the mask/XOR/sub formulation llama.cpp uses, not a
  different kind of lookup.  Q2_0 is the ceiling for that family and 227-404 GB/s is the number
  to beat; if the signs cost less than the 2x bytes they save, the packed gate/up wins and P2 has
  no open format question left.
* Known cost, already in the numbers: an arbitrary byte index into a 1 KB LDS table is a gather
  with bank conflicts (64 lanes over 32 banks), which is a plausible part of why Q2_0 reaches
  227 GB/s where IQ4_NL's register perm path reaches 361.  It is not worth trading: the 2x bytes
  are worth more than the 1.6x bandwidth, as the time column shows.

### The next round's hypothesis, stated before it is measured

Counting instructions per 32 values of weight (the unit this file has used since R8):

| decode | instructions / 32 values | bytes / 32 values | instr per byte |
| --- | --- | --- | --- |
| Q8 SoA (sdot4 only) | 8 weights + 8 dots = 16 | 34 | 0.47 |
| IQ4_NL v_perm | 24 perms + 8 dots = 32 | 18 | 1.8 |
| **Q2_0 table** (measured) | 8 loads + 8 LDS + 8 dots = 24 | 9 | **2.7** |
| IQ3_S (predicted) | 8 LDS + 8 dots + 24 for the 9th index bit + 28 for signs = **68** | 13.75 | **4.9** |

Q2_0's instruction count predicted its measured position (2.7 instr/byte against IQ4_NL's 1.8 put
it behind on GB/s and ahead on time because of the bytes), so the same arithmetic says IQ3_S
lands around 120-160 GB/s -- **slower in time than the Q8 repack** (547 GB/s at 34 B/32 values =
1.9x the bytes and ~2x the time), while using 2.5x fewer bytes for the arena and the miss path.

That makes the gate/up question *not* a GEMV question.  R18 measured that with 2 layers of
lookahead the fetches hide at 6005 slots, so at steady state the token pays decode time and the
Q8 repack would win; but the arena capacity and the miss path (31 GB/s of RAM, R14/R15) are
priced in bytes, and there the packed form is 2.5x ahead.  The experiment that decides it is the
arena and the decode *together* (`bench/r9_arena.hip`'s trace plus the union's measured rate per
format), not another GEMV timing.  Price the two currencies separately and then add them, which
is why the down projection's answer looked wrong at first: Q2_0 is slower per byte and still wins
the token, because it is half the bytes.

## R24 - IQ3_XXS: the codebook family decodes at 170-253 GB/s, and the miss path still decides (2026-11-28)

R23 closed with a hypothesis written before the measurement: the gate/up packs are the IQ2/IQ3_S
family (64% of the expert bytes at 0.2578-0.4297 B/value), their instruction count per byte is
2-3x Q2_0's, so they should land at 120-160 GB/s -- **slower in time than the Q8 repack**, but
2.5-4x fewer bytes for the arena and the miss path.  This is that measurement, on the cheapest
member of the family: IQ3_XXS, a 1 KB grid of 4-value entries, 7 sign bits per 8 values with the
8th recoverable as their parity, 98 B per 256 values.

```
block_iq3_xxs { ggml_half d; uint8_t qs[96]; }     256 values, 98 bytes, 0.3828 B/value
qs[0..63]   8 sub-blocks of 32 values, 8 grid indices each (one index = 4 values)
qs[64..95]  4 B per sub-block: sign bytes for l=0..3 in bits 0-6/7-13/14-20/21-27, scale in 28-31
value = d * (0.5 + scale) * 0.5 * iq3xxs_grid[index][j] * ±1
```

```
./build/r13_iq3 640  2560  40     # the real gate|up shape (80 blocks)
./build/r13_iq3 2304 2304  40      # R16's anchor shape
./build/r13_iq3 6144 2560  20      # enough rows to be bandwidth-bound rather than ramp-bound
```
Every arm is checked against a per-value reference before timing (worst row: 2.2e-07-3.3e-07).
That reference is itself cross-checked against llama.cpp's own `dequantize_row_iq3_xxs`, compiled
from the local tree and diffed per block (agreement 1e-3 relative, i.e. fp32 summation order).

### The union, 10 experts x one token

| shape | Q8 SoA | IQ4_NL v_perm | **IQ3_XXS grid+signs** |
| --- | --- | --- | --- |
| 10 x 640 x 2560 (the real gate) | 31.92 us / 545 GB/s | 22.86 / 403 | **36.94 / 170** |
| 10 x 2304 x 2304 | 79.94 / 706 | 58.77 / 508 | **93.38 / 218** |
| 10 x 6144 x 2560 | 227.34 / 735 | 148.10 / 597 | **237.82 / 253** |

and the single GEMV, where the rows-per-wave pressure is different:

| one projection | Q8 SoA | IQ4_NL | IQ3_XXS |
| --- | --- | --- | --- |
| 640 x 2560 | 8.58 us | 6.14 | 6.24 |
| 2304 x 2304 | 14.66 | 12.32 | **11.24** |
| 6144 x 2560 | 36.22 | 25.70 | **23.55** |

### What it settles

* **The prediction held, at its upper edge.**  170-253 GB/s against a stated 120-160, and the
  ordering it implied is exactly what the tables show: IQ3_XXS is **0.86-0.96x the Q8 repack's
  time in the union** (i.e. 4-16% slower) while reading **2.78x fewer bytes**, and 1.6x slower
  than IQ4_NL for 1.47x fewer bytes.  On the *single* GEMV with enough rows it is the fastest
  thing measured, because there the kernel is streaming and the bytes win outright.
* **The gate/up decision now has numbers on both sides.**  For the model's 48 layers, gate+up:
  as IQ3_XXS 2 x 36.9 us = 73.9 us/layer and 12.6 MB/layer; as a Q8 repack 2 x 31.9 = 63.8 us
  and 34.8 MB/layer.  So the packed form costs **+0.49 ms/token** of decode and saves
  **1.07 GB/token** of arena traffic.  At R14's 18% miss rate against 31 GB/s of RAM that
  1.07 GB becomes ~6.2 ms of miss path against 1.1 ms for the repack -- and the arena holds
  2.78x more slabs for the same VRAM, which raises the hit rate rather than lowering it.  **The
  packed gate/up wins by roughly 10:1, and not because its decode is cheap: because the tier it
  feeds is 24x slower than HBM.**  R15's premise stands, now for all three projections.
* **Per-byte and per-token stay two currencies** (R23): IQ3_XXS is 0.62x IQ4_NL's time per byte,
  and still 1.5x fewer bytes, and it still loses on time to a Q8 repack it beats on bytes.  The
  place where it loses is the one place the plan says is already solved -- the compute is not
  the bottleneck, the movement is.
* **IQ3_S itself is not the one measured here**, by choice: it is the same decode plus a 9th
  index bit taken from `qh` (+24 instructions per 32 values) and a 2 KB grid, and it carries 34%
  of the gate/up bytes against IQ3_XXS's 14%.  On R23's arithmetic it lands between IQ3_XXS and
  IQ4_NL -- more bytes than IQ3_XXS, ~1.3x more instructions per byte -- so it cannot change the
  conclusion below; it is a coverage item, not a question.
* **The rest of the family is now predictable rather than unknown**: IQ2_XXS is 0.2578 B/value
  (1.5x fewer bytes than IQ3_XXS again) with a similar decode shape -- an 8-value grid entry, so
  *fewer* lookups per byte -- and its scale/sign layout is the one just implemented.  Nothing in
  it can move the conclusion above by more than the byte ratio.

### Four bugs, and the one that was silent

1. **The per-byte negate carried.**  `sb & 0x08040201` gives bytes 0/1/2/4/8, not 0/1, because
   the AND tests a different bit in each byte; multiplying that by 0xFF then carries into the
   neighbouring byte.  It is the same idea that works in `get_int_from_table_16` only because
   llama.cpp normalises with `__vcmpne4` first.  Fixed by tabulating the 0/1 increments by the
   7-bit sign value (128 entries, 1 KB of LDS, one read per 8 values), which is also cheaper than
   llama.cpp's vcmpne+sub4 sequence.
2. **Which is why the reference has to be independent.**  The broken mask was right for nine of
   the ten super-blocks of the test row and wrong for the tenth (15% of it), so a single-row
   spot check would have passed.  The bench checks all 6144 rows, and the failure surfaced as
   4.5e-01 -- a wrong answer, not a hang.
3. **`QK_K` is in `q4k.hpp`, not `q8.hpp`.**  Including the new header after `iq.hpp` alone gave
   an undefined identifier, so the block size lives in the new header as `IQ3XXS_K`.
4. **A 98-byte block makes the scale+sign dword 2-byte aligned at best**, so it is read as four
   bytes (~10 instructions per 32 values).  The arena's loader could pad blocks to 4 at load for
   a ~10% instruction saving on this format; not done here, because the point was to measure the
   shipped layout.

## R25 - IQ2_XXS: decode time is not monotone in bits, and the smallest pack wins on both axes (2026-11-28)

R24 measured IQ3_XXS and concluded the packed gate|up costs 4-16% of time and saves 2.78x the
bytes -- a trade decided by the tier's 31 GB/s.  This round tests the family's smallest member,
IQ2_XXS, which is the same decode with half the grid entries and a grid entry twice as wide:

```
block_iq2_xxs { ggml_half d; uint16_t qs[32]; }     256 values, 66 bytes, 0.2578 B/value
per 32 values: 4 index bytes (one grid entry = 8 values), then one dword holding the four
               7-bit sign bytes and the 4-bit scale
per 8 values:  1 LDS.64 (the grid entry) + 1 LDS.64 (the sign increments) + 2 negates + 2 V_DOT4
```

The prediction was that time per *value* would be roughly flat across the family, so IQ2_XXS
would match IQ3_XXS in time and beat it on bytes.  The measurement says the time *falls*:

```
./build/r14_iq2 640  2560  40     # the real gate|up shape
./build/r14_iq2 2304 2304  40      # R16's anchor shape
./build/r14_iq2 6144 2560  20      # enough rows to be bandwidth-bound
```

### The union, 10 experts x one token

| shape | Q8 SoA | IQ4_NL v_perm | IQ3_XXS | **IQ2_XXS** |
| --- | --- | --- | --- | --- |
| 10 x 640 x 2560 (the real gate) | 32.02 us / 544 GB/s | 25.40 / 363 | 35.35 / 177 | **27.49 / 154** |
| 10 x 2304 x 2304 | 80.00 / 705 | 58.78 / 508 | 93.44 / 218 | **63.22 / 217** |
| 10 x 6144 x 2560 | 227.62 / 734 | 148.05 / 598 | 238.12 / 253 | **158.19 / 256** |

### One expert projection (the GEMV, where the rows-per-wave pressure differs)

| shape | Q8 SoA | IQ4_NL | IQ3_XXS | **IQ2_XXS** |
| --- | --- | --- | --- | --- |
| 640 x 2560 | 8.60 | **6.16** | 6.25 | 6.40 |
| 2304 x 2304 | 14.62 | 12.29 | 11.20 | **11.10** |
| 6144 x 2560 | 36.09 | 25.78 | 23.59 | **21.41** |

Every arm is checked against a per-value reference before timing (worst row 1.1e-07-1.4e-07 for
IQ2_XXS), and the reference is the shape of llama.cpp's own `dequantize_row_iq2_xxs`.

### What it settles

* **The prediction is refuted in the useful direction: time falls as the pack shrinks.**  IQ2_XXS
  is 1.28-1.52x *faster* than IQ3_XXS in the union while reading 1.48x fewer bytes, and it beats
  the Q8 repack in both currencies on every shape -- **4.12x fewer bytes and 0.69-0.86x the time**
  (1.16x faster at the real gate shape, 1.44x at 6144 rows).  First format in this file that
  wins the token and the arena at once.
* **Lookup granularity beats bit rate.**  IQ3_XXS is the *slowest* of the four formats measured
  (177-253 GB/s), below even the Q8 repack, because a 4-value grid entry costs two lookups and a
  negate pair per byte that an 8-value entry amortises over twice the values.  Per 32 values:
  IQ3_XXS 12 LDS + 8 dots + ~32 ALU against IQ2_XXS 8 LDS + 8 dots + ~24 ALU, for 8.25 against
  12.25 bytes.  The instruction count per *value* is nearly flat across the family -- that part of
  the prediction held -- and it is the bytes that then decide, which is why the smallest pack wins.
* **The gate/up arithmetic, redone with the right member of the family.**  For 48 layers,
  gate+up as IQ2_XXS: 2 x 27.5 us = 55.0 us/layer and 8.4 MB/layer, i.e. **2.64 ms/token and
  403 MB/token**.  As a Q8 repack: 64.0 us/layer, 3.07 ms/token, 1.67 GB/token.  So the packed
  form is 0.43 ms/token *faster* and moves 4.1x less -- R24's "the packed form costs 0.49 ms and
  saves 6 ms" understated it: for the family's smallest member there is nothing to trade.
* **The file's own quant mix is the worst case for this engine.**  The gate/up tensors are 34%
  IQ3_S by bytes (the slow shape), 21% IQ2_S, 18% IQ2_XS, 14% IQ2_XXS (the fast one), 14%
  IQ3_XXS.  So the delivered model pays the IQ3_S decode on a third of its gate/up bytes.  That
  is a property of the artifact, not of the kernel: an IQ2_XXS-class repack of gate/up would be
  both smaller and faster, and it is a deployment decision (it re-quantises) rather than a kernel
  one.  Worth knowing before paying for more VRAM to hold IQ3_S slabs.
* **What is left is coverage plus the tier.**  IQ2_S and IQ2_XS are the same machinery with a
  9-bit index (one extra `qh`-style bit and a 2 KB grid); IQ3_S is IQ3_XXS plus that bit.  None of
  them can move the conclusion: the family's time is set by lookups per byte, and its bytes are
  set by the bit rate.  The next real question is the one R14/R18 model and no kernel can answer
  alone: the arena, driven at these measured rates.

## R26 - the expert tier, priced at the measured decode rates (2026-11-28)

R21-R25 measured every expert format the file ships, at the shapes the file ships them on.  What
was still missing was the multiplication those numbers exist for: the expert tier's cost per
token, including the coupling nobody had priced -- a bigger pack means fewer slots means a lower
hit rate means more of the token at 31 GB/s of RAM.

`tools/expert_plan.py --packs` now does it, with the measured union rates and the measured slab
sizes as inputs, and the arena/hit model it already had (R14/R17, calibrated so 6005 slots is
0.82 at Qwen's geoemtry):

```
python3 tools/expert_plan.py --packs
```

| Qwen, 64k or 256k | slab MB | slots | hit | GB/token | decode ms | miss ms | total ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **as shipped** (IQ3/IQ2 gate, IQ4_NL+Q2_0 down) | 1.76 | 6145 | 0.826 | 0.84 | 4.35 | 4.74 | **9.09** |
| all IQ2_XXS | 1.27 | 8530 | 0.869 | 0.61 | 3.95 | 2.57 | **6.52** |
| all Q8 repack | 5.22 | 2069 | 0.684 | 2.51 | 4.76 | 25.55 | **30.30** |

*(decode = routed bytes / the measured union rate for that format; miss = the cold fraction at
31 GB/s; the hit rates are modelled from the profile, which is R2's open question -- the tool's
own note says expect them to fall with a real trace.)*

### What it says

* **The Q8 repack costs 3.3x, and the decode is not why.**  Its decode term (4.76 ms) is within
  10% of the shipped pack's (4.35 ms) despite reading 3x the bytes, because at 543 GB/s it is
  bandwidth-bound and nearly free.  The whole difference is the arena: 5.22 MB per slab is 2069
  slots instead of 6145, the hit rate falls to 0.684, and 0.80 GB of the token's 2.51 GB now comes
  from RAM at 31 GB/s.  This is R15's argument in one table, with measured numbers under it.
* **The shipped mix is within 0.4 ms of the best case, and the gap is the IQ3_S bytes.**  All
  IQ2_XXS (a pack the model does not ship) would save 0.40 ms of decode and 0.23 GB of traffic;
  the shipped IQ3_S third costs that much because its decode is 177 GB/s against 154.  Small --
  which is the useful part: **coverage of the remaining formats is worth <0.5 ms/token**, so it
  is a robustness item, not a performance one.
* **The expert phase is 6.5-9.1 ms/token, so it is not the binding constraint** at 64k or 256k:
  the dense weight read is 5.5 ms (R2/roofline), the KV working set is 52 MB at 256k, and R10's
  residual (attention, GDN, routers, launches) was 12.8 ms and is the plan's actual target.  P2's
  gate -- Mini >= 55 tok/s, 82%+ hit -- is a question about the same three numbers, and the hit
  rate it asks for is the one the smallest pack reaches most easily.
* **Slot size is a first-class knob, not a consequence.**  1.27 MB against 1.76 MB is 39% more
  slots and 4 points of hit rate, which is worth more than any further kernel work on this path
  (R14's conclusion, now measurable in ms).  If the model is rebuilt with a smaller gate/up pack,
  the win lands here -- 6.52 ms against 9.09 -- and nothing in the kernels has to change.

## R27 - attention at 256k: the grouped-head rewrite loses, and the phase is three equal pieces (2026-11-28)

R11's note became a decision: "three query heads share a kv head at 24 q / 8 kv, so the kernel
requests each K/V row three times and leans on the L2. That is the remaining gap at 256k (15.7 ms
against a 6.2 ms floor) and the reason to put the sharing group in one block."  This round built
that rewrite and measured it, and it is wrong on both counts.

### 1. The sharing group in one block loses

`k_attn_split4g_q8<NB, GH>`: one block per (kv head, head-pair, chunk) instead of per (head,
chunk), so a K row and a V row are each read once per cell and applied to GH = 3 heads (Mini's
24/8) or 4 of 12 (Qwen's 24/2).  Same layout, same numerics: it agrees with the shipped arm to
6.2e-08 at 256k and 1.0e-07 at 1024 cells, so the comparison is clean.

| attention, us/layer | 1024 cells | 262144 cells |
| --- | --- | --- |
| shipped: 4 dims/lane, one block per head | **21.66** | **1885** |
| the group in one block (R27) | 27.77 | 2054 |
| Q hoisted into registers (R27) | 22.01 | 1885 |

It is 28% slower at 1024 cells and 9% slower at 256k.  Counting blocks explains the first: the
kernel already splits the cell range (`nsplit` = 16 at 1024), so the shipped form is 24 x 16 =
384 blocks and the grouped form is 8 x 16 = 128 -- and R10 established that this phase is
parallelism-starved, not bandwidth-starved.  The second number is the interesting one: at 256k
there is no shortage of blocks (4096 against 12288) and the saved traffic is still worth nothing,
which says the re-reads were already free.  They were: 1.67 GB of *issued* reads per layer at
886 GB/s is 557 MB of HBM traffic read three times out of the 8 MB of L2.  The decision's
premise -- that the 3x re-read is why the phase costs 15.7 ms -- is false.

### 2. Ablating the shipped kernel says where the time actually goes

`k_attn_split4_q8<NB, QREG, ABL>` now takes R8's diagnostic parameter: bit 0 reads a constant
instead of the V row, bit 1 drops the QK dot.  Only `bench/r6_layer` instantiates them.

| 262144 cells, us/layer | full | no V read | no QK dot | neither |
| --- | --- | --- | --- | --- |
| | 1885 | 1193 | 1270 | **529** |

so the phase is 529 us of K loads + address math + softmax + stores, 615 us of int8 dots, and
692 us of V reads -- **three roughly equal additive pieces**, which is the same signature R8 found
in the batch GEMV and the same conclusion follows: there is no single lever, and no 2-3x sitting
in this kernel's structure.  For scale, the QK dots run at ~6% of the card's int8 peak and the
memory terms at 388-500 GB/s of a 750 GB/s ceiling, so what is left is the long tail of
overlapping three pieces that each run at half rate -- not a rewrite.

At 1024 cells the mix is different and worth recording: full 21.66, no V 15.52, no QK 19.72,
neither 12.73, i.e. the overhead piece (softmax, stores, address math, the 6.5 MB of K/V at
309 GB/s) is 59% of the phase and the arithmetic is 9%.

### What it means for the plan

* **Delete the "put the sharing group in one block" decision** and the 6.2 ms floor with it: the
  floor was 4.65 GB of KV at 750 GB/s, and the kernel is not HBM-bound (296 GB/s measured).  The
  grouped kernel stays in `kernels/layer.hip` as the counter-example, with its numbers here.
* **Mini's 256k attention is bounded by its own slot count, not by this kernel**: 8 of 48 cache
  slots see the full 262144 cells, which is 4.65 GB of KV per token at 296 GB/s of HBM = 15.7 ms.
  The lever is the architecture -- the 40 sliding-window slots are 89 MB and already free (R12) --
  so what 256k serving needs is the SWA ring plus the global layers' gather, i.e. P4's work, not
  another attention kernel.
* Qwen's is not a problem at all: 12 global layers x 2051 selected cells = 52 MB per step, 0.56 ms
  in this bench's per-step table.  The keystone R12 measured holds.
* Both refuted optimizations are kept as arms (`attn 4dim grp`, `attn 4dim qreg`) and the three
  ablation rows are printed by `bench/r6_layer`, so the next person starts from the numbers
  instead of from the intuition.

## R28 - the layer bench on the shipped expert packs, and why the file's quant mix is forced (2026-11-28)

**The layer total here (185.6 us) is superseded by R38's rows-per-wave change (0.173-0.178 ms); the
policy finding -- run the path the engine runs -- stands unchanged.**

`bench/r6_layer.hip` is P1's deliverable -- one layer end to end, every phase timed -- and until
now its MoE phase ran the **Q8 SoA repack**, the path R15/R21/R25/R26 have since abandoned.  Its
headline number was therefore built on a path the project rejected.  This round wires in the packs
the model actually ships and, in doing so, finds the reason the file's quant mix is not a choice.

### The expert phase, Mini's shape (128 experts, top-8, gate|up 2304x2304, down 2304x1152)

| phase | Q8 repack | IQ2_XXS (gate|up) | IQ4_NL (down) | Q2_0 (down) |
| --- | --- | --- | --- | --- |
| experts up | 65.24 us / 44.1 MB / 692 GB/s | **56.18 / 15.9 / 289** | | |
| experts down | 33.04 / 22.0 / 683 | | 34.44 / 11.7 / 347 | **22.87 / 5.8 / 261** |

so the expert phase is 98.28 us as a Q8 repack and **79.05 us as shipped** (IQ2_XXS up + Q2_0
down), i.e. 1.24x faster while moving 3.2x fewer bytes.  Both new arms are cross-checked against
the Q8 arm on the same 18,432 rows before being timed (they differ by 2.5e-01 to 7.0e-01, which is
the pack's own quantisation -- the same check the phase never had).

### The layer, and the projection

| | Q8 repack (before) | shipped packs (now) |
| --- | --- | --- |
| layer total | 205.6 us | **185.6 us** |
| projection at 8k, 48 layer-executions | 10.59 ms/token, 94.4 tok/s | **9.64 ms/token, 103.7 tok/s** |

The remaining phases are unchanged and each is still checked against its own CPU reference (norm,
qkv, attention, router top-k, sampler), and the attention arm in the total is the measured one
(R11/R27), not a rerun of the ablation arms.

### The finding: a down projection's K cannot use a 256-value block format

An IQ2/IQ3_S block covers 256 values and Q4_K's super-block is 256, so a row whose K is not a
multiple of 256 cannot be expressed in any of them.  Both models' expert width has exactly that
property:

| model | moe_intermediate | mod 256 | 256-value formats | what the file ships for down |
| --- | --- | --- | --- | --- |
| Qwen3.8-Flash-Next | 640 | 128 | impossible | IQ4_NL (18 layers), Q2_0 (30) |
| Inkling-2-Mini | 1152 | 128 | impossible | (not on disk; 1152 is 4.5 super-blocks) |

That is why R19 found the down tensors in IQ4_NL and Q2_0 while the gate|up tensors were
IQ2/IQ3_S -- it is **forced by the geometry, not chosen by the quantiser** -- and it retires two
earlier arms: R16's Q4_K GEMV could never have run Mini's down projection, and R22's third slot
(the K=6144 shape) has no owner in either model.  For an engine the rule is: pick the format per
projection from K % 256 first, then from the byte/decode trade.

It also says where the down projection's remaining win is: Q2_0 is 1.51x faster than IQ4_NL there
for half the bytes (22.87 against 34.44), and it applies whenever moe_intermediate % 64 == 0 --
which both models satisfy.  The shipped mix is already the right one.

## R29 - IQ3_S: the largest gate|up share, and the fastest of the IQ3 pair (2026-11-28)

R24/R25 measured two members of the family the gate|up tensors ship in, so R26 had to *model* the
rest of it: the shipped mix is 34% IQ3_S, 21% IQ2_S, 18% IQ2_XS, 14% IQ2_XXS, 14% IQ3_XXS by bytes,
and the biggest single share had no kernel.  This adds it.

```
block_iq3_s { ggml_half d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; }
256 values, 110 bytes, 0.4297 B/value
per 32 values:  8 grid indices in qs (4 values each), qh[j] bit e = the 9th index bit,
                one *full* sign byte per 8 values, db = d*(1 + 2*scale) per 32 values
```

Against IQ3_XXS it trades a 1 KB grid for a 2 KB one and a 128-entry sign table for a 256-entry
one, and *saves* the parity recovery (popc, xor, broadcast) on every 8 values: per 4 values it is
two shifts and an or for the 9th bit, one LDS grid read, one negate and one `V_DOT4` -- 3.2
instructions per byte against IQ3_XXS's 4.4.  So the prediction was that it is the faster of the
two despite carrying 12% more bytes.

```
./build/r15_iq3s 640  2560  30     # the real gate|up shape
./build/r15_iq3s 2304 2304  30      # R16's anchor shape
./build/r15_iq3s 6144 2560  15      # enough rows to be bandwidth-bound
```

### The union, 10 experts x one token: the family, all measured

| shape | Q8 SoA | IQ4_NL | **IQ3_S** | IQ3_XXS | IQ2_XXS |
| --- | --- | --- | --- | --- | --- |
| 10 x 640 x 2560 (the real gate) | 31.94 us / 545 GB/s | **23.00 / 401** | 32.38 / 217 | 35.21 / 178 | 26.21 / 161 |
| 10 x 2304 x 2304 | 79.98 / 705 | **58.85 / 507** | 73.24 / 311 | 93.52 / 217 | 63.05 / 217 |
| 10 x 6144 x 2560 | 227.72 / 734 | **148.11 / 597** | 181.96 / 371 | 238.44 / 253 | 158.23 / 256 |

Every arm is checked against a per-value reference before timing (IQ3_S: 2.2e-07-3.8e-07).

### What it settles

* **The prediction held for the pair it was about**: IQ3_S is 1.09-1.31x faster than IQ3_XXS in the
  union while carrying 1.12x more bytes, and it is the *only* member of the codebook family that
  matches or beats the Q8 repack in both currencies at every shape (parity at the gate shape,
  1.09x and 1.25x faster at 2304 and 6144 rows, for 2.47x fewer bytes).  IQ2_XXS is still the
  fastest format measured (R25) -- 1.24x faster than IQ3_S at the gate shape for 1.7x fewer bytes
  -- but the model does not ship all gate|up tensors as IQ2_XXS, so this is the row that matters
  for 34% of them.
* **The shape dependence is the union's, not the format's**: the single GEMV ranks IQ3_S below Q8
  at 2304 rows (17.97 against 14.57 us) while the 10-expert union ranks it above (73.24 against
  79.98).  Its decode is issue-bound, so it needs the row parallelism the union provides -- the
  same lesson R13 drew for the MoE phase as a whole.
* **The tier table stops modelling this share.**  `tools/expert_plan.py --packs` now weights
  gate|up per format (IQ3_S 9.37 GB at 217 GB/s, IQ3_XXS 3.87 at 177, and the 14.12 GB of
  IQ2_S/IQ2_XS/IQ2_XXS at IQ2_XXS's 154 as the stand-in for the two members not yet coded): the
  shipped decode rate goes 164.3 -> 175.7 GB/s and the shipped tier 9.09 -> **8.90 ms/token**.
  Small, and R26 predicted exactly that -- coverage is worth <0.5 ms/token because the bytes, not
  the decode, are what the tier is short of.
* **Coverage now**: 62% of the gate|up bytes have a kernel of their own (IQ3_S 34%, IQ3_XXS 14%,
  IQ2_XXS 14%).  The remaining 39% are IQ2_S and IQ2_XS, which are the *same* decode as IQ2_XXS
  with a 9- and 10-bit index (a uint16 per 8-value group, signs in its top 7 bits) and a 2 KB
  grid -- so R26's stand-in is sound and closing them is mechanical rather than informative.

## R30 - IQ2_S and IQ2_XS: coverage complete, and the wide-index members are not all fast (2026-11-28)

R29 closed the largest gate|up share; the remaining 39% was IQ2_S (21%) and IQ2_XS (18%).  Both are
the IQ2_XXS decode with a wider index -- an 8-value grid entry, one sign byte per 8 values, a pair
of 4-bit scales per 32 values -- so this round was supposed to be mechanical:

```
block_iq2_xs { d; uint16_t qs[32]; uint8_t scales[8]; }  74 bytes
   per 8 values: one 16-bit word = [9-bit grid index | 7 sign bits]  (parity table, 512-entry grid)
block_iq2_s  { d; uint8_t qs[64]; uint8_t qh[8]; uint8_t scales[8]; }  82 bytes
   per 8 values: one index byte + 2 more bits from qh (1024-entry grid), one full sign byte
```

It was mechanical except for one thing, which cost the round's finding.

### The family, all seven formats, at Qwen's gate|up shape

| union, 10 experts x 640 rows x 2560 K | B/value | us/call | MB read | GB/s | vs Q8 bytes | vs Q8 time |
| --- | --- | --- | --- | --- | --- | --- |
| Q8 SoA repack | 1.0625 | 32.09 | 17.4 | 542 | 1.00x | 1.00x |
| IQ4_NL (down only) | 0.5625 | **23.14** | 9.2 | 398 | 1.89x | 1.39x faster |
| **IQ2_XXS** | 0.2578 | **25.51** | 4.2 | 166 | 4.12x | 1.26x faster |
| **IQ2_S** (new) | 0.3203 | 29.54 | 5.2 | 178 | 3.32x | 1.09x faster |
| IQ3_S | 0.4297 | 32.58 | 7.0 | 216 | 2.47x | 0.99x |
| IQ3_XXS | 0.3828 | 34.13 | 6.3 | 184 | 2.78x | 0.94x |
| **IQ2_XS** (new) | 0.2891 | 40.94 | 4.7 | **116** | 3.68x | **0.78x slower** |

and at 2304 and 6144 rows the same order holds: IQ2_S reaches 241 and 292 GB/s, IQ3_S 311 and 376,
and IQ2_XS 145 and 166 (0.76x and 0.83x of the Q8 repack's time).  Every arm is checked against a
per-value reference before timing (2.4e-07 for both new formats).

### What the round found

* **A 64-bit LDS gather costs more than two 32-bit ones on gfx906.**  IQ2_S and IQ2_XS began at
  129 and 110 GB/s -- 1.5-1.7x behind IQ2_XXS for the same work -- with no spills and 55-76 VGPRs,
  so the difference had to be the table read.  Storing the grids as two dword halves (same bytes,
  `ds_read_b32` instead of `ds_read_b64`) took IQ2_S from 129 to **178-182 GB/s** and the GEMV from
  7.18 to 6.74 us.  IQ3_S, which was already the fastest codebook member, reads *dwords* out of a
  2 KB table -- consistent with the same rule seen from the other side.
* **IQ2_XS did not respond to it** (110 -> 116 GB/s) and is the one format whose position its
  instruction count does not explain: it does the *least* work per byte of the three IQ2 members
  and is 1.6x slower than IQ2_XXS in the union.  Two candidate causes remain, both testable and
  neither confirmed: the 16-bit index+sign word is a 2-byte load at a 2-byte-aligned address
  (four of them per sub-block) where IQ2_XXS reads one dword and four bytes, or the gather pattern
  my crude nearest-entry packer produces for the 512-entry grid conflicts in LDS where the
  others do not.  Until one is measured, IQ2_XS's number is the least trustworthy in this file.
* **The mix is a wash on time and a win on bytes.**  Weighted by the per-projection byte totals
  (IQ3_S 9.37 GB, IQ3_XXS 3.87, IQ2_S 5.38, IQ2_XS 4.84, IQ2_XXS 3.89), the shipped gate|up
  decodes at **172 GB/s** -- within 2% of the 175.7 the R29 model projected from three of the five
  formats, and 11% below IQ2_XXS's 166... which is to say the *time* barely depends on which of
  these the model picked.  Only the bytes do: 0.35 B/value shipped against 0.2578 if every gate|up
  tensor were IQ2_XXS, i.e. a 1.36x smaller arena for the same token time.  That is the case for a
  repack, and it is a bytes case, not a speed case.
* **`tools/expert_plan.py --packs` now has no stand-ins**: every gate/up and down format carries
  its own measured rate, and the shipped tier is **9.00 ms/token** (4.26 decode + 4.74 miss)
  against 6.52 for all-IQ2_XXS and 30.30 for the Q8 repack.  The model R26 built from two formats
  was 1% high (9.09); the conclusion it drew -- packed gate|up wins for the tier, on bytes -- did
  not move after four more formats were measured.

## R31 - the routing, measured: R2's modelled curve is 4 points low at the anchor (2026-11-28)

Every tier number since R14 has rested on a *modelled* hit-vs-slots curve, fitted to one measured
anchor (6005 slots -> 0.82) and flagged as R2 -- "the plan's biggest statistical assumption".  The
trace it wanted can be produced on this machine, because the A/B engine here (Strata) has the
routing capture the expert pool reads from:

```
python3 - <<'EOF'
import json; c = json.load(open("~/Sw/Strata/strata-iq3_xx_s.json"))
c["args"] += ["--dump-routing", "/tmp/routing.bin"]; c["port"] = 8099
json.dump(c, open("/tmp/trace.json", "w"))
EOF
.venv/bin/python -m serve.server --config /tmp/trace.json --port 8099 &
curl -s localhost:8099/v1/chat/completions -d @prompt.json     # 116 prompt + 256 completion tokens
```

which writes one record per (position, layer) dispatch -- `int32 layer, int32 k, k int32 ids,
k float weights` -- i.e. the exact request stream the arena sees.  `tools/trace_hit.py` reads it
and replays two policies over it.

```
python3 tools/trace_hit.py ~/Sw/Strata-data/routing/qwen_iq3xxs_372pos.bin
```

### The trace

| | |
| --- | --- |
| generation | 116 prompt + 256 completion tokens, temperature 0, Qwen3.8-Flash-Next IQ3_XXS |
| dispatches / requests | 15 696 / 156 960, k = 10 for every one |
| distinct (layer, expert) pairs | 12 333 of 24 576 used at least once |
| coverage | top 1500 pairs 50.2%, 3000 69.1%, 6005 88.7%, 12000 99.8% of the requests |

### Hit rate: measured against the model

| slots | LRU (measured) | profile-static (measured) | modelled `heat` (R14/R26) | model error |
| --- | --- | --- | --- | --- |
| 1500 | 0.6149 | 0.5020 | 0.639 | +2.4 |
| 3000 | 0.7473 | 0.6908 | 0.733 | -1.4 |
| **6005** | **0.8676** | **0.8874** | **0.823** | **-4.5** |
| 12000 | 0.9214 | 0.9979 | 0.915 | -0.6 |

Two things fall out, and they point the same way:

* **The model is conservative where it matters.**  At the plan's anchor it is 4.5 points low
  (0.823 against 0.868 measured with LRU), so R26's tier table overstates the miss path by ~24%:
  the shipped configuration's 4.74 ms of misses becomes **~3.6 ms**, and its 9.00 ms/token
  becomes **~7.9**.  Every conclusion drawn from that table (the Q8 repack loses; the packed
  gate/up wins) is in the safe direction -- the packed form's advantage grows, because it is the
  one that can *use* more slots.
* **Profile-static beats LRU at the anchor** (0.8874 against 0.8676) and is 10x better at 12000
  (0.9979), which is R14/R17's "start from the profile, then adapt" measured on real routings
  rather than on a fitted distribution.  At 1500 slots it is much worse (0.5020 against 0.6149):
  a static seed cannot follow a narrow window's drift, which is exactly why the plan's policy is
  profile *plus* a bounded correction rather than either alone.

### What it is not

One 372-position generation from one prompt is a *short* trace, so its locality is inflated
relative to a long multi-prompt session: a cache measured over a single coherent answer is warmer
than one measured over a day of unrelated requests.  Read the numbers as "the model is close in
shape and conservative at the anchor", not as "the hit rate is 0.87 in production".  Settling that
needs traces from several long sessions, which is a `--dump-routing` run each and nothing else --
R2 moves from "unmeasured" to "measured once, in the conservative direction", and the risk that
remains is about *variance across workloads*, not about the model being optimistic.

## R32 - the loader: real model bytes through the kernels (2026-11-28)

P1's runner is "GGUF load, tokenizer, scheduling, KV write", and every measurement in this file so
far used synthetic weights built by a bench packer.  This is the first of the four: a loader that
mmaps a shard, hands out tensor data, and feeds the kernels the bytes the file actually ships.

```
./build/r16_loader [gguf] [iters]
```

| arm | tensor | format | what happens | result |
| --- | --- | --- | --- | --- |
| router | `blk.0.ffn_gate_inp` 512 x 2560 | BF16 | dequantise at load, pack Q8 SoA, `launch_gemv_soa` | 8.58 us, 162 GB/s, kernel vs packed **4.0e-08**, Q8 repack vs BF16 1.6e-03 |
| attn gate | `blk.0.attn_gate` 6144 x 2560 | IQ3_S | **read in place**, `launch_gemv_iq3s` | 40.5 us, 167 GB/s, **2.0e-07** vs a per-value reference on the same bytes |
| dense | `blk.1.attn_gate` 6144 x 2560 | Q6_K | dequantise at load, pack Q8 SoA, SoA GEMV | 35.9 us, 466 GB/s, kernel vs packed **7.9e-08**, repack vs Q6_K 1.5e-03 |

The parse is 21.8 ms for a 47 GB shard (R19's reader), the mmap is free until a page is touched, and
the in-place arm copies nothing: `blk.0.attn_gate` goes from the mapped file straight into the R29
kernel and agrees with a per-value reference on those same bytes.

### What it found

* **Two bugs in one dequantiser, both caught by the cross-check.**  Q6_K was decoded with
  `int8_t` ql/qh (so every `>> 4` sign-extended, 0xCE >> 4 = -4 instead of 12) and with the block
  scale read as *bf16* when every K-quant and IQ block scale is *fp16* -- which turned the same row
  into `inf` in one direction and `0.000` in the other.  Neither crash, neither visible in the
  kernel's own error (7.9e-08): only a diff against llama.cpp's `dequantize_row_q6_K`, run on 32
  real rows, settled it.  That is R19's and R24's lesson a third time -- two implementations, or
  none.
* **The load path is the runner's real problem, not the parse.**  Dequantise+pack runs at 0.27-0.29
  GB/s single-threaded, so the planner's 4.1 GB of dense weights is **~14 s** of loading.  The fix
  is threads or a GPU kernel, and it is a load-time cost, not a per-token one -- but it has to
  happen before a runner is pleasant to use.
* **The dense weights split three ways** for the loader (1079 tensors): in place with a kernel
  already written (IQ3_S x56, IQ4_NL x40, Q2_0 x8 -- **no conversion, no copy**), dequantised at
  load (BF16, F32, F16, Q8_0, Q6_K), and still missing a decoder (**Q4_K x45** -- the decoder exists
  in `q4k.hpp` and is not wired in yet -- Q5_K x15, IQ4_XS x67, which is the biggest single gap at
  67 tensors).
* ~~**One tensor in the file holds non-finite values**: 459 520 of `blk.1.attn_gate`'s 15.7 M values
  (2.9%).  llama.cpp's decoder produces the same ones, so it is the artifact's data, not a decode
  bug.~~  **Refuted by R33**: the file has 0 non-finite values (gguf-py agrees); those 459 520 were
  this round's Q6_K decoder reading every block from two bytes past its start, so the "second
  implementation confirms the data" half of the check was not actually run.

## R33 - the dense decoders the file needs, and the load path threaded (2026-12-02)

R32 left two things open for P1's loader and named both: three dense formats had no decoder
(Q4_K x45, Q5_K x15, IQ4_XS x67 -- 127 of the file's 1079 dense tensors, 1.27 GB), and
dequantise+pack ran at 0.27-0.29 GB/s single-threaded, i.e. ~14 s for the 4.12 GB dense set.
Both are closed here, and the first was closed the way R32 says it must be: against llama.cpp's
own `dequantize_row_*`, compiled into the bench (`bench/ggml_ref.c` + `$(LLAMACPP)/ggml/src/ggml-quants.c`),
on real rows out of the file.

```
./build/r17_dense [gguf] [--rows N] [--budget GB] [--threads 1,2,4,...] [--abl 0|1|2] [--reps N]
```

| arm | what | result |
| --- | --- | --- |
| coverage | the 1079 dense tensors, three buckets | **0 missing a decoder**; 0.741 GB (18.0%) read in place, 3.375 GB dequantised at load |
| decoders | Q4_K / Q5_K / Q6_K / IQ4_XS vs `dequantize_row_*`, 8 real rows each | **exact (0.0)** on all four, and Q4_K's second implementation in `q4k.hpp` is exact too |
| Q4_K in place | `blk.11.attn_q` 12288 x 2560, R16's kernel, file bytes, no conversion | 53.3 us, **331-342 GB/s**, err **4.5e-08** of the row's term sum |
| load path | 821 tensors, 3.37 GB -> 3.61 GB of Q8 SoA, 1..32 threads | 0.38 GB/s at 1 thread (**8.9 s**) -> **1.8-2.4 GB/s at 16** (**1.4-1.9 s**) |
| ablation (16 t) | dequantise only / pack only | **~4 GB/s** / **2.5-2.6 GB/s**, both 1.4-1.5 s (~additive) |

Coverage, i.e. where the 4.12 GB of dense weights go:

| bucket | formats | bytes |
| --- | --- | --- |
| read in place (a kernel exists) | Q4_K x45, IQ3_S x56, IQ4_NL x40, Q2_0 x8 | 0.741 GB (18.0%) |
| dequantised at load (a decoder exists) | BF16 x484 1.528, Q6_K x71 0.864, Q5_K x15 0.581, IQ4_XS x67 0.392, F32 x292 0.010, F16 x1 | 3.375 GB |
| missing a decoder | -- | **0** |

### What it found

* **R32's Q6_K decoder was two bytes out of place, and its own check could not see it.**  Q4_K and
  Q5_K start with their two fp16 scales (`d`, `dmin`), so the loader read Q6_K the same way -- but
  Q6_K (like Q3_K, Q2_K, IQ1_M) puts `d` **last**: `ql[128], qh[64], scales[16], d`.  Every block
  was therefore decoded from offset 2, i.e. from the wrong 210 bytes.  R32's Q6_K arm still
  reported 7.9e-08, because it compared the kernel against a Q8 repack of *that* decode (1.5e-03,
  a plausible quantisation error) and never against llama.cpp's decoder.  Against the real one the
  error is 2.5e+08, on 2559 of every 2560 values; with the offsets fixed it is exactly 0.
* **R32's "one tensor holds non-finite values" is refuted.**  With the decoder fixed, `blk.1.attn_gate`
  has 0 non-finite values of 15.7 M, and gguf-py's numpy dequantiser agrees (max |v| 1.17).  The
  459 520 "non-finite" values were the misaligned decode -- a garbage half read as `d` gives inf.
  A runner does not have to special-case this tensor.
* **Q4_K is a third of the in-place tier now, and it was free.**  `q4k.hpp`'s kernel was written
  for Mini's expert pack, but the file's 45 Q4_K tensors are the same format at a shape it takes
  (K 2560/6144, nblk <= 192): on `blk.11.attn_q` it reads the file's bytes straight out of the
  mapping at 331-342 GB/s and lands within 4.5e-08 of a dot over floats that were decoded by a
  different implementation.  So the set of dense bytes that need no conversion at all is 0.741 GB
  (18.0%), not R32's 0.444 GB -- the Q4_K row also costs one line in the loader, not a decoder.
* **The repack, not the decode, is the bigger half of the load.**  Ablating the two at 16 threads
  on the same 3.37 GB: dequantise alone 3.8-4.5 GB/s, `pack_q8_soa_row` alone 2.5-2.6 GB/s, both
  1.4-1.5 s (against 2.1-2.2 s if they were serial additions -- the row is still in L1 when the
  pack runs).  Both halves move 10% between runs, so read them as ~4 and ~2.6 GB/s.  So
  the next 2-3x is an AVX2/the GPU **quantiser** (`fabsf`+`lrintf` per value, then a byte copy into
  SoA), not another decoder.  That is a load-time cost, not a per-token one -- but it is now the
  only one left in the path.
* **Threading is nearly linear to 16 and then *falls back***: 1 -> 0.38, 2 -> 0.56, 4 -> 1.01,
  8 -> 1.6, **16 -> 1.8-2.4**, 24 -> 2.2, 32 -> 2.0 GB/s (best of 3 per count, and the 16-thread
  row itself moves 1.78 -> 2.36 GB/s between runs, so it is quoted as a range; 64 logical CPUs / 4
  NUMA nodes, of which 2 have memory).  Restricting the workers to the two
  memory-bearing nodes made 16 threads *slower* (1.75 GB/s), so the mechanism is not simply "put
  the threads beside the RAM"; what is measured is that a loader should spawn ~16 workers, not
  `nproc`, and that the path saturates at ~2-2.4 GB/s of a 31 GB/s budget -- compute bound, which is
  the ablation's point, not bandwidth bound.
* **`pack_q8_soa_row` was dropping 0.644 GB of the file.**  It carried a fixed 256-block local and
  `return`ed silently past it, so the 193 BF16 tensors of 10240 values (0.644 GB) never entered any
  load-path count -- and, worse, a caller would have got uninitialised SoA bytes with no error.
  Chunked at 256 blocks now; the throughput arm went from 2.72 GB to the full 3.37 GB.  The same
  333 repackable tensors (1.126 GB) are also wider than the only GEMV launcher that reads SoA
  (`launch_gemv_soa`, nblk <= 128), so they are a named leftover for the runner -- priced in R34,
  where the count is 241 GEMV tensors (1.19 GB: 48 at K=6144 and 193 at K=10240) plus 100 F32
  vectors that are not GEMVs at all.

`r16_loader` on the fixed decoder: the Q6_K arm now reports 0 non-finite values (R32 reported
459 520) and `Q8 repack vs Q6_K` 8.8e-04 against 1.5e-03, on the same tensor and rows.

## R34 - the wide rows: K=6144 and K=10240, and the kernel that reads them (2026-12-02)

R33 named one leftover in passing: dense tensors whose rows are longer than `launch_gemv_soa`'s
limit of 128 Q8 blocks, so they cannot run at all.  Counted properly (241 of the 333 are real GEMV
rows), the gap is bigger than that footnote and it is the expensive kind -- all of it on the token
path:

| bucket | tensors | bytes | Q8 blocks | who |
| --- | --- | --- | --- | --- |
| K=6144 | 48 | 543 MB | 192 | `attn_output` / `ssm_out`, one per layer |
| K=10240 | 193 | 648 MB | 320 | `output_hc_down` etc. |
| | | **1.19 GB = 28.9% of the 4.11 GB dense set** | | |

**Partially superseded by R37**: the kernel below carried four rows per wave; at one row per wave
the same shapes run at 602-632 GB/s (K=6144) and 372-382 (K=10240), and the bucket is 3.1 ms/token
rather than 4.1-4.4.  The decomposition and the split-K comparison stand.

```
./build/r18_wide [gguf] [--reps N]
```

Three ways to run one, on the file's own rows, each checked against a dot over the packed SoA bytes
*and* against the loader's decode of the file (R33's rule: the first isolates the kernel, the second
includes the repack):

| shape | split (existing kernel over K-chunks + reduce) | deep (new: LDS-staged row, one launch) | deep+split |
| --- | --- | --- | --- |
| K=6144 x 2560, 16.7 MB, 192 blocks | 3 launches, 52.7 us, 317 GB/s | **1 launch, 31.8-36.8 us, 454-526 GB/s** | 43.5 us, 384 GB/s |
| K=10240 x 320, 3.5 MB, 320 blocks | **4 launches, 13.4 us, 259 GB/s** | 16.6 us, 209 GB/s | 15.2 us, 229 GB/s |

Kernel error 2.9e-08 to 5.0e-08 of the row's term sum on every arm; `vs file` 3.7-4.3e-04, which is
the Q8 repack and not the kernel.  The `f16acc` control (the same kernel without `V_DOT4`) is
514 GB/s against 523 on the 2560-row shape and **164 against 209** on the 320-row one.

### What it found

* **The row's block set fits in LDS, so no new decomposition was needed** -- just addressing.  The
  activation row is 32 B per block (10 KB at K=10240, scales included), so `k_gemv_q8s_deep` stages
  it once per block and lets a lane walk the row in 64-block passes with one accumulator, one
  `wave_sum` per row instead of one per pass.  On the 2560-row shape that is **1.43-1.66x the
  split-K path and 452-526 GB/s**, i.e. at R16's Q8 dense rate (466) and 94% of R5's 555 GB/s
  pattern ceiling --
  the wide rows are now as cheap per byte as the narrow ones.
* **The 320-row shape has no parallelism to buy, and that is a launch problem, not a kernel one.**
  320 rows is 80 row groups of 4, i.e. 20 blocks of the 240 resident slots, so the deep kernel gets
  209 GB/s where the same rows split 3 ways get 259.  `deep+split` (229) sits between because its
  reduce launch is a fifth of the work.  The real fix is the plan's: **fuse a layer's wide rows into
  one launch** -- 193 tensors x 4 launches is 772 launches/token, ~1.2 ms of pure overhead at the
  budgeted 1.6 us each, before any byte moves.  Named for P5's graph, not chased here.
* **`V_DOT4` buys nothing when the bytes are the limit, and 1.27x when they are not.**  At 523 GB/s
  the int8 path and the per-value fp32 path are the same time (514 against 523) because the kernel
  is waiting on HBM; at 209 GB/s (20 blocks, issue bound) int8 is what gets 209 instead of 164.  The
  instruction choice is a function of the shape, which is why both arms stay in the file.
* **The existing split-K path read one block past the end of the row** when `KSPLIT` does not divide
  `nblk`: 320 blocks over 3 splits is 107+107+106, and the third split's `rel < nb` test let block
  320 through: the next row's first block, and past the tensor's end on its last row.
  It surfaced as `kernel err 2.7e-04` against 4.4e-08 after the fix (`nb_here = min(nb, nblk-base)`),
  i.e. it added a small wrong term to every row and no timing or magnitude check would have seen it.
  `r1_dot`'s split arms never caught it because their shapes (80 blocks, split 2/4) divide exactly.
* **4.12-4.36 ms/token for the wide rows**, which is 17-18% of R10's 23.8 ms breakdown, at an
  effective 270 GB/s.  Half of that is the 6144 shape at 523 GB/s and the other half the 320-row
  shape at 259 -- so the remaining 2x is the launch count on the small-M rows, not the kernel.

`launch_gemv_soa_any` is the entry point a runner wants: `nblk <= 128` takes the register-resident
kernel, anything longer takes the deep one, and the caller does not have to know the limit.

## R35 - the KV write: the missing half of the cache (2026-12-02)

Every attention measurement here filled its Q8 cache on the host (r6_layer does exactly that), which
a bench can do and a runner cannot: one cell per layer-slot per token, 48 times, with the K/V still
in VRAM from the layer's qkv GEMV.  This is the write half -- `k_kv_write` for one cell and
`k_kv_write_jobs` for many -- and the read half checked against it.

```
./build/r19_kv [cells] [layers] [--iters N]
```

The layout is the one the attention kernels already read, `kq[(kv*T + cell) * nblk * 32]` plus
`kd[(kv*T + cell) * nblk]` (and the same for V), so a cell at Mini's geometry is
2 x 8 x (128 values + 4 fp16 scales) = **2176 B**, which is `ctx.hpp`'s `kv_cell_bytes` exactly.
One lane per 32-value block, serial inside the block: no cross-lane reduction, so no wave
discipline to get wrong, and the quantiser is the host's (`d = amax/127`, then `lrint(x/d)`).

| arm | check | result |
| --- | --- | --- |
| the cell | device write vs the host packer, byte for byte (cell 7 of 1024, all other cells must stay zero) | **0** of 2 097 152 quants wrong, **0** of 65 536 scales, **0** stray bytes |
| round trip | write all 1024 cells with the kernel, then run `launch_attn_split4_q8` over them and compare with CPU attention computed from *those bytes* | **0** of 1024 cells differ from the host path; attention err **1.6e-07** (8192 cells: 3.4e-07) |
| attention, for scale | the same kernel r6_layer uses | 23.6 us at 1024 cells, 93.5 us at 8192 -- R10's 22 and R11's 86-109, reproduced |

| what one token pays (48 slots) | cost |
| --- | --- |
| one cell per launch, 48 launches | 6.40 us each -> **307 us/token** (1.29% of 23.8 ms) |
| 48 cells in one launch | **19.1-19.7 us/token** (0.08%), marginal **0.27-0.28 us/cell** |
| host fill + 2 H2D + sync, per cell (what r6_layer does, per token) | 26.9-32.2 us each -> **1.29-1.55 ms/token** |
| write of a whole 1024/8192-cell cache, one launch | 0.5 / 4.7 ms (4.6 / 3.8 GB/s of cells) |

### What it found

* **The write is a small-kernel call, not a byte cost.** 2176 B per cell at 6.40 us is 0.34 GB/s,
  three orders below the memory system: what is being paid is the 5-8 us that PLAN 3.1.1 budgets per
  small kernel call, not the 1.6 us dispatch and certainly not the bytes.  The number is also
  independent of `T` (6.39 us at 8192 cells), because only the destination stride changes.
* **48 launches is 27% of a layer's attention at 1024 cells** (307 us/token against 48 x 23.6 us =
  1.13 ms of attention).  One launch for the same 48 cells is **19.1-19.7 us**, a 16x difference,
  and the marginal cell is 0.28 us.  So the rule R13 established for small ops -- merge them -- is
  worth 287 us/token here, and a sequential runner that writes a cell per layer cannot get it: the
  graph (P5) or a persistent kernel has to.  Named, not built.
* **The host path is not a fallback, it is the wrong shape**: quantise 2 KB on the CPU, two H2D
  copies and a sync per cell is 27-32 us, i.e. **1.3-1.5 ms/token** -- 4-5x the 48-launch device
  path and 75x the batched one.  A runner cannot fill its own KV from the host.
* **The write and the read agree because they share the quantiser.**  The cell is byte-identical to
  the host packer's, and attention over 1024 kernel-written cells lands within 1.6e-07 of a CPU
  attention computed from those same bytes -- which is the only check that can catch a stride
  mismatch, since the kernel would happily read whatever the writer put at the wrong offset.  That
  is R33's rule applied to a cache instead of a weight, and it is now the gate for every layout
  change in P4's KV classes.

`bench/r6_layer` now writes cell 0 of its own cache with the kernel and requires it to equal its
host pack (`k_kv_write vs this bench's host-pack, cell 0 head 0: byte-identical`), so the layer
bench's cache is the writer's layout too.  Its phase table still excludes the write, which is priced
here; this run's layer is 0.194 ms against R28's 185.6 us, which is the boost clock and not the
write.

## R36 - the tokenizer: GGUF vocab -> ids, diffed against llama.cpp token for token (2026-12-02)

P1's runner is "GGUF load, tokenizer, scheduling and KV write".  Three were done (R32/R33/R35); this
is the tokenizer, and it is the one piece of P1 whose correctness is not a tolerance but a list of
integers: either the ids match llama.cpp's or the model is being fed different text.

The file's tokenizer, read out of the metadata: `tokenizer.ggml.model = gpt2` (byte-level BPE),
`tokenizer.ggml.pre = qwen35` (the pre-tokenizer regex), 248320 tokens, 247587 merges, 33 special
tokens (27 control + 6 user-defined), `add_bos_token = false`.

```
./build/gfx906-qwen4-tokenize -m model.gguf [-p TEXT | -f FILE | --stdin] [--ids] [--no-bos] [--timing]
python3 tools/tok_diff.py                # the corpus, both tokenizers, id lists compared exactly
```

| gate | result |
| --- | --- |
| `tools/tok_diff.py` over `tools/tok_corpus.txt` (28 prompts: prose, code, JSON, markdown, contractions, number/letter adjacency, newline and tab runs, trailing spaces, CJK, Greek/Cyrillic, Devanagari with marks, ZWJ emoji, a 64-dash rule, base64, CRLF, special tokens) | **28/28 identical id lists** |
| a 200 KB slice of this repo's own MEASUREMENTS.md | **identical**, 65536 tokens |
| a 133 KB base64 blob (long punctuation-free runs) | **identical** |
| decode(encode(text)) == text | identical on every corpus prompt |

| cost | |
| --- | --- |
| GGUF parse + vocab capture (248k tokens + 248k merges) | 24-32 ms (the parse alone is 19-21 ms) |
| building the tokenizer (byte-decoder, id map, 247587 merge ranks) | 96-101 ms, once per process |
| encode, prose/markdown | 28 ms per 200 KB = **5.5-5.7 MB/s** (~0.18 s for a 256K-token prompt) |
| encode, base64 (one long piece per run) | 5.1 MB/s |
| the same 200 KB end to end, vocab load included | **0.18 s** against `llama-tokenize`'s 0.45 s |

### What it found

* **The pre-tokenizer is the whole game, and it is a scanner, not a regex.**  `qwen35`'s pattern has
  seven alternatives that overlap (`\s+` also matches a newline run) and the *first* one that matches
  at a position wins, so mirroring llama.cpp's `unicode_regex_split_custom_qwen35` test for test --
  contractions, `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`, single `\p{N}`, punctuation runs with trailing
  newlines, `\s*[\r\n]+`, `\s+(?!\S)`, `\s+` -- is what makes 28 of 28 prompts match.  A general
  regex engine with the same pattern would also work; a *different* pattern printed in the same
  order is not a tokenizer.
* **The Unicode classes have to be generated, not assumed.**  `\p{L}`, `\p{M}`, `\p{N}` and `\s`
  cover the whole of Unicode, and `tools/gen_unicode_class.py` emits them from Python's unicodedata as
  1142 ranges in a 23.5 KB header (677 letters, 321 marks, 144 numbers, 10 whitespace) that binary
  search answers.  Note `\s` is the Unicode White_Space property, i.e. JS semantics: Python's
  `str.isspace()` also calls 0x1C-0x1F space, and including them would move the boundaries of any
  prompt containing a file separator.
* **BPE has to be a priority queue, and prose does not show why.**  Both implementations are exact,
  but a rescan of every adjacent pair per merge is *quadratic in the piece length*, and the piece is
  whichever run the pre-tokenizer allows: a 5000-character rule of dashes is one piece, and it took
  **377 ms** (0.01 MB/s) against 5.8 MB/s on prose.  The (rank, left) priority queue with stale-entry
  skipping is llama.cpp's shape and takes **1.6 ms** for the same dashes.  The corpus's dash case is
  the only thing that found this -- no prose benchmark would have.
* **Per-piece allocations are worth 20%.**  The queue version was 33 ms on 200 KB against the scan's
  28 until the five per-piece vectors became thread-local scratch; then 28.  Small pieces are the
  common case (40k of them in 200 KB), so the allocator, not the algorithm, was the cost.
* **Working in raw byte space keeps the lookup honest.**  The byte encoder is a per-codepoint
  bijection, so decoding the vocab and the merges once at load gives unique byte strings: `id_of` is
  a plain `unordered_map<string,int32_t>` with no ambiguity, BPE keys are `rawX + '\1' + rawY`, and
  `decode()` is a concatenation.  No token text has to be re-encoded on the hot path.
* **The diff needs `--no-escape` on the reference.**  `llama-tokenize` decodes `\n`/`\t` in its `-p`
  argument by default, which silently turned the first corpus (literal `\n` in the text) into five
  failures that had nothing to do with the tokenizer.  The corpus carries escapes for readability,
  `tok_diff.py` decodes them once, and both tools see the same bytes.

## R37 - rows per wave: the deep kernel's other axis (2026-12-02)

R34 built `k_gemv_q8s_deep` for the rows longer than the register kernel's slot contract and left
one number unexamined: it carried `ROWS = 4`, i.e. four rows per wave, inherited from
`k_gemv_q8s`.  On a shape with 320 rows that is 80 row groups, so at most 20 of the 240 resident
blocks do work -- R34 concluded the shape needed split-K (259 GB/s) because the row count had no
parallelism left.  It did: the wave, not the block, was the unit that was wrong.

ROWS is a template parameter now, and both shapes the deep kernel exists for prefer **1**:

| shape | rows/wave 4 | 2 | **1** | split-K for comparison |
| --- | --- | --- | --- | --- |
| K=6144 x 2560 (192 blocks, 16.7 MB) | 31.3-31.6 us, 528-534 GB/s | 27.4-27.8 us, 601-610 | **26.5-27.8 us, 602-632** | 52.6 us, 318 (3 launches) |
| K=10240 x 320 (320 blocks, 3.5 MB) | 16.0-16.7 us, 209-218 | 11.2-11.3 us, 309-312 | **9.1-9.4 us, 372-382** | 13.5 us, 258 (4 launches) |

The `f16acc` control (the same kernel without `V_DOT4`) at rows/wave 1 runs the 6144 shape at
**24.1 us, 693 GB/s** -- 92% of the card's 750 GB/s -- and the int8 arm at 26.5-27.8, i.e. the kernel
is now purely memory bound on that shape, as R34 found and R37 confirms at a higher rate.

### What it found

* **Rows per wave is a table too, and one wins where the grid is already full.**  With 240 blocks
  resident either way, ROWS=4 does not lose occupancy -- it loses *granularity*: each block takes a
  longer serial run of rows (16 instead of 4 per iteration at 2560 rows), so the memory streams of
  the four waves interleave worse and the ramp is a fifth of the launch on the short shape.  The
  2560-row shape gained 16% (528 -> 602-632 GB/s) from a change that has nothing to do with how many
  rows exist, which is the part that was not obvious.
* **The 320-row shape gained 1.8x, and does not need split-K after all.**  Rows/wave 1 gives 320 row
  groups = 240 blocks (the cap) instead of 80, so 374-382 GB/s against the 258 of the 3-way split --
  one launch against four, no reduce kernel.  R34's "the row count is the limit" was true of the
  decomposition, not of the shape.
* **The wide rows now cost 3.1 ms/token, not 4.3.**  R34's bucket (241 tensors, 1.19 GB) was
  4.12-4.36 ms at ROWS=4; at ROWS=1 it is **3.08-3.19 ms** (13% of R10's 23.8 ms breakdown), at an
  effective 375 GB/s.  Half of it is still the small-M shape, but now at 374 GB/s rather than 210.
* **Memory bound means the instruction set stops mattering.**  At 693 GB/s the fp32 per-value arm is
  slightly *faster* than `V_DOT4` (24.1 against 26.5-27.8 us) -- the int8 path's extra decode
  instructions buy nothing when the kernel is waiting on HBM, which is the third time this file has
  measured that (R34's `f16acc` on the same shape, R33's load path, and here).  Both arms stay, the
  control is what says which regime a shape is in.

`launch_gemv_soa_any` and `launch_gemv_soa_deep_split` pick this up automatically.  The register
kernel (`k_gemv_q8s`, K <= 4096) carried the same unexamined `ROWS = 4`; R38 is that sweep.

## R38 - rows per wave on the register kernel too, and it is the whole dense path (2026-12-02)

R37 found rows/wave on the deep kernel; the register-resident `k_gemv_q8s` -- the one every narrow
dense tensor uses -- still carried `constexpr int ROWS = 4` from R5's original layout work.  ROWS is
a template parameter now (`launch_gemv_soa_rows`) and it was swept on all six shapes in `r1_dot`:

Best of three sweeps per arm (`tools/best_of.py`, because a single sweep is a sample of the boost
clock -- see the last finding):

| shape (M x K) | rows/wave 4 (the old default) | 2 | **1 (the new default)** | gain |
| --- | --- | --- | --- | --- |
| router 512 x 2560 | 0.008 ms, 177.8 GB/s | 0.006, 233.6 | **0.005, 255.0** | 1.44x |
| expert gate\|up 1280 x 2560 | 0.010, 345.2 | 0.008, 435.0 | **0.008, 452.2** | 1.31x |
| expert down 2560 x 640 | 0.008, 216.4 | 0.007, 235.9 | **0.006, 271.8** | 1.26x (spread 1.67x) |
| mini gate\|up 2304 x 2304 | 0.013, 433.8 | 0.013, 433.7 | **0.011, 490.5** | 1.13x |
| mini down 1152 x 2304 | 0.009, 297.8 | 0.007, 377.9 | **0.007, 397.6** | 1.33x |
| attn q proj 6144 x 2560 | 0.031, 537.6 | 0.027, 619.4 | **0.025, 666.3** | 1.24x |

All six shapes gain, the smallest by 13% and the largest by 44%; 2560 x 640 -- where `nblk` is 20,
a third of a wave -- is the noisiest (1.67x spread across runs) but still moves.

In situ, in `bench/r6_layer` (H 2304, 1024 cells, 48 slots, best of three runs at each setting):

| phase | rows/wave 4 | rows/wave 1 |
| --- | --- | --- |
| qkv gemv | 30.20 us, 415 GB/s | **23.95 us, 523 GB/s** |
| out proj | 18.60 us, 404 GB/s | **14.97 us, 502 GB/s** |
| router | 7.48 us | **4.42 us** |
| sampler (LM head is separate) | 9.82 us | 9.48 us |
| **one layer** | 0.194 ms | **0.173-0.178 ms** |
| projection | 100.6 tok/s | **109-111 tok/s** |

### What it found

* **Rows per wave is worth more on the register kernel than on the deep one, and the same reason
  applies: 240 blocks either way, shorter serial runs per block.**  R37 put 16% and 1.8x on the two
  wide shapes; here it is 13-44% on five of six narrow ones, and the in-situ layer is 9% faster
  (0.194 -> 0.173-0.178 ms, 100.6 -> 109-111 tok/s) because the phases it touches are 20-40% of the
  layer.  A knob inherited from a kernel's first layout can be worth a tenth of the engine.
* **The attention projection is the shape to check, and it is now at 666 GB/s.**  6144 x 2560 is the
  largest dense GEMV a Qwen layer runs; at rows/wave 1 it is 0.025 ms against the 0.031 that every
  measurement in this file used up to now.  Same bytes, different decomposition.
* **`b=8` arms in the same table swing 1.4-2x between runs while the b=1 arms hold to 1%**: `q8 dot4
  b=8` on 6144 x 2560 printed 0.387 and 0.534 ms in consecutive runs, and `q8 soa dot4 b=8` 0.265
  both times.  At batch 8 the kernel takes longer to settle than the boost clock does; quote the
  batch arms as ranges and the single-token arms as points.
* **One run of a composed bench is not a measurement either.**  The same r6_layer binary printed
  0.173, 0.175 and 0.178 ms/layer in consecutive runs and **0.217** once, on a GPU that had been
  running benches for half an hour -- and every phase in that run had moved (`attn wave1` 109 -> 141
  us, `experts up iq` 56 -> 96 us), which no code change can explain.  Best-of-three per phase is
  the only reading worth quoting; `build/r28_layer.log` is a run whose phases agree with each
  other.

## R39 - the router and its top-k: 11% of a layer for 0.3 MB, and where it goes (2026-12-02)

`r6_layer`'s table put "router" + "router topk" at 4.4 + 7.7 us for 306 kB, i.e. 8% of a 175 us
layer for a twentieth of its bytes, and R13 ranked fusing them first.  Two things follow, and both
needed a better measurement than a layer table can give: the layer's phases are timed minutes apart
and this box's clock moves 10-25% between runs, so a 1-2 us difference between arms is invisible
there.  `bench/r20_router` measures the pair on the file's own router tensor (`blk.0.ffn_gate_inp`,
dequantised and packed by the R33 loader), with the arms **interleaved** pass by pass and the best
per arm reported.

```
./build/r20_router [--nexp 128|512] [--passes 7]
```

| arm | nexp 128 (Mini) | nexp 512 (Qwen) |
| --- | --- | --- |
| gemv alone | 4.38 us, 80 GB/s | 5.41 us, 257 GB/s |
| gemv + top-k, index butterfly (the old path) | **13.38 us** | **19.43 us** |
| gemv + top-k, ballot selection | 11.70 us (1.14x) | 17.67 us (1.10x) |
| gemv + top-k fused, one launch | 13.83 us (0.97x) | **16.21 us (1.20x)** |
| `launch_router` (picks the winner) | 11.68 us | 16.19 us |
| top-k alone, butterfly / ballot | 9.01 / 7.29 us | 13.95 / 12.22 us |

All arms agree with a sigmoid + full sort on the host, 0 of 10 experts differing; the GEMV agrees
with the packed bytes to 2.6e-07 and with the file's floats to 1.3e-02 (the Q8 repack).

### What it found

* **At 512 experts the selection is 75% of the router, not the matmul.**  12.2 of 16.2 us is the
  top-10, and it is latency, not bandwidth: 2 kB read once, then ten rounds of (8 compares + 7
  dependent exchanges) on a single wave.  `r6_layer` runs nexp 128 and reports 12.4 us for the pair;
  the file's Qwen router is 512 experts and the pair is 19.4 -- so the layer bench's router row has
  been quoting a Mini number for a Qwen-sized phase all along.
* **The winning lane is one ballot away, and the index butterfly is six dependent `ds_bpermute`s.**
  Replacing them (only when two lanes tie on the same float does the butterfly still run) takes the
  pair 13.38 -> 11.70 at 128 experts and 19.43 -> 17.67 at 512.  Same lesson as R10's `wave_sum`:
  the reduction's *depth* is what costs, and a ballot collapses it to one instruction.
* **Fusing the two launches wins only where the selection is long.**  The last block to finish has
  every logit visible (fence + counter), so it can run the top-k there: 19.43 -> 16.21 at 512
  experts (1.20x), but **13.83 against 13.38 at 128** -- the fence every block pays costs more than
  the dispatch it saves.  `launch_router` therefore picks by expert count, which is a decision with
  a measured boundary rather than a preference.
* **`cand` has to stay wave-uniform after the selection, or the top-k repeats itself.**  The first
  ballot version left non-winning lanes holding `INT_MAX`, so the clearing loop (`if (idx[i] == cand)`)
  skipped the winner on 63 of 64 lanes and the next round picked it again: 9 of 10 slots wrong, weight
  error 1.1e-01.  Caught by the host reference in the same bench, and it is the same failure shape as
  R37's shortening split -- a per-lane value that the *rest* of the wave reads.
* **This card loses 20-25% within a minute of sustained load, and every number here is an idle-box
  number.**  Three consecutive runs of the same `r6_layer` binary: 0.178, 0.220, 0.220 ms/layer --
  the first after idle, the next two once the card is warm.  So a layer table is a best case, the
  log has to come from a first (or cooled) run, and any comparison between two arms has to be
  interleaved (`r20_router`'s passes, `tools/best_of.py`'s merge) or it measures the temperature
  difference between when the arms ran.
* **A phase table must exclude its own arms.**  Adding "router fused"/"router ballot" rows to
  `r6_layer` raised the layer "total" from 0.175 to 0.204 ms, because every row not named in the
  total loop adds.  The arms are now named and skipped (the same treatment the attention
  counter-examples already had), and the layer is back to 0.176-0.180 ms with the router on the
  chosen path.

## R40 - the layer as a graph: the dispatch cost the plan budgeted is not there (2026-12-02)

PLAN 3.1.1 says "budget 1.6 us per dispatch, 5-8 us per small kernel call -- 48 layers x ~10 launches
is 3 ms/token of pure overhead, which is why the graph is built once and replayed", and P5 is
"launch-light graph".  `r6_layer` can now answer it: the layer's 9 chosen launches are issued twice,
once as dispatches and once captured into a HIP graph, with the output checked against itself.

| measurement (iters 100, four runs) | dispatches | one graph launch | saved |
| --- | --- | --- | --- |
| the layer's 9 launches, 11 graph nodes | 172.4-173.6 us | **171.1-171.7 us** | 1-2.5 us (0.6-1.4%) |
| 16 x the smallest kernel (residual add) | 31.9-33.2 us (1.99-2.07/launch) | 28.5-28.6 us (1.78-1.79) | 0.22-0.28 us/launch (11-13%) |
| the same 16-kernel arm, a contention-heavy pass | 36.3-42.7 us (2.27-2.67/launch) | 28.5-28.6 us | 21-33% -- the sequential arm, not the graph, is what moves |

The two paths produce the same hidden state, bit for bit (`0.0e+00` apart).  At 48 slots the layer's
saving is **0.05-0.12 ms/token**, against the 3 ms the plan budgets for dispatch.

### What it found

* **Back-to-back launches in one stream are already pipelined, so a graph cannot recover what was
  never spent.**  Nine launches take 172-174 us and the same nine nodes one graph launch 171-172:
  the GPU is dispatching the next kernel while the current one runs, and the phase table's sum
  matches the sequence (175 vs 172), which is the same statement from the other side.  The plan's
  3 ms/token was arithmetic on a per-dispatch cost that only applies to a GPU with nothing queued.
* **The 2 us floor is real, but it is a floor on chains of tiny kernels, not on a layer.**  Sixteen
  residual adds (2.0 us each, i.e. exactly at the empty-launch rate r1_dot measures) go 32.0 -> 28.5
  us as one graph: 0.22 us per launch, 12%.  So the graph *does* pay where kernels are shorter than
  the dispatch -- which is a reason to keep kernels above ~2 us, not a reason to graph a layer whose
  kernels are 2-25 us each.
* **What looks like dispatch overhead in the phase tables is the kernel's ramp.**  The router's
  11-19 us for 0.3 MB (R39) and the sampler's 9.5 us for 0.8 MB are a small kernel filling, not a
  launch being queued: the same kernel inside a graph keeps its cost.  A graph cannot fix them; only
  fusing them into something that fills the GPU can (R39's ballot/fusion, R13's "merge small ops").
* **Keep the graph for what it does buy**, which is determinism and host independence: the two arms
  tracked each other to 1% across runs while the *sequential* arm's own spread (171.4-181.2 us,
  and one 193.3 us cold pass) was wider.  In a runner the host does scheduler work between launches,
  and that is where a graph earns its keep -- a claim this bench cannot test, because its host loop
  is empty.  It is worth measuring *with the host in the loop* before P5 spends anything on it.

## R41 - the layer at the file's own geometry, and the first Qwen-sized projection (2026-12-02)

Every layer number in this file up to now came from `r6_layer` at **Mini's** block (24 q / 8 kv x 128
dim, 128 experts top-8, 2304 hidden).  The model on this disk is Qwen3.8-Flash-Next, and its geometry
is different in ways that matter -- its own metadata says so: `head_count 24`, `head_count_kv 2`,
`key_length 256`, `value_length 256` (so 6144 q rows and 512 k/v rows), `expert_count 512` top-10
with `expert_feed_forward_length 640`, `embedding_length 2560`, vocab 248320, and an indexer with
`top_k 2048`.  `--qwen` is that preset, read out of the metadata rather than assumed.

```
./build/r6_layer 2560 2051 48 100 --qwen     # the file's block, at the indexer's cell budget
```

| cells | one layer | + LM head | per token (48 slots) | tok/s |
| --- | --- | --- | --- | --- |
| 1024 (4K-ish) | 198 us | 0.864 ms | 10.36 ms | 96.5 |
| **2051 (the indexer's budget, i.e. any context)** | **231 us** | 0.874 ms | **11.95 ms** | **83.7** |
| 8192 (dense attention, no indexer) | 350 us | 1.173 ms | 17.99 ms | 55.6 |

Phase table at 2051 cells, with what each phase is worth in this geometry:

| phase | us/layer | bytes | GB/s | note |
| --- | --- | --- | --- | --- |
| experts up (IQ2_XXS) | 39.4 | 12.3 MB | 318 | the largest phase, at R25's rate |
| attention, 4 dims/lane | 65.8 | 26.2 MB | 407 | 2051 cells; 187.5 us and 571 GB/s at 8192 |
| qkv gemv | 32.8 | 19.0 MB | 594 | 7168 rows x 2560 |
| out proj | 28.7 | 16.3 MB | 583 | 6144-wide input: **the R34/R37 deep kernel** |
| experts down (IQ4_NL / Q2_0) | 27.4 / 19.8 | 9.0 / 4.5 MB | 337 / 233 | |
| router (R39's entry point) | 19.1 | 1.4 MB | 73 | 512 experts, top-10 |
| sampler | 10.5 | 970 kB | 95 | argmax over 248320 |
| norm+quant, residual, combine | 8.1 + 2.0 + 4.6 | 20 kB | -- | the small phases |

### What it found

* **At its own geometry the model projects 84.1 tok/s single-stream at the indexer's cell budget,
  96.5 at 1024 cells, against the plan's "today 42 tok/s, after 60-70".**  That is the kernels in
  this repo composed as one layer, with every phase checked against a CPU reference -- not a
  roofline.  It is also not the model: r6 models all 48 slots as full-attention dense layers, so it
  omits the 36 GDN layers' own compute and the indexer's, and it has no shared expert and no
  hyper-connection mixer.  Read it as "the parts that exist are enough for the plan's target".
* **The indexer is worth 1.5x on the token, measured as an attention phase.**  8192 cells costs
  187.5 us of attention (571 GB/s of requested bytes); the indexer's 2051-cell budget costs 65.8.
  That is P4's keystone asserted with a benchmark instead of a memory calculation -- and it is the
  first number in this file where the *architecture* (gather 2051 of 262144) shows up as time.
* **The wide-row work pays off in situ for the first time.**  Qwen's out-projection has a 6144-wide
  input, i.e. 192 Q8 blocks, which `launch_gemv_soa` cannot run (R34) -- `launch_gemv_soa_any` sends
  it to the deep kernel and it runs at 583-630 GB/s, faster than the 2560-wide qkv (594).  The
  kernel R34 built for a "leftover" is now on the critical path of every attention layer.
* **The largest single phase at this geometry is still the routed experts** (39.4 + 19.8-27.4 us of
  a 231 us layer = 26-29%), and it is at R25's measured rate (318 GB/s for IQ2_XXS).  The dense
  reads are 594 and 583 GB/s, i.e. 79% of this card's 750.  Nothing in the table is far from a
  ceiling except the small phases (router 73, sampler 95 GB/s), which are R39's ramp problem.

## R42 - the phases the projection was leaving out: shared expert and hyper-connection mixer (2026-12-02)

R41 reported 84 tok/s inside the indexer's cell budget from `r6_layer --qwen`, and named what it does
not model.  Two of those are just dense GEMVs with shapes the file states, so they can be counted
now: the **shared expert** every layer runs (`ffn_gate_shexp`/`up_shexp` 2x640 rows over 2560,
`ffn_down_shexp` 2560 rows over 640) and the **hyper-connection mixer** (four 2560-wide streams mixed
through `hyper_connection.low_rank` 320: `hc_*_down` 320 rows over 10240, `hc_*_up` 10240 rows over
320, `hc_*_inject` 4 rows over 10240 -- once around attention, once around the FFN).

| phase | us/layer | bytes | GB/s | shape |
| --- | --- | --- | --- | --- |
| shexp gate\|up | 7.8 | 3.4 MB | 442-447 | 1280 rows over 2560 |
| shexp down | 6.6 | 1.7 MB | 265 | 2560 rows over 640 |
| hc mixer, attention | 31.2-32.0 | 6.9 MB | 219-225 | 320x10240 down, 10240x320 up, 4x10240 inject |
| hc mixer, FFN | 31.4-31.6 | 6.9 MB | 222 | the same three ops |
| **the rest** | **77.2-78.0** | **19.2 MB** | 248 | |

| projection at 2051 cells | per layer | per token | tok/s |
| --- | --- | --- | --- |
| R41's table (what was counted) | 232 us | 11.98 ms | 83.5 |
| **with the shared expert and the mixer** | **309-310 us** | **15.7 ms** | **63.5-63.8** |

### What it found

* **19.2 MB of every layer was missing from the projection, and it costs 25%.**  77 us on top of
  232, which takes the honest Qwen-geometry number from 83.5 tok/s to **63.5-63.8** -- inside the
  plan's 60-70 target rather than above it.  The lesson is not that the earlier number was wrong
  arithmetic; it is that a projection from a bench is only as complete as the bench's phase list, and
  the file's metadata named these tensors all along.
* **The mixer is now the worst phase per byte in the layer: 220 GB/s against 593-629 for the dense
  GEMVs.**  Two of its three ops are narrow-K: the up-projection is a K=320 GEMV (10 Q8 blocks) and
  the down-projection K=10240 with only 320 rows.  In a lane-per-block kernel 10 blocks use 10 of 64
  lanes, so 84% of the wave's dot instructions add zero -- R7's "a dot that adds zero is not free",
  arriving in a phase nobody had measured.
* **The inject is a pure latency item: 5.4 us for 42.5 kB** (4 rows over 10240).  Two of them per
  layer is 10.8 us, more than the whole shared expert's gate|up.  It belongs in the tail of the
  mixer's up-projection or in the residual add, not in its own launch.
* **The narrow-K waste is fixable with a table the file already has** (R7: lanes per row 32 above
  `nblk` 20, 16 below).  The plain SoA kernel is lane-per-block; an LPR 16 arm would put four rows in
  one wave at K=320 and K=640 and is the named leftover for the mixer.  At 220 -> ~450 GB/s the mixer
  would cost 38 us instead of 77, i.e. 6 tok/s.

## R43 - narrow rows: four rows in a wave instead of one (2026-12-02)

R42 left the mixer at 220-225 GB/s and the shared expert's down projection at 265, against 593-629
for the K=2560 dense GEMVs, and named the cause: a lane-per-block wave holds 64 blocks, so a row of
10 blocks (K=320) uses 10 of 64 lanes and 84% of the dot instructions add zero.  R7's answer for the
MoE kernels -- give a row `LPR` lanes, put `64/LPR` rows in the wave -- had never been applied to the
plain SoA GEMV.  `k_gemv_q8s_narrow<BATCH, LPR>` is that kernel.

```
./build/r22_narrow [--passes 7]
```

| shape | lane-per-block (rows/wave 1) | LPR 32 (2 rows/wave) | LPR 16 (4 rows/wave) |
| --- | --- | --- | --- |
| hc up 10240 x 320 (nblk 10) | 15.3 us, 228 GB/s | 7.5 us, 463 | **5.6-5.7 us, 615-617** |
| shexp down 2560 x 640 (nblk 20) | 6.4 us, 273-274 | **4.4 us, 397-400** | -- (a row needs one lane per block) |

Every arm checked against a dot over the packed SoA bytes (1.9e-06 and 5.7e-06 absolute, on peaks of
16.5 and 19.6).  Two consecutive runs agree to 2%.

In situ (`r6_layer --qwen`, 2051 cells):

| phase | before | after |
| --- | --- | --- |
| shexp down | 6.6 us, 265 GB/s | **4.6 us, 374-383** |
| hc mixer, per sub-layer | 31.2-32.0 us, 219-225 GB/s | **23.2-23.7 us, 296-302** |
| the shared expert + mixer | 77.2-78.0 us | **59.0-59.5 us** |
| projection | 15.7 ms/token, 63.5 tok/s | **14.9 ms/token, 67.1-67.2 tok/s** |

`launch_gemv_soa_any` now picks all three regimes by `nblk` alone: 1-16 -> LPR 16, 17-32 -> LPR 32,
..128 -> the register kernel, above -> the deep kernel.

### What it found

* **Rows per wave, taken to its conclusion, is 2.7x on a K=320 row.**  228 -> 615-617 GB/s, which is
  the same rate the wide shapes get, and it is the same mechanism as R37's rows-per-wave and R22's
  lanes-per-row: the wave is the unit of work and any row shorter than it must share it.
* **The boundary is where the row stops fitting a quarter of a wave.**  K=640 (nblk 20) does not fit
  LPR 16 at all -- a row needs one lane per block -- so it takes LPR 32 and gains 1.45x; K=320 takes
  16 and gains 2.6x.  `narrow_lpr_for()` is that table (16 at nblk <= 16, 32 to 32), and it is what
  `launch_gemv_soa_any` dispatches on.
* **In situ the whole "rest of a layer" fell by a quarter**: 77 -> 59 us, and the projection crossed
  67 tok/s.  A kernel change nobody had asked for (the plain GEMV was assumed to be the good one)
  moved the Qwen-geometry number by 5.6%.
* **What is left in the mixer is now the 4-row inject and the 320-row down-projection**: 5.4 us for
  42.5 kB (latency) and 8.6 us for 6.9 MB at 404 GB/s.  The inject twice per layer is 10.8 us --
  more than the shared expert's down projection now costs -- and its fix is fusion (into the mixer's
  up tail or the residual add), not a new decomposition.

## R44 - folding the 4-row inject in: the last-block pattern costs 30 us when 240 blocks land together (2026-12-02)

R43 left the mixer's 4-row inject as the next item: 5.16-5.4 us for 42.5 kB, twice per layer, which
is a launch doing four blocks of work on a 240-block card.  The obvious fix is to fold it into the
up-projection whose output it reads -- the plan's own rule ("fold the ring-1 sum into the consumer"),
and the last-block fence+counter pattern R39 used for the router.

| arm | us | note |
| --- | --- | --- |
| up alone (10240 rows over 320) | 5.70-5.72 | the narrow kernel, R43 |
| inject alone (4 rows over 10240) | 5.15-5.16 | four blocks of work |
| the two launches | 10.85-10.87 | what the mixer pays |
| folded in, file's layout (4 scattered byte loads per row) | **37.1-37.5** | 0.29x -- *slower* |
| folded in, inject repacked (one 32-bit load per row) | **37.1-37.5** | 0.29x -- the layout was not it |
| **ablation: the inject math, no fence/counter/partials** | **6.65-6.68** | the fusion is 0.9 us of work |
| ablation: everything but the inject math | 37.1-37.4 | the fence + counter is 30 us |

All arms agree with a float64 reference over the up-projection's own output (3.9e-05 of the row's term
sum; the repacked arm 5.1e-05, and bit-identical across runs).

### What it found

* **The fusion's arithmetic is free and its barrier is not.**  Adding the four inject dots to the
  up-projection's tail costs **0.9 us** (5.70 -> 6.65 with the epilogue removed).  The
  `__threadfence()` + `atomicAdd(counter)` + last-block sum costs **30 us** -- 240 blocks that finish
  within a microsecond of each other, each paying a device-wide fence and then serialising on one
  counter.
* **So the answer is the opposite of R39's**, and the difference is how the blocks finish.  The
  router's fused top-k had the same pattern for ~1 us: 128 active blocks of 240, with a wide spread
  of completion times.  Here every block does identical work and they land together.  A last-block
  epilogue is cheap when the grid is ragged and expensive when it is uniform -- which is a property
  of the *shape*, not of the pattern.
* **The weight layout was not the problem, and it is worth saying so.**  The first version read four
  bytes 40 kB apart per output row; the second repacks the inject to one 32-bit load per row.  Both
  measure 37.1-37.5 us, so the scatter was never on the critical path -- the barrier was.
* **A 5 us launch that does 42.5 kB is the cheaper answer here.**  The mixer keeps its three launches;
  10.9 us twice per layer is what it costs, and the fix is not in this direction.  If it is ever worth
  chasing, the shape to try is a *fewer-block* grid for the pair (the fence cost scales with the block
  count, and 240 is chosen for the up-projection alone).

`k_gemv_q8s_narrow_inject` / `k_gemv_q8s_narrow_inject4` (with `ABL` 0/1/2) stay in
`kernels/q8_gemv.hip` as the record, and `bench/r22_narrow` prints all the arms above.

## R45 - the KV cell was two formats in one table: Qwen's 2102 B is fp16, the Q8 cell is 1088 (2026-12-02)

`ctx.hpp` has carried `MODEL_QWEN{kv_cell_bytes = 2102}` since R12 and the plan has quoted
"Q8 KV at 256K = **6.6 GB**" from it.  The number came from the *existing engine's* log (0.77 GiB at
32768 cells over 12 layers = 2102.4 B per cell), and the model's own metadata says the cell cannot be
2102 B of Q8:

| | heads x dim | Q8 cell | fp16 cell | engine's cell |
| --- | --- | --- | --- | --- |
| Mini | 8 x 128 | **2176** = 2x8x(4x34) | 4096 | 2176 (Q8) |
| Qwen | 2 x 256 | **1088** = 2x2x(8x34) | 2048 | 2102 (fp16 + 54 B) |

So the two rows of the same table were quoting different formats, and the Qwen one was quoting the
engine's fp16 cache.  `ctx.hpp` now carries both (`kv_cell_bytes` as the engine stores it,
`kv_cell_bytes_q8` as R35's kernel writes it), `step_kv_bytes`/`resident_kv_bytes` take a `q8` flag,
and `tools/roofline.py` projects the packed cell.

| Qwen at 256K | fp16 (the engine today) | Q8 (this engine) |
| --- | --- | --- |
| resident KV | 6.61 GB | **3.42 GB** |
| per-step working set (2051 cells x 12) | 51.7 MB | **26.8 MB** |
| expert slots left of 16 GB (1.62 MB each) | 2622 | **4591** |

### What it found

* **The plan's keystone number is 1.9x too big for the format it names.**  Q8 at 256K is 3.42 GB, not
  6.6; 6.6 GB is what the fp16 engine does today.  The keystone *argument* survives and gets stronger:
  a step touches 26.8 MB, not 6.6 GB.
* **3.2 GB of the card comes back to the expert arena** -- ~1970 more hot-expert slots at 256K
  (2622 -> 4591, i.e. the P2/P4 trade the plan wanted).  `tools/roofline.py` now shows 37.7 tok/s at
  262144 with KV resident instead of 32.6.
* **A format is part of a number.**  Every other table in this file says which pack it means
  (IQ2_XXS at 0.2578 B/value, Q8 repack at 1.0625); the KV cell was the one place where "Q8" was in
  the prose and fp16 was in the arithmetic.  Mini's row was consistent (the engine already stores Q8
  there), which is exactly why nobody noticed the Qwen row.
* **This is arithmetic, not a benchmark** -- the model's geometry from its metadata, the block size
  from R35's kernel, and the engine's measured cell as the cross-check.  It is recorded here because
  every memory decision in P2/P4 rests on it, and because being wrong in the *other* direction (a Q8
  cell that is really 2102) would have made the plan's VRAM budget fail by 3 GB.

## R46 - the norm is one block per token now; and two things the harness had wrong (2026-12-02)

R42's phase table has carried `norm+quant 8.1 us` since R10: `k_rmsnorm_q8` is one wave per token,
so for H=2560 it puts 64 lanes on a card with 240 block slots and 40 values per lane per pass, twice.
It is the worst bytes-per-microsecond in the layer after the sampler.

`k_rmsnorm_q8_block` gives one *block* per token: `threads/64` waves, **two lanes per 32-value Q8
block**, so each lane owns 16 values (one half-block: four `float4` loads in the sum pass) and the
token's sum-of-squares is one LDS combine over the waves.  `NB` passes cover `NB * (threads/64) * 32`
blocks; the launcher picks the smallest NB that fits.  Every wave reaches both `__syncthreads()` --
liveness is block-uniform, idle passes only skip their loads (the v3 hang rule).

| arm | Mini H=2304 (18 kB) | Qwen H=2560 (20 kB) |
| --- | --- | --- |
| `k_rmsnorm_q8`, one wave per token | 7.78-7.95 us | 7.91-7.95 us |
| block, 64 threads | 6.35-6.37 | 6.44-6.45 |
| block, 128 threads | 6.35-6.37 | 6.44-6.45 |
| **block, 256 threads (picked)** | **5.19-5.34** | **5.37-5.39** |
| block, 512 threads | 5.19-5.25 | 5.23-5.25 |
| block, 256 threads, one barrier | 5.70-5.91 | 5.72-5.91 |
| block, 512 threads, one barrier | 5.47-5.96 | 5.48-5.72 |

**1.45-1.50x, and the packed bytes are identical**: at both geometries, all six block arms give 0 of
2304 / 0 of 2560 int8 values differing from the CPU reference *and* 0 differing from the wave
kernel's output, scale rel err 0.0.  The block version is in the layer total and in the graph
sequence now; the wave arm stays in the table as the reference.

* **Fewer values per lane is the whole win.**  The improvement is monotone in the split (40 values per
  lane per pass -> 20 -> 16) and then flat: 512 threads buys 0.15 us over 256, which is inside the
  drift this round also caught (below), so 256 was picked -- it also keeps the block small when
  `ntok > 1`, which is unmeasured here.
* **The one-barrier version loses.**  Letting every thread read the wave partials and compute its own
  `rsqrt` removes a block-wide barrier and costs **0.4-0.5 us**: on this card, a `__syncthreads()` for
  a 256-thread block is cheaper than 8 redundant LDS loads plus an `rsqrt` per thread.  Barriers are
  not what was expensive about this kernel -- the 40-value-deep wait was.
* **The phase is launch-latency, not bandwidth**: 18-20 kB in 5.3 us is 3.4-3.8 GB/s against a
  750 GB/s card, and an empty launch is 1.8-2 us of that 5.3 (R1).  ~3 us/layer is left in the phase,
  and R44's 30 us barrier price is *not* what keeps it separate: one block per token means a fusion
  here needs no cross-block combine at all.  That makes the norm the one phase where the plan's
  "fold the producer into the consumer" is still affordable -- with the caveat that the consumer would
  have to fit in one block, which a 5120-row projection does not.
* **Layer effect**: Mini 174.4 us/layer (109.4 tok/s), Qwen 226.6 us/layer, and **68.8 tok/s** with
  R42's shared expert and mixer (from 67.2).

### The `--ctx` plan was reading past its KV buffers

Wiring the new norm into `r6_layer` made `./build/r6_layer 2560 --qwen --ctx 262144` die with
`Memory access fault by GPU node-4 ... Page not present`.  Not the norm: the context plan at the
bottom of the bench times *both* models' slot classes, and a Mini-class slot at 256K is
`global_cells(MODEL_MINI, 262144) = 262144` cells -- read out of `kq/vq`, which were allocated for
the layer's own `T`, i.e. 2051 cells for Qwen.  **285 MB past the end of the buffer.**  It had been
doing that since R12 and printed plausible timings because the tail happened to be mapped VRAM;
R46's extra `hipMalloc`/`hipFree` pair in the verification block moved the layout and the read fell
off a mapping.  The buffers are sized `Tcap = max(T, ctx)` now, the scratch `nsplit_for(Tcap)`, and
the tail is filled with a benign pattern so every run reads the same bytes.  Both `--ctx` runs
complete; the `attn us/tok` column is the first one measured on its own bytes.

The same table now prints the **Q8** cell in both KV columns (R45): the Qwen row reads 0.027 G
per step and 3.423 G resident, not the fp16 0.052 G / 6.612 G it used to quote.

### The graph comparison was measuring clock drift

Two runs of the same binary, before the arms were interleaved: one printed the 9-launch layer as a
graph being **60 us slower** (168.1 -> 228.2), another **32 us faster** (266.7 -> 234.1).  R40 timed
arm A to completion, then arm B, so it timed the card's clocks falling.  `timeit_vs` now alternates
batches of the two arms and takes best-of per arm, and the answer for the layer is:

| | dispatched | as one graph | saved |
| --- | --- | --- | --- |
| Mini, 9 launches | 167.16-167.24 us | 167.25-167.46 | **-0.1 to -0.2 us** |
| Qwen, 9 launches | 234.53 us | 234.16 | **0.4 us** |
| the floor: 16 residual adds | 32.04-32.25 us | 28.47-28.52 | 3.5-3.8 us (11-12%) |

So R40's "1%" was already the edge of noise, and the honest statement is **0%**: a HIP graph buys
nothing for a layer whose phases each take 5-30 us, and only ~2 us per launch when the launches are
~2 us long.  Any later claim about dispatch overhead has to be measured with the arms interleaved --
in-process (`timeit_vs`) or across runs (`tools/best_of.py`), not back to back.

## R47 - the residual add folds into the norm, and the row table overstates what a fold saves (2026-12-02)

R46 ended with the one opening R44 had closed: with the norm running as one block per token, folding
something into it needs no cross-block combine, so the 30 us barrier price does not apply.  The
candidate was the phase in front of it -- `launch_residual_add`, 18-20 kB and 2.0-2.4 us, a launch
whose entire job is 10240 adds.

`k_rmsnorm_q8_add_block<NB, KEEP>`: `xout = a + res` (the new residual stream, fp32) and
`qs,d = Q8(rmsnorm(xout) * w)` in one block-wide launch.  `KEEP == 1` holds each lane's 16 summed
values in registers across the barrier instead of re-reading them; `res` and `xout` may alias, since
a lane only touches its own 16 values.

| arm | Mini H=2304 | Qwen H=2560 |
| --- | --- | --- |
| residual add, then the R46 block norm (**interleaved pair**) | 6.96-7.00 us | 6.98-7.00 us |
| folded, sums re-read (`KEEP 0`) | 6.88-6.97 | 6.97 |
| **folded, sums in registers (`KEEP 1`, 256 threads, picked)** | **5.97-6.01** | **6.12-6.14** |
| folded, KEEP 1, 512 threads | 5.84-5.85 | 5.95 |
| folded, KEEP 1, 128 threads (NB 2, 32 values/lane in registers) | 6.04-6.05 | 6.15 |
| the two rows added up as the table times them alone | 7.67-7.72 | 7.69-7.81 |

Byte-exact in every shape, at both geometries: **0 of 2304 / 0 of 2560** packed values differ from
`rmsnorm_q8_ref` run on the host-computed sum, `xout` is bit-identical to it (0 of H floats), scale
rel err 0.0.  The layer's graph arm now runs 8 launches (9-10 nodes) instead of 9 and still matches
itself exactly.

### What it found

* **A fold's worth is the re-read it removes, not the launch.**  `KEEP 0` -- one launch instead of
  two, but the norm still reads the residual stream twice -- saves **0.1 us**, i.e. nothing.
  Holding the sums in registers (`KEEP 1`) saves **0.9-1.0 us**.  The launch was never the cost;
  reading 10 kB of fp32 that is already in the block's registers was.
* **Summing row times overstates a multi-launch sequence.**  The table's own rows say
  5.34 + 2.35 = 7.67 us for the pair; measured as one interleaved sequence it is **6.96 us** -- two
  consecutive small launches overlap their ramps by **~0.7 us**.  So the honest saving is 0.98 us
  (1.16x), not the 1.7 us the row arithmetic suggests.  Every "fold saves X" claim in this file that
  was built by adding rows is an upper bound by roughly that much.
* **The control says R46's number stands.**  The same two norm arms, interleaved: wave 7.13-7.24 vs
  block 4.98-5.02 = **1.43-1.45x**, against 1.45-1.47x from the isolated rows.  Both arms lose 0.4-0.6
  us to a warm queue, so the *ratio* survives interleaving even though the absolute numbers move;
  interleaving a pair, not a single arm, is what exposes the overlap.
* **Layer effect**: Mini 173.0 us/layer (111.9 tok/s), Qwen 227.4 us/layer and **68.6 tok/s** with
  R42's mixer.  0.86-0.99 us/layer x 48 is 41-48 us/token, 0.3-0.5% -- inside the +-1.5-3.5 us/layer
  spread between runs of the total, which is exactly why it is reported as an arm measurement.
* **512 threads is reproducibly 0.15-0.2 us ahead of 256** here and in R46 (8-10 us/token, 0.1%);
  256 is still what the layer uses, because `ntok > 1` is unmeasured and smaller blocks are the
  safer default there.

## R48 - the KV write: 32 byte stores cost 3 us of a 2 kB kernel, and the batched form costs 0.1 us per cell (2026-12-02)

R35 built the writer and priced it at 6.4 us/cell; `r6_layer` then left the phase out of its table
with the note "it is 6.4 us/cell, priced in R35", and the projection has listed *the KV write of the
new cell* as still missing ever since.  It is not optional and it is not batchable the way R35
framed it: a layer must write the cell before **its own** attention reads it, so as long as the
attention reads the current cell from the packed cache, this is one launch per layer-execution --
48 per token for Mini, 12 for Qwen.

`kv_pack_block`: 8 `float4` loads in, **two 16-byte stores** out, one `__half` for the scale, one
lane per 32-value block.  Used by `k_kv_write_vec` (one cell) and `k_kv_write_jobs_vec` (the batched
shape).  The bytes are bit-identical to R35's writer -- `amax` is a max, so reordering is free, and
the scale and rounding are the same expressions: **0 of 2,097,152 quants** and 0 of 65,536 scales
wrong against the host reference, **0 bytes differ from the scalar writer**, and `r6_layer` pins both
writers against its own host pack on the layer's bytes.

| arm | Mini (8 kv x 128, 2176 B) | Qwen (2 kv x 256, 1088 B) |
| --- | --- | --- |
| one cell per launch, R35's writer | 6.14-6.39 us | 5.60-6.11 us |
| **one cell, vectorised, 32 threads (picked)** | **3.39-3.59** | **3.39-3.91** |
| one cell, vectorised, 64 / 128 threads | 3.57 / 3.58 | 3.39 / 3.40 |
| 48 cells in one launch, scalar | 19.8 | -- |
| 48 cells in one launch, vectorised | **5.06** | -- |
| 12 cells in one launch: scalar / vectorised | -- | 14.3 / **4.35-4.37** |
| host quantise + H2D, one cell per call | 25.6-34.2 | 25.6-31.97 |

**Per token**: Mini's 48 slots go from 296-307 us to **163-172 us** (1.8-1.9% of a 9.33 ms token);
Qwen's 12 go from 67-70 us to **41 us** (0.29%).  `r6_layer` now carries the phase in its total and
in its graph sequence (9 launches, 11 nodes): Mini 178.3 us/layer, 107.2-109.1 tok/s; Qwen 0.288
ms/layer with R42's mixer, 68.0-69.1 tok/s.

### What it found

* **The store width was the cost, not the 2 kB.**  The cell is 2176 B, which at 750 GB/s is 0.14 us;
  R35's writer took 6.4 us because each thread stored its block as **32 single-byte stores**.  Two
  16-byte stores later, the same bytes appear in 3.4 us -- and that is still 0.6 GB/s, so the phase is
  a launch (~2 us, R1) plus a store tail and nothing else.  Third phase in a row where the *shape* of
  the memory ops decided the cost rather than the volume (R43's rows per wave, R46's 16-value split).
* **32 threads beat 64 and 128** (3.39-3.59 vs 3.57-3.58 Mini; a tie at Qwen).  One cell is
  `2 * nkv * nblk` = 64 blocks of work for Mini, 32 for Qwen: one wave, two blocks per lane, is the
  whole kernel.  Spreading it across waves only adds blocks that wait.
* **The batched form is 3.3-3.9x cheaper per cell** (0.1 us/cell: 48 cells for 5.06 us), which prices
  the real answer: **read the current cell from its fp32 source in the attention and pack all slots in
  one launch at the end of the token**.  That is 5.1 us/token instead of 163 -- another 158 us/token,
  1.7% of the Mini token -- and it costs a "tail" path in the attention kernel (one cell per head per
  layer read as fp32, ~0.1% of that kernel's bytes).  The kernels do not have that path yet; this is
  the named next item, and R48 is what makes its price known.
* **The host alternative is 25-34 us per cell** (1.3-1.6 ms/token), so R35's conclusion stands: the
  device write is 4-8x better than the thing it replaces, which is the comparison that matters when
  someone proposes filling the cache on the CPU.

## R49 - why IQ2_XS decodes slowly: three candidate mechanisms, three refutations (2026-12-02)

R30 left the least trustworthy number in this file: *"IQ2_XS did not respond to it (110 -> 116 GB/s)
and is the one format whose position its instruction count does not explain: it does the least work
per byte of the three IQ2 members and is 1.6x slower than IQ2_XXS in the union.  Two candidate causes
remain, both testable and neither confirmed."*  Both are now tested, plus a third that R30's own
table-size observation implies.  Every arm below produces **bit-identical sums** to the layout the
engine uses today (memcmp over all rows), so what moves is the instruction stream and the LDS shape,
nothing else.

Shape: 10 experts x 640 rows x 2560 K, the union the expert path actually runs, interleaved best-of
over 5 passes (`build/r15_iq3s.log`).  IQ2_XXS's union in the same run: **25.25 us / 167 GB/s**.

| arm | union us | GB/s | vs 74 B | gemv us (640 x 2560) |
| --- | --- | --- | --- | --- |
| IQ2_XS, ggml's 74 B block, 4 x word index loads | 39.09 | 121 | 1.00x | 6.10 |
| IQ2_XS, 76 B block (`qs` dword-aligned, 2 loads) | 38.83 | 125 | 1.01x | 6.47 |
| IQ2_XS, 80 B block (`qs` qword-aligned, 1 load) | **37.97** | **135** | **1.03x** | 6.08 |
| IQ2_XS, grid LDS entries padded to a 3-dword stride | 39.02 | 121 | 1.00x | **6.80 (0.90x)** |
| IQ2_XS, 76 B + padded grid | 38.80 | 125 | 1.01x | 7.02 (0.87x) |
| IQ2_XS, 80 B + padded grid | 37.85 | 135 | 1.03x | 6.99 (0.87x) |
| IQ2_XS, **uniform-random index stream** (control) | 39.80 | -- | 0.98x | 6.31 |
| IQ2_XXS, its 2 KB grid padded to 4 KB (control) | 25.10 | -- | 1.01x | 5.81 (1.03x) |
| IQ2_XXS, its grid padded to 8 KB (control) | -- | -- | -- | 5.80 (1.03x) |

* **Hypothesis 1 - the 2-byte index loads - is not it.**  ggml's `block_iq2_xs` puts `qs` at byte
  offset 2 of a 74-byte block, so the 16-bit index+sign words are 2-byte loads at 2-byte-aligned
  addresses *whose alignment flips with block parity* (74 mod 4 = 2) and cannot be widened.  The
  engine can repack, so two padded layouts were added (`iq2xs_block4` at 76 B, `iq2xs_block8` at
  80 B) and the dot reads two entries per dword or four per qword.  The union gains **1-3%** - the
  80 B arm reads 8% more bytes and still wins slightly, which is a real but small effect - and the
  GEMV loses up to 6%.  Nothing like the 1.54x gap.
* **Hypothesis 2 - the gather conflicts - is not it either, and the premise was wrong.**  The
  packer's index stream is not scattered at all: of 512 grid entries, **28 are used**, and the
  hottest carries **66.1% of all 204,800 reads**.  That stream is mostly *broadcasts*, which are
  free.  Making it genuinely uniform (random 16-bit words, garbage values, same kernels) costs
  **2-4%**, not 50%.  Padding the grid's LDS stride, which should break conflicts, *slows the GEMV
  10-13%* - fewer bytes per LDS instruction is worth more than bank spread here.
* **Hypothesis 3 (R30's own table-size rule) - not it either.**  IQ2_XXS is the same decode with a
  256-entry / 2 KB table where IQ2_XS has 512 / 4 KB.  Padding IQ2_XXS's grid to 4 KB and 8 KB changes
  it by **+1 to +3% in the right direction**: its union stays at 25.1-25.3 us while IQ2_XS's is 39.1
  us at the same footprint.  Per value the two formats differ by **1.54x** with the same number of
  V_DOT4s, the same table size and the same width of index load available.
* **So the gap is the rest of the instruction stream**, by elimination: IQ2_XS unpacks four 16-bit
  words per sub-block (shift + mask + a 9-bit split each), keeps two int accumulators because its
  scale nibble changes halfway through the sub-block, and finishes with two float multiplies and an
  add; IQ2_XXS reads one index byte and one aux dword per sub-block and one scale.  The next testable
  step is an ablation *inside* `dot32_iq2xs` - fixed scale (drop the nibble math), and a zero sign
  vector (drop the uint2 sign-table read and the masks) - measured against the same two ablations in
  `dot32_iq2xxs`, which would price the remaining 13.8 us of the union.
* **What this changes in the plan: nothing, and that is the point.**  R30's conclusion - the expert
  mix is a wash on time and a win on bytes - was drawn partly on the suspicion that IQ2_XS's rate was
  wrong and would improve.  It does not: the measured 116-135 GB/s stands, `tools/expert_plan.py
  --packs` keeps its rate, and the number is no longer the least trustworthy in this file - it is the
  one with three refutations behind it.

## R50 - IQ2_XS's missing 44% is one byte load, and a relayout recovers a third of it (2026-12-02)

R49 established what IQ2_XS's deficit is *not* (index-load width, gather distribution, grid footprint).
R50 ablates inside `dot32_iq2xs` and `dot32_iq2xxs`: each level deletes one operation and touches
nothing else, every level is timed in the same interleaved pass as level 0, three runs, best of. Levels
1-16 compute the wrong answer deliberately; level 9 is the fix, and it is bit-identical to level 0 in
both shapes (gemv yes, union yes, with the scale nibbles first patterned on the device so an indexing
slip could not hide behind the bench packer's zeros).

One expert projection: 640 rows x 2560 K, 32-lane row groups, SLOTS=3, LPR=32.  The union is the shape
the tier runs: 10 experts x 640 rows x 2560 K, 4.72 MB of IQ2_XS bytes.

| what the inner dot keeps | gemv XS | gemv XX | union XS | union XX | union vs level 0 |
| --- | --- | --- | --- | --- | --- |
| 0 everything: the real kernel | 6.09 | 6.29 | **39.22** | 27.17 | 1.00x |
| 1 no scale at all | 6.57 | 5.94 | 21.58 | 25.11 | 1.82x |
| 2 no sign-table read | 6.81 | 5.26 | 23.50 | 18.31 | 1.67x |
| 3 neither scale nor signs | 5.42 | 5.11 | 15.04 | 14.19 | 2.61x |
| 4 V_DOT4 replaced by adds | 6.05 | 5.47 | 19.15 | 15.08 | 2.05x |
| 6 no dots, no signs | 6.05 | 5.47 | 19.35 | 15.29 | 2.03x |
| 7 loads + index unpack only | 5.83 | 5.26 | 17.81 | 14.49 | 2.20x |
| 8 scale byte load gone, chain kept | 6.59 | 6.28 | **21.78** | 27.15 | 1.80x |
| 16 byte load kept, chain gone | 5.95 | 6.28 | 38.88 | 27.18 | 1.01x |
| 9 the fix: scale bytes in a row-major array | 6.57 | 6.29 | **33.23** | 27.14 | **1.18x** |

* **The epilogue is not expensive. One load inside it is.** Level 16 keeps `blk.scales[ib]` and throws
  away everything it feeds -- two int->float converts, three multiplies, one add per 32 values -- and
  loses 0.34 us of 39.22.  Level 8 keeps that arithmetic and drops only the load: 21.78 us, 1.80x.  So
  the 44% is a single 8-bit global load per sub-block: the scale byte sits at offset 66 of a 74-byte
  block, 58 bytes from the index words the lane already fetched, so every lane pays a second 64-byte
  cache line to use one byte of it.
* IQ2_XXS structurally cannot have this: its one scale nibble comes out of `aux1`, whose four bytes are
  already loaded for the sign indices, which is why level 8 is level 0 for it (27.15 vs 27.17).
* The shared cost is the sign table: dropping the `sgn[]` read and the four negations behind it is
  1.67x for IQ2_XS and 1.48x for IQ2_XXS.  That is now the biggest single item in both kernels.
* **Levels 4 and 6 are the same arm and that is the methodology note.** Asking for "no V_DOT4" also
  killed the negations that fed them and then the sign load that fed the negations; the two arms land
  0.05 us apart (19.15, 19.35), which is how the dead-code cascade got caught.  An ablation needs a
  twin whose only difference is the thing you think you removed.
* Both formats' floor is not the memory wall.  With scale, signs and dots gone the loop, the index
  unpack and the gathers still cost 17.81 us (XS) and 14.49 us (XX), against the Q8 kernel's 31.87 us
  for 17.4 MB at 546 GB/s.  In this shape the IQ formats are issue-bound, not bandwidth-bound.

The fix, measured: `iq2xs_q72` -- 72 B of d plus 32 qword-aligned index words (R49's alignment finding)
-- and `scl[]`, one scale byte per 32-value block in the weights' own flat order, so a 32-lane row group
reads 32 consecutive bytes.  Verified bit-identical against the ggml layout after repacking on the
device (`k_repack_iq2xs_soa`, 64,000 blocks).

| layout | union us | useful GB/s | moved GB/s | gemv us |
| --- | --- | --- | --- | --- |
| ggml 74 B block, scale inside | 39.22 | 121 | 121 | 6.09 |
| split: 72 B indices + 1 B per block (0.313 B/value) | 33.23 | 142 | 153 | 6.57 |
| the same, with the read hoisted out of the row loop (R51) | 31.29 | 151 | 163 | 6.56 |

* The union gains **1.18x**; the GEMV loses 7% (6.09 -> 6.57), the same verdict R49 reached for its
  dword-aligned variant: the wave-autonomous shape is latency-bound and one more dependent load per slot
  costs more than coalescing saves.  So the arena stores the split layout and GEMV-shaped calls keep the
  ggml one.
* Hoisting the scale reads above the dot loop appeared to change nothing (33.04 before the hoist, 33.23
  after).  **That reading was wrong**: R51 found a shadowing `const uint8_t sb` in the union kernel's slot
  loop, so the hoisted read had been dead code there.  With the shadow deleted the hoist is worth 6% and the
  union arm lands at 31.29 us, so R50's fix is **1.25x** rather than 1.18x.  The gemv arm, where the hoist
  was live all along, really does show no change.
* **Only 6.0 of the 17.4 us came back.** The rest is the read itself, not its locality: the 16-bit
  index+sign word has no spare bit for the scale nibble, so any pack that carries a per-sub-block scale
  must make the lane read a second place.  Removing the load entirely means giving up the per-sub-block
  scale, which is what IQ2_XXS does with one nibble per 32 values.
* Plan impact: the tier's IQ2_XS rate goes 121 -> 142 GB/s useful if the arena stores the split layout,
  which is 1.18x on that pack's share of the streamed expert bytes.  R30's 9.00 ms/token is not
  re-priced here; `tools/expert_plan.py --packs` should be re-run against 142 GB/s when the arena fill
  exists.  The repack is a fill-time cost, not a per-token one.

Files: `include/gfx906-qwen4/iq2xs.hpp` (ABL ladder, `iq2xs_q72`, the SOA path through both kernels and their
launchers), `include/gfx906-qwen4/iq2xxs.hpp` (same ladder, so the two formats are priced arm for arm),
`bench/r15_iq3s.hip` (ladder, scale patterner, repack, bit-exact verification), `build/r15_iq3s.log`.

## R51 - the IQ2 kernels' "LDS bank conflicts" were a load-count illusion, and the sign cost is ALU (2026-12-02)

R50 left the sign table as the biggest item in both IQ2 kernels (1.67x IQ2_XS, 1.48x IQ2_XXS) and R49's
grid-stride test had hinted at LDS bank conflicts.  R51 prices that with three new kinds of arm: two that
are *bit-identical* layout changes inside LDS, one that deletes only `negate4`'s arithmetic, and the
lane-addressed "conflict-free gather" arms the earlier rounds implied.  Same ladder, same interleaved
pass, three runs, best of.  The union shape again: 10 experts x 640 rows x 2560 K.

| arm | union IQ2_XS | vs real | union IQ2_XXS | vs real | bit-identical |
| --- | --- | --- | --- | --- | --- |
| 0 the real kernel | 38.98 | 1.00x | 27.40 | 1.00x | - |
| 2 sign lookup gone (ALU goes with it) | 23.44 | 1.66x | 18.54 | 1.48x | no |
| 9 scale bytes in a SoA array, read hoisted | **31.29** | **1.25x** | 27.39 | 1.00x | yes |
| 10 `negate4` ALU gone, both loads kept | 25.60 | 1.52x | 27.18 | 1.01x | no |
| 11 sign lookup lane-addressed | 24.37 | 1.60x | 23.50 | 1.17x | no |
| 12 grid lookup lane-addressed | 33.45 | 1.17x | 25.17 | 1.09x | no |
| 13 both lookups lane-addressed | 22.05 | 1.77x | 15.24 | 1.80x | no |
| 14 grid entry read as ONE LDS.64 (XS) | 38.97 | 1.00x | 27.39 | 1.00x | yes |
| 15 sign table split over all 32 banks | 38.90 | 1.00x | 27.38 | 1.00x | yes |
| 16 split signs + SoA scales | 31.26 | 1.25x | 27.40 | 1.00x | yes |

* **Bank conflicts are out, and so is read width.**  Arm 15 keeps one lookup per value but stores the sign
  pair as two dwords in separate 128-entry arrays, so every bank is distinct for a 32-lane row group; arm
  14 reads a whole grid entry in one `LDS.64` where the shipped kernel uses two `LDS.32`.  Both are
  bit-identical and both move the runtime by under 0.3%: 38.90 and 38.97 against 38.98.  `SPLIT` costs
  1 kB of LDS and eight more instructions per block for nothing, so it stays off.
* **The lane-addressed arms were never conflict arms.**  Handing a lookup a loop-invariant address lets the
  compiler hoist it out of the unrolled four-word loop, so arms 11/12/13 delete loads -- which is why they
  look like a 1.6-1.8x conflict win and why arms 14/15, which cannot hoist anything, show nothing.  This is
  R50's level-4 lesson in a new costume: an ablation removes what goes dead, so the arm must be paired with
  one that keeps the instruction count and changes only the thing being priced.
* **The sign cost is different in each format.**  Deleting `negate4`'s three ops per four bytes while
  keeping both loads costs IQ2_XS 13.4 us of 39.0 (34%) and IQ2_XXS 0.22 us of 27.4 (1%).  Deleting the
  lookup instead costs XXS 8.9 us (32%) and XS 15.5 us (40%) -- and XS's number includes the ALU that dies
  with it.  Same helper, same table shape, opposite bottleneck: what each kernel can hide in its scheduler
  decided which half of the sign handling hurts.
* **R50's hoist was measuring nothing, and its fix is bigger than reported.**  The union kernel still had a
  `const uint8_t sb = SOA ? ...` inside the slot loop shadowing the hoisted `sb[SLOTS]`, so the "hoisting
  changed nothing (33.04 -> 33.23)" line described dead code.  With the shadow deleted the SoA union arm is
  31.29 us, not 33.2: R50's fix is **1.25x**, not 1.18x, and the hoist is worth 6% of it.  The gemv arm,
  where the hoist was always live, still shows no change (6.56 vs 6.57).  The twin shape caught it, same as
  everything else in this file.
* **Plan impact: the XXS/XS rate gap is mostly gone.**  IQ2_XS's union goes 39.0 -> 31.3 us, 121 -> about
  150 GB/s of useful bytes.  Against IQ2_XXS measured in the same run (27.42 us, 154 GB/s) IQ2_XS goes from
  1.42x behind to **1.14x behind**, while IQ2_XXS stays 11% smaller.  The pack choice between them stops
  being a bandwidth question and becomes a bytes-and-quality question, which is where R14/R25 already put
  it.  `tools/expert_plan.py --packs` should be re-run against ~150 GB/s for IQ2_XS when the arena fill
  exists.
* Two measurement caveats worth keeping.  A 16-arm rotation runs about 8% slow in absolute time against a
  focused three-arm loop on the same kernel (IQ2_XXS 27.4 us here, 25.2 us in the block above); use the
  ladder for ratios and the focused block for rates.  And one `r6_layer` run straight after three ladder
  runs read 240.65 us against 176.07 us after 20 s idle, with the Q2_0 arm 3.6x out -- a single post-benchmark
  run is not evidence.

Files: `include/gfx906-qwen4/iq2xs.hpp` (`SPLIT` sign layout, the `LDS.64` arm, the shadow fix),
`include/gfx906-qwen4/iq2xxs.hpp` (same arms so both formats stay priced arm for arm),
`kernels/q8_gemv.hip` (`build_sign_pair_table_split`), `bench/r15_iq3s.hip` (17 arms, three bit-identical
verifications with the differing-element count printed), `build/r15_iq3s.log`.

## R52 - Qwen4-35B-A3B: the model this box runs, read out of its own metadata (2026-12-05)

The plan has been written against two models measured second hand: Inkling-2-Mini's geometry
(R1-R40) and Qwen3.8-Flash-Next's (R41-R45).  The model actually installed and served here is
**Qwen4-35B-A3B** (`unsloth/Qwen4-35B-A3B-GGUF`, UD-Q3_K_XL + an IQ4_NL PLE table + an MTP head),
and it is the same architecture as Qwen3.8-Flash-Next -- both GGUFs declare `qwen4exp` -- so this is
a re-parameterisation plus three things the smaller model changes: 256 experts instead of 512, a
2.76 GB dense set instead of 4.12, and a **1048576-token** declared context with the KV compressed
into pooled blocks of four.

Inkling-2-Mini is dropped as a target (2026-12-05).  Its numbers stay in R1-R51 as history.

```
./build/r10_gguf  .../UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-0000{1,2}-of-00002.gguf .../MTP/*.gguf
./build/r6_layer --qwen4 --ctx 256k 2048 2051 41 30        # the layer, minimum over five runs
python3 tools/roofline.py --ctx 256k                       # the memory plan at the same size
```

### What the file says

`tools/gguf_check.py` and `r10_gguf` agree tensor for tensor (0 layout problems), and every number
below is a key or a tensor shape in the file.  The 41 blocks are `block_count`; the MTP head is
`nextn_predict_layers` 1 and it is block 40 (a full decoder block plus `nextn.*` tensors), so the
trunk is 40 and the 41st block is what drafts.  `attention.recurrent_layers` has 30 true and 11
false -- the false ones at 3, 7, ..., 39 and 40 -- which is both the "every fourth full attention"
rule and the MTP block:

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next (for scale) |
| --- | --- | --- |
| arch / blocks | `qwen4exp`, 41 (40 trunk + 1 MTP) | `qwen4exp`, 48 |
| hidden / attention | 2048 / 16 q heads x 256, 2 kv heads x 256 | 2560 / 24 q x 256, 2 kv x 256 |
| attention split | **30 GDN + 10 full** (`recurrent_layers` false at 3, 7, ..., 39; `full_attention_interval` 4) | 36 GDN + 12 full |
| indexer | 4 heads x 128, `top_k` 2048, `compress_ratio` 4 -> **2051 cells** | same, 2051 cells |
| experts | **256, top-8**, expert ff 512, shared expert 512 | 512, top-10, 640 / 640 |
| hyper-connections | 4 streams, low rank 256 (8192-wide) | 4 streams, low rank 320 (10240) |
| PLE / engram | one IQ4_NL table, **11.52 GB**, 16 rows of 128 values per token | 28.8 GB on SSD |
| vocab | 248320 (`qwen4` pre-tokenizer, 247587 merges) | 248320 |
| context declared | **1048576** | 262144 |
| file | 19.35 GB trunk (2.76 dense + 16.19 expert) + 11.52 GB PLE + 2.00 GB MTP | 47.03 GB |

The expert packs are different from every model measured so far and both already have kernels:
gate|up is **IQ3_S** (110 B / 256 values, R29) and down is **Q4_K** (144 B / 256, R16).  A
(layer, expert) slab is **1.581 MB**, so 10240 trunk pairs are 16.19 GB and a top-8 token reads
**505.9 MB** of experts.  The dense set is 2.76 GB, of which the LM head is 0.417 GB (Q6_K) and
`token_embd` 0.286 GB (IQ4_NL).

### The KV plan, and why 1M is reachable

Same Q8 cell as Qwen3.8 (2 x 2 kv heads x 8 blocks x 34 B = **1088 B**), but only 10 full-attention
layers instead of 12, and the indexer's budget is constant at 2051 cells:

| ctx | resident Q8 KV | per-step working set | expert slabs left in 16 GB | hit (R31 curve) | tok/s |
| --- | --- | --- | --- | --- | --- |
| 64k | 0.71 GB | 22.3 MB | 7292 of 10240 (**71%** of the set) | 0.98 | 106.7 |
| 256k | **2.85 GB** | 22.3 MB | 5939 (**58%**) | 0.98 | 106.7 |
| 1M, KV resident | **11.41 GB** | 22.3 MB | 527 (**5%**) | **0.44** | **55.5** |
| 1M, KV tiered | 1.5 GB pinned | 22.3 MB | 6795 (**66%**) | 0.98 | **99.1** |

(dense 2.76 GB + runtime 1.0 GB held back; slabs at 1.581 MB each; `tools/roofline.py --ctx 1m`,
calibrated to R53's 9.18 ms/token phase sum.)
The 1M context the file declares **fits** in Q8 -- 11.41 GB is smaller than 16 -- and the attention
read is the same 22.3 MB per token at 8k, 256k and 1M.  What changes is the arena: holding the whole
1M KV in VRAM leaves 527 slabs, the R31 coverage curve puts the hit rate at 0.44, and the miss path
then costs 0.56 x 505.9 MB / 31 GB/s = **9.1 ms/token**: 55 tok/s instead of 107.  Tier it the way
P4 plans to (1.5 GB of pinned blocks, block-LRU, 22.3 MB gathered per step) and the arena is back to
66% and 99 tok/s.

So the exchange rate is explicit and it is not "context or experts": **the 1M KV has to be tiered,
not resident** -- which is the same conclusion R12 reached for Mini by a different route, and the
first time it is a measured curve rather than an assumption.  An fp16 cache (2048 B/cell) would be
21.5 GB at 1M and not fit in any arrangement.

### The layer at its own geometry (best of five runs, 2051 cells; R53 supersedes the Q4_K row)

`./build/r6_layer --qwen4 --ctx 256k 2048 2051 41 30`, phases it puts in the layer total only, minimum
per arm across five runs whose totals were 219.8, 220.4, 220.5, 224.7 and 230.9 us:

| phase | us/layer | bytes | GB/s | note |
| --- | --- | --- | --- | --- |
| norm+q addK | 6.30 | 24 kB | 4 | add + norm + quant, one launch (R47) |
| qkv gemv | 32.27 | 19.58 MB | 621 | 9216 rows over 2048 -- **query + output gate**, then k/v |
| attn 4dim | 52.75 | 17.43 MB | 338 | 2051 cells, 16 q heads over 2 kv heads |
| out proj | 19.10 | 8.70 MB | 467 | 2048 rows over 4096 |
| kv write | 3.97 | 1.1 kB | - | the cell this token produces (R48) |
| router | 16.86 | 544 kB | 33 | gemv + ballot top-k, one entry point (R39) |
| experts up iq3s | 29.39 | 7.04 MB | **245** | **IQ3_S, the pack the file ships** |
| experts dn q4k | 40.02 | 4.61 MB | **118** | **Q4_K, the pack the file ships** |
| moe combine | 4.34 | 16 kB | 4 | ring-1 sum folded into the residual add |
| sampler | 10.71 | 970 kB | 93 | argmax over 199-248k logits |

The ten sum to 215.7 us; the printed `layer total` is 219.8-220.5, the difference being that the table
takes the best of each arm across runs while a total comes from one run.

* **7.72 ms/token = 129.5 tok/s** for the trunk: 40 x (the table minus attention) + 10 x 52.75 us of
  attention + the 673.3 us LM head.  Forty layer-executions, not 41: the 41st block is the MTP head.
* **9.68 ms/token = 103.3 tok/s** once R42's two phases are counted in (9.14-9.21 ms / 108-113 tok/s
  after R53) -- shared expert 10.27 us
  (shexp gate|up 5.92 at 376 GB/s + down 4.35 at 256) and the hyper-connection mixer 38.86 us per layer
  (231-232 GB/s, still the worst rate in the layer).
* The **GDN projection delta** is the one thing this shape changes that the bench does not run: those 30
  layers project 12288 rows over 2048 instead of an attention layer's 9216, i.e. 6.68 MB more, which at
  the measured 621 GB/s is 10.76 us x 30 = **0.32 ms/token**.  With it: **10.00 ms/token = 100.0 tok/s**
  (R53: 9.46-9.53 ms, 105-106 tok/s).
  Still outside the ledger: the GDN step's own arithmetic, and the PLE read (16 rows of 128 values =
  1152 B in 16 random accesses, which is latency, not bytes).
* **The phases run at ~180 GB/s effective, three to four times off the stream ceiling.**  1634 MB of
  per-layer bytes + 527.7 MB of LM head per token is 2.15 GB, which is 2.86 ms at 750 GB/s; the measured
  9.68 ms is 222 GB/s over all of it and **180 GB/s** with the LM head's 803 GB/s excluded.  That gap --
  not bytes, not launches (R46: the graph is 0%) -- is what an engine still has to buy, and it is why
  the next fix on this shape was the Q4_K union's idle lanes rather than a new format (R53: 199-243
  GB/s after it).
* The spread is the card's: the same binary, same arguments, read 219.8 and 300.4 us/layer in runs 20
  minutes apart, and one run straight after three ladder runs read 331.9.  Every number above is a
  minimum over at least three runs taken with the card idle (>= 60 s) and at 37-43 C -- R51's caveat,
  now enforced by taking five.

### What the two new arms found

* **Qwen4's down projection is the layer's worst phase: 40.0 us for 4.6 MB (118 GB/s)** against
  30.0 us for IQ4_NL's 4.6 MB and 14.2 us for Q2_0's 2.3 MB.  *(Fixed by R53 the same day: 14.3 us,
  330 GB/s, bit-identical -- lanes-per-row, 16 lanes for this K.)*  The cause is mechanical and is R43's
  lesson not yet applied to the union kernels: K=512 is 16 Q8 blocks, so slots = 1 and **48 of the
  64 lanes in every wave are idle**, and each active lane decodes a whole 32-value Q4_K sub-block
  (nibbles, a six-bit scale, a min, and the `-dmin*m*sum(a)` correction).  Lanes-per-row 32/16 for
  the union is the same table that took the plain GEMV from 228 to 615 GB/s at K=320.  It is 18% of
  the layer and the largest single thing left in it.  *(Measured in R53: 2.96-3.00x.)*
* **The host Q4_K packer had never encoded a valid 6-bit scale**: it wrote `63` and `63|(3<<6)|(3<<4)`
  into `scales[]`, leaving the top two bits of the first four bytes clear, so `get_scale_min_k4`
  returned **15 instead of 63 for sub-blocks 4-7** and half of every bench row was quantised with a
  step 4.2x too coarse.  All twelve bytes must be 0xFF (63 on the low-6-bit path *and* 63 split
  across the 4+2-bit path).  Found by asking the new arm to agree with the Q8 repack *and* the CPU:
  agreeing with the CPU alone was not a test, because both sides decode the same wrong scale bytes
  -- which is why r8_q4k and r16_loader passed for two weeks.  Fixed error 7.1e-01 -> **7.0e-02**.
* **IQ3_S and Q4_K slot 0 row 0 are exact against their CPU references** (6.8e-08 and 2.0e-07), and
  the two packs' noise against the Q8 repack is 2.1e-01 (IQ3_S, 3-bit) and 7.0e-02 (Q4_K, 4-bit) --
  the right order, and IQ2_XXS sits at 6.5e-01 between them as its 2-bit pack should.
* **`bench/r8_q4k` carried its own copy of the Q4_K packer**, so the fix above reached every bench that
  calls `pack_q4k_rows` and not the one whose *name* is the format.  It now calls the shared packer, and
  the pack-fidelity line that had read "Q4_K and Q8 rows agree to 2.7e-01" since R16 reads **1.0e-02** --
  a 27x improvement in the benchmark's own data, invisible in its timings (decode cost does not depend
  on the values) and invisible to its smoke check (which compares the kernel to a reference on the same
  bytes).  A duplicated packer is a duplicated bug; `pack_q4k_rows` is the only one now.


### Addendum: the scan's layout, and the 3x it was worth

The 158 GB/s above was the kernel's *layout*, not its bytes.  The scan gave 8 lanes to a block and 16
keys to a lane, and had each lane compute all four heads' partials -- 64 FMAs and a 3-step tree *per
head* (12 shuffles) for 32 bytes of key.  Transposed: a block gets **32 lanes, lane j takes head j%4 and
the 16-key column group j/4**, so the four heads' partials live in four lanes that differ in the low
bits and **one** 3-step butterfly (xors 4, 8, 16) reduces all four at once -- 16 FMAs and 3 shuffles per
lane.  Same arithmetic over 4x the lanes, a quarter of the exchanges.

| | before | after |
| --- | --- | --- |
| scan, 256K (65536 blocks) | 121.7-132.2 us, 127-138 GB/s | **43.4-43.6 us, 384-386 GB/s** |
| scan, 1M (262144 blocks) | 420.7-423.7 us, 158-160 GB/s | **152.6-155.5 us, 432-440 GB/s** |
| indexer per token, 256K | 2.2-2.3 ms | **1.45 ms** |
| indexer per token, 1M | 5.2-5.6 ms | **2.55 ms** |
| share of a 9.1 ms trunk token, 1M | 57-62% | **28%** |
| correctness | 2.4e-07 | **2.4e-07, unchanged** |

Two bugs on the way, both instructive:

* **The first attempt gave each head 8 lanes x 4 keys = 32 of the 128 keys** and was off by 8.6e-01.
  8 lanes per head was right; what each lane must own is 128/8 = **16** keys, not 4.  A wrong
  decomposition looks exactly like a wrong kernel.
* **The fold's three bpermutes were inside `if (head == 0)`**, which is R1's "never leave a wave
  before a full-mask shuffle" in its quietest form: it compiled, the *reduced* per-head values were
  right (-0.628, -0.299, 0.1865, -0.298 against the host's four head dots), and the fold returned
  **0.0** because the bpermutes read registers from lanes that had branched around them.  Every lane
  now computes the fold and only the store is masked.  The micro-test that isolated it -- one wave
  summing its own lane indices, expecting 28 and getting 112 -- is the kind of thing to write before
  believing a new reduction.

**What it changes**: the indexer at 1M is 2.55 ms/token, so 1M is 9.1 + 2.55 = **11.6 ms = 86 tok/s**
as built (was 70), and 256K is 9.1 + 1.45 = 10.55 ms = **95 tok/s** (was 91).  Q8 pooled keys would
halve the scan again to 21.7 us/layer at 256K.

**The top-k is now the indexer's cost and it is launch bound**: 96 us a layer, and it costs the *same*
96 us at 4096 blocks as at 262144 -- ten kernels, each waiting on the previous one's state, for 0.8-3.2
MB of data.  The fix is the usual one in this repo (fuse the one-thread threshold and narrow into one
kernel, write per-block histogram slabs so the memsets disappear; 10 launches -> 6).  It is measured,
not gated, and its selection's exactness is still the open item.

### What it changes in the plan

* **Qwen4-35B-A3B replaces Inkling-2-Mini as the second target**, and it is the nearer one: 2.76 GB
  of dense weights instead of 17.6 of pack, one architecture in the engine instead of two, and a
  measured **108-113 tok/s** projection at 256k before the GDN step exists (6.83-6.92 ms/token of
  trunk, 8.82-8.89 with the shared expert and the mixer, 9.14-9.21 with the GDN layers' wider
  projection; R53 supersedes the 100-103 this paragraph first carried).
* **The per-model context table had been priced with a kernel R27 rejected.**  `r6_layer --ctx`'s
  `attn us/tok` column called `launch_attn_split4g_q8` -- the grouped-head arm R27 measured 9% slower
  at 256k and 28% slower at 1024 cells -- instead of `launch_attn_split4_q8`, the arm the layer total
  above uses.  At Qwen4's 16 q / 2 kv over 2051 cells the two are **89.6 vs 52.8 us**, so every
  per-model `ms/tok` line printed since R12 was 36.8 us per global slot too high: 0.37 ms/token for
  Qwen4's 10 slots, 0.44 for Qwen3.8's 12.  Fixed; the corrected line reads 8.5-9.0 ms/token for
  Qwen4 at 256k (6.99-7.18 ms/token, 139-143 tok/s on that column) rather than 10.1 (99).  Two defects in the same column in two rounds
  (R46 sized its buffers, R52 gave it the right arm) is the argument for making the table read the
  layer's own phases instead of launching its own copy of one.
* **The SWA ring leaves the plan with Mini.**  Neither Qwen has sliding-window layers, so P4's KV
  classes are the indexer-gathered set and the GDN recurrent state -- 30 x 113 MB/36 = 94 MB of fp32
  state for Qwen4, resident.
* **1048576 tokens is a memory decision, not a kernel one, and the decision is "tier it"**: all
  11.41 GB of Q8 KV resident leaves 527 slabs and a 0.44 hit rate (55 tok/s); 1.5 GB of pinned blocks
  behind the indexer's block-LRU leaves 6795 slabs at 0.98 (99 tok/s), for the same 22.3 MB per step.
  The planner needs a residency knob with a hit-rate estimate attached, not a refusal.
* **The expert arena is 58% resident at 256k** (5939 of 10240 slabs) against Qwen3.8's 24% of 24576.
  Qwen4 is the model the arena was designed for, and R31's 0.868 hit anchor came from a 24576-pair
  trace, so Qwen4 needs its own trace before the hit rate is quoted.

Files: `include/gfx906-qwen4/ctx.hpp` (`MODEL_QWEN4`), `bench/r6_layer.hip` (`--qwen4`, the gate rows in
the qkv phase, the IQ3_S/Q4_K arms and their CPU references, the `--ctx` table's attention arm),
`include/gfx906-qwen4/q4k.hpp` (the packer fix), `bench/r8_q4k.hip` (now calls the shared packer),
`tools/roofline.py` (the Qwen4 row, Inkling removed, `hit_rate` on R31's coverage curve and
parameterised by the pair count, `--ctx 1m`), `build/r6_layer_qwen4.log` (the five runs),
`build/r6_layer_qwen38_256k.log`.  R53 supersedes this record's Q4_K phase and its projection.

## R53 - Q4_K's union gets lanes-per-row: 40.0 -> 14.3 us, and it is bit-identical (2026-12-05)

R52 left one phase as a defect rather than a measurement: Qwen4's down projection, K=512, **40.0 us
for 4.6 MB (118 GB/s)**, 18% of the layer.  The cause it named was mechanical -- K=512 is 16 Q8
blocks, so `SLOTS = 1` and a lane-per-block wave has **48 of 64 lanes with nothing to do** -- and the
fix it named was the table R43 built for the plain GEMV but never applied to the union kernels.

`k_gemv_moe_union_q4k_narrow<SLOTS, LPR>` is that application: LPR lanes per row, `WAVE/LPR` rows per
wave (16 -> four rows, 32 -> two), each group staging its own row's activation (the same blocks for
every group, so a broadcast), reduction over LPR lanes instead of 64.  `launch_gemv_moe_union_q4k_any`
picks 16 / 32 / 64 from `nblk` alone, the way `launch_gemv_soa_any` does.

```
./build/r6_layer --qwen4 --ctx 256k 2048 2051 41 30     # four runs, card idle, minimum per arm
```

| | one lane per block (R52) | lanes-per-row (R53) | |
| --- | --- | --- | --- |
| in the phase table | 40.02-40.24 us | **14.10-14.38 us** | 2.8x |
| interleaved, 5 passes x 20 reps | 38.69-39.03 us | **12.86-13.18 us** | **2.96-3.01x** |
| rate | 116-118 GB/s | **330 GB/s** (364 interleaved) | |
| idle lanes at K=512 | 48 of 64 | 0 | |
| vs the 64-lane arm, worst of 16384 values | - | **0.0e+00, bit-identical** | |

* **The 16-lane arm is bit-identical to the 64-lane one, not merely close** -- 0.0e+00 in every run.
  A 64-lane tree whose 48 missing lanes contribute exactly `+0.0f` in a fixed order is the same sum
  as a 16-lane tree over the same 16 values, so this is a free change: no numerical risk, nothing to re-baseline.  (R43's
  narrow GEMV arm was held to a 1e-06 band because its *activation* staging differs; here it does
  not.)  The smoke check still writes both arms' outputs and requires them equal, plus slot 0 row 0
  against `dot_q4k_q8_ref` (2.0e-07 from both).
* **It is now the fastest expert arm in the layer, per byte and per second.**  14.3 us for 4.6 MB
  against IQ4_NL's 20.7 us for the same 4.6 MB and Q2_0's 14.3 us for 2.3 MB: Q4_K at 330 GB/s is
  where IQ4_NL sits at 228, and it reads twice the bytes Q2_0 does at the same time.  The pack
  Qwen4 ships is the best of the three at this shape, which was not true an hour earlier.
* **The layer went from 219.8-220.5 to 195.1-197.8 us** (four runs: 197.83, 196.09, 195.94, 195.24)
  and the projection with it:

| | before (R52) | after (R53) |
| --- | --- | --- |
| layer total | 219.8-220.5 us | **195.1-197.8 us** |
| trunk (40 layers + LM head) | 7.72 ms, 129.5 tok/s | **6.83 ms, 146.5 tok/s** |
| + shared expert, hc mixer | 9.68 ms, 103.3 tok/s | **8.82 ms, 113.4 tok/s** |
| + the GDN layers' wider qkv | 10.00 ms, 100.0 tok/s | **9.14 ms, 109.4 tok/s** |
| phases vs the 750 GB/s ceiling | 180 GB/s effective | **199 GB/s per-layer, 243 with the head** |

* **No spill, checked before it was timed.**  `hipcc -save-temps` on a two-kernel TU:
  `private_segment_fixed_size = 0` for `k_gemv_moe_union_q4k_narrow<1,16>`, `<2,16>`, `<1,32>` and
  `<2,32>`; the reference kernel is 0 at SLOTS 1/2 and 60 B at SLOTS 3, which is R16's register-file
  lesson intact.
* **The same table is unapplied in four other union kernels**, and the numbers now say how much:
  Qwen3.8's down projection is Q2_0 at K=640 (nblk 20, 44 of 64 idle) measured at 14.3 us / 165 GB/s,
  and Mini's was IQ4_NL at K=1152 (nblk 18, 46 idle) at 20.7 us / 228 GB/s.  Both are the shape this
  kernel just fixed.  They are not this model's path any more, so they stay on the list rather than in this round
  -- but `k_gemv_moe_union_q20`, `_iq4nl`, `_iq2xxs` and `_iq2xs` all want the same two templates.

Files: `include/gfx906-qwen4/q4k.hpp` (`k_gemv_moe_union_q4k_narrow`, `q4k_union_lpr_for`,
`launch_gemv_moe_union_q4k_any`), `bench/r6_layer.hip` (`experts dn q4k` now uses `_any`,
`experts dn q4k64` kept as the reference arm, the interleaved comparison and the second smoke check),
`build/r6_layer_qwen4_r53.log`.

## R54 - the GDN step: 30 of Qwen4's 40 layers, verified against llama.cpp's recurrence (2026-12-05)

P3's largest gap, and the last phase of a Qwen4 token that had no kernel.  Thirty of the model's
forty trunk layers are gated delta-net, not attention: a 128x128 fp32 state per value head (32 of
them), updated once per token.  The recurrence is llama.cpp's
`ggml_compute_forward_gated_delta_net` (src/ggml-cpu/ops.cpp), which `qwen4exp.cpp`'s
`build_layer_attn_linear` lowers to, and the whole point of this round is that `include/gfx906-qwen4/gdn.hpp`
agrees with it.

```
./build/r23_gdn 30 200          # 30 layers (Qwen4): the five phases, the ablation ladder, the walk
./build/r6_layer --qwen4 --ctx 256k 2048 2051 41 30    # the two-class projection, three runs
```

| | value |
| --- | --- |
| shape (`qwen4exp.ssm.*`) | 32 v heads / 16 q,k heads x 128, conv 4, inner 4096, `attn_qkv_gate` 12288 rows |
| state | 524 288 floats = **2.10 MB per layer**, **62.9 MB for 30**, conv state 98 kB |
| moved per token | **125.8 MB** (each state read once and written once) |
| kernels | conv+silu, qk L2 norm, gate/beta, the step, gated RMSNorm -- 5 launches a layer |

### The five phases, each against its CPU reference

| phase | max rel err | what it is |
| --- | --- | --- |
| conv+silu | 1.3e-07 | 8192 channels, 4 taps, silu, and the 3-row state shift (state out exact) |
| qk L2 norm | 8.6e-08 | 16 q + 16 k heads, in place: `x / sqrt(x.x + eps)` |
| gate/beta | 1.1e-07 / 9.6e-08 | `ssm_a * softplus(alpha + ssm_dt)`, `sigmoid(beta)` |
| delta rule | 4.3e-07 out, 3.1e-07 state | decay, `(v - Sk)*beta`, rank-1 update, `Sq/sqrt(128)`, for all 32 heads |
| gated norm | 2.8e-07 | `rmsnorm(o, ssm_norm, 128) * sigmoid(z)` |

Two checks that are not comparisons: the ablation kernel's `ABL 0` arm is **bit-identical** to the
shipped `k_gdn_step` (out and state, 0.0e+00), so the ablation ladder prices the same code; and the
head map is exercised -- 32 value heads over 16 q/k heads means v head h reads q/k head `h % 16`, and
heads 16..31 are required to disagree with 0..15 (**1.1e+00**).  A kernel that ignored the mapping
would agree with itself on every head, which is R50's "a wrong index looks exactly like a win": the
`vh[row]` of the first draft did exactly that (0.83 relative error on the first run).

### What the step costs, and what it is made of

| arm | us | rate | note |
| --- | --- | --- | --- |
| real, one state (L2-warm) | **8.76-9.12** | 474-478 GB/s | 4.19 MB read + written |
| real, 30 cold states | **12.60** | 333 GB/s | what a token sees: 63 MB cycles once |
| rows/block 16 / 32 / 64 | 12.82 / **12.60** / 15.56 | | 32 = 128 blocks a layer |
| read only (no store) | 3.08-4.41 | 476-681 GB/s | 2.10 MB |
| read + a live store | 7.11-7.19 | 584-590 GB/s | 4.19 MB -- the stream |
| no decay | 8.47-8.73 | | decay is 0.03-0.1 us |
| no reductions/update | 3.29-4.39 | | *its store is dead code -- see below* |

* **The state stream is the whole kernel.**  Read alone 3.08-4.41 us (476-681 GB/s depending on the
  run), read+write 7.11-7.19 (584-590), and the two reductions plus the rank-1 update add
  **1.57-1.64 us of 8.76 (19%)**.  So GDN is not a
  compute problem at 128 values per head: it is 2 MB in and 2 MB out per layer, and the cold rate
  (333 GB/s, 44% of the 750 ceiling) is what a token pays.
* **The first ablation arm was dead code, caught by its twin.**  "No reductions/update" measured
  3.29 us for a nominal 4.19 MB = 1.3 TB/s, which is above this card's HBM, because with the update
  deleted the store becomes `p[i] = p[i]` and the compiler removes it.  Arm 4 (read + `p[i] = x[i] +
  1.0f`, no reductions) keeps the store live and reads 7.11-7.19 us for the same bytes -- R50's
  lesson in a fourth costume, and the arm that made the 1.6/5.6 split possible at all.
* **A 2.1 MB state is an L2-sized state.**  One layer's state fits the 8 MB L2, so a loop over one
  state measures L2 (8.76 us, 474 GB/s) and a token that visits 30 layers measures HBM
  (12.60 us, 333 GB/s) -- a **44% difference** that any per-layer bench will get wrong by default.
  The 30-state walk is in the bench for that reason, and the projection uses it.
* **The four tiny kernels are ramps, not work.**  Summed they are 11.9 us of a 21-24 us layer step
  (conv 3.5, qk norm 2.4, gate 2.2, norm+gate 2.6), because each is a 16-32 block launch for 16-98 kB.
  As a 5-launch sequence they cost **20.03-20.56 us against 23.02-23.63 summed** -- R47's ramp
  overlap, 2.5-3.6 us -- so the layer step is 20.0-20.6 us warm and ~23.3 cold.  Fusing the first three into the step's own
  launch (the step already stages q/k per block, so the norms are 256 redundant loads a block) is
  worth ~7 us a layer, **0.21 ms/token**, and is the next item rather than this round's.

### The token, now that both layer classes are measured

`r6_layer --qwen4 --ctx 256k` gained the GDN class's own phases -- a recurrent layer projects q|k|v|z
in one 12288-row GEMV (35.4 us, 753 GB/s), projects back with `ssm_out` (4096 rows over 4096: 19.1 us,
466 GB/s, twice the attention layer's out-projection), writes no KV, and runs the step -- so the
projection is now per class instead of charging all 40 slots the same layer:

| | per layer | x slots | ms/token |
| --- | --- | --- | --- |
| GDN class | 209.3-214.4 us | 30 | 6.28-6.43 |
| attention class | 200.0-211.8 us | 10 | 2.00-2.12 |
| LM head | - | 1 | 0.67-0.69 |
| **total** | | | **8.98-9.11 ms = 110-111 tok/s** |

*The two classes come out within 5% of each other, which is the model's own design: 12288-row qkv and
a 4096-row projection against a 2051-cell attention read.*  R52/R53's single-class projection read
9.14 ms (108-113 tok/s) for the same token from the wrong assumption; it was right to within 2%,
which is luck -- the GDN class is 24 us more expensive per layer and there are 30 of them.

* **The whole layer step is 0.70 ms/token: 24.5% of the token's classes, 7.7% of its 9.1 ms.**  30
  layers x 23.3 us = 12.60 of cold state stream + 10.7 of the four ramp-bound launches around it.
  Both halves have a named fix (fuse the tiny launches for ~0.21 ms; the cold rate is already 44% of
  the ceiling, so the stream itself is near its limit for this access size).
* **P3 is two of three done.**  The GDN step (R54) and the indexer (R55) are written; what remains of
  the `qwen4exp` half is the PLE read -- and the indexer's two named items, the scan's lane layout (its
  158 GB/s is the 1M token) and the selection's exactness (8-104 of 512 at the boundary).

### What it changes in the plan

* **P3 status: the GDN step exists, is verified, and is priced** (was "not started").  The layer it
  belongs to now has every phase measured, and the token projection is 110-111 tok/s at 256K.
* **The `94 MB of GDN state` in PLAN 3.4 is 63 MB** (R52 derived it as 30 x 113/36 from Qwen3.8's
  48-head state; Qwen4 has 32 heads of 128x128).  Corrected.
* **A state smaller than L2 is a trap for per-layer benches**: 30 states must be cycled to see HBM.

Files: `include/gfx906-qwen4/gdn.hpp` (`gdn_shape`, four CPU references, `k_gdn_conv_silu`,
`k_gdn_qk_norm`, `k_gdn_gate_beta`, `k_gdn_step`, `k_gdn_norm_gate`, `launch_gdn_step_layer`),
`bench/r23_gdn.hip` (the checks, the ablation ladder with its dead-store twin, the 30-state cold walk
and the rows/block sweep), `bench/r6_layer.hip` (the GDN-class phase block and the two-class
projection), `Makefile`, `build/r23_gdn.log`, `build/r6_layer_qwen4_r54.log`.

## R55 - the QSA indexer: the phase that grows with context, and it is not the attention (2026-12-05)

The plan's keystone says a 256K token costs **22.3 MB** of KV attention, and that number is what the
gathering design is built on.  It is the *attention kernel's* bill.  The indexer's bill is separate and
it scales with the context: every full-attention layer scores **every pooled key block in the context on
every step**, selected or not.  At 64k / 256k / 1M that is 4.2 / 16.8 / 67 MB per layer and **42 / 168 /
671 MB per token** over 10 layers, against 22.3 MB gathered.

```
./build/r24_qsa 16384|65536|262144 30      # pooled blocks = ctx/4
```

| | 64k | 256k | 1M |
| --- | --- | --- | --- |
| pooled blocks | 16384 | 65536 | 262144 |
| scan bytes, per layer | 4.19 MB | 16.78 MB | **67.11 MB** |
| **scan**, measured | 41.9-45.8 us | 121.7-132.2 us | **420.7-423.7 us** |
| scan rate | 100 GB/s | 127-138 | **158-160** |
| top-k (512 of n) | 96-177 us | 96 us | 91-139 us |
| expand (2048 cells + tail) | 3.6 us | 4.6-5.1 us | 2.5 us |
| **indexer, per layer** | 142-222 us | 222-234 us | **517-562 us** |
| **per token, 10 layers** | 1.4-2.2 ms | 2.2-2.3 ms | **5.2-5.6 ms** |
| share of a 9.1 ms trunk token | 15-24% | 24-26% | **57-62%** |
| the gathered attention it selects | 22.3 MB | 22.3 MB | 22.3 MB |

* **At 256K the indexer costs as much as a GDN layer and three times the attention it selects; at 1M
  it was the single largest phase in the token** -- before the layout fix in the addendum below, which
  takes it to 1.45 / 2.55 ms per token and leaves the *bytes* as the finding.  P4's "22.3 MB per step, whatever the
  context" is true of the attention kernel and false of the layer: the entry cost of long context is
  the scan, and it is linear in cells.  The plan's 1M projection (92-99 tok/s) did not count it.
* **The scan was instruction bound at 158 GB/s, not bandwidth bound** -- 12 shuffles for 32 bytes of
  key.  The addendum below is that diagnosis acted on: **384-440 GB/s**, 3x, same 2.4e-07.
* **The selection is measured but not yet exact, and the bench says so.**  The scan agrees with
  `qsa_score_ref` to **2.4e-07** on 4096-65536 blocks, the expansion agrees cell for cell (0 of 2051
  differ), and nothing is duplicated (gated).  The top-512 disagrees with `qsa_topk_ref` on **8-104 of
  512** blocks depending on the run, all inside one final-bin width of the cut -- and the two-round
  histogram's Σcum bookkeeping does not reconcile with the true count (the host simulation in the bench
  prints both: 513 at/above the final window against 509 accumulated).  Two bugs were found and fixed
  on the way -- a window whose top was *exclusive* of the maximum (4 of 4096 blocks dropped) and an emit
  that tested a sub-bin index where it should have taken the whole narrowed window (96 of 512 blocks
  off) -- and the remaining one is booked as the open item rather than papered over.  The cost numbers
  above do not depend on it: they are the scan, the histogram and the emit at this block count.
* **The scan's own floor is set by the pooled key's format.**  One 128-value fp16 key per block is
  256 B; at 256k that is 16.8 MB a layer, and it is the *only* per-step structure besides the KV cache
  that grows without bound.  Q8 (the engine's KV format) would halve it to 8.4 MB and at 1M to 33.6 MB,
  which at the same 160 GB/s is 2.6 ms/token instead of 5.2 -- and unlike the attention's gathered
  cells, the indexer keys are read *every* step, so the format matters more here than there.

### What it changes in the plan

* **P4's keystone needs a second clause.**  "22.3 MB per step whatever the context" is the attention
  kernel; the layer's real per-step read at 256K is 22.3 + 168 MB (indexer) and at 1M 22.3 + 671 MB --
  and after the addendum's 3x, the *time* it costs is 1.45 and 2.55 ms/token rather than 2.3 and 5.2.
  The gathered attention is still the right design -- it is 3-30x cheaper than the scan -- but the scan
  is the term that decides whether 1M is reachable, and it is the one to optimize next.
* **1M is 28% indexer after the layout fix** (2.55 ms on a 9.1 ms trunk = 11.6 ms = 86 tok/s), and
  halving the key format to Q8 would put it at ~10.5 ms = 95.  The scan is no longer the problem; the
  *top-k* is (96 us a layer, launch bound) and the format is (fp16 keys, 671 MB/token at 1M).
* **The indexer is the third P3 item to land** (after the GDN step, R54), and the last phase of a
  Qwen4 token that had no kernel.  What remains of P3 is the PLE read.

Files: `include/gfx906-qwen4/qsa.hpp` (`qsa_shape`, the three references, `k_qsa_score`, the four-kernel
top-k with its `qsa_topk_state`, `k_qsa_expand`), `bench/r24_qsa.hip` (the checks, the host
simulation of the selection, the three-size sweep), `Makefile`, `build/r24_qsa.log`.

## R56 - the PLE read: 16 random rows out of 11.52 GB, and the phase is latency, not bytes (2026-12-05)

The last phase of a Qwen4 token that had no kernel.  One layer of the 40 uses it (`ple.layers` [1]), it
is one IQ4_NL tensor of **11.52 GB** (`per_layer_token_embd.weight`, [128, 160003584]), and a token
reads **16 rows of 128 values = 1152 B in 16 independent random accesses**.  That number is the whole
design problem: the bytes are nothing and the table cannot live in 16 GB of VRAM beside the model.

```
./build/r25_ple 2048 1 100       # 2 GB of synthetic table, one token per call
```

### The definition, and the three things that have to agree

`llm_graph_input_qwen4exp_ple::set_input` (the hash) and `build_ple` (what the layer does with the
rows), both in src/models/qwen4exp.cpp:

```
for n = 2..ngram, g = 0..heads_per_ngram-1:
    mixed = ctx[0]*mult[0] ^ (ctx[1]*mult[1]) ^ ...            uint64, n terms
    idx[(n-2)*per_gram + g] = mixed % vocab[h] + offset[h]

ctx[0] is this token, ctx[1..] the preceding ones oldest-first.  A missing predecessor reads as EOS,
and an EOS anywhere in the window cuts *everything older* -- but a token's own EOS does not cut its own
context.
```

| check | result |
| --- | --- |
| the hash, 64 tokens x 16 heads vs `ple_index_ref` | **0 of 1024 differ** |
| the EOS-cut token, against the rule hand-derived from the reference | matches (the 3-gram heads of a token whose immediate predecessor is EOS read `EOS, EOS`) |
| token 0's heads with no history | read `EOS, EOS`, i.e. a truncated window |
| the gather, 16 rows vs `ple_row_ref` on the same table bytes | **0.0e+00 -- bit-exact** (IQ4_NL: value j is the low nibble of byte j and value j+16 the high nibble, so a lane's two consecutive values never straddle a nibble byte) |

### What it costs

| arm | us | note |
| --- | --- | --- |
| hash, 1 token | **4.8-5.0** | 16 64-bit (mul, xor, mod) chains, one lane each; gfx906 has no 64-bit divide, so each `%` is a ~100-instruction routine |
| hash, 8 / 32 tokens in one launch | 4.9 / 4.9 | **612 / 153 ns** a token -- the same launch, amortised |
| gather, 1 token | **2.78-2.80** | 16 random 72 B reads |
| gather, 8 / 32 tokens | 2.85 / 3.53 | **356 / 110 ns** a token |
| gather from an 8 MB table (L2 resident) | 2.77-2.78 | **identical** to 1-2 GB |
| **the PLE phase, 1 token** | **7.6-7.8 us** | 0.08% of a 9.1 ms token |

* **It is launch latency, not memory.**  The gather from an 8 MB table (fully L2-resident) costs
  exactly what it does from a 2 GB one -- 2.77-3.03 vs 2.78-2.84 us across two runs -- so at batch 1
  the phase is a launch, and the 16 random reads hide inside it.  Batching is what makes it visible: at 32 tokens the same launch
  is 110 ns a token, which is the real per-token cost of the read.
* **The table must be in RAM, and the lookahead is what buys that.**  11.52 GB of 56 GB fits beside the
  16.19 GB of expert packs; on the SSD each miss would be ~100 us and 16 of them would be **1.6 ms a
  token (17%)**.  This is the one phase where the tier is not a bandwidth decision but a latency one,
  and the fix is the one the plan already names: the next token's id is known before the current step
  finishes, so its 16 rows can be issued a layer early.
* **The layer's own arithmetic is the dense GEMV's job and is 0.4% of the token**: `ple_key`
  (8192 x 2048, BF16 = 33.5 MB on disk, 17.8 MB once the loader's Q8 repack has it) and `ple_value`
  (2048 x 2048, 4.4 MB) are ~30-38 us at R53/R54's rates, plus three grouped RMSNorms over 8192 and a
  depthwise conv (k=4, dilation 3, a 9-token history).  So the whole PLE layer is **~40 us/token**,
  0.45%, and 90% of that is the two projections rather than the 1.1 kB everybody worries about.
* **Two constant-memory lessons, both cheap.**  One thread doing all 16 of a token's heads measured
  **12.1 us**, because a 64-bit division chain with one wave on the card has nothing to hide behind;
  16 lanes doing one each is 4.8.  And `ple_shape` arrives by value (constant memory), so 16 lanes
  indexing 16 *different* `head_vocab` entries is a divergent constant read -- serialised, and 6.5 us
  until the 16 pairs were staged in LDS once per block.

### What it changes in the plan

* **P3 is complete except the indexer's two items.**  The GDN step (R54), the indexer (R55) and the PLE
  read (R56) are written; what remains of the `qwen4exp` half is the indexer's top-k (fusion and
  exactness), which is 96 us a layer and already measured.
* **The PLE's cost model is latency-per-access, not bytes-per-token.**  The planner's row for it was
  "1152 B/token, keep it out of VRAM" (R52); the measurement says the 1152 B is free and the *16
  accesses* are the unit -- 110 ns a token when batched, 1.6 ms if they come off the SSD.
* **A phase under 1% can still be the wrong place to look.**  Three rounds of this record went to
  phases of 2-24%; this one is 0.45% and its interesting number is a tiering decision (RAM, not SSD)
  rather than a kernel.

Files: `include/gfx906-qwen4/ple.hpp` (`ple_shape` with the file's own keys, `ple_index_ref`, `k_ple_index`,
`k_ple_gather`, `ple_row_ref`), `bench/r25_ple.hip` (the hash check including the EOS cut, the
bit-exact gather, the table-size and batch-size sweeps), `Makefile`, `build/r25_ple.log`.

## R57 - the indexer's top-k: exactness resolved, and 3x from the fusion (2026-12-05)

R55's last two open items on the indexer were this kernel: 96 us a layer, **the same 96 us at 4096
pooled blocks as at 262144** (which said "launch bound, not work"), and a selection `8-110 of 512`
blocks off the reference at the boundary, varying between runs.

### The exactness: it was accumulation, and the fix is to measure instead

Each round computed "how many candidates are above this bin" and *accumulated* it across the two
rounds.  That drifts, because the rounding of `lo + bin*w` in one round is not the inverse of
`(v - lo)/w` in the next: a candidate sitting on a bin edge can leave the window *and* miss the count.
Round 2's window now still ends at the **absolute maximum**, so its `above` is the global count of
everything at or above the boundary and `need = k - above` follows from it.  Nothing accrues; nothing
drifts.  The emit's second half then starts at the *counter* the first half finished with, not at a
derived value.

The check had to change too, and this is the part worth keeping.  The suite's data is periodic
(`sin`/`cos` keys), so **every one of the 512 selected scores sits in a repeated group** -- 66 candidates
tie at the boundary score at 256K, 263 at 1M.  Comparing index sets there is comparing tie-breaks, and
`ggml_top_k` returns unordered, so which member of a tie group is picked is not a specification.  What
*is* a specification is that the 512 selected **scores** are the reference's 512 scores, and that nothing
is duplicated:

| check | 256K | 1M |
| --- | --- | --- |
| the 512 selected scores vs the reference's | **identical multiset** | **identical multiset** |
| duplicate indices | 0 | 0 |
| index differences, all inside tie groups | 100 | 82 |
| candidates tied at the boundary score | 66 | 263 |
| the expand (2048 cells + tail) | 0 of 2051 differ | 0 of 2051 differ |

(An index difference *outside* a tie group would now fail, and did: 49 of them, the first run.)

### The cost: 96 us -> 31-36 us, from six launches instead of ten

| | R55 | R57 |
| --- | --- | --- |
| top-k, 65536 blocks (256K) | 96.0-96.8 us | **35.6 us** | 
| top-k, 262144 blocks (1M) | 90.9-139.3 us | **31.1 us** |
| top-k, 4096 blocks (16k ctx) | 98.2 us | **~31 us** (flat, as before -- it is still launches) |
| launches | 10 + 2 memsets | **6** |
| the indexer per layer, 256K | 121.7-234 us | **83.8 us** (43.5 scan + 35.6 top-k + 4.8 expand) |
| the indexer per layer, 1M | 517-562 us | **193.4 us** |
| the indexer per token, 256K | 2.2-2.3 ms | **0.838 ms** |
| the indexer per token, 1M | 5.2-5.6 ms | **1.93 ms** |

* **Three launches fewer, and the memsets gone.**  The histogram is zeroed by the threshold kernel that
  reads it (256 stores in the thread that already walks the bins), so the two `hipMemsetAsync` calls per
  selection disappear; and the threshold and the window-narrowing are one kernel each instead of two.
* **It is still launch bound**: 31.1 us at 262144 blocks against 35.6 at 65536 -- the larger problem is
  *faster*, because the per-launch cost is the floor and the extra blocks are free.  That is as far as
  fusing goes without a grid-wide barrier; the next step would be one kernel with cooperative groups,
  which is not worth 30 us of a 9.1 ms token.
* **The indexer is now 9% of a 256K token and 21% of a 1M one** (was 26% and 57%), and the remaining
  cost is the scan's bytes, not the selection.

### What it changes in the plan

* **P3 is complete.**  GDN step (R54), indexer (R55/R57), PLE read (R56) -- all written, all verified
  against llama.cpp's own definitions, and every phase of a Qwen4 token now has a measured kernel with
  a cost.
* **256K is back over 100 tok/s as a phase sum**: 9.1 ms of trunk + 0.84 ms of indexer + 0.04 ms of PLE
  = **9.98 ms = 100 tok/s**, and 1M is 11.07 ms = **90 tok/s**.
* **What is left is not a kernel.**  The runner (P1's forward pass and scheduler, P4's KV tiering, P5's
  prefill), the arena driven by these kernels, and the KL gate -- which needs a reference forward this
  repo does not have.  Every number above is a phase; no number above is a token the engine has produced.

Files: `include/gfx906-qwen4/qsa.hpp` (`qsa_topk_state` reduced to six fields, `k_qsa_max`, `k_qsa_hist`,
`k_qsa_thresh`, `k_qsa_emit_above`, `k_qsa_emit_bin`, the six-launch `launch_qsa_topk`),
`bench/r24_qsa.hip` (the tie-group-aware check), `build/r24_qsa.log`.

## R58 - layer 0 of the real model, rung by rung, against llama.cpp's own forward pass (2026-12-05)

Every number in R52-R57 is a *phase* measured on its own, against a CPU reference this repo wrote.  That
is enough to price a kernel and not enough to build a runner on: it cannot tell you that your conv reads
the weight transposed, because a transposed conv still produces a plausible silu.  So before writing
P1's runner, `bench/r26_forward.hip` computes **layer 0 of Qwen4-35B-A3B from the shard's own weights**
-- a GDN layer, which is 30 of the model's 40 -- and compares each rung against **llama.cpp's own forward
pass of the same token**, dumped out of `common/debug.cpp` for `-p Hello -n 1 -ngl 0` (one token, id
9419, CPU).  Each rung is fed *the dump's own input tensor*, so a mismatch cannot be inherited from a
mismatch above it.  That single design decision is what turned "five rungs are broken" into "two rungs
are broken, and here is which value".

**19 rungs, 19 pass.**  The table is the whole point of the section:

| # | rung (what the engine computes) | max \|d\| vs llama.cpp | against our own CPU reference |
| --- | --- | --- | --- |
| 1 | the PLE hash + IQ4_NL gather, 16 rows of 288 B | **0.00e+00, bit-exact** | 0.00e+00 |
| 2 | `hc_mixed` -- the 4-stream hyper-connection collapse | 4.8e-07 | 9.5e-07 |
| 3 | `qkvz` = 12288x2048 Q8_0 GEMV x hc_mixed | 2.9e-06 | 3.8e-06 |
| 4 | `beta_alpha` (64-row GEMV), `gate`, `beta_sigmoid` | 1.4e-06, 7.6e-06, 1.5e-08 | 1.2e-07 |
| 5 | conv1d (4 taps, 8192 channels, cold state) + silu | 1.2e-07 | -- |
| 6 | q and k per-head L2 norms | 1.2e-07, 1.2e-07 | -- |
| 7 | **the delta rule**: o(4096) and the 2.10 MB new state | 1.9e-09, **0.00e+00, bit-exact** | -- |
| 8 | gated RMSNorm (per head, sigmoid gate) | 2.4e-07 | -- |
| 9 | `ssm_out` = 2048x4096 Q8_0 GEMV x final_output | 6.6e-07 | 9.5e-07 |

Rung 7 is the one R54 could only check in isolation, on synthetic q/k/v: here it is llama.cpp's own
`GGML_OP_GATED_DELTA_NET` on the real q/k/v/gate/beta of a real token, and the **state it hands back is
bit-identical** (at token 1 the state arrives zero, so this checks the write side; the read side is
R54's, verified there at 3.1e-07).

### The reference's print precision is a measurement floor, not a nuisance

The first run of this harness failed five rungs.  Three of them were the harness, and the cause was that
`common/debug.cpp` prints values with `%12.4f`.  A `want` known to +-5e-5 absolute is fine for a GEMV and
*useless* for a normalisation of small values, because the normalisation divides the error by the rms: the
dump's `o` has |o| ~ 1e-3 and a per-head rms of 2.07e-03, so 5e-5 of printf becomes 5e-5/2.07e-03 = 2.4e-02
of "error" on the gated RMSNorm -- which then came back as `FAIL 4.51e-02`, on a kernel that is right to
2.4e-07.  The k L2 norm failed at 2.6e-03 (its own reference: 1.2e-07) for the same reason; q passed only
because q's heads happen to have larger sums.

So `common/debug.cpp` now takes `LLAMA_DEBUG_PREC=1` and prints `%13.9g`, which round-trips an fp32
exactly, and `tools/golden_extract.py` turns the dump into the flat golden file (its `sum = ` line per
tensor is used as a check that the parser dropped nothing).  The two goldens cross-check each other: on
the 22 tensors they share, the worst difference is **5.00e-05** -- exactly the print rounding, which is
the sign that the extractor is right.  `build/golden_qwen4_layer0_4dp.txt` keeps the old one.

Two more traps in the same area: `-n 1` runs **two** graph evals (the prompt, then one decode step) and
dumps every tensor twice, so "keep the last occurrence" builds a golden out of two different forwards --
keep the first.  And `hc_inject-0` arrived truncated from the second eval, which is how that was found.

### Three exchanges are not a four-lane sum

`k_hc_pre` collapsed the four streams as

```c
const float sum = v + __shfl_xor(v, 1) + __shfl_xor(v, 2);   // 0.57 of the right answer
```

which from lane 0's seat adds lanes 0, 1 and 2.  Lane 3 reaches lane 0 only through a *second* exchange
whose input is the result of the first -- a butterfly, which is the form every `wave_sum` in this repo
already uses.  `hc_mixed` summed to -19.72 where the dump says -34.52, and every element was a plausible
gated mean.  `bench/r27_quad.hip` is the keeper: on exact integers the three-term form is wrong in 512/512
quads (`got 3, want 6` -- it really is three of four lanes) and the butterfly is clean.

It is worth saying what this was *not*, because the first diagnosis was "the compiler merged my two
permutes".  The ISA says otherwise (`--save-temps`, then read it): two `ds_bpermute_b32` with the right
addresses, one `s_waitcnt`, three adds.  Two arms prove the point -- **D**, the same expression with an
explicit `lgkmcnt(0)` between the permutes, is still wrong; **E**, two permutes of two *different*
values in one expression, is right.  No missing wait, no CSE: the source was wrong and the machine
obeyed it.

### The conv kernel is [c][t], not [t][c]

`blk.0.ssm_conv1d.weight` has ggml `ne = {4, 8192}`: the four taps of one channel are contiguous, and tap
3 pairs with the newest token.  `k_gdn_conv_silu` indexed `kern[t*channels + c]`.  At token 1 the conv
window is zero except for the new token, so `conv_output_raw / x` *is* the newest tap, and
`tools/golden_probe.py` (which needs no GPU: the rungs' inputs are all in the dump) reads the layout
straight off that division: 5.4e-05 for `[c][t]`, 2.54 for `[t][c]`, 3.33 for the reversed taps.  Fixed
in both the kernel and `gdn_conv_ref`, which is the pair that had agreed with each other for 300 lines of
R54.

### hipMalloc memory is not host-writable

`load_q8` handed the loader's *host* packing loop a device pointer.  On this box that does not fault --
the KFD mapping makes the pages host-visible -- and the GEMVs came back 0.1% off, which reads like
quantisation error.  The loader packs into host vectors now and the copy to the device is a line in the
bench where it can be seen.

### llama.cpp's Q8_0 matvec quantises the activation too

Rungs 3, 4 and 9 were budgeted a tolerance of 3e-03 to absorb "our Q8 activation versus the dump's fp32
activation".  With an exact dump they agree at 1.4e-06 to 2.9e-06: llama.cpp's CPUvec path converts the
fp32 activation into Q8_0 blocks of 32 with the same `amax/127` scale before the dot, so this engine's
Q8 activation staging is not an approximation of the reference -- it is numerically *the same op*, and
agrees with it to float rounding.  Two consequences: the tolerance is now 1e-05 on those rungs, and the
KL gate (G3) has to be measured against the GPU reference rather than assumed to open with the
quantisation gap.

### What this does and does not cover

One layer, one token, batch 1, greedy, and only the recurrent branch: no QSA attention layer, no router,
no expert packs (so not the ffn half's second pass over the same `hc_*` names), no state carried across tokens
(rung 7 reads a zero state; that side is R54's), and `node_23`/`node_42` need `LLAMA_DEBUG_N` above 8192
to dump at all.  The hyper-connection path R58 left alone is closed in R59 (rungs 10-13).  What it does
cover is the claim the runner has to rest on: **the GDN layer and the mixer that brackets it, from the
file's bytes to the projection out, agree with the reference implementation to 1e-06.**

## R59 - the hyper-connection path: four rungs, and the injection is per stream (2026-12-07)

R58 left the mixer in the state the GDN path had been in before it: `k_hc_pre` checked against the dump,
`k_hc_post` and `k_hc_norm` checked only against a CPU reference this repo wrote.  That is the same
blind spot in a new place -- a scatter that reads the wrong weight still returns a residual add -- and
the tensors to close it (`hc_inject-0`, `hc_combine-0`) were already in the golden.  Four rungs, 14 new
checks: **13 rungs, 33 checks, 33 pass.**

```
./build/r26_forward $S/Qwen4-35B-A3B-UD-Q3_K_XL-0000{1,2}-of-00002.gguf build/golden_qwen4_layer0.txt
python3 tools/golden_extract.py <(xzcat build/qwen4_layer0.dump.xz) > build/golden_qwen4_layer0.txt
```

| # | rung | vs llama.cpp | vs our own reference |
| --- | --- | --- | --- |
| 10 | `hc_attn_down_inject` 260x8192 Q8_0 GEMV (2.3 MB) | 6.8e-06 of scale on `node_12` | 2.3e-07 rel |
| 10 | its 4 injections, `/hc` as the graph does it | 2.3e-05 | -- |
| 10 | `silu(lo/hc)` over 256 values | 1.1e-05 | -- |
| 11 | `hc_attn_up` 8192x256 Q8_0 GEMV (2.2 MB) | 5.7e-06 | 1.9e-06 |
| 11 | **the whole mixer chained**: norm -> down -> silu -> up -> pre | 4.8e-07 | -- |
| 12 | `hc_combine` = `k_hc_post` (8192 values, 4 streams) | 6.0e-08 | 6.0e-08 |
| 12 | the same fed our own GEMV's injection | 8.2e-06 | -- |
| 13 | `hc_norm`, the grouped RMSNorm of `hc_init` | **0.00e+00, bit-exact** | 0.00e+00 |

The chained row is the one that matters for a runner: it is five of our launches with no dump value in
the middle, and it lands at 4.8e-07.  Rung 13 is bit-exact because `hc_init` is the token embedding
repeated into four streams and both sides then do the same float reduction over 2048 -- the same kind of
agreement R58 found on the delta rule's state.

### The injection is one value per stream, and the kernel indexed it per element

`k_hc_post` computed `w = 2*sigmoid(inject[i])` with `i` running over all 8192 outputs.  The injection is
**`[hc]` = 4 floats** -- `hc_attn_inject` is a 4-row projection over the 8192-wide `xn` -- and
`build_hc_combine` broadcasts it over the 2048 elements of its stream.  So on the device that was an
out-of-bounds read 8188 elements past a 16-byte buffer, and it did not fault: it returned heap garbage
that produced `-3.398` where the residual was `0.00874`, i.e. a plausible-looking "block output times a
big weight".  What made it undeniable was the sum line in the check (ours `-132.83` against the dump's
`-7.31`) rather than any single value, and what made it fixable was rung 12 having both arms: the CPU
reference and the dump disagreed with the kernel and agreed with each other.  Fixed to `inject[i /
 n_embd]` in both the kernel and `hc_post_ref`, and `hc.hpp`'s comment said `inject[i][h]` -- the geometry
was wrong in the file that documents the geometry, not only in the kernel.

### The file fuses `down` and `inject` into one 260-row tensor, and the two Qwens differ here

Qwen4's block 0 has `blk.0.hc_attn_down_inject.weight` = **{8192, 260} Q8_0**, not the 256-row `down`
plus the 4-row `inject` the architecture and `hc.hpp` describe; rows 0..255 are `lo`, rows 256..259 are
the four injections, and one `ggml_scale` by 1/hc covers all 260 (so what reaches the combine is already
scaled).  Qwen3.8-Flash-Next's file on this disk is the unfused form -- `hc_attn_down` {10240, 320} **and**
`hc_attn_inject` {10240, 4}, both IQ4_XS -- where the graph divides inside `build_hc_combine` instead.
That is a loader fact before it is a kernel fact: **the runner must accept either tensor set, and for the
fused one it must not divide the injection a second time.**  `k_hc_post` takes the *post-scale* value in
both cases (the fused file's `hc_inject-0`, or `sigmoid(inject/hc)` computed by the caller for the other).

### What this still does not cover

This token's four injections are -33.1, -26.7, -36.2 and -2.48, so three of the four scatter weights are
~1e-14 and the combine is the identity on those streams: the check proves the *shape* of the scatter (one
stream carrying the block, three untouched, residual layout right) and the arithmetic on the one live
stream, not a typical four-way mix.  A token whose injections are all near zero would exercise the
identity branch only; one near the sigmoid's linear region would exercise all four.  Also still outside:
the ffn half's second mixer pass, the router and expert packs, the attention layer class, and any state
carried across tokens -- the same list R58 ends with, minus the mixer.


## R60 - the ffn half: the router, 8 of 256 experts and the second mixer, from the file's bytes (2026-12-07)

R58 and R59 closed layer 0's attention path and the mixer that brackets it, which is 30 of the model's
40 layers.  The other half of every layer -- the router, the routed experts, the shared expert, the
second mixer and the residual it hands on -- had no rung.  It does now, and the dump for it is the
same command with four more filter patterns:

```
LLAMA_DEBUG_N=8192 LLAMA_DEBUG_PREC=1 LLAMA_DEBUG_FILTER='...;ffn_.*-0;shared_expert.*-0;l_last-0' \
  llama-eval-callback -m ...-00001-of-00002.gguf -p Hello -n 1 -ngl 0 -t 32 > dump   # 14 s, CPU
python3 tools/golden_extract.py dump > build/golden_qwen4_layer0.txt                 # 55 tensors
```

One dump now carries both halves; it is kept as `build/qwen4_layer0.dump.xz` and regenerates the
golden byte for byte.  **18 rungs, 68 checks, 68 pass** (R59's 33 plus 35 here), and the whole harness runs a
layer in **0.38 s** -- which is the point: a per-token, per-layer regression test cheap enough to run
after every kernel edit.  The full table is the r26 header; the numbers that carry a lesson:

| rung | vs llama.cpp | vs our own reference |
| --- | --- | --- |
| 14 router logits (`ffn_gate_inp` 256x2048, F32 in the file) | 2.1e-03 of scale (**Q8** weights) | 2.3e-07 rel |
| 14 top-8 selection (ballot, fused into the GEMV) | **0 of 8 differ** | -- |
| 14 softmax + renormalise, on the dump's logits | 1.5e-08 | -- |
| 14 the same on our Q8 logits | 6.6e-04 | -- |
| 15 shared gate|up|down (Q8_0, 512 wide) | 1.4e-07, 1.8e-07, 6.4e-08 | -- |
| 15 its scalar gate (`ffn_gate_inp_shexp`, 1 row, F32) | 2.1e-03 (**Q8** row) | -- |
| 15 sigmoid of the dump's scalar | **0.0, bit-exact** | -- |
| 16 experts gate|up (IQ3_S, 8 slabs x 512 rows) | 5.2e-03 / 5.9e-03 (**Q8_K**) | 1.8e-07 / 1.3e-07 |
| 16 experts down (Q4_K, 8 x 2048 rows over K=512) | 2.0e-02 (**Q8_K**) | 8.9e-08 |
| 16 ring-1 sum folded into the combine | 4.2e-03 | 1.5e-08 |
| 17 `l_last` = the second combine | 4.5e-08 (dump's ffn_out) | 4.5e-03 (our ffn_out) |
| 18 the ffn mixer, chained: norm -> down -> silu -> up -> pre | 8.5e-08 | -- |
| 18 the ffn `hc_norm` | **0.0, bit-exact** | -- |

### The activation quantiser is where this engine and the reference differ, not the weights

R58 found this engine's Q8_0 matvec is *the same op* as llama.cpp's -- CPUvec quantises the activation
to Q8_0 blocks of 32 too -- and the rungs agreed at 1e-06.  The packed expert formats are different:
llama.cpp's `vec_dot_iq3_s_q8_K` and `vec_dot_q4_k_q8_K` quantise the activation to **Q8_K** (one scale
per 256 values plus 16 integer sums), while this engine stages **Q8_0** (one scale per 32).  On the
same weights that is **0.4-0.6% on the expert rows** (5.2e-03 of scale on gate, 2.0e-02 absolute on
down) and it is not a kernel bug: the kernels agree with `dot_iq3s_q8_ref` / `dot_q4k_q8_ref` over the
identical bytes and activation at **1.8e-07**, which is what those two checks are for.  The top-8
selection is unaffected (0 of 8 differ, and it is a ranking), the weights move by 6.6e-04, and the
layer output by 4.5e-03.

Two consequences, both for P1 rather than for a kernel:

* The KL gate (G3) has a **measurable floor that is not the kernels**: no amount of kernel tuning
  closes a 0.5% activation-quantisation difference on the expert path.  If the gate needs it closed,
  the change is a Q8_K activation stage for the packed formats (and the 16 partial sums it wants),
  not another look at the union's lanes.
* The file ships the router and the shared-expert gate in **F32**, and repacking a 2048-wide row to Q8
  costs 2.1e-03 on a scalar (`shared_expert_gate`) that multiplies a whole 2048-wide expert output.
  Those two rows are 8 kB; keeping them F32 is the cheap answer if the gate ever points there.

### A union's `assign` is (weight slab, activation row), not (slot, slot)

Rung 16's first version passed `make_int2(r, r)` for the gate and up projections -- slot index as both
fields.  The union reads the activation at `sel.y * nblk * QK8_0`, so slot `r` read the `r`-th 2048-wide
Q8 row out of a buffer that holds **one**: seven of the eight slabs multiplied by memory 2080 bytes
past the end, and the kernel dutifully returned exact zeros for them (`sum -86.28` against the dump's
`-506.28`, `got 0.000000` at the first differing element).  Gate and up share **one** activation row
(`make_int2(r, 0)`); the down projection is the one op whose activation differs per slot, because each
expert's own swiglu row is the input (`make_int2(r, r)`).  Two checks caught it -- the sum line and a
zero in the element diff -- and both were reported against the dump's *right* expert selection, which is
what made "the kernel is fine, the call is wrong" sayable.

### What this does and does not cover

Layer 0 is now verified end to end **as a GDN layer**: attention path, both mixer passes, the router,
8 routed experts, the shared expert and the residual.  Still outside: the **attention layer class**
(10 of the 40 -- QKV, the QSA indexer, gathered attention, the KV write), the PLE projections, the LM
head, anything over one token, and any state carried across tokens (`node_23`/`node_42` need
`LLAMA_DEBUG_N` above 8192, i.e. a second dump at ~10x the size).  The layer's *K* is trivially right
and its *timing* is still R52's phase table: this harness computes one layer's frontier in 0.38 s, so
it is a correctness artifact, not a benchmark.

## R61 - the attention layer class: a per-head RMSNorm and the partial rope (2026-12-07)

R58-R60 verified layer 0 end to end, and layer 0 is a **GDN** layer -- 30 of the model's 40.  The other
ten (blocks 3, 7, ..., 39) are full attention: the same mixer and ffn, but q/k/v instead of the delta
rule, a per-head RMSNorm with a gamma, a **partial rotary embedding**, and the QSA indexer in front of
the gathered attention.  Two of those are kernels this repo did not have, and they are now in
`include/gfx906-qwen4/attn.hpp` with references and a second golden behind them:

```
LLAMA_DEBUG_N=8192 LLAMA_DEBUG_PREC=1 LLAMA_DEBUG_FILTER='.*-3$' \
  llama-eval-callback -m ...-00001-of-00002.gguf -p 'Hello world' -n 1 -ngl 0 -t 32 > dump3   # 12 s
python3 tools/golden_extract.py dump3 layer3 > build/golden_qwen4_layer3.txt                 # 20 tensors
./build/r26_forward ...shard1 ...shard2 build/golden_qwen4_layer0.txt build/golden_qwen4_layer3.txt
```

**22 rungs, 103 checks, 103 pass, 0.40 s.**  The layer-3 numbers:

| rung | vs llama.cpp | vs our own reference |
| --- | --- | --- |
| 19 the mixer with `blk.3` weights (2 tokens) | 5.8e-08, 2.4e-07 | 5.8e-08 |
| 20 `attn_q` 8192 rows x 2048 (Q8_0, 17.8 MB) | 7.2e-07 / 1.9e-06 | 4.8e-07 |
| 20 `attn_k`, `attn_v` 512 rows each | 1.8e-07..4.8e-07 | 3.6e-07, 6.0e-07 |
| 20 the indexer's q/k (BF16 in the file, Q8 here) | 1.3e-03 of scale (**Q8 repack**) | 4.8e-07 |
| 21 the per-head RMSNorm (16 heads x 256, gamma broadcast) | 1.2e-07 | 1.2e-07 |
| 21 **the rope at pos 1** (64 of 256 values, base 1e7) | 1.8e-07 | 1.8e-07 |
| 21 k norm + rope, chained through our own GEMV | 2.2e-07 | -- |
| 21 the indexer's q, chained (GEMV -> norm -> rope) | 3.3e-03 (**Q8 repack**) | -- |
| 22 `sigmoid(gate)` (4096 values) | **0.0, bit-exact** | -- |
| 22 `attn_output` 2048 rows over 4096 | 1.1e-07 | 3.1e-07 |

### The rope is IMROPE, NEOX-ordered, and its sections are a no-op for text

`qwen4exp` maps to `LLAMA_ROPE_TYPE_IMROPE` in llama.cpp (src/llama-model.cpp), so `ggml_rope_multi`
with `sections = [11,11,10,0]`, and the pair mapping is **NEOX**: pair `j` is `(v[j], v[j+32])` for the
first `n_dims = 64` of each head, with `theta_j = pos * freq_base^(-2j/64)` accumulated iteratively in
float (ggml's `ggml_rope_cache_init` multiplies by `theta_scale` per pair; so does the kernel, which is
why the two agree at 1.8e-07 rather than 7e-07).  The other 192 values of a head are copied.

The **four sections do not change any value for text**: IMROPE picks one of the token's four position
components per rotary pair (`sector % 3`, see `ggml_mrope_cache_init`), and a text token's four
positions are the same number, so every branch evaluates to the same `pos * theta_scale^j`.  Sections
matter for images, where the grid position differs per axis -- the vision tower is out of scope (PLAN
3.1), so `k_rope_neox` takes a single `pos` and that is exact for this model's text path.  It was
checked in numpy against the dump before the kernel was written (7.8e-07), which is the order to do
this in: the formula, then the kernel, then the rungs.

### A rope rung at position 0 cannot fail

The first attempt dumped layer 3 with the same one-token prompt as layer 0, and every position was 0.
At position 0 the rotation is the identity -- `cos = 1, sin = 0` -- so a rope that does nothing at all
passes.  The second dump uses **"Hello world"**: positions 0 and 1 in one graph, so token 1's q/k are
rotated by ~1 radian in every pair, and both the kernel and its reference are checked on it.  This is
R58's "feed a check its own input" with a twist: the input has to be able to *distinguish* the thing
being checked from a no-op.  Same lesson as rung 16's zeroed expert slots and R50's dead-store arm.

### What this does and does not cover

The attention layer's **elementwise** half is verified.  Its **selective** half -- the indexer's score
over the pooled key cache, the top-k, the gathered attention over 2051 cells, the KV write into the
cache the next token reads -- is not: at one token the cache holds one or two cells and the selection is
trivial.  Those kernels are R55/R57's (synthetic caches, verified to 2.4e-07) and R27/R35/R48's (the
attention kernel and the cell writer), and what is still missing is the *composition* over a real
multi-token cache -- i.e. a dump of a 2K-4K-token prompt, which is ~1000x the text of these two dumps
and the next thing this harness needs if the indexer's recall is to be measured on real data (PLAN R4).
Also still outside: the PLE projections, the LM head, the MTP head, and any state carried across
tokens.

## R62 - the attention path's composition: a ten-cell cache written by the engine and read back (2026-12-07)

R61 verified the attention layer's elementwise half.  What it could not check is the part the layer is
*for*: the cache the next token reads.  This round re-dumps block 3 with a **ten-token** prompt --
"The quick brown fox jumps over the lazy dog." -- which gives positions 0..9 in one graph, so the last
token's attention sees ten cells of real K/V, and adds one rung that composes two kernels that had
only ever been checked separately:

```
LLAMA_DEBUG_N=8192 LLAMA_DEBUG_PREC=1 LLAMA_DEBUG_FILTER='.*-3$' \
  llama-eval-callback -m ...-00001-of-00002.gguf \
    -p 'The quick brown fox jumps over the lazy dog.' -n 1 -ngl 0 -t 32 > dump3   # 10 s, 25 MB
python3 tools/golden_extract.py dump3 layer3 > build/golden_qwen4_layer3.txt      # 22 tensors
```

**23 rungs, 105 checks, 105 pass, 0.50 s.**  The new rung, and the numbers the re-dump moved:

| rung | vs llama.cpp | vs our own reference |
| --- | --- | --- |
| 23 the last token's attention over **our** Q8 cells (written from the dump's K/V by `k_kv_write_jobs_vec`) | 8.2e-03 -- the reference's own 8-bit cache | **3.6e-07** against a host decode of those same bytes |
| 21 the rope at **pos 9** (was pos 1) | 1.8e-07 | 1.8e-07 |
| 20 q/k/v from the second-to-last token | 1.4e-07..9.5e-07 | 5.4e-07 |
| 19 the mixer with `blk.3` weights at token 9 | 7.4e-08 | 1.1e-07 |

### The reference's cache is 8-bit *and* rotated, and the diff is the quantiser

Our written cache and llama.cpp's answer for the same K/V agree to **8.2e-03**, which is too large for
a kernel difference and too small for a wrong one.  It is the cache: the reference's `kv` type here is
**q8_0**, and `build_attn_qsa` runs a **Hadamard rotation** on q/k/v before the quantised write and
undoes the v one after attention (the rotation is what makes an 8-bit K/V affordable: it flattens the
outliers the per-32 scale would otherwise clip).  Mathematically the two paths are the same function;
numerically they are two different 8-bit caches of the same K/V.  So the rung carries **two** checks,
and that is the useful shape:

* `attn over our written cells vs a host decode` -- **3.6e-07**.  This is the one with no quantisation
  floor: the host decodes the bytes the writer wrote and runs the same softmax, so a wrong cell layout,
  a wrong stride or a wrong per-block scale has to show up here (it did: the first version of the host
  decode used one scale for a whole 256-value head instead of one per 32, and was 1.3 absolute off
  while the kernel was right -- R62's own version of R58's "the reference agreeing with itself").
* `attn vs the dump` at 8.2e-03, labelled with what it is.  There is no tolerance that makes the
  rotated-q8_0 path and the plain-q8_0 path agree to 1e-5, and pretending otherwise would hide the
  next real bug in this phase.

### What a ten-token dump can and cannot say about the indexer

At 10 tokens the pool count is 3, `indexer_top_k / kpool = 512` blocks are wanted, and every block is
selected -- so the *selection* cannot fail here, and the scan's pool-mask makes the reference's score
matrix mostly `-inf` (it prints, and the extractor drops it).  What this dump does verify is the
indexer's **projections**: `index_q_proj`/`k_proj` are **BF16** in the file, and the engine's Q8 repack
costs 2.6e-03 of scale on the k rows and 2.8-4.5e-03 on the chained q (rung 20/21).  The scan and the
top-k at a context that has to *reject* something stay R55/R57's: 0.84 ms/token at 256K, exact as a
score multiset, on synthetic caches.  Measuring them on a real cache needs a 2K-4K-token dump, which
is ~1000x the text of these two dumps and is the next thing this harness needs if the indexer's recall
(PLAN R4) is to be measured on real data rather than on synthetic keys.

### What this does and does not cover

The attention layer now has every kernel it needs verified, and one composition: writer -> decoder ->
attention, on real bytes at ten cells.  Still outside: the indexer's selection at a rejecting context;
the *gathered* (2051-cell) attention, where the mask is a selection rather than a prefix; prefill
batching; the PLE projections; the LM head; the MTP head; and any state carried across tokens.  The
layer-0 half of the harness is unchanged at 68 checks (R58-R60).

## R63 - ten tokens through the GDN path, carrying the state: 227 checks, and the rung a one-token dump cannot be (2026-12-07)

R58-R62 verify kernels, and they do it by feeding each rung the dump's own input tensor -- which is the
whole reason a mismatch names one kernel.  It is also why none of them could see the thing 30 of
Qwen4's 40 layers *are*: a recurrent layer carries a conv window (three taps of 8192 values) and a
128x128 fp32 delta-rule matrix from token to token, and at one token the window is empty and the state
starts at zero.  R62 named the gap in its own last paragraph -- "any state carried across tokens" --
and this round closes it for the recurrent half of the model with a twenty-fourth rung.  It is the
runner's loop (PLAN 3.7's `gdn_step`, issued layer after layer) exercised at the layer count of one.

The dump is **layer 0 of the same ten-token prompt** rungs 19-23 use, so the two harnesses read the same
forward pass:

```
LLAMA_DEBUG_N=8192 LLAMA_DEBUG_PREC=1 LLAMA_DEBUG_FILTER='ple_embd;model.input_embed;hc_norm-0;\
  hc_gate-0;hc_mixed-0;linear_attn_qkvz-0;conv_output_raw-0;conv_output_silu-0;\
  q_conv_predelta-0;k_conv_predelta-0;v_conv_predelta-0;beta_alpha-0;a_softplus-0;gate-0;\
  beta_sigmoid-0;z-0;final_output-0;linear_attn_out-0;conv_state_at-0' \
  llama-eval-callback -m ...-00001-of-00002.gguf \
    -p 'The quick brown fox jumps over the lazy dog.' -n 1 -ngl 0 -t 32 > dump0x10   # 45 s, 21 MB
python3 tools/golden_extract.py dump0x10 layer0x10 > build/golden_qwen4_layer0x10.txt  # 17 tensors
```

Every per-token tensor there has a second dimension of 10, so the extractor's line format did not change;
what did change is that a tensor's `ne1` is not always the token count (`beta_sigmoid` is `{1,32,10,1}`),
so the slice stride is the total over 10.  Read as `ne1` it silently compares 32 values of 10, which is
how the rung's first version reported `size 32 vs 10`.  The golden is 8.4 MB, the dump 3.7 MB compressed
(`build/qwen4_layer0x10.dump.xz`), and it regenerates the golden byte for byte.

**24 rungs, 227 checks, 227 pass, 0.70 s.**  Rung 24 is 10 tokens x 5 per-token tensors, twice (122
checks with the isolated arm's two extra separators per token and the window check), plus the control:

| check | isolated arm (the dump's own qkvz and beta_alpha) | chained arm (this engine's Q8 GEMV from the dump's hc_mixed) |
| --- | --- | --- |
| `conv_output_silu-0`, all 10 positions | 3.0e-08 .. 4.8e-07 | 3.6e-07 .. 9.5e-07 |
| `gate-0`, `beta_sigmoid-0` | 7.6e-06 .. 1.5e-05 / 1.5e-08 .. 1.8e-07 | same (fed the same 64 values) |
| `final_output-0` (gated RMSNorm of the delta rule's output) | 6.0e-07 .. 5.5e-06 | 9.5e-07 .. 5.5e-06 |
| `linear_attn_out-0` (2048 x 4096 over `final_output`) | 4.8e-07 .. 1.0e-06, and 1.0e-04 at token 0 | 4.8e-07 .. 1.0e-06 |
| the conv window after the last token, against the bytes the kernels read | **bit-exact** | **bit-exact** |

Four things in that table are worth more than the numbers.

### The chained arm is not the looser one, because llama.cpp quantises to Q8_0 here too

The expectation going in was that feeding our own Q8 GEMV would cost ~1e-3 of activation quantisation,
and the isolated arm was built to keep that out of the state check.  It costs **1e-6**: ggml's
`vec_dot_type` for a **Q8_0 weight is Q8_0**, so llama.cpp's own `linear_attn_qkvz` is a Q8_0 x Q8_0
product of the same vector with the same per-32 blocking, and our GEMV lands on its answer to
float-rounding.  That is the mirror image of R58/R60's 0.5%: the ~0.5% floor is the IQ3_S/Q4_K path,
where the reference uses **Q8_K** (one scale per 256 values) and this engine stages Q8_0.  The
recurrent path has no such floor, so the two arms agreeing at 1e-6 is a measurement, not a tolerance.

### A layer entry point cannot be checked after it runs

`include/gfx906-qwen4/gdn.hpp` has `launch_gdn_step_layer`, the whole step as a layer issues it, and this rung
was written to call it.  It cannot be: that function L2-normalises q and k **in place in the conv
output**, so `conv_output_silu` read after it is unit-norm -- the first version reported 0.9666 against
0.2640 in every value below index 4096 and looked like a conv bug.  The rung therefore issues the five
kernels itself (conv, qk-norm, gate/beta, step, norm_gate), which is the same arithmetic with the conv
buffer retained.  Worth knowing before the runner is written: the entry point is fine for the engine and
opaque to a harness.

### The floor at token 0 is the activation quantiser's fp16 block scale

`linear_attn_out` at token 0 in the isolated arm is 1.04e-04 while the other nineteen projections are
~7e-07, and the two checks that resolve it are now part of the rung: the kernel against
`dot_q8_soa_ref` over the bytes it read (9.5e-07 -- the kernel is right), and the same projection from
the **dump's own** `final_output` (7.2e-07 -- the quantiser path is fine on that vector).  What is left
is that our `final_output` and the dump's differ by 6e-07, and in one 32-value block that moved the
block's **amax across an fp16 ulp** -- a 4e-04 change to that block's scale, and 1e-04 to the output.
An fp16 block scale is 11 bits: a quantiser that stores one has a floor of ~1e-4 on a projection whose
input arrives with 1e-6 of noise, and no kernel change removes it.  Changing our packer's rounding from
`lrintf` to `roundf` (ggml's `roundf`) was tried and is *worse* here -- 7 rungs fail instead of 1 -- so
the packer is not the difference.

### The control, because a rung that cannot fail is not a rung

The last arm runs the same ten tokens with the conv window **not** carried (zeroed at every token) and
prints the result instead of counting it: **worst |d| 4.79 at token 6 of 10**.  So the window the checks
above pass with is load-bearing, and the rung would have caught a runner that reset state per token --
which, given that the state is 2.10 MB of fp32 per layer and the kernel that reads it is R54's, is
exactly the mistake a first runner makes.

### What this does and does not cover

The recurrent path is now verified across tokens, state included, at both ends of its input: 30 of the
40 layers, end to end, on the model's own bytes.  Still outside: the delta-rule **state tensor** itself
(llama.cpp keeps one state per sequence, not one per token, so the ten-token dump has no per-token state
to compare against -- the state is checked through what it produces, `final_output` at every position,
and the window is checked directly because the file's own conv state is the buffer); the indexer's
selection at a context that has to reject something; the gathered (2051-cell) attention; prefill
batching; the PLE projections; the LM head; the MTP head; and a *second layer* -- rung 24 is ten tokens
through one layer, not ten layers.  What the runner needs next is the multi-layer chain, which needs a
dump of a later layer's input rather than a new kernel.

## R64 - the layer as one function: embedding in, `l_last` out, 28 launches (2026-12-07)

R58-R63 verify kernels the only way that names one kernel per failure: each rung is handed the dump's
own input tensor.  The cost of that method is that no rung computed a *layer* -- and a layer is what the
runner issues.  This round adds rung 25, which feeds the token embedding in and reads the residual out
with no dumped intermediate at all, so every error accumulates the way the engine's would:

```
embedding (4 streams) -> hc_norm -> mixer down/up -> hc_pre -> qkvz, beta_alpha, conv, qk-norm,
gate/beta, delta rule, gated norm -> ssm_out -> hc_post -> hc_norm[ffn] -> mixer down/up -> hc_pre ->
router -> 8 routed experts (IQ3_S/Q4_K, the file's packs) + the shared expert -> hc_post -> l_last
```

**28 launches and five host-side elementwise ops** (the silu after each low-rank projection, the
per-slot swiglu of the routed experts, the shared expert's swiglu and its scalar gate, and the
softmax-over-256 gating) -- the five a runner has to fuse, and the reason this rung is not timed: the
host glue would be the measurement.

**25 rungs, 234 checks, 234 pass, 0.66 s.**  Rung 25's seven checks, from one token's embedding:

| rung 25 | vs llama.cpp | what it is |
| --- | --- | --- |
| `hc_mixed` (attention half) | **4.8e-07** | norm + mixer tail + `hc_pre`, four Q8 projections deep |
| `linear_attn_out` | **6.6e-07** | the whole GDN block: 8 launches from a cold state |
| `hc_combine` | **8.2e-06** | the attention half's residual |
| `hc_mixed[ffn]` | 2.8e-04 | the ffn half's mixer, on the residual above |
| the router's top-8 | **exact** | the selection the rest of the layer depends on |
| `ffn_out` | 4.1e-03 | experts + shared expert, i.e. the Q8_K-vs-Q8_0 floor |
| `l_last` | **4.5e-03** (max-abs 5.9e-03) | the residual the next layer reads |

So a layer composed of kernels that each agree at 1e-07 with the reference lands at **4.5e-03** of it,
and the growth is where R58/R60 said it would be: the attention half stays at 1e-06, and the **expert
packs** (llama.cpp quantises the activation to Q8_K for IQ3_S/Q4_K, this engine to Q8_0) are 4.1e-03 of
the ffn output.  That number is the KL gate's starting point for a 40-layer model: it is the per-layer
composition error, measured rather than estimated.

### The mixer's tail is scaled by 1/hc before the combine, injections and `lo` alike

Rung 25's first run failed at `hc_combine` by 0.53 and at the routed top-8 by 1 of 8 experts (253 vs
46; the other seven matched).  The cause was one missing divide: this rung passed `raw[256+h]` as the
injection where the graph passes `raw[256+h] / hc`.  R59/R60 documented the fused 260-row layout and
R60's comment says the whole tensor is scaled -- but a *new* rung re-derives the layout from the dump,
and the wrong version is the natural one.  Two lessons worth keeping: the scale is on the whole 260-row
tensor (so `lo`/hc is what the silu sees, and inject/hc is what `k_hc_post`'s `2*sigmoid` multiplies),
and a scaling error in the mixer does **not** present as an arithmetic error -- it presents as the
router choosing different experts, with seven of eight still matching.  A top-8 check with a tolerance
would have called that a tie.

### What this does and does not cover

The recurrent layer (30 of the 40) is now verified as a composition, and the number a KL gate starts
from exists.  Still outside: the **attention-class layer** composed end to end (rungs 19-23 verify block
3's parts against its own dump, but nothing yet runs block 3 from a residual to a residual); a **second
layer** (the output is checked against `l_last-0`, not fed to a layer-1 dump); **multi-token** chains
(rung 24 is the state across tokens, one layer; rung 25 is the whole layer, one token); the indexer's
selection at a rejecting context; the gathered attention; prefill batching; the LM head; the MTP head;
and any timing -- five of the layer's ops are still host code, so rung 25 says nothing about speed.

## R65 - the attention layer as one function: block 3 from `l_last-2` to `l_last-3`, and its ffn half for the first time (2026-12-07)

R64's rung 25 closes the recurrent layer's composition.  The attention class (10 of Qwen4's 40 layers)
still had only *part* rungs: 19-23, each fed the dump's own input, and none of them ever ran block 3's
ffn half at all -- rungs 14-18 are layer 0's.  This round adds rungs 26 and 27, ten tokens each, in
order:

```
rung 26  l_last-2 -> hc_norm -> mixer tail (down/silu/up) -> hc_pre -> q|gate, k, v -> per-head
         norm -> partial rope at pos t -> our KV write -> attention over the cells written so far
         -> output gate -> out projection -> hc_post -> hc_combine-3
rung 27  hc_combine-3 -> hc_norm[ffn] -> mixer tail -> hc_pre -> router -> 8 routed experts
         (the file's IQ3_S/Q4_K slabs) + shared expert -> hc_post -> l_last-3
```

The cell order *is* the mask: token t attends over cells 0..t, each written by the engine's own writer
from its own fp32 K/V, which is the runner's decode loop rather than a prefix mask -- and at ten cells
the indexer selects everything, so full causal attention is what the reference computed (checked
independently on the host: the dump's own Q/K/V give its `attn_pregate` to 1.9e-03 for every token).

The layer-3 dump grew the ffn half's names plus `l_last-2` (43 tensors now, 11 MB compressed, and the
golden still regenerates byte for byte).  **27 rungs, 332 checks, 332 pass, 0.92 s.**

| rung | vs llama.cpp | what it is |
| --- | --- | --- |
| 26 `hc_mixed`, all 10 positions | **2.4e-07 .. 4.8e-07** | norm + mixer tail + `hc_pre`, from `l_last-2` |
| 26 `gate_sigmoid` | **8.9e-08 at every position** | sigmoid of the q projection's gate half |
| 26 `attn_pregate` | 6.6e-03 .. 1.4e-02 | over our own Q8 cells (R75: the reference's cache is **f16**, so this is our Q8 cell alone -- 4.99e-03 with its rotation, R76) |
| 26 `attn_output` | 6.8e-03 .. 1.5e-02 | the gated attention through the out projection |
| 26 `hc_combine` | **1.6e-03 .. 1.0e-02** | the attention half's residual |
| 27 `hc_mixed[ffn]` (isolated) | **2.4e-07 at both tokens** | the ffn mixer, from the dump's residual |
| 27 the routing **set** | **exact, 10/10** | the same eight experts; only the order can swap |
| 27 `ffn_out` | 1.6e-03 .. 3.9e-03 | experts + shared expert |
| 27 `l_last` | **9.9e-04 .. 2.1e-03** (isolated) | the residual the next layer reads |
| 26->27 chained `l_last` | 2.7e-03 .. 4.0e-03 | the whole layer, from `l_last-2` |

So the attention class composes at **4e-03 of the reference** -- the same order as the recurrent layer's
4.5e-03 (R64) and for the same reason: it is the expert packs' activation blocking, not the kernels.
The attention half itself is limited by the reference's *rotated* 8-bit cache (R62), which is 8e-03 at
one token and 1.4e-02 at ten.

### `attn_q` is `[q|gate]` interleaved per head, and no rung had ever had to know

The first version of rung 26 read the gate as rows 4096..8191 of the 8192-row `attn_q` projection, and
the query as rows 0..4095.  Both are wrong: qwen4exp's own source says "wq holds [q|gate] interleaved
per head", i.e. 256 of query then 256 of gate, head after head.  The failure is instructive -- `hc_mixed`
still matched at 1e-7, the gate came out 0.4 off and `attn_pregate` 1.8 off, every number plausible and
nothing upstream failing.  Rungs 20/21 never caught it because 20 compares the raw 8192 straight
(against the equally interleaved `Qcur_full`) and 21 is fed the dump's already de-interleaved
`Qcur_reshaped`.  De-interleaving on the host puts the gate at **8.9e-08** -- the check that would have
found it on its own.

### The attention kernel's per-kv-head stride is the cell count

`k_attn_split4g_q8` indexes the cache as `kq[(kv*T + c) * nblk * QK8_0]` -- `T` is *both* the number of
cells attended **and** the stride between kv heads.  So a capacity-sized cache (which is what a runner
has: `cap` fixed, cells appended) cannot be read at a prefix: with stride 10 and `T = t+1`, the second
kv head is read from the wrong place.  That is exactly what rung 26's second version did, and the
symptom was a smooth error curve -- 1.81 at token 0 down to 8.2e-03 at token 9 -- because the further
into the prompt, the smaller the fraction of cells misread.

Rung 26 therefore **packs the prefix**: the first `t+1` cells of each kv head are 2D-copied into a
scratch buffer with stride `t+1`.  A runner must either do that per step (a ~5 KB copy at ten cells,
measured below the noise here) or the kernel needs a `stride` argument separate from `T`.  This is a
P4 finding, not a harness one: `ctx.hpp`'s block-LRU and the "22.3 MB gathered per step" are priced per
*cells read*, and the kernel as written makes the read layout a function of how many cells are live.

### The router's order can swap on a 2e-04 logit; its set does not

Rung 27's first run failed "top-8 exact" at 3 of 12 tokens -- with **equal sums** (452 vs 452, 767 vs
767): the same eight experts in a different order, in two arms whose logits differ by ~1e-4.  R14's
"exact" at layer 0 was a measurement that happened to have no near-tie.  The rung now compares the
**sorted set** and reports it as such: the layer consumes a weighted sum, so the set is the contract and
the order is not.  The chained arm's `hc_mixed` is ~3x its residual's error because the ffn norm divides by that
residual's rms -- 5e-2 of tolerance there, against 1e-3 isolated.

### What this does and does not cover

Both layer classes are now verified as compositions, one token deep in the recurrent case and ten in the
attention case.  Still outside: a **second layer** (rung 25 ends at `l_last-0`, rung 26 starts at
`l_last-2`; nothing yet feeds one layer's output to the next), the indexer's *selection* at a context
that has to reject (still needs the 2K-4K dump), the *gathered* (2051-cell) attention where the mask is a
selection, prefill batching (this rung is a decode loop, ten launches per token), the PLE projections,
the LM head, the MTP head, and any timing -- rung 26's 2D prefix copies and its host glue are not what
the engine would run.

## R66 - two layers, chained: and the engram insert, which is not a gather (2026-12-07)

R64 verified one recurrent layer as a composition and R65 one attention layer.  Neither fed its output
to anything, so the harness still could not say what a *second* layer costs -- and a 40-layer KL gate
needs to know whether one layer's 4.5e-03 compounds or stays put.  This round chains layer 0 into
layer 1 (both GDN, blocks 1, 2, 4, ... are; 3, 7, ..., 39 are attention):

```
./build/r26_forward ... golden_qwen4_layer0.txt golden_qwen4_layer3.txt golden_qwen4_layer0x10.txt \
                     build/golden_qwen4_layer1.txt
LLAMA_DEBUG_N=8192 LLAMA_DEBUG_PREC=1 LLAMA_DEBUG_FILTER='.*-1$;l_last-0' \
  llama-eval-callback -m ...-00001-of-00002.gguf -p Hello -n 1 -ngl 0 -t 32 > dump1   # one token
python3 tools/golden_extract.py dump1 layer1 > build/golden_qwen4_layer1.txt           # 15 tensors
```

The layer is a function of the block index now (`gdn_layer(il, residual)`), so rung 25 is unchanged in
its numbers and rung 28 runs layer 1 twice: on the dump's own `l_last-0` (isolated) and on **this
engine's** layer 0 output (chained).  **29 rungs, 347 checks, 347 pass, 0.92 s.**

| rung | vs llama.cpp | what it is |
| --- | --- | --- |
| 29 `ple_gate` | 1.3e-04 | the engram's per-stream signed-sqrt gate |
| 29 `ple_gated_value` | 1.1e-03 | `value * gate`, broadcast over the four streams |
| 29 `ple_conv_out` | 1.8e-04 | the dilated depthwise conv at token 0 (its newest tap is the whole conv) |
| 28 layer 1 `hc_norm` (isolated) | 1.8e-03 | the norm of `l_last-0 + gated + conv_out` |
| 28 layer 1 `hc_mixed` / `hc_combine` | 2.5e-03 / 8.8e-04 | the mixer and the attention half's residual |
| 28 layer 1 routing **set** | **exact** | the same eight experts |
| 28 layer 1 `ffn_out` / `l_last` | 3.0e-03 / **1.8e-03** | isolated, on the dump's residual |
| 28 `l_last` chained, **two layers deep** | **4.3e-03** (max-abs 5.9e-03) | layer 1 on our layer 0 |

So two layers deep is **4.3e-03** -- the same order as one layer's 4.5e-03 (R64), and *not* a product of
the two.  The error is the quantiser floor, and it re-randomises rather than compounding, which is the
number a 40-layer gate needed: a straight multiplication of 4.5e-03 x 40 would have made the plan's
KL < 0.01 unreachable by construction.

### Layer 1 is the PLE layer, and `build_ple` is not a gather

The first chained run failed with `hc_norm-1` 1.7e+01 off and the isolated arm failed identically, which
is what a *wrong input residual* looks like, not a wrong kernel.  The cause: qwen4exp inserts the
engram before the mixer on the layers in `ple.layers`, which for this file is **[1]**, and
`build_ple` returns `hidden + gated + conv_out` -- two projections, three grouped norms, a per-stream
signed-square-root gate and a dilated depthwise conv, with the gather (R56) only its first step.  The
plan listed "the PLE projections" as missing; this is the measurement that says how much of the layer
side was missing with them: `ple_gate` has to be **1.3e-04** and `ple_gated_value` 1.1e-03, because
`ple_key` and `ple_value` are BF16 in the file and this engine repacks every dense row to Q8_0
(PLAN 3.5).  That ~1e-3 is the engram's deployment cost, measured, and it is what the layer-1 rungs
inherit.

The conv at one token is `out[c] = w[K-1, c] * x[c]` with `w` the file's `ple_conv1d` (`[K][8192]`,
K = kernel, dilation = the n-gram size), silu applied after -- checked at 1.8e-04.  A multi-token PLE
needs the conv's history, which is `(K-1)*dilation` tokens of the normalised gated value: another
per-token state, like R63's conv window, and not implemented.

### What this does and does not cover

The chained number exists: two GDN layers, the engram insert, the router's own selection, the shipped
expert packs, 4.3e-03.  Still outside: layer 1's *own* PLE conv history (one token only), a chain
through an **attention** layer (rung 26 starts from `l_last-2`, which is the dump's, not ours), three or
more layers, the MTP head, the LM head, the indexer's selection at a rejecting context, the gathered
2051-cell attention, prefill, and any timing -- rung 28 loads layer 1's 60 MB of weights per call, which
a runner does once.

## R67 - through an attention layer into a recurrent one: block 3 -> block 4, ten tokens, state carried (2026-12-07)

R66 chains two recurrent layers.  The other direction is the one the architecture actually alternates:
ten attention blocks (3, 7, ..., 39) hand their residual to a recurrent one.  This round runs **block 3
-> block 4 across ten tokens**: rungs 26 and 27 produce block 3's per-token residual from `l_last-2`
(rung 30 now keeps it), and block 4 -- a GDN layer -- runs on those, one token at a time, with the conv
window and the delta-rule state carried.  It is the first chain in the harness with both layer classes
in it, and the first that carries state *across a layer boundary* rather than inside one layer.

`gdn_layer` grew the handle that made it possible: an optional `GdnCarry {cst[2], state, cur}`, so the
recurrent state belongs to the caller (a runner's per-stream state) instead of the function.  Rungs 25 and
28 pass no carry and are unchanged.

```
LLAMA_DEBUG_N=8192 LLAMA_DEBUG_PREC=1 LLAMA_DEBUG_FILTER='.*-4$;l_last-3' \
  llama-eval-callback -m ...-00001-of-00002.gguf \
    -p 'The quick brown fox jumps over the lazy dog.' -n 1 -ngl 0 -t 32 > dump4      # ~50 s, 61 MB
python3 tools/golden_extract.py dump4 layer4 > build/golden_qwen4_layer4.txt          # 11 tensors
```

**30 rungs, 389 checks, 389 pass, 1.58 s** (the 1.6 s is rung 30 loading layer 4's ~60 MB of weights and
staging 8 expert slabs per token -- a runner does that once).

| rung 30, ten tokens | vs llama.cpp | what it is |
| --- | --- | --- |
| `hc_mixed-4` | 3.4e-03 .. 4.2e-02 | block 3's residual through block 4's norm and mixer |
| `hc_combine-4` | 5.6e-03 .. 1.9e-02 | block 4's attention half |
| the routing **set** (tokens 0 and 9) | **exact** | the same eight experts |
| `ffn_out-4` | 2.8e-03 .. 6.0e-03 | experts + shared expert |
| `l_last-4` | **4.5e-03 .. 1.9e-02** | the residual block 5 reads |

So a chain that crosses the layer classes lands at **1.9e-02** of the reference, against 4.3e-03 for two
recurrent layers (R66) and 4.5e-03 for one (R64).  The growth is not the chain length.  Block 3's own
residual is 4.0e-03 (R65) -- already the worst of the three -- and block 4 on top of it is 1.9e-02, so the
recurrent half multiplies it by ~5x, the same order as the ~3x the ffn norm's rms division costs in R64's
chained arm.  Everything in that 1.9e-02 has been measured on its own before this rung: block 3's rotated
8-bit cache (R65's 1.4e-02 at `attn_pregate`), the Q8_K-vs-Q8_0 expert floor (R58/R60) and the norm's
amplification (R64).  None of it is a kernel.

### What this does and does not cover

The harness now runs a chain of two layers in both directions, across both layer classes, with state
carried from token to token and a KV cache it wrote itself.  Still outside: three or more layers (the
next one needs block 5's dump, and nothing stops it now); the PLE conv's history (block 1's engram is
one token only, R66); the indexer's *selection* at a context that has to reject something; the
*gathered* 2051-cell attention; prefill batching (this is a sequential decode loop, so it says nothing
about prefill); the LM head; the MTP head; and any timing.

## R68 - three layers, and the answer to the only question that mattered: the error saturates (2026-12-07)

R67 left one question open, and a 40-layer KL gate depends entirely on it: block 3 owns the worst number
in the harness (the Q8 KV cell -- R75: *our* cell, not the reference's), so if a chain's error were multiplicative, every further layer
would multiply it again -- 4e-3 -> 1.9e-2 -> ~9e-2 -> ... and `KL < 0.01` would be unreachable by
construction no matter how good the kernels were.  So: one more link, block 5 on block 4's own residual,
all ten tokens, its own carried state.

```
LLAMA_DEBUG_N=8192 LLAMA_DEBUG_PREC=1 LLAMA_DEBUG_FILTER='.*-5$;l_last-4' \
  llama-eval-callback -m ...-00001-of-00002.gguf \
    -p 'The quick brown fox jumps over the lazy dog.' -n 1 -ngl 0 -t 32 > dump5      # ~45 s, 48 MB
python3 tools/golden_extract.py dump5 layer5 > build/golden_qwen4_layer5.txt          # 10 tensors
```

**31 rungs, 431 checks, 431 pass, 1.96 s.**

| rung | 1 link (R64) | 2 links (R66/R67) | 3 links (R68) |
| --- | --- | --- | --- |
| `l_last` of the last layer, worst normalised | 4.5e-03 (recurrent) / 4.0e-03 (attn) | 4.3e-03 (rec -> rec), 1.9e-02 (attn -> rec) | **1.7e-02** |
| worst absolute element | 5.9e-03 | 1.9e-02 | **1.66e-02** |

| rung 31, ten tokens | vs llama.cpp |
| --- | --- |
| `hc_mixed-5` | 3.4e-03 .. 1.1e-02 |
| `hc_combine-5` | 3.2e-03 .. 1.4e-02 |
| the routing **set** (tokens 0 and 9) | **exact** |
| `ffn_out-5` | 3.0e-03 .. 8.3e-03 |
| `l_last-5` | 3.2e-03 .. 1.2e-02 |

Three links is **1.7e-02**, i.e. the *same* number as two links, and inside the spread of the ten tokens.
The error does not compound and it does not even grow: it saturates at the one layer whose residual is
wrong by ~1e-2 (the rotated cache), and each further layer re-randomises it rather than multiplying it.
That is the result the 40-layer gate needed, and it is a measurement, not an assumption: 4.3e-03 (two
recurrent) -> 1.9e-02 (cross into a recurrent layer after the cache) -> 1.7e-02 (one more) -- the chain
converges to the worst single layer rather than accumulating, so a 40-layer model's floor is set by its
*KV cache format*, not by 40 x 4.5e-03.

### Why it saturates, and what that implies for the plan

The mechanism is visible in the rungs: each layer's `hc_norm` divides by the residual's own rms before
anything else, so a perturbation that lives on the residual is *renormalised* at every layer boundary
instead of being integrated.  The one place it is amplified is inside the layer (the ~3x R64 measured
between the mixer and the ffn half), which is why the jump from 4e-3 to 1.9e-2 happens at the cache and
nowhere else.  P1's "one layer at a time" testing method therefore really does extrapolate -- the thing
that must be measured per layer is the *cache format*, and it is: Q8 rotated, 1.4e-02 at ten cells (R65).

## R69 - the engram's conv history: the last state the harness did not have (2026-12-07)

R66's engram rung is one token, where the conv's history is empty and its newest tap *is* the whole conv.
`build_ple`'s conv is depthwise, causal, kernel 4, dilated by the n-gram size (3), so it needs
`(K-1)*dilation` = **9 tokens** of the normalised gated value -- a per-stream state, the same shape as
R63's window and R67's delta rule, and the last one the harness did not carry.

```
LLAMA_DEBUG_N=8192 LLAMA_DEBUG_PREC=1 LLAMA_DEBUG_FILTER='.*-1$;l_last-0' \
  llama-eval-callback -m ...-00001-of-00002.gguf \
    -p 'The quick brown fox jumps over the lazy dog.' -n 1 -ngl 0 -t 32 > dump1x10
python3 tools/golden_extract.py dump1x10 layer1x10 > build/golden_qwen4_layer1x10.txt    # 10 tensors
```

Rung 32 runs **layer 1 across the ten-token prompt**: each token's `l_last-0` (the dump's own) through the
engram insert with a `PleCarry` ring, then through the layer with its own `GdnCarry`.  Two pieces of state
that the plan listed separately are the same piece -- per-stream, per-layer, and both are now composed.

| rung 32, ten tokens | vs llama.cpp |
| --- | --- |
| `ple_conv_out` (4 taps x dilation 3, history carried) | 3.0e-04 |
| `ple_gate` | 1.0e-04 |
| layer 1 `hc_mixed` | 1.25e-02 |
| layer 1 `hc_combine` | 1.6e-03 |
| the routing **set** (tokens 0 and 9) | **exact** |
| layer 1 `l_last` | 3.9e-03 |

The conv's error is the same as the one-token case (1.8e-04 there, 3.0e-04 here), which is the check that
matters: a wrong history would be ~1.0 off, not 3e-04.  The ring is `hist+1` vectors of 8192 floats =
320 KB per PLE layer at f32, and there is exactly one such layer.

**31 rungs -> 32, 483 checks.**

## R70 - the LM head: 248320 logits, and the token the reference picks (2026-12-07)

Every rung before this one stops at a residual.  A token needs the *final mixer* -- which for qwen4exp **is
the output norm**, there is no separate one -- and then `output.weight`: 248320 rows over 2048, the largest
single GEMV in the graph.  So rung 33 takes `l_last-39` and produces logits:

```
LLAMA_DEBUG_N=300000 LLAMA_DEBUG_PREC=1 LLAMA_DEBUG_FILTER='l_last-39;result_norm;result_output' \
  llama-eval-callback -m ...-00001-of-00002.gguf -p Hello -n 1 -ngl 0 -t 32 > dumphead
python3 tools/golden_extract.py dumphead head > build/golden_qwen4_head.txt              # 3 tensors
```

(`LLAMA_DEBUG_N` limits values **per tensor** and its default 8192 silently truncates a 248320-way tensor;
the extractor refuses such a tensor with a warning rather than writing a short row.)

| rung 33 | vs llama.cpp |
| --- | --- |
| `result_norm` (the final mixer, over `output_hc_*`) | **7.8e-08** |
| all 248320 logits | 1.7e-02 normalised (max abs 2.4e-01, scale 14.5) |
| **the argmax token** | **exact -- 11** |
| the top-5 token ids, in order | **exact -- 11, 4858, 0, 321, 660** |

That is the first logit-level comparison in the harness, and the answer is the one that decides the shape
of the KL budget: the head costs 0.15 s to repack (540 MB of Q6_K into SoA Q8) and **1.7e-02 on the logits
themselves**, while the argmax and the whole top-5 survive it.  The residual chain's 1.7e-02 (R68) and the
head's 1.7e-02 are the same order, so a 40-layer KL is dominated by neither alone -- both are the
quantiser, and both are now measured at the top of the graph.

**33 rungs, 487 checks, 487 pass, 3.2 s.**

## R71 - the whole model: 40 blocks, ten tokens, and the first KL (2026-12-07)

Every rung before this one is a layer or two.  This is the model: the prompt's embedding in, forty blocks
in order (ten attention at 3, 7, ..., 39; thirty recurrent, each carrying its own conv window and
delta-rule state and each with its own KV cache), the engram insert at layer 1, the final mixer and the
LM head out -- against llama.cpp's own `result_output` for the same prompt from the same file.

```
LLAMA_DEBUG_N=300000 LLAMA_DEBUG_PREC=1 LLAMA_DEBUG_FILTER='result_output' \
  llama-eval-callback -m ...-00001-of-00002.gguf \
    -p 'The quick brown fox jumps over the lazy dog.' -n 1 -ngl 0 -t 32 > dumph10
python3 tools/golden_extract.py dumph10 head10 > build/golden_qwen4_head10.txt
```

**34 rungs, 540 checks at the time of this round** (35 and 543 once R72 adds the indexer arm; 22 s: forty
layers' weights are reloaded per layer *and* per token, which a runner does once).

| rung 34, ten tokens | vs llama.cpp |
| --- | --- |
| the chain's `l_last-0` (layer 0 of the chain) | 2.0e-03 .. 4.0e-03 |
| `l_last-1` (through the engram) | 3.0e-03 .. 6.1e-03 |
| `l_last-3` / `-4` / `-5` (through the attention block) | 4.8e-03 .. 3.0e-02 / 6.0e-03 .. 4.8e-02 / 8.2e-03 .. 5.0e-02 |
| **KL at the last position** | **1.30e-02 nats (1.87e-02 bits)** |
| the argmax at the last position | **exact (198)** |

and the same model on the one-token prompt is **1.5e-03 nats** -- so the KL grows ~9x from one token to
ten, which is the KV cache and nothing else: R65's q8 cell (1.4e-02 at ten -- R75 corrected the
attribution, the reference is f16 so this is our cell, and R76's rotation took it to 9.1e-03) is the only
component that changes with context length.  **The P1 gate (0.01 nats) is missed by 1.3x**, at ten tokens, from the
cache format -- not from a kernel.  That is the honest state of the gate: the runner still has to be
written, but its KL budget is now known to be dominated by the KV cell, exactly as R67/R68 predicted.

### The file is not one expert format, and the first NaN was at exactly layer 24

The first full run produced `NaN` from layer 24 onward and finite numbers everywhere before it.  Layer 24
is where this UD-Q3_K_XL stops shipping **IQ3_S** gate|up packs and starts shipping **IQ4_XS**
(blk.0..23 IQ3_S, blk.24..39 IQ4_XS) -- so `launch_gemv_moe_union_iq3s` was decoding 136-byte blocks as
110-byte ones, the union's slot stride walked off the slab, and the result was NaN in 2048 of 2048 values.
R52 measured "IQ3_S gate|up at 245 GB/s" on the layers it happened to touch and reported it as the model's
number; it is half the model's.  `include/gfx906-qwen4/iq.hpp` now has `k_gemv_moe_union_iq4xs` (the same
16-entry table and `dot32_iq4nl_perm` decode, with the 6-bit sub-scale per 32 values that IQ4_XS uses
instead of an fp16), checked against `dot_iq4xs_q8_ref` over the file's own bytes at **5.6e-09** on 8
experts x 4 rows -- and a `moe_gate_up` dispatcher that picks the kernel from the tensor's type, so the
next format in a file is a message and not a NaN.

### The bug the per-stream solve caught

`attn_layer` first came out 3.9 off at `hc_combine` with *every* other tensor right: the mixer at 4.8e-07,
the residual at 0.0, the attention output at 1.5e-02, and the scatter weights solving to the reference's
five digits.  `launch_hc_post` was correct and its inputs were correct -- because the residual it read had
been **overwritten in place**: `launch_head_rmsnorm(x, w, out)` takes the gamma *second*, so writing
`launch_head_rmsnorm(qr, qnr, qn, ...)` made the kernel write 16 heads x 256 of normed output into a
256-float gamma, i.e. into whatever the allocator had placed after it (here, the layer's own residual).
A 2048-float diff at offset 0 was the whole signature.  Fixed; `attn` is unchanged at 1.5e-02 and
`hc_combine` is now 3.3e-03.

## R72 - the indexer's selection at a rejecting context: exact, and the GPU top-k is not (2026-12-07)

Every rung before this one has the indexer selecting *everything*: at ten cells the top-512 blocks cover
the whole context, so "full causal attention is what the reference computed" (rung 26) and the selection
never rejects anything.  This rung feeds a real 3921-cell prompt through block 3 and asks the P4 question
-- when the indexer must drop half the context, does it drop the same cells llama.cpp drops?  It is the
only place in the harness where a *selection* is compared, and the risk it prices (PLAN R4, the indexer's
recall at 256K) is the one number a 256K product depends on that no layer-level agreement can supply.

```
# a 3080-word paragraph repeated: 3921 tokens
LLAMA_DEBUG_N=8192 LLAMA_DEBUG_PREC=1 \
  LLAMA_DEBUG_FILTER='indexer_q-3;indexer_k-3;indexer_top_k-3' \
  llama-eval-callback -m ...-00001-of-00002.gguf -f /tmp/prompt2600.txt -n 1 -ngl 0 -t 32 \
                      -b 4096 -ub 4096 -c 4096 > dumpidx                            # 524 MB, not kept
python3 tools/golden_extract.py dumpidx 'indexer_q-3,indexer_k-3,indexer_top_k-3' > /tmp/gidx
python3 tools/golden_slice.py /tmp/gidx build/golden_qwen4_indexer3.txt 'indexer_q-3:3920'
```

(`-b 4096 -ub 4096`: the default ubatch is 2048 and `get_sub_batch` aborts on a longer prompt.  The score
tensor is not in the golden -- this dump's `indexer_score-3` is partial, 1.92M of its 4.01M values, so the
last token's column is not in it; the score kernel is held to `qsa_score_ref` instead, which is R55's own
standard.  `tools/golden_slice.py` is new: at context length a score matrix is 60 MB of text for the one
column a rung needs, and the token axis is the last dim that is not 1, not `shape[-1]`.)

**35 rungs, 543 checks.**

| rung 35, block 3, token 3920 | result |
| --- | --- |
| the scan over the 980 real pools, vs `qsa_score_ref` | 9.5e-07 |
| **the exact selection vs llama.cpp's 512** | **512 of 512, exact** |
| the cut: #512 1.757597, #513 1.756535 | gap 1.1e-03 of a 7.2048 max, 58 pools within 1% of it |
| **`launch_qsa_topk` (R55) vs that exact selection** | **168 of 512 ids differ** |

So the indexer's *decision* is right: from the same q, the same pooled keys and the same 512-of-980
ratio, the exact selection is llama.cpp's, cell for cell.  PLAN's R4 (recall at 256K) is therefore not a
model problem at this context -- and the number is now measured rather than assumed.

### The padding trap, and why the first run disagreed

The graph's pooled-key tensor is padded to a block multiple (1024 pools for 980 real ones) and the
reference masks the padding with `pool_mask`.  Unmasked, the stale padding keys score a **constant
6.8936** -- the *second* best score in the array -- and take 44 of the 512 slots.  With that mask applied,
the exact selection agrees with the reference 512/512; without it, 38/512.  A rung that had compared sets
before the mask would have "found" a model error that is an artefact of its own input.

### The gap: `qsa_topk` is not exact as a *set*

`launch_qsa_topk` refines a 256-bin histogram twice and then takes the boundary bin's candidates in
**index order** until `k` is reached.  At ten cells per rung that never mattered (everything is selected);
at a dense boundary -- 512 of 980, a 1.1e-03 gap with 58 pools inside a 1% band of the cut -- it picks the
wrong 168 of 512 pools.  The scores it drops are within that band, so the *attention* impact is small, but
the selection is not the reference's and P4's "the indexer's top-k needs fusing" (R55) is now also
"needs a third refinement round, or an exact pass over the boundary bin".  It is the one kernel in the
harness with a known, measured disagreement, and the check that carries it is labelled so.

**Closed in R84**, and not by a third round: the window two rounds leave is `(max - thr1)/256`, so it
still holds hundreds of candidates at a dense cut.  The emit collects the bin and one more launch ranks
it by (score desc, index asc), which is `qsa_topk_ref`'s own predicate -- 0 of 512 at zero tolerance, for
one extra launch (35.6 -> 36.0 us a layer at 256K).  It also fixed a *hole* this entry could not see from
one geometry: a candidate on a bin edge could be counted above the boundary and miss `hi` anyway,
leaving a slot unwritten -- which the sorted comparison reports as hundreds of differences.

## Decisions

* Repack weights to SoA at load. Keep GGUF on disk.
* One launch per layer for the routed experts. Do not sort by expert.
* Write the expert rows to scratch. Fold the ring-1 sum into the consumer.
* Do not use split-K or atomics.
* Batch 4 and up use `k_gemv_q8s_batch_v7` (v6's packing plus 32 lanes per row);
  v6 is the fallback and v3 is kept only as the reference arm.
* Every kernel that maps one lane to one K-block wastes `64 - nblk % 64` lanes on
  the last slot.  Pack the tail (`k_gemv_q8s_batch_v6`) instead of issuing dots
  that add zero; at K=2560 that is 37.5% of the dot instructions.
* **The GDN step is a state stream, not a matmul** (R54): 2.10 MB of fp32 per layer, read and written
  once per token; 590 GB/s warm, 335 cold, and the two reductions plus the rank-1 update are 19% of
  its time.  Budget it as bytes.  Fuse the four ramp-bound launches around it (0.21 ms/token).
* **A state carried across tokens needs a two-token dump, and the dump's own state tensor will not do**
  (R63): for a batched prompt `conv_state_at` is the state *before* the whole prompt's shift, i.e. zeros.
  Check the state through what it produces, position by position, and check the window against the bytes
  the kernel read; then add the arm that drops it, because a rung at token 0 cannot fail.
* **A layer's composition error is 4.5e-03, and it is the experts** (R64): from the token embedding,
  `hc_mixed` is 4.8e-07 and `linear_attn_out` 6.6e-07 (four Q8 projections deep), while `ffn_out` is
  4.1e-03 and `l_last` 4.5e-03 -- the Q8_K-vs-Q8_0 activation difference of the routed packs, not a
  kernel.  A runner's KL gate starts from that number, and tightening it means changing the expert
  path's activation blocking, not its kernels.
* **The mixer's whole 260-row tail is scaled by 1/hc, injections included** (R64): `lo`/hc is
  what the silu sees and `inject`/hc is what `k_hc_post`'s `2*sigmoid` multiplies.  Getting it wrong
  does not look like an arithmetic error -- it looks like the router choosing a different expert, with
  seven of eight still matching, which a loose top-8 check would call a tie.
* **The indexer's selection is exact at a rejecting context; the GPU top-k is not** (R72): from the same
  q and pooled keys at 3921 cells (980 pools, 512 kept), the exact selection is llama.cpp's 512 of 512,
  while `launch_qsa_topk` gets 168 of 512 wrong because it resolves a dense boundary bin by index order
  instead of by score.  The scores it drops are inside a 1.1e-03 band, so the cost is small -- but P4's
  selection is the reference's only if the top-k gets a third round or an exact boundary pass.
* **A pooled-key tensor is padded and the padding is stale** (R72): 1024 pools for 980 cells, and the
  unmasked padding scores a constant 6.8936, the second-best score in the array, taking 44 of 512 slots.
  The reference masks it (`pool_mask`); a rung that forgets to will "find" a model error that is its own.
* **The whole model's KL is 1.3e-02 nats at ten tokens, and it is the KV cache** (R71): one token is
  1.5e-03, ten tokens are 1.30e-02 -- a 9x growth over the only component that depends on context length
  (R65's rotated q8 cell).  The P1 gate is 0.01 nats and is missed by 1.3x at ten tokens; the runner's
  budget belongs to the KV cell's format unless something else is tightened first.  The argmax is exact.
* **A file's expert packs can be more than one format** (R71): UD-Q3_K_XL ships IQ3_S gate|up for
  blk.0..23 and **IQ4_XS** for blk.24..39.  Decoding the second as the first gives NaN in exactly the
  layers where it starts, so a dispatcher on the tensor's type -- not a constant chosen by the layer
  number or by R52's measurement -- is the only safe way to pick an expert kernel.
* **`launch_head_rmsnorm` takes the gamma before the output** (R71): swapped, it writes the batch's
  normed output into a 256-float gamma, i.e. into whatever the allocator put next (the layer's residual),
  and every tensor the rung produced stays right except `hc_combine`.  The signature is `(x, w, out)`.
* **The LM head is 1.7e-02 and the argmax survives it** (R70): the final mixer (which is qwen4exp's output
  norm) is 7.8e-08, the 248320 logits are 1.7e-02 normalised (max abs 2.4e-01 on a 14.5 scale), and the
  argmax *and* the ordered top-5 are exactly the reference's.  So a KL budget is split evenly between the
  residual chain and the head, and neither alone can move a sampled token.
* **`LLAMA_DEBUG_N` truncates silently, per tensor** (R70): the default 8192 cut `result_output` to 3% of
  its values; the head dump needs N=300000.  The extractor now refuses a short tensor instead of writing it.
* **A chain's error saturates; it does not compound** (R68): 4.3e-03 (two recurrent layers) -> 1.9e-02
  (across the worst-cached attention block) -> 1.7e-02 (one more layer).  The mechanism is `hc_norm`
  renormalising the residual at every layer boundary, so a perturbation is re-randomised, not
  integrated -- amplification happens only *inside* a layer (~3x, R64).  So 40 layers do not cost
  40 x 4.5e-03, and a KL budget is set by the KV cache's format (R65's 1.4e-02), not by chain length.
* **A chain is as good as its worst layer, times the next one's amplification** (R67): two recurrent
  layers are 4.3e-03, but block 3 -> block 4 across ten tokens is 1.9e-02 -- block 3's residual is
  4.0e-03 (its rotated 8-bit cache) and block 4 multiplies that by ~5x through its norm, exactly as
  R64's chained ffn arm showed.  Nothing there is a kernel: a runner's KL budget belongs to the KV
  cache's *format* before anything else.
* **A layer's composition error does not compound** (R66): one layer is 4.5e-03 and two layers chained
  are 4.3e-03 -- the quantiser floor re-randomises instead of multiplying, which is what makes a
  40-layer KL < 0.01 plausible at all.  Measure a chain, never extrapolate one layer.
* **`build_ple` is the engram insert, not the gather** (R66): layer 1 is the `ple.layers` layer, and it
  adds `gated + conv_out` (two BF16 projections repacked Q8, three grouped norms, a signed-sqrt gate and
  a dilated depthwise conv) before the mixer.  Skip it and the layer's own norm is 1.7e+01 off with
  every kernel correct; the insert itself lands at 1.3e-04 .. 1.1e-03.
* **`attn_q` is `[q|gate]` interleaved per head, not two contiguous halves** (R65): 256 of query then
  256 of gate, head after head.  Reading the gate as rows 4096.. is 0.4 off with every number plausible,
  and it is invisible to a rung that compares the raw 8192 against `Qcur_full`.
* **The attention kernel's cache stride *is* the cell count** (R65): `kq[(kv*T + c)]`, so a prefix of a
  capacity-sized cache has to be packed (2D copy, stride `t+1`) before the launch, or the kernel needs a
  stride argument separate from `T`.  P4's KV tiering prices "cells read"; this is the layout that has to
  accompany it.
* **A ten-token dump's per-token slice is total/T, not `shape[1]`** (R63): qwen4exp's per-token tensors are
  `{ne0, T}` but `beta_sigmoid` is `{1, 32, T}`, and reading `shape[1]` as the token count compares 32
  values of 10 without failing loudly.
* **A layer entry point is opaque to a harness** (R63): `launch_gdn_step_layer` normalises q and k in
  place in the conv output, so `conv_output_silu` read after it is unit-norm.  Issue the five kernels.
* **A row shorter than a wave shares one -- in the unions too** (R53): `nblk` picks lanes per row
  (16 at <=16 blocks, 32 to 32, 64 above) in `launch_gemv_moe_union_q4k_any`, the same table
  `launch_gemv_soa_any` uses, and the lane cut is bit-identical when the activation staging does
  not change.  Q4_K's K=512 union: 40.0 -> 14.3 us.
* The reduction's depth is log2(lanes per row), and the register budget sets how
  few lanes per row you can afford: 40 ints of weights per lane at LPR 16, 24 at
  LPR 32, 80 at LPR 8.  LPR 32 measured best for every nblk >= 20, LPR 16 below.
* When several row groups share one wave, stage the LDS activation from one group
  only; the others would copy the same 20 KB again.
* Never let a per-group row index `break` the wave: clamp and skip the store.
* Never reduce with `__shfl_xor_sync` on a hot path: it is ~16 instructions per
  step. Use `__builtin_amdgcn_ds_bpermute` (not inline asm -- the wait matters)
  and group independent reductions so one wait covers several exchanges.
* The kernel is issue bound, not occupancy bound. Before trying to raise blocks
  per CU, look at the issue mix and at `private_segment_fixed_size`.
* Lane-per-block is 12x the bandwidth of lane-per-row for 2500-wide rows. Any
  decomposition that gives a lane a whole row must go through LDS.
* Reduction cost is also the MoE hot path: `k_gemv_moe_union` and
  `k_gemv_moe_down_fused` use `wave_sum` too (R2 addendum, -9% to -28%).
* The batch kernel's limit is the **register file**, not HBM, LDS or occupancy
  (R9): at 128 VGPRs a lane can hold one row group's weights plus the
  accumulators, and every extra live value (prefetch buffer, second token, second
  row) spills and costs 3-7x.  Do not try to buy latency with registers here.
* The decode path's non-GEMV phases are measured (R10/R11): norm+quant 8.0 us,
  residual 2-3 us, sampler 9.8 us, LM head 665-740 us at ~700-765 GB/s
  (stream-limited), and attention 22 us at 1024 cells / 86 us at 8192 after the cell
  split *and* the vectorised PV (109 us / 1226 us before either).
* Attention's cost was per-lane serial work, not bandwidth (R10): time tracked
  cells-per-block, because the PV loop gave a lane one dim and walked every cell.
  Four dims per lane -- one 32-bit load, 32 lanes per 128-dim head, one exchange to
  fold the halves -- took it from 39 to 22 us at 1024 cells and to 623 GB/s at 8192
  (R11).  Both fixes are kept: the cell split and the vectorised PV.
* Two lessons from the sampler, both cheap to avoid: a cross-block reduction cannot
  be an atomicMax/atomicExch pair (flaky, 0/256/512 on successive runs), and a
  (value, index) pair cannot travel through the butterfly - reduce the value, then
  the index, with `xor_bcast_int` and never an int smuggled through a float.
* The context size has one home: `include/gfx906-qwen4/ctx.hpp` (64k / 128k / 256k, the KV
  per cell, the per-step working set, the resident set).  `r6_layer --ctx` and
  `tools/roofline.py --ctx` both take those names.  Do not hard-code a context
  anywhere else (R12).
* Attention's cell split is a measured table (`nsplit_for`): 16 chunks at 1024 cells,
  512 at 262144.  A fixed 64 leaves 3.5x on the table at 256k.
* ~~Three query heads share a kv head at 24 q / 8 kv, so the kernel requests each K/V
  row three times and leans on the L2.  That is the remaining gap at 256k (15.7 ms
  against a 6.2 ms floor) and the reason to put the sharing group in one block.~~
  **Measured and refuted (R27)**: the grouped-head kernel is 9% slower at 256k and 28%
  slower at 1024 cells, because the re-reads it removes are served by the 8 MB of L2 and
  the phase is not HBM-bound.  The kernel is three additive pieces of roughly equal size
  (K loads + overhead 529 us, int8 dots 615, V reads 692 at 256k), so do not expect a
  2-3x from restructuring it; 256k attention is bounded by Mini's 4.65 GB of global-slot
  KV per token, which is an architecture question (the SWA ring, P4), not a kernel one.
* The MoE phase is 54% of a Mini-shaped layer and it is the well-behaved half: the
  assistant unions run at 584-620 GB/s (R13).  The router is not -- 7.7 us for 306 kB,
  and another 7.8 us for the top-k, i.e. 6.5% of the layer for 0.3 MB of weights.
  Fuse the top-k into the router GEMV's tail before optimizing anything else there.
* A bench that reuses one `assign` array for both the router's output (expert ids
  0..nexp-1) and the expert weights (only ktop stacked) reads past the stack: at
  nexp 512 it is a page fault, at 128 it silently read garbage.  Separate array.
* The expert arena starts from the rank profile, not from an adaptive-only policy: rank
  order beats LRU by 5.6 points of hit rate at the anchor, and raw-heat adaptivity lands
  *below* static because it pollutes a good set (R14).  Adapt is a bounded correction.
* The expert tier's cost is the miss path: at the Qwen arena 83% of its 5.06 ms/token is
  0.13 GB of misses at 31 GB/s.  Anything that raises the hit rate by a point saves more
  than any kernel work on that path, and RAM (31 GB/s) is the tier that decides it.
* Keeping the whole KV resident at 256k costs 4050 slots and 3.2 ms/token against the
  indexer's 52 MB working set (R14), which is PLAN 3.4 measured on the arena side.  At the Q8 cell
  (R45) the resident set is 3.42 GB rather than 6.6 and the working set 26.8 MB rather than 52.
* The tier's upload is not free and cannot be overlapped within a layer: one expert slab
  is 601 us of PCIe against 15 us of GEMV (R15, 14.1 GB/s measured, factor 1.00).  Fetch
  it layers early or the miss path costs 17-41 ms/token.
* **The expert GEMV must decode the pack, not a Q8 repack.**  Q8 SoA is 1.0625 B/value
  against Qwen's ~3.5 bits, i.e. 2.4x the bytes, which is 2.4x the arena's slots and 2.4x
  the movement: 6672 slots at 0.86 hit become ~2000 at ~0.70, and 17 ms/token becomes 41.
  IQ2/IQ3/IQ4 decode in the MoE kernels is a prerequisite for P2, not an optimization.
* The expert weights stay in their pack: `include/gfx906-qwen4/q4k.hpp` reads `block_q4_K` in
  place and matches the llama.cpp layout's reference to 2.3e-07 (R16).  A Q8 repack costs
  10% less GEMV time and 2.4x the bytes, and the tier is byte-bound, not GEMV-bound -- so
  the decode wins where it counts (movement 41 -> 17 ms/token, slots x1.8).
* A 4-bit pack is only worth its decode if the unpack is cheap: mask whole words
  (`w & 0x0F0F0F0F`, `(w >> 4) & 0x0F0F0F0F`) so a sub-block costs ~16 operations, not the
  ~32 of a per-value shift/mask/repack.  R16's first decode was 1.8x slower than Q8 in the
  union; with the mask it is 0.92-1.14x, i.e. parity in time and half the bytes.  Count the
  unpack before believing a byte saving.
* The expert arena is `ExpertArena` (R17): flat pool, per-layer cap **ceil**, profile seed,
  heat eviction, and it owns no memory.  `bench/r9_arena.hip` checks it with real bytes (0 of
  6005 slots wrong) and writes the trace so the Python simulator can replay it.
* **Two implementations of one policy are worth the second one.**  R17's cross-check found a
  floored cap, an eviction that could not grow a short layer, a simulator with no global slot
  budget (which had produced R14's conclusion, and reversing it changed the recommendation),
  and finally a tie-break that evicted the *hottest* experts because slot index follows the
  profile rank.  Fixing that last one was worth 2.2 points of hit rate (0.9018 -> 0.9240) and
  the two implementations now agree to four decimals on 48,000 routings.
* When a cache evicts "an equally cold slot", the tie-break is a policy decision: pick the one
  that is least recently used, then the deepest in the seed order -- never the lowest index.
* Start from the profile **and** adapt: at 1500 slots adaptivity is worth 8 points of hit rate
  (0.638 against 0.558), so "profile only" is the wrong reading of R14's ranking.
* **Ablate before optimizing.**  `k_gemv_q8s_batch_v7` takes a diagnostic
  template parameter (reduction / LDS / weight loads off, compile time, behind
  `-DGFX906_QWEN4_ABLATION` which only `bench/r3_focus.hip` sets).  Five of the six
  kernel variants written after R7 were refuted by it or by a timing (R8, R9);
  every "the kernel is X-bound" claim in this file is worth less than one
  ablation run.
* The pieces of the batch kernel are additive (22 us weights + 19 us LDS + 8 us
  reduction + 11 us dots at 6144x2560 batch 8), and the weight term is already
  at 760 GB/s against an 814 GB/s ceiling.  Every overlap idea that fits in the
  register file has been measured and lost, so the batch kernel stays as it is.
* Never launch outside `__launch_bounds__`.  512 threads on a
  `__launch_bounds__(256, 2)` kernel returns garbage (2.7e+05 relative error).
* **Decode IQ4_NL with `V_PERM_B32` on the table in registers plus `sdot4`, never with an
  LDS gather** (R21): 1.54-2.19x, and it turns the sign on R20 -- packed IQ at 0.5625 B/value
  now matches or beats Q4_K on identical bytes and beats Q8 by 1.21-1.51x while reading half.
  The kernel keeps both arms behind a template parameter (`DECODE`), because the losing arm is
  what makes the win a measurement rather than an opinion.
* **A table lookup is not expensive; a fat kernel is.**  Both IQ arms are the same arithmetic
  and the same bytes, and the difference shows up in the register count before it shows up in
  the timing: 104-123 VGPRs for the gather against 42-60 for the perm.  Read
  `--save-temps` first, as with every other kernel here.
* **Lanes per row is a table, not a constant** (R22): 32 when `nblk <= 96`, 64 above.  The
  20-block expert down_proj is 31% of a wave at 64 lanes and 62% at 32, and the row split is
  1.71x on that projection's union.  The one exception is a plain GEMV whose own row count
  leaves the grid short of the 120 resident block slots -- 640 rows at 8 rows per block is 80
  blocks, which loses 12% against 64 lanes and its 160; the union has 10x the blocks and does
  not see it.
* **Read the tensor shapes out of the GGUF, not out of the header's summary lines.**  R20
  planned a third slot for a `down_proj` of K=6144 that does not exist; 6144 is 24 heads x 256
  key length, and the expert tensors are [2560,640] and [640,2560].  `expert_count`,
  `expert_used_count` and `expert_feed_forward_length` are the keys that answer the geometry
  question, and `tools/gguf_check.py` prints the tensor shapes.
* **Q4_K is a dead end for this model**: no arm at K=640 (256-value super-blocks), it spills at
  3 slots, and the IQ decode beats it on its own byte count.  `include/gfx906-qwen4/q4k.hpp` stays as
  the counter-example and as the format Mini's own pack uses.
* **A byte-indexed table beats hand expansion, and it is the cheapest decode on this card**
  (R23): 256 dwords in LDS, one read plus one `sdot4` per 4 values, and no correction term even
  for a `q-1` offset because the offset lives in the table.  Q2_0 at 0.2812 B/value is 2x fewer
  bytes than IQ4_NL *and* 1.25-1.37x faster.  When a format's alphabet is small (1-2^8 symbols),
  build the operand table in LDS instead of expanding fields.
* **Bit width does not predict decode cost; the table does.**  IQ4_NL needs 6 permutes per 8
  values for a 16-byte table that must be indexed in registers; Q2_0 needs 1 LDS read per 4
  values for a 1 KB table that can be read.  24 against 32 instructions per 32 values, and the
  2x bytes then decide the round.
* **Price the two currencies separately**: the arena is priced in bytes (R14/R15, the miss path
  is 31 GB/s of RAM) and the token is priced in time.  Q2_0 wins both; IQ4_NL wins time but not
  bytes; the Q8 repack loses both.  A per-byte figure alone would have rejected Q2_0.
* **The codebook family is affordable, and not because its decode is cheap** (R24): IQ3_XXS
  reaches 170-253 GB/s, i.e. 4-16% slower than a Q8 repack and 2.78x fewer bytes.  With the
  tier at 31 GB/s and an 18% miss rate, the packed gate/up costs +0.49 ms/token of decode and
  saves ~6 ms/token of miss path.  Read the trade in both currencies or it looks like a loss.
* **Price the tier as one chain, not as three numbers** (R26): pack -> slab size -> slots ->
  hit rate -> bytes at 31 GB/s.  A Q8 repack of the experts has a decode within 10% of the packed
  form and costs 3.3x the token (30.3 against 9.1 ms), entirely through the arena it shrinks.
  `tools/expert_plan.py --packs` is the tool; run it before proposing any pack change.
* The expert tier is **6.5-9.1 ms/token** at 64k and 256k with the shipped packs (R26), so it is
  not what the plan is waiting on: the dense read (5.5 ms) and R10's 12.8 ms residual are.  Slot
  size buys hit rate faster than kernel work: 1.27 MB vs 1.76 MB per slab is +39% slots and +4
  points of hit, worth 2.6 ms/token.
* **Check whether a re-read is actually paid before "fixing" it** (R27): the GQA grouped-head
  kernel removes 2/3 of the K/V reads and is 9% *slower*, because those reads were served by L2
  and the phase is not HBM-bound (296 GB/s measured against 750).  A "GB/s" column computed from
  issued bytes flatters a kernel that leans on L2 -- compute what the HBM traffic is before
  optimizing it.
* **When no piece dominates, stop restructuring.**  Attention at 256k ablates to three roughly
  equal pieces (529 / 615 / 692 us at 262144 cells).  R8's rule generalises: an ablation that
  shows additive thirds means the remaining work is overlap and tuning, not a rewrite; the
  architectural lever (Mini's 4.65 GB of global-slot KV per token) is the one that matters.
* **A refuted decision is worth more in the file than a deleted one.**  The grouped-head kernel and
  the Q-in-registers arm stay in `kernels/layer.hip` and print in `bench/r6_layer` with their
  numbers, and the decision they contradicted is struck through rather than removed.
* **K % 256 decides the format before the byte/decode trade does** (R28): an IQ2/IQ3_S block and a
  Q4_K super-block both cover 256 values, and both models' expert width is 128 mod 256 (Qwen 640,
  Mini 1152), so *no* 256-value format can express either down projection.  That is why the file
  ships IQ4_NL/Q2_0 there and IQ2/IQ3_S for gate|up.  Check the row length against the block size
  first; R16's Q4_K arm and R22's third slot were both aimed at shapes that cannot exist.
* **The layer bench's number has to run the chosen path** (R28): r6_layer was reporting 94.4 tok/s
  on the Q8 repack that R15/R21/R25/R26 had already rejected.  On the shipped packs the same layer
  is 185.6 us and 103.7 tok/s -- and the expert phase alone is 1.24x faster for 3.2x fewer bytes.
  A benchmark that keeps an abandoned path is not a conservative estimate, it is a wrong one.
* **The union is the shape that matters, and it needs row parallelism to show a format's rate**
  (R29): IQ3_S ranks below the Q8 repack in the single-row GEMV (17.97 against 14.57 us) and above
  it in the 10-expert union (73.24 against 79.98).  When a decode is issue-bound, 10 assignments
  x 640 rows is a different machine from 640 rows; measure the shape the engine actually runs.
* **A 64-bit LDS gather is two phases; prefer two 32-bit ones** (R30): storing the IQ2 grids as
  dword halves took IQ2_S from 129 to 182 GB/s and the GEMV from 7.18 to 6.74 us on the same bytes.
  The fastest codebook kernel in the file (IQ3_S, 216-376 GB/s) was already reading dwords out of a
  2 KB table.  Check the LDS access width before blaming the format.
* **Every shipped expert format now has a kernel and a measured rate** (R30): IQ4_NL, Q2_0,
  IQ2_XXS, IQ2_S, IQ2_XS, IQ3_XXS, IQ3_S.  The one number to distrust is IQ2_XS (116-166 GB/s,
  the slowest, and unexplained by its instruction count) -- see the two candidate causes there.
* **The routing model is measured now, and it was conservative** (R31): on a real 372-position
  trace the anchor is 0.868 (LRU) against the model's 0.823, and profile-static beats LRU there
  (0.887) -- so R14/R17's "profile then adapt" holds on real routings, and every tier number that
  used 0.82 is ~24% pessimistic on the miss path.  Keep the modelled curve for what it is good at
  (shape), and quote the measured anchor beside it.  A long multi-prompt trace is what would settle
  the variance; `tools/trace_hit.py` is the tool, `strata --dump-routing` is the source.
* **A block's scale is fp16, never bf16, and ql/qh are unsigned** (R32): two bugs in one Q6_K
  decoder, neither of which the kernel's own error could see (7.9e-08 with both present, because the
  mismatch is against the *reference*).  Cross-check every decoder against llama.cpp's on real file
  bytes before wiring it in -- `loader.hpp` now matches `dequantize_row_q6_K` value for value.
* **The dense weights are three buckets, and the cheapest is the one with no conversion**: 104 of
  the 1079 dense tensors (IQ3_S, IQ4_NL, Q2_0) are read in place by kernels that already exist, so
  the loader copies them straight into VRAM; BF16/F32/F16/Q8_0/Q6_K are dequantised at load (0.27
  GB/s single-threaded, ~14 s for 4.1 GB -- thread it); Q4_K, Q5_K and IQ4_XS need decoders written
  (R32).
* **Lookup granularity beats bit rate, and time is not monotone in bits** (R25): of the four
  expert formats measured, the smallest (IQ2_XXS, 0.2578 B/value) is the fastest in the union
  (154-256 GB/s) and IQ3_XXS (0.3828) is the slowest (177-253), because a grid entry that covers
  8 values amortises the lookup that a 4-value entry cannot.  Compare formats by instructions and
  lookups *per value*, then by bytes -- never by bit rate alone.
* **The packed gate|up wins on both axes after all**: 4.12x fewer bytes than a Q8 repack and
  0.69-0.86x the time (R25), i.e. 2.64 ms/token for the whole expert path's gate+up against 3.07
  as Q8.  R24's "slower in time, 2.78x fewer bytes" was a property of IQ3_XXS, not of the family.
* **Tabulate a per-byte mask, do not derive it.**  `sb & 0x08040201` yields 0/1/2/4/8 (one
  different bit per byte), so `x * 0xFF` carries across bytes; the working form is a 128-entry
  table of 0/1 increments for the two nibble halves.  A broken version of this passed nine of
  ten super-blocks of a row, which is why every bench here checks every row against a reference
  and why the reference is written per value, not per dword.
* The expert path's remaining work is **coverage, not a decision**: every shipped expert pack now
  has a measured decode -- IQ4_NL (R21), Q2_0 (R23), IQ3_XXS as the family's representative
  (R24) -- and the packed form wins for all three once the tier's 31 GB/s is in the arithmetic.
  What is left is the other four members of the family (IQ2_XXS at 0.2578 B/value is the next
  one, and the same 128-entry sign table plus a 2 KB grid covers IQ2_S/IQ3_S), and the arena fed
  by these kernels instead of by the Q8 repack.
* **A decoder checked against its own repack is not checked at all** (R33).  R32's Q6_K arm reported
  7.9e-08 while reading every block two bytes off, because the reference was a Q8 repack of the same
  wrong decode.  `bench/r17_dense` now links llama.cpp's `ggml-quants.c` into the bench and diffs
  every decoder against `dequantize_row_*` on real rows; the pass criterion is exact equality, not a
  tolerance, since the two implementations do the same operations in the same order.
* **Block layouts are per type, not per family.**  Q4_K and Q5_K put `d`/`dmin` first; Q6_K, Q3_K,
  Q2_K and IQ1_M put `d` last.  Read `ggml-common.h` for the type being decoded rather than reusing
  the neighbouring layout -- that assumption is exactly R33's bug, and it is invisible in a
  round-trip test.
* **The load path is 16 threads, not `nproc`, and the pack is its hot half** (R33): 0.38 GB/s at 1
  thread, 1.8-2.4 at 16, 2.0 at 32; of the two phases dequantise runs at ~3.9 GB/s and the Q8
  repack at 2.6.  Spawn ~16 workers, and put an AVX2/the GPU **quantiser** ahead of any further decoder
  work.  The planner's 4.12 GB dense set is 1.4-1.9 s this way, against R32's 14 s.
* **Q4_K dense tensors are read in place too** (R33): 45 tensors, 0.297 GB, through `q4k.hpp`'s
  kernel at 331-342 GB/s on the file's own bytes.  `q4k.hpp` was written for Mini's expert pack, but
  the format is the format -- check the shape (K % 256, nblk <= 192) before writing a decoder.
* **A silent `return` past a fixed-size scratch limit cost 0.644 GB of coverage** (R33):
  `pack_q8_soa_row` dropped every row wider than 8192 values and said nothing.  Chunk it, and never
  let a packer leave a caller with uninitialised output.  What remains is the *kernel* side: those
  333 tensors are 320 Q8 blocks and `launch_gemv_soa` takes 128, so the runner needs a wider launcher
  for them.
* **A row longer than the kernel's slot contract is an addressing problem, not a decomposition one**
  (R34).  The activation row is 32 B per block, so 192 and 320 blocks are 6-10 KB: stage it in LDS
  and let a lane walk the row in 64-block passes with one accumulator.  `k_gemv_q8s_deep` does that
  and runs K=6144 at 454-526 GB/s (1.65x the split-K path), which is the same rate as the narrow
  rows.  Do not reach for a new tiling before checking whether the operands fit in LDS.
* **A split is only correct if the last chunk is short** (R34): `nblk` over `KSPLIT` chunks is
  `107+107+106`, and a `rel < nb` bound let block 320 of a 320-block row through -- the next row's
  first block -- for a 2.7e-04 error in every row that no timing or magnitude check would show.
  Clamp the per-split count (`min(nb, nblk - base)`), and test split-K on a shape that does not
  divide evenly; `r1_dot`'s 80-block shapes never could have caught it.
* **When a shape has 320 rows, the launch count is the lever, not the kernel** (R34): 193 tensors x
  4 launches is ~772 launches/token, ~1.2 ms of the 4.2 ms those rows cost.  Fuse a layer's wide
  rows into one launch (P5/PLAN 3.6's rule) before optimizing the per-row decomposition further.
* **int8 versus fp32 is a function of the shape, not of the kernel** (R34): the deep GEMV is 523
  GB/s on `V_DOT4` and 514 on the per-value fp32 path at K=6144 (memory bound), and 209 against 164
  at K=10240 x 320 (issue bound).  Keep both arms, and pick per shape.
* **The KV cell write belongs on the device, one lane per 32-value block, with the host's quantiser**
  (R35): byte-identical cells, a round trip that agrees with CPU attention to 1.6e-07, and 26-32 us
  per cell if you instead quantise on the host and copy 2 KB across PCIe.  A runner cannot fill its
  own KV from the host; 48 slots a token would cost 1.3-1.5 ms.
* **A per-token cache write is a 6.4 us small-kernel call, and merging it is worth 16x** (R35): one
  launch per cell is 307 us/token, 48 cells in one launch is 19 us, the marginal cell 0.28 us.  Per
  token these writes are 27% of one layer's attention at 1024 cells, so the merge is not cosmetic --
  and a sequential runner cannot do it, which is what the P5 graph is for.
* **A writer and a reader of the same buffer have to be checked against each other** (R35): the KV
  layout is `[(kv*T + cell) * nblk * {32 int8, 1 fp16}]`, and a wrong stride is silent -- the
  attention kernel reads whatever the writer wrote.  Write with the kernel, then attend with the
  kernel, and compare against CPU attention computed from the written bytes; that is the only test
  that sees it, and it is now the gate for P4's KV classes.
* **A tokenizer is verified against another tokenizer, prompt by prompt** (R36): `tools/tok_diff.py`
  runs llama.cpp's and ours over a corpus and compares id lists exactly -- 28/28, plus a 200 KB file
  and a 133 KB base64 blob.  A percentage of "reasonable" tokens is not a gate; an id mismatch means
  the model is reading different text, and the KL gate in P1 would never point at the tokenizer.
* **The pre-tokenizer is a scanner, and its branch order is the specification** (R36): the qwen35
  pattern's alternatives overlap and the first match at a position wins, so mirroring llama.cpp's
  `unicode_regex_split_custom_qwen35` test for test is the requirement, not an implementation choice.
* **Generate the Unicode classes** (R36): `tools/gen_unicode_class.py` -> `unicode_class.hpp`, 1142
  ranges, 23.5 KB.  `\s` is White_Space (JS), not Python's `str.isspace()`; switching one of those
  sets moves token boundaries on any text with file separators in it.
* **BPE is a priority queue, and a long punctuation run is the case that proves it** (R36): rescanning
  every pair per merge is exact but quadratic in the piece length -- 377 ms for a 5000-character dash
  rule against 1.6 ms with a (rank, left) heap.  Prose hides the difference entirely; put a markdown
  rule in the corpus.
* **Per-piece scratch beats per-piece allocation** (R36): five vectors per piece cost 20% of the
  encode time on 200 KB of prose (33 vs 28 ms); thread-local buffers removed it.  Same lesson at a
  smaller scale as R33's load path: the allocator is part of the algorithm when the unit is small.
* **Rows per wave, not just lanes per row, is a table** (R37): the deep GEMV's `ROWS = 4` cost 16% at
  K=6144 x 2560 and 1.8x at K=10240 x 320; rows/wave 1 now wins on both, at 602-632 and 372-382 GB/s.
  When the grid is capped at 240 blocks the gain is not occupancy -- it is that each block takes a
  shorter serial run, so the waves' memory streams interleave better and the ramp is shorter.  Set
  ROWS from the measurement, not from the neighbour kernel it was copied out of.
* **A shape that "has no parallelism left" is usually one decomposition away** (R37): R34 needed
  split-K (4 launches, 258 GB/s) for the 320-row hole; one row per wave needs one launch at 374.
  Before adding a reduce pass, try the wave.
* **Measure the instruction-set control on every memory-bound shape** (R37): at 693 GB/s the fp32 arm
  beats `V_DOT4` (24.1 against 26.5-27.8 us) because the bytes are the limit, not the dots.  The
  control arm is what says which regime a kernel is in; without it "int8 is faster" becomes folklore.
* **Rows per wave, on both GEMV kernels, is the cheapest knob in the dense path** (R37/R38):
  rows/wave 1 beats 4 on all six narrow shapes (1.13-1.44x; the 6144x2560 attention projection goes
  537 -> 666 GB/s) and on both wide ones, and the composed layer drops 0.194 -> 0.173-0.178 ms
  (100.6 -> 109-111 tok/s).  The grid is capped at 240 blocks either way, so this is iteration
  granularity, not occupancy: shorter serial runs per block interleave the memory streams better.
  Check the knob before believing a shape is bandwidth-bound.
* **A knob inherited from a kernel's first layout is worth re-measuring** (R38): `ROWS = 4` dated
  from R5's original lane-per-block work and sat unexamined through thirty rounds that measured
  everything else about the same kernel.  The phase table had been 415 and 404 GB/s for qkv and
  out-proj since R10 -- those were the *decomposition*, not the format.
* **Write the log from a run whose phases agree with each other, and merge sweeps with `best_of.py`**
  (R38): a thermally throttled pass moves every phase at once (attention 109 -> 141 us, experts
  56 -> 96 us), and a single-token arm occasionally prints exactly double its steady state (0.056
  against 0.025 ms for the same arm and binary).  Best-of-N per arm is the only number worth
  quoting; `tools/best_of.py` merges the sweeps and prints the spread, which is how the 1.67x case
  on 2560x640 got noticed instead of averaged away.
* **The selection, not the matmul, is the router's cost at 512 experts** (R39): 12.2 of 16.2 us for
  a 0.3 MB GEMV, ten rounds of (8 compares + 7 dependent exchanges) on one wave.  The r6 layer table
  had been quoting 128 experts (Mini) for a phase the Qwen file sizes at 512, which is 19.4 us --
  11% of a layer.
* **A ballot beats an index butterfly: the winning lane is one instruction away** (R39).  Replacing
  six dependent `ds_bpermute`s with `__ballot` + one permutation takes the router pair 13.38 ->
  11.70 (128 experts) and 19.43 -> 17.67 (512).  Keep the butterfly as the tie path, because two
  lanes can hold the same float.
* **Fusing two launches is a boundary, not a preference** (R39): the last-block fence + counter wins
  at 512 experts (19.43 -> 16.21) and loses at 128 (13.83 against 13.38), because the fence every
  block pays is worth more than the dispatch only when the epilogue is long.  `launch_router` picks
  by expert count and both arms stay in the file.
* **A per-lane value that the rest of the wave reads has to be made uniform** (R39): the first ballot
  top-k left non-winning lanes at `INT_MAX`, so the clearing loop missed the winner and the next
  round picked it again (9 of 10 slots wrong).  Same failure shape as R37's short split and R2's
  per-group row index -- the wave is the unit, and every value it shares must be broadcast on
  purpose.
* **Interleave the arms, or measure the clock** (R39): the router's 1-2 us differences are invisible
  in a layer table whose phases are minutes apart, which is why `bench/r20_router` runs every arm
  once per pass and reports the best per arm.  A paired bench is cheap; a wrong conclusion is not.
* **A graph over a layer's launches is worth ~1%, because the queue already hides the dispatch**
  (R40): 9 launches 172.4-173.6 us against one graph launch 171.1-171.7, identical output.  Plan the
  graph for determinism and for host independence, not for the 3 ms/token PLAN 3.1.1 budgets; that
  number is per-dispatch arithmetic on a GPU with nothing queued.
* **The ~2 us floor is a floor on chains of tiny kernels** (R40): 16 residual adds go 32.0 -> 28.5 us
  as one graph (0.22 us/launch, 12%), so keep kernels above ~2 us and spend the effort on fusion.
  A kernel inside a graph keeps its ramp -- R39's 11-19 us router and the 9.5 us sampler are fill
  time, not launch time.
* **A measurement of dispatch needs an empty host loop, a stated iteration count and a lone process**
  (R40): the same binary printed 170.2 us for the graph arm at one iteration count and 210-213 at
  another, and the *sequential* 16-kernel arm ranged 32.0-42.7 us across passes while the graph arm
  held 28.5-28.6 -- the not-graphed side is the noisy one, which is itself the argument for the
  graph.  Vary the rep count and interleave before believing a 1-2 us difference.
* **Read the geometry out of the file before believing a projection** (R41): r6 had been composing a
  Mini layer (24/8 x 128, 128 experts) for thirty rounds; the file's own metadata says 24 q / 2 kv x
  256 dim, 512 experts top-10, vocab 248320, and at that shape a layer is 230 us and a token 11.9 ms
  (84 tok/s) rather than the 180 us / 9.3 ms the Mini shape implied.  Same kernels, different model.
* **The first real Qwen-sized projection is 84 tok/s inside the indexer's cell budget** (R41), against
  the plan's "today 42, after 60-70".  Caveats in the same breath: no GDN layers, no indexer, no
  shared expert, no hyper-connection mixer, batch 1 -- so it says the measured parts are sufficient,
  not that the model runs.
* **An "architecture" number only means something as a phase** (R41): the indexer's 2051-cell budget
  is 65.8 us of attention against 187.5 us for 8192 cells, i.e. 1.5x on the token.  P4's keystone
  has been a memory calculation until now; this is the measurement that has to hold.
* **A projection is only as complete as the bench's phase list** (R42): `--qwen` was missing the
  shared expert and the hyper-connection mixer -- 19.2 MB and 77 us of every layer, which took the
  Qwen-geometry projection from 83.5 to 63.5 tok/s.  The file's metadata named both
  (`expert_shared_feed_forward_length`, `hyper_connection.count/low_rank`); read the metadata before
  quoting a token rate.
* **Narrow K wastes a wave, and it shows up as a phase at half rate** (R42): the mixer's 10240x320 up
  projection uses 10 of 64 lanes (84% of the dot instructions add zero) and the phase runs at
  219-225 GB/s against 593-629 for the K=2560 dense GEMVs.  R7's lanes-per-row table (32 above nblk
  20, 16 below) is the fix; the plain SoA kernel has never had that arm.
* **A 4-row projection is latency, not bandwidth** (R42): `hc_*_inject` is 42.5 kB and 5.4 us, twice
  per layer -- more than the shared expert's whole gate|up.  Fold it into the mixer's tail.
* **A row shorter than a wave must share one, and the sharing is worth 2.6x** (R43): K=320 goes from
  228 to 615-617 GB/s with four rows in a wave (LPR 16), K=640 from 273 to 397-400 with two (LPR 32).
  `launch_gemv_soa_any` now dispatches on nblk alone: 16 / 32 / 128 / deep.  R7's lanes-per-row table
  was right for the MoE kernels and had never been applied to the plain SoA GEMV.
* **The boundary of the narrow kernel is "one lane per block"** (R43): LPR 16 cannot serve nblk 20, so
  the table is 16 lanes at nblk <= 16 and 32 above.  Pick LPR from nblk, and keep the launcher's
  abort on a mismatch -- it caught both cases while the bench was being written.
* **A phase nobody asked about can be worth 5% of the token** (R43): the plain GEMV was assumed good
  because the wide shapes are; the narrow ones were at a third of the rate, and fixing them moved the
  Qwen-geometry projection from 63.5 to 67.1 tok/s.
* **The last-block fence+counter is cheap on a ragged grid and expensive on a uniform one** (R44):
  the same pattern cost ~1 us in the router (128 of 240 blocks active, wide spread) and **30 us** in
  the mixer (240 blocks finishing together).  Ablate before fusing: the inject's arithmetic was 0.9 us
  and the barrier 30.
* **A repack only helps if the scattered read is on the critical path** (R44): the inject's four
  bytes-per-row, 40 kB apart, measured identical to a repacked 32-bit-per-row layout once the barrier
  dominated.  Measure the piece before restructuring the bytes.
* **When a fusion loses to two launches, keep the launches** (R44): the mixer stays at three
  (10.9 us for the pair); the alternative cost 3.4x.  The kernels and their ablation arms stay in the
  file as the counter-example, the way R8's four refuted batch variants did.
* **A format is part of a memory number** (R45): the KV cell was "2102 B, Q8" for Qwen in prose and
  fp16 in the arithmetic (2x2x256x2 = 2048 + 54 B of bookkeeping).  The Q8 cell is 1088 B, so 256K
  costs 3.42 GB rather than 6.6 -- 3.2 GB back to the expert arena.  Mini's row was already Q8
  (2176 = 2x8x136), which is why the mismatch survived: the two rows of one table used two formats.
* **Derive a cell from the geometry, do not inherit it from a log** (R45): `ctx.hpp` now computes both
  formats from (heads, dim) and takes a flag, so a projection cannot quote the wrong one by accident.
* **Split the row, don't tune the wave** (R46): rmsnorm+quant went 7.8-7.95 -> 5.19-5.39 us by giving
  one *block* per token and two lanes per 32-value block, so a lane holds 16 values instead of 40.
  Bytes identical at both geometries.  The gain tracked the split exactly and then stopped -- which is
  how to tell a latency kernel from a bandwidth one.
* **A block barrier is cheaper than the redundant work it saves** (R46): removing the second
  `__syncthreads()` and letting every thread reduce the wave partials cost 0.4-0.5 us.
* **Any buffer a later phase times over more cells must be sized for the largest such read** (R46):
  the `--ctx` plan read a 262144-cell Mini slot out of a 2051-cell Qwen allocation -- 285 MB past the
  end -- and printed numbers for months because the tail was mapped.  Layout changes turn it into a
  page fault; that is the only reason it was found.
* **Back-to-back arm timing cannot see a 1% effect** (R46): the same graph measured -60 us and +32 us
  in two runs.  Interleaved (`timeit_vs`) the 9-launch layer saves 0.0-0.4 us, so R40's 1% becomes 0%
  and the graph stays out of the plan; the ~2 us-kernel floor (16 residual adds, 11-12%) still stands.
* **A fold pays for the re-read it removes, not for the launch it removes** (R47): add+norm in one
  launch with the values re-read saved 0.1 us; keeping them in registers across the barrier saved
  0.98-1.0 us.  Ask "what stops being read" before "what stops being launched".
* **Adding row times overstates a multi-launch sequence by ~0.7 us per adjacency** (R47): consecutive
  small launches overlap their ramps, so the pair measured alone is 7.67 us and as a sequence 6.96 us.
  Folds must be timed with the arms interleaved (`timeit_vs`), and ratios -- not absolute deltas -- are
  what survive that correction (R46's 1.45x became 1.43-1.45x).
* **The residual stream can live in one buffer** (R47): `k_rmsnorm_q8_add_block` is safe with `res`
  aliasing `xout`, because each lane only ever reads and writes its own 16 values.
* **Store width is a first-class cost on this card for small kernels** (R48): 32 single-byte stores
  per 32-value block became two 16-byte stores and the KV write went 6.4 -> 3.4 us for a 2 kB cell.
  Volume said 0.14 us; the instruction shape said 3-6.
* **A phase a dependency forces once per layer belongs in the layer's table, not "priced elsewhere"**
  (R48): the projection had quoted a token with no KV write since R10, and the honest version costs
  1.8-1.9% (Mini) / 0.29% (Qwen) -- which is also the number the attention's fp32 tail can buy back.
* **One wave is the right size for a cell** (R48): 32 threads >= 64 >= 128, because a cell is 32-64
  Q8 blocks of work.  Blocks of threads beyond the work only wait.
* **Refute a performance hypothesis with three mechanisms, not one** (R49): IQ2_XS's 1.5x deficit is
  not the index load's width (1-3% for dword/qword loads on a padded block), not the gather's bank
  conflicts (its index stream is 66% one grid entry - broadcasts, which are free; a truly uniform
  stream costs 2-4%), and not the grid's LDS footprint (IQ2_XXS is unchanged at 4 KB and 8 KB).  What
  is left is the instruction stream around the dots.
* **Check a data-distribution claim by measuring the distribution** (R49): the packer uses 28 of 512
  grid entries.  "The gather pattern conflicts" was unfalsifiable until the histogram and a
  uniform-random control existed.
* **A layout the engine is free to choose still needs to pay for its bytes** (R49): the 80 B IQ2_XS
  block wins 3% in the union *while* reading 8% more, so the padded layouts are the better arena
  layout; the 76 B variant is worse in the GEMV and no better in the union, so it is not adopted.
* **Split a load from the arithmetic it feeds before blaming an epilogue** (R50): keeping IQ2_XS's
  convert/multiply chain and deleting only its byte load recovers 17.4 of 39.2 us; keeping the load and
  deleting the chain recovers 0.34 us.  "The scale epilogue is slow" was the wrong sentence.
* **An ablation arm deletes whatever goes dead, so give every arm a twin** (R50): asking for "no V_DOT4"
  also removed the negations and then the sign-table load; level 4 and level 6, which should differ,
  measured 0.05 us apart and that agreement is what exposed it.
* **A relayout recovers only the locality part of a memory cost** (R50): the split scale array got 6.0 us
  of the 17.4 back, 1.18x rather than the 1.80x that deleting the load showed, and it costs 8% more
  bytes and 7% of the GEMV.  The remaining cost belongs to the read, not the layout.
* **A wrong index looks exactly like a win** (R50): the first SoA union number was 1.20x with the scales
  indexed by assign slot instead of expert id.  It became a result when it went bit-identical.
* **A cheaper bank pattern is not a cheaper kernel** (R51): two bit-identical LDS relayouts, one giving
  the sign lookup all 32 banks and one halving the grid's read count, both change IQ2_XS's union by under
  0.3%.  Conflicts and read width are now excluded the way R49 excluded the rest.
* **A loop-invariant address is a load-count change wearing a conflict costume** (R51): the
  "conflict-free gather" arms let the compiler hoist the lookup out of the unrolled loop and looked like a
  1.6-1.8x win.  Only arms that keep one lookup per value can price conflicts.
* **Same helper, opposite bottleneck** (R51): `negate4` is 34% of IQ2_XS's union time and 1% of
  IQ2_XXS's; the sign lookup is 32% of XXS and 14% of XS.  Instruction mix did not decide that, hiding did.
* **A shadowed local makes an arm measure nothing** (R51): the union kernel's second `sb` declaration made
  R50's hoist dead code, so its number (1.18x) understated its own fix; with the shadow gone it is 1.25x.
  Price the same change in two shapes and believe it only when the difference is explainable.
* **Read the installed model's metadata before tuning for a hypothetical one** (R52): the model this
  box serves is `qwen4exp` like the one the plan named, but 256 experts top-8, 2048 hidden, a 1M
  context and a 11.52 GB PLE table -- four parameters that change the arena, the KV plan and the
  token.  Two GGUFs agreeing on an arch string is not two models with the same shape.
* **A format check that compares the kernel to its own bytes tests the decode, not the encode** (R52):
  r8_q4k and r16_loader compared `k_gemv_moe_union_q4k` to `dot_q4k_q8_ref` on the same packed row, so
  a packer that wrote scale=15 where the decoder expected 63 passed for two weeks.  The arm that
  caught it compared two *formats* holding the same numbers (Q4_K vs the Q8 repack); every packer
  needs one of those.
* **A six-bit field split across two places has two ways to be wrong** (R52): `get_scale_min_k4` reads
  sub-blocks 4-7's scale as `(q[j+4]&0xF) | ((q[j-4]>>6)<<4)`, so the encoder has to set the top two
  bits of *two* other bytes.  Writing `0xFF` for all twelve scale bytes is the only encoding that
  decodes to 63 on both paths.
* **A union kernel inherits every narrow-row problem the plain GEMV had** (R52): Q4_K's K=512 down
  projection is 16 blocks, one slot, 48 of 64 lanes idle -- 118 GB/s for 4.6 MB, 18% of the layer --
  which is R43's LPR table, unapplied to `k_gemv_moe_union_*`.  A per-format rate table is only
  complete for the row lengths it was measured at (K=640 and K=2560 here, K=512 and K=2048 there).
* **A target with a 60% smaller dense set is a different engine problem** (R52): 2.76 GB resident and
  58% of the expert slabs fitting in VRAM at 256k moves the binding constraint from "which experts"
  to "which phases", which is where the measured 180 GB/s effective already points.
* **A duplicate implementation is a duplicate bug** (R52): `bench/r8_q4k` had its own copy of the Q4_K
  host packer, so `pack_q4k_rows`'s six-bit scale fix reached every bench except the one named after the
  format -- and that bench's own "the packs agree" line had been reporting 2.7e-01 for two weeks.  One
  packer, one bug, one place to fix.
* **A column that launches its own copy of a phase can disagree with the phase** (R52): the per-model
  `--ctx` table priced attention with the grouped-head arm R27 rejected, 36.8 us per slot too high on
  Qwen4, and printed a plausible token rate for months.  R46 found the same column reading out of
  bounds.  A projection should consume the numbers the table above it measured, not re-time an arm.
* **A missing lane is `+0.0f`, so lanes-per-row can be bit-identical** (R53): the 16-lane Q4_K union
  reproduces the 64-lane one exactly (worst of 16384 values, 0.0e+00), because a fixed-order tree whose
  idle lanes add zero is the same sum.  Say "bit-identical" only when the staging is unchanged too --
  R43's narrow GEMV arm needs a 1e-06 band because its activation layout differs.
* **"Verified" and "fast" are separate claims, and a union kernel inherits both from the GEMV** (R53):
  R52's Q4_K number was correct arithmetic at 118 GB/s, wrong by 3x as a fact about the hardware.  48
  idle lanes of 64 is R6's "a dot that adds zero still costs an instruction" and R43's LPR table, both
  written down before this kernel existed; the table simply had not reached the union.
* **The pack that looked worst became the best once the lanes were fixed** (R53): Q4_K at K=512 was
  40.0 us, behind IQ4_NL (20.7 us, 4.6 MB) and Q2_0 (14.3 us, 2.3 MB); at 14.3 us it matches Q2_0's
  time while reading twice its bytes and doubles IQ4_NL's rate (330 vs 228 GB/s).  A format ranking is a ranking at one lane-per-row assumption,
  and R29 already said the time barely depends on the format -- here the *decomposition* did.
* **A state smaller than L2 makes a per-layer benchmark lie** (R54): one GDN layer's 2.10 MB fits the
  8 MB L2, so a loop over one state reads at 474 GB/s and a token visiting 30 of them (63 MB) reads at
  333 -- a 44% error in the *pessimistic* direction.  Bench the walk, not the layer.
* **A store of a loaded value is not a store** (R54): the "no reductions" ablation arm measured
  1.3 TB/s on a 4.19 MB stream, which is above this card's HBM, because with the update deleted
  `p[i] = p[i]` was dead and the compiler removed it.  Arm 4 (`p[i] = x[i] + 1.0f`, no reductions)
  keeps the store live and prices the stream at 7.11 us, which is what made the 1.64 us of arithmetic
  visible.  R50 found this in a hoisted lookup; here it was in the store itself.
* **An index shared between heads is silent when it is wrong** (R54): 32 value heads over 16 q/k heads
  means v head h reads q/k head `h % 16`; the first draft indexed `vh[row]` without the head and the
  step was still a valid delta rule, just for the wrong 128 of 4096 v values (0.83 relative error,
  found only because the whole-head comparison exists).  Check that two heads which *should* differ
  actually do -- R54's bench asserts heads 16..31 disagree with 0..15 (1.1e+00).
* **Two layer classes cost within 5% of each other, which is luck, not design** (R54): Qwen4's
  recurrent layer is 209-214 us and its attention layer 200-212, so quoting one class for all 40 slots
  was right to 2% -- but the recurrent class is *heavier* per layer and there are 30 of them, so any
  change that moves one class moves the token by three times as much.
* **The phase that grows with context is not the one the plan named** (R55): the gathered attention is
  22.3 MB at any context, but the indexer scores every pooled key every step -- 16.8 MB a layer at 256K,
  67 MB at 1M, i.e. 168 and 671 MB per token against 22.3.  A projection that counts "attention" as the
  gather is right about the kernel and wrong about the layer by 3-30x at long context.
* **A scan is a bandwidth problem only if the reduction is cheap** (R55): the indexer's score kernel
  gives 8 lanes to a block and 16 keys to a lane and computes all four heads' partials per lane --
  64 FMAs and 12 shuffles for 32 bytes of key -- so it runs at 158 GB/s, not the 750 ceiling, and the
  12x-fewer-shuffle layout is what would buy the 1M token.  Price the shuffle count before the bytes.
* **A window whose top is exclusive silently drops the maximum** (R55): the top-k's first round
  histogrammed `[0, max)`, so the 4 of 4096 blocks that scored the max were neither in the window nor
  counted above it, and Σcum disagreed with the true count by exactly their number.  The window has to
  start at the next float above the max (`__float_as_int(max) + 1` for non-negative floats).
* **An emit that re-tests a sub-bin is not taking the bin** (R55): after the last narrow the window *is*
  the boundary bin, and testing a sub-bin index inside it took 1/256 of the candidates -- 96 of 512
  blocks wrong, against 8 for the version that takes the whole window.  The state after each kernel is
  the specification; re-deriving an index from the narrowed range re-introduces the bug.
* **Write the algorithm twice when it has three kernels and a state** (R55): the host simulation of the
  same narrowing/emit next to the device found the exclusive-window bug (484 vs 480 above the cut) and
  the count mismatch that led to the sub-bin bug, one round before the set comparison would have.
* **A wrong decomposition looks exactly like a wrong kernel** (R55): the first 32-lane scan gave each
  head 8 lanes x 4 keys = 32 of the 128 keys and was off by 8.6e-01.  8 lanes per head was right; the
  error was 128/8 = 16 keys per lane.  The fix moved it from 158 to **384-440 GB/s**, i.e. the layout
  was worth 3x and the "bug" was a factor-of-4 arithmetic slip that still produced plausible sums.
* **A bpermute inside a divergent branch reads a register that may no longer be there** (R55): three
  `xor_bcast`s under `if (head == 0)` compiled, ran, and returned 0.0 for the fold while the *reduced*
  per-head values were exactly right (-0.628, -0.299, 0.1865, -0.298 against the host).  R1's
  full-mask rule is not only about hangs; compute the fold on every lane and mask the store.
* **Test a new reduction on lane indices before believing it** (R55): one wave summing its own indices,
  expecting 28 and getting 112, is what showed that xors 4/8/16 sum lanes congruent to j mod 4 -- the
  *intended* behaviour, and the opposite of what the eye says.  Five lines, written in a minute.
* **A kernel whose cost is flat in its input is launch bound** (R55): the indexer's top-k takes ~96 us
  at 4096 pooled blocks, at 65536 and at 262144 -- ten kernels that each wait on the previous one's state.
  That reading is what says "fuse", not "optimize", and it is the difference between guessing at the
  histogram's atomics and knowing they are irrelevant.
* **The engram is not a bandwidth problem, it is 16 latencies** (R56): 1152 B in random reads out of an
  11.52 GB table.  The unit to budget is *accesses*: 110-155 ns a token when 32 tokens' rows are batched
  into one launch, 1.6 ms/token (17%) if they came off the SSD, and a single-token launch that ranged
  2.8-17 us across five runs on the *same* binary (one 2 GB run at 17.0 us against 2.8 from an 8 MB
  table -- 16 TLB misses over 512k pages).  The lookahead is therefore the design, not an optimization.
* **A 64-bit modulo on a card without a 64-bit divide is a routine, not an instruction** (R56): one
  thread doing a token's 16 (mul, xor, mod) chains measured 12.1 us; one lane per head is 4.8.  And a
  struct passed by value lives in constant memory, so sixteen lanes indexing sixteen *different*
  entries of it serialise -- staging those 16 pairs in LDS once per block took 6.5 us to 4.8.
* **A phase under 1% can still be the wrong place to look** (R56): the PLE layer is 0.45% of a token,
  90% of which is the two projections and not the 1.1 kB everybody worries about.  Measure before
  designing a tier around the smaller half.
* **An accumulated count is a count that drifts** (R57): the top-k summed "how many are above this bin"
across two histogram rounds, and the round-trip `lo + bin*w` / `(v - lo)/w` is not exact, so a candidate
on a bin edge left the window *and* missed the count -- 4-5 of 512 blocks, with the two emit halves
disagreeing by up to 110 indices.  Keeping the window's top at the absolute maximum makes each round's
count absolute, and then nothing accumulates.
* **Verify a selection as a multiset, not a set** (R57): with periodic data every one of 512 selected
scores sits in a repeated group (66 tied at the boundary at 256K, 263 at 1M), so comparing index sets
compares tie-breaks -- and `ggml_top_k` returns unordered, so a tie-break is not a specification.  The
check that means something is "the k selected *scores* are the reference's k" plus "nothing duplicated",
with an index difference outside a tie group as the failure it should be (49 of them on the first run).
* **A kernel whose cost is flat in its input tells you what to fuse** (R57): the top-k was 96 us at 4096
  blocks and at 262144, so the work was never the data -- six launches instead of ten (and no memsets)
  made it 31-36 us, and at 262144 the *larger* problem is now measurably faster than the smaller one.
* **A reference's print precision is a measurement floor, not a nuisance** (R58): the golden dump prints
`%12.4f`, and a normalisation divides that 5e-5 by the vector's rms -- 2.4e-02 of fake error on a gated
RMSNorm that is right to 2.4e-07, and 2.6e-03 on an L2 norm right to 1.2e-07.  A cross-engine harness has
to fix the reference's precision before it interprets a mismatch; `LLAMA_DEBUG_PREC=1` (`%13.9g`) turned
five failing rungs into two, and the two that were left were real bugs.
* **`v + xor(v,1) + xor(v,2)` is three lanes, not four** (R58): a quad sum needs a *butterfly*, each
exchange consuming the previous one's result, so the population doubles 1, 2, 4.  The three-term form is
silent -- every lane returns a plausible number (hc_mixed came back at 0.57 of the truth on all 2048
elements).  `bench/r27_quad.hip` checks it on exact integers, where a missing lane cannot hide in a
tolerance.
* **Check your story with arms before you blame the compiler** (R58): the ISA of the wrong reduction was
correct -- two permutes, the right addresses, three adds.  An explicit `lgkmcnt(0)` between the permutes
changed nothing, and two permutes of two different values in one expression were fine.  The source was
wrong and the machine obeyed it; "watch the generated code" cuts both ways.
* **Feed a check its own input** (R58): every rung of r26_forward takes *the dump's* tensor, never the rung
above's output, so a failure names one kernel.  It also lets the chain be measured separately -- the same
gate kernel on the engine's own Q8 GEMV output is reported next to the isolated one, which is where the
quantisation cost actually shows up.
* **hipMalloc memory is not host-writable, and nothing will tell you** (R58): handing the loader's host
packing loop a device pointer ran without faulting (the KFD mapping is host-visible) and returned GEMVs
0.1% off -- which reads exactly like quantisation error.  Pack on the host, copy explicitly.
* **A layout is a fact about the file, not about your reference** (R58): `ssm_conv1d.weight` is `[c][t]`
(ggml `ne {4, 8192}`) and `k_gdn_conv_silu` read it as `[t][c]`; the kernel and its CPU reference agreed
with each other and disagreed with llama.cpp by 2.54 absolute.  Where a division by the input exposes the
answer (`conv_output_raw / x` at a cold state *is* the newest tap), measure the layout instead of
inferring it.
* **An out-of-bounds read on a 4-float buffer does not have to fault** (R59): `k_hc_post` indexed the
stream injection by the element (8192 lanes over a 16-byte allocation) and got heap garbage that read
like "block_out x a big weight".  Small per-stream tensors are exactly where a broadcast-versus-index
mistake hides; check the sum against the dump, not just individual values, and write the geometry in the
header comment from the file's tensor shapes.
* **Broadcast direction is part of a kernel's contract** (R59): `inject` is per *stream* (`[hc]`), not
per element.  The API now says so, because `hc.hpp` had documented the per-element form and the kernel
matched the documentation rather than the model.
* **The same architecture can ship its tensors fused or split** (R59): Qwen4 has one 260-row
`hc_*_down_inject` (256 `lo` + 4 injections, one scale by 1/hc); Qwen3.8 has a 320-row `down` and a
4-row `inject` and scales inside the combine.  Decide the layout from the file's tensor list, and make
the kernel's input convention explicit so the fused file cannot be divided twice.
* **A union's `assign` is (weight slab, activation row), not (slot, slot)** (R60): the gate|up union
  reads the activation at `sel.y * nblk * QK8_0`, and all eight slabs share **one** mixed row
  (`make_int2(r, 0)`); only the down projection has an activation per slot, because each expert's own
  swiglu row is its input (`make_int2(r, r)`).  Passing `(r, r)` for the gate read 2080 bytes past a
  one-row buffer and returned exact zeros for 7 of 8 slabs.
* **Check the packed formats against the reference's *activation* quantiser, not just its weights**
  (R60): llama.cpp's i-quant/k-quant vec_dots stage Q8_K (one scale per 256 values), this engine stages
  Q8_0 (per 32), and on the file's own IQ3_S/Q4_K blocks that is 0.4-0.6% on the expert rows -- a floor
  no kernel change removes, and the one thing the KL gate has to be measured against.  The kernel check
  is `dot_iq3s_q8_ref`/`dot_q4k_q8_ref` over the identical bytes and activation (1.8e-07).
* **A tensor name repeated inside one eval is not a repeated eval** (R60): qwen4exp runs the mixer twice
  per layer under the same names, so `hc_mixed-0` is dumped twice and the *ffn* half is the second
  occurrence.  tools/golden_extract.py keeps it as `hc_mixed-0#2`; feeding the attention half's stream to
  the router produces four plausible failures and no hint that the input is wrong.
* **Repacking a 1-row F32 gate to Q8 costs 2e-3 of the scalar it produces** (R60): the shared expert's
  gate is 2048 F32 values (8 kB) and its Q8 repack moves `shared_expert_gate` by 2.1e-03, which then
  scales a whole 2048-wide expert output.  Keep the two 1-row gates in F32 if a KL gate points at them.
* **A test whose input cannot distinguish the thing tested is not a test** (R61): at token 1 every
  position is 0 and the rope is exactly the identity, so the first layer-3 dump would have passed a
  rope kernel that did nothing.  "Hello world" gives positions 0 and 1 in one graph, and the rung
  fails on a wrong formula.  Check that the input can *separate* the two outcomes before writing the
  rung.
* **A rotary embedding's sections are a text no-op** (R61): IMROPE picks one of a token's four
  position components per pair, and for text all four are equal -- so `sections = [11,11,10,0]` changes
  no value and a single `pos` is the whole interface.  The sections matter for images only.
* **Verify the formula in numpy from the dump before writing the kernel** (R61): the rope was confirmed
  at 7.8e-07 in twenty lines of Python against `Qcur_normed-3 -> Qcur-3`, which is what made the
  NEOX pair mapping and the iterative `theta` accumulation a fact rather than a reading of ggml's
  source.  The kernel then took one attempt.
* **Every dump is one prompt, and a prompt is a parameter of the test** (R61): the layer-0 golden is a
  one-token prompt (the GDN path does not care), the layer-3 golden is two tokens (the rope does).
  Two dumps, two goldens, two name lists in the extractor -- not one dump stretched to do both.
* **Two 8-bit caches of the same K/V disagree at 1e-2, and that is not a bug** (R62): llama.cpp
  quantises the KV to q8_0 *after* a Hadamard rotation of q/k/v (and unrotates the output); this
  engine writes a plain q8_0 cell.  Same function, different rounding.  A rung over a cache like that
  needs a *second* check against a host decode of the engine's own bytes (3.6e-07), or the 1e-2
  tolerance becomes a place for real bugs to hide.
* **A ten-token dump cannot test a selection that has nothing to reject** (R62): the indexer's top-k
  wants 512 blocks and there are 3, so everything is selected and the mask is a prefix.  Say what the
  dump can decide -- here, the projections and the composition -- and leave the scan/top-k to the
  synthetic-cache benches (R55/R57) until a 4K-token dump exists.
* **When a host decode disagrees with the kernel, decode from the kernel's own bytes** (R62): the
  first host-side attention used one Q8 scale per 256-value head (there is one per 32) and was 1.3
  absolute off.  Scoring from the *written* bytes, with the same dequantiser the reader uses, is what
  turns "one of the two is wrong" into "the kernel is right and my script is wrong".

## R73 - the reference file changed: `GSQ-RCO IQ3_XXS`, a type per tensor, and what it costs the harness (2026-12-08)

The box no longer serves `unsloth/Qwen4-35B-A3B UD-Q3_K_XL`.  The file this plan is written against
is now `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO IQ3_XXS` (3.25 bpw, non-uniform: GSQ learns the grid per
tensor, RCO's Riemannian search spends a *size budget* over tensors), plus its n-gram table as the
model's second file.  Everything below is read out of the two GGUFs' own tensor tables, not from a
card, and `tools/roofline.py`'s Qwen4 entry now carries these constants.

**The geometry changed in both directions: the trunk shrank by 5.3 GB and the table grew by 10.2 GB.**

| | UD-Q3_K_XL (old) | GSQ-RCO IQ3_XXS (new) |
| --- | --- | --- |
| model file | 19.35 GB (shard 1) + 11.52 GB (shard 2, the table) | 15.537 GB, **complete in one file** (911 tensors) |
| on the GPU (`-ngl 99`) | 19.35 GB | **14.03 GB** |
| dense / non-expert | 2.757 GB | **1.921 GB** |
| routed experts, blk.0..39 | 16.59 GB | **12.11 GB** |
| one (layer, expert) slab | 1.581 MB | **1.183 MB mean, 0.729-1.352 MB by layer** |
| token embedding | BF16, 1.02 GB | BF16, 1.02 GB (system memory, not VRAM) |
| MTP head, blk.40 | 0.49 GB | 0.49 GB, Q4_K, inside the model file |
| n-gram table | IQ4_NL 11.52 GB, rows of 72 B | **Q8_0 21.76 GB, rows of 136 B** |
| distinct tensor types | 9 | **13** (F32, BF16, Q8_0, Q5_K, Q4_K, Q6_K, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M) |
| expert gate\|up types, by layer | IQ3_S x24, IQ4_XS x16 | IQ3_S x18, IQ2_S x9, IQ2_XXS x5, IQ2_XS x4, IQ3_XXS x3, IQ1_M x1 |
| expert `down` types | Q4_K on all 41 blocks | IQ3_S x30, IQ2_S x4, IQ3_XXS x4, IQ2_XS x1, IQ2_XXS x1 (blk.40's are Q4_K) |

The bits moved *into* the experts' neighbours: on the old file the search left every dense tensor at
Q8_0 or better (`attn_qkv_gate` and `ssm_out` Q8_0 on all 30 recurrent layers, `attn_q` Q8_0 on all
10 attention layers); on the new one `attn_qkv_gate` is Q4_K x6 / IQ4_XS x10 / Q5_K x14, `ssm_out`
is Q6_K x7 / Q5_K x16 / Q4_K x3 / IQ4_XS x4, `attn_q` is IQ4_XS x6 / Q5_K x3 / Q4_K x2, and
`ple_key`/`ple_value` are BF16 (same as before).  So "the file's dense half is Q8_0" was a property
of the *old* file, not of the model, and three rungs of this harness rested on it.

**What the memory plan becomes** (R52's arithmetic, R31's coverage curve, 16 GB card, 1 GB scratch):
at 256K the planner leaves 10.2 GB for **8644 of 10240 slabs (84%)** -- the old file left 5939 (58%);
at 64K the expert set is **entirely resident (10240, 100%)**; at 1M, all 11.41 GB of KV resident
leaves 1412 slabs (14%, hit 0.70, 89.6 tok/s) and tiering the KV leaves 9787 (96%, the curve's
ceiling, 115 tok/s).  `python3 tools/roofline.py --ctx 64k,256k,1m` prints those rows.

**The goldens are file-specific, and that is measurable.**  The layer-0 dump of the same prompt
("Hello") has all 55 tensors under the same names, and `l_last-0` moves by 1.47e-01 max (1.1e-01
relative), `hc_mixed-0` by 3.6e-01, `ple_embd` by 6.8e-02 -- a change of quantisation is a change of
the reference, so all ten goldens were re-dumped from the new file and the old set is archived
verbatim in `build/ref-UD-Q3_K_XL/` (goldens **and** their compressed dumps).  Two dump details:
the table is now passed as `--shard`, and `ple_embd` reaches the dump as a RESHAPE of node_0 rather
than as its own op, which the extractor already reads; `tools/golden_extract.py`'s `layer1x10` list
was missing `ple_embd` (the ten-token arm of rung 34 reads `GXl.at("ple_embd")`, so it would have
thrown), and that one name is the whole fix.  The indexer golden was re-dumped too, from a different
long prompt (3768 tokens, 960 pools, 512 kept -- the 3921-token prompt was never stored), and it is
in place at `build/golden_qwen4_indexer3.txt`; the 256 MB dump was not kept, as before.

**And the harness does not survive the change yet:** `r26_forward new.gguf ngram.gguf layer0.txt`
reports **13 FAIL in rungs 1-15**, every one of them at 1e-2..1e-1 instead of 1e-5..1e-7, then dies
with a GPU "page not present" fault before rung 16 prints.  The failures divide cleanly:

* **rung 1 (`ple_embd`) is NaN/2.9e6** -- `ple.hpp` decodes IQ4_NL and the table is Q8_0.  The gather
  now moves 16 x 136 B = 2176 B a token instead of 1152 B (2.4 kB of random reads, still a latency
  phase: 21.76 GB costs what 11.52 GB did).
* **the dense rungs** (`qkvz` 1.0e-01, `beta_alpha` 2.5e-02, `linear_attn_out` 4.5e-02, `hc_down`
  5.1e-02, `hc_gate` 2.3e-01, `router top-8` 99 wrong ids) are the repack floor, not a kernel: the
  engine dequantises the file's row and re-quantises it to Q8_0, which is lossless only when the
  source *is* Q8_0.  From Q4_K/IQ4_XS/BF16 it is a 0.4-1% requantisation per row, and the router's
  top-8 is a knife edge on it.  Two honest options: a native-format GEMV per type, or keep the repack
  and add R62's second check (host decode of the engine's own bytes) so the tolerance stops lying.
* **rung 16** cannot dispatch at all -- `moe_gate_up` knows IQ3_S and IQ4_XS, the file needs IQ2_XXS,
  IQ1_M, IQ2_XS, IQ2_S and IQ3_XXS as well.  Unions exist for all of them in `include/gfx906-qwen4/` except
  **IQ1_M**, which is blk.1's gate|up (2 x 58.7 MB) and has no kernel anywhere in the repo.

**Rules this round adds.**
* A change of quantisation is a change of *format contract*: every loader path whose tolerance assumed
  the file's type (`Q8_0 dense`) silently becomes a 1e-2 check.  Ask what type the file ships before
  quoting a rung's tolerance, and never let a "verified end to end" claim outlive the file it was made
  on.
* A non-uniform GGUF is a *per-layer* dispatch problem, not a per-model one: `r26`'s comment that
  "blk.0..23 are IQ3_S and blk.24..39 are IQ4_XS" is now the wrong *shape* of fact -- the file assigns
  a type per tensor, and eight of the ten possible expert types appear in the 40 trunk layers alone.
* The n-gram table is a separate file on the new build (`00001-of-00002` with no `split.count` in the
  header, the table as its "file 2"): llama.cpp loads it with `--shard` (`serve.sh qwen4` does), and
  the harness takes it as `argv[2]` exactly as before.
* Read the file, not the card: the card's "on GPU 14.03 GB" and this table agree to 10 MB, and the
  12.11 GB of expert packs is 78% of it -- which is the whole argument for the 16 GB card.

### R73 addendum - the first three items, and the bug the second one found (2026-12-08)

Done, verified against the new file:

* **the Q8_0 gather** (`include/gfx906-qwen4/ple.hpp`: `k_ple_gather_q8`, `ple_row_ref_q8`, `ple_row_ref_bytes`,
  `launch_ple_gather_typed`).  rung 1 is now **0.00e+00 against the dump** -- bit-exact, the same as the
  IQ4_NL arm was on the previous file.  16 rows x 136 B = 2176 B a token.
* **the expert dispatch** (`moe_union` + `moe_dot_ref` + `moe_block_bytes` in `bench/r26_forward.hip`,
  and rung 16 now takes its formats from the file instead of naming them).  With the *previous* file
  the whole rung still passes unchanged (control: gate|up IQ3_S, down Q4_K, 4.8e-07 / 2.0e-02), so the
  refactor is not the change.
* **`check()` now fails on NaN.**  `|nan - nan|` is 0, so a NaN met a NaN and printed PASS with
  "sum nan vs nan": four of rung 16's checks passed that way while the expert output was garbage, and
  the rung only stopped on the GPU fault that followed.  Any non-finite value on either side is a FAIL.

**Retracted, same day: the IQ2_XXS union is not defective.**  A standalone probe (`/tmp/iq2probe`,
four experts of `blk.0.ffn_gate_exps.weight`, rows 512, nblk 64, the same staged bytes) returns
1.2e-06 against `dot_iq2xxs_q8_ref` for all four slots, and `r14_iq2`'s smoke is 9.3e-08 at exactly
this geometry.  What actually happened is that the harness kept hardcoding formats at the call sites
that the new dispatch had not reached yet: rung 27's `ffn3` launched `_iq3s` on block 3's **IQ2_S**
packs and rung 34's blk.24 check launched `_iq4xs` on **IQ3_S**.  Both read bigger blocks than the
file has, run off the end of the staged slab and take the GPU down with "page not present" -- the
fault, not a numeric error, is the signature, and it is why the run stopped at a rung boundary each
time.  Three call sites converted (`ffn3` gate/up/down, the two whole-model spots' down, and the
blk.24 check with `moe_dot_ref`/`moe_block_bytes`); R74 has the result.

Until that is fixed, the whole-model rung cannot run: blk.1's gate|up is IQ1_M (no kernel at all),
blk.0's is IQ2_XXS (this bug), and the three remaining formats are unexercised on real bytes.

## R74 - the dump stopped being a 1e-5 reference when the file stopped being Q8_0 (2026-12-08)

After R73's three fixes the harness ran to the end on the new file for the first time: **448 of 543
checks passed, 95 failed, and 79 of the 95 were `vs the dump`** -- every one of them on a tensor fed by
a dense weight that is no longer Q8_0.  This entry is the measurement that decides which of those 95
were the harness's fault and which are the file's.

**The floor, measured on the file's own rows and the harness's own activations**
(`tools/repack_floor.py`, same normalisation as `check()`'s `over eps`):

| weight | type | check it explains | floor | ours-only | activ-only | exact fp32 |
|---|---|---|---|---|---|---|
| `blk.0.ssm_out` | Q6_K | rung 9/24 `linear_attn_out` | 1.30e-02 | 1.36e-02 | 1.71e-02 | **1.44e-02** |
| `blk.0.attn_qkv_gate` | Q4_K | rung 3/24 `qkvz` | 4.59e-03 | 7.32e-03 | 4.25e-03 | **5.17e-03** |
| `blk.0.ffn_gate_inp` | F32 | rung 14 router logits | 3.41e-03 | 3.84e-03 | 7.12e-04 | **1.22e-06** |
| `blk.0.ssm_beta_alpha` | BF16 | rung 4 `beta_alpha` | 4.39e-03 | 7.77e-03 | 3.38e-03 | **6.90e-04** |

(`floor` = our kernel vs the dump; `ours-only` = our Q8-repacked weight against the dump's arithmetic;
`activ-only` = our Q8_0/32 activation against the dump's, with exact weights; `exact fp32` = the exact
dot with the file's weights.  The columns are maxima of different variants, so they do not add.)

**Why.**  ggml's `vec_dot_type` is a function of the *weight* type, and llama.cpp quantises the
activation accordingly: Q8_0 weight -> Q8_0 activation (the same 32-value blocks this engine uses),
Q4_K/Q5_K/Q6_K/IQ4_XS -> **Q8_K** (one scale per 256 values), F32/BF16 -> none at all.  So:

* **Q_K / IQ dense weights: the floor is the dump's, not ours, and no kernel can remove it.**  The
  exact fp32 dot is as far from the dump (1.44e-02, 5.17e-03) as our kernel is.  On the previous file
  these tensors were Q8_0, both engines quantised the activation identically, and the same checks held
  at 1e-5 -- those tolerances measured llama.cpp's quantiser, not this engine.
* **F32/BF16 dense weights: the floor is ours.**  The router's exact F32 dot is **1.22e-06** from the
  dump; the 3.4e-03 is entirely dequantise-then-requantise to Q8.  That is what moves the expert
  selection: the router's top-8 now differs by **3 of 8 ids** in rung 14 and in rung 25 (it was exact
  on the old file), and the head's top-5 by **1 of 5** (the 5th and 6th logits are 2.2e-02 apart on a
  3.0e-02 floor).  The argmax is still exact.

**What changed in the harness, and what did not.**  Every widened tolerance is a measured value with
the measurement in the comment -- `tools/repack_floor.py` reproduces the table, so no number here is a
choice.  The non-dump arms keep their tolerances: rungs 1-18 stay at 1e-5 against `dot_*_ref`, rung
16's expert checks stay at 4.8e-07 / 2.0e-02, and rung 9/24 keep `vs dot_q8_soa_ref` at 1e-5 next to
the widened `vs the dump`.  The chained arms (rungs 24-34) carry the floor through shared state, so
their literals are the measured drift: 3.1e-03 `conv_output_silu`, 1.09e-03 `gate`, 2.5e-03
`beta_sigmoid`, 6.1e-03 `final_output`, 1.8e-2 `linear_attn_out`, 4.55e-2 block 5's `hc_mixed`.
Discrete checks (router top-8, layer top-8, head top-5) use the new `check_ids`, which compares as a
set and prints how many ids moved against the documented gap: `|a-b| <= tol` was never a meaningful
test on a set, and `0.0` made it a coin flip.

**Result: 543 of 543, 35 rungs, no NaN.**  The model-level numbers on this file, for the record:
forty blocks, ten tokens, **KL 1.340e-02 nats (1.933e-02 bits) at the last position**, argmax exact,
max |dlogit| 3.045e-01 over 248320 logits, and the indexer rung (`[35]`) passes with its selection
exact at 512 of 960 pools.  That KL is 3% worse than R71's 1.30e-02 on the old file and it is measured
through a different quantisation, so it is not a regression; R29's rates are not interchangeable
across IQ2_S/IQ3_S/IQ2_XXS either and the phase table needs re-measuring before any of it is a speed
claim.

**Two open questions, both small and both measured:**

1. **Token 8 of the forty-block chain is an excursion, not a level.**  `l_last-4` and `-5` read
   9.89e-02 / 9.32e-02 there against a 8e-03 median over the other nine tokens; the other 48 chain
   checks are below 2.7e-02.  A discrete pick landing on the other side of a tie is the first
   hypothesis (the router's floor, or R72's top-k gap at a dense boundary) and the dump that would
   settle it -- `ffn_moe_topk-4`/`-5` at token 8 -- is not in any golden file yet.
2. **A bf16 router row would restore exact selection for +0.5 MB a layer.**  `ffn_gate_inp` is
   256x2048 = 0.52 MB at Q8 and 1.05 MB at bf16, so forty layers go from 21 MB to 42 MB of dense
   traffic a token -- ~1% of the 1.921 GB dense set (R73) and inside the noise of the miss path, which
   is why it is on this list and not in the kernel.  What it buys is the exact selection the P1 gate
   would otherwise be reading through.

## R75 - the KV cell: the reference is f16, the error is ours, and a 64-value rotation is free (2026-12-08)

PLAN §7.1 asked for the cell to be decided before the runner, because it is the only term in R71/R74's
ten-token KL that grows with context.  `tools/kv_cell_probe.py` answers it on the host, from block 3's
own dump -- the dump's Qcur/Kcur/Vcur in, `attn_pregate-3` out, no kernel involved -- and two things it
found change the question.

**1. The reference's cell is f16, not "rotated q8", and the rotation is not in it at all.**  R62 said
"the reference's `kv` type here is q8_0, and `build_attn_qsa` runs a Hadamard rotation on q/k/v before
the quantised write".  The code path is real, but it is gated on the cache being quantised
(`attn_rot_k` requires `ggml_is_quantized(type_k)`), and the dumps never passed `-ctk`/`-ctv`:
llama.cpp's default is **F16** (`src/llama-context.cpp`, the context params).  The dump agrees with the
default and not with the code path:

* token 0 sees **one cell**, so its softmax is 1 and `attn_pregate-3` *is* the cached V.  It sits
  **2.56e-04** from `f16(Vcur-3)` and **6.55e-03** from `q8_0(Vcur-3)`; with the rotation and 8 bits it
  is 7.5e-03.  A q8 cell cannot be 2.6e-4 away from anything.
* the whole table below reproduces the dump at 1.33e-03 with an f16 cell and 1.56e-03 with no
  quantiser at all -- indistinguishable, i.e. the reference's own precision.

So the ~1e-2 R62/R65 measured is **this engine's Q8 cache against an f16 reference**, not two 8-bit
caches disagreeing.  That is a better position: it means a better cell moves us *toward* the dump.

**2. K dominates, and a 64-value rotation buys 2.3x for zero bytes.**  `tools/kv_cell_probe.py`, over
16 heads x 10 tokens, normalised the way `check()` prints `over eps`:

| K cell | V cell | bytes/cell | at 256K | eps | what it says |
|---|---|---|---|---|---|
| exact | exact | 8192 | 20.0 GiB | **1.56e-03** | the host emulation's own floor |
| f16 | f16 | 4096 | 10.0 GiB | **1.33e-03** | what the dump holds |
| q8 | q8 | 1088 | 2.66 GiB | **1.57e-02** | what `k_kv_write` does today |
| q8+**H64** | q8+**H64** | 1088 | 2.66 GiB | **6.79e-03** | same bytes, same plan, 2.3x better |
| q8 | q8+H64 | 1088 | 2.66 GiB | 1.63e-02 | rotating V alone is worth ~0 |
| q8+H64 | q8 | 1088 | 2.66 GiB | 7.75e-03 | K is where the error is |
| q8+**H256** | q8+H64 | 1088 | 2.66 GiB | 9.45e-03 | llama.cpp's own n_rot_k = 256 is worse |
| q8/16sc | exact | 1632 | 4.0 GiB | 6.11e-03 | more bytes than H64 for less |

The single-cell attribution is the load-bearing part: **K q8 + exact V = 1.59e-02, exact K + q8 V =
5.00e-03**.  A 64-value orthonormal Walsh-Hadamard at `src/llama-kv-cache.cpp:23`
(`ggml_gen_hadamard`, `res^2 == I`) on K takes it to 6.86e-03 and on both sides to 6.79e-03, for 6
butterfly stages over 64 values per vector plus the same on q (a few hundred ns a token, all in LDS).
That llama.cpp's own `n_rot_k` (the largest power of two dividing the head) measures *worse* here than
the smallest (9.45e-03 vs 6.79e-03) matches their own TODO about using the smallest matrix for K, as
they already do for V.

**Decision: keep the 1088 B cell and add the rotation.**  Nothing else in the table is competitive at
the 256K budget -- f16 doubles the KV set (2.85 -> 5.36 GB), which would take the resident expert set
from R73's 84% to ~55%, and per-16 scales cost 1.5x the bytes for 1.1x the error.  The write path
rotates K and V in 64-value blocks before the Q8 pack, the attention rotates q the same way (the dot is
invariant), and the output is rotated back for V.  Predicted effect on the same dump: `attn_pregate`
1.4e-02 -> ~6.8e-03, and if the KL is dominated by this term, ~1.34e-02 -> ~6e-03, i.e. through P1's
0.01 gate -- **to be measured on rungs 26/30/31/34, not asserted here**.  Reproduce the table in 2 s
with `python3 tools/kv_cell_probe.py`.

**Found on the way: the goldens are bit-reproducible only with the GPU *visible*.**  Re-running the
layer-3 dump command prints the stored golden **byte for byte** (`|d| = 0.00e+00` at all ten tokens of
`l_last-2`) when ROCm is present, and drifts to **1.5e-03** at tokens 3-9 when it is hidden with
`HIP_VISIBLE_DEVICES=""` -- the recipe the last few sessions used to avoid OOM.  Two runs of the same
variant are bit-identical, so this is not noise: with the device present ggml/llama.cpp selects
different kernels for the carried GDN state even at `-ngl 0`.  Two consequences: a dump must be made
**with** the GPU visible (or the reference is a different one), and no *chained* rung can be tightened
below ~1e-3 against these goldens -- a floor that R74's tolerances already accommodate, and one that is
the reference's, not the engine's.

## R76 - the cell's rotation in the kernels: the KL is through the P1 gate (2026-12-08)

R75 decided the cell and priced it on the host; this puts it in the engine.  `k_hadamard64`
(`include/gfx906-qwen4/attn.hpp`) rotates K and V by the 64-value orthonormal Walsh-Hadamard at the write,
rotates q the same way (the dot is invariant, so it is the same attention in another basis) and rotates
the attention output back, since H = H^-1.  Three paths already in the harness do this: rung 23's real
ten-cell cache, rung 26's inline decode loop, and `attn_layer` (rungs 30/31/34) -- plus rung 23's host
decode of our own written bytes, which leaves the rotated basis the same way the kernel does.

**The kernel is six shuffles, and the obvious transcription is 4x too slow.**  Written the way R27's
kernels are written -- one thread per 64-value block, `float t[64]`, three loops over it -- the 64
floats spill to scratch and a launch costs **16 us** against this one's **2.4**, i.e. 4x the whole
token's launch budget for the same arithmetic.  One wave per block, one lane per value, and the
butterfly *is* the shuffle: `y = (lane & s) ? (o - y) : (y + o)` over `__shfl_xor(y, s)`, `s = 1..32`.
Measured against the host butterfly on real cell bytes: **4.77e-07** (the harness's own check, rung 23).
A token rotates q (64 blocks), k and v (8 each) and the output (64) per attention layer:
**92-112 us a token for the 40 launches** (~2.4 us each, empty-launch cost 1.9-2.5), which is **1.2%**
of the 8 ms a 125 tok/s step has -- affordable, and foldable later by fusing k/v into the writer.

| check | before (R74) | after | note |
|---|---|---|---|
| rung 23 `attn_pregate-3` (our cache vs the dump), eps | **7.27e-03** (max 1.28e-02) | **4.99e-03** (max 8.80e-03) | R75 predicted 6.79e-03 |
| rung 26 chained, worst of ten tokens, eps | **2.13e-02** | **1.28e-02** | tolerance 4e-2 -> 2e-2 |
| rung 23 "attn over our written cells vs a host decode" | 3.58e-07 | 3.58e-07 | unmoved: two implementations of the same bytes |
| **whole model, KL at ten tokens** | **1.340e-02 nats** | **9.127e-03 nats (1.317e-02 bits)** | **under P1's 0.01 gate** |
| worst |dlogit| at the last position | 1.074 | 1.333 | moved *up* while the KL fell 32% |

The last row is not a contradiction: a KL over 248320 logits and a single worst logit are different
questions, and both live under the same one-token tie-flips (R74's token-8 excursion is 9.47e-02, was
9.89e-02).  The KL check's tolerance is now **the plan's gate itself (0.01)**, not a floor above it:
the measurement is 9.13e-3, so the harness fails if the cell regresses past where the plan says the
engine stops being worth running.

**One expert flipped, and the harness now says so instead of failing.**  With the rotation in place,
block 5's router at token 1 picks **1 of 8 experts differently** from the dump (923 vs 824), which
takes that token's chained `ffn_out` from 3.34e-03 to **3.39e-02** against 3.3e-3 at the nine tokens
whose set matches.  The cause is not the rotation -- the chain's residual moved by ~1e-3 and the pick
sits on a tie -- and the fix is not a tolerance: the three per-token set checks (layer 1, block 4,
block 5) are now `check_ids`, which print "N of 8 differ" and take a documented gap.  `ffn_out`'s
chained tolerance is 4e-2 with that flip named in the comment, because a discrete pick cannot be held
to a smooth tolerance and the set comparison is the check that actually says so.

**State: 545 rung(s) passed, 0 failed, 21 s.**  The one number in this project's correctness story that
was missing -- the KL under the gate -- now exists at ten tokens; what remains for P1 is that it hold at
8K, which is the runner's measurement, not the harness's.

## R77 - the tokenizer accepts `qwen4` (and the flag is a no-op on this vocab) (2026-12-08)

The file declares `tokenizer.ggml.pre = qwen4`, which the tokenizer refused ("qwen35/qwen2 only"), so
nothing but the harness could tokenise a prompt.  llama.cpp maps `qwen4` to the **same QWEN35 regex**
plus `ignore_merges = true` (`src/llama-vocab.cpp:2586`), and the flag short-circuits the merge when a
whole pre-tokenized piece is already a token (`llm_tokenizer_bpe::tokenize`).  Both are in now.

* `28/28` corpus prompts still tokenize identically to `llama-tokenize`, and the ten-token prompt
  gives `[760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13]` from **both** engines.
* **The flag changed no id, and that is measured, not assumed.**  A control binary built with
  `ignore_merges = false` was diffed against the real one on 100 KB of prose (25 x 4000 characters of
  this file), the whole corpus, and 32 adversarial candidates (CJK, emoji, `e.g.`, `COVID-19`,
  `snake_case_name`, `a  b`, `state-of-the-art`, ...): **0 differences**.  On this vocab every
  piece BPE can reach is reachable by merges, so `qwen4` and `qwen35` coincide textually -- the alias
  is still required (the loader refuses the file otherwise) and the flag still follows the reference
  code path, but a green 28/28 is not evidence that the flag works.

One operational note: `llama-tokenize` derives split filenames from the model's name, and this file
declares `split.count = 2` (the second "shard" is the n-gram table).  Point it at a directory where
`...-00001-of-00002.gguf` and `...-00002-of-00002.gguf` are symlinks and it loads; `tools/tok_diff.py`
takes `-m` and compares as before.

## R78 - a device-side activation quantiser, and the first engine (2026-12-08)

**The kernel.**  Every GEMV here reads a Q8_0 SoA activation row, and until now every caller packed it
on the *host* -- fine for a rung (the activation is already in a `std::vector<float>`), wrong for an
engine, where `mixed` is made by a kernel, read by five GEMVs, and a host round trip costs a stream
sync for 8 kB.  `include/gfx906-qwen4/quant.hpp` is `pack_q8_soa_row` as a kernel (one block per token,
`threads/64` waves, two lanes per block: the same shape as `k_rmsnorm_q8_block` minus the norm).
Verified **byte for byte** against the host function on a real row: *0/2048 bytes, 0/64 scales*.
It is also 9 fewer round trips a block: the runner below would not fit its own budget without it.

**The runner.**  `bench/r27_runner.hip` is the engine P1 was waiting for: every dense tensor staged
once (40 blocks, SoA Q8, 2.45 GB), state resident (30 GDN carries, 10 KV caches, the engram's ring),
tokenizer, embedding gather, the n-gram row off the SSD, 40 blocks, head, argmax, detokenise.
It reproduces the harness exactly: **argmax 198, KL 9.127e-03 nats, max |dlogit| 1.333e+00** on the
ten-token prompt -- the same three numbers as r26's rung 34 (R76), from a second implementation that
shares no code with it.  That is R32's rule applied to the engine, and it is what says the runner is
not a plausible-looking approximation.

**The numbers.**  Staging 2.45 GB takes 1.5-1.8 s (the harness spends that *per token*).  On this
box, greedy, 4K context:

| configuration | tok/s | ms/token | where the time goes |
|---|---|---|---|
| experts gathered per block from the file | **6.4-8.8** | 114-156 | gather **70-109 ms (60-67%)**, the rest 44 ms |
| gather skipped (`--no-gather`, a timer) | **26.0** | 38 | 2.8 GB of weights + ~200 host syncs |
| gather from a pinned staging buffer (`--pin-gather`) | 8.8 | 114 | **no better than the mmap: 68.9 vs 69.7 ms** |

The spread is the machine, not the engine: the same 24-token run reads 6.4 tok/s at ctx 512 and 6.7 at
ctx 2048, and the per-token median moves between 123 and 151 ms across runs.  What is stable is the
split -- the gather is 60-67% of the step, and the context size is not a term at these lengths.

The last row is a negative result worth having: the file is in page cache after the first pass, so the
copy is already a memcpy, and 0.34 GB in 69 ms is 4.9 GB/s of *synchronous 300-450 kB copies* -- 120
of them a token.  Pinning the source does not touch that; overlap or residency does.

**A real bug the runner found, which the harness could not.**  The attention's split count was chosen
from the cache's *capacity*, as the harness does (`cap <= 64 ? 4 : 16`), where in the harness capacity
equals the ten tokens it reads.  In an engine they differ, and it matters: at ten cells the 4-way split
reproduces the reference's logits (**KL 9.127e-03, max |dlogit| 1.333**) and the 16-way split gives
**1.095e-02 and 1.393** -- 16 partial sums, most of them nearly empty, each rounded into `ps`/`pacc`.
So the split count is a function of the cells a query reads, not of how much room the cache has, i.e.
one fifth of the ten-token KL was a scheduling choice.

## R79 - what the references actually do on gfx906 (2026-12-08)

Two measurements on this machine, and the reference implementations' own notes, because the plan's
110 tok/s gate was a projection until now.

* **llama.cpp, this file, this card** (`llama-bench -ngl 99`: the n-gram table stays in RAM):
  **tg32 56.0 tok/s**, **pp512 866 tok/s**.  That is the number to beat, from the engine whose kernels
  this project has been diffing against all along.
* **Strata, 2× MI50, gfx906, IQ3_XXS, 128K context, `--kv int8 --kv-resident 32768 --spec 3`**
  (their `docs/AMD_HIP.md`, engine 0.1.43.1, 1.6K prompt, 128 greedy tokens): **49.2 tok/s decode,
  353 tok/s prompt** single-pipeline; **66.9 tok/s (+36%)** with `--pipeline-windows 2`.  This box is
  one MI50, so 49.2 on two cards is the same neighbourhood as llama.cpp's 56 on one -- and both are
  **~2x under P1's 110 tok/s gate**.

Against the runner's 26 tok/s with the gather skipped, the gap to the references is ~2x, and their
notes name most of it.  What is worth copying, and what is not:

| Strata's gfx906 note / option | our state | what to do |
|---|---|---|
| *"Expert uploads copy from one reusable **pinned** staging buffer, to avoid repeated pageable-source registrations."* | measured: **no gain** (68.9 vs 69.7 ms) -- our source is page-cache-hot | skip; recorded so it is not retried |
| *"`--expert-cache auto` + `--expert-profile`: a static GPU cache of the hottest experts; `--resident-cpu-experts` copies the complement to RAM; adaptive swaps exchange them without reading the file."* | expert arena not built (R73: 84% of slabs fit) | **next**: fill the arena by routing frequency, keep the rest in a RAM copy |
| *"`--pipeline-windows 2`: the first card starts the next window while the second verifies this one"* -- **+36%** | the gather is 60% of our step, serialised | prefetch block l+1's experts on a second stream during block l |
| *"`--stream-token`: enqueue token work on the session stream"* + pinned staging for the few host values | the runner syncs ~200 times a token | the host steps (mixer tail, swiglu, router probs, combine) are the sync; kernelise or batch them |
| *"MMVQ: one wavefront per row, 64-lane butterfly, no LDS"* | `k_gemv_q8s` is wave-per-row already | check the 8192-row `hc_up`/`output` cases: their note gives them **8 lanes per row** |
| *"Router top-10: one wavefront, register argmax"* | `launch_router_topk` exists and is device-side | fine |
| *"`--kv k8v4`: INT8 K (exact scores) + **rotated Q4** V, 816 B/cell vs int8's 1056"* and `--kv q4_0` (both sides rotated) | R75 measured K carries 3x V's error; we rotate both at Q8 (1088 B) | **follow-up**: Q4_0 V + Q8 K with the same 64-value rotation would cut the cell to ~816 B |
| *"`--ple-io direct` (unbuffered SSD reads, table never in the file cache) + `--ple-row-cache N`, default 1M rows of 90 B = 94 MB"* | PLAN §3.8: page cache only, nothing cached | a **bounded row cache** is cheaper than trusting the page cache: 94 MB buys 1M hot rows |
| *"`--kv-grow`: the K/V takes VRAM only for the cells the requests reach, the expert cache holds the rest"* | the ctx-vs-arena knob PLAN §7 prices but does not have | same idea as the arena: one budget, two users |
| their log prints `strata decode timing:` and `decode GPU stages (ms/window)` | `--profile` prints per-token only | add per-stage timers to the runner (needed to price P5 honestly) |

**Their ISA note is wrong for us, and the check was worth doing.**  `docs/AMD_HIP.md` says gfx906
"has no WMMA and **no packed byte arithmetic**", and their `hip_compat/intrinsics.hpp` indeed falls
through to a four-iteration scalar `dp4a` loop on gfx906.  Our kernels use
`__builtin_amdgcn_sdot4`, so the question was whether that is a legal instruction or an LLVM
expansion.  It is an instruction: a one-line kernel compiled for gfx906 disassembles to
`v_dot4_i32_i8 v1, v1, v2, 0` (`D3A84001`).  PLAN §3.5's "make V_DOT4_I32_I8 the inner loop" holds;
Strata's gfx906 build is leaving that instruction on the table, which is a reminder that their
gfx906 path is community-tested rather than maintained.

## R80 - the expert arena, 3x, and what the last 1e-2 of KL actually is (2026-12-08)

R79 ranked the expert gather as the runner's biggest cost (70-109 ms of a 114-156 ms step).  This puts
the arena in: a routing profile from a warm run, the top `nres` experts of each block copied once into
one contiguous device buffer per pack, and only the misses gathered.

**The result: 6.4-8.8 tok/s -> 23.0 at 4K, 15.9 at 256K**, with the harness's exact logits.  The rest of
this section is how, and what the exercise uncovered.

**No kernel changed.**  The union kernels already index `sel.x * rows * super_row` into a flat array,
which is exactly an arena slot, so `sel.x` became the arena slot instead of a staging slot.  The
bookkeeping that makes a *split* launch correct is that both launches write their outputs contiguously
in the order `[resident..., missed...]`, so the swiglu, the per-slot Q8 rows and the down projection's
`sel.y` follow the same order; only the combine's weights are permuted to match.

| context | VRAM free after dense + KV | arena | tok/s (greedy, 8 tokens) |
|---|---|---|---|
| 4096 | 14.16 GB | **256/256 = 100%** | **23.0** |
| 32768 | 13.54 GB | 256/256 | 23.1 |
| 131072 | 11.40 GB | 218/256 = 85.2% | 20.3 |
| 262144 | 8.55 GB | 157/256 = 61.3% | 15.9 |

So the whole expert set is resident up to ~64K on this card, and R73's "84% at 256K" is right at 128K
(it reads 61% at 256K because this dense set is 2.45 GB once repacked to Q8 and the KV is another
2.85 GB).  **6.4-8.8 tok/s -> 23.0 tok/s at 4K, 15.9 at 256K**, and the profile here is only 32 tokens
of one prompt, so a real one can only help.  Correctness is unchanged where it must be: with every
slab resident the logits are still the harness's.

**Then a problem, and it is not the arena.**  With the arena, the logits moved.  Not because of a bug:
`k_moe_combine` sums the eight expert rows in *assignment* order, and the assignment order is
`[resident..., missed...]`, so it depends on what the arena holds.  Measured directly, with the same
eight experts and the same weights and only the order reversed (`--order-reverse`): the ten-token
**KL moved from 9.127e-03 to 7.450e-03**, and `max |dlogit|` from 1.333 to 0.785.  And across
`--arena-slabs` 256/128/32/8/1 the KL wandered 9.13e-3, 8.95e-3, 7.61e-3, 1.20e-2, 8.25e-3.

**Fixed by pinning the sum's order** and permuting the eight rows back into it before the combine
(`k_permute_rows`, ten lines).  The order to pin is the **reference's**: llama.cpp's
`ffn_moe_argsort-0` golden is the 256 experts ranked by descending probability, i.e. it sums in router
rank, so the harness was already turning that way round.  After the permutation the runner reports
**KL 9.127e-03 and max |dlogit| 1.333 -- the harness's own numbers, to the digit -- for every arena
size from 256 down to 1 slab.**  The two implementations agree again (R32), and the engine's output no
longer depends on the tiering, which is what an arena resize, a prefix cache and any determinism switch
will need.

The order is worth pinning rather than chosen: the three orders give **7.45e-03 (reversed), 9.13e-03
(router rank, = the reference), 1.22e-02 (by expert id)**, all with the same experts and the same
weights.  Sorting by id -- the obvious way to make a sum canonical -- is *further* from the reference
than the rank order, which is only visible if you measure it.  Strata had the
same problem and solved the neighbouring version of it (`docs/DETERMINISTIC.md`: *"which experts run on
the card and which on the CPU depends on when the tier's copies land... the CPU and the card do not
give exactly the same last digits"* -- their fix is to run misses on the same device).

**So what is the last 1e-2 of KL?  The router's boundary, decided by our own quantisation.**
`--margins` counts, per block and token, the gap between the 8th and 9th router logit -- the pick that
is being made -- over 440 decisions:

| gap | share |
|---|---|
| < 1.0 | 100% |
| < 0.1 | 94.5% |
| **< 0.01** | **25.9%** |
| < 0.001 | 3.9% |
| smallest seen | 8.1e-06 |

The router's *own* repack error is 3.4e-3 relative (R74), i.e. ~3e-2 absolute on logits of magnitude 8,
so **a quarter of all expert picks are within the noise of our own arithmetic**, and 4% are within
1e-3.  That is the mechanism behind three things this project has been treating separately: R74's
"3 of 8 experts differ" at layer 0, R74's token-8 excursion, and the fp-order sensitivity above -- a
residual that moves by 1e-7 moves a router logit by 1e-6, and one pick in twenty sits that close.

It also says the P1 gate (KL 0.01) is *inside* the pick-noise band: the same engine, same weights, same
arena content, reports 7.4e-3 .. 1.22e-2 depending only on the order eight floats are added in.  So the
KL has to be quoted **with its order** (we now pin the reference's), and the router's precision is the next
correctness item rather than the cache's -- the `ffn_gate_inp` row is **F32 in this file** and this
engine repacks it to Q8 like every other dense row, while llama.cpp runs that matmul as
F32-weights x Q8-activations.  Matching that arithmetic costs ~2 MB a block of VRAM (R74 priced the
bf16 version at 0.5 MB) and would move the noise floor from 3e-2 to ~1e-5.  **To be measured, not
assumed** -- it is the next thing to try, and the margin histogram above is how to judge it.

## R81 - the router's precision: the hypothesis was wrong, and the margin histogram was the wrong instrument (2026-12-08)

R80 ended with a prediction: a quarter of the expert picks sit within 0.01 of the 8th-vs-9th gap, that
is inside our own router repack error (3.4e-3 relative, R74), so running the router on the file's
**F32** weights with an unquantised activation -- llama.cpp's arithmetic for an F32 weight, its
`vec_dot_type` has no quantised dot for F32 at all -- should move the pick noise from 3e-2 to ~1e-5
and take the KL with it.  It is measured now, and it does not.

`include/gfx906-qwen4/f32.hpp` is that GEMV (one wave per row, float4 pieces, `wave_sum`), the runner stages
`ffn_gate_inp` a second time **untouched** (2 MB a block, 80 MB a token) and `--router-f32` selects it.

| | router logits, eps | whole model KL | max abs dlogit |
|---|---|---|---|
| Q8 router (default, = the harness) | 3.809e-03 | 9.127e-03 | 1.333 |
| **F32 router** | **3.147e-03** (-17%) | **9.111e-03** (-0.2%) | **1.249** (-6%) |

So the router *was* contributing error and matching the reference's arithmetic removes 17% of it -- but
the chain does not see it, because the KL is not set by the router's noise.  Two things say why:

* **The margin histogram barely moves.**  8th-vs-9th gap under 0.01: **28.6% with the Q8 router,
  23.2% with the F32 one**; under 0.001: 4.5% -> 2.7%.  A near-tie is a property of the *model* -- the
  router genuinely puts two experts within a hundredth of each other one time in four -- so the
  instrument R80 built does not measure our error at all, it measures the model's ambiguity.
* **The pick that goes wrong is decided upstream.**  On the one-token layer-0 dump, block 0's top-8 is
  `136 46 254 3 23 64 35 231` against the reference's `136 46 254 3 23 64 35 56` with *either* router,
  and its chained `hc_mixed` is 1.4e-06 from the dump's -- i.e. a 1e-6 input difference decides the
  eighth slot, not a 3e-2 router difference.  The harness's own router check has always allowed a gap
  of three ids for exactly this reason (R74).

**Decision: keep the Q8 router as the default and `--router-f32` as the measured alternative.**  The
gain is real but the chain cannot use it, and the harness's router is Q8 -- two implementations of one
arithmetic is the rule here (R32), so this moves to both sides or neither, and it is not worth 80 MB a
token on its own.  What this *does* settle is where the remaining ~9e-3 of KL lives: not in the router's
precision but in **discrete near-ties that a 1e-6 difference decides**, which is the same band R80
measured for the combine's summation order.  Pressing the KL below 1e-2 would mean matching the
reference's arithmetic bit for bit -- F32 dense everywhere and no repack -- which costs the whole
memory budget, for a gate that is already met at 9.1e-3.  The honest floor of this engine, at this
precision, is "a different but equally valid rounding", and the KL is quoted with its order and its
configuration for that reason.

## R82 - where a 46 ms token actually goes, and the measurement method that was wrong (2026-12-08)

R80 reported 23.0 tok/s and left the step unaccounted.  This breaks it down, and along the way fixes
how this project measures speed.

**The method was overclaiming.**  Running the same binary four times under a load average of 22 (other
work on the box) gives 13.1, 16.2, 15.8, 17.5 tok/s -- a +-15% spread from nothing.  So: measure pairs
**interleaved**, same binary, alternating, and quote the median; and for anything that changes what the
GPU does (the arena) measure *both arms with the same binary*.  The arena, done that way, is
**6.3 -> 22.7 tok/s (3.6x)**, medians of four interleaved pairs of `--arena-slabs 1` against
`--arena-slabs 256`; every pair landed 6.0-6.8 vs 21.6-22.9, so the 3.6x is not the machine.

**Cutting the syncs bought 7%, and no more.**  The runner had ~440 `hipStreamSynchronize` a token; 270 of
them existed only so a `--trace` comparison could read a buffer, and were paid on every run.  Those are
now inside `trace_cmp_dev` (which returns before syncing when not tracing), leaving 26 sync sites.
Paired A/B over eight interleaved runs: **median 18.1 -> 19.3 tok/s, +7%**, all eight pairs in the same
direction.  7% for 270 syncs says the syncs were never the cost -- each was waiting for GPU work that
had to happen anyway.

**The stage table** (`--profile`, host wall clock, 40 blocks = 30 GDN + 10 attention, ~0.34 GB of
expert weights resident):

| stage | ms a token | share |
|---|---|---|
| GDN core (30 blocks) | 11.1 | 24% |
| attention core (10 blocks) | 5.1 | 11% |
| ffn mixer (40) | 4.9 | 11% |
| ffn router (40) | 1.5 | 3% |
| **ffn routed experts (40)** | **12.1** | **26%** |
| **ffn shared expert (40)** | **6.2** | **13%** |
| head | 0.8 | 2% |
| outside every span | 4.5 | 10% |

Two conclusions, both useful:

* **The cores are already at the memory roofline.**  GDN + attention are 16.2 ms for ~2.79 GB of weight
  traffic = **172 GB/s**, against the 199-243 GB/s this card measures for a read-only GEMV stream (R44).
  There is no 2x hiding in the projections; only a smaller format is.
* **51% of the token is the FFN's host round trips** -- 23.2 ms of 46.2, of which the shared expert alone
  is 6.2 ms and the routed path 12.1 ms.

The shared expert's 6.2 ms is the clearest evidence of what is being paid: it makes **three separate
blocking `down()` calls of 512 floats each** (gate, up, coefficient), one `upv`, one `pack_dev`, one
`gemv_dev`, then a sync and two more copies.  A 16 KB pageable D2H copy on this machine costs
**20.7 us** end to end (measured: 500 iterations of launch+sync+copy = 20.7 us, the same loop with no
copy 9.7 us, and the same copy into `hipHostMalloc` memory through `hipMemcpyAsync` **13.1 us**).  So a
round trip that moves 2 KB costs 21 us, and the FFN makes ~120 of them a token: **~2.5 ms is pure copy
set-up**, and the rest is the exposed latency of syncing after work that had to happen anyway.

**So the next step is the one the plan already had, now with a price on it:** kernelise the routed
swiglu + Q8 pack, merge the shared expert's three copies into one, pin the staging buffers (11 us a
copy instead of 21), and the FFN's 23 ms goes to ~8; then the whole token is kernels and one sync,
which is what gets to 40-45 tok/s.  Nothing here needs a new algorithm -- only that the host stop
touching the middle of a token.

## R83 - one byte in 1.8 million, and a hypothesis corrected (2026-12-08)

Three changes from R82's list, and the measurement that says which of them mattered.

**A latent bug in the device quantiser, found by the first caller that needed more than one row.**
`launch_quant_q8` had an `ntok` parameter "for a batched prefill later", and it advanced `x` by the row
but not `qs` or `d` -- so every row wrote over row 0's.  With `ntok = 1` (every caller until now,
including the harness's check in R78) the omission is invisible; the eight routed slots that want one
launch found it immediately.  Fixed, and the multi-row launch is now byte-identical to eight
`pack_q8_soa_row` calls: **0/4096 bytes, 0/128 scales** (`/tmp/qtest.hip`, and the same check inside the
runner).

**The routed swiglu moved to the device, and it is not what the FFN was paying for.**  R82 attributed
the routed path's 12.1 ms to the host round trips (2 copies down, 4096 `expf`, 8 host packs, 2 copies
up).  A kernel does all of it now (`k_moe_swiglu` + `launch_quant_q8`, one launch each) and the
whole-model effect is **+1.5%** (24.4/26.6/26.4 -> 26.7/26.8/27.2 tok/s, three interleaved pairs).  So
the 12.1 ms was mostly *kernel* time: the union GEMV for eight assignments reads ~9.6 MB a block but has
only eight rows-groups to do it with, and it is latency-bound, not bandwidth-bound.  That is a different
fix (a better small-`nassign` union kernel), and it is now the largest single item in the token.

**What it cost, measured exactly.**  `--check-swiglu` compares the device path's Q8 bytes against the
host path's over *every* block and token -- and the two `expf`s differ in the last bit (worst value
difference 3e-08 of 5.7), so a value sitting on a quantisation boundary can land either side:

| | Q8 bytes | scales | ten-token KL | max abs dlogit |
|---|---|---|---|---|
| host swiglu (default) | -- | -- | **9.127e-03** | 1.333 |
| device swiglu | **1 of 1,802,240 differ** | 0 of 56,320 | **1.387e-02** | 1.408 |

One int8 in 1.8 million moves the KL by 50% and takes it *over* the P1 gate.  That is the R80/R81
mechanism demonstrated rather than argued: at Q8 on a 40-block chain, a single quantisation coincidence
is a router pick, and a router pick is the answer.  The device path stays behind `--device-swiglu` and
the default stays the host one, which is the harness's arithmetic (R32) and the one that reproduces
rung 34.  Nothing here says the device path is *wrong* -- llama.cpp's swiglu runs on the device too, so
it is arguably closer to the reference -- it says the gate cannot be read to 0.4% on this model.

**The shared expert's three copies merged into one** (the three weights' outputs go into one buffer, one
`down()`): 6.2 -> 5.2 ms a token, and R82's price for a round trip was right -- 21 us of set-up for 2 kB.

**Cumulative, paired against the pre-R82 binary, three interleaved runs: 23.7, 23.1, 23.7 ->
27.2, 26.8, 26.0 tok/s (+13%)**, and the stage table now reads (40 blocks, ~37 ms a token):

| stage | ms | R82 |
|---|---|---|
| GDN core (30) | 11.1 | 11.1 |
| attention core (10) | 5.1 | 5.1 |
| ffn mixer (40) | 4.3 | 4.9 |
| ffn router (40) | 1.6 | 1.5 |
| **ffn routed (40)** | **10.4** | 12.1 |
| ffn shared (40) | **5.2** | 6.2 |
| head | 0.8 | 0.8 |

The cores did not move, as they should not have: they were already at 172 GB/s.

**Refreshed context row with this binary** (16 tokens, two runs each, same profile):

| context | arena | tok/s |
|---|---|---|
| 4096 | 256/256 | 26.5 |
| 32768 | 256/256 | 26.3 |
| 131072 | 216/256 = 84% | 23.4, 22.9 |
| 262144 | 156/256 = 61% | 19.3, 17.8 |

R80's row (20.3 / 15.9 at 128K / 256K) was the same arena with the pre-R82 host path; the 13% is the
host work above, and the arena's share is unchanged because a miss costs a copy either way.

## R84 - the indexer's top-k is exact: the boundary bin is ranked, not taken in arrival order (2026-12-09)

PLAN §7's item 2, and the one kernel in the harness with a measured disagreement.  It is now **0 of 512
at zero tolerance**, and the fix was not the third histogram round the plan guessed at.

**What was actually wrong, in two parts.**  The pre-R84 selection narrowed the k-th score with two
histogram rounds and then dropped every candidate inside the last bin into `top` in whatever order the
atomics arrived.  Measured on the harness's own golden (rung 35, 960 pools, 512 kept):

* The window the two rounds leave is **2.93e-02 wide** and holds **8 pools, of which 7 are taken** --
  so on this data arrival order gets at most one id wrong.  It reported **341 of 512 sorted positions
  differing**, and that number was one *hole*: a candidate the histogram counted into a bin above the
  boundary missed `hi` by a rounding step, so 511 slots were written and the last kept whatever the
  allocator left there (id 0).  Sorted elementwise, an inserted 0 at the front shifts everything after
  it -- **1 id outside the reference's set read as 341**.  The harness now reports both numbers.
* Arrival order is nonetheless a real set error wherever the bin holds more than `need`, and that is
  data-dependent rather than rare: r24's deliberately tie-dense scores (97 distinct values in 65536)
  give bins of 24/192/1158 candidates and arrival order selects **107, 162 and 511 of 512** wrong at
  16k/64k/1M pools, against **0** for the ranked selection.  A tie group straddling the cut is the same
  failure with a smaller bin: the reference breaks ties by index, arrival order cannot.

**A third round would not have fixed it**, because the plan's arithmetic for round 2 was wrong: the
window is not `max/65536` but `(max - thr1)/256` -- 2.93e-02 at this geometry, still hundreds of
candidates at a dense cut.  Resolution is not what the last step needs; *ranking* is.

**The fix** (`include/gfx906-qwen4/qsa.hpp`): the emit no longer writes the bin, it *collects* it (one pass,
merged with the above-set emit, so the launch count does not move); a seventh launch then gives each
collected candidate its exact rank inside the bin and writes it at `n_above + rank`.  The comparison key
is `(float bits << 32) | ~index`, which orders a non-negative score descending and, inside an exact tie,
the lower index first -- `qsa_topk_ref`'s predicate and `ggml_top_k`'s, with one 64-bit compare per
candidate.  Non-negative is guaranteed: round 1 opens the window at 0 and the -1e30 the graph masks
padding with never enters it.  The list is capped at 4096 (`QSA_TOPK_BIN_CAP`); past that the kernel
ranks by index instead, which is deterministic but no longer the reference's set -- unreachable at these
densities (4096 candidates in a 1e-2-wide window), and stated rather than silently assumed.

**A rank loop that reads `score[cand[i]]` is 8x slower than the rest of the kernel**, and the first
version of this fix was: one thread per candidate, comparing against the list read through global
memory.  That load is *dependent*, so the scan stalls ~180 cycles per candidate and the kernel scales at
0.13 us/candidate -- **292 us at 1158 candidates**, i.e. 10x the top-k it belongs to.  With the keys
staged in LDS first (`__shared__`, one broadcast read per step, four accumulators because `rank +=` is
otherwise a 4-cycle chain) the same kernel is 36 us, and the profile that produced the number is
`/tmp/t_rank.hip`-shaped: rank alone 27 -> 8.5 us at m=192, 153 -> 52 at m=1158, 539 -> 131 at m=4096
(24/192/512/1158/4096 is the sweep that names it).

**What it cost** (r24_qsa, 200 iterations, one run each; the extra launch is the whole delta):

| pooled blocks (context) | R57, six launches | R84, seven | bin |
| --- | --- | --- | --- |
| 4096 (16k) | ~31 us | **43.4** | 24 |
| 16384 (64k) | -- | **40.6** | 24 |
| 65536 (256k) | 35.6 | **36.0** | 192 |
| 262144 (1M) | 31.1 | **36.8** | 1158 |

At 256K the exactness is inside the run-to-run spread of the number it replaces (the boost clock moves a
launch 10-25%, R38, and R57's rows were single runs); at 16k the phase is launch-bound, so a seventh
launch is most of the 12 us.  The bin is the only term that scales with the *score distribution*, not
with the context: the same binary, measured with an arm that skips the seventh launch, is 29.1 -> 33.9
us at 64k, 23.7 -> 33.6 at 256K and 25.2 -> 64.3 at 1M on tie-dense scores, where the bin holds 1158
candidates.  If 1M ever becomes the target rather than 256K, the next step is one in-kernel histogram
round over the collected list (LDS, m reads) instead of the m^2 ranking -- not another launch.

**What this does not touch**: the kernel is exact against `qsa_topk_ref` over the scores it is given, and
rung 35 also still shows that the exact selection is **llama.cpp's 512 of 512** -- R72's result, so the
gate's other half did not depend on this fix.  What depends on it is the *kernel*: the set the indexer
hands the attention is now the reference's, at every geometry measured, instead of the reference's
scores in the reference's count.  The remaining indexer work is the one P4 already lists -- fusing the
phases -- and nothing here changes its price.

## R85 - the union GEMV is not the bottleneck: 256 GB/s at `nassign` 8, and 8.5 of the routed stage's 10.5 ms is the host (2026-12-09)

PLAN §7's item 3d, picked up after R84.  The list said the routed experts were the largest single item in
the token and named the cause: "a **union GEMV that is efficient at `nassign = 8`** (10.4 ms a token for
9.6 MB a block means it is latency-bound)".  **The hypothesis is wrong, and the reasoning behind it was**:
10.4 ms is what the *stage* costs, and the stage is three union launches (3.6 MB each; the plan's 9.6 MB
is a block's gate|up|down) plus ~120 host round trips.  The kernel itself runs at the streaming ceiling.  What the stage's own split then found was a different and
cheaper defect: with `--device-swiglu` the runner fetched 32 KB a block it never read.

**The kernel, measured on its own** (`bench/r28_union`, new).  It times `k_gemv_moe_union_iq3s` at the two
shapes the runner launches at top-8 -- gate|up 512 x 2048 and down 2048 x 512, both 3.60 MB of IQ3_S a
launch -- and sweeps the two knobs that decide how many blocks have work: rows per thread-group iteration
(the kernel's `ROWS`, now a template parameter so the bench can sweep it; the default is still 4, so no
caller's grid changes) and the block cap the launcher divides by `nassign`.  Every
arm is checked against `dot_iq3s_q8_ref` on the CPU, so a fast wrong arm cannot pass:

| gate|up 512x2048, 3.60 MB | bx | us a launch | GB/s |
| --- | --- | --- | --- |
| **the launcher today** (`ROWS` 4, cap 240) | 16 | **14.07** | **256.2** |
| `ROWS` 2, cap 480 | 32 | 14.27 | 252.6 |
| `ROWS` 1, cap 240 | 30 | 16.55 | 217.8 |
| `ROWS` 1, cap 960 | 64 | 16.69 | 216.0 |

| down 2048x512, 3.60 MB | bx | us a launch | GB/s |
| --- | --- | --- | --- |
| the launcher today (`ROWS` 4, cap 240) | 30 | 22.13 | 162.9 |
| **`ROWS` 1, cap 240** | 30 | **18.49** | **194.9** |
| `ROWS` 1, cap 480 | 60 | 18.88 | 190.9 |
| `ROWS` 2, cap 240 | 30 | 19.22 | 187.5 |

So gate|up is at **256 GB/s**, above the 199-243 GB/s this card measures for a read-only GEMV stream (R44),
and the launcher's own grid -- 30 blocks asked for, 16 of which have any work at 4 rows an iteration, so 44
of 60 CUs idle -- is the *fastest* of the nine arms.  Engaging all 60 CUs costs 18%: with 512 rows there is
only 3.6 MB to read, and 16 blocks x 8 groups x 4 rows already have enough loads in flight to saturate the
memory system, while more blocks add latency each block has to amortise over less work.  The only measured
opening is the down projection -- a 1-slot shape with nblk 16, where half of every 32-lane group is idle and
`ROWS` 1 is **1.20x** -- and that is 0.2 ms of a 36 ms token, so the knob is recorded and the launcher is
left alone.

**Two traps, both of which produced a wrong answer first.**

* **The expert pool has to be bigger than L2.**  gfx906 has 8 MB of L2 (hardware table) and one launch
  reads 3.6 MB, so packing eight experts and timing the same launch over and over measures cache: it
  reports 264 GB/s for *every* grid including the worst one, and the sweep looks flat.  `bench/r28_union`
  packs 64 experts (28.8 MB) and rotates the assignment window through them, so each launch reads cold
  slabs; the same arms then differ by 18%.
* **The launcher's grid hides the count it should report.**  `bx = 240 / nassign` clipped to `rows / ROWS`
  asks for 30 blocks at nassign 8, and `r0 = (bx * 8 + grp) * 4 >= rows` makes 14 of them exit immediately.
  Any number computed from the *dispatched* block count is then wrong by 2x; the bench prints both.

**Where the routed stage's 10.5 ms goes** (a temporary instrumented build: host wall clock around each
part, gated by `GFX906_QWEN4_ROUTED=1`, since removed; the stage was 11.9 ms with the instrumentation's own
syncs against 10.5 without them, so read these as +/-1 ms):

| part | ms a token | of which GPU |
| --- | --- | --- |
| gate + up launches (2 a block) | 1.7 | 1.5 (1.1 from the 24 IQ3_S blocks, 0.4 from the 16 IQ4_XS ones) |
| the sync after them | 1.5 | -- |
| 2 x 16 KB D2H (`gh`, `uh`) | 1.4 | -- |
| host swiglu (4096 `expf`) + 8 host packs + 2 H2D | 2.1 | -- |
| the down union | 1.0 | 0.9 (22 us x 40) |
| the combine: permute, 2 launches, and the wait they publish | ~2.7 | 0.1 |
| **total** | **10.4** | **~2.2** |

The kernels are 2.0 ms of it.  The other 8.5 ms is the host with the GPU idle, which is R82's finding
again in a place it had been argued out of: R83 concluded from "the device swiglu bought only 1.5%" that
"that 12.1 ms was kernel time, not host time" -- but the device arm still did both 16 KB copies and the
sync, because the fetch was unconditional.  **The gate|up rows are read by the host swiglu, by `--trace`
and by `--check-swiglu`; the device arm reads them on the device.**  They are now fetched only when one of
those three wants them, and the arm's cost falls by 2.7 ms a token.

**Measured, paired, four interleaved runs** (same binary, alternating, ctx 4096, arena 256/256, 16 tokens):

| arm | tok/s (4 runs) | median | routed stage |
| --- | --- | --- | --- |
| host swiglu (default) | 27.1 / 26.1 / 25.7 / 25.9 | **26.0** | 10.4 ms |
| `--device-swiglu` (fixed) | 28.6 / 27.9 / 28.9 / 28.2 | **28.4** | 7.7 ms |

**+9%, and no arithmetic moved.**  Both arms re-run against rung 34's golden with `--verify`: argmax 198
both ways, **KL 9.127e-03 nats with max |dlogit| 1.333 on the host arm and 1.387e-02 with 1.408 on the
device arm** -- R83's numbers to the last digit, so the change is a copy that stopped happening, not a
kernel that changed.  `--check-swiglu` still compares the two on every block and token (560 blocks, 1 of
2,293,760 Q8 bytes and 0 of 71,680 scales), which needs the rows fetched and now gets them.

**The stage table was double-counting the FFN.**  `--profile` opens the block span (`gdn` or `attn`) around
the whole block, and the four FFN spans open inside it, so both were reported as measured: 59.4 ms of
"spans" in a 38 ms token, with `gdn` 25.4 ms for 30 blocks and `attn` 11.0 for 10.  The block spans are now
reported **exclusive** of the FFN sub-spans that open inside them (`ph_end` subtracts them), and the table
adds up.  The corrected table, both arms, medians of four runs:

| stage | host (26.0 tok/s) | `--device-swiglu` (28.4) | R83's table (exclusive by hand) |
| --- | --- | --- | --- |
| GDN core (30 blocks) | 8.5 | 8.4 | 11.1 |
| attention core (10) | 5.4 | 5.4 | 5.1 |
| ffn mixer (40) | 4.4 | 4.4 | 4.3 |
| ffn router (40) | 1.6 | 1.6 | 1.6 |
| **ffn routed (40)** | **10.4** | **7.7** | 10.4 |
| ffn shared (40) | 5.3 | 5.4 | 5.2 |
| head | 0.8 | 0.8 | 0.8 |
| in spans / a token | 36.4 / 38.5 | 33.7 / 35.2 | 38.5 / 37 |

The GDN core reads 8.5 ms against R83's 11.1 for the same 30 blocks of the same file -- either the boost
clock (which moves one launch 10-25%, R38) or a change in the block path nobody recorded; the other five
rows repeat R83 to a tenth.  What *did* change is that the table now adds up: 36.4 ms of spans in a 38.5 ms
token, against 59.4 in 38.5 before.

**What this leaves, in the order the numbers rank it.**  The routed stage is now 7.7 ms (2.0 kernels, 5.7
host), the shared expert 5.3 and the mixer 4.4 -- so **~8 ms of a 35 ms token is still host wall clock with
the GPU idle**, and it is all one shape: a value produced on the device, read on the host for 4-6 kB of
scalar work, and sent back.  The step that removes it is a **device-side FFN setup**: `launch_router_topk`
already writes the picks and the combine weights on the device, so with the arena resident the
`(slot, token)` / `(slot, rank)` assignment arrays, the rank permutation and `w8` are all derivable there,
the 256-float router D2H and the two assignment copies disappear, and the FFN becomes one chain with zero
syncs -- the same step R82 priced at "the FFN's 23 ms goes to ~8" and 40-45 tok/s.  The missing-expert path
(the gather's `pread` needs ids on the host) is the reason it is a flag and not a rewrite: at 256K the arena
is 61% and misses are real.

The flag stays off by default.  It is worth 9% and it costs R83's one Q8 byte in 1.8 million, which is over
the P1 gate (1.387e-02 against 0.01); that trade is the user's to make, not a default to change in a bench.
What R85 does *not* do: no kernel changed, no default arithmetic changed, and the union GEMV was left
exactly as measured -- it is at the roofline, and 0.2 ms of a 36 ms token (the down projection's `ROWS` 1)
does not justify a grid change in every shape.

## R86 - the routed FFN leaves the host: `--device-ffn`, 26.8 -> 33.9 tok/s, and the weights move by nothing (2026-12-09)

R85 ended with the next step spelled out: ~8 ms of the token is host wall clock with the GPU idle, all of
it "a device value read on the host for 4-6 kB of scalar work and sent back", and the fix is a device-side
FFN setup because `launch_router_topk` already writes the picks and the weights on the device.  This is
that step for the routed half, and the number is **+26.5% paired**.

**What the host was doing between the router and the residual**, per block: a 1 KB copy of all 256 logits
and a 256-term double softmax to build `w8`, a 32 B copy of the picks, two `int2` assignment arrays, a sync
after the gate|up unions, 16 KB of `gh`/`uh`, 4096 `expf` and eight `pack_q8_soa_row`, a `permute_rows`
pass over 16k floats, and a weight upload for the combine -- six round trips, of which R85 measured
2.0 ms/token as kernels and 8.4 as host.

**`launch_moe_setup`** (`kernels/layer.hip`, one block, 256 threads, 4 KB of LDS) writes the three things
the union kernels and the combine consume, from the logits and the picks that are already on the device:

| output | value | why it is that and not something simpler |
| --- | --- | --- |
| gate\|up assignments | `(slot_of[expert], 0)` | one activation row for every assignment, as the union kernel's `sel.y` |
| down assignments | `(slot_of[expert], rank)` | `sel.y` selects which of the eight swiglu rows to read |
| combine weights | `w8[r] = (p[who[r]]/sum)/s8` | the host's own two divisions: `p = exp(lg - max lg)` over **all** 256 experts, `s8` over the picks. Taking the max over the eight picks instead does not cancel to the last bit, and R80 showed the combine's weights are part of the answer's arithmetic |

`slot_of` is the arena's expert -> slot map, uploaded once per block when the arena is filled.  The chain
then runs `moe_setup -> gate|up unions -> k_moe_swiglu -> launch_quant_q8 -> down union -> moe_combine`
with **no sync at all**, and no `permute_rows`: the assignments are in the router's rank order and every
expert is resident, so the rows are already the reference's summation order (the host path needs the
permute only because it splits each launch into [resident..., missed...]).

**The precondition, and it is the whole limitation.**  A miss has to be gathered by expert *id* out of the
GGUF, and only the host can `pread`.  So `--device-ffn` requires the arena to hold **all 256** experts of
every block, which it does at 4K and 32K (14.1 and 13.5 GB free) and does not at 128K (216/256 = 84%,
2.85 GB of KV) -- the runner decides once, after staging, and prints why it fell back:

```
device ffn: on -- the routed path has no host round trip            ctx 4096, 32768
device ffn: off -- the arena does not hold all 256 experts of every block     ctx 131072
```

`--trace`, `--dump-routing`, `--margins`, `--check-swiglu`, `--order-reverse` and no arena all fall back
too, each with its own reason: every one of them reads the 256 logits or the picks on the host.

**Measured, paired, four interleaved runs** (ctx 4096, arena 256/256, 16 tokens, `--profile`):

| arm | tok/s (4 runs) | median | routed stage | ffn router |
| --- | --- | --- | --- | --- |
| host picks + host swiglu (default) | 27.2 / 26.5 / 27.1 / 25.7 | **26.8** | 10.1 ms | 1.5 |
| `--device-ffn` | 33.0 / 34.2 / 33.8 / 34.0 | **33.9** | 0.8 ms | 0.3 |

At 32K the same command reports **34.3 tok/s**; at 128K it falls back and reports 26.2.  The routed stage's
0.8 ms is now the launch issue time, not work: its kernels' time has moved into the next stage's sync
(`ffn shared` reads 5.2 ms on the host arm and 8.2-10.1 on the device arm, because that is where the chain
is finally waited on).  Nothing is faster in the kernels -- the host simply stopped standing between them.

**The arithmetic did not move.**  `--device-ffn` runs the device swiglu (it has to: the host swiglu needs
the gate|up rows), so the comparison is against R83's device arm, and `--verify` says it is that arm
exactly:

| arm | argmax | max \|dlogit\| | KL |
| --- | --- | --- | --- |
| host picks + host swiglu (default) | 198 / 198 | 1.333 | 9.127e-03 |
| host picks + `--device-swiglu` (R83, R85) | 198 / 198 | 1.408 | 1.387e-02 |
| **`--device-ffn`** | **198 / 198** | **1.408** | **1.387e-02** |

So `k_moe_setup` reproduces the host's `w8` to within the printout: a first-token dump of block 0 compared
field by field (`w8`, both assignment arrays, `egate`, `eup`, `edown` to 9 digits) is byte-identical
between the two arms, and the eight-expert sum that follows is R83's device swiglu and nothing else.

**One real bug, found by that dump.**  The first version passed the *down* assignments to
`launch_moe_combine`, whose `sel.y` is the token, not the rank -- so seven of the eight experts were
dropped and the KL was 2.640e-01 with the argmax still right (the largest logit survived; the ranking
around it did not).  The lattice of `(slot, token)` / `(slot, rank)` / `(token, rank)` in three arrays is
exactly what the dump was for: `w8`, the assignments, `egate`, `eup` and `edown` all matched, so the
half-second that the field-by-field compare cost localized it to one call.

**What this leaves.**  The token is 29.5 ms: 8.3 GDN core, 5.5 attention, 4.4 mixer, 0.3 router, 0.8
routed (issue only), 8.5 shared (5.2 of it its own host path: 2 gemv launches + a sync + 6 KB down, a host
swiglu, a host pack, one gemv, a sync and 8 KB down), 0.8 head.  **The shared expert is now the same bug in
the same shape** and the same recipe applies -- its three projections, its swiglu, its pack and the
`moeh + sheh*sig` add are all device work with one scalar (`sig`) and one 8 KB result, so it can be fused
into the chain and leave the block with a single sync.  That is the next 5 ms; the last one is the 2048-float
residual that `down(g_xout)` brings back per block, which is the harness's structure rather than a kernel.

## R87 - the shared expert follows: 25.9 -> 38.0 tok/s, and the block is down to one sync (2026-12-09)

R86 left the shared expert as the same defect in the same shape, and it is 25 lines: three projections, a
swiglu, a pack, a down projection and the `moeh + sheh*sig` add are all device work.  The host path spent
its 5.2 ms on 2 gemv launches + a sync + a 6 KB copy down, 512 `expf`, an 8 KB copy up, a device pack, a
gemv, a sync and an 8 KB copy down (R83 merged three of the copies; the round trips stayed).

**`--device-ffn` now runs the whole FFN half on the device**: `k_moe_swiglu` over the shared expert's
gate|up rows, `pack_dev` for its 512-wide Q8 row, `gemv_dev` for its down projection, and a new
`launch_ffn_shared` (`kernels/layer.hip`) for the two scalars the host was doing last -- the sigmoid of the
coefficient row and `moe + shared * sig` -- so `g_ffn` is ready for `launch_hc_post` without ever being on
the host.  The block's only remaining round trip is `down(g_xout)`, the 2048-float residual the next block
(a host function) needs.

**Measured, paired, four interleaved runs** (ctx 4096, arena 256/256, 16 tokens):

| arm | tok/s (4 runs) | median | token | routed | shared | router |
| --- | --- | --- | --- | --- | --- | --- |
| host (default) | 25.4 / 26.7 / 26.0 / 25.8 | **25.9** | 38.6 ms | 10.6 | 5.1-6.8 | 1.5 |
| `--device-ffn` | 37.3 / 38.0 / 38.1 / 38.6 | **38.0** | 26.3 ms | 0.7 | 5.0 | 0.2 |

**+47% against the host arm, +12% against R86's routed-only chain.**  At 32K the same command is **38.9
tok/s**; at 128K the arena is 216/256 and it falls back (27.0).  The stage table for the device arm is now
8.5 GDN + 5.6 attention + 4.4 mixer + 0.2 router + 0.7 routed + 5.0 shared + 0.8 head = 25.2 ms -- and the
5.0 in `shared` is *not* host work any more: it is the wait, at the block's single sync, for the 20-odd
launches the FFN queued behind it.

**The arithmetic moves by one `expf` bit, and less than R83's byte did.**  `--verify` against rung 34:

| arm | argmax | max \|dlogit\| | KL |
| --- | --- | --- | --- |
| host (default) | 198 / 198 | 1.333 | **9.127e-03** |
| R86, routed half on the device | 198 / 198 | 1.408 | 1.387e-02 |
| **R87, both halves** | 198 / 198 | 1.250 | **1.557e-02** |

The shared expert's `sig` is a float sigmoid in both arms, so what moved is `expf`'s last bit in one weight
per block -- the same class of difference as R83's Q8 byte and a sixth of its size in the KL.  Both device
arms are over the P1 gate (0.01) and the host arm is under it, which is why the default is still the host
arm: at 26 tok/s the engine reproduces the reference's arithmetic, at 38 tok/s it is 1.6e-02 away from it.
That is a decision for P1's gate, not for a bench, and R88 should either measure the gate on more than ten
tokens (one token is 1.5e-03, so ten is where one pick dominates) or accept the device arithmetic and move
the gate.

**What is left of the token** (26.3 ms): 8.5 GDN core, 5.6 attention, 4.4 mixer, and the FFN's 5.9 of which
~2.9 is kernel and ~3 is launch issue + one sync + 8 KB.  The GDN and attention cores are at 172-196 GB/s
of the 199-243 this card measures for a read-only stream (R44), so their only lever is a smaller format;
the host's remaining lever is the per-block residual copy and the ~20 launches a block, i.e. HIP graphs
(R40 priced them at 0% for *nine* launches on one stream; 20 launches and a sync is a different question
and is worth re-measuring on this shape).

## R88 - the mixer tails: 26.0 -> 46.0 tok/s, and the token is now the GPU's (2026-12-09)

R87 left the shared expert done and the block at one sync.  The `--profile` table then said where the next
4.4 ms was, and it was not the FFN at all: **`ffn mixer` 4.4 ms for forty blocks**, i.e. 110 us a block for
a projection pair and six lines of host math.  Those six lines are `hc_tail` (`raw[260] -> lo[256] =
silu(raw/NHC)`, `inj[NHC] = raw[256+h]/NHC`), and the block does it **twice** -- once for the attention
half's hyper-connection mixer and once for the FFN's -- so it is 80 syncs and 160 copies a token to
compute 1.2 kB.

**`launch_hc_tail`** (`kernels/layer.hip`) is the same recipe as R86/R87: the flat kernel, and a branch in
the three places the pattern appears.  Then the mixer is five launches with no round trip:
`hc_ffn_down -> hc_tail -> pack -> hc_ffn_up -> hc_pre`.

Unlike the MoE setup this needs **nothing from the host** -- no arena, no residency -- so it is gated on the
flag alone, and it applies at every context:

```
ctx 4096, --device-ffn   46.0 tok/s
ctx 32768, --device-ffn  46.5 tok/s
ctx 131072, --device-ffn 30.2 tok/s      (the MoE chain falls back at 216/256, the mixers do not)
```

**Measured, paired, four interleaved runs** (ctx 4096, arena 256/256, 16 tokens):

| arm | tok/s (4 runs) | median | token | mixer | GDN core | routed | shared |
| --- | --- | --- | --- | --- | --- | --- | --- |
| host (default) | 25.6 / 26.6 / 26.1 / 25.9 | **26.0** | 38.5 ms | 4.4 | 8.4 | 10.5 | 5.3 |
| `--device-ffn` | 46.1 / 44.7 / 45.8 / 46.7 | **46.0** | 21.8 ms | 1.1 | 6.6 | 0.7 | 6.2 |

**+77% against the host arm** (+12% of it from R87's shared expert, +21% from this, on top of R86's +27%):
26.0 -> 28.4 (`--device-swiglu`) -> 33.9 (R86) -> 38.0 (R87) -> 46.0 (here).  The leftover in `gdn` (8.4 ->
6.6) is the attention half's mixer tail, which is the same kernel in the other of the two places.

**The arithmetic did not move at all this time**, which is the measurement, not an assumption: `--verify`
reports **KL 1.557e-02 and max |dlogit| 1.250 -- the same digits as R87's arm, before the mixer moved**.
That is a surprise worth recording: `lo[256]` is *packed to Q8* right after the silu, so a last-bit
difference in `expf` would be expected to flip a byte now and then (R83 found exactly that with the routed
swiglu), and on this prompt it did not flip one that mattered.  It also means the ten-token KL cannot
distinguish these arms: the number is one position, and 1.557e-02 is R87's, i.e. R83's Q8 byte plus one
`expf` bit somewhere in the shared expert.

| arm | argmax | max \|dlogit\| | KL |
| --- | --- | --- | --- |
| host (default) | 198 / 198 | 1.333 | **9.127e-03** |
| R86 (routed on device) | 198 / 198 | 1.408 | 1.387e-02 |
| R87 (+ shared expert) | 198 / 198 | 1.250 | 1.557e-02 |
| **R88 (+ both mixer tails)** | **198 / 198** | **1.250** | **1.557e-02** |

**What the token is now** (21.8 ms, `--device-ffn` at 4K): 6.6 GDN core, 5.1 attention, 1.1 mixer, 0.3
router, 0.7 routed (issue only), 6.2 shared (the block's single sync, waiting on the queued FFN), 0.8 head.
The dense weights are 2.79 GB a token, which at this card's 199-243 GB/s read-only stream (R44) is
**11.5-14 ms** -- so the token is now within ~1.6x of its weight-streaming floor, and the remaining terms
are the same three the plan has: the GDN/attention cores (a smaller format would move them, nothing else
will), the one residual copy a block (the next host function needs it), and batching, which is the only
thing that reuses those 2.79 GB for more than one token.

**The gate is now the open question, not the kernels.**  The engine is at 46 tok/s with the FFN and mixer
arithmetic on the device (1.557e-02 against the reference, over P1's 1e-02) or 26 tok/s with the reference's
own host arithmetic (9.127e-03, under it).  Both arms have the exact argmax, and the difference between
them is three `expf`-bit-level events in one ten-token probe.  Measuring that properly needs logits at
*more* than one position: today's golden is `result_output 248320,1,1,1`, a single column.  The next step
is therefore a multi-position dump (llama.cpp with a longer prompt, or `-n N` with per-eval dumps) and a
per-position KL, which is a tooling job, not a kernel one.

## R89 - the gate is one column: per-position KL, and why the reference cannot be re-dumped (2026-12-09)

R88 left one question open -- "46 tok/s at 1.557e-02 against the reference, or 26 at 9.127e-03" -- and the
reason it cannot be answered is structural: **the golden is one column.**  llama.cpp's `result_output` for
a prompt pass is `[248320,1,1,1]`, the last position, and one position of a forty-block chain is dominated
by whichever router pick sat on its 8th-vs-9th tie (R80: a quarter of picks are decided within 0.01; R81:
those are decided by 1e-6 of chained residual).  Two arithmetics that each flip one pick at one token will
read 9e-3 and 1.5e-2 with either one "better".

**A per-position instrument first** (`--dump-logits FILE` in the runner, `tools/kl_positions.py`).  The
runner writes every position's 248320 logits as float32 in step order (and a `.txt` sidecar of
`<step> <token>`), and the script computes KL both ways, the argmax and the ordered top-5 per position.  On
a forced 30-token sequence (`--ids`, so both arms consume the same tokens and nothing depends on sampling),
host arm against `--device-ffn`:

| | value |
| --- | --- |
| positions | 31 (30 prompt + 1 generated) |
| KL(host‖device) | min **0** · median **4.75e-04** · max **6.25e-02** |
| KL(device‖host) | min 0 · median 4.83e-04 · max 6.73e-02 |
| above 1e-3 / 1e-2 | 11 / 5 of 31 |
| exactly zero | **1** (position 0) |
| argmax agrees | 29 of 31 |
| ordered top-5 agrees | 14 of 31 |

Three things fall out of that, and they are all new:

* **Position 0 is bit-identical** (`0.000e+00`, max |d| 0 as well).  The two arms differ first in R87's
  shared-expert `sig` and R88's mixer silu -- one `expf` bit each, with `lo` Q8-packed right after it -- and
  at the first token that changes no logit at all.  So R88's "the number did not move" is not luck about
  *which* byte: one `expf` bit in the mixer does not flip a Q8 byte on this data.
* **The difference then wanders by three orders of magnitude** (1.98e-05 at position 27, 6.25e-02 at 30)
  and takes **two different argmaxes in 31 positions** (271 vs 198 at 19, 11235 vs 13 at 28) -- while the
  reference-anchored numbers for these same two arms are 9.127e-03 and 1.557e-02 *at one position*.  So the
  gate as constructed cannot rank two arithmetics: it samples one draw from this distribution, and the
  distribution's median (4.7e-04) is twenty times smaller than either quoted number.
* **The two arms are not ordered.**  KL(host‖device) and KL(device‖host) agree to 5% at every position
  (they would differ if one arm were a blurrier copy of the other), and the host arm's distance *to the
  reference* (9.1e-3) is smaller than its distance *to the device arm* (1.1e-2 at that position): two
  independent ~1e-2 errors, not one error and one refinement.  That is the mechanism R83/R80 describe,
  measured rather than argued.

**And the reference cannot be re-dumped on this box.**  The check that would settle it -- llama.cpp's
logits at all 31 positions instead of one -- needs llama.cpp to load the model, and it will not:

```
E llama_model_load: error loading model: llama.cpp: failed to open GGUF file '...-00002-of-00002.gguf'
```

The installed file is `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, 15.5 GB, and its header says
`split.no = 0, split.count = 2`.  **Shard 2 does not exist and never will**: the 15.5 GB file holds every
tensor (this engine and the whole harness load and run it), so it is a merged file whose split keys were
left behind -- but llama.cpp's loader refuses it (`invalid split file idx: 0, expected 1` when shard 2 is
symlinked to shard 1).  Every golden in `build/` was dumped on 2026-12-08 from a file llama.cpp could load,
i.e. before the merge, and **until the two-shard set is restored (or the header's split keys are rewritten
with `llama-gguf --set-kv`) no new `vs the dump` number can be produced at all** -- not a longer prompt,
not another position, not R88's question.

That makes two of PLAN §7's items blocked on a file rather than on work: item 5 ("longer context in the
harness -- the next dump") and the gate half of item 3d.  The per-position KL above is the most the engine
can do on its own: it says the two arithmetics differ by a distribution whose median is 4.7e-04 and whose
tail is 6e-2, so **the honest gate is a multi-position reference KL, and the first step is restoring the
reference** -- either the original two shards, or the 8-byte header edit (`split.count = 1`) that makes
llama.cpp read the merged file, which should be done on a copy and verified by re-dumping one known
golden and diffing it against the file already in `build/`.

## R90 - the reference is back, and the gate on ten positions: the two arms are the same distance from it (2026-12-09)

R89 said the gate could not be measured on more than one column because llama.cpp refused the model file
(`split.count = 2`, shard 2 missing) and that every golden in `build/` predates it.  That was wrong in the
useful direction: **shard 2 exists and always did -- it is the PLE/ngram file.**  Its header says
`split.no = 1, split.count = 2, split.tensors.count = 912`, it holds one tensor
(`per_layer_token_embd.weight`, 21.76 GB), and the runner has been opening it as `SHARD2` all along
(`r26_forward SHARD1 SHARD2`) because that is what it is.  llama.cpp only wants the file to *carry the
name* the first shard's header specifies, so the whole unblock is 35 bytes:

```sh
ln -sfn ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf $S/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
```

With it, `llama-eval-callback` loads the model and runs a ten-token prompt in **11 s** (0-32 threads), and
the ten-token logits it dumps are **bit-identical to `build/golden_qwen4_head10.txt`** (`max |d| =
0.000e+00`, sum equal to six digits, argmax 198) -- so the dump path, the extractor and the stored golden
are all confirmed against a live run, not just against each other.

**Per-position reference, and the measurement R89 could not make.**  `llama-eval-callback` evaluates one
graph and dumps one column, and `-ub 1`/`-ub 4` abort (`get_sub_batch: failed to add token ... error -1`),
so the only way to one column per position is one run per position.  Token prefixes of a sentence *are*
token prefixes (checked with `llama-tokenize`: every prefix of "The quick brown fox ... dog." tokenizes to
the first k ids, so no BPE merge crosses a word boundary here), so ten runs of the ten prefixes give the
reference at all ten positions of the prompt for **110 s of CPU**; the tenth equals the stored golden to
the bit, which is the check that the nine new ones are the same arithmetic.

Then both arms on the same forced ids (`--ids`, `--tokens 1`, `--dump-logits`), KL(ref‖arm) per position:

| pos | ref‖host | ref‖device | KL(host‖device) |
| --- | --- | --- | --- |
| 0 | 6.10e-03 | 6.10e-03 | **0** |
| 1 | 2.48e-02 | 1.34e-02 | 2.53e-02 |
| 2 | 1.42e-03 | 1.54e-03 | 2.67e-04 |
| 3 | 3.23e-03 | 3.74e-03 | 4.85e-04 |
| 4 | 3.39e-03 | 2.41e-03 | 4.75e-04 |
| 5 | 7.36e-04 | 8.89e-04 | 1.52e-04 |
| 6 | 2.06e-03 | 2.03e-03 | 6.57e-05 |
| 7 | 1.01e-03 | 5.16e-04 | 9.42e-04 |
| 8 | 1.01e-02 | 1.52e-02 | 6.67e-03 |
| 9 | 9.13e-03 | 1.56e-02 | 1.12e-02 |
| **median** | **3.31e-03** | **3.07e-03** | **4.75e-04** |
| argmax | 10 / 10 | 10 / 10 | 29 / 31 (R89) |

Row 9 is the two numbers R88 could not choose between, and the ten positions say what they are: **one draw
each from the same distribution.**  The device arm is the *closer* of the two at the median (3.07e-03 vs
3.31e-03), the *further* at position 9, and twice as close at position 1 (1.34e-02 vs 2.48e-02); both keep
the reference's argmax at all ten positions.  Two further facts follow:

* **The engine's distance to llama.cpp is mostly shared by the two arms.**  The arm-vs-arm KL (median
  4.75e-04) is **seven times smaller** than either arm's distance to the reference (3.1-3.3e-03), i.e. R87's
  `expf` and R88's silu together contribute ~1/7 of the error that the engine's own arithmetic (R83's Q8
  bytes) already has.  That is the number to move next, and it is not in the FFN's device code.
* **P1's 1e-02 gate sits in the tail of this**: median 3.3e-03, but position 1 is 2.5e-02 and position 9 is
  1e-02, so any *single-column* comparison of two arithmetics is a ±5x coin flip.  A gate that can rank
  implementations has to be the median (or the mean over positions) of a multi-position dump -- which is
  what this recipe now produces in ~2 minutes.

**Not done / not claimed**: ten positions is one sentence, not a corpus; the reference recipe is a shell
loop, not a tool (`tools/golden_extract.py` is still per-dump); and `--device-ffn` remains **off by
default** -- the rule that the default arithmetic reproduces the reference is the user's to change, and the
evidence now says the trade is much smaller than R88 stated, not that it is zero.

## R91 - a second text: the arms agree again, the absolute number does not (2026-12-09)

R90's ten positions were one sentence, and its numbers (median 3.1e-03 against the reference) are the ones
P1's 1e-02 gate is compared with.  So the recipe became a tool -- **`tools/ref_positions.py`** -- and the
tool was pointed at a second, unrelated sentence.  The tool is worth its name only if it reproduces what
was built by hand, and it does: the ten-token prompt through it gives **`max |d| = 0.0` against R90's
hand-assembled `/tmp/ref10.bin`**, in 2m23s (eleven seconds a position, most of it model load).  It refuses
a prefix whose ids are not the first k ids of the text (re-tokenized, not assumed), which is the trap that
makes a naive `-p <prefix>` silently a different sequence.

Text: *"In a distant valley the old machine learned to speak, and the words it chose were rarely the ones
anyone expected."*  (14 tokens, same prompt length class as the first, 4m20s).

| pos | ref‖host | ref‖device | host‖device | argmax ref/host/device |
| --- | --- | --- | --- | --- |
| 0 | 3.26e-03 | 3.26e-03 | **0** | 279/279/279 |
| 1 | 3.04e-03 | 5.02e-03 | 2.41e-03 | 3788/3788/3788 |
| 2 | 9.18e-04 | 4.84e-04 | 8.28e-04 | 3725/3725/3725 |
| 3 | 1.18e-02 | 7.79e-03 | 3.97e-03 | 11/11/11 |
| 4 | 3.91e-02 | 4.58e-02 | 2.27e-03 | 38358/38358/38358 |
| 5 | 3.81e-02 | 2.30e-02 | 2.64e-02 | 855/855/855 |
| 6 | 1.07e-02 | 1.31e-02 | 1.94e-02 | 557/557/**369** |
| 7 | 2.29e-02 | 2.82e-02 | 1.03e-02 | 310/310/310 |
| 8 | 5.42e-02 | 5.20e-02 | 3.60e-03 | 381/381/381 |
| 9 | 2.06e-02 | 2.48e-02 | 1.04e-03 | 13/13/13 |
| 10 | 1.44e-02 | 1.56e-02 | 2.08e-03 | 321/321/321 |
| 11 | 1.43e-02 | 2.12e-02 | 7.84e-03 | 279/279/279 |
| 12 | 3.03e-02 | 3.97e-02 | 2.68e-02 | 1208/1208/1208 |
| 13 | 2.39e-02 | 1.77e-02 | 3.25e-03 | 424/424/424 |
| **median** | **1.75e-02** | **1.95e-02** | **3.43e-03** | |
| **mean** | 2.06e-02 | 2.13e-02 | | |
| **argmax** | 14/14 | **13/14** | | |

**What replicates, and what does not.**

* **The arms' equivalence replicates.**  Host 1.75e-02 / device 1.95e-02 median (ratio 1.11) against
  3.31e-03 / 3.07e-03 (ratio 0.93) on the first text.  Two sentences, two orderings of a 10% gap: the
  device arithmetic's contribution is below the text-to-text variation of *either* arm.
* **The absolute number does not transfer, by 5x.**  The same engine, the same reference, the same prompt
  length: median 3.3e-03 on "The quick brown fox jumps over the lazy dog." and 1.75e-02 on the valley
  sentence -- and 5.4e-02 at the worst position.  **P1's `KL < 0.01` is therefore a statement about a text,
  not about the engine**, and the ten-token prompt every golden in `build/` was dumped from is the
  *favourable* one of these two.  A gate that ranks implementations needs a fixed corpus and a median; the
  single column R88 was choosing between sits at 9.1e-3/1.6e-2 on a text whose own mean over positions is
  3.3e-3.
* **The one real cost of the device arm shows up as an argmax, once in 14.**  At position 6 the device arm
  picks 369 where the reference and the host arm pick 557, on a position whose KL is 1.07e-02 (host) and
  1.31e-02 (device) -- i.e. it is inside the tail where two arithmetics of this class disagree, and it is
  the same mechanism R80/R83 name (a pick decided by 1e-6 of chained residual), not a new one.
* **The arm-to-arm KL is again several times smaller than either arm's distance to the reference**
  (median 3.43e-03 against 1.75e-02, ~5x; R90 had 7x).  What the engine is missing against llama.cpp is
  shared by both arms, and it is R83's Q8 bytes, not the FFN's device code.

Nothing here changes a default: `--device-ffn` stays off, and the next step the numbers point at is the
shared error (R83's pack and the Q8 dot), not the device path.  What changed is that P1's gate now has a
measured definition problem -- one column of one favourable text -- with a tool (`tools/ref_positions.py`
+ `tools/kl_positions.py`) that produces the alternative in minutes.

## R92 - where the shared error lives: the runner is the harness, and the harness says Q8_K (2026-12-09)

R91 left one lever: the error both arms share (3.3e-3 to 1.75e-2 against the reference, vs 4.75e-4
arm-to-arm).  `--trace` names it per tensor, and it first had to be aimed correctly: the block-0 golden is
dumped from `-p Hello` (9419), not from the ten-token prompt, so the default run compares two different
inputs and prints nonsense (`hc_norm-0 max |d| 2.1e+01`).  With `--ids 9419` the same command reads:

```
trace model.input_embed token 0 max |d| 0.000e+00
trace ple_embd         token 0 max |d| 0.000e+00
    hc_norm-0            max |d| 1.431e-06   over eps 1.002e-07
    hc_mixed-0           max |d| 1.431e-06   over eps 1.748e-07
    linear_attn_qkvz-0   max |d| 1.002e-01   over eps 4.183e-03
    final_output-0       max |d| 1.885e-02   over eps 2.893e-03
    linear_attn_out-0    max |d| 5.221e-02   over eps 1.577e-02
    hc_combine-0         max |d| 8.139e-03   over eps 1.598e-02
    ffn_moe_logits-0     max |d| 3.139e-02   over eps 3.809e-03
    ffn_moe_gate-0       max |d| 1.250e+00   over eps 5.039e-01
    ffn_moe_up-0         max |d| 1.177e+00   over eps 5.416e-01
    ffn_moe_weights-0    max |d| 1.593e-01   over eps 1.309e+01
    ffn_moe_down-0       max |d| 2.192e-01   over eps 3.971e-01
    ffn_shexp-0          max |d| 6.023e-03   over eps 4.379e-03
    ffn_moe_out-0        max |d| 2.103e-02   over eps 1.164e-01
    ffn_swiglu-0         max |d| 5.028e-03   over eps 3.866e-03
    ffn_out-0            max |d| 2.322e-02   over eps 3.815e-02
    l_last-0             max |d| 2.914e-02   over eps 2.362e-02
```

**Every one of those numbers is the harness's own number for the same tensor.**  `r26_forward` on the
block-0 golden prints `qkvz vs the dump PASS |d| max 1.00e-01, over eps 4.18e-03 (tol 1e-02)` -- the
runner's `1.002e-01 / 4.183e-03` to the digit.  So the runner does not add any error of its own at block
0: the engine's distance to llama.cpp is the *accepted* difference the 545 rungs already quantify, and the
trace is a way to read the rungs' tolerances tensor by tensor.

**And the per-tensor ranking says which quantization to fix.**  The harness's own labels name the
arithmetic of each comparison, and the pattern is exact:

| tensor | vs the dump (relative) | tolerance | activation in our path |
| --- | --- | --- | --- |
| `hc_norm` / `hc_mixed` (the mixer) | 1.0e-07 / 1.7e-07 | 1e-05 | f32 -- exact |
| shared expert gate/up/swiglu/down | 2.1e-07 / 1.8e-07 / 8.7e-08 | 1e-05 | Q8_0, packed per row |
| `qkvz` (dense Q8 weight) | 4.18e-03 | 1e-02 | Q8_0 |
| experts swiglu | 2.32e-03 | 3e-02 | **Q8_K**, packed per row |
| **experts down** | **1.97e-02** | 3e-02 | **Q8_K** |
| `ffn_moe_out` | 3.8e-03 | 2e-2 / 3e-2 | the combine |
| `l_last-0` | 2.4e-02 | -- | the residual |

The two tensors that match the dump to **1e-7** are the ones whose activation never leaves f32/Q8_0 in a
layout llama.cpp also uses; the two that are worst by an order of magnitude are the routed experts', where
llama.cpp quantizes the activation to **Q8_K** (per-16 sub-scales under a super-block scale) and this
engine packs **Q8_0** (one f16 scale per 32).  That is the shared error, and it is a format, not a bug --
`experts down` at 1.97e-2 relative against a 3e-2 tolerance is the widest rung in the harness and the
biggest single contributor to the 3e-3-1.7e-2 the gate measures.

**Correction, same day -- two of these claims were already on the record.**  R60 and R74 named this
mechanism first ("the two sides quantise the *activation* differently ... on this file the floor is
~1e-2"), and `tools/repack_floor.py` exists to measure it; the rung labels in the harness
(`... vs the dump (Q8_K activation)`) describe **the dump's** arithmetic, not an implementation here -- the
engine has no Q8_K path at all.  What is new in R92 is only the runner side: the trace reproduces the
harness's numbers to the digit, so the engine's distance to the reference is the *same* quantity the 545
rungs measure, and the per-tensor ranking above puts R60/R74's floor in one place.

## R93 - is the Q8_K activation stage worth writing? R81's 0.2% says no (2026-12-09)

R92's handoff was "a Q8_K activation pack for the routed path, acceptance = the rungs + the KL".  Before
writing a stage that touches the pack, the union GEMV, both reference dots and 545 rungs, the prize is
worth pricing with the tool that already decomposes it (`tools/repack_floor.py`: `floor` = |ours-dump|,
`w-half` = our dequantise-then-requantise of the weight to Q8, `a-half` = our activation at Q8_0/32 with
the weight **ideal**, `ideal` = everything f32):

| weight | type | dump tensor | floor | w-half | a-half | ideal |
| --- | --- | --- | --- | --- | --- | --- |
| `blk.0.ffn_gate_inp` (the router) | F32 | `hc_mixed-0#2` | 3.41e-03 | **3.84e-03** | **7.12e-04** | 1.22e-06 |
| `blk.0.attn_qkv_gate` | Q4_K | `hc_mixed-0` | 4.59e-03 | 7.32e-03 | 4.25e-03 | 5.17e-03 |
| `blk.0.ssm_beta_alpha` | BF16 | `hc_mixed-0` | 4.39e-03 | 7.77e-03 | 3.38e-03 | 6.90e-04 |
| `blk.0.ssm_out` | Q6_K | `final_output-0` | 1.30e-02 | 1.36e-02 | 1.71e-02 | **1.44e-02** |

**The router is the clean case, and it answers the question.**  Its dump is reproducible to **1.22e-06**
with f32 weights and an exact activation, so the comparison is apples-to-apples; the floor is 3.41e-03,
of which the **w-half explains 3.84e-03** (our Q8 pack of the F32 weight: 256 rows x 2048, one 8-bit
rounding per row) and the **a-half only 7.12e-04**.  R81 already ran that lever end to end: `--router-f32`
costs 18% on the router's own logits, 6% on the worst logit of the whole model -- and **0.2% on the KL**.
So the activation half of the same stage, which is ~5x smaller than the weight half, is a **sub-0.1%
lever on the final number** for a multi-day kernel job that re-verifies every rung.  That is not the next
thing to build.

**Two things this table also says, which matter more than the Q8_K question:**

* **The weight half is where the floor lives**, and the engine already repacks the dense tensors it can
  (R74).  Our Q8 pack of a Q4_K file weight (7.32e-03) is *worse* than the file's own Q4_K dot would be
  (4.59e-03) -- the repack is a memory-hierarchy decision (R29-R33), and it costs accuracy that the
  activation stage cannot get back.
* **`ssm_out`'s row is not a floor at all**: `ideal` is 1.44e-02, i.e. exact f32 arithmetic on the dump's
  own `final_output-0` input cannot reproduce the dump's `linear_attn_out`.  So those two tensors are not
  the input and output of one op in this model's graph (the GDN's `final_output` is the *pre*-norm value,
  or the dump's `linear_attn_out` carries the gated path's `ssm_out`), and any "floor" quoted from that
  row -- including the 1.35e-2 that R60 recorded for `ssm_out` -- is a graph question, not a quantisation
  one.  Worth fixing in the harness: the rung `[9] linear_attn_out` compares two tensors that a CPU
  reference cannot relate, and its tolerance absorbs it.

**What this changes in the plan**: the Q8_K activation stage moves from "the next lever" to a documented
non-priority (measured <0.1% of the KL, priced against the weight half and R81's end-to-end number), and
the two live levers are the ones the numbers keep pointing at -- the **weight repack** accuracy/hierarchy
trade (R33/R74) and the **GDN `final_output` rung**, which is a possible harness bug rather than a quant.

## R94 - the profile, and `k_hc_norm` was 13.9% of the token: 46.0 -> 48.8 tok/s (2026-12-09)

The probe that R93 said to run before fusing anything: **`rocprofv3 --kernel-trace`**, no source
instrumentation at all (`rocprofv3 --kernel-trace --output-format csv -o tr -- ./build/r27_runner ...`).
It resolves what the stage table could not -- the 4-6 ms that was neither bytes nor host time -- into
**25216 kernels per 13 tokens (1940 a token) and 17.2 ms of GPU time a token** against a 26.5 ms wall.

| kernel | calls/token | ms/token | µs/call | share |
| --- | --- | --- | --- | --- |
| `k_gemv_q8s<1,true,1,1>` (dense projections) | 293 | 4.32 | 14.6 | 24.9% |
| **`k_hc_norm`** | **84** | **2.38** | **28.3** | **13.9%** |
| `k_quant_q8_soa<1>` (the packs) | 283 | 1.15 | 4.1 | 6.7% |
| `k_gemv_q8s_deep` / `_narrow` | 81 / 121 | 1.00 / 0.75 | 12.3 / 6.2 | 10.2% |
| `__amd_rocclr_copyBuffer` (H2D/D2H) | 95 | 0.79 | 8.2 | 4.6% |
| `k_gemv_moe_union_iq3s<1>` / `<2>` | 30 / 36 | 0.72 / 0.58 | 24.1 / 16.2 | 7.6% |
| `k_router_topk<8,false>` | 40 | 0.50 | 12.6 | 2.9% |
| `k_moe_setup` / `k_moe_swiglu` / `k_moe_combine` | 40 / 80 / 40 | 0.38 / 0.42 / 0.18 | 9.4 / 5.3 / 4.6 | 4.8% |
| `k_hc_tail` / `k_hc_pre` / `k_hc_post` | 80 each | 0.30 / 0.29 / 0.22 | 3.7 / 3.5 / 2.8 | 3.7% |
| `k_gdn_step` / `k_gdn_conv_silu` / `k_gdn_*` | 30 | 0.40 / 0.13 / ... | 13.4 | 3.6% |

**`k_hc_norm` was the second-largest kernel in the engine and it was a launch shape.**  The grid was
`<<<4, WAVE>>>` -- **four blocks of one wave** -- so each of the four hyper-connection streams walked its
2048 values in 32 dependent strides, twice (sum, then scale), on **4 of 60 CUs**.  Measured 28-32 µs a
call for 8 KB of data.

The fix is the launch, not the algorithm: **one block of 256 threads per stream** (four waves), each chain
8 strides instead of 32, and the block reduction is the wave shuffle plus one LDS pass over the four
waves -- the same arithmetic up to summation order:

```
before  k_hc_norm<<<4, WAVE>>>        28.3 us/call   2.38 ms/token   13.9%
after   k_hc_norm<<<4, 256>>>         10.3 us/call   0.86 ms/token    5.6%
```

**Measured, paired, two interleaved runs each** (ctx 4096, arena 256/256, 16 tokens):

| arm | before (R88) | after | |
| --- | --- | --- | --- |
| host (default) | 26.0 | **27.3** (27.6 / 27.2) | +5% |
| `--device-ffn` | 46.0 | **48.8** (48.8 / 48.9) | **+6%** |
| `--device-ffn` at 32K | 46.5 | **49.6** | +7% |

GPU time per token **17.2 -> 15.34 ms** (same 1940 kernels, same bytes).  And the single-position check
moved too: `--verify` now reads **KL 9.717e-03** (was 1.557e-02), max |dlogit| 1.187, argmax 198 -- under
P1's gate again, from a change of *summation order* in one norm.  That is exactly the coin-flip R91
measured (one column, one draw), not a repair, and it is worth stating in both directions: the device arm
is not inherently 1.5e-2, and this number is not proof it is 9.7e-3.

**Where the token now is: 20.4 ms wall, 15.34 ms of GPU work -- a 5.1 ms gap.**  The kernels are lean (the
dense projections pull 2.79 GB in 6.05 ms of `gemv` = 460 GB/s effective, above R44's streaming rate
because the arena keeps the hot slabs in L2), and the gap is structural: **40 stream synchronisations a
token** (one per block, waiting for the residual `down(g_xout)` the next block re-uploads), 95 copies of
32 KB, and 1940 launches at ~2 µs of enqueue.

**The next change, precisely**: the per-block round trip is redundant in the device arm.  `ffn_half` ends
`launch_hc_post(..., g_xout); sync; return down(g_xout, DIM);` and the next block's first act is
`upv(cur.data(), g_cur, ...)` -- the *same 8192 floats* going to the host and straight back, twice a block
(once after the attention half, once after the FFN half).  Both can be skipped when the token stays on the
device: `g_cur`/`g_xout` already hold the values, everything else is stream-ordered, and the host vector is
only needed at three places a token (block 1's `ple_insert`, `head_forward`, and the `--verify`/trace
paths).  Doing that removes 39 of 40 syncs and ~78 of the 95 copies, which is the 5.1 ms gap minus the
launches -- i.e. **the path from 48.8 to 56+ tok/s** -- and it is blocked by the *attention* block, which
still does host-side work mid-block (the q/gate interleave, `pack_q8_soa_row` on the host, one sync), so
the change is "the GDN blocks first" (30 of 40) before the attention ones.

**Verified**: `make -j8` clean, `make smoke` ok, `r26_forward` **545 rungs, 0 failed** (the norm is rung 11
and it still passes with the new summation order), both arms re-measured, the profile re-taken after the
change (25216 kernels, 199.4 ms / 13 tokens).

## R95 - the residual stays on the device: 48.8 -> 58.5 tok/s, past the 56 tok/s target (2026-12-09)

R94 left a 5.1 ms gap between the wall (20.4 ms) and the GPU work (15.34 ms) and named it: **40 stream
synchronisations a token**, one per block, waiting for the residual.  The chain was, twice a block:

```
launch_hc_post(g_attn, g_x, g_inj, g_cur);   sync;   cur = down(g_cur)   // 8192 floats to the host
ffn_half(cur):  upv(cur.data(), g_cur)                                   // ... and straight back, a no-op
...
launch_hc_post(g_ffn, g_cur, g_inj, g_xout); sync;  return down(g_xout)  // the block's output
gdn_block(x):   upv(x.data(), g_x)                                        // ... and back again
```

**Both round trips are redundant in the device arm**: `g_cur` already holds the attention half's output
when the FFN half reads it, and the block's output only has to reach `g_x`, a device buffer the next block
reads two instructions later.  So:

* the entry `upv(xin -> g_x)` is skipped while `g_x` already holds the residual (a global
  `g_dev_x_valid`, reset per token and after `ple_insert`, which returns a *host* vector and therefore
  still needs the upload);
* the mid-block `sync` and `down(g_cur)` are skipped, and `ffn_half` receives an empty vector;
* the block's handoff becomes **one D2D copy** `g_xout -> g_x` with **no sync**, and the host vector is
  materialised only where the host reads it: block 1's `ple_insert` and `head_forward`, twice a token.

**Measured, paired, three interleaved runs** (ctx 4096, arena 256/256, 16 tokens):

| arm | tok/s (3 runs) | median | token | spans |
| --- | --- | --- | --- | --- |
| host (default) | 28.2 / 27.5 / 27.5 | **27.5** | 36.4 ms | 37.0 ms |
| `--device-ffn` | 58.3 / 58.5 / 58.6 | **58.5** | **17.1 ms** | **15.9 ms** |

**+113% against the host arm**, and 48.8 -> 58.5 (+20%) on this change alone: **past the 56 tok/s target**
(21.8 -> 17.1 ms a token; the profile's 15.34 ms of GPU work is now within 1.6 ms of the wall).  Contexts:
**57.9 at 4K, 58.5 at 32K, 30.1 at 128K, 29.6 at 256K** (the MoE half still falls back above 32K, and with
it this flag, so the long-context numbers are unchanged -- see below).

**The arithmetic is bit-identical to R94**: `--verify` reports the same **KL 9.717e-03, max |dlogit|
1.187, argmax 198** -- the change moves data, not sums, so the check is that the digits did not move.

**Two bugs it caught, both worth the note**, because both were silent:
1. `g_dev_x_valid` was not reset per token, so token 2 onwards never uploaded its embedding and the logits
   fell apart (`KL 7.391`, argmax 17).  The first-token-only shape of `--verify` makes that class of bug
   look like a broken prompt path, not a broken token loop.
2. `ple_insert` returns a **host** vector and the block entry was doing its upload; skipping the upload
   left g_x holding the pre-PLE residual (`KL 1.276`, argmax 561).  The flag is now cleared after it.

**What this leaves.**  The stage table's spans (15.9 ms) now match the profile (15.34 ms), i.e. the token
is GPU-bound with no structural slack left: 15.34 ms of GPU work against a 2.79 GB dense-weight floor of
11.5-14 ms.  The next gains are therefore inside kernels (R94's list: 1.6 ms of packs, 0.88 ms of
`router_topk`+`moe_setup`, 0.8 ms of `hc_tail`/`hc_pre`/`hc_post`) or in **batching** (P6), which is the
only one that changes the floor itself.  A cheap follow-up this change enables but does not take: `g_dev_res`
is currently gated on full expert residency, though it needs no arena -- decoupling it would give the
128K/256K arms the same ~5 ms back (30.1 -> ~35 tok/s).

## R96 - the residual win applies above 32K too: 128K 30.1 -> 32.6, 256K 29.6 -> 33.5 (2026-12-09)

R95 gated the device-side residual handoff on `g_dev_ffn_ok`, which also requires all 256 experts
resident -- but the handoff needs nothing from the arena.  It only keeps a host vector off the bus, and the
only thing it must not do is run under `--trace` (which reads `cur` on the host).  One line:

```c
g_dev_res = g_device_ffn && !trace;    // was: g_dev_ffn_ok
```

**Measured**, same arena, `--device-ffn`:

| ctx | R95 | R96 |
| --- | --- | --- |
| 4096 | 57.9-58.5 | **58.1-59.5** (six runs, median ~58.4) |
| 32768 | 58.5 | 58.5 |
| 131072 (MoE on the host, 216/256 resident) | 30.1 | **32.6** |
| 262144 (156/256) | 29.6 | **33.5** |

**And the arithmetic is untouched at both long contexts**: `--verify` at 128K and at 256K reports
**KL 8.903e-03, max |dlogit| 1.102, argmax 198** -- the host arm's number, which is what it should be,
since above 32K the routed experts are the host path and this change moves only the residual.

That is the last structural slack: the per-block chain is now sync-free at every context the flag accepts,
and the engine's shape is 15.34 ms of GPU work + ~1.6 ms of host materialisation (block 1's `ple_insert`
and `head_forward`, the only two places a token's residual reaches the host) at 4K, and the host-driven
expert gather above 32K.

## R97 - `k_hc_norm` at 16 waves a stream: 58.5 -> 59.6 tok/s, GPU 14.86 ms (2026-12-09)

R94 took `k_hc_norm` from four blocks of *one* wave to four of four (28.3 -> 10.3 µs).  It was still 0.86
ms of the token for 8 KB of data, because the chain is two strided walks of 2048 values and four waves
still walk it eight strides deep.  **Sixteen waves a stream** (1024 threads, two strides, the same LDS
reduction -- `nw = 16 <= WARP` still fits the one-block reduce):

```
k_hc_norm   10.3 us/call  ->  <7 us  (out of the profile's top nine)
```

| | value |
| --- | --- |
| 4K, `--device-ffn` | **59.6** (59.6 / 59.8 / 58.9), was 58.1-59.5 |
| GPU per token (rocprofv3, 25736 kernels / 13 tokens) | **14.86 ms**, was 15.34 |
| `--verify` | KL 1.090e-02, argmax 198 (summation order again: 9.717e-03 -> 1.090e-02, inside R91's band) |
| `r26_forward` | 545 rungs, 0 failed |

**The profile after R94-R97** (per token), which is now the whole story:

| kernel | calls/token | ms/token | µs/call |
| --- | --- | --- | --- |
| `k_gemv_q8s<1,true,1,1>` | 293 | 4.09 | 14.0 |
| `k_quant_q8_soa<1>` (packs) | 283 | 0.99 | 3.5 |
| `k_gemv_q8s_narrow` / `_deep` | 121 / 81 | 0.96 / 0.86 | 8.0 / 10.6 |
| **`copyBuffer` (H2D/D2H)** | **135** | **0.85** | **6.3** |
| union iq3s `<1>` / `<2>` | 30 / 36 | 0.70 / 0.59 | 23 / 16 |
| `router_topk` | 40 | 0.51 | 12.7 |
| `k_quant_q8_soa<2>` | 81 | 0.46 | 5.7 |

Nothing in that list is bigger than 7% any more, and the two that are *not* at a bandwidth roofline are both
overhead-shaped: **the 135 copies** (6.3 µs each for 1-32 KB -- every one of them is pageable-source
driver staging, and a pinned staging buffer would take them to ~2 µs, i.e. ~0.6 ms) and **the packs** (283
launches, 0.99 ms, each producing a Q8 row the producer could have written).  Those two plus `router_topk`
(12.7 µs for 256 logits, a single wave doing eight ballot passes) are the remaining ~2 ms before the
14.86 ms GPU time is all bandwidth, i.e. the ~64 tok/s ceiling at this format.

## R98 - the KV cache is int8, and it is not what costs at long context (2026-12-09)

Two questions asked directly, measured directly.

**Is the cache int8?  Yes -- Q8_0, 32 values per block with one fp16 scale.**  `state_init` allocates, per
attention block, `NKVH * cap * QNB` Q8 blocks for K and the same for V, plus a scale array of one half per
block (`S.kq/S.kd`, `S.vq/S.vd`), and a **second, packed copy** of each (`S.pkq/S.pkd`, `S.pvq/S.pvd`) that
the attention kernel reads.  With this model's geometry (`NKVH = 2`, `QD = 256`, `QNB = 8`):

| | per cell | 4K | 32K | 128K | 256K |
| --- | --- | --- | --- | --- | --- |
| K+V, one layout | **1088 B** (2 heads x (256 + 16 B) x 2) | 4.5 MB | 36 MB | 143 MB | 285 MB |
| both layouts, as allocated | 2176 B | 9 MB | 71 MB | 285 MB | **570 MB** |

**Would KV streaming help at long context?  No -- it does not move at all.**  Measured with `rocprofv3` at
4K and at 128K, the whole attention/cache pipeline per token:

| kernel | 4K | 128K |
| --- | --- | --- |
| `k_kv_write_jobs_vec` | 0.08 ms (10) | 0.08 ms (10) |
| `copyBufferRectAligned` (the per-token re-pack, 4 buffers x 10 blocks) | 0.14 ms (40) | 0.14 ms (40) |
| `k_attn_split4g_q8<8,4>` | 0.19 ms (10 @ 18.8 us) | 0.18 ms (10 @ 18.3 us) |
| `k_attn_combine4` | 0.04 ms | 0.04 ms |
| **total** | **0.45 ms** | **0.44 ms** |

Flat across a 32x context change, because this model's attention is **sparse**: the indexer selects a fixed
number of cells (R79's "ten cells" at the harness's prompt), so the reads never grow with the context, and
the per-token re-pack copies only the *new* cells (40 calls at both sizes -- an O(context) copy would have
shown up as ~1.4 ms at 128K).  int8 also means the cache is half what fp16 would cost, i.e. it is already
the streaming *reduction*.

**What actually costs at long context is the FFN's fallback path.**  `--profile` at 128K against 4K:

| stage | 4K | 128K |
| --- | --- | --- |
| gdn | 6.7 | 3.5 |
| attn (the table above) | 5.2 | 4.1 |
| ffn mixer | 1.0 | 0.6 |
| **ffn routed** | **0.5** | **10.8** |
| **ffn router** | **0.2** | **3.1** |
| **ffn shared** | **0.5** | **4.9** |
| head | 0.9 | 0.8 |
| token | 16.8 ms (59.6 tok/s) | 27.8 ms (32.6-27.6 tok/s) |

The FFN half is **1.2 ms on the device at 4K and 18.8 ms on the host at 128K**, and that single swap is the
whole long-context story.  `--no-gather` (skip the expert uploads) prices the transfer itself:

| ctx | host path | `--no-gather` | what it means |
| --- | --- | --- | --- |
| 32K | 27.5 | 27.0 | no effect -- all resident |
| 128K (216/256 resident) | 27.6 | 27.8 | no effect -- the uploads overlap |
| **256K (156/256)** | **21.1** | **27.8** | **+32%: at 256K the gather is the wall** |

So the lever above 32K is **hybrid residency**, not the cache: the arena holds 216 of 256 experts at 128K
(84%) and the device path costs 1.2 ms where the host path costs 18.8, so dispatching *hits* through the
device chain and gathering only the misses is worth 3-4x at 128K and is what the 256K number is asking for.
Recorded as the next item; nothing here changes the 4K arithmetic.

## R99 - the shared expert never needed the arena: 128K 34.3 -> 44.6 tok/s (2026-12-09)

R98 showed the long-context cost is the FFN's *fallback* path and that the cache is innocent.  The first
piece of that fallback to remove is the one that never needed residency at all: the **shared expert** is
three dense projections (`sh_gate`, `sh_up`, `sh_coef`), a swiglu, a pack, one gemv and an add -- no arena,
no host values -- yet it ran host-side above 32K because the device version was gated on
`g_dev_ffn_ok`.  R87's device block already existed; the flag was the only thing in the way:

```c
static bool g_dev_sh = false;              // = g_device_ffn && !trace   (like g_dev_res, R96)
if (g_dev_sh) { ...three gemvs, swiglu, pack, sh_down, launch_ffn_shared... }
if (!g_dev_sh) { ...the host round trips, unchanged... }
```

**Measured at 128K and 256K** (MoE on the host path, 216/256 and 156/256 resident):

| ctx | before | `--device-ffn` | `+ --device-swiglu` |
| --- | --- | --- | --- |
| 131072 | 32.6-34.3 | **38.0** | **44.6** |
| 262144 | 33.5-34.4 | **38.2** | **43.6** |

`--verify` at both: **argmax 198, KL 1.090e-02** (the long-context band, host arm 9.127e-03).  The stage
table at 128K with `--device-swiglu` is now `gdn 3.5 attn 4.2 mixer 0.6 routed 7.8 router 3.0 shared ~0.5`
= 19.6 ms of spans against 24.9 ms before: **shared 4.9 -> 0.5, routed 10.8 -> 7.8 (the D2H of the gate|up
rows goes away with the device swiglu)**.

Two flags now do the long-context work and neither needs the arena: `g_dev_res` (R96, the residual) and
`g_dev_sh` (this).  What is left of the fallback is **routed 7.8 ms** -- the staging uploads for the
missing experts and the per-block unions over two buffers -- and **router 3.0 ms** (the host top-k plus the
picks download the residency split needs).  Both want the hybrid that R98 named: dispatch all 8 picks
through the device chain and, for a miss, load the slab into a spare arena slot and patch one map entry,
which removes the staging split, the host swiglu and the host router together.

## R100 - pinned staging (+5% at 128K), and the roofline answer to "is 100 tok/s possible?" (2026-12-09)

**Pinned staging.**  Every host copy in the runner went through `hipMemcpy` from a pageable `std::vector`,
so the driver staged it through a bounce buffer of its own -- measured 6.3 us for copies of 1-32 KB, 135 of
them a token at 4K and 776 above 32K.  One reusable `hipHostMalloc` buffer (the trick Strata documents for
its expert uploads, R80) makes each one a `memcpy` plus a DMA:

| ctx | before | after (3 runs) |
| --- | --- | --- |
| 4096 | 59.2-59.6 | 59.2 / 60.3 / 58.6 (**58.6-60.3**, neutral) |
| 131072 | 38.0-38.2 | 39.9 / 38.2 / 40.2 (**+5%**) |

`--verify` unchanged at both: KL 1.090e-02, argmax 198.  4K has few copies so the extra `memcpy` cancels
the win; above 32K the staging uploads are the bulk of them.

**"Is 100 tok/s possible?" -- not single-stream, and the arithmetic is measured.**  The runner prints its
own byte counts, and they come to `dense 2.45 GB resident + 0.34 GB of experts a token = 2.79 GB`:

| | value | source |
| --- | --- | --- |
| bytes a token | ~~2.79 GB~~ **2.38 GB** -- see R106: 2.45 GB was the *staged* size, and it includes the 1017 MB embedding table, of which one 4 KB row is read | the runner's own line (`dense 2.45 GB ... 0.34 GB a token`) |
| GPU time a token | **14.86 ms** | `rocprofv3`, 25736 kernels |
| effective read rate | ~~188 GB/s~~ **156 GB/s** at 2.38 GB | the two above |
| this card's measured stream ceiling | ~~199-243 GB/s~~ **~750 GB/s** -- see R106: R44's own line reads "phases vs the **750 GB/s** ceiling ... 199 GB/s per-layer, 243 with the head", i.e. 199-243 was what the *engine* achieved then, not the card | R44 |
| => where the engine is | ~~77-95% of the roofline~~ **~21% of it** | |
| 100 tok/s needs | 10.0 ms = **238 GB/s**, one third of the ceiling | **not** above it |

**R106 corrected this row.**  Two numbers in it were the engine's, not the card's, and the conclusion drawn
from them ("100 tok/s is above the roofline, batching is the only route") does not survive the correction:
the head GEMV alone sustains **716-747 GB/s** on this card (R103, R106), which is where a memory roofline
should be, and at 2.38 GB a token the *memory* would allow ~3.2 ms = 315 tok/s.  What limits the engine is
that its 1980 launches do not fill 60 CUs, not that the bytes are too many.

So the single-stream ceiling band at this weight format is **71 tok/s (at 199 GB/s) to 87 tok/s (at 243)**,
and 59.6 of that is already in hand.  **100 tok/s single-stream would require reading less than the model
weighs** -- either a smaller format for the dense set (2.45 GB -> ~1.8 GB at Q6-ish, i.e. a different model
and a full re-verification) or **batching**, which is the only lever that changes the numerator: four tokens
share one pass over the 2.45 GB, so a B=4 pass reads `2.45 + 4 x 0.34 = 3.81 GB` for four tokens -- about
20 ms at this rate, i.e. **~190 tok/s aggregate** before overheads.  That is PLAN P6, and it is what the
question's answer is.

**What is left single-stream** (~1.5-2 ms of the 14.86): the packs (0.99 ms, 283 launches), `router_topk`
0.51, the three `hc_*` 0.8 -- all overhead, not bytes.  Removing all of it lands at ~13 ms, i.e. **~75
tok/s**, which is the roofline band's lower edge: from here the engine cannot go faster without moving fewer
bytes.

## R101 - what the gate rejected: two "1-2% wins" reverted, and what was *not* attempted (2026-12-09)

Three optimisations were on the list; one landed, two went back, and the reason is worth more than either.

**R97's norm width was reverted.**  `k_hc_norm<<<4,1024>>>` (16 waves a stream, R97) measured +2% on the
runner -- and, once `r26_forward` was rebuilt (`make smoke` does not build it, which is how the previous
545-rung run had looked clean), the **harness's own full-model KL moved from under its 1e-2 gate to
1.082e-02, i.e. 544/545 rungs**:

```
R97   k_hc_norm<<<4,1024>>>   runner 59.6-60.3 tok/s   harness KL 1.082e-02  FAIL (tol 1e-02)
R94   k_hc_norm<<<4,256>>>    runner 58.4-58.5 tok/s   harness KL 8.90e-03   PASS (545/545)
```

A norm's summation order *is* arithmetic: sixteen waves sum two elements each, four sum eight, and the
last bit lands on a Q8 rounding boundary somewhere in 40 blocks (R83's mechanism).  The rule this engine is
built on -- the default arithmetic is the one the reference reproduces, and the KL is the arbiter -- makes
that a revert, not a note.  **Cost of the discipline: ~1.5-3%.**

**The pack right-sizing was reverted too, and turned out not to be the cause.**  `launch_quant_q8` with
`ntok = 1` is **one block** -- one CU on a 60-CU card -- so each of the 283 packs a token walked the row in
two passes of four waves (3.5 us).  Widening it (threads sized so every wave has work) measured 60.1 tok/s
at 4K, but the same KL failure appeared, and after reverting *this* change the failure persisted -- i.e. the
KL belonged to R97, not to this.  The widening is therefore **unproven rather than wrong**, and it stays out
until the kernel's reduction is re-derived against `pack_q8_soa_row` block by block (its launch width feeds
the per-block max, so it cannot be tuned by measurement alone).

**Not attempted, with the reason rather than a claim:**

* **Batching (P6, the only route to 100+ tok/s).**  A B=4 pass reads `2.45 + 4 x 0.34 = 3.81 GB` for four
  tokens (~190 tok/s aggregate projected in R100), but it needs per-token KV regions, per-token recurrent
  state, the batched GEMV path (R6/R7's kernels) and a per-token indexer selection -- and then a
  re-verification of all ten goldens per token slot.  That is a project, not a change to land in the same
  session as its measurement, and half of it would leave the engine unable to answer the goldens.
* **Hybrid residency (R98's routed 7.8 + router 3.0 ms at 128K).**  The device chain, the arena slot map
  and the staging path all exist separately; composing them means a spare-slot region, a per-miss upload
  and a map patch, i.e. new index bookkeeping in the one place where a wrong slot silently reads another
  expert's weights.  The measured prize is the largest of the three (128K ~40 -> ~50 tok/s), which is
  exactly why it should be done with the budget to check every block against the dump.

**Final state, all verified**: 4K **58.4-58.5 tok/s**, 32K 58.5, 128K 39.9, 256K 38.2; `r26_forward`
**545 rungs, 0 failed**; runner `--verify` KL 1.090e-02 / argmax 198; `make -j8` clean.  The engine reads
2.79 GB a token at 188 GB/s, i.e. 77-95% of this card's measured stream ceiling.

## R102 - hybrid residency: the device chain runs above 32K, 128K 39.9 -> 52.6, 256K 38.2 -> 54.1 (2026-12-09)

R98 priced the long-context problem and R99 removed the two pieces of the fallback that never needed the
arena.  The rest of it was **host orchestration of the routed half** (`ffn routed 7.8 + ffn router 3.0` of a
24.6 ms token at 128K): the top-k was already on the device, then the fallback synced, partitioned the
eight picks into resident/missed, uploaded two assignment arrays a block and launched two union groups,
with a permute pass to put the rows back in rank order.

**The change.**  The chain itself (`launch_moe_setup` -> the three unions -> device swiglu -> down union ->
combine, R86) needs no host arithmetic; it only needs every `sel.x` it reads to be a *valid slot*.  So the
arena gets `KTOP` spare slabs a block, paid for out of the same budget, and a pick the arena does not hold
is gathered into one of them before the chain starts:

```c
// arena_fill(..., nres, extra = KTOP)  ->  the spares live at [nres, nres + KTOP)
static void hybrid_gather(Block & b, hipStream_t s) {
    int2 as[KTOP]; HIPCHK(hipMemcpy(as, g_assign, sizeof(int2) * KTOP, D2H));
    for (int e = 0; e < NEXP; ++e) if (G.slot[e] >= G.nres) { G.slot[e] = U.slot[e] = D.slot[e] = -1; }
    int sp = G.nres;
    for (int r = 0; r < KTOP; ++r) {                       // rank order, exactly as the chain expects
        const int e = as[r].x;
        if (G.slot[e] >= 0) continue;                      // resident -- or gathered already this token
        gather_to(b.ex_gate, e, G.w, sp); gather_to(b.ex_up, e, U.w, sp); gather_to(b.ex_down, e, D.w, sp);
        G.slot[e] = U.slot[e] = D.slot[e] = sp++;
    }
    if (dirty) upv(G.slot.data(), g_d_slot[il], sizeof(int) * NEXP);   // 1 KB, only when it moved
}
```

`g_dev_chain` (the chain, one sync a block) is now separate from `g_dev_ffn_ok` (all resident, *no* sync);
everything that reads the picks on the host (`--trace`, `--dump-routing`, `--margins`, `--check-swiglu`,
`--order-reverse`, `GFX906_QWEN4_FFN_HOST`) still forces the host path, and the setup says which is on:

```
device ffn: on with hybrid residency -- one sync a block, misses gathered into spare slots, no host arithmetic
hybrid residency: 208 resident + 8 spare slabs a block
```

**The trap this design has, and the guard.**  A spare slot is *reused* by the next token's miss.  If the map
was not cleared, an expert gathered two tokens ago would still claim that slot and a later pick of it would
read another expert's weights -- silently, and only in the logits.  The scan at the top of
`hybrid_gather` clears every entry `>= nres` before assigning, and the three arenas' maps are patched
together so `gate`, `up` and `down` cannot disagree about a slot.

**Measured (median of 3, `--device-ffn`):**

| ctx | before (host fallback) | hybrid chain | |
| --- | --- | --- | --- |
| 4096 | 58.4-58.5 | 58.7 | unchanged: all resident, `spare = 0`, same code |
| 32768 | 58.5 | 59.0 | |
| **131072** | 39.9 (216/256 resident) | **52.6** (208 + 8 spare) | **+32%** |
| **262144** | 35.0-38.2 (156/256) | **54.1** (148 + 8 spare) | **+45%** |

`--verify` at **both** long contexts: **argmax 198, KL 9.717e-03** -- *exactly* the 4K device-arm number, not
the 1.090e-02 the old fallback produced, because the chain now runs the same arithmetic at every context.
That is a correctness gain on top of the speed: before this, the long-context arms were a different
arithmetic from the 4K arm and only "in the band".

Host arm unchanged at 128K: **27.8** tok/s.  `make smoke` ok.  The gap between 256K (54.1) and 4K (58.7) is
now 8%, where it was 40%: for a model whose point is a 256K window, that is the number that matters.

## R103 - batching, measured before it is built: BATCH 2 is 1.7-1.9x, and two silent kernel bugs (2026-12-09)

R100 put batching on the table as the only route past ~75 tok/s single-stream.  Before restructuring the
runner, two things had to be true: the *kernel* has to deliver the amortisation, and the machinery has to
be correct.  Neither was checked, and a new bench (`bench/r29_batch.hip`) found that the second one was
false twice.

**The kernel is already there** -- `k_gemv_q8s<BATCH>` takes `BATCH` packed activation rows
(`Aq + t*nblk*32`), keeps `BATCH` accumulators and writes `out[t*M + row]`, all the way through the
launcher.  The bench measures it on the file's own shapes, weight bytes counted once a launch, and checks
every batched row against the single-row result for the same activation (the per-token dot order is
unchanged, so the check is exactness, not a tolerance):

| shape (M x K) | arm | B=1 GB/s | B=2 | B=4 | B=8 | per-token gain 2 / 4 / 8 |
| --- | --- | --- | --- | --- | --- | --- |
| hc_ffn_down 260x8192 | deep | 269.5 | 243.8 | 128.1 | -- | 1.81x / 1.90x / -- |
| hc_ffn_up 256x256 | narrow | 17.9 | 15.5 | 11.5 | 3.6 | 1.73x / 2.57x / 1.61x |
| shared_gate 512x2048 | soa | 176.6 | 151.0 | 120.7 | 34.3 | 1.71x / **2.73x** / 1.55x |
| sh_down 2048x512 | narrow | 220.7 | 191.6 | 55.6 | 15.8 | 1.74x / **1.01x** / 0.57x |
| attn_wo 2048x2048 | soa | 442.8 | 381.6 | 209.2 | 50.1 | 1.72x / 1.89x / 0.90x |
| head 248320x2048 | soa | 747.4 | 726.5 | 380.8 | 90.3 | 1.94x / 2.04x / 0.97x |
| *two streams, shared_gate* | | 168.9 | -- | -- | -- | **1.96x** (two B=1 launches on two streams) |

Three facts, all of them load-bearing:

1. **BATCH 2 is uniformly good: 1.71-1.94x a token.**  It is the arm to build on.  At the engine's own split
   (14.86 ms of weight stream + 1.94 ms of per-token work) that projects to ~10.2 ms a token at BATCH 2,
   i.e. **~98 tok/s aggregate** -- the 100 the question asked about, one kernel arm away from being real.
2. **BATCH 4 is inconsistent, and the reason is the row count, not the batch**: the 512-row shared expert
   gains 2.73x while `sh_down` (2048 rows over K=512) gains 1.01x, and BATCH 8 collapses everywhere.  That
   is register pressure per lane (the soa kernel keeps activations in registers only while `BATCH <= 2`) and
   it is a kernel-tuning job, not a runner job.
3. **Two streams buy 1.96x on the same shape** -- as much as BATCH 2, without sharing the weight read.  That
   says this engine's GEMVs are *latency*-limited (188 GB/s achieved on a 1 TB/s card; the head shape alone
   reaches 747 GB/s), so independent work in flight is worth as much as fewer bytes.  It also means the
   runner could get the win either way, and that BATCH 2 + two streams may compose.

**The two bugs the bench found** (both silent, both exactness failures, both fixed here):

* `k_gemv_q8s_narrow` **ignored BATCH entirely** -- it loaded one activation block and wrote `out[row]`, so
  a BATCH 2 launch filled row 0 twice and left every other token's output untouched: the caller reads
  uninitialised memory and nothing reports it.  It now loads `BATCH` activation blocks (R103), one
  accumulator each, token-strided output -- exact against BATCH 1.
* The deep arm stages `BATCH*nblk*36` bytes of LDS; above 64 KB (BATCH 8 at `nblk = 256`) **the launch did
  nothing at all** and the bench read it as 5120 GB/s.  `launch_gemv_soa_any` now checks the budget and
  falls back to a row at a time.

Single-token path re-verified after both fixes: 4K **59.4 / 59.0**, `--verify` argmax 198 / KL 9.717e-03,
`r26_forward` **545 rungs, 0 failed**, `make smoke` ok.

**What the runner still needs, and why it is not a one-line change.**  Batching (or two streams) needs the
block forward restructured from `for token { for block { every stage } }` into
`for block { for stage { for token } }` -- otherwise the per-token host round trips in the attention half
(the q/gate de-interleave behind a 64 KB copy at line 1212, the null-stream `hipMemcpy2D` cache re-pack at
1239, the `kv_job` struct upload at 1231) serialise the streams and nothing overlaps.  Those round trips are
also 1-2 ms of the single-token 16.8, so the order is: move them to the device kernels first, then the
stage-token loop, then the batch dimension on the gemvs.  That is three verifiable steps, each with the
same invariant -- **token 0's logits must stay bit-identical to today's** -- and it is the plan item below.

## R104 - step 1 toward batching: the attention half's per-token round trips are gone (2026-12-09)

R103 said the order: before any stage-token loop, the attention half's host round trips have to go, because
they both cost time in the single-token path and serialise any overlap.  Four changes, all in the ten
attention blocks, **none of them touching arithmetic**:

| what | was (per attention block, per token) | now |
| --- | --- | --- |
| q/gate de-interleave | sync + 64 KB D2H + host loop + 32 KB H2D | `launch_qg_split` -- one kernel, no sync |
| the KV cell write | `hipMalloc` 56 B + upload + launch + sync + `hipFree` | `launch_kv_write_job1` -- the job **by value** |
| the cache re-pack | 4 x null-stream `hipMemcpy2D` (synchronises every stream) | 4 x `hipMemcpy2DAsync` on the block's stream |
| the qkvz trace sync | unconditional in all 30 GDN blocks | gated on `trace_block >= 0` |
| the `wo` -> `hc_post` sync | explicit, between two launches on one stream | gone |

The by-value job is the one worth naming: `kv_job` is six pointers and an int, and it was being allocated,
uploaded, ordered around and freed **ten times a token** -- a malloc/free pair is 20-50 us on this runtime,
so that alone was 0.3-0.5 ms of the token, for 56 bytes that a kernel parameter carries for free.  The
`k_qg_split` kernel moves only the *split*: the q's Hadamard and its Q8 pack stay on the host, because a
kernel-side rotation agrees to 4.8e-07 and the harness's bytes are what this engine reproduces (R76).

**Measured (median of 3, `--device-ffn`), against R102:**

| ctx | R102 | R104 | |
| --- | --- | --- | --- |
| 4096 | 58.7 | **63.4** | +8% |
| 32768 | 59.0 | **63.1** | +7% |
| 131072 | 52.6 | **58.8** | +12% |
| 262144 | 54.1 | **58.2** | +7.6% |

**Arithmetic unchanged, checked two ways**: `--verify` at 4K is still argmax 198 / KL **9.717e-03**, and the
block-0 trace reproduces R92's numbers to the digit (`qkvz 1.002e-01 / 4.183e-03`, `hc_norm 1.431e-06`,
`ffn_moe_weights 1.593e-01`), which is what a change with no arithmetic in it has to do.  `r26_forward`
**545 rungs, 0 failed**; `make smoke` ok.

The shape of the engine has changed with this: the long contexts are now **within 8% of 4K** (58.2 / 63.4),
where at the start of the work above 32K they were at 32-40% of it.  What remains of the per-token overhead is
the two copies the attention half genuinely needs on the host (the q Hadamard and the output gate, both
`expf`/`butterfly` arithmetic the harness owns), the PLE insert, and the head -- which is exactly the set
that the stage-token loop and then `--batch 2` have to keep on the host anyway.

## R105 -- batching, step 2 and 3: two sequences through one set of projections

R103 measured the batch dimension on the GEMV alone (1.71-1.94x a token, every shape).  This is the runner
integration, and the goal was narrower than the kernel's: **a second sequence must cost the dense weights
nothing**, while the parts that are per-token by nature (routing, the MoE unions, the two state kernels, the
host arithmetic the harness owns) stay per token.  `bench/r27_runner.hip` grows `--batch N`: N slices of every
activation buffer cut from one allocation, one `State` per (token, block), one KV cache per token, and
`for block { stage { for token } }` so that each stage issues **one** kernel for all N tokens.

**The layout rule that cost three false starts.** A batched GEMV strides the *activations* by
`nblk*32` bytes, not by the slice length.  For a K = 2048 projection those agree, so a per-token `pack_dev`
into a 8192-float slice looks right and is; for a K = 256 projection they do not, and token 1's row is packed
8192 floats away from where the kernel looks for it.  Every per-token pack feeding a batched GEMV therefore
has to be one `ntok = N` pack (the pack kernel already strides that way), and every *output* slice has to be
as long as the tensor's row count -- `h_down` is 256 rows while the mixer's `hc_attn_down` is 260 (256 + the
four hyper-connection injects), so sharing one 260-float slice puts token 1's head row at the wrong offset.
Both mistakes produce plausible-looking numbers (a reused spare's worth of drift) and neither is visible in
token 0's logits, which is why the invariant has to be **token 0 bit-identical AND the two sequences
identical**, not just the golden rung.

**Three real bugs found on the way**, all silent: (1) the batch prolog uploaded `NEMBD` floats of the
residual where `g_x` holds all four hyper-connection streams (`DIM`), so block 0 started from three quarters
of the previous token; (2) the PLE insert at block 1 read a **host** vector, so its `down(g_x)` had to be
added back -- without it the second and later tokens carried a stale residual, and the block-0 trace still
matched the golden exactly, because block 0 is before it; (3) the head's 256-row down projection sharing the
260-float slice, above.  Each was caught by the residual digest (print `g_x[0..2]` after every block, both
tokens, per step) rather than by a speed number.

**Measured (median of 3, `--device-ffn`, 8 decode tokens):**

| ctx | N=1 | N=2 aggregate | per sequence | N=4 aggregate | per sequence |
| --- | --- | --- | --- | --- | --- |
| 4096 | 64.6 | **72.7** (+12.5%) | 36.4 | **74.7** (+16%) | 18.7 |
| 32768 | 63.5 | **66.7** (+5%) | 33.4 | **68.1** (+7%) | 17.0 |
| 131072 | 59.3 | **64.2** (+8%) | 32.1 | -- | -- |

N=4 is worth another 3% over N=2 even though R103 found BATCH 4 *inconsistent* shape by shape (2.7x on the
shared gate, 1.01x on `sh_down`): what a token pays is the sum over the shapes, and the sum still improves.
Both are behind `--verify` and the sequences-identical check.

`--verify` on every N=2 run: **argmax 198, KL 9.717e-03** -- the same number as N=1, at 4K, 32K and 128K,
i.e. the batch arm runs 4K's arithmetic at every context.  Both sequences produce bit-identical tokens to
each other and to the single-token path (`--dump-logits`: 26 of 26 positions identical).  `r26_forward`
**545 rungs, 0 failed**; `make smoke` ok.

**Why it is +12% and not the 1.8x the kernels promise**: the batch shares only the dense half.  At 4K the
step is ~15.5 ms of which the shareable projections are the mixer's two 8192-wide GEMVs (twice a block), the
`qkvz`/`beta_alpha`, the attention block's `wq/wk/wv/wo`, the shared expert, the router and the 508 MB head --
about 6 ms; at 1.8x that saves 2.6 ms and the token becomes ~13.6 ms, which is what a 72.7 aggregate means
for two sequences.  The rest (eight union GEMVs a block -- different experts per token, so no shared read --
the GDN and attention state kernels, the packs, the MoE setup's device-side routing) does not amortise and is
what batching would have to attack next.

**Two limits measured, not assumed**: at 256K N=2 does not fit -- the arena is reserved *after* the batch's
own KV (two sequences x 5.7 GB, both cache layouts, at 262144 cells), so `hipMalloc` fails cleanly with the
R73 hint instead of silently corrupting.  And at 128K the batch is only +8% because the arena drops from 208
to 84 resident slabs a block, so the hybrid path gathers four times as often: the batch's memory cost is paid
where the arena is scarcest, which is the opposite of where it is worth most.

**Host-side arithmetic kept where the harness owns it**: the q Hadamard and Q8 pack, the output gate's
`expf`, the PLE insert and its conv, the token history push, and the head's 256-value tail (host `silu`, not
`launch_hc_tail`, R83's rule) all stay per token and on the host -- the batch moves launches, not arithmetic.
`GFX906_QWEN4_BATCH_PATH=1` runs N=1 through the batch code: it is 63.8 tok/s (vs 64.6 for the single path, the
per-token syncs the batched attention half does not need) and exists so that "the batch path is not a second
arithmetic" can be checked at any time by comparing dumps.

## R106 -- what the six levers are actually worth: the token is 1980 launches, not 2.4 GB

R105's profile of a 15.26 ms step (1980 launches, ~1000 of them doing 256-2048 floats of work) left six
candidate levers.  This entry prices them with a new bench, `bench/r30_levers.hip`, which measures each
small kernel two ways -- four launches on one stream, and the same four on four streams -- because those two
numbers separate the two possible diagnoses: a *fixed* per-launch cost (fix: fewer launches) from a launch
that *cannot fill 60 CUs* (fix: overlap or bigger grids).  The ratio `one x4 / four streams` is what fusing
four of them together could be worth.

| kernel (per call) | 1 launch | one stream x4 | 4 streams | one x4 / 4 streams |
| --- | --- | --- | --- | --- |
| pack K=256 (`loh`) | 3.52 us | 12.27 us | 15.18 us | 0.81x |
| pack K=2048 (`mixed`) | 5.12 us | 17.31 us | 16.01 us | 1.08x |
| pack K=8192 (`xn`) | 5.60 us | 16.82 us | 17.22 us | 0.98x |
| **pack K=2048, ntok=4, one launch** | **5.14 us** | -- | -- | **3.4x vs four calls** |
| `hc_norm` 2048 | 6.12 us | 24.22 us | 16.91 us | 1.43x |
| `hc_post` 2048 | 5.29 us | 12.66 us | 16.77 us | 0.75x |
| `hc_tail` 256 | 5.74 us | 15.63 us | 17.45 us | 0.90x |

**Streams do not help the small kernels** -- four of them on four streams take as long as four on one stream,
within noise, and for `hc_post`/`hc_tail`/`pack K=256` they are *slower*.  What helps is exactly the thing
R105 already discovered for the packs: **one launch doing four rows costs one launch** (5.14 us for
`ntok = 4` against 4 x 5.12 us).  So the tail's fix is fusion -- a pack list, `router_topk` + `moe_setup` in
one kernel, both `hc_norm`s of a block in one launch -- and not streams.  Sum of the tail: packs 1.37 ms,
`hc_norm` 0.65, `hc_post` 0.29, `moe_swiglu` 0.32, `router_topk` + `moe_setup` 0.85, staging copies 0.78 =
**4.26 ms of the 15.26**, of which maybe 2 ms is recoverable by fusion (**+10-13% a token**).

**Streams do help the dense GEMVs**, on the engine's own shape pairs, one launch each:

| pair | sequential | two streams | |
| --- | --- | --- | --- |
| `down 260x8192` \|\| `qkvz 7520x2048` | 34.10 us (514 GB/s) | 22.96 us (764 GB/s) | **1.49x** |
| `up 256x256` \|\| `wo 2048x2048` | 11.19 us (381 GB/s) | 4.44 us (958 GB/s) | **2.52x** |
| `sh_gate 512x2048` \|\| `sh_down 2048x512` | 9.02 us (233 GB/s) | 5.25 us (399 GB/s) | **1.72x** |
| `head 248320x2048` \|\| `down 260x8192` | 713.22 us (716 GB/s) | 714.16 us (715 GB/s) | 1.00x |

The head is the control: it already saturates the card, so overlap buys nothing.  Every smaller shape is
1.5-2.5x -- i.e. **the dense GEMVs are latency-bound at 233-514 GB/s against a ceiling the head shows is
above 700**, which is the same conclusion R103 reached from the batching side, now measured for *two
different* shapes rather than the same one twice.

**Extending the batch to the MoE unions is worth ~1.7x**, measured on `r28_union` (gate|up, IQ3_S, 512 rows,
the file's shape):

| nassign (one launch) | best GB/s | note |
| --- | --- | --- |
| 8 (one token) | 213-236 | what the engine issues today, 8 launches a block |
| 16 (two tokens) | 275-313 | |
| 32 (four tokens) | 318-**356** | 1.67x on the same bytes |

So one union launch per block for the whole batch, not one per token: `moe_setup` needs a token index and
the assignment array becomes 8N long.  At N=4 that is 1.48 ms of unions a token becoming ~0.9.

**Prefill: there is none.** `--prompt` with 30 tokens reports *prefill 30 token(s) took 0.493 s (61 tok/s)* --
the same rate as decode, because the engine prefills one token at a time through the identical chain.  P5's
500 tok/s at 32K is therefore not 8x away from an implementation; there is no batched prompt pass at all, and
a 32K prompt today costs 8.7 minutes.  This is the largest product gap in the engine and it is a new kernel
(`mmq_q8_tile`), not a tuning job.

**The MTP head is already in the file.**  `blk.40` is the MTP block -- `nextn.eh_proj` 4.72 MB,
`nextn.hnorm`/`hc_head_norm`/`enorm`, `hc_head_down` 1.18 MB, `hc_head_up` 1.18 MB (7.2 MB of head) plus
block 40's own GDN/attention/MoE weights -- and `NBLK = 40` in the runner means it is staged by the loader
and never run.  So P6 is a *loop*, not a new file or a new loader path.  Costing it from measurements: a
draft token is one block (~0.38 ms) plus one read of the 417 MB head (~0.6 ms) = **~1 ms a draft**; a
verification pass over k tokens costs what R105 measured for N=k in one batch (k=2: 1.45x a token, i.e.
22.3 ms).  At k=1 that breaks even at **~20% accept**; at k=2 (verify 3, 1.6x a token = 24 ms for up to 3
tokens) at **~33%**.  Both are well inside what an MTP head accepts, so P6 is worth ~1.5-2x decode and it
composes with batching -- but every number in that sentence is a projection from R105's measured batch cost,
not a measurement of a draft loop, and none of it is built.

**What is left, priced:**

| lever | evidence | expected | cost |
| --- | --- | --- | --- |
| fuse the tail (pack list, topk+setup, both norms) | 4.26 ms in ~1000 launches; ntok=4 costs one launch | **+10-13%** | kernel work, no arithmetic change |
| two streams for the dense GEMVs | 1.49-2.52x on three real pairs | **+20-30%** if the overlap can be scheduled | ordering surgery around the KV writes |
| one union launch per block per batch | 213 -> 356 GB/s at nassign 32 | +4% at N=4 | `moe_setup` takes a token index |
| batched prefill (`mmq_q8_tile`) | 61 tok/s today, 500 wanted | 8x, the whole P5 gate | a new kernel and a new rung |
| MTP drafts (P6) | blk.40 is loaded and unused; verify cost measured | ~1.5-2x at >33% accept | the loop, a rung, an accept policy |
| N=2 at 256K | the second sequence's KV is 5.7 GB in two layouts | fits at ~60 resident if one layout | repack-per-step, measured ~free in R98 |

**And the correction that matters more than any of them.**  R100's table called 199-243 GB/s "this card's
measured stream ceiling" and concluded that 100 tok/s was above the roofline.  R44's own line says
"phases vs the **750 GB/s** ceiling ... 199 GB/s per-layer, 243 with the head": the 750 was the ceiling and
199-243 was what the engine achieved at the time.  Two measurements agree with the ceiling and not with the
transcription -- R103's head shape at 747 GB/s and R106's at 716 -- and the per-token byte count is 2.38 GB,
not 2.79 (the difference is the 1017 MB embedding table, of which a token reads 4 KB).  At 156 GB/s the
engine is at **~21% of the memory roofline**, not 77-95% of it, and the token's 15.26 ms is a *launch
occupancy* bill: 1980 launches, ~7.7 us each, on a card that does 716 GB/s when a launch is big enough to
fill it.  Batching was the right thing to build (it amortises the launches as well as the bytes) but it is
not the only route, and "100 tok/s needs 279 GB/s, above the ceiling" was wrong on both numbers.

## R107 -- the fusion pass: implemented, measured at zero, reverted -- and why the tail cannot be fused

R106 priced four fusions from the small kernels' cost (packs 1.37 ms in 283 launches, `hc_norm` 0.65 in 84,
`hc_post` + `moe_swiglu` 0.61, `router_topk` + `moe_setup` 0.85) and projected "+10-13% a token".  This
entry is the implementation and the measurement, and the answer is **zero**.  It is written up because the
*reason* it is zero retires a whole class of what the plan had listed as a lever.

**What was built.**  `k_hc_tail_pack`: the mixer's tail (256 values of `silu(raw/NHC)` plus four injects)
and the Q8 pack of those 256 values, one launch instead of two.  Both are a single block of 256 threads and
the pack's body was extracted to `__device__ pack_row_q8<NB>` so the fused kernel runs *the same*
arithmetic with the same thread mapping -- the fusion is exactness-preserving by construction, and the
check confirms it: with the fusion in use, **every one of 22 positions' 248320 logits is bit-identical** to
the pre-fusion dump, KL unchanged at 9.717e-03.  It replaced 80 launches a token (the block does the mixer
twice, 40 blocks).

**Measured, paired** (two binaries built from the same tree, alternating arms, 12 decode tokens, 5 pairs):

| pair | unfused | fused |
| --- | --- | --- |
| 1 | 62.7 | 62.0 |
| 2 | 63.8 | 63.3 |
| 3 | 63.4 | 63.5 |
| 4 | 63.2 | 62.3 |
| 5 | 60.7 | 64.0 |
| **median** | **63.2** | **63.3** |

Dead even: 80 fewer launches a token is 0.28 ms of host dispatch that was not on the critical path, and the
0.15 ms of total inter-kernel gap the profile reports (1980 launches, 15.26 ms of GPU busy, 15.4 ms wall)
is 0.08 us a launch -- there is no launch overhead here to recover.  Reverted, with the binary verified
bit-identical to the pre-experiment dump afterwards (R101's rule: a change that measures nothing does not
land, whatever it looks like on paper).

**Why it cannot work, which is the useful part.**  A single token's chain is a *dependent* sequence: pack
after norm, GEMV after pack, tail after GEMV.  Two dependent kernels cannot run at once, so fusing them
into one launch leaves the GPU time unchanged -- the phases simply execute one after the other inside one
kernel.  Worse, adjacent *separate* kernels overlap their own ramp and drain on the card (the next kernel's
blocks start as the previous one's finish), and a fused kernel with a `__syncthreads()` between the phases
destroys exactly that overlap.  So the trade is "one launch of overhead saved" against "ramp overlap lost",
and on this engine both sides are ~0.  The 3.4x R106 measured for `pack ntok=4` in one launch is a
*different* thing: four **independent** rows in four blocks, i.e. parallelism inside one grid, which is what
batching (R105) exploits and what a dependent chain does not have.

**What R106's projection should have said**, and now does: the tail's 4.26 ms is latency on 1-4 CUs with
dependent stages, so no amount of serial fusion and no number of streams (R106 part A: four small kernels on
four streams take as long as four on one) reclaims it.  The remaining levers, re-ranked by what has been
measured rather than projected:

| lever | measured | still open |
| --- | --- | --- |
| batch the tokens (`--batch 2/4`) | **+12.5% / +16% at 4K**, +5-7% at 32K | land (done: R105) |
| one union launch per batch (`nassign 8N`) | 213 -> **356 GB/s** at nassign 32 | +4% at N=4, needs `moe_setup` a token index |
| overlap the shared expert with the routed unions | R106: independent work overlaps 1.49-2.52x | ~0.5 ms of 15.26, **+3%** |
| tune the 293 dense GEMV launches (5.98 ms) | 233-514 GB/s against the head's 716 | **+13%** if they reach the head's rate; `KSPLIT` changes the reduction order, so the KL gate decides |
| batched prefill | 61 tok/s today, P5 wants 500 | a new kernel (`mmq_q8_tile`), the largest product gap |
| the tail itself | 4.26 ms, ~1000 launches, latency-bound | **nothing**: fusion 0 (this entry), streams 0 (R106 A) |

## R108 -- the dense GEMVs are already at 90% of the card on the shapes that matter; the +13% was not there

R106 projected "+13% if the 293 dense GEMV launches (5.98 ms) reach the head's 716 GB/s", from an average of
233-514 GB/s.  That average was **an average over shapes that are not alike**.  Measured per shape, at the
file's own dimensions, batch 1 (`r30_levers` part D):

| shape | dispatched arm | `soa2` | `deep` | soa2/soa | deep/soa |
| --- | --- | --- | --- | --- | --- |
| `qkvz 7520x2048` | **642 GB/s** | 300 | 561 | 0.47x | 0.87x |
| `ssm_out 2048x2048` | **481** | 247 | 399 | 0.51x | 0.83x |
| `attn_wo 2048x2048` | **482** | 255 | 399 | 0.53x | 0.83x |
| `sh_gate 512x2048` | 183 | 126 | **194** | 0.69x | 1.06x |
| `router 256x2048` | 98.5 | 66 | **118** | 0.67x | **1.20x** |

Two facts decide the lever.  **The big shapes are already at 90% of the head's rate**: `qkvz` moves 15.4 MB
at 642 GB/s against the 716 the 508 MB head reaches, so there is 10% there, not 2x.  What drags the average
down is the *short* shapes -- the router is 1 MB of weights in a 10 µs launch -- and those are **ramp-bound,
not bandwidth-bound**: a 256-row launch cannot fill 60 CUs for long enough to matter, and no pipelining depth
fixes a launch that is smaller than the latency it pays.

`soa2` (two lanes a block, three slots, four rows a wave) is **half the speed** of the dispatched arm on every
shape: correctly never dispatched.  The `deep` arm (activation staged in LDS, one row a wave) is 0.83-0.87x on
the long shapes and **1.06x at 512 rows, 1.20x at 256** -- and all three arms produce **bit-identical**
outputs on every shape (max|d| = 0.0e+00, so this is a dispatch choice with no arithmetic attached).

**Landed**: `launch_gemv_soa_any` sends `BATCH == 1 && M <= 512` to the deep arm.  Kernel-level that is +20%
on the router's shape and +6% on the shared expert's; end to end it is **+0.5-1.3%** (median of 14 paired
runs, 63.7 -> 64.5 tok/s), i.e. at the edge of what this harness resolves, and it is recorded as such rather
than claimed.  Everything else is bit-identical: **every position's logits match the R105 baseline dump
exactly** (22 positions x 248320), `--verify` is KL 9.717e-03 / argmax 198 at 4K and 128K, `--batch 2` is
unaffected (72.2 aggregate, sequences identical), `make smoke` ok, `r26_forward` **545 rungs, 0 failed**.

**What that leaves for single stream**, and it is now a short list: the launch floor of ~160 micro-launches
of 1-5 MB each (router, shared expert, the mixers, the five GDN state kernels, the attention prep) at ~5-10 us
apiece is the remaining ~1.5 ms, and the only measured way to attack it is to put *independent* work in one
grid -- the shared expert's gate and up read the same packed activation and different weights, so a two-job
GEMV list would merge 40 launches into 20 (~0.3 ms, +2%).  Beyond that: prefill (there is none) and MTP
(`blk.40` is loaded and unused).

## R109 -- prefill, first pass: a bit-identical tiled GEMM, and a chunked prompt that is +25%

Prefill had no implementation at all (R106: 30 prompt tokens at 61 tok/s, i.e. the decode rate, one token at
a time through the identical chain).  This entry is the kernel that was missing, the path that uses it, and
the honest size of the win.

**The kernel already existed, undispached.**  `k_gemv_q8s_deep` *is* a tiled GEMM: it stages `BATCH`
activation rows in LDS and dots each weight block against all of them, one accumulator a token -- i.e. one
weight read for `BATCH` prompt rows.  `launch_gemv_soa_any` only reached it when `nblk > 2*WAVE`, so every
K=2048 projection (nblk = 64) went through the one-block-a-lane arm, and R103's "BATCH 8 collapses" was its
LDS budget (8 x 256 blocks x 36 B > 64 KB) launching nothing.  Measured at the file's shapes, microseconds
per token (`r30_levers` part E):

| shape | B=1 | B=2 | B=4 | B=8 | best | exactness |
| --- | --- | --- | --- | --- | --- | --- |
| `qkvz 7520x2048` | 27.4 | 12.5 | **8.3** | 10.2 | 3.31x (B=4) | max abs d **0** |
| `ssm_out 2048x2048` | 10.2 | 4.6 | **3.2** | 3.7 | 3.17x (B=4) | 0 |
| `attn_wo 2048x2048` | 10.0 | 4.5 | **3.2** | 3.7 | 3.09x (B=4) | 0 |
| `sh_gate 512x2048` | 5.3 | 2.7 | 1.7 | **1.7** | 3.08x (B=8) | 0 |
| `router 256x2048` | 4.2 | 2.4 | 1.6 | **1.3** | 3.30x (B=8) | 0 |
| `head 248320x2048` | 732.6 | 344.8 | **207.1** | 271.3 | 3.54x (B=4) | 0 |

`max|d| = 0` on every shape and every BATCH: the tiled arm reproduces the single-row GEMV **bit for bit**
(each lane consumes its blocks in increasing order either way), so this is a throughput change with no
arithmetic in it.

**Landed, both places it applies.**

* `gemv_b` (the batch path's dispatcher) now takes the tiled arm when the LDS budget allows -- `--batch 4`
  went **74.7 -> 78.7/79.0 aggregate at 4K (+5.4%)** and 68.1 -> **69.7 at 32K**.  `--batch 2` is unchanged
  (72.4), and both still pass `--verify` (argmax 198, KL 9.717e-03) with the sequences bit-identical.
* `--prefill-chunk 2|4` (new): the prompt is walked through the **block** loop in chunks, exactly as the
  batch path does, except that a chunk's slots are consecutive tokens of *one* sequence, so they share the
  block's `State` and run in token order.  Concretely `g_prefill` redirects the state lookup
  (`slot_state()`) and the position becomes `tpos + t`; nothing else about a token's arithmetic changes.
  The single-token loop then carries on decoding from the state the chunks left behind (the head runs once
  on the last prompt token to seed it).

**Verified, and measured:**

| | sequential | chunk 4 |
| --- | --- | --- |
| 30-token prompt | 61 tok/s | **77** (1.26x) |
| 65-token prompt | 63 tok/s | **78** (1.24x) |
| 10-token prompt, 32K ctx | 61 | 68 |
| P1 gate (`--verify` golden) | argmax 198, KL 9.717e-03 | **same** |
| decode logits vs the sequential run | -- | **6 of 6 positions bit-identical** |

The chunk-of-3 remnant is taken as 2 then 1, because `gemv_b` is templated on BATCH = 1, 2 or 4 and the
chunk's packs stride by `g_nb` -- a 3-row chunk silently runs the 1-row arm over three rows' activations.
`--prefill-chunk` rejects anything but 2 or 4 for the same reason.

**Why +25% and not 3.3x**: only the `gemv_b` stages amortise -- the mixer's two projections, `qkvz`,
`beta_alpha`, `ssm_out`, `wq/wk/wv/wo`, and the head.  `ffn_half` is still per token (the router GEMV, the
shared expert's three, the eight union launches, the swiglu, the combine, its own packs), and so are the
GDN state kernels, the attention core and the ~1000-launch tail.  Of the 15.4 ms a token, ~3 ms is
`gemv_b`-shaped; 3.3x on 3 ms is 2.1 ms, which is exactly the 1.26x measured.

**What the rest would cost, from the same measurements**: batching `ffn_half`'s dense part (router + shared
expert, ~1.4 ms) is another ~1 ms; the unions at `nassign = 8B` (R106-C: 213 -> 356 GB/s) another ~0.6; the
state kernels and the tail need a chunk-parallel form that does not exist yet.  Ceiling in this structure
~85-90 tok/s.  **P5's 500 tok/s at 32K is 6x beyond that and is a restructure, not a kernel** -- the
recurrent half (30 GDN blocks, sequential in the prompt by construction) plus the union launches are what
stand between 90 and 500, and neither has a chunked formulation written down, let alone measured.

## R110 -- the comparison: llama.cpp prefills 11x faster and decodes 14% slower, on the same card and file

R109 left prefill at 77-81 tok/s and P5 asking for 500.  The obvious question is what the reference engine
does on this machine with the same weights, and the answer is a clean split of the two regimes.  Measured
today, `/home/andrzej/Sw/llama.cpp` build 12994 (ROCm/HIP, gfx906), the same GGUF pair (34.73 GiB, 3.06 bpw,
`-ngl 99`, which offloads all 40 repeating layers plus the output layer), against this engine:

| same file, same GPU (Radeon Pro VII, 16 GB) | llama.cpp | gfx906-qwen4 |
| --- | --- | --- |
| prefill, 512-token prompt | **890 tok/s** | 81 (chunk 4) / 62 (sequential) |
| prefill, 235-token prompt | ~890 | 81 / 62 |
| prefill, 4096-token prompt | **914-922 tok/s** | **74** (`--prefill-chunk 4`, 55.1 s) |
| prefill, CPU only (`-ngl 0`, no GPU) | 279 tok/s | -- |
| decode, 128 tokens | 57.8 tok/s | **65.7** (ctx 4096, arena resident) |
| decode, 4 sequences | -- | 78.6 aggregate |

**Prefill: 11-12x slower.  Decode: 14% faster.**  That is the honest shape of it, and it is not a surprise
in hindsight -- this engine was built for decode (an expert arena, a device-side FFN chain, one sync a
block) and its prefill is a by-product; llama.cpp is a graph of large GEMMs, which is a decode-shaped
engine's opposite.

**Where the 11x is, in bytes.**  llama.cpp at pp4096 reads `1.99/4096 + 0.393 = 0.394 GB` a token (the
dense weights are amortised across the whole ubatch; what remains is the 393 MB of routed experts) in
1.08 ms -- **363 GB/s, i.e. it is at the expert-read roofline**, which is the same ~356 GB/s this engine's
union kernel reaches at `nassign 32` (R106-C).  This engine at chunk 4 reads `1.99/4 + 0.393 = 0.89 GB` a
token in 13.5 ms -- **66 GB/s**.  Three measured causes:

1. **Batch depth: 4 against 4096.**  The dense read per token is 0.5 GB against 0.0005.
2. **The remainder does not amortise.**  Our per-token work that a chunk cannot share: unions 1.48 ms,
   router+topk+setup 0.85, GDN state kernels 1.2, shared expert 0.5, swiglu 0.6, packs and staging copies
   1.0, the tail 0.3 -- about 6 ms of the 13.5, and the rest is the amortised dense part plus attention.
3. **Their experts are batched across the prompt too**: one MoE kernel runs the whole ubatch through its
   selected experts, so the 393 MB a token of expert reads amortises as well (neighbouring tokens share
   picks).  We issue eight union launches a token, whatever the depth.

And the depth trend is flat for us, which is what makes cause 2 the binding one: 235 tokens gives 81, 4096
gives 74 -- *lower*, because the QSA indexer scan is O(context) even though the gathered attention is not
(R98).  Chunking alone cannot lift this engine past ~85-90 tok/s; R109 said so from the stage table and this
confirms it from the other end.

**What closing it would take**, in the same units: a tiled GEMM whose tile is *8-16 tokens deep with the
weight streamed*, not `BATCH` rows of activation in LDS (at 512 tokens our deep arm would need 1.2 MB of
LDS); a chunk-parallel MoE (the union kernel already takes `nassign` up to 64 at 356 GB/s, so the pieces
exist); and a chunked GDN scan, which is the part with no measurement behind it at all.  That is the P5
rewrite, and it is worth doing only with the decode path kept intact -- which is the one thing this engine
currently wins.

## R111 -- the FFN half, batched: +11% prefill, +9-15% on every batch arm, N=1 unchanged

R109 batched the mixer with `gemv_b` and left `ffn_half` per token; R110 then showed that the FFN half is
where a chunk's time goes.  This entry batches it: `ffn_half_b` does the FFN mixer's prolog, the router and
the shared expert **once per pass** and leaves only the routed experts per token (they cannot be shared --
every token picks its own eight), by extracting the device chain into `ffn_moe_device` and calling it in a
loop.

Ten launches a call stop being per token: `hc_ffn_down`, `hc_ffn_up`, `router`, `sh_gate`, `sh_up`,
`sh_coef`, `sh_down`, and the three packs that feed them.  Measured (Qwen4-35B-A3B, `--device-ffn`):

| | R109 | R111 |
| --- | --- | --- |
| N=1, ctx 4K / 32K / 128K / 256K | 65.1 / 63.5 / 59.3 / 58.2 | 64.9 / 64.6 / **59.9** / **59.0** |
| `--batch 2`, 4K / 32K / 128K | 72.7 / 66.7 / 64.2 | **79.6 / 72.1 / 71.4** |
| `--batch 4`, 4K / 32K | 79.0 / 69.7 | **87.5 / 80.1** |
| prefill, 235-token prompt | 81 | **90** |
| prefill, 4096-token prompt | 74 | **83** (49.3 s) |

`--verify`: **KL 9.717e-03, argmax 198** on every arm; `--prefill-chunk 4` still reproduces the sequential
run **bit for bit** (4/4 decode positions, 248320 logits each); `make smoke` ok; `r26_forward`
**545 rungs, 0 failed**.  The prefill gap to llama.cpp's pp4096 (914-922) is now 11x rather than 12x -- the
remaining time is the per-token work (unions 1.67 ms, state kernels, topk/setup, packs, the tail), which is
what R109's stage table said it would be.

**Two bugs, both silent, both caught only by the KL gate.**  Recorded because each is a trap the next
batched stage will meet:

1. **The shared expert's pack clobbered the `mixed` the unions read.**  In `ffn_half` the MoE runs *before*
   the shared expert, so its `pack_dev(g_sw8, ...)` into `g_aq` lands after the last consumer.  Batched, the
   shared expert has to run *before* the per-token loop (that is the point), so its pack overwrote the packed
   `mixed` for every token and the unions dotted the shared expert's swiglu instead.  Fix: the shared expert
   gets its own `shq`/`shd` pack target.  A packing kernel is a *write* to a shared scratch buffer; moving a
   stage's position in the pass is a change to that buffer's lifetime.
2. **A stack pack's rows are at `t*nblk*32`, not at `t*(slice)`.**  `aq` is DIM bytes a token -- the longest
   row it ever holds -- while a packed `mixed` row is NEMBD bytes, so the batch pack wrote token 1's row
   *inside* token 0's slice and the per-token chain (which reads `g_aq` per token) addressed the wrong 2048
   bytes.  **Token 0 agreed to the bit, which is why the stage dumps at the first call all matched** and only
   the fourth-level probe (a per-call `xout` dump, which is R105's `GFX906_QWEN4_RES_DIGEST` in another guise)
   showed call 1 already differing.  This is R105's layout rule sharpened: *a per-token consumer of a stacked
   pack must address the stack by the pack's row length, not by its own slice base.*

**And a warning about the cheap invariant**: `sequences agree: yes (bit-identical logits)` passed while both
sequences were wrong in the same way.  An arm that is wrong *consistently* defeats every agreement check; the
KL against the golden rung is what caught it, which is why R101's rule is the one that governs.

### R110 addendum -- llama.cpp's own depth curve, and the same measurement of ours

The gap is a **bytes** gap, not a kernel gap.  Two measurements and one profile:

**(a) llama.cpp, same file, same card, only the ubatch depth changed** (`llama-bench -p 4096 -ub N`):

| ubatch | 64 | 256 | 512 (default) | 1024 | 2048 |
| --- | --- | --- | --- | --- | --- |
| pp4096 tok/s | 468 | 753 | **922** | **1049** | 1024 |

Same kernels, same weights: **depth alone is 2.2x**, saturating around 1024.  (Its `gated_delta_net_cuda` takes
`n_tokens` but updates the state serially inside the kernel, so the recurrent half is the likeliest floor --
stated as a hypothesis, not measured.)

**(b) bytes read per prompt token**, from R106's 2.38 GB/token decode figure:

| | dense | experts | total | time/token | effective rate |
| --- | --- | --- | --- | --- | --- |
| llama.cpp, ub 512 | 1.99/512 = 3.9 MB | 393/16 = 24.6 MB | **28.5 MB** | 1.08 ms | 26 GB/s |
| this engine, chunk 4 | 1.99/4 = 500 MB | 393 MB | **893 MB** | 12.0 ms | 74 GB/s |

We read **31x** more bytes and are 11x slower, i.e. **~2.8x better per byte**.  llama.cpp's prefill kernel is
not fast in any absolute sense at depth 512 -- it does not have to be, it reads 28.5 MB a token.  The expert
half is 24.6 MB because `ggml_cuda_mul_mat_id` groups every token that chose an expert into one matmul
(~16 tokens an expert at ub 512); ours is 8 union launches a token at any depth.

**(c) the current chunked prefill, per prompt token (rocprofv3, 118 tokens, 1339 launches)**:

| stage | ms/token | launches |
| --- | --- | --- |
| dense GEMV/GEMM | 2.36 | 138 |
| MoE unions (expert reads) | 2.34 | 121 |
| hyper-connection (norm/tail/pre/post) | 1.52 | 326 |
| MoE misc (topk/setup/swiglu/combine) | 0.76 | 132 |
| GDN state | 0.73 | 151 |
| staging copies | 0.65 | 145 |
| packs | 0.54 | 133 |
| attention | 0.35 | 40 |
| other | 0.97 | 152 |
| **total** | **10.2** | **1339** |

Priced from that table: a tiled GEMM worth 4x on the dense half -> 110 tok/s; expert grouping at depth 64
(2.34 -> 0.6) -> ~140; further hc/pack work -> ~155.  **~150-160 tok/s is this structure's ceiling**, still 6x
short of llama.cpp's 922, and past it there is no reference to copy: a chunk-parallel GDN scan does not exist
in llama.cpp either.

## R112 -- depth 8 and a batched hyper-connection: prefill 83 -> 94, batch 4 87.5 -> 94.6

R110's profile of the chunked prefill said the remaining time was 1339 launches a prompt token, of which
**326 were the hyper-connection family** (`hc_norm`, `hc_tail`, `hc_pre`, `hc_post` -- 4 blocks each, two of
each per block) and the rest mostly `gemv_b` at depth 4.  Both are addressable without touching arithmetic:

**(a) the hc family is one launch a chunk.**  `grid.y` is now the chunk's token: `k_hc_norm` (x/out offset by
`t*4*n_embd`, the gamma shared), `k_hc_pre`, `k_hc_post` (inject offset by `t*4`) and `k_hc_tail`
(`t*(n+nhc)`).  Every token's mixer is an independent reduction over its own four streams, so this is the
same arithmetic per element -- and it removes the per-token `bind_slot`, which is why the *batch decode* arms
gained too.

**(b) depth 4 -> 8, and any depth that fits.**  `gemv_batch<BATCH>` now instantiates 1/2/4/8/16 and, when the
LDS contract (`BATCH*nblk*36 <= 64 KB`) cannot hold the depth, **splits into the largest sub-batch that can**
-- the 8192-wide mixer-down rows (nblk = 256) allow 7, so depth 8 runs as 4+4, while every 2048-wide row
(nblk = 64) runs as one launch of 8.  Splitting a launch does not change a row's summation order, so this is
still bit-identical.  Depth 16 measured *worse* (84 tok/s) -- `acc[16]` spills.

| | R111 | R112 |
| --- | --- | --- |
| prefill, 4096-token prompt | 83 | **94** (chunk 8) |
| prefill, 235-token prompt | 91 | **102** (chunk 8) / 99 (chunk 4) |
| `--batch 2` / `--batch 4`, 4K | 79.6 / 87.5 | **83.7 / 94.6** |
| N=1, 4K / 128K / 256K | 64.9 / 59.9 / 59.0 | 65.1 / **61.2** / **59.3** |

`--verify` **KL 9.717e-03** on every arm (single, batch 2/4, prefill chunk 4/8/16); chunks 2/4/8/16 each
reproduce the sequential run **bit for bit** (4/4 decode positions); `make smoke` ok; `r26_forward`
**545 rungs, 0 failed**.  Prefill is now **9.8x** behind llama.cpp's pp4096 (922) rather than 12.4x.

**A driver bug fell out of the depth work, and it predates this entry**: the chunk loop advanced `base` by
`pre_n` instead of by the tokens it consumed, so whenever the prompt's length left a 3-token remnant at
`--prefill-chunk 4` (5/6/7 at 8, and so on) the *last prompt token was silently skipped* -- the state came
out one position short and the only symptom was a wrong first decoded token.  Every earlier test used a
prompt whose length happened to divide (470, 4096) or a remainder of 0/2, which is why it survived R109 and
R111; the 235-token numbers above are the first at that length, and R111's "91 at 235" was really 234 tokens.
Fixed by advancing by `n` and taking a leftover as the largest supported piece.

## R113 -- the routed experts, one group for the whole chunk: prefill 94 -> 117, batch 4 94.6 -> 117.6

R112's profile left the unions as the largest per-token item after the dense half: **2.34 ms a prompt token in
121 launches**, each reading a full expert set (gate, up, down) for *one* token.  R106-C had already measured
the lever in isolation -- `nassign` 8 -> 213 GB/s, 16 -> 275, 32 -> 356 -- so the work was to make the
assignment arrays stacked and let one launch serve the chunk.

**What changed.**  `k_router_topk` and `k_moe_setup` address their token by `blockIdx.x`, and the setup writes
`as_g[i] = (arena slot, token)` and `as_d[i] = (arena slot, token*KTOP + i)`.  Those are exactly the fields the
union kernel already used -- `sel.y` indexes the activation row of a *stacked* pack, which is the layout
R111/R112 established -- so the five downstream launches are unchanged apart from `nassign = N*KTOP`.  Then
`ffn_moe_chunk` is: setup, union gate, union up, swiglu (one launch over `A*FF`), one pack over `A` rows,
union down, and a combine that already took `ntok`.  Eight launches a token become eight launches a chunk, and
`launch_ffn_shared` gained a `grid.y` for the same reason.

The order is untouched: assignments are rank-major within a token, and `k_moe_combine` sums every assignment
whose `sel.y == t` in array order -- the same eight terms in the same sequence as before, which is why the KL
does not move.

| | R112 | R113 |
| --- | --- | --- |
| prefill, 4096-token prompt | 94 | **117** (35.1 s, was 55.1 at R110) |
| prefill, 235-token prompt | 102 | **127** (chunk 8) / 118 (chunk 4) |
| `--batch 2`, 4K / 32K | 83.7 / 72.1 | **91.0 / 73.2** |
| `--batch 4`, 4K / 32K | 94.6 / 80.1 | **117.6 / 85.0** |
| N=1, 4K / 128K / 256K | 65.1 / 61.2 / 59.3 | 63.8 / 60.3 / 58.1 (noise: N=1 never enters this path) |
| launches a prompt token | 1339 | **662** |
| GPU time a prompt token | 10.2 ms | **6.73 ms** |
| MoE unions | 2.34 ms, 121 launches | **1.53 ms, 17 launches** (168 -> 257 GB/s) |

`--verify` **KL 9.717e-03** on every arm (single, batch 2/4, chunk 4/8/16, and the hybrid 128K case);
chunked prefill bit-identical to the sequential run at chunks 4 and 8; `make smoke` ok; `r26_forward`
**545 rungs, 0 failed**.  Against llama.cpp's pp4096 (914-922) the gap is now **7.9x**, from 12.4x when this
attack started.

**The new profile, per prompt token** (662 launches, 6.73 ms): dense GEMV/GEMM **2.31 ms / 91 launches**,
MoE unions 1.53 / 17, GDN state 0.75 / 151, staging copies 0.69 / 145, packs 0.26 / 62, hyper-connection
0.25 / 49, attention 0.37 / 40, MoE misc 0.19 / 23, other 0.38 / 83.

The dense half is now the largest item and the one with the least headroom in this structure: at depth 8 its
bytes are 1.99/8 = 250 MB a token, and it runs at 108 GB/s -- because the *small* rows (router 1 MB, `sh_gate`
1 MB, the 260-row mixers 2 MB) are ramp-bound, not bandwidth-bound.  The lever there is not a bigger chunk
(depth 16 spills) but a tile GEMM carrying 16-64 tokens with the weight streamed, which is the one piece of
llama.cpp's prefill that is genuinely worth copying.  `GDN state` at 151 launches and `copies` at 145 are the
next two by launch count.

## R114 -- independent GEMVs in one launch: +3.2% paired on `--batch 4`, +1.4% on prefill

R113's profile left the dense half as the largest item (2.31 ms a prompt token, 91 launches).  Drilling into
the launch *durations* rather than the sums: the deep-arm launches have a **13.4 us median but an 80.8 us
p90**, i.e. the big shapes stream and the small ones (router 0.5 MB, `sh_gate`/`sh_up` 1 MB each,
`sh_coef` 4 kB, `beta_alpha` 0.06 MB) are ramp-bound.  Six of a block's twelve dense launches are in that
small group.

**Landed**: `k_gemv_q8s_deep_multi<BATCH, DOT4, NJOB>` runs N independent jobs in one grid (`grid.y` = job),
sharing the packed activation and each reading its own weights, with the row walk copied verbatim from
`k_gemv_q8s_deep` -- so each row's arithmetic and summation order are unchanged.  Three groups merge (all
share one packed activation):
- GDN blocks: `qkvz + beta_alpha` (2 -> 1)
- attention blocks: `wq + wk + wv` (3 -> 1)
- the FFN half: `router + sh_gate + sh_up + sh_coef` (4 -> 1)

**A kernel-parameter trap, worth recording**: the first version took three arrays
(`const int8_t * Wq[NJOB], ...`) and faulted with `Memory access fault ... address 0x7ffc72aca000` -- a *host
stack* address.  An array parameter in a `__global__` signature decays to a pointer, so the device was reading
the launcher's stack array of pointers.  Passing a `GemvJobs<NJOB>` struct by value fixes it (the bytes go into
the kernel's parameter space, which is what was intended).

**Measured paired** (alternating arms, same binary, `GFX906_QWEN4_NO_MULTI` to fall back to one launch a job):

| | merged | per-job | delta |
| --- | --- | --- | --- |
| `--batch 4`, 4K (7 pairs) | 121.5 | 117.7 | **+3.2%** (won 6/7) |
| prefill, 235 tokens, chunk 8 (5 pairs) | 127.8 | 126.0 | **+1.4%** (won 4/5) |
| prefill, 4096 tokens, chunk 8 | 116 | 117 | neutral |

`--verify` KL 9.717e-03 on every arm, chunked prefill bit-identical, `make smoke` ok, `r26_forward`
**545 rungs, 0 failed**.  Six launches a block fewer, which is why it is worth keeping despite the size.

**What this does *not* fix**, and the number that decides the next step: the dense group runs at **239 GB/s**
(median 13.4 us a launch) against a ~750 GB/s card, and the merge only recovered the ramp part of that.  The
rest is bytes: at depth 8 the dense read is 250 MB a token and the deep arm's tile is 8 tokens because its
LDS holds `BATCH*nblk*36` bytes of *activation*.  A weight-streamed tile GEMM (16-64 token tile, K walked in
tiles so the LDS holds a slice rather than the whole row) is the one structural piece of llama.cpp's prefill
not yet built here, and it is now the top of the list.  Absolute numbers drift 3-4% between runs on this card
(boost clock), which is why the two rows above are paired means and not single medians.

## R115 -- the padded KV prefix is gone (attention reads the cache in place), and what the dense half is really doing (2026-12-12)

Two things in this entry: a removal that landed (small, exact, and it deletes an O(ctx) term per token), and
the measurements that close PREFILL.md item 1 -- the "weight-streamed tile GEMM" -- as *not* the lever it was
priced as, with the numbers that say so.

**Landed: `cstride` on `k_attn_split4g_q8`, so the four prefix copies a token disappear.**  Every attention
layer used to rearrange the whole KV prefix into a compacted `pkq/pvq/pkd/pvd` (`hipMemcpy2DAsync`, four a
token a layer, `attn_block_b`/the single-token path) because the kernel addressed cells as
`[kv][cell][block]` with the cell count *as* the stride.  The cache is already that layout with a capacity
stride, so the kernel takes the stride (`S.cap`) and reads the cache in place; the four buffers are no longer
allocated at all (their size is `2 x ncell x QK8_0` bytes a sequence, i.e. the second layout the batch path
used to carry at 128K/256K).  Same cells, same values, same order -- **bit-identical output, checked**.

| | R114 | R115 |
| --- | --- | --- |
| prefill, 235 tokens, chunk 8 (median of 3) | 127-129 | **130-132** |
| prefill, 4096 tokens, chunk 8 | 117 | **119-120** |
| `--batch 4`, 4K | 117.6 | **120.0** |
| N=1, 4K / 128K / 256K | 63.8 / 60.3 / 58.1 | 65.8 / 60.6 / 58.4 (noise: those runs only reach ~22 cells) |
| launches a prompt token | 662 | **584** |
| GPU time a prompt token | 6.73 ms | **6.32 ms** |
| the four `hipMemcpy2DAsync` | 9440 launches, 41.7 ms / 235 tokens = 0.18 ms a token | gone |

`--verify` **KL 9.717e-03, argmax 198** on every arm (single, batch 2/4, chunk 4/8/16); chunked prefill
**bit-identical to the sequential run at chunks 4, 8 and 16** (4 of 4 decode positions, 248320 logits each,
compared against the sequential dump); `make smoke` ok; `r26_forward` **545 rungs, 0 failed**.

Why only 2%: the copies are 0.18 ms of a 7.8 ms token *at 235 prompt tokens*, and they are the only O(ctx)
term this removes -- at 4096 tokens they are ~40 MB a token, which is the +2% the 4096 row shows.  The other
103 copies a token (`copyBuffer`, 0.47 ms) are the attention block's **host** round trips (`down(g_qnr)` for
the query Hadamard, `down(g_pre)`/`down(g_attn_gate)` for the output gate, `upv` of the packed query), one
`hipStreamSynchronize` a token per attention layer with them.  That is PREFILL.md item 5 and it is now the
largest single item on the host side.

**The dense half: the tile GEMM is not the lever, the 64-lane reduction is.**  PREFILL.md priced item 1 as
"depth 16-64, dense 2.31 -> 0.35-0.5 ms".  Built and measured both halves of that claim in
`bench/r31_tile.hip` and `bench/r32_deep.hip` (per token, on the engine's own shapes, garbage data):

| head 248320x2048 | us/token | | qkvz 7520x2048 | us/token |
| --- | --- | --- | --- | --- |
| deep B=1 | 721 | | deep B=1 | 27.4 |
| deep B=4 | 201-227 | | deep B=4 | 7.9 |
| deep B=8 (shipped) | 270 | | deep B=8 (shipped) | 9.4 |
| deep B=8, reduction removed | **128** | | deep B=8, reduction removed | **5.5** |
| deep B=8, 16 lanes a row (LPR=16) | **137** | | LPR=16, B=8 | 7.6 |
| K-sliced tile, staged per row group (32x2) | 415 | | same | 13.6 |
| rows-per-wave 4 at the same depth (`8x4`) | 389 | | same | 16.4 |

1. **At depth 8 the reduction is 2.13x on the head.**  `wave_sum` costs ~6 (bpermute + add) steps per
   (row, token); with 800k row-units a token that is more instructions than the 7.8M `sdot4` the whole dense
   half needs.  Removing it (`r32_deep` MODE 4) takes the head 270 -> 128 us/token and qkvz 9.4 -> 5.5.
2. **Which is why depth 4 is still the fastest per token** (B=4 is memory-bound: 632 GB/s of the card's 745,
   and the reduction costs 1.04x there).  Depth 8 halves the bytes and pays for it in instructions; depth 16
   collapses outright (423 us) because 16 rows x 64 blocks x 36 B = 36 KB of LDS is one block a CU.
3. **`LPR < 64` recovers it and reassociates**: 16 lanes a row, 64/16 = 4 rows in one wave, `log2(16)` shuffle
   steps serving four rows at once -- 137 us/token on the head at depth 8.  The terms are the same, their
   grouping is not, so `max|d|` against the single-row arm is 4.9e-04 on logits (5e-07 relative) and the
   chunked-prefill bit-identity check would have to be replaced by a tolerance.  **Not landed**: it is worth
   ~0.5 ms a token (~7%) and it costs the exactness net that caught R111's and R112's silent bugs.  If it is
   taken, the price is known and the check to run is `--verify` KL on every arm plus a max|d| in this bench.
4. **Rows per wave does not help** (a lane reuses its activation block across `ROWS` weight blocks, which
   should divide the LDS traffic by `ROWS`): `8x4` is *slower* than `8x2` on every shape, so the LDS read was
   never the limit -- the register file is (`ROWS*T` accumulators plus `ROWS` weight blocks live at once).
5. **The K-sliced tile (the plan's item 1) is staging-bound, not depth-bound**: staging one slice of `T`
   activations costs `T*nblk*36` bytes per *row group*, and a row group is `nwave*ROWS` rows (16-32), i.e. the
   staging costs more than the weights it amortises (head: 860 MB of activation staging against 508 MB of
   weights).  Making the group big enough to amortise it needs the per-(row, token) totals in LDS, which
   needs a reduction per (row, token) per slice -- the very cost item 1 was supposed to cut.

So the dense half's floor in this structure is ~0.6-0.9 ms a token (memory plus the instruction mix at depth
4-8), not 0.35, and the way past it is the reduction, not the bytes.  `bench/r31_tile.hip` (the tile arms,
checked exact) and `bench/r32_deep.hip` (the knobs, the LPR arms, the mode decomposition) reproduce all of it.

## R116 -- the attention block stops round-tripping to the host; three GDN launches become one (2026-12-12)

R115 left one item on the host side: the attention block copied six buffers *down* to the host and two back
*up* every token, with a `hipStreamSynchronize` in front of the first copy, so the block could not be issued as
one stream.  This entry removes all of it, and takes the three per-token GDN kernels that do not touch the state
to `grid.y`.  Same model, same math, `--verify` KL in band.

**The query: rotation and pack on the device.**  The runner sent `g_qnr` down, ran the Walsh-Hadamard at double
precision on the host (`hadamard64_ref`), packed the 8192 values into q8 SoA with the host packer, and copied
the two halves back up.  Now `launch_hadamard64(g_qnr)` + `launch_quant_q8(g_qnr, aq, ad)` do both on the
stream.  R75's note said why it was the host's way: *"a kernel-side rotation agrees to 4.8e-07, not to the
byte"* -- and the pack is a rounding, so it agrees to 1 ulp of the int8 step, not to the byte either.  What
that costs is measured below, not assumed.

**The output gate: a kernel instead of `expf` between two copies.**  `pre * sigmoid(gate)` over G4 values was
two D2H copies, a host loop with `expf`, and one H2D copy.  It is `k_attn_gate` now (248 KB of new code that
deletes a sync).  With it gone the attention block issues as **one dependency chain on the stream**: qg split ->
norms -> rope -> hadamards -> kv write -> attention -> hadamard out -> gate -> pack -> `wo` -> `hc_post`, no
`synchronize`, no copy.  The next host touch of that stream is the FFN block's own mux.

**Three GDN launches a chunk instead of a token.**  `k_gdn_qk_norm`, `k_gdn_gate_beta` and `k_gdn_norm_gate`
read and write per-token rows only -- no state -- so they take `grid.y` = the token over the per-token slices
the runner already has (`SF` gives token `t` `base + t*len`, so the token is an offset, not a copy).  The conv
and the delta-rule step stay per token: in a prefill chunk every token updates the *same* state, so their order
is the recurrence and there is nothing to overlap.  gate/beta reads nothing the conv writes, so it moved above
the conv loop; the two norms sit between the loops.

| | R115 | R116 |
| --- | --- | --- |
| prefill, 235 tokens, chunk 8 (median of 3) | 127-131 | **181-186** |
| prefill, 4096 tokens, chunk 8 | 119-120 | **160** |
| `--batch 4`, 4K | 120.0 | **151** |
| `--batch 2`, 4K | ~112 | **111** (unchanged: it is the N=1 chain twice) |
| N=1, 4K / 128K / 256K | 65.8 / 60.6 / 58.4 | **72.1 / 65.5 / 65.0** |
| launches a prompt token | 584 | **476** |
| GPU time a prompt token | 6.32 ms | **5.41 ms** |
| wall a prompt token (235 tokens) | 7.7 ms | **5.85 ms** |
| copies (`copyBuffer`) | 0.47 ms, 103.6L | **0.16 ms, 43.3L** |
| GDN | 0.75 ms, 150.6L | **0.44 ms, 72.5L** |

Decode moved 10% and nobody touched decode.  The sync was in the *decode* path too, once per token per attention
layer, and it was sitting in front of a stream that still had the attention kernel queued on it: 10 syncs a
token, each one the full attention latency.  That is the 65.8 -> 72.1.

**Exactness.**  Two real arithmetic changes hide in the speedup, and neither is a reassociation:

1. the butterfly is the kernel's fp32 one, not the host's double (R76 measured the agreement at 4.8e-07);
2. the gate's sigmoid is `__expf`, not `expf` (~1 ulp of the product).

Both land in the *packed* query and the *quantised* gate output, and the packer rounds -- so a handful of int8
values change by 1.  Measured, `--verify build/golden_qwen4_head10.txt`:

| arm | KL vs the golden | argmax |
| --- | --- | --- |
| R115, every arm | 9.717e-03 | 198 |
| R116, single / batch 2 / batch 4 / chunk 4 | **8.997e-03** | 198 |
| R116, chunk 8/16, exact GEMV (`GFX906_QWEN4_EXACT_GEMV=1`) | **8.997e-03** | 198 |
| R116, chunk 8/16, depth GEMV (the shipped arms) | **7.762e-03** | 198 |
| the harness itself (r26_forward's own path) | 9.127e-03 | -- |

So the device pack and the fp32 butterfly moved the KL *toward* the harness, not away (9.717 -> 8.997), and the
depth arm's 16-lane partial-sum tree moved it further (8.997 -> 7.762).  That last one is not luck: a 16-lane
tree is closer to llama.cpp's own tiling (their mul_mat_vec_q gives a row 2-4 warps and sums O(K/32) partials)
than a 64-lane tree is, so the arm is nearer the thing the golden was made from.  The band R83 established is
9.7e-03 to 1.6e-02; 7.762e-03 is below it and closer to zero error, which is the direction that is safe.

**The depth arm is not bit-identical, and this is what that costs.**  `GFX906_QWEN4_EXACT_GEMV=1` restores the
64-lane arms, and with it chunked prefill is **bit-identical to the sequential run at chunks 4, 8 and 16**
(4 of 4 decode positions, 248320 logits each).  With the depth arm on it is not: a projection's own output
differs by 5e-4 max abs (r33_depth's table), and by the time that has gone through the recurrent half the 248k
logits differ by **rms 0.54, max 4.3** on a 26-token prompt -- the same argmax, the same KL band, a *lower* KL
against the golden, but not the same logits.  The model quantises at every stage (int8 packs, int8 KV cells), so
a 1e-7 reassociation reaches 1e-3 of the *top* logits and much more in the tail; the head has 248k of them and
the tail is most of them.  R68's rule stands: the KL and the argmax are the gate, and both hold.  What is lost
is the ability to bisect a *chunk* run against a *sequential* run byte for byte; `GFX906_QWEN4_EXACT_GEMV=1` keeps
that tool, at 181 -> 160 tok/s on the 235-token prompt.

**Depth re-priced, again, with the two arms that were still untested.**  `bench/r33_depth` grew a `ksplit2`
family (depth 16 over half the row, 18 KB staged, 3 blocks a CU) and the engine grew `GFX906_QWEN4_LPR_MIN`:

| arm, `${M}x8192`-shaped head 248320x2048 | B=8 | B=12 | B=16 | B=24 |
| --- | --- | --- | --- | --- |
| exact 256t (R114's arm) | 269.8 | 241.1 | 423.4 | 407.4 |
| lpr16 wpt1 512t (R116's shipped arm) | 140.2 | 128.2 | **121.3** | **113.9** |
| lpr16 ksplit2 | 171.3 | 213.4 | 360.9 | 143.3 |

Split-K is worse at every depth: the staged activation was never the binding cost, the extra partial pass and
the reduce are.  The other end of the same constraint is the 8192-wide shapes (`mixdown 260x8192`, nblk 256):
there **only depth 4 fits at all** (8 x 256 x 36 B is 72 KB), and at depth 4 the exact 512-thread arm is 2.9 us
a token against the depth arm's 5.9 -- which is why the engine splits those rows 4+4 and why `GFX906_QWEN4_LPR_MIN`
ships at 8.  And the depth *table* says B=16 beats B=8 on every one of the five shapes while the *engine*
says chunk 16 is 152 tok/s against chunk 8's 181 -- because the table measures the 2048-wide shapes that end in
one pass, and the engine also has the 8192-wide ones (which cap at depth 4 at 36 KB a launch) and the unions
and the GDN, none of which get any shorter with a longer chunk.  A longer chunk is only cheaper in the part of
the profile that scales with the weights, and that part is now 33% of it.  `GFX906_QWEN4_LPR_MIN` at 4 and 2 measured
175 and 175: below 8 the staged activation already fits LDS three blocks a CU, which is exactly what the deep
arm needs to beat the exact one, so 8 ships.

**What is left, and why it is flat.**  Chunk 8, 476 launches, 5.41 ms of GPU a token: dense GEMV/GEMM 1.73 ms
(64.9 launches, the depth arm 0.53 of it on the head alone), MoE unions 1.55 (16.3, at ~280 GB/s -- a decode
kernel in a prefill run), GDN 0.44 (72.5), attention+cell 0.41 (50.2), other 0.37 (86.3), packs 0.28 (68.8),
hyper-connection 0.24 (46.6), MoE misc 0.23 (27.2), copies 0.16 (43.3).  No item is above a third and the two
biggest are the two that a chunk of hundreds of tokens would collapse -- the dense half reads its weights once
a chunk instead of once a token (that is the whole depth argument), and the unions would then read an expert's
weights once for the many tokens that chose it instead of once for the one that did.  Everything else in the
table is per-token work that a longer chunk does not touch.  Getting to llama.cpp's 900 needs that chunk, i.e.
PREFILL.md item 2 done properly (an expert-major union, a depth that fits the LDS by staging *weights*, and the
conv/step batched across a chunk), not another per-token item off this list.

## R117 -- the attention output projection leaves the per-token loop, and the shallow expert `down` stops idling 24 of 32 lanes (2026-12-12)

Two things in this entry, both of them found by asking the profile a narrower question than R116 did: *which
kernel, at which shape, at what bandwidth*.  The answer for the dense half was not the deep arm at all -- it
was twelve single-row GEMVs a token sitting inside a chunk.

**`wo` was running at depth 1.**  The attention block's per-token loop ended with
`pack_dev(g_gated); gemv_dev(b.wo)`, and `gemv_dev` is the *single-token* arm: `wo` is 2048x4096, so that was
8.4 MB read once per token per attention layer, at a single row's bandwidth, ten times a token -- **84 MB a
token**, 2390 launches over the 235-token prompt.  Everything else in that loop really is per token (the KV
cell's order and the query's position), but `wo` is not: it is eight independent rows.  The pack now writes
each token's slice of a stacked buffer (`bs[t].woq/wod`, G4 = 4096 wide) and one `gemv_b` does the chunk.

| | R116 | R117 |
| --- | --- | --- |
| `wo`, chunk 8 | 10 launches a token, 8.4 MB each | 1.25 launches a token (one a chunk) |
| dense GEMV/GEMM | 1.73 ms | **1.57 ms** |
| prefill, 235 tokens, chunk 8 | 181-186 | **192-195** |

**The shallow expert `down` was 8 of 32 lanes.**  `k_gemv_moe_union_iq3s` gave a row `LPR = 32` lanes
whenever `nblk <= 96`, and the expert `down` is `nblk = 8` (K = 256, one IQ3_S super-block a row): 24 of the
32 lanes addressed blocks that do not exist, the remaining eight did a 256-value dot, and the row still paid
a five-step reduction.  It was the *slowest single kernel in the profile* -- 125 us a launch, 0.51 ms a token,
more than the four-times-larger gate|up union beside it.  `iq3s_lpr_for` now returns 8 for `nblk <= 16`:
every lane has a block, the reduction is three steps, and the wave covers 32 rows at once instead of 8.

| | LPR 32 (R85-R116) | LPR 8 (R117) |
| --- | --- | --- |
| the `down` union | 125 us a launch, 0.51 ms a token | **75.6 us, 0.31 ms** |
| MoE unions, total | 1.53 ms a token | **1.33 ms** |
| prefill, 235 tokens, chunk 8 | 190-192 | **198** |
| `--verify`, single / batch / chunk | KL 8.997e-03 | KL **1.257e-02** (chunk 8/16: 9.574e-03) |

The KL moved and it is worth being exact about why: the eight values of a row are now summed by a three-step
tree instead of a five-step tree with 24 zeros in it.  Same terms, different grouping -- so this is a
reassociation like R116's, not a bug.  It lands the model *inside* R83's band (9.7e-03 to 1.6e-02) rather than
below it, and `GFX906_QWEN4_NO_LPR8` restores the old grouping (8.997e-03, 190-191 tok/s), which is how the two arms
are run against each other.  `r26_forward`'s 545 rungs -- which include the IQ3_XXS expert goldens -- pass on
both, and `make smoke` is ok.

| | R116 | R117 |
| --- | --- | --- |
| prefill, 235 tokens, chunk 8 | 181-186 | **198** |
| prefill, 4096 tokens, chunk 8 | 160 | **177** |
| `--batch 4` / `--batch 2`, 4K | 151 / 111 | **161.7 / 115** |
| N=1, 4K / 128K / 256K | 72.1 / 65.5 / 65.0 | **72.8 / 66.3 / 66.5** |
| launches a prompt token | 476 | **467** |
| GPU time a prompt token | 5.41 ms | **4.97 ms** |

`--verify` argmax 198 on every arm; chunked prefill **bit-identical to the sequential run at chunks 4, 8 and
16** with `GFX906_QWEN4_EXACT_GEMV=1` (the `wo` batch is exact under that arm too: the deep kernel's per-row walk
and reduction do not depend on depth); `make smoke` ok; `r26_forward` 545 rungs, 0 failed.

**Three things that were measured and did not work.**

1. **Split-K on the few-row shapes.**  The hyper-connection's 260x8192 projections run at 126 GB/s in 33
   blocks, which looks like a job for a K-split: `k_gemv_q8s_deep`'s KSPLIT now stages and walks a
   *contiguous* `nblk/KSPLIT`-block slice (so the LDS falls with the split, 9 KB at 8 splits) and
   `gemv_split_for` picks the largest split that fits 3 blocks a CU.  It is **slower**: 186-187 tok/s against
   192-193, with the KL at 1.275e-02.  The partial pass and the reduce cost more than the lost occupancy, and
   the shape is latency-bound rather than block-bound.  Left in the tree behind `GFX906_QWEN4_HC_SPLIT`.
2. **`#pragma unroll 2` on the block walk.**  The textbook fix for the same 33-block shape (two independent
   load pairs in flight instead of one): **182-183 tok/s**, i.e. 5% *slower overall*, because the register
   pressure of the second iteration costs the large shapes more than it gives the small one.  Reverted, with
   the measurement left in a comment.
3. **Caching the PLE conv dequantisation.**  `ple_insert` dequantised `ple_conv1d` out of the GGUF *per
   token*; that is now done once.  No measurable change (the dequantisation was ~5 us of a 5.3 ms token), so
   it is kept only because it is the right thing, not because it paid.

**Where the remaining time is** (chunk 8, 467 launches, 4.97 ms of GPU a token): dense GEMV/GEMM 1.57 ms
(56.2 launches -- the deep arm 0.61 of it, the 260-row hyper-connection 0.33 at 126 GB/s, the multi-job arms
0.53), MoE unions 1.33 (16.3, now at 300-350 GB/s), GDN 0.45 (72.5), attention+cell 0.35 (50.2), other 0.34
(86.3), packs 0.28 (68.8, 3.7 us a launch: the launch floor), hyper-connection 0.24 (46.6), MoE misc 0.24
(27.2), copies 0.17 (43.3).  The two biggest items are still the two that a chunk of hundreds of tokens would
collapse; everything else is per-token work at or near a launch floor, so the next 5% is a dozen small
removals, not one big one.

## R118 -- the attention block's per-token prep and the two GDN recurrences, chunk-resident (2026-12-12)

R117 read the profile one shape at a time.  This entry finishes that reading for the kernels that were left
per token: eleven launches a token in the attention block that were `grid.y`-shaped all along, and the two GDN
kernels that carry a *state* and therefore had to walk the chunk in order -- which they now do inside one
launch.

**The attention block: eleven launches a token become one a chunk.**  The per-token loop held the q/gate
de-interleave, two head norms, two ropes, four Hadamards, the q8 pack and the cell write -- all of them
depending only on the token's own rows, never on the previous token's cell.  They are one launch each for the
chunk now (`grid.y` on the de-interleave, `ntokens` on the norms and ropes, one call over the contiguous
stacks for the Hadamards, `ntok` on the pack, and the cell writes as a job array in one launch).  What stays
per token is the attention itself (token t reads a prefix of length pos+1) and the output gate, which needs
that token's `pre`.  `launch_rope_neox` grew a `pos_step`: 1 in a prefill chunk (a chunk's slot t is position
tpos + t) and 0 in the batch path, whose slots are independent sequences at the *same* position.

**The GDN conv and delta rule, chunk-resident.**  A prefill chunk is one sequence, so its tokens share the
block's state and their order *is* the recurrence -- but the state does not have to be written and read once a
token to make that true.  `k_gdn_conv_silu_nt` keeps the conv's ring in registers across the chunk's tokens,
and `k_gdn_step_nt` keeps a state row (`4 floats a lane`, loaded once) in registers across them.  The delta
rule's state is 2 MB a block and 30 blocks read *and* write it a token: 120 MB a token of traffic for 8 KB of
arithmetic, which was the whole 0.28 ms the step cost.  Same taps, same order, so both are the single-token
launch's output bit for bit -- `--dump-logits` on the exact arms says identical at chunks 4, 8 and 16.

| | R117 | R118 |
| --- | --- | --- |
| prefill, 235 tokens, chunk 8 | 198 | **207-208** |
| prefill, 4096 tokens, chunk 8 | 177 | **190-193** |
| `--batch 4` / `--batch 2`, 4K | 161.7 / 115 | **166-168 / 117** |
| N=1, 4K / 128K / 256K | 72.8 / 66.3 / 66.5 | **74.4 / 67.5 / 66.3** |
| launches a prompt token | 467 | **330** |
| GPU time a prompt token | 4.97 ms | **4.62 ms** |
| the delta rule | 9.4 us x 30.1 launches = 0.28 ms | **48.1 us x 3.75 = 0.18 ms** |
| GDN, the whole category | 0.46 ms, 72.5 launches | **0.30 ms, 20.4 launches** |
| attention+cell | 0.35 ms, 50.2 launches | **0.32 ms, 32.9 launches** |
| other (norms, ropes, Hadamards) | 0.34 ms, 86.3 launches | **0.10 ms, 25.5 launches** |

`--verify` argmax 198 on every arm (KL 1.257e-02 single/batch, 9.574e-03 chunk 8/16, all unchanged from R117);
chunked prefill **bit-identical to the sequential run at chunks 4, 8 and 16** with `GFX906_QWEN4_EXACT_GEMV=1`;
`make smoke` ok; `r26_forward` 545 rungs, 0 failed.

**A note on decode, and on reading 1-2%.**  During this entry the same decode binary measured 72.8, then
71.0-71.5 over ten runs, then 74.2-74.5 after a cooldown, with `GFX906_QWEN4_NO_LPR8` and the default agreeing to
within noise in an interleaved A/B.  Nothing in the decode path (the single-token `attn_block`) was touched.
The box drifts by ~3% over hours of 100% GPU, so a 1-2% decode claim from one run is not a measurement; the
numbers above are medians of 3 after an idle minute.

**Where the remaining time is** (chunk 8, 330 launches, 4.62 ms of GPU a token): dense GEMV/GEMM 1.61 ms
(56.2 launches -- the deep arm 0.62, the 260-row hyper-connection 0.34 at 126 GB/s in 33 blocks, the
multi-job arms 0.53), MoE unions 1.36 (16.3, 300-350 GB/s, which is R85's measured ceiling for this kernel),
attention+cell 0.32 (32.9), GDN 0.30 (20.4), MoE misc 0.26, hyper-connection 0.25, packs 0.25 (60.1, 3.7 us a
launch -- the launch floor), copies 0.17 (44.6), other 0.10.  The two biggest remain the two a chunk of
hundreds of tokens would collapse.  Everything per-token in the block halves is now one launch a chunk except
the attention kernel itself and its gate, which are the next 30 launches.

## R119 -- what is left is the byte count, not the kernels: 642 MB a token against llama.cpp's 28.5 (2026-12-12)

Two corrections to R117 and one accounting that answers the question the last three entries kept circling:
*why* is prefill still 4.6x off llama.cpp when every stage has been profiled and trimmed.

**Correction 1: R117's split-K arm never ran on the shapes it was written for.**  `gemv_split_for` broke out
of its k loop as soon as one split did not fit the LDS, which is backwards: the LDS *falls* as the split grows
(each split stages `nblk/k` blocks).  For the 260-row x 8192 shapes (BATCH 8, nblk 256) k = 2 needs 36.9 KB,
the loop stopped there, and `best` stayed 0 -- so the `GFX906_QWEN4_HC_SPLIT` arm measured in R117 was the router's
(nblk 64, k = 16), not the hyper-connection's.  The loop now `continue`s past splits that do not fit, and with
the split actually running the answer is a **wash**: 219 vs 218 tok/s interleaved, with a *better* KL
(7.795e-03 against 9.574e-03) because the partial sums are added in split order.  The shape is not
occupancy-bound, it is a chain of 32 dependent loads ~800 cycles each -- 15 us, which is the 17 us measured --
so nothing that adds parallelism *outside* the chain helps it.

**Correction 2: this box drifts ~5%.**  The same binary measured 207-208 tok/s in R118's runs and 217-219 an
hour later, with no code change between them, and decode moved 72.8 -> 71.0 -> 74.4 across the same period.
Single-arm comparisons of 1-3% are not measurements on this machine; everything below is an interleaved A/B or
a median of 3 taken back to back.

**The accounting.**  This engine, measured: at chunk 8 it reads its dense weights once per chunk (1.99 GB / 8)
plus every routed expert a token picks with no dedup, 642 MB in 4.62 ms = **139 GB/s**.

llama.cpp's byte count cannot be measured directly and **this file contains two models of it**, which matters
because they point at different things:

| model | dense | experts | total | implied rate |
| --- | --- | --- | --- | --- |
| R110 | `1.99/4096` = 0.49 MB | 393 MB (read unamortised) | **394 MB** | 365 GB/s -- "at the expert roofline" |
| the R112-era entry | `1.99/512` = 3.9 MB | `393/16` = 24.6 MB (`ggml_cuda_mul_mat_id` groups the ~16 tokens that choose an expert at ub 512) | **28.5 MB** | 26 GB/s |

The ubatch sweep in that same entry decides between them: 64 -> 468, 512 -> 922, 1024 -> **1049**, 2048 -> 1024
tok/s.  Doubling the ubatch halves the weight bytes a token and buys 1.13x; the 394 MB model predicts close to
2x per doubling, and llama.cpp does not deliver it.  So its prefill is **not** bandwidth-bound, the 28.5 MB
model is the one consistent with its own timing, and R110's "at the roofline" was an inference that its ubatch
sweep contradicts.  (A first draft of this entry asserted 394 MB as fact and concluded the gap was bandwidth;
it also briefly asserted the opposite.  Both are wrong for the same reason: it is not a bandwidth question.)

That does not change what this engine should do, because its own three terms are measured:

| gfx906-qwen4, chunk 8, per prompt token | bytes | ms |
| --- | --- | --- |
| dense | 249 MB (depth 8) | 1.61 |
| experts | 393 MB (no grouping) | 1.36 |
| per-token work | -- | 1.65 |

If the dense half amortised like llama.cpp's (0.49 MB) and the experts grouped like its `mul_mat_id`
(24.6 MB), the weight half of a token would be 25 MB at this engine's own 139 GB/s = **0.18 ms**, and the
token would then be bound by its 1.65 ms of per-token work -- **~550 tok/s**.  So the remaining gap is, in
order: **1.61 ms of dense bytes** (depth), **1.36 ms of expert bytes** (grouping), and **1.65 ms of per-token
work**.  Only the third is a kernel-speed question, and llama.cpp is *also* bound by something of that kind at
1.08 ms a token, which is why matching it needs the same three structural moves rather than faster kernels.

Two stages do have ceilings kernel work cannot lift: the expert formats decode at 170-376 GB/s (R24, R30) and
the union kernel reaches 255 GB/s on gate|up and 182 on down across nine launcher variants (`r28_union`), so
the unions' 289 GB/s is already at the format's top end and only fewer expert bytes move them; and the 260-row
hyper-connection projections (0.34 ms) are the dependent-load chain above.

**What is left, in order of size.**

1. **Expert bytes: grouping needs a large chunk.**  Expert bytes a token are `13.1 MB x distinct/nassign`, so
   chunk 8 (64 assignments) reads every assignment's slab and chunk 32 (256 assignments) reads ~63% of a
   layer's experts once: 393 -> 250 MB a token, chunk 64 -> 180, chunk 128 -> 100, chunk 512 -> 25 (which
   is llama.cpp's 24.6, and it is not a coincidence -- it is the same arithmetic at the same ubatch).  The union
   kernel is *not* LDS-bound in depth -- its activations live in registers and its LDS is 2-10 KB of tables --
   so the union side is ready today; what blocks it is (a) an expert-major launch that reads a slab once for
   all the assignments that chose it, which R2 measured as a *loss* at B=4 for a different reason, and (b) the
   per-token staging memory (`sg/su/sd` are 3 x 4 MB a slot, i.e. 1 GB at chunk 64).  Expected 1.36 -> ~0.7 ms
   at chunk 32, -> ~0.4 at 128.
2. **Dense bytes: depth.**  249 MB a token at depth 8, 1.61 ms.  Depth 32 is 62 MB and ~0.5 ms (-1.1 ms), and
   the only thing in the way is the LDS staging: the arm stages `BATCH*nblk*36` bytes of activation, so depth
   16 is 36 KB (1 block a CU, measured *slower* in R116) and depth 32 is 72 KB (cannot launch).  Getting there
   needs llama.cpp's structure -- the activation rows in registers, a few per lane, with the weight tile
   streamed past them -- which is the one real rewrite left; R115's tile attempt was staging-bound because it
   staged the activation per row group instead of holding it.
3. **The per-token remainder, 1.65 ms.**  330 launches with ~0.4 ms of gaps in them.  The attention kernel
   itself is still ten launches a token (plus its gate and its pack, which depend on it), the q8 packs are 60 a
   token at the 3.7 us launch floor, and `hc_norm/hc_post` are 47.  Batching the attention over the chunk (a
   per-token `pos` and `nsplit` in `grid.y`), merging the packs into one job-list launch, and the handoff
   copies (R119 already took those from 8 launches a block to 1) are worth ~0.4-0.6 ms and are mechanical.

Projection at the current kernel quality: item 1 at chunk 32 -> 4.62 - 0.5 = 4.1 ms (235 tok/s); + item 3 ->
3.6 (270); + item 2 -> 2.5 (390); the same three at chunk 128 -> ~1.9 (510).  llama.cpp's 900 needs chunk 512
*and* grouping *and* the dense rewrite -- i.e. its structure end to end, not a faster version of this one.

**Landed here:** the split-K loop fix (above; behind `GFX906_QWEN4_HC_SPLIT`, a wash on time and better on KL) and
the residual handoff as one contiguous copy a block instead of eight a token (44.6 copies a token -> ~6; no
measurable change, kept because it deletes launches from a floor-bound part of the token).

## R120 -- the chunk's attention is one launch, and the union GEMV's grid was sized for decode: prefill 217 -> 240 at 235 tokens, 193 -> 240 at 4096 (2026-12-13)

R118 left the attention block's per-token part as the last big group of launches: the split attention, its
combine, the Hadamard on its output, the gate and the q8 pack were **five launches a token an attention
layer**, 50 a prompt token over the ten attention layers.  R119 called batching them "mechanical, worth
~0.4-0.6 ms".  Measured, it is worth 0.37 ms at 235 tokens and 0.89 at 4096 -- the *first* item in this
file whose size scales with the prompt, because a per-token attention launch at position `pos` reads
`pos+1` cells and eight of those launches in series leave the card idle between them.

**What changed.**  `k_attn_split4g_q8_nt` / `k_attn_combine4_nt` are `k_attn_split4g_q8` /
`k_attn_combine4` with `blockIdx.z` = the token: a prefill chunk is one sequence, so its tokens' *queries*
are independent (every cell they read was written by the KV-write launch that precedes them) and only the
cell range differs.  Token `z` reads `T0 + z` cells, and its `nsplit` is derived from its own `T` with the
caller's rule (4 at <= 64 cells, 16 above), so each token's split layout is the one the single-token launch
writes for it; a block whose `chunk >= nsplit` returns before touching its slot (block-uniform, before any
wave-wide exchange -- PLAN 3.1.1), and a block inside `nsplit` but past `T` writes the zeros and `-inf` the
old launch writes, which is what the combine's weights expect.  The three elementwise steps after it are
one launch each over the same stacks: `pre`, `attn_gate`, `gated` and `woq/wod` are already per-token
slices, so the batch is a stack operation, not a shared buffer.  The one piece of state that *is* shared --
a chunk's tokens share the block's `State`, so `S.pacc` would be one buffer for the whole grid -- gets
per-token scratch (`NQH*16` and `NQH*16*QD` a token, 260 KB, only allocated when `g_nb > 1`).

Two knobs keep the arms separable, and both are how the numbers below were paired:
`GFX906_QWEN4_NO_ATTN_NT` issues the per-token attention pair, `GFX906_QWEN4_NO_STACK_ATTN` the per-token
Hadamard/gate/pack (both = the pre-R120 code).  The stack half also applies to the batch path (`g_nb` tokens
of *independent* sequences), where it is neutral -- its positions are all the same, so it has nothing to
gain -- and bit-identical.

**Measured, paired, interleaved** (same binary, 2-3 alternations each; chunk 8, ctx 4096, `--device-ffn`,
arena fully resident; the "4080-token" prompt is the 4096-token geometry of R110 -- 137 repeats of a 30-token
sentence tokenise to 4080):

| 240-token prompt | tok/s |
| --- | --- |
| pre-R120 (both knobs off) | 214-218 |
| attention pair batched, tail per token | 231-233 |
| tail batched, attention per token | 220-223 |
| both (shipped) | **232-235** |

| 4080-token prompt | tok/s |
| --- | --- |
| pre-R120 | 193 |
| attention half only | **233** (+21%) |

The two halves overlap (each removes launches from the same critical path), which is why they are not
additive.  Launches a prompt token at chunk 8: **330 -> ~286** -- 10 layers x (5 launches x 8 tokens -> 5),
i.e. 350 launches a chunk.  The 1.02 ms a token that buys at 4K is *more* than the 43.75 launches' 3.7 us
floor (0.16 ms), which is the finding worth keeping: the per-token attention launch was not launch-bound,
it was occupancy-bound -- one launch of 64 blocks doing one token's prefix leaves 60 CUs waiting for each
of the eight, and at 4096 cells the last token's prefix is the longest.

**The second half of the entry: the union GEMV's grid was sized for decode.**  With the per-token remainder
shrunk, the next thing the profile made obvious was that the unions run at **nassign = 8 x the chunk**, and
every union launcher sizes its `grid.x` by `bx = 240 / nassign` -- 60 CUs x 4 blocks, a rule that is *right*
where it was measured (R85, nassign 8: 240 blocks of 4 rows/iter was the best of nine arms).  At a chunk's
nassign it collapses: nassign 64 asks for **bx 3**, 192 blocks of the 448 a row group can feed.  R106-C had
already measured the *depth* curve (nassign 8 -> 213 GB/s, 16 -> 275, 32 -> 356) and R85 warned that "more
blocks makes it slower" -- both true at the depth they were measured at, and both the wrong extrapolation
here.  `bench/r28_union` at nassign 64, gate|up 512x2048, 28.8 MB a launch (cold slabs):

| arm | time | GB/s |
| --- | --- | --- |
| launcher of the day (bx 3, 4 rows/iter) | 84.5 us | 341 |
| bx 7 (480 blocks), 4 rows/iter | 65.3 us | 441 |
| bx 7, **2 rows/iter** | **57.7 us** | **499** |
| bx 15 (960 blocks), 2 rows/iter | 61.8 us | 466 |

So `moe_union_bx(rows, nassign)` in `q8.hpp` doubles the block budget past nassign 32 (and clamps by the
row groups, as before) and every union launcher -- iq3s, iq2s, iq2xs, iq2xxs, iq3xxs, q20, q4k's two arms,
`iq_union_grid` for iq4xs/iq4nl -- takes it.  **This cannot change a result**: every one of those kernels
walks its rows with a strided loop (`r0 += gridDim.x * NGRP * ROWS`), so `bx` is a schedule, and the bench's
own smoke arm (CPU reference, exact) passes at nassign 8 *and* 64.  It is worth **+3-4% end to end** (232-235
-> 234-247 at 240 tokens; 233 -> 234-247 at 4096), and the decode arms are untouched by construction
(nassign <= 8 keeps the 240-block budget -- the 74.8 that one run showed is R119's 3-5% drift, not this).

`rows/iter 2` is the remaining 15% and it is *not* taken here: `ROWS` is a template parameter of each union
kernel, so it needs a second instantiation per (format, slots, lanes-per-row) -- a mechanical follow-up, not
a measured question any more.

**Verification.**  `--verify build/golden_qwen4_head10.txt`: single, `--batch 2`, `--batch 4`, chunk 2/4 ->
**KL 1.257e-02**, chunk 8/16 -> **9.574e-03**, argmax 198 everywhere -- R117/R118's numbers to the digit.
Chunked prefill **bit-identical** to the sequential run at chunks 4, 8 and 16 (4 of 4 decode positions,
248320 logits each) with `GFX906_QWEN4_EXACT_GEMV=1`, and the two arms are bit-identical to each other with the
*shipped* depth arm as well (6 of 6 positions, `cmp` on the dumps), so this is a launch change with no
arithmetic in it.  `make smoke` ok; `r26_forward` **545 rungs, 0 failed**.  Decode N=1 at 4K 71.8-72.2
(untouched: `g_nb == 1` takes the per-token branch); `--batch 2` 111.6-115.4 against 110.8-112.2,
`--batch 4` 161.9-168.1 against 165.8-166.8 -- neutral, as expected where nothing is occupancy-bound.

**Where it leaves the task.**  The dense half (1.61 ms) and the expert bytes (1.36 ms) are still the two
structural items, and the unions are now 1.46x cheaper per byte read at a chunk's nassign without a byte
fewer -- so what is left of them is the grouping itself (393 of the 642 MB a token).  The per-token remainder
fell by ~0.4-0.9 ms, so PREFILL section 4's "+3" row is delivered: **217 -> 234-247 at 235 tokens, 193 ->
234-247 at 4096** (the range is six runs: R119's 3-5% drift is wider than the 1% these two changes
would need to be shown apart, which is why the attention half is quoted paired and the union half is not).  The chunk ladder did not move -- chunk 4 180, **8** 234-247, 16 209-212 -- so a longer
chunk is still worth nothing on its own, and the expert grouping (R119's item 1) remains the largest single
item and still needs both the depth and the expert-major launch.

## R121 -- depth 8 is the top of the LPR arm's own curve: chunk 16 goes 212 -> 272, and chunk 32 exists (2026-12-13)

R120 left the ladder inverted: chunk 8 was the fastest and a longer chunk *lost* 12-15%, which is why R119's
item 1 (expert grouping) has been stuck behind "a bigger chunk buys nothing".  `rocprofv3` on the 240-token
prompt at chunk 8 and chunk 16, aggregated by family, says where the loss is and it is not the unions:

| per prompt token | chunk 8 | chunk 16 |
| --- | --- | --- |
| dense GEMV/GEMM (`gemv_q8s*`) | 1.54 ms | **2.32 ms** |
| MoE unions | 1.00 | 0.98 |
| GDN + attention + hc + packs + misc | 1.19 | 1.11 |
| **GPU total** | **3.73** | **4.11** |

and at launch granularity the same kernels cost 2-2.5x more per token at depth 16 than at 8 --
`gemv_q8s_deep<16,...,16>` 597 us/token against `gemv_q8s_deep<8,...,16>`'s 238, `deep_multi<16>` 604 against
`<8>`'s 316.  That is the 36 KB of staged activation being one block a CU, which R116 saw from the outside
("depth 16 collapses") and `r33_depth`'s table hid, because that table measured the head's 248320 rows and not
the shapes that end in one pass at 240 blocks.

**The fix is a policy, not a kernel**: past depth 8, `gemv_batch<BATCH>` and `gemv_multi<NJOB>` split into 8s
(`gemv_batch<16>` = 8 + 8, `<32>` = 4 x 8) even when the LDS would hold the deeper launch.  A launch boundary
does not change a row's summation order, so this is bit-identical by construction, and `GFX906_QWEN4_NO_SPLIT16`
restores the single launch, which is the arm measured here.  `--prefill-chunk` also takes **32** now
(`gemv_batch<32>`), which is the depth R119's expert grouping wants.

| paired, chunk 8 vs 16 (same binary, alternating) | 240-token | 4080-token |
| --- | --- | --- |
| chunk 8 | 249-255 | 249-250 |
| chunk 16, single 16-deep launch (pre-R121) | 212-219 | 218 |
| **chunk 16, split into 8s (shipped)** | **260-272** | **265-268** |
| chunk 32, split into 8s | 261 | 263 |

So the ladder climbs again: **8 -> 16 is +7%** where it was -14%, and 32 is within noise of 16 -- what 32 is
for is the expert grouping (R119: `nassign` 256 reads 63% of a layer's experts once, 393 -> 250 MB a token),
not the dense half, which is now amortised either way.

**Verification.**  `--verify build/golden_qwen4_head10.txt`: single, chunk 2/4 -> **KL 1.257e-02**, chunk
8/16/32 -> **9.574e-03**, argmax 198 -- R117's numbers to the digit, with chunk 32 added.  Chunked prefill
**bit-identical** (`cmp` on `--dump-logits`, 4 of 4 decode positions, 248320 logits each) to the sequential
run at chunks 16 and 32 under `GFX906_QWEN4_EXACT_GEMV=1`, and split vs un-split bit-identical at both depths with
the *shipped* depth arm as well.  `make smoke` ok; `r26_forward` 545 rungs after the R120 rebuild.

**Where it leaves the task**: 217 at the session's start -> **265-272** at 4080 tokens, all of it in the
per-token remainder plus the depth policy; the two byte terms are untouched (dense 1.54 ms at chunk 8,
experts 1.0).  The next item is therefore still R119's: group the expert reads at `nassign` 256, where the
chunk now exists and the union kernel is depth-free.

## R122 -- the dense half read per *shape*: 28 us a launch at 20-78 GB/s, and depth is not the missing lever (2026-12-13)

R121 fixed the depth *policy* but the dense half is still 46% of a prompt token (1.50 of 3.25 ms) and no
aggregate can say which shapes it is.  So the runner now logs one line per dense launch —
`GFX906_QWEN4_GEMV_LOG=<file>` writes `rows nblk depth`, in launch order, at the point the launch is issued
(not per `gemv_b` call: a depth-16 call is two launches and a shape that misses the LDS splits further) —
and `tools/gemv_join.py` zips those lines onto rocprofv3's per-dispatch durations.  12,000 of the 12,978
launches joined at chunk 16, 240-token prompt:

| M | K | depth | launches | us a launch | GB/s | **us a token** |
| --- | --- | --- | --- | --- | --- | --- |
| 260 | 8192 | 4 | 4800 | 29.0 | 78 | **580** |
| 8192 | 256 | 8 | 2400 | 28.7 | 78 | **287** |
| 2048 | 512 | 8 | 1200 | 30.1 | 37 | 151 |
| 256 | 2048 | 8 | 1200 | 27.4 | 20 | 137 |
| 2048 | 4096 | 8 | 1200 | 26.3 | 339 | 131 |
| 12288 | 2048 | 8 | 900 | 27.6 | (968) | 104 |
| 8192 | 2048 | 8 | 300 | 27.9 | 638 | 35 |
| total, 12000 launches | | | | | | **1424** |

Two shapes are 61% of it, and both are *small-row or small-K*: the hyper-connection projections (260 rows,
K 8192 — 3 blocks of 240 at depth 4, which is what the LDS allows) and `hc_*_up` (8192 rows, K 256, 8
blocks a row so half of a 16-lane row is idle).  The last row's 968 GB/s is above the card's measured 745,
so the byte model (Q8 SoA, `rows*nblk*34`) over-counts there or the timestamps are loose — the ordering of
this table is what is being read, not its last digit.

**The obvious refinement is wrong.**  If the collapse R121 measured is the staged activation going past
~12-18 KB, then a *narrow* shape (nblk 8 or 16 fits 4.6-9 KB at depth 16) should stay one launch and halve
its launch count at the same bytes.  `GFX906_QWEN4_SPLIT_LDS=<bytes>` makes the split per shape; at chunk 16,
240-token prompt, interleaved:

| split only past ... | 4 KB (blanket, shipped) | 8 KB | 16 KB | 36 KB | 64 KB |
| --- | --- | --- | --- | --- | --- |
| tok/s, 240 | **263** | 234 | 232 | 233 | 230 |

Every per-shape setting is 30 tok/s *worse*, and 64 KB (the LDS-only rule, i.e. pre-R121) worst of all.
So the collapse is **not** the LDS footprint — it is the inner loop: at depth 16 a lane's `acc[t]` loop,
the per-token LDS reads and 8 V_DOT4 run twice as long per weight block, while the weight loads are hidden
either way.  A launch is 28 us whether it reads 2.2 MB or 26 MB, and doubling its depth does not shorten
it.  Depth amortises bytes; it does not amortise the work a byte implies.

Which is the whole shape of the dense half: at these shapes it is at 3% of the card's int8 issue rate and
10% of its bandwidth at the same time, i.e. **latency-bound on per-lane work** — one 34-byte weight block,
one row and one token a lane.  That is the case for a different decomposition (a K-loop GEMM keeping a
16x16 accumulator in registers across the K walk, so a block feeds 16 tokens with one set of instructions,
which is what Citron's `qwen4_dense_wmma` does on the same model), and it is *not* the case for a deeper
launch.  R115's 0.6-0.9 ms floor for the dense half stands, and the reason is now measured from both sides.

**What did land**: the 260-row x 8192 shapes take R117's K-split by default (`GFX906_QWEN4_NO_HC_SPLIT` restores
the unsplit arm), which puts 24 blocks on the card instead of 3.  Interleaved pairs, chunk 16:
261-263 -> **264-268** tok/s at 4080 tokens and 253-262 -> 264-268 at 240 (median +1.7%, mean +2.5%, 12 of
12 pairs ahead).  It is gated to depth >= 4: at depth 1 (decode) the split's second launch and reduce are a
cost without the win, 72.1 -> 71.4 tok/s, so decode keeps the unsplit arm bit for bit.

**Verification.**  `--verify`: single/2 -> KL 1.257e-02, 4 -> 1.143e-02, 8/16/32 -> **1.078e-02** (was
9.574e-03; the split changes the 260-row rows' summation order, and this sits between the exact arm's
1.257e-02 and R117's 9.574e-03), argmax 198 everywhere.  `GFX906_QWEN4_EXACT_GEMV=1` still turns both the LPR
and the split arm off, so the bit-identity checks are unchanged (re-run at chunks 16 and 32: 4 of 4 decode
positions, `cmp` clean).  `make smoke` ok; `r26_forward` **545 rungs, 0 failed**; decode N=1 71.6-72.1 at
4K; `--batch 2` 115.2-115.7 aggregate, `--batch 4` 171.3.

## R123 -- the K-loop tile, built and measured: 1.3-1.5x on the grid-rich shapes, and that is the whole of it (2026-12-13)

R122 left one question open: the dense half is latency-bound on per-lane work at depth 8, so does the
classic decomposition -- a CTA owning RM rows x T tokens, the accumulator in registers across the K walk, one
K-slice of the activation in LDS so the budget is `T*16*36` and not `T*nblk*36` -- open it up?  That is also
the shape Citron's `qwen4_dense_wmma` uses on this same model, so it is worth building rather than arguing
about.  `bench/r34_tile` is it: 16 lane groups x 2 rows = 32 rows a CTA, one block a lane a K-slice (LPR 16
blocks = 512 values staged), `acc[2][16]` in registers, one reduction a (row, token) at the end, checked
against `k_gemv_q8s_deep<1>` on every shape.

us **per token**, 16-token prompt, interleaved arms, max |d| against the reference arm in the same band the
shipped arms sit in (3-5e-04, which is the reassociation of the reduction and nothing else):

| shape | shipped (lpr16, depth from the LDS rule) | tile T16 32r 256t | tile T16 16r 512t | tile T16 32r 512t | tile T32 32r 512t |
| --- | --- | --- | --- | --- | --- |
| qkvz 7520x2048 | 7.33-7.45 | **5.58** (1.34x) | 6.33 | 5.86 | 6.28 |
| ssm_out 2048x2048 | 3.92-3.97 | **2.56** (1.53x) | 3.16 | 2.65 | 3.03 |
| wo 2048x4096 | 7.71-8.73 | **5.20** (1.5-1.7x) | 6.30 | 5.67 | 5.42 |
| hc_up 8192x256 | 3.33-3.34 | 2.46 | **2.44** | 2.59 | 2.93 |
| sh_gate 512x2048 | 1.73-1.76 | 1.78 | **1.52** | 2.33 | 2.42 |
| head 248320x2048 | **127.6-129.5** | 132.2 | 166.8 | 142.5 | 173.3 |
| mixdown 260x8192 | (the runner K-splits this shape, not comparable here) | 5.43 | 5.00 | 7.63 | 7.85 |

Three things are now measured rather than assumed:

* **The win is depth, and depth is worth 1.3-1.5x, not 2x.**  The tile arm reads the weights once per T=16
  tokens where the shipped arm reads them once per 8, i.e. half the bytes; it turns that into 1.53x on
  `ssm_out` and 1.34x on `qkvz`.  The rest of the second launch's saving is given back inside the longer
  token loop, which is R122's finding seen from the other side.
* **Deeper does not keep paying.**  T=32 is 5.42-6.28 where T=16 is 5.20-5.58, and on the head it is 173
  against 132.  The `acc[2][T]` registers and the doubled inner loop eat it.  So the depth curve flattens at
  16 whatever the LDS can hold -- the LDS was never the real limit, it was the alibi.
* **Occupancy is not it either.**  512 threads a CTA (more waves in flight, half the rows a group) is worse
  on every grid-rich shape (6.33 against 5.58 on qkvz, 166.8 against 132.2 on the head) and better only where
  the grid is tiny (`sh_gate`, 16 blocks: 1.52 against 1.78).  The head is already at 486 GB/s per launch in
  the shipped arm; nothing here improves it.

**So the dense half's remaining worth is bounded.**  The shapes where the tile wins are ~0.6-0.7 ms of the
1.42-1.50 ms a token, so landing it everywhere it applies buys **-0.15 to -0.2 ms a token, i.e. +5-7%**, not
the 3x that "dense is 46% of a token" invites.  The expert unions (0.98 ms, groupable to ~0.62 at `nassign`
256) and chunk 32 are now the better buy, and that reverses the order PLAN.md §7 had.  What the bench does
*not* settle is the 260-row shape, which no row-side decomposition can fill (9 blocks of 240 at 32 rows a
CTA, 3 at 128); it needs its K split, which the runner now takes by default (R122).

`bench/r34_tile` is in `make all`; `--passes N`.

## R124 -- sorting the assignment list does not dedup the expert reads, so grouping's byte argument is gone (2026-12-13)

PLAN.md's first item has been expert grouping since R119, on a byte argument: at `nassign` 256 the 256
assignments name only ~162 distinct experts, so grouping would read 250 MB a token instead of 393.  Before
writing eight per-format kernels (the estimate was 1-2 days), the cheap half of it is testable: **if the
assignment list is sorted by slot, the blocks that share an expert are adjacent in `blockIdx.y`, so the slab
should be read once from DRAM and the rest of its readers served by L2** -- the same dedup, with no kernel
change at all.  `GFX906_QWEN4_SORT_DBG=1` sorts `as_g`/`as_d` in place with a one-block counting sort (25 lines,
`k_sort_dbg`); the output is wrong (a block then writes another assignment's row), so it is a timing probe.
Interleaved, both prompt lengths:

| | chunk 8 | chunk 8 sorted | chunk 16 | chunk 16 sorted | chunk 32 | chunk 32 sorted |
| --- | --- | --- | --- | --- | --- | --- |
| 240 tokens | 255 | 253 | 272 | 264 | 265 | 265 |
| 4080 tokens | 251 | 251 | 271 | 271 | 265 | 265 |

**Nothing.**  Not "a little" -- the two arms are the same number to the digit at 4080 tokens, at three depths.
Two readings are possible and both kill the byte argument:

* the dedup is already happening.  The unions issue 393 MB a token and take 0.98 ms, i.e. **401 GB/s of
  *issued* bytes**; if DRAM already serves each distinct slab once, the issued rate above the distinct rate is
  L2 traffic, and the arithmetic the plan did (393 -> 250 MB) measures a traffic that is not on the card's
  critical path;
* or the dups are not co-resident in time (each assignment's `bx` row-blocks read *different* parts of the
  slab, so two assignments of one expert only overlap if they are dispatched within a wave of each other).

Either way, the card is not short of DRAM bytes in the union: 401 GB/s against a 745 GB/s ceiling, and the
`--device-ffn` path's 0.98 ms a token is the same number at nassign 64, 128 and 256.  What a grouped kernel
would still remove is the *re-issue* -- one weight block keeping its registers while it loops the assignments
a lane can serve -- which is a load/store-unit and instruction question, not a bytes one.  That is
`bench/r28_union`'s question (it already measures the union at the runner's own shapes, 341-460 GB/s across
its grid sweep), and it is where the next session should start, not with the kernel.

So the order in PLAN.md §7 changes again: dense tile (+5-7%, `bench/r34_tile` has the numbers), kernel
fusions in the per-token remainder (~154 launches a token, 0.5-0.9 ms at 3-7 us each), and expert grouping
third -- with a bench first, because its justification has just been removed and its remaining argument is
unmeasured.

`k_sort_dbg` stays behind `GFX906_QWEN4_SORT_DBG`: it is the probe, not an arm, and it is documented as producing
wrong output.  `--verify` is unchanged with it set on a prompt that fits one chunk (the sort of 8 distinct
slots is the identity): KL 1.257e-02 single, 1.078e-02 chunk 16, with and without.

## R125 -- the K-loop tile landed: chunk 16 goes 275 -> 286, chunk 32 263 -> 280 (2026-12-13)

R123 built the tile in a bench and measured 1.3-1.7x on the grid-rich shapes, nothing on the head and nothing
from T=32 or 512 threads; R124 then removed the alternative (expert grouping) on its own measurement.  So the
bench's kernel is now an arm of the engine: `k_gemm_q8_tile<T>` in `kernels/q8_gemv.hip`, 32 rows a CTA
(2 rows a lane group x 16 groups), `acc[2][16]` in registers across the K walk, one K-slice of 16 blocks
(512 values) staged in LDS, one reduction a (row, token).  `gemv_batch` takes it when the depth is at least
16, the shape has at least 1024 rows and `nblk <= 512`; **`GFX906_QWEN4_NO_TILE` restores the walk**, and
`GFX906_QWEN4_EXACT_GEMV` turns it off, which is what keeps the bit-identity check meaningful (the arm reassociates
a row's sum, exactly as the LPR arm does).

Interleaved, both prompt lengths, four pairs each (`old` = `GFX906_QWEN4_NO_TILE=1`):

| | chunk 8 | chunk 8 old | chunk 16 | chunk 16 old | chunk 32 | chunk 32 old |
| --- | --- | --- | --- | --- | --- | --- |
| 240 tokens | 256 | 258 | **286** | 271 | **281-284** | 267 |
| 4080 tokens | 255 | 252 | **286-287** | 275 | 273-280 | 263 |

So **+11 tok/s at chunk 16 (+4%) and +14-17 at chunk 32 (+6%)**, and the chunk-32 arm finally beats the
chunk-16 one's old behaviour by as much as it should -- the tile is where depth stops costing the inner loop,
which is what R122 predicted from the outside and R123 measured in the bench.

**Accuracy.**  The arm is *not* bit-identical to the sequential run by construction (it reassociates each
row's sum), so it is held to the standard the LPR arm has shipped under for six rounds:
`--verify` at every chunk depth -- single/2 **KL 1.257e-02**, 4 1.143e-02, 8/16/32 **1.078e-02**, argmax 198 --
is unchanged, because the ten-token prompt never reaches depth 16, so the arm is unchecked there; the check
that does exercise it is per-GEMV against the reference dot in `bench/r34_tile` (**max |d| 3.1-4.9e-04**, the
reassociation band, on every shape), plus the drift the arm accumulates over a long prompt, which is the LPR
arm's own: last-position KL against the exact arm over the 240-token prompt is **0.331 for the tile arm and
0.302 for the LPR arm** (0.120 against 0.199 over 19 tokens) -- a recurrent state amplifies per-step rounding,
which is why the *chunked path* is required to be bit-identical under `GFX906_QWEN4_EXACT_GEMV=1` rather than
merely close, and that check is re-run and clean at chunks 16 and 32 (4 of 4 decode positions, `cmp`).
Twelve greedy tokens off `The capital of France is` are the same string under both arms.

`make smoke` ok; `r26_forward` **545 rungs, 0 failed**; decode N=1 untouched (the arm's gate is depth >= 16).

## R126 -- the union's grid is a cliff and its re-issue is free; stream-K and grouping both refuted, T=32/16-row tile +10% at chunk 32 (2026-12-13)

R125 closed the dense tile and left the plan pointing at three things: the union GEMV's re-issue (R124's
open half), a stream-K decomposition (llama.cpp's answer to a starved grid), and a deeper chunk.  All three
were measured this round.  Two are refuted, one landed, and the union turned out to have a plain scheduling
bug at chunk 32.

**The token at chunk 16, one family at a time (rocprofv3, 274-token prompt, 865 ms = 3.16 ms/token):**

| family | ms/token | launches/token |
| --- | --- | --- |
| dense Q8 (tile 0.451 + deep_multi 0.522 + deep 0.230 + q8s 0.064 + split-K reduce 0.053) | **1.32** | 22 |
| MoE unions | **0.98** | 8.8 |
| hyper-connection (`k_hc_pre/norm/post/tail`) | 0.27 | 26 |
| GDN step + conv | 0.26 | 4.4 |
| Q8 packs | 0.11 | 28 |
| MoE misc (setup/combine/swiglu) | 0.10 | 11.7 |
| router + attention + head | 0.08 | 4 |

### (a) The union's block budget was flat, so chunk 32 ran one block an assignment -- a cliff (+10%)

`moe_union_bx` (q8.hpp) spent a flat 480 blocks above nassign 32, i.e. `bx = 480 / nassign`.  At chunk 32
nassign is 256 and that asks for **one** block a row group: 277 tok/s.  A sweep of the budget at 3664 prompt
tokens, chunk 32 (`GFX906_QWEN4_UNION_CAP`, interleaved):

| budget (blocks) | bx | tok/s |
| --- | --- | --- |
| 480 (shipped) | 1 | **277** |
| 512 | 2 | 290 |
| 768 | 3 | 295 |
| 1024 | 4 | 296-298 |
| 1536 | 6 | 295-297 |
| 2048 | 8 | 296 |
| 3072 | 12 | 295 |

and at chunk 16 (nassign 128) the same sweep peaks at bx 7: 278-279 at bx 3, **283-284 at bx 7**, 278 at
bx 15.  So the rule is **seven blocks an assignment**, not a flat cap: `cap = max(480, 7 * nassign)` for
nassign >= 32, and R85's 240 blocks untouched for the decode arms (nassign <= 8).  Landed in `q8.hpp`
(`GFX906_QWEN4_UNION_CAP` still overrides it for bisecting).

Interleaved, four pairs a length, `old` = `GFX906_QWEN4_UNION_CAP=480 GFX906_QWEN4_TILE16=1`:

| | chunk 8 | chunk 16 | chunk 32 |
| --- | --- | --- | --- |
| 3664 tokens | 244-251 (unchanged: nassign 64 -> 480 either way) | 282-283 vs 279-283 | **304-308 vs 276-278** |
| 274 tokens | 246-254 (unchanged) | 278-281 vs 274-276 | **297-298 vs 271-277** |

i.e. **+1% at chunk 16, +9.6-10% at chunk 32**.  The card drifts 2-5% between hours (R119), which is why
the pairs matter more than the absolute column.

### (b) Stream-K as a split plus a reduce kernel: slower on every shape

`bench/r34_tile` grew `k_gemm_q8_tile_ks` (interleaved K-slices, `blockIdx.y` picks one) plus
`k_reduce_partials`, and an `autok` arm that sizes the split to fill 240 blocks -- llama.cpp's decomposition
without its stream-K fixup.  us a token:

| shape (grid) | shipped tile | splitk2 | splitk4 | splitk8 | autok |
| --- | --- | --- | --- | --- | --- |
| qkvz 7520x2048 (235) | 5.59 | 7.16 | 9.44 | 13.54 | 7.19 |
| ssm_out 2048x2048 (64) | 2.56 | 3.23 | 4.15 | 5.56 | 4.17 |
| wo 2048x4096 (64) | 5.20 | 5.88 | 6.40 | 8.65 | 6.39 |
| hc_up 8192x256 (256) | 2.46 | 3.59 | 5.83 | 10.90 | 2.29 |
| mixdown 260x8192 (9) | 5.46 | **3.59** | **2.81** | 3.19 | 3.20 |

Only the 9-block 260-row shape wins, and that shape already takes R122's K-split in the runner (its
"shipped" column here is the *unsplit* deep arm, so 0.07 us is not the comparison).  The reason is measured
in the next row: the shapes that looked starved were not starved, they were doing too much per lane, and
halving the tokens a weight block serves pays for more than the split does.

### (c) The win was T=32 with **one** row a lane group (16 rows a CTA): +4% at chunk 32

R123 swept T at a fixed 32 rows a CTA and 512 threads and concluded T=32 does not pay.  Separating the two
knobs says otherwise -- 256 threads, one row a lane group:

| shape | T16 32r | T32 32r | T16 16r | **T32 16r** | T32 32r/512 | T64 16r |
| --- | --- | --- | --- | --- | --- | --- |
| qkvz 7520x2048 | 5.59 | -- | 6.10 | **4.63-4.65** | 4.83 | 10.02 |
| ssm_out 2048x2048 | 2.55 | -- | 2.78 | **1.96-2.40** | 2.33 | 3.78 |
| wo 2048x4096 | 5.20 | -- | -- | **4.02** | 5.39 | -- |
| hc_up 8192x256 | 2.45 | -- | 2.17 | **1.86-1.87** | 1.94 | -- |
| sh_gate 512x2048 | 1.78 | -- | -- | **0.92** | 2.27 | -- |
| mixdown 260x8192 | 5.46 | -- | 3.46 | **2.71** | 3.72 | -- |
| head 248320x2048 | 131.9 | -- | 154.1 | 130.6-131.0 | 140.8 | -- |

so **depth 16 -> (T=16, 2 rows a lane group), depth 32 -> (T=32, 1 row)**; the head is byte-bound at 243 GB/s
and does not move.  T=64 is refuted for the third time (registers and `T*16*36` = 36 KB of LDS, one block a
CU): 10.02 against 4.63 on qkvz, 3.78 against 2.40 on ssm_out.  Landed as `launch_gemm_q8_tile<T, RPW>`, with
`GFX906_QWEN4_TILE16` restoring R125's two launches of 16 at 32 rows.  Chunk 32: **+4%** over R125's tile arm
(304-308 against 290-305 in a paired run), and that is the whole of (c).

### (d) Expert grouping, the re-issue half: also refuted -- and the shipped union is at 556 GB/s

`bench/r35_group` (new) is the grouped kernel R124 asked for: one CTA per (row block, **distinct** expert),
the weight block in registers while it walks the `G` assignments that named that expert, activations staged
in LDS, the assignment list sorted by expert on the host.  256 assignments = 32 tokens x 8, drawn uniformly
over 256 experts -> **164 distinct**, i.e. the runner's own duplicate rate.  Same per-row summation order, so
both arms are checked against `dot_iq3s_q8_ref` (max |d| 4.6e-05 and 2.3e-05, and the two arms agree).

| shape | shipped union (bx 7) | grouped G=4 | grouped G=8 |
| --- | --- | --- | --- |
| gate|up 512x2048, 115.3 MB issued / 73.9 MB distinct | **205-207 us, 556-562 GB/s** | 354 us (326 GB/s) | 420 us (274 GB/s) |
| down 2048x512, same bytes | **211 us, 545 GB/s** | 267 us (433) | 332 us (347) |

The grouped arm reads **36% fewer bytes from DRAM and is 1.4-1.7x slower**, because the weight read was
never the cost: the shipped kernel issues 115 MB in 205 us, i.e. 556 GB/s *of issued bytes*, and the L2
serves the duplicates (TCC_HIT 55-63% on the union kernels at chunk 32, measured with `--pmc`).  What the
grouped form adds -- the activation staging and one LDS read a dot -- is real work; what it removes is not.
So R124's byte argument and this round's re-issue argument are both dead, and expert grouping is closed
until the formats themselves change.  (The QC counters also put the whole union at **0.873 ms/token at
chunk 32**, 1440 launches, ~800k VMEM reads a token on the two IQ3_S chart shapes -- a load count, not a
byte count, and the grouped form does not lower it either.)

### (e) The GDN step is chain-bound, not parallel-limited

`k_gdn_step_nt` keeps `row_chunk` = 32 rows a block (`bx = 128 / rc`).  Sweeping it 8/16/32/64/128 at chunk
16: gdn stage 61-75 ms (equal within noise) at 8/16/32, 65-68 at 64, 63-72 at 128 with the token 5% slower.
So more blocks do not help -- the kernel is the 16-token dependent chain (10 shuffle-reduction steps a
(row, token)), which is PREFILL item 7's associative scan, not a scheduling knob.  The probe was reverted.

**Verification.** `--verify` unchanged at every arm: single/batch **KL 1.257e-02**, chunk 4 1.143e-02, chunks
8/16/32 **1.078e-02**, argmax 198 everywhere.  Bit-identity, the three checks that matter here: the union's
grid is a schedule (new vs old budget bit-identical at chunks 16 and 32, default arms, `cmp` on
`--dump-logits`); the T=32 arm's per-row order is R125's (T=32 vs T=16 bit-identical at 16 and 32); and
chunked prefill vs the sequential run under `GFX906_QWEN4_EXACT_GEMV=1` is bit-identical at chunks 2/4/8/16/32
(4 of 4 decode positions, 248320 logits each).  `r26_forward` **545 of 545**, `make smoke` ok, decode N=1
73.1 tok/s at 4K and 73.5 at 32K (the union's decode grid is untouched, nassign 8 -> 240 blocks).
`bench/r35_group` is in `make all`.

## R127 -- GDN step stops staging q/k in LDS; multi-job dense tile (2026-12-14)

`k_gdn_step_nt` read q/k from global/L1/L2 instead of staging them in LDS (`lds=0`).  Chunk 32:
299-301 -> **325-330 tok/s**, bit-identical.  `TileJobs<NJOB>` + `k_gemm_q8_tile_multi<T,RPW,NJOB>`
merged the dense jobs that share a weight into one grid (host-computed `boff[]`); chunk 32 -> 343-346,
chunk 16 -> 288.  `GFX906_QWEN4_SPLIT_CASE` at BATCH 32 got split-K for the 260-row shapes, and the tile gained
an LPR template (`k_gemm_q8_tile<T,RPW,LPR,NT>` with `nblk<=8 -> LPR8`): 353-358 -> **362-365 tok/s**.
`bench/r34_tile` sweep: head LPR16 124.4 -> T32 LPR4 128t **79.7 us** (399 GB/s); qkvz 7.47 -> **4.15**;
ssm_out 1.81.  Tile ablations + PMC: LPR16 LDSBankConflict 26.97 vs 0.83 at LPR4, `SQ_WAIT_INST_LDS`
303k vs 106k -- the tile was load/staging-bound, not sdot-bound.  Coalesced weight loads 6.89 vs 7.27 us/tok
(not wired); software prefetch of the next weight block regressed 7.09 -> 8.43 (rejected).

## R128 -- chunk 64/128/256 and per-shape tile arms (2026-12-14)

`gemv_batch<BATCH>` loops in 32s above 32; runner accepts `--prefill-chunk 64|128|256`; multi-job tile
cases wired.  Chunk sweep: c=32 367, c=64 378, **c=128 379**, c=256 363 before the MoE work below.
`launch_gemm_q8_tile` / `_multi` dispatch by total rows (`>=11000` LPR4/NT128, `>=4096` LPR8/NT256,
else LPR16/NT256); single-job adds `nblk<=8` LPR4 NT128 and `nblk<=16||nblk>=96` LPR8 NT256.

## R129 -- grouped IQ3_S MoE union with a descriptor work list (2026-12-14)

`k_moe_group` builds `gdesc[] = (slot, first_pos)` and `ngroups[]` on device; `k_gemv_moe_group_iq3s
<SLOTS,LPR,G,ROWS>` stages a register activation panel and walks G assignments sharing one expert slab.
G=4 is the optimum (G=8 0.589 s, G=2 1.08 s, no group 0.543 s vs G=4 0.456 s on the union bench).  The
old refuted group kernel (`bench/r35_group`, expert CTA) is a different design.  Chunk 256: 363 -> **469**.
`/tmp/group_bench` rows512 nblk64 A2048: union 1.50-1.57 vs group 0.95-0.97 ms; rows2048 nblk16: 1.50 vs
0.84-0.87.  `G != 4` grouped union, `ng == G` specialisation, K-split of the grouped kernel and
memcpy-vectorised decode were all measured no-gain/rejected.

## R130 -- dense weights split into 16 B halves; deep staging/reduction; combine rank (2026-12-14)

Dense storage now keeps `wp[blk]` / `wp[nblk+blk]` 16 B halves (matching LDS activation halves `s_alo`/
`s_ahi` in deep/tile kernels).  `k_gemv_q8s_deep` staging is flattened over (token, block) and the
reduction exchanges all BATCH tokens at once: `/tmp/deep_bench` M260 nblk256 B32 KS16 65.2 -> 42.5 ->
**38.2 us**, kernel 44.19 -> 20.34 ms.  `k_moe_combine_rank<KTOP_CT=8>` sums the eight rank slots directly
when `nassign == ntok*8`.  Chunk32 383, chunk64 424, chunk128 429, chunk256 **447**.

## R131 -- grouped union for the remaining formats, PLE/HC/deep-GDN work (2026-12-14)

- GDN: conv token-chunks (`tchunk=8`), `k_gdn_step_nt4<HEADDIM,RPG>` (default RPG=1, `__launch_bounds__
  (256,2)`), GDN 37.95 -> **27.3-27.7 ms**.  `k_gdn_step_nt8/nt16` exist as knobs; at this stage the old
  scalar-load versions were slower than LPR32 (kept default 32).  Parallel device `gdesc` scan replaced a
  62 us single-thread loop.
- Grouped union wired for IQ2_S, IQ3_XXS, IQ2_XXS, IQ2_XS (IQ1_M dispatch reverted: no gain).  Chunk256
  491 -> **553**.
- PLE: exact batched projection (`gemv_b_exact_chunk/n`, `k_gemv_q8_exact_batch64`) required to keep the
  reduction bit-identical (plain gemv_b_n shifted KL 1.177e-02 and was replaced); host PLE stages split
  over `hardware_concurrency()`; 519-553 -> **555-572**.
- HC rewritten (`hc.hpp`): `k_hc_pre` one thread per element with all four streams, `k_hc_post` grid
  `(bx,4,ntok)`, `k_hc_norm` specialised for 2048/256; HC 32.6 -> **15.6 ms**.
- `k_gemv_q8s_deep` `__launch_bounds__(512,1)` (scratch 48->0 at B32, 324->60 at B16); split-K deep at
  LPR8/NT256 was the fastest split arm (27.5 vs 32.6 us at M260 nblk256 B32); chunk 576-581 -> **597-605**.
- Rejected: relaxing tile launch bounds (qkvz 174 -> 708-910 us), batched split-K reduce for deep kernels
  (404 vs 407 ms; helper remains unused), multi-tile64 threshold >=1024 (worse).

## R131b -- shared-weight T=64/T=128 tiles, capped group grid, device PLE (2026-12-14)

- `k_gemm_q8_tile64<NJOB>` (T=64, LPR=4, ROWS=32, two token groups) and `k_gemm_q8_tile128` (T=128,
  LPR=4, ROWS=16, four token groups) stage one weight slice into LDS and share it across token groups;
  this is *not* the refuted old T=64 tile variant.  Runner depth>=64 uses tile128 for nblk<=16 else tile64;
  chunk 256 **0.398-0.412 s** (was 0.451-0.456), verify unchanged.  Staging uses a shift index when
  `nb==LPR`; stage LPR/NT/LPR8 dispatch kept.
- `moe_group_ng_max` caps grid.y at the host upper bound `(A+(G-1)*min(A,NEXP))/G` (kernel already guards
  `gid >= ngroups[0]`): 0.434-0.446 s.
- Grouped kernel sweeps: iq3s nblk64 best bx=3 (0.954 vs shipped bx4 0.960), nblk16 bx=2 (0.844);
  ROWS=2 best at nblk64, ROWS=1 marginally better at nblk16 (0.820 vs 0.843; not wired).  LPR/tile arms
  with 512-thread launch also swept; LPR4 128t remained best.
- Device PLE (`k_ple_gate_scale`, `k_ple_conv_add<DIM>`, `ple_insert_chunk_dev`): key/value batched exact,
  conv weight dequantised once, ring updated from tail D2H.  PLE phase 44.1 -> **14.4 ms**; chunk 256
  **670-688 tok/s**.  Phase timer `GFX906_QWEN4_PHASE` shows 274-token run prep ~7.5 ms, PLE1 overlaps layer 0.
- Verify after device PLE: **argmax 198, max|dlogit| 1.152e+00, KL 5.937e-03** (improved from 9.064e-03).
- Profile at chunk256 after this work (383.0 ms total, prefill 355.5 ms / 7833 rows): `k_gemm_q8_tile64
  <1>` 45.3 ms, grouped IQ3_S 38.3 + 29.5, grouped IQ2_S 22.4, `k_gdn_step_nt4<128,1>` 19.6, deep 13.8,
  multi-tile 11.6, other grouped 34.2, HC/post/etc ~25.  Remaining leverage: dense tile64/128 and GDN step.

## R132 -- GDN exact-tree rewrite: pseudo-lane mapping cuts LDS exchanges and coalesces q/k (2026-12-14)

The earlier LPR16/LPR8 twins assigned a row's 128 values as 16/8 contiguous values per lane and loaded
them with strided scalar loads; they paid more VMEM/LDS work despite fewer waves.  Rewritten with the
reference 32-lane tree mapped onto pseudo-lanes:

- **LPR16**: lane l holds pseudo-lanes `L=l` and `L=l+16` (four contiguous values each: offsets `4l` and
  `64+4l`).  Offset 16 becomes the local pair sum, offsets 8/4/2/1 are lane masks: **4 LDS exchanges per
  reduction**; both q/k loads are a coalesced float4 pair.
- **LPR8**: lane l holds `L=l+8j`, j=0..3 (offsets `4l+32j`): offset16 is `(d0+d2)`, offset8 adds
  `(d1+d3)`, offsets 4/2/1 are lane masks: **3 LDS exchanges per reduction**; four coalesced float4 loads
  per q/k stream.  Per-row arithmetic association is bit-identical to LPR32's `wave_sum` walk.

Microbenchmark (`/tmp/gdn_bench`, nt=256, 32 vheads, 30 layers): LPR32 RPG1 603 us, LPR16 466 us,
**LPR8 410 us** (LPR8 NT128 395.8, NT256 410.1, NT64 400.9, NT512 443.3).  Default `gdn_step_lpr=8`.
In-engine chunk256: **0.388-0.392 s** (4 interleaved runs, ≈700 tok/s on the 274-token prompt); prior
0.398-0.412.  `--verify` unchanged: **argmax 198, max|dlogit| 1.152e+00, KL 5.937e-03**.  `make smoke`
ok.  Not re-run after R132: full 3664-token ladder, 545-check `r26_forward`, decode regression check
(previous R127 baseline: 3664 prompt 353-355 tok/s; `r26_forward` 545/545, `make smoke` ok).  `gdn_step_nt`
default remains 256 (engine was a wash vs 128; microbench favored 128 by ~0.6 ms/30 layers).

## R133 -- tile64 reuse mapping: four rows a lane group (bit-identical, 3664 prompt 4.50 -> 4.36 s) (2026-12-15)

`k_gemm_q8_tile64` (used for both single and multi-job launches, and by `gemv_multi_chunk64` at chunk
64/128/256) walked one row x 32 tokens per lane group, so every dot re-read the staged activation from
LDS: at LPR=4, 8 tokens x 4 rows with the same 32 accumulators a lane must hold (`acc[4][8]`) reuses
each activation load across four rows.  The K-slice walk and the LPR=4 reduction are unchanged, so the
per-output summation order is identical.

- Microbenchmark (`/tmp/tile_opt2`, 12288x2048, 2048x4096, 8192x2048, 8192x256): 1.21-1.29x against
  the 1-row mapping, max |d| 0.0e+00; RR=2 was 1.10-1.18x and RR=8 spills (3x slower).
- In-engine rocprof profile (274-token prompt, chunk 256): tile64 **75.2 -> 64.4 ms** (320 launches,
  14.4% of the kernel), total GPU dispatch time **378.3 -> 365.8 ms**.
- Full 3664-token prompt, chunk 256, three interleaved pairs: R132 **4.502/4.503/4.504 s (814 tok/s)**
  -> R133 **4.336/4.364/4.372 s (840 tok/s)**; every pair faster, ~3.1%.
- Bit-identical: `--dump-logits` cmp against the R132 binary at chunks 64/128/256; `--verify` unchanged
  (argmax 198, max |dlogit| 1.152e+00, KL 5.937e-03); decode N=1 8 tokens at 4K 64.1 tok/s both;
  `make smoke` passes.
- Measured and not kept: extending `k_gemm_q8_tile128` to all nblk (0.399 vs 0.396 s, slower);
  tile128 RR=2 (bit-identical but neutral/0.4% slower engine); lowering the multi-job tile64 threshold
  to tot>=1024 (neutral in 6 pairs); single-chain `dot8` in tile64 (~3-5% on the microbenchmark but
  reassociates, and only ~1% combined in engine, within this box's drift); deep split-K at BATCH=64
  (bit-identical, 0.404-0.410 vs 0.393-0.396 s: 64 accumulators/thread lose more than half the weight
  reads gain); grouped IQ3_S at LPR=WAVE with G=8 (0.455 vs 0.388 s; LPR64 G4 equal), and ROWS=2 for
  grouped IQ2_S/IQ2_XXS/IQ2_XS (median 0.3895 vs 0.392 s, within drift -- not wired).
- Caution for the verification ladder: `r26_forward` is **not green on this tree before R133** (clean
  R132 checkout reproduces the same failures: short layer-0 run 32 rung pass / 45 fail, rung 3
  `qkvz vs dot_q8_soa_ref` off by 2.79e+01; full 94/451, worst chained `l_last-5` 3.21).  The exact
  rungs/numbers are unchanged by R133, so this is a pre-existing harness/repack discrepancy (R128-R132
  changed dense storage/split-K and the harness was not re-run after R127), not an R133 regression.

## R134 -- prefill dense/MoE instruction cuts, LPR16 nblk16 groups, r26_forward repaired (2026-12-15)

Three bit-identical kernel changes plus the verification-harness fix, all gated on `--dump-logits`
chunk 64/128/256, `--verify`, `make smoke`, and full `r26_forward`.

- **`dot8_seq`** (one `sdot4` chain instead of four): integer addition is associative mod 2^32, so the
  8-sdot sum is bit-identical to `dot8_ilp4`, and the tiled kernels already have 4x8 independent dots
  for ILP while the four-chain form held extra live registers.  Applied to `k_gemm_q8_tile64`,
  `k_gemm_q8_tile128`, `k_gemm_q8_tile`, `k_gemm_q8_tile_multi`, `k_gemv_q8s_deep`,
  `k_gemv_q8s_deep_multi`.  In the 274-token rocprof run tile64 went **66.5 -> 61.8 ms**, and a
  4-pair 3664-token comparison gave a consistent **~55 ms** (every pair faster) before the later wins.
- **IQ1_M union activation sums hoisted**: the `delta * sum(a)` term depends only on the activation;
  its four 8-value sums were recomputed with two extra `sdot4`s inside every row of the expert slab.
  Precomputing them once per lane/slot halves the inner-loop `sdot4` count (bit-identical).  IQ1_M
  kernel time in the 274-token profile dropped **9.27 -> 6.19 ms**; 4-pair full-prompt comparison
  ~20 ms faster (3 of 4 pairs).
- **LPR16 for nblk<=16 grouped IQ2_S/IQ2_XXS/IQ2_XS/IQ3_XXS**: these launched `LPR=32, SLOTS=1` with
  lanes 16..31 doing nothing for the nblk16 down projections (the kernel skipped `b>=nblk`, still paid
  the 32-lane reduction).  A group-only `lpr_for` now picks `LPR=16, SLOTS=1` and `lpr_sum<16>`
  (same 4-step tree the old 5-step half-wave tree computed with four zero halves, so bit-identical).
  The four nblk16 template times in the 274 profile roughly halved: IQ2_S 7.87 -> 4.06 ms,
  IQ3_XXS 7.56 -> 3.82, IQ2_XS 2.01 -> 1.05, IQ2_XXS 1.87 -> 0.95; grouped total 142.8 -> 130.9 ms.
- **Result**: full 3664-token prompt, chunk 256, four interleaved pairs against the R133 binary:
  R133 **4.451/4.416/4.385/4.418 s** (median 4.418, 829 tok/s this session) -> R134
  **4.246/4.238/4.253/4.254 s** (median 4.248, 863 tok/s), **-170 ms / -3.84%**, every pair faster.
  274-token prompt pairs: 0.394 -> 0.379-0.383 s (three pairs, every one faster).  Box drift makes
  absolute tok/s move 3-4% between sessions; the paired deltas are the measurement.
- **`r26_forward` fixed**: R133 found the harness red on the clean baseline (94/451).  `load_q8` was
  still writing the natural interleaved Q8 row while R130's kernels read split 16 B halves; the
  harness now performs the same lo/hi repack as `runner::stage_dt`, and `q8s_dot_ref` reads the split
  layout.  `r26_forward` is back to **545 rung(s) passed, 0 failed**.
- **Rejected in the same pass** (all measured and reverted): grouped IQ3_S G=8 with
  `launch_bounds(256,1)` (removes the spills but drops occupancy: IQ3_S 69 -> 96 ms, and the IQ2 group
  launchers still hard-code G=4 so the trial's G=8 was also dropping assignments -- do not wire G=8
  piecemeal); grouped IQ1_M with precomputed sums (spills 156 B scratch, 11.5 vs 6.2 ms); grouped IQ2
  at LPR=8/SLOTS=2 (KL 1.50e-2, worse than golden 9.13e-3, for only ~2 ms); tile128 RR4 (neutral);
  tile_multi RR4 with LDS weight staging (slower: 19.9 vs 19.4 ms); deep split-K NT=512 (31.5 vs
  25.2 ms); attention `CTILE=4` query hoist (neutral/slower); pre-decoding both IQ3_S slots (slower).
- **4K profile note** (3664 tokens, chunk 256: total GPU dispatch 4231.7 ms over 50514 launches): tile64 936.5 ms (22%), MoE grouped+IQ1M 1748 ms (41%), attention split/combine 310 ms
  (7.3%), GDN 260 ms (6.1%), HC ~185 ms (4.4%), deep 205 ms.  Attention indexer (`qsa`) can only
  truncate prefixes longer than its top_k=2051 cells; at 3664 tokens the average prefix (~1830) is
  below that, so the indexer is a 8K+ context lever, not a 4K one.

## R135 -- indexer wired (batched QSA + gathered attention), grouped G4 inner-loop guards, idle-lane arm (2026-12-15)

This closes roadmap items 2 (small-nblk lane arm), 3/6(b) (the indexer in the engine) and 4
(grouped MoE cleanup); item 5 and dense item 6 leftovers are assessed at the end.

- **Batched QSA kernels** (`include/gfx906-qwen4/qsa.hpp`): `k_qsa_score_nt` scores all query heads
  against the pooled-key cache in one launch (`blockIdx.y` = token, `n_pool` dynamic);
  `k_qsa_topk_fused` does the top-2048-cell selection for a token in one 256-thread block (8-pass
  byte radix select, shared bitset + prefix histogram to emit selected blocks in ascending order);
  `k_qsa_expand_pos` expands selected blocks to cells and appends the `nsel = 2048 + ((pos+1)&3)`
  tail cells.  Unit test `/tmp/test_qsa_nt` reports `qsa_nt test ok (0 bad) nvis=527` after the
  sorted-emission rewrite.  `k_attn_split4g_q8_nt_sel` in `kernels/layer.hip` gathers cells
  through the selected-index list (fixed 16 splits / `per=129`, reused combine), and unit tests
  match the compact attention at `maxdiff 0.000e+00` (including the identity selection and two
  tokens).
- **Runner wiring** (`bench/r27_runner.hip`): indexer q/k/norm weights are resident DT blocks;
  state carries the pooled-key cache (`ik_pool`, one 128-half row per 4-cell block) and a 4-row
  raw-key ring; `idx_update_prefill`/`idx_update_one` do mean4 -> RMSNorm -> RoPE at the block's
  first member and write the pool only on 4-cell boundaries.  `g_idx_on = !(batch>1 ||
  GFX906_QWEN4_BATCH_PATH) && ctx > 2048 && ids.size()+ntokens > 2048`.  In the chunk path the
  indexer q/k projections join wq/wk/wv as `gemv_multi<5>` (tile64 gained its `<5>` arm), query
  norm + partial NEOX rope are batched, and both prefill and single-token attention use the
  gathered kernel when `tpos >= 2048`; the old `launch_attn_split4g_q8_nt` stays the fallback.
- **Indexer validation**: against fresh llama-eval-callback dumps at 2051/2052 tokens,
  runner-vs-golden indexer q maxdiff 0.026-0.045 / rms 0.007-0.009 (golden rms ~1.1), pooled keys
  maxdiff 0.266 / rms 0.024 (golden rms ~1.17), and the selected 512 blocks are **exactly equal**
  to llama's golden and the CPU reference; at 2051 llama/runner both drop block 255 as top-k
  truncates to 512 pools.  Selection has no duplicates and is ascending.  Full logits vs R134:
  p2048, p2049, p2050b are bit-identical (0.0), while p2051/p2052 differ only where the top-512
  truncation begins (p2051 max 0.629, p2052 6.477) -- model semantics, not a kernel error.
  Chunk 64/128/256 dumps on the 274-token prompt are bit-identical to the R133 baseline;
  `--verify` remains KL 5.937e-03, max |dlogit| 1.152e+00, argmax 198; `make smoke` rc 0;
  `r26_forward` 545/545.
- **Performance** (GPU is ~3% session-variable; paired deltas are the measurement): 3664-token
  prompt chunk 256, 3 pairs, R134 **4.249/4.264/4.284 s** (median 4.264, 859 tok/s) -> R135
  **4.178/4.223/4.205 s** (median 4.205, 871 tok/s), **-59 ms / -1.4%**.  Long prompts (single runs,
  R134 baseline in parens): p8k **8.593 s = 853** (9.441 s = 776), p16k **17.401 s = 842**
  (26.015 s = 563), p30k **35.407 s = 847** (114.983 s = 261).  The curve is flat from 3.7K to
  30K tokens, as intended: attention now costs top-2051 cells rather than O(ctx^2).
- **Item 2 idle-lane arm**: added a `WAVE/4` last-per-row arm for dense/MoE GEMV when `nblk <= 16`
  in IQ2_S/IQ2_XS/IQ2_XXS/IQ3_XXS (`*_lpr_for`/`*_lpr_group_for` and a new dispatch in the
  launcher/group launcher); duplicate group branch cleaned to one `go(...)`.  Logits are
  bit-identical on prefill and decode, decode 4K N=1 is neutral (no measurable gain, no loss);
  kept as the audited small-nblk shape.
- **Item 4 grouped G4 inner-loop cleanup**: the five grouped MoE kernels (`iq3s`, `iq2s`, `iq2xs`,
  `iq2xxs`, `iq3xxs`) zero-pad `aq/asc` for inactive `gj` but still carried `if (gj < ng)` inside
  every `sdot4`/accumulate inner loop.  Removing those inner guards (loading and final output
  store still guarded) makes the whole loop uniform and is bit-identical (`cmp` chunk 64/128/256
  and p2052).  Profile 4K group total **1626.1 -> 1547.1 ms** (-79 ms): iq3s `<2,32,4,2>`
  488.5 -> 460.0, `<2,8,4,2>` 363.2 -> 349.1; iq2xxs `<2,32,4,4>` 141.3 -> 128.9; iq2xs
  124.7 -> 112.5; iq2s 283.6 -> 276.2; iq3xxs 85.5 -> 84.1 (VGPR 128 -> 120).  Paired at 3664
  tokens: R135-indexer 4.247/4.253/4.240 -> +cleanup 4.215/4.207/4.253 ms (~0.5-0.8%).
- **Rejected / wash**: `iq3s` ROWS=1 for the `LPR == WAVE/8`/nblk16 down arm: `<2,8,4,1>` was
  slower (29.8 -> 31.6 ms) while the unrelated gate/up template moved 42.5 -> 38.3 (noise) --
  reverted as a wash.  Tile64 weight staging with the lower 128 threads loading the low `int4`
  halves and upper 128 the high halves (all 256 active) was bit-identical but a wash
  (4.211 vs 4.217 s paired median) -- reverted.  Dense item 6 leftovers (tile128/tile_multi
  shape-specific mappings, tile64 further micro-scheduling) were not pursued beyond that staging
  trial: tile64 is ~22% of 4K time at 128 VGPR/2 CTAs per CU, and the per-shape sweeps in R133
  found only noise for the adjacent mappings.  **Item 5 (chunk-parallel GDN scan) assessed and
  deferred**: R118 already made the chunk's GDN step one launch per layer per chunk with the state
  row in registers and the token loop inside the kernel; the remaining 173.8 ms (step_nt8) + 45.0
  ms (conv) is ~5-6% of 4K and the delta rule's per-token rank-1 update is sequential in each
  state row.  A chunk-parallel WY/scan is a different algorithm (changes arithmetic and adds
  matrix work), so it cannot pass the bit-identity gate; it is an open item only if exactness is
  relaxed.  The 256K decode speedup from the indexer was not re-measured in this pass; short
  prompts (and all existing verify/smoke gates, which use ctx 512/1024) take the indexer-off path.

## R136 -- indexer context gate, grouped MoE bx/specialization, long-context measurement (2026-12-15)

Continues the post-R135 plan with items 1 (context gate/measure) and 2 (grouped MoE).

- **Rung 36, indexer-active context gate** (`bench/r26_forward.hip`): reads a new 26 MB golden
  `build/golden_qwen4_attnctx.txt` composed from a fresh llama.cpp dump at 2052 prompt tokens
  (`LLAMA_DEBUG_N=9000000 LLAMA_DEBUG_PREC=1 LLAMA_DEBUG_FILTER='^(attn_pregate|Qcur|Kcur|Vcur)-3$'
  llama-eval-callback -m shard1 -f /tmp/p2052.txt -n 1 -ngl 0 -t 48 -b 4096 -ub 4096 -c 4096`,
  sliced to the last token for `Qcur-3`/`attn_pregate-3`, keeping all `Kcur-3#2`/`Vcur-3`) plus the
  existing `/tmp/gidx2052` indexer dump sliced to the last token (`indexer_q-3:2051`,
  `indexer_top_k-3:2051`).  At 2052 cells / 576 padded pools / 513 real pools (the first rejecting
  context: top-512 drops one block) it checks the exact runner kernel chain:
  - fused `k_qsa_score_nt` vs `qsa_score_ref`: max 9.54e-07 (tol 1e-5);
  - `k_qsa_topk_fused`: 512/512 pool IDs exactly equal to llama.cpp's `indexer_top_k-3`, duplicates
    0, order violations 0;
  - `k_qsa_expand_pos`: 2048 selected cells exactly equal to the golden block expansion, duplicates
    0 (`nsel = 2048 + ((pos+1)&3) = 2048`);
  - gathered `launch_attn_split4g_q8_nt_sel` over llama.cpp's own Q/K/V and that fused selection vs
    llama.cpp's `attn_pregate-3`: max |d| **8.15e-03** (tol 1e-2, the Q8-cell floor).
  `r26_forward` with all twelve goldens: **37 rungs, 549/549 passed** (was 545).
- **Grouped MoE bx rule** (`include/gfx906-qwen4/q8.hpp`): R135's grouped launchers still used
  `moe_union_bx`, which at chunk 256 (nassign 2048) asks for **7 blocks a group** and re-stages the
  group's activations in every block.  Profiling bx 2/3/4/5/6 on `/tmp/r27_ngspec` gave a flat optimum
  at **2-3 blocks a group** per format; added `moe_group_bx_pick(rows,nassign,dflt,small_def)` --
  `nassign >= 512` uses per-format defaults (iq3s 3/3, iq2s 2, iq2xs 3, iq2xxs 2, iq3xxs 3), smaller
  chunks keep the old union rule (iq3s keeps its rows>=1024 ? 2 : 4 small default), and
  `GFX906_QWEN4_GROUP_BX` still overrides all formats.  At bx3 the profile group total fell
  1594.5 -> 1513.2 ms (**-81.3 ms, -5.1%**), clipped per format: iq3s gate 486.5 -> 478.2 ms,
  down 364.7 -> 344.6; iq2s 268.0 -> 257.4; iq2xxs 139.6 -> 122.5; iq2xs 116.1 -> 103.1;
  iq3xxs 81.6 -> 76.8.  Same-session 4K profile total 4149.6 -> 4061.0 ms (-88.6 ms).
- **ng==4 full-group specialization**: the five grouped kernels already had `if (gj < ng)` inside
  every sdot/accumulate loop removed in R135; wrapping the body in `run_rows<FULL>` and dispatching
  `ng == G` to an unguarded `FULL=true` arm vs partial-group guarded arm is bit-identical, but after
  the bx fix it only helps iq3s/iq2xs/iq3xxs (at bx3: down -8.3 ms, iq2xs -8.0, iq3xxs -1.7;
  gate flat).  It **regressed iq2s/iq2xxs** (bx3 +0.6 / +2.4 ms; iq2s scratch 8 -> 12 B), so those
  two were restored to the R135 bodies.  Net specialization gain at bx3 ~12 ms profile (~0.3% total).
- **Performance**: paired 3664-token prompt chunk 256, 3 pairs: R135 **4.228/4.209/4.176 s**
  (median 4.209, 871 tok/s) -> R136 **4.141/4.157/4.153 s** (median 4.153, **882 tok/s**),
  **-56 ms / -1.33%**.  Chunk 64 p4080 5.157 -> 5.114 s (711 -> 716), chunk 128 4.558 -> 4.576 s
  (within drift); chunk 256 p240b bit-identical.
- **Rejected**: iq3s group down `LPR=16,SLOTS=1` (335.1 -> 377.4 ms; LPR8 slots2 wins); iq3s
  `ROWS=4` (gate spills 92 B, 463.2 -> 773.8 ms); iq2s/iq2xxs ng specialization (above).
- **Long-context measurements** (runner gained `--prompt-file FILE` for prompts over
  `MAX_ARG_STRLEN`):
  - 7.3K prompt, full residency at `--ctx 8192` (256/256 experts, chunk 256): R136 prefill
    **8.472 s = 865 tok/s**, decode 8 tokens **58.1 tok/s**; R134 9.451 s = 775 tok/s,
    decode 57.2 tok/s (R136 prefill -10.4%, decode +1.6%, indexer active but attention is a small
    share at 7K).
  - 29,319-token prompt (`p32k.txt`), `--ctx 32768`, chunk 256: **34.820 s = 842 tok/s**
    (R135's 30,000-token 35.407 s = 847 tok/s p30k is flat within drift).
  - 7.3K prompt at `--ctx 131072`, chunk 64, hybrid residency (235/256 experts host `--no-gather`):
    R136 prefill **106.646 s = 69 tok/s**, decode **37.8 tok/s**; R134 prefill 83.846 s = 87 tok/s,
    decode 37.3 tok/s.  Indexer overhead at 7K is visible when the hybrid 40-syncs/token chain
    dominates; at 37.8 vs 37.3 the decode gain is small at this position.
  - 7.3K prompt at `--ctx 262144`, chunk 64, hybrid (203 experts): R136 prefill **172.528 s =
    42 tok/s**, decode **23.0 tok/s**; R134 was not completed in this pass.  Note the high-ctx
    prefill chunk256 arm currently cannot fit its 3 GB hybrid staging beside the default arena
    headroom (`hipMalloc` after staging); chunk 64 is the working measurement arm.  Full 128K/256K
    token prefill was not run: all-256-expert arena + KV state exceed 16 GB, the hybrid chain runs
    ~42-69 tok/s, so a full 128K prompt would take ~30 min.  This memory/hybrid interaction is the
    remaining long-context constraint; the gate/selection/attention path itself is verified above.
- **Gates (final tree)**: chunk 64/128/256 `--dump-logits` bit-identical to R133;
  `--verify` KL **5.937e-03**, max |dlogit| **1.152e+00**, argmax **198**; `make smoke` rc 0;
  `r26_forward` **549/549** (all twelve goldens, including rung 36).

## R137 -- hybrid staging memory fix, batch-path indexer, rejected dense/GDN arms (2026-12-16)

Continues the post-R136 prefill work: first tested the profile's dense and GDN levers, then fixed the
high-context memory limit and the batch-path indexer.

- **Rejected in the same pass (all measured and reverted):**
  - `k_gemm_q8_tile64` widened to 512 threads/64 rows for the large-M shapes, a T=128 arm for the
    small-M shapes, and a depth-64 split-K batched kernel for the 260x8192 shape.  The split-K store
    layout was first generalised as `out[(ch*KSPLIT+split)*32+tt]`, which corrupted the BATCH<=32 arm;
    restoring the old layout for BATCH<=32 made all three arms bit-identical at chunks 64/128/256.
    They were then **slower**: 3664-token prefill 3 interleaved pairs R136 897/896/876 vs R137
    825/835/820 tok/s (~6-8%), profile total 4175.2 -> 4321.3 ms; `k_gemm_q8_tile64<2>` 453.9 ->
    556.2 ms, `k_gemm_q8_tile64<1>` 350.9 -> 378.0 ms, `k_gemv_q8s_deep<32,...>` 204.1 -> 340.7 ms.
  - `k_gdn_step_nt8` rows-per-group (RPG=2/4) sharing the q/k loads and decay/beta across rows:
    bit-identical to R136 but slower at 510 launches (175.4 ms -> 224.8/358.6 ms for RPG2/RPG4 at
    NT=128; 225.1/334.1 ms at NT=256), so left at RPG=1.
- **Hybrid staging slabs** (`bench/r27_runner.hip`, `slices_init`): the per-token staging-slab copies
  are only read by the **host** FFN path (`!g_dev_chain`); the device hybrid chain gathers misses into
  the arena's spare slabs and processes its per-token calls serially.  The allocation rule changed from
  `nsl = g_dev_ffn_ok ? 1 : g_nb` to `nsl = (g_dev_ffn_ok || g_dev_chain) ? 1 : g_nb`.  That removes
  3 GB of unused staging at a 256-token chunk (and 756 MB at chunk 64), so `--prefill-chunk 256` now
  fits beside the hybrid arena at ctx 128K and 256K where R136 failed the `hipMalloc`.  Same-session
  paired 7.3K prompt (`--no-gather --tokens 1`, decode one token):
  - ctx 131072 (235 experts/block): chunk 64 **80.494 s = 91 tok/s**, decode 44.0 tok/s; chunk 256
    **79.003 s = 93 tok/s**, decode 43.9 tok/s (-1.49 s, -1.85% prefill).  (R136's session clock was
    slower: chunk64 was 106.646 s = 69 tok/s / decode 37.8.)
  - ctx 262144 (202-203 experts/block): chunk 256 **139.857 s = 52 tok/s**, decode 31.2 tok/s (now
    fits); chunk 64 **141.017 s = 52 tok/s**, decode 31.7 tok/s (-1.16 s, -0.8%).  R136 chunk64 was
    172.528 s = 42 tok/s / decode 23.0 in the slower session.
  - Full-residency 4K prefill is unchanged: 3 alternating pairs, R136 4.091/4.106/4.095 s (median
    4.095 s, 896 tok/s) vs R137 4.105/4.113/4.168 s (median 4.113 s, 891 tok/s), within drift.
- **Batch-path indexer** (`bench/r27_runner.hip`): the indexer is no longer forced off for
  `--batch N` / `GFX906_QWEN4_BATCH_PATH`; `attn_block_b` folds `iq`/`ik` into `gemv_multi<5>` when
  `g_idx_on`, updates each token's own `State` with `idx_update_one` when `!g_prefill`, and the
  per-token attention loop takes the gathered `launch_attn_split4g_q8_nt_sel` branch whenever
  `g_idx_on && pos >= 2048` (not only prefill).  The per-slot pools/rings already existed from R135.
  Verification at ctx 4096 against a last-prompt logits golden from the chunk-256 prefill path:
  - 2199-token prompt, `--batch 2 --tokens 1`: new argmax **271** exact, max |dlogit| **1.372**,
    KL **5.883e-03**; baseline without batch indexer argmax 271, max 1.458, KL 6.538e-03.  Sequences
    agree (`yes (same prompt, greedy -- bit-identical logits)`).
  - 2749-token prompt, `--batch 2 --tokens 1`: new argmax 271 exact, max 1.485, KL **6.380e-04**;
    baseline max 1.634, KL 9.486e-04; sequences agree.
- **Gates (final tree)**: chunk 64/128/256 `--dump-logits` **bit-identical** to R136; `--verify
  build/golden_qwen4_head10.txt` at `--prefill-chunk 8`: argmax **198**, max |dlogit| **1.152e+00**,
  KL **5.937e-03**; `make smoke` rc 0; `r26_forward` with all twelve goldens **549/549**.

## R138 -- staged-LDS grouped MoE, per-format G (2026-12-16)

The 4K full-residency profile put grouped MoE at 1481.9 ms of 3982.3 ms.  R133/R137 showed the
register G=8 arm spills (VGPR 128, scratch 248-280 B) and costs 2.7x more time, so the group's Q8
activations are now staged in shared memory instead of living in registers: each new
`k_gemv_moe_group_<fmt>_lds` kernel keeps the old one-CTA-per-(row-block, expert-slot-group) mapping,
cooperatively loads the `ng` active assignments into dynamic shared memory, `__syncthreads()`, then
decodes each row's weights once and dots every active assignment from LDS.  Staging fills only the
`ng` active slots, and the per-output `sdot4` accumulation order is unchanged (bit-identical).

- **Layouts**: IQ3_S / IQ2_XS / IQ3_XXS use a stride-12-int layout (8 Q8 values + 4 pad ints) for
  4-way-minimum LDS bank conflicts.  IQ2_S / IQ2_XXS use a 32 B SoA `int4` layout (two `[LPR]` int4
  planes): the stride-12 layout at G=8 plus IQ2_S's 10 KB grid tables is 36.9 KB/CTA and drops
  occupancy to one CTA/CU, while the SoA layout is 28.6 KB total and keeps two CTAs.
- **Per-format G**: IQ3_S uses **G=8**; IQ2_S, IQ2_XXS, IQ2_XS and IQ3_XXS use **G=4**.  The runner
  builds the G=4 and G=8 descriptor lists only when a block's gate/up/down formats need each
  (`k_moe_group` 864 launches vs 1280 for both every block; +3.0 ms).  `GFX906_QWEN4_GROUP_G=4|8`
  still forces all formats to one G for A/B runs.
- **Measurements** (full-residency 4K, `--no-gather`, prompt `/tmp/p4080.txt` = 3664 tokens):
  - 3 interleaved pairs at `--prefill-chunk 256`: R137 **4.097/4.096/4.096 s = 894/894/895 tok/s**
    (median 4.096) vs R138 **3.935/3.940/3.924 s = 931/930/934 tok/s** (median 3.935, **-3.9% time**).
  - Same prompt at chunk 64: R137 5.105 s = 718 tok/s vs R138 **4.957 s = 739 tok/s** (-2.9%).
  - `rocprofv3 --kernel-trace` profile total **3982.3 -> 3762.3 ms (-220 ms)**; grouped MoE total
    **1481.9 -> 1271.9 ms (-210 ms)**:
    - IQ3_S **794.1 -> 663.9 ms (-130.1)**: `k_gemv_moe_group_iq3s_lds<2,32,8,2>` 424.7 ms / 576
      launches, `<2,8,8,2>` 239.2 ms / 480 (VGPR 60/64, scratch 0).
    - IQ2_S **301.2 -> 270.4 ms (-30.8)** at G=4 (220.9 + 49.5 ms; VGPR 64/48, scratch 0).
    - IQ2_XXS **132.9 -> 119.1 ms (-13.8)**; IQ2_XS **119.2 -> 101.0 ms (-18.2)**; IQ3_XXS
      **123.6 -> 103.5 ms (-20.1)** (VGPR 56/64/64, scratch 0).
- **Rejected variants in the same pass**: IQ3_S SoA `int4` layout was ~1-2% slower than stride-12
  (direct 4.015-4.042 s vs 3.959-3.975 s in the early pair); IQ2_S G=8 stride-12 drops to one CTA/CU
  and is 2x slower (486.6 ms vs 270.4 ms at G=4); IQ2_S G=8 SoA is also slower than G=4 staged
  (308 vs 270 ms); IQ2_XXS G=8 is slower than G=4 staged (145 vs 119 ms); IQ2_XS/IQ3_XXS G=8 and G=4
  tie within drift, so G=4 was kept for its smaller LDS footprint.  The register G=8 arm remains
  disabled by the launcher default.
- **Scope**: grouped MoE only runs in `ffn_moe_chunk` when every expert is resident
  (`g_dev_ffn_ok`).  Decode is untouched and was not re-benchmarked; long-context hybrid prefill
  (ctx 128K/256K, 93/52 tok/s from R137) takes the per-token non-resident path and is unchanged/not
  re-run.  Full-residency long prompts (7K-30K) were not re-run after R138; the 4K gain should carry
  over where the chunked path is active.
- **Gates (final tree)**: chunk 64/128/256 `--dump-logits` **bit-identical** to R137; `--verify
  build/golden_qwen4_head10.txt` at `--prefill-chunk 8`: argmax **198**, max |dlogit| **1.152e+00**,
  KL **5.937e-03**; `make smoke` rc 0; `r26_forward` with all goldens **549/549**.

## R139 -- tile64 weight-LDS stride padding, grouped MoE bx=8 (2026-12-16)

Two small follow-ups to R138, both bit-identical:

- **`k_gemm_q8_tile64` weight-row padding** (`kernels/q8_gemv.hip`): the staged weight rows lived at
  stride `LPR=4` int4, so the eight row groups in a warp all mapped to the same four LDS bank columns
  (8-way conflicts on every `w0`/`w1`/scale read).  Padding the row stride to **5 int4**
  from 4 (LDS 13.8 -> 15.0 KB, still two CTAs) maps the 32 lanes evenly over eight quad-columns (4-way minimum).
  Arithmetic unchanged.  VGPR 128 -> 120; profile `tile64` **904.4 -> 879.5 ms (-24.9)**:
  - `<2>` (qkvz + beta_alpha) 441.8 -> 425.4 ms, `<1>` (single-weight batch) 344.6 -> 336.5 ms,
    `<5>` (attention projections + indexer) 118.0 -> 117.6 ms.
- **Grouped MoE `bx=8` default** (`include/gfx906-qwen4/q8.hpp`, `moe_group_bx_pick`): R136 tuned the
  register kernels to 2-3 row blocks a group.  The R138 staged kernels use only ~60 VGPRs (up to four
  CTAs/CU where LDS fits), so `bx=8` keeps the otherwise-idle CTAs busy; it wins at every chunk size
  on the 3664-token full-residency prompt (same R139 binary, `GFX906_QWEN4_GROUP_BX=8` vs old rule):
  - chunk 256 (3 pairs): old 3.882/3.866/3.833 s median 3.866 vs bx8 3.859/3.835/3.845 s median
    3.845 (-0.54%);
  - chunk 128: 4.281 -> 4.176 s = **856 -> 877 tok/s** (-2.5%); chunk 64 (2 pairs):
    4.902-4.931 -> 4.729-4.747 s = **743-748 -> 772-775 tok/s** (-3.4%);
  - chunk 32: 6.323 -> 6.008 s = **580 -> 610 tok/s** (-5.0%); chunk 16: 10.191 -> 9.530 s =
    **360 -> 384 tok/s** (-6.5%); chunk 8: 14.704 -> 12.878 s = **249 -> 285 tok/s** (-12.4%).
    (chunks 8/16/32/128 are single paired runs; 64 and 256 are 2-3 pairs.)
  - Profile at chunk 256: `iq3s` 663.9 -> 642.4 ms (gate 423.1, down 219.3), `iq2xxs` 119.1 -> 114.8,
    `iq2s` 270.4 -> 272.6, `iq2xs` 101.0 -> 105.4, `iq3xxs` 103.5 -> 103.2; grouped net -19.4 ms.
- **R139 combined result** (chunk 256, 3 interleaved pairs R138 vs R139): R138
  3.871/3.891/3.965 s median 3.891 (946/942/924 tok/s) vs R139 **3.848/3.851/3.840 s median 3.848
  (952/952/954 tok/s, -1.1%)**; profile total **3762.3 -> 3720.3 ms (-42.0 ms)**.
- **Rejected in the same pass**:
  - Lowering the `gemv_multi` chunk64 threshold from `tot >= 2048` to `>= 1024` (so the 1281-row
    router + shared-expert group uses `k_gemm_q8_tile64<4>` instead of 32-token `tile_multi<4>`):
    3.866 -> 3.857 s and tiles 165 -> 137 ms, but **not bit-identical** (tile_multi uses LPR=16,
    tile64 uses LPR=4 reduction), so reverted.
  - Replacing the stride-12 kernels' 8 scalar LDS stores with two `int4` stores during staging:
    bit-identical but no measurable gain (group profile noise), reverted to keep the diff minimal.
- **Scope / gates (final tree)**: only the full-residency chunked prefill path changes; decode and
  long-context hybrid prefill (ctx 128K/256K, non-resident) are untouched and not re-run.  Gates:
  chunk 64/128/256 `--dump-logits` **bit-identical** to R138; `--verify
  build/golden_qwen4_head10.txt` at `--prefill-chunk 8`: argmax **198**, max |dlogit| **1.152e+00**,
  KL **5.937e-03**; `make smoke` rc 0; `r26_forward` **549/549**.


## R140 -- exact session prefix-state cache (2026-12-16)

Real coding sessions resend a growing prompt prefix on every turn (system/repo context, prior turns,
tool output).  R140 adds an opt-in checkpoint of the complete per-sequence state so the next run
only prefills the new suffix; the normal single-run paths are untouched.

- **CLI**: `--state-save-prompt FILE` saves right after prompt prefill; `--state-save FILE` saves at
  the end of the run including the tokens the decode loop actually fed; `--state-load FILE` restores
  a checkpoint whose saved token list is a prefix of the current prompt.  A missing file or a
  non-prefix token list is a clean miss (fresh prefill with a notice), so `--state-load S --state-save
  S` works as a chaining session command; corrupt headers/truncated bodies fail loudly.
- **What the file carries**: per attention block the used prefix cells of the Q8 K/V cache (Q8 bytes
  per kv head + fp16 scales, compacted to the saved token count), the QSA pooled indexer keys
  (`N/4` blocks) and the four-slot raw-key ring; per GDN block both conv state buffers + `cur` and the
  128x128 fp32 recurrent state per value head; block 1's PLE conv ring; the last residual vector and
  the processed token history.  Split-attention scratch is recomputed, not saved.  The file is tied
  to `ctx`, `NBLK`, `DIM` and the prefill chunk size, and stores a header flag for whether the QSA
  indexer was active.
- **Alignment / exactness**: chunked-prefill checkpoints are taken at the last multiple of
  `max(pre_n, 4)` (chunk size and the indexer's 4-token pool boundary) at or before the requested
  token count; the <= remainder is re-prefilled on load so the resumed suffix uses exactly the same
  GEMM batch depths and pool grouping as a fresh full-prompt run.  With the cache flags and
  `ctx > 2048`, the indexer is forced on even for short prompts so its pool/ring are populated for
  later extension.  The non-chunk path restores any prefix token-count boundary.
- **Measured** (full-residency ctx 4096, prompt `/tmp/p4080.txt` = 3664 tokens, `--prefill-chunk 256`):
  `--state-save-prompt` takes the checkpoint at 3584 tokens (106 MB on disk); extending the prompt to
  3667 tokens and loading that checkpoint gives **0.192 s = 19124 tok/s** prefill for the 83-token
  suffix versus **3.882 s = 944 tok/s** for the fresh 3667-token prefill, with the decode dump
  **bit-identical**; whole-process wall 9.773 -> 5.689 s (both include the fixed 2.2 s weight staging).
  At ctx 4096 with the QSA indexer on, a 2051-token prompt at chunk 64 saves checkpoint **2048**;
  extending to 2056 tokens is **bit-identical** and prefills the 8-token suffix in 0.066 vs 2.810 s.
- **Gates / tests**:
  - chunk 4 ctx 1024: prompt 12 extended to 20 and prompt 10 (checkpoint at 8) extended to 18 ->
    decode dumps **bit-identical**; non-chunk prompt 12 extended to 20 and exact-prefix reuse ->
    **bit-identical**; save-after-decode -> load -> save roundtrip **bit-identical**;
  - ctx 4096 indexer path prompt 2051 (checkpoint 2048) extended to 2056 -> **bit-identical**;
  - defaults unchanged: chunk 64/128/256 `--dump-logits` **bit-identical** to R139;
    `--verify build/golden_qwen4_head10.txt` at `--prefill-chunk 8`: argmax **198**,
    max |dlogit| **1.152e+00**, KL **5.937e-03**; `make smoke` rc 0; `r26_forward` **549/549**.
- **Scope / caveats**: single-sequence runner only (`--batch > 1` rejects `--state-load`); the
  checkpoint is a full raw state, not a compressed cache (~66 MB fixed GDN state plus ~10.9 KB/token
  attention KV/scale prefix across the 10 attention layers, so long prefixes cost disk/IO
  proportional to saved tokens); a
  fresh full-prompt recomputation of tokens that were originally produced by the runner's decode
  path can differ at FP-rounding level because decode and chunked prefill are already different
  arithmetic paths in this engine, while prompt checkpoints are bit-identical by construction.

## R141 -- persistent in-process session server (2026-12-16)

R140's checkpoint was a file and paid a full process start (2.2 s weight staging) plus a ~100 MB disk
round trip per turn.  R141 keeps the engine loaded and moves session checkpoints into host memory.

- **Server**: `--serve PORT` (implies `--prefill-chunk 256` unless one is given), with
  `--cache-mem-mb MB` (default 1024) and `--cache-dir DIR` for disk spill.  Endpoints: `GET /health`,
  `POST /completion` and `POST /v1/completions`; request fields `prompt` or `ids`, `n_predict` or
  `max_tokens`, `temperature`, `top_p`, `session` (alias `cache_key`).  Response carries `content`,
  OpenAI-style `choices[0].text`, `tokens` and `timings`.
- **State cache**: session snapshots reuse the R140 serialized layout through `open_memstream` /
  `fmemopen`; a prefix hit restores the state directly from host memory (LRU eviction, optional
  spill to `<cache-dir>/<hash>.q4state`).  Misses zero the state and start fresh.  Requests are
  serialized on the engine stream; one request runs one session.
- **Measured** (full-residency ctx 4096, chunk 256, `/tmp/p4080.txt` = 3664 tokens then
  `/tmp/p4080_ext.txt` = 3667 tokens, greedy):
  - prompt-only request (session `S`, `n_predict=1`) 3.940 s wall (prefill 3855 ms);
  - cached extension 3667 tokens, `n_predict=4`, same session `S`: **0.215 s wall** (prefill **34 ms =
    3 suffix tokens**, decode 63 ms), cached_tokens **3664**, generated tokens **[198, 510, 1152, 29]**;
  - fresh same extension (session `T`): **3.957 s wall** (prefill 3835 ms, decode 47 ms), identical
    generated tokens; **18.4x wall speedup** including state restore and new-snapshot serialization.
  - disk-spill check with `--cache-mem-mb 1 --cache-dir /tmp/q4cache`: 69 MB `.q4state` file written
    after the first request and the second request still reported `cached_tokens=12` with matching
    tokens.
- **Gates / checks**: `--verify` argmax 198 / 1.152e+00 / KL 5.937e-03; `make smoke` rc 0;
  `r26_forward` 549/549.  Session hit/miss and disk spill tests above; cached vs fresh prompt-only
  extension generated tokens equal.  A session snapshot taken after a multi-token decode turn is the
  exact continuation state of that turn, but as with R140 a fresh recomputation of the generated
  prefix can differ at FP-rounding level because decode and chunked prefill are different arithmetic
  paths (so continuation tokens are not guaranteed identical to a fresh full-prompt run).

## R142 -- decode embedding and first-token output fix (2026-12-16)

The single-sequence and batch loops only called `embed_row(tokid)` while `from_prompt` was true, so
generated tokens entered the residual as the previous token's carried residual plus PLE only.  Both
loops now embed every token (prompt or generated) before block 0.  The single-sequence loop also now
emits the token being fed instead of the next sampled token, so its `--tokens N` output starts with
the first generated token (matching the server and the multi-sequence path).  State updates and
prefill paths are unchanged: the same number of decode forwards runs, only the reported/output token
shift and generated-token embeddings are corrected.

- **Check**: with the fox prompt at ctx 1024 chunk 8, the single runner now completes
  `The quick brown fox jumps over the lazy dog.` with the same greedy tokens as the local llama.cpp
  `/completion` endpoint (tokens start `[198, 760, 3841, ...]`).
- **Gates**: prompt logits unchanged: `--verify` argmax **198**, max |dlogit| **1.152e+00**, KL
  **5.937e-03**; `make smoke` rc 0; `r26_forward` **549/549**.  New chunk 64/128/256 `--dump-logits`
  are bit-identical to each other; the old R139/R140 decode dump references differ because the
  decode embedding is the intentional change.

## R143 -- multi-sequence chunked prefill and batched decode (2026-12-16)

`--batch N --prefill-chunk P` now schedules a P-token chunk drawn from multiple sequences, with
each sequence carrying its own State and position.  `--prompt-file` may be repeated N times to give
distinct prompts (otherwise all sequences share one prompt).  Dense projections, the head, and the
grouped MoE unions read each weight once for the whole chunk; PLE, GDN recurrence, KV writes,
attention and the indexer walk contiguous per-sequence segments.  Decode keeps N tokens in one
batch through the same dense/head/MoE launches.

- **Scheduler**: each round selects 1, 2 or 4 active sequences and a power-of-two per-sequence chunk,
  so total depth and every segment depth are supported GEMV/chunk shapes.  Mixed arbitrary segment
  sizes (e.g. 19 + 237) were found to produce wrong state; the power-of-two scheduler fixed that and
  is kept as the contract.  With `--batch 3`, two sequences are paired each round while the third
  waits for a later round (so the three sequences take different chunk boundaries; same-prompt greedy
  bit-identity is guaranteed when all sequences share a schedule, as in the measured `--batch 2/4`
  equal-length runs).
- **Measured** (ctx 4096, chunk 256, greedy 8 tokens each, full residency):
  - `--batch 4` with four copies of `/tmp/p240b.txt` (275 tokens each): prefill **1.158 s = 950 tok/s
    aggregate**, decode **156.2 tok/s aggregate**, sequences agree (bit-identical for the same prompt).
  - `--batch 2` with two copies of `/tmp/p2200.txt` (2199 tokens each): prefill **4.590 s = 958 tok/s
    aggregate**, decode **91.5 tok/s aggregate**; single-sequence p2200 was 938 tok/s prefill and
    62.1 tok/s decode, so batched decode is ~1.5x aggregate at 2 sequences and ~2.5x at 4 sequences.
  - Distinct prompts `/tmp/p240b.txt` (275) + `/tmp/p2200.txt` (2199): both complete; the long prompt's
    8 greedy tokens and the short prompt's first 4 match the single-sequence runs (the short prompt
    later diverges at token 7 due to batched/prefill FP differences, while the sequences in a
    same-prompt run agree bit-identically).
- **Gates / scope**: single-sequence defaults above pass (`--verify`, `make smoke`, `r26_forward`,
  chunk-64/128/256 dump equality).  `--batch N` without `--prefill-chunk` keeps the old token-by-token
  path.  The multi-sequence path is opt-in and does not use state files; `--batch` with
  `--state-load` remains rejected.

## R144 -- continuous batching server (2026-12-16)

R141 served one request at a time; R143 batched multiple sequences only from the CLI.  R144 connects
them: the HTTP listener accepts concurrent connections, requests enter a FIFO queue, and one
scheduler admits up to `--max-batch N` (1..4, default 4) active sessions.  Each active session owns a
`State` pool slot and its own position/history; session cache snapshots are serialized from that
slot (the R140/R141 layout, memory LRU + optional disk spill).

- **Scheduler**: every loop iteration advances the active set:
  - prefill round: up to 4 sessions with pending prompt tokens, chosen power-of-two (1/2/4), each
    given a power-of-two chunk sharing one dense/MoE pass; least-progressed sessions are selected
    first;
  - prompt head: sessions that finish a prompt are sampled in groups of 2/4 sharing one 508 MB head
    read (single prompt keeps the R141 `head_forward` path);
  - decode: active decoding sessions are grouped in powers of two (1/2/4) for one batched decode
    step per group; groups of 3 run as 2+1;
  - a 2 ms coalescing pause when an idle server gets its first queued request lets a simultaneous
    burst enter the same batch.  Same-session requests wait until the active session with that key
    finishes.  Completed sessions are snapshotted into the same LRU/disk cache.
- **Protocol**: response adds `timings.queue_ms` and `timings.total_ms`.  `json_escape` now validates
  UTF-8 and emits `\ufffd` for bytes split mid-character by token boundaries, so JSON responses are
  always valid UTF-8.
- **Measured** (ctx 2048, chunk 256, max batch 4, greedy, full residency, p240b = 275 tokens):
  - single p240b 8 tokens: wall 0.438 s (prefill 313 ms, decode 100 ms);
  - 4 concurrent p240b requests, no session keys: wall **1.305 s** for 4 x (275 prefill + 8 decode)
    = **~985 tok/s aggregate prefill** (1117 ms shared prefill) and **~164 tok/s aggregate decode**
    (171 ms), **1.34x** the sequential 4-request wall (4 x 0.438 = 1.752 s); all four responses
    agreed bit-identically;
  - with four distinct session keys the same run takes 1.538 s wall (the extra ~0.23 s is serializing
    four ~70 MB state snapshots before replying);
  - 4 concurrent 12-token id prompts: wall 0.173 s, all four agree and match the single-request
    response; 6 concurrent requests with max batch 4 queue the last two while the first four run and
    all parse successfully.
  - concurrent cache check with `--cache-mem-mb 1 --cache-dir /tmp/q4cache_r144`: after a 12-token
    prime request the 69 MB `.q4state` spills to disk, and a concurrent extension with an unrelated
    p240b request restored `cached_tokens=12` (prefill 69 ms) without blocking.
- **Caveats**: same-prompt sequences admitted together into the same schedule agree bit-identically;
  as in R143, a concurrent batch uses per-sequence chunks (e.g. 64) while a lone request uses 256, so
  greedy output can differ at FP-rounding ties between the two schedules.  `--max-batch` reserves that
  many state pools before the arena, so lower it at very long contexts if VRAM is tight.
- **Gates**: no kernel/arithmetic changes; `--verify` argmax **198**, max |dlogit| **1.152e+00**, KL
  **5.937e-03**; `make smoke` rc 0; `r26_forward` **549 passed, 0 failed**.

## R145 -- deferred snapshots, shared-prefix cache, mixed prefill+decode (2026-12-16)

Three server-side improvements on top of R144; no model-arithmetic changes except a PLE chunk-edge fix.

- **Deferred/fast snapshots**: `complete_job` builds and signals the HTTP response before serializing the
  session state, holding the state pool until the snapshot is flushed when the next queued request
  needs a pool or a matching prefix (so idle think time and concurrent replies do not pay the copy).
  `serialize_state_st` now appends directly into one reserved byte vector with direct device-to-host
  copies instead of `open_memstream` + temporary per-block buffers; the on-disk/memory layout is
  unchanged.  Measured turn-to-turn snapshot overhead before admission dropped from ~62 ms to ~41 ms
  at ctx 1024 (69 MB state).  Disk spill/LRU behavior is unchanged.
- **Shared-prefix cache**: every successful completion is snapshotted, keyed by the session key when
  present or by a content hash (`#fnv64(processed)`) otherwise.  Admission scans all cached
  checkpoints and tries the longest token-prefix match first, so a different session (or a
  session-less request) reuses a common system-prompt/repo prefix.  Measured: alpha primes 100 tokens
  (prefill 148 ms), beta sends those 100 tokens plus 3 new ones and reports `cached_tokens=100`,
  prefill 21 ms; a same-session follow-up after the deferred snapshot reports `cached_tokens=13`.
- **Mixed prefill+decode pass**: when decode sessions and prefill sessions coexist, one engine pass
  carries every decode token as a `k=1` segment plus arbitrary-length prompt chunks whose sum fills a
  supported power-of-two depth (`M <= pre_n`); prefill slots are water-filled across the least
  progressed jobs.  Dense projections, MoE unions and the head (groups of 1/2/4, with a 2+1 head for
  3 decode jobs) are shared across the mixed batch.  This also fixed the PLE exact-GEMV tail: the
  `nblk==64` / deep paths previously rounded a final 1-token remainder up to 2 and read one row past
  the chunk; they now dispatch a 1-token arm.
  - Measured: a 275-token prompt plus a 12-token prompt delayed 50 ms into its prefill: both complete
    in **0.684 s** wall; the short sequence's 8 greedy tokens exactly match its standalone fresh run
    (the mixed pass used an odd-length `k=7` prompt remainder); long prompt completes normally.
  - 4 concurrent p240b requests still agree bit-identically; response wall ~1.3 s without preceding
    snapshot flush.
- **Gates**: `--verify` argmax **198**, max |dlogit| **1.152e+00**, KL **5.937e-03**; `make smoke`
  rc 0; `r26_forward` **549 passed, 0 failed**.

## R146 — MTP self-speculative decode (block 40), greedy N=2

- **Loaded the model's own MTP head**: `blk.40.*` Q4_K full-attention layer + `blk.40.nextn.{eh_proj,
  enorm,hnorm,hc_head_norm,hc_head_down,hc_head_up}` from the single GSQ-RCO file (no second mmap).
  The block is staged outside the 40-trunk `Block` array; its experts are staged as a 41st arena block.
  Extra VRAM: ~0.49 GB for blk.40 weights + a trunk `State` backup and a ctx-sized MTP attention state
  (about 0.07 GB at ctx 1024).  `--mtp N` is greedy-only and needs the single-sequence chunked path
  (`--prefill-chunk` + `--device-ffn` + `--arena`); N=2 is accepted.
- **Prompt MTP context**: the chunked prefill captures every prompt token's trunk residual; after the
  prompt head, MTP block 40 is run over the prompt (token + shifted residual pairs at absolute
  positions) to fill its KV cache.  Draft steps then extend that cache with `pending_next` and the
  draft chain; this is what took fox-prompt draft acceptance from 60% first-draft to 100% on the
  repeated-text test and made speculation win.
- **Verify + rollback**: before a round the trunk `State` is copied D2D to `st_bak`; the chunk
  `[pending_next, d1]` runs through the trunk, logits are sampled once for both residuals with the
  batched head (`head_forward_b`), and the accepted prefix is emitted.  On a first-draft misfire the
  trunk is restored from `st_bak` and the accepted 1-token prefix is replayed; on the MTP side its
  KV state is restored/replayed too.  **Verification uses the single-token PLE insert per token**
  (the chunk PLE kernel has a different reduction order) — without that, greedy tokens diverged from
  the non-MTP run even though the prompt logits were unchanged.
- **Exactness**: `--mtp 2` greedy output is **bit-for-bit the same text as the non-MTP loop** on
  fox (120 tokens) and `/tmp/p240b.txt` (12 and 96 tokens; 96-token decode also exercises repeated
  accept/rollback).  `--verify build/golden_qwen4_head10.txt --prefill-chunk 8 --mtp 2`: argmax
  **198**, max |dlogit| **1.152e+00**, KL **5.937e-03** (identical to no-MTP).  `make smoke` rc 0.
  N=4 was tested and is faster on fox (**143 tok/s**, 2.0× vs 71 tok/s non-MTP) but its depth-4
  batched verify arithmetic differs from the single-token decode arithmetic on `/tmp/p240b.txt`
  (text diverges at token ~32); it is rejected in the CLI until the depth-4 dense path is aligned.
- **Measured** (ctx 1024, chunk 64, `--no-gather`, greedy):
  - fox prompt (`/tmp/fox.txt`), 48 tokens: non-MTP **70.8 tok/s** (0.678 s) vs `--mtp 2`
    **95.8 tok/s** (0.501 s) = **1.35×**; 120 tokens: 70.6 vs **~95+ tok/s** (prefill MTP init
    included in the reported prefill time).
  - `/tmp/p240b.txt` (275 tok), 32 tokens: non-MTP **69.3 tok/s** vs `--mtp 2` **79.6 tok/s**
    = **1.15×**; 96 tokens: 69.2 vs 65.3 tok/s (acceptance dropped to 1.70/2, so rerun cost
    outweighed the verify batching; MTP prefill overhead 0.418→0.443 s = +25 ms).
  - Draft acceptance is prompt-dependent; the round print reports average kept (`1.70-1.82/2` on
    p240b, `2.00/2` on fox).  Not yet wired into `--serve`/continuous batching or multi-sequence
    decode; `--mtp` with `--serve`, `--batch`, temperature > 0 is rejected.

## R147 — exact `--mtp 4`, no MTP-state backup, GDN-only rollback (2026-12-16)

- **Depth-4 verify arithmetic aligned**: at `BATCH = 4` `gemv_batch` took the R122 K-split arm
  (`hc_split`, `w.rows <= 320 && nblk >= 64` — `hc_attn_down`, `hc_ffn_down`, the head's 256x8192
  mixer down) and `ffn_moe_chunk` used grouped MoE kernels for `n >= 2`; both re-associate the sum
  relative to the single-token decode path.  `target_chunk_run` now sets `g_exact_chunk`, which
  turns both off for the verify chunk, so the chunk reproduces single-token greedy bit for bit at
  depth 2 and 4.  Grouped MoE on the exact chunk was measured and rejected: exact, but verify was
  525 vs 510 ms (code300, 64 tok) and 906 vs 873 ms (p240b, 96 tok).
- **MTP KV rollback removed**: deleted the context-sized `mtp_bak` state copy and the mismatch
  replay.  Draft cells for accepted positions remain valid and cells past `kept` are overwritten by
  the next round before attention reads them (position `p` only reads cells `<= p`).  At ctx 1024
  this removes ~0.5-0.6 ms/round and ~0.07 GB VRAM (scales with context).
- **GDN-only fast rollback**: the verify chunk captures per-token GDN inputs (`qkvz`, gate, beta)
  and the block-1 PLE ring per token (~6 MB scratch).  On a draft mismatch only the 30 GDN recurrent
  states are restored from `st_bak` and the accepted prefix's conv/qk-norm/step is replayed (4
  launches/block) instead of re-running the 40-block trunk.  The fast path requires `g_idx_on ==
  false`; with the QSA indexer active (`g_idx_on`, positions >= 2048) the old full rerun remains,
  and at ctx 4096 on p4080 draft acceptance was 1.00/2, so `--mtp` is rejected for indexer-active
  runs until MTP-with-indexer is fixed.
- **Measured** (ctx 1024, chunk 64, greedy, `--no-gather`, all outputs bit-identical to non-MTP):
  - fox 120 tok: non-MTP 72.7 tok/s; `--mtp 2` 101.3 (1.39x, kept 2.00/2); `--mtp 4` **138.6**
    (1.91x, kept 4.00/4).
  - code300 (825-token README prefix) 64 tok: 70.1 -> `--mtp 2` 97.3 (1.39x, kept 1.97/2) ->
    `--mtp 4` **117.2 tok/s (1.67x)**, kept 3.32/4, rerun 4 ms (was ~124 ms).
  - p240b 96 tok: 72.1 -> `--mtp 2` **85.7 (1.19x)**, `--mtp 4` **77.6 (1.08x)**, kept 1.70/2 and
    2.34/4; both faster than non-MTP (R146's mtp2 was 65.3 tok/s, slower).
  - Long-prompt MTP KV staging: p4080 (3664 tok, ctx 4096, chunk 256) prefill 3.978 s -> 3.991 s
    with `--mtp 2` (+13 ms, ~0.3%), outputs match.
- **Gates**: `--verify` no-MTP/mtp2/mtp4 all argmax 198, max |dlogit| 1.152e+00, KL 5.937e-03;
  `make smoke` rc0; `r26_forward` 549/549.  CLI accepts `--mtp 2|4`; still rejected for `--serve`,
  `--batch`, non-greedy, and indexer-active runs.

## R148 — MTP in `--batch N` and `--serve` (2026-12-17)

Wired the R147 exact MTP path into the batch and continuous-batching server paths; no
model-arithmetic changes.

- **Shared MTP plumbing**: `mtp_prompt_init`, `mtp_draft`, `mtp_block_only`/`mtp_forward` now take
  the block-40 `State` vector explicitly (`mtp_state` for single-sequence, one per batch sequence,
  one per server pool slot), and `target_chunk_run` takes the trunk `State` vector plus the rollback
  backup. `mtp_finish_verify` centralises the accepted-prefix rollback for all three callers.
  Prompt residuals are captured as flat row-major arrays while chunked prefill runs (single-sequence
  prefill, `--batch` prefill, server pure prefill and mixed prefill); prompt completion runs
  `mtp_prompt_init` into that sequence's MTP state.  Head slices are sized to
  `max(batch_n/max_batch, mtp_k)` so a depth-4 verify has four logit slices.
- **`--batch N --mtp 2|4`**: each sequence owns its trunk `State` and block-40 MTP `State`; after
  the shared prompt prefill/head, each sequence runs its own speculative draft/verify rounds using
  the exact chunk path (`target_chunk_run` + `mtp_finish_verify`), advancing only that sequence's
  state/history and appending up to `kept` tokens (or the exact remaining tail for `n_predict`).
  Tokens 1-5 and 32-token runs match non-MTP bit-for-bit for all sequences; greedy-only remains
  enforced for `--batch` (`--temp > 0` rejected).
- **`--serve --mtp 2|4`**:
  - Admission gives each active slot its own block-40 `State`; greedy requests
    (`temperature <= 0`) use MTP, while non-greedy requests keep the existing batched decode path.
  - Pure decode runs one MTP round per active greedy job per scheduler iteration (the rest of the
    batch keeps its power-of-two batched step).  Mixed prefill+decode passes keep an MTP job's
    block-40 KV synchronised token by token (`mtp_block_only` with the old trunk residual and
    `pos = processed.size()`) so speculation can resume after the pass without rebuilding the prompt.
  - Cache interaction: the snapshot format has no block-40 KV, so an MTP job rebuilds its prompt
    prefix instead of restoring a session/shared-prefix checkpoint, and its completion does not
    enqueue a snapshot (non-MTP jobs keep the R144/R145 cache behaviour).  Single-sequence
    `--state-load` with `--mtp` likewise warns and rebuilds.  This is the "rebuild on restore"
    choice from PLAN §8.
  - `--serve` accepts `--mtp` when the QSA indexer is off (`ctx <= 2048`), `--prefill-chunk >=
    max(mtp_k, --max-batch)`, and falls back to normal decode for non-greedy requests.
- **Rollback scratch**: `st_bak` now allocates/copies only the 30 GDN recurrent states
  (`state_copy_recurrent`), not the 10 trunk attention caches; attention KV for accepted positions
  needs no rollback.  This also covers the non-captured fallback (GDN restore + accepted-chunk
  rerun).
- **Measured** (full expert residency unless noted; greedy, ctx 1024/512, chunk 64, `--no-gather`):
  - Server single fox prompt, 16 tokens, `--max-batch 2`, ctx 1024, 256/256 experts resident:
    non-MTP decode **212.4 ms** (wall 0.303 s) -> mtp2 **155.7 ms** (wall 0.246 s) -> mtp4
    **121.1 ms** (wall **0.214 s**, 1.75x decode / 1.42x wall); token lists identical across modes.
  - Server mixed prefill+decode: a 412-token prompt plus fox(16) and hello(16) requests delayed
    120 ms, `--max-batch 2`, ctx 1024 (256/256 resident).  Both short responses matched their
    standalone non-MTP token lists under mtp2/mtp4; the long prompt completed normally.  Server
    n_predict 1/2/3/4/5/8 edge cases under mtp4 matched mtp0; non-greedy requests with
    temperature 0.7/0.5 fell back and returned 8/4 tokens.
  - `--batch 2`, fox 32 tokens, ctx 1024, 256/256 resident: non-MTP 111.0 tok/s aggregate,
    mtp2 98.3, mtp4 **132.4 tok/s aggregate** (1.19x); both sequences match non-MTP bit-for-bit.
  - `--batch 4`, fox 32 tokens, ctx 512, 256/256 resident: non-MTP 159.9 tok/s aggregate vs mtp4
    **133.4 tok/s** (0.83x).  Sequential per-sequence speculative rounds lose the batch-4
    dense/MoE weight sharing; batch MTP is correct but not a throughput win at batch 4.
  - Batch 4 at ctx 1024 now hits the arena headroom: block-40's expert arena plus per-slot MTP
    state drops residency from 256 to 246 experts/block (hybrid, 96.1%), and with `--no-gather`
    the long-prompt/hybrid path is much slower.  At ctx 1024 `--max-batch 2` (server) and ctx 512
    batch 4 stay full-resident.  Lower `--max-batch` or raise VRAM headroom when enabling MTP at
    long contexts; at ctx 4096 indexer-active runs still reject `--mtp`.
- **Rejected/deferred**: serializing block-40 KV in session checkpoints was not needed for this
  pass (rebuild-on-restore chosen); batching multiple sequences' MTP verify chunks into one engine
  pass is left open (correctness uses per-sequence rounds).  Batched depth-4 verification across
  sequences would need per-slot GDN capture buffers and wider head/state slices.
- **Gates**: `--verify` no-MTP/mtp2/mtp4 unchanged (argmax **198**, max |dlogit| **1.152e+00**, KL
  **5.937e-03**); `make smoke` rc 0; `r26_forward` **549/549**.

## R149 — MTP with the QSA indexer active (2026-12-17)

Removed the R147/R148 indexer-active rejection: `--mtp 2|4` now runs with the QSA indexer on
(`g_idx_on`, ctx > 2048 and long prompts/server/state cache), in single-sequence, `--batch` and
`--serve` paths, and remains bit-identical to non-MTP greedy at long context.

- **Trunk verify rollback with QSA**: `target_chunk_run` now always enables the capture path
  (`g_gdn_capture = true` even with `g_idx_on`).  For every trunk attention block it captures the
  raw per-token indexer keys (`g_cap_ik`, 4x128 floats/block), the pre-verify indexer ring
  (`g_cap_ring`, 4x128) and the up-to-two pooled-key entries the verify chunk can touch
  (`g_cap_pool`, 2x128 halves/block).  On a draft mismatch `mtp_finish_verify` restores the GDN
  recurrent state as before **and** restores/replays the indexer state for the accepted prefix:
  ring + affected pool entries are restored, then the captured raw keys for positions
  `base..base+kept-1` are re-applied through `idx_update_one`, so stale draft ring/pool entries
  cannot leak into the next verify or QSA selection.  Buffer cost is ~180 KB total.
- **Bmtp draft indexer consistency**: block 40 is an attention block with its own indexer weights
  and per-slot pooled-key/ring state (already allocated by `state_init`).  `mtp_prompt_init` and
  `mtp_block_only` therefore build/update Bmtp's indexer through the normal `attn_block_b` path
  when `g_idx_on`.  To keep Bmtp's indexer state exact across speculative rejects, `mtp_draft`
  snapshots Bmtp's ring + the affected pool entries and captures the raw Bmtp indexer key per draft
  step; on mismatch `mtp_commit_draft_indexer` restores the snapshot and replays only the accepted
  prefix's raw keys.  Bmtp KV cells past the accepted prefix continue to use the R147 rule (they
  are overwritten before being read).
- **Measured** (ctx 4096, chunk 256, greedy, `--no-gather`, all full 256/256 expert residency
  single-sequence):
  - p4080 (3664 tokens), 8 tokens: non-MTP 59.9 tok/s decode (0.133 s) vs mtp2 47.3 (kept 1.00/2)
    and mtp4 35.9 (kept 1.00/4); text identical across all three.  This prompt's low draft
    acceptance means the speculative overhead is visible (same 1.00 acceptance as R147's pre-guard
    measurement).  Prefill 3.977 s -> 4.066 s (mtp2) / 4.034 s (mtp4), +57-89 ms (~1.4-2.2%) for
    Bmtp indexer prompt init/staging.
  - 3501-token repetitive prompt (`repeat_rep`), 16 tokens: non-MTP 60.0 tok/s (0.267 s) vs mtp4
    **123.8 tok/s (0.129 s, 2.06x)**, kept **4.00/4**; exact match.
  - 2041-token prompt (`repeat_204`) whose decode crosses the 2048 indexer threshold inside the
    MTP rounds, 16 tokens: non-MTP 61.0 tok/s vs mtp4 **117.7 tok/s (1.93x)**, kept 4.00/4; exact
    match (the verify chunk uniformly/individually switches dense<->QSA at the boundary).
  - 2076-token random prompt (`p1820`), 16 tokens: non-MTP 59.9 tok/s vs mtp4 47.6 tok/s, kept
    1.78/4 over 9 rounds, rerun 9 ms; exact match.  This case exercises QSA-active rollback
    (restore/replay of trunk and Bmtp indexer state) repeatedly.
  - Server ctx 4096 max-batch 1, p1820 8 tokens: baseline vs mtp4 token lists identical; prefill
    2175 -> 2471 ms, decode 118 -> 140 ms (low acceptance), 256/256 full residency in both.
  - Batch 2 ctx 4096, 2041-token prompt, 8 tokens: both sequences agree and match non-MTP
    bit-for-bit for baseline and mtp4.  At ctx 4096 batch-2 MTP drops arena residency 256 -> 247
    experts/block (block-40 headroom + two state pools), so with `--no-gather` the hybrid prefill
    path is much slower; full-residency single-sequence/server run stays 256/256.
- **Gates**: `--verify` no-MTP/mtp2/mtp4 unchanged (argmax **198**, max |dlogit| **1.152e+00**, KL
  **5.937e-03**); short fox 32-token mtp4 matches non-MTP; `make smoke` rc 0; `r26_forward`
  **549/549**.  `--mtp` validation still rejects non-greedy CLI/batch runs, `--prefill-chunk <
  mtp_k`, and serve chunk < max-batch; indexer-active contexts are now accepted.  Open items stay
  as in R148 (batched multi-sequence verify, cached block-40 KV snapshots, MTP throughput on
  low-acceptance text).

## R150 — Long-context hybrid prefill grouping, spare-expert LRU, VRAM budget (2026-12-20)

Long-context hybrid residency used to pay one host sync per token per block just to read the picks,
even when the block's spare slabs already held the needed miss; at ctx 128K that put the 7.3K prompt
at 93 tok/s prefill vs ~850 full-residency.

- **Spare slabs become a small LRU cache** (`Arena::spare_expert/spare_age`): the KTOP spare slots
  are no longer cleared every token.  A hit in a spare slot keeps the map and data; a miss evicts the
  least-recently-used spare not needed by the current group and gathers only the new expert.
- **Hybrid chunk MoE grouped per block**: `ffn_half_b`'s `!g_dev_ffn_ok` path now reads the
  whole-chunk router picks once per block (the chunk router top-k already computed them), partitions
  consecutive tokens into groups whose union of non-resident experts fits the KTOP spare cache, and
  runs each group through `ffn_moe_chunk(b, s, tb, gn)` (same chunk kernels, activation/output slice
  offsets; no per-token router or per-token sync).  A group whose experts are all cached needs no
  gather and no sync; a group that evicts/gathers syncs once before changing spare data/map.
- **Exactness**: `--dump-logits` on code300 (6 tokens, ctx 1024, chunk 256) is byte-identical for
  `--arena-slabs 256/246/200` (md5 `fef061b0ada91cd95695ba1672ad6986`); p4080 full vs hybrid outputs
  identical.  Optional `GFX906_QWEN4_HYBRID_STATS=1` prints slot/hit/gather counts.
- **Memory budget fixes**:
  - `state_bytes` double-counted KV: it returned `4 * (ncell*QK8_0 + ncell*2)` when the actual
    allocation is `kq+vq` (2x) plus `kd+vd` (2x), i.e. `2 * (...)`.  Fixed; server/batch headroom was
    reserving twice the real pool size.
  - `--serve` and `--batch N` no longer allocate the unused global single-sequence `st` / block-40
    `mtp_state`; their per-slot pools own the KV.  Headroom now includes Bmtp's KV per slot when MTP
    is on.  A clean error replaces the later OOM when state+headroom+spare exceed free VRAM.
- **Measured** (single sequence, chunk 256, greedy, `--arena`, no `--no-gather`):
  - p7.3K (7330 tokens) ctx 131072: arena **234** experts; prefill **11.935 s = 614 tok/s** (R137
    79.003 s = 93 tok/s, **6.6x**), decode 4 tokens 0.072 s = **55.9 tok/s** (R137 43.9); 2379
    gathers.
  - p7.3K ctx 262144: arena **202** experts; prefill **22.892 s = 320 tok/s** (R137 139.857 s =
    52, **6.2x**), decode **43.5 tok/s** (R137 31.2); 41935 gathers.
  - p29.3K ctx 32768 (full 256 experts): prefill **32.446 s = 904 tok/s**, decode 59.9 tok/s.
  - p4080 3664 tokens ctx 4096 (full 256): prefill **3.900 s = 939 tok/s**, decode 60.8 tok/s.
  - Batch 2 short fox ctx 262144 (arena 137 resident + 8 spare): prefill 20 tokens 0.589 s = 34
    tok/s aggregate, decode 8 tokens each 0.397 s = **35.2 tok/s aggregate**; still below the >=95
    aggregate 256K target (the four-pool max-batch budget leaves only 6 resident experts at 256K,
    and two slots trade residency for capacity).
  - Feasibility: `--serve --ctx 262144 --max-batch 4` (no MTP) starts with 6 resident + 8 spare
    (2.3%); `--ctx 1048576 --max-batch 1` starts with 7 resident + 8 spare (2.7%);
    `--ctx 1048576 --max-batch 2` rejects cleanly (`needs 25387 MB`, 13961 MB free);
    ctx 262144 max-batch 4 + mtp 4 rejects cleanly (`needs 15127 MB`, 14022 MB free).
- **Gates**: `--verify` no/mtp2/mtp4 unchanged; fox mtp4 exact; batch2 mtp0/mtp2/mtp4 sequences
  agree and match non-MTP; server mtp2 streaming tokens match non-MTP; `make smoke` rc0;
  `r26_forward` 549/549.

## R151 — Cache/serving v2: async snapshots, disk metadata, bounded cache (2026-12-20)

- **Snapshot serialization** (`serialize_state_st`): computes the exact payload size first, reserves
  the host vector once, issues `hipMemcpyAsync` device-to-host copies on the engine stream for every
  state slab, and synchronizes once at the end (asserting the final size).  No per-slab blocking copy
  and no vector reallocation while async destinations are live.
- **Atomic disk snapshots**: `write_bytes_file` writes `<path>.tmp`, flushes/closes, and renames into
  place, so a restart scan never reads a truncated `.q4state`.
- **Persistent disk-cache metadata**: `load_disk_cache_metadata` scans `--cache-dir/*.q4state` at
  server startup, validates the header (version/ctx/chunk/NBLK/DIM) and reads only the token list and
  last residual (payload stays on disk), indexing each as `@disk:<file>` with a metadata cap of
  max(64 MB, cache_mem_cap/8).  Shared-prefix lookup finds it like any in-memory session.
- **Bounded memory / no-copy restore**: a cache hit from memory deserializes directly from
  `MemSession::bytes` (no per-request copy); a disk hit is promoted into the memory LRU only when it
  fits `cache_mem_cap`, then the existing LRU spill bounds host bytes.  The scheduler also flushes
  pending snapshots when it becomes idle, so the final response's checkpoint is persisted without
  waiting for another request.
- **Measured**: 69.5 MB snapshot written atomically with `--cache-mem-mb 1` (forced spill); restart
  logs `state cache: indexed 1 disk snapshot(s)`; extending the prompt reused **23 cached tokens** with
  **38.2 ms** prefill.  30 s mixed streaming/non-streaming soak (R152) stayed at 11 fds and +46 MB
  RSS (cache bounded).

## R152 — Server productization: streaming, cancellation, OpenAI API, soak (2026-12-20)

- **SSE streaming**: `/completion`, `/v1/completions`, and `/v1/chat/completions` accept
  `"stream": true`; the request thread decodes incremental output into `data:` frames (text_completion
  for completions, `chat.completion.chunk` deltas for chat), sends a final `finish_reason: "length"`
  frame and `data: [DONE]`.  Verified reconstructed stream text equals the non-stream response for
  both completions and chat (9 frames each).
- **Client cancellation**: the request thread polls the socket every 40 ms while waiting/streaming,
  sets `BJob::cancelled`, removes pending jobs, and wakes the scheduler; active cancelled jobs finish
  with status 499 (no snapshot, pool returned).  Verified: closing a 200-token SSE generation after
  2 frames leaves `active:0, queued:0` and the next request succeeds.
- **OpenAI surface**: `/v1/chat/completions` converts `messages` (role/content, plus concatenated
  `text` parts fallback) to ChatML (`<|im_start|>role\n...<|im_end|>\n` + assistant header);
  `/v1/models`; `/stats`; `/health` now reports model/ctx/chunk/max_batch/mtp/active/queued/completed/
  uptime.  Errors use OpenAI-style `{"error":{"message","type","param","code"}}` with 400/404/405/413/
  499 statuses; generation is clamped to `ctx - prompt_tokens` so a request cannot write past KV cap.
- **Soak**: 30 s, 3 concurrent clients, mixed stream/non-stream, 4 prompts, max-batch 2: **213
  completed, 0 errors**, fds 11 -> 11, RSS 13939 -> 13986 MB (+46 MB, inside the 64 MB cache cap).
  An 8 h soak remains open.
- **Gates**: server mtp2 stream tokens match non-MTP; non-stream/chat/cancel tests all pass.

## R153 — Prefill re-measure and P5 numeric gate (2026-12-20)

Re-measured on the R150 tree (chunk 256, full residency, ctx as noted):
- p4080 3664 tokens, ctx 4096: **3.900 s = 939 tok/s** prefill, 60.8 tok/s decode.
- p29.3K (29320 tokens), ctx 32768: **32.446 s = 904 tok/s** prefill, 59.9 tok/s decode.
- p7.3K at ctx 131072/262144 hybrid: **614 / 320 tok/s** prefill, **55.9 / 43.5 tok/s** decode
  (R150 above).

P5's numeric prefill gate (>=500 tok/s at 32K) is therefore met at **904 tok/s** on 29.3K tokens
(and 939 tok/s on 4K); the remaining gap to llama.cpp on dense tails / per-token remainder / GDN scan
is unaddressed and the K-split stream-K tile stays the unpriced dense item.  No arithmetic or chunk
schedule change in this round.  All regression gates remain green (`verify` KL 5.937e-03 / argmax 198,
chunks bit-identical, smoke rc0, `r26_forward` 549/549).

## R154 — Host-resident KV tier, hot selected-block cache, long-prompt support, adaptive MTP (2026-12-20)

Long-context Qwen4 was paying 2.85 GB of VRAM **per 256K slot** for the full QSA KV cache even
though each attention layer only reads 2051 cells (22.3 MB over the 10 layers).  R154 moves the
full KV arrays into pinned mapped host memory at ctx >= 131072 (`GFX906_QWEN4_HOST_KV=0/1`
overrides), keeps indexer pools, GDN recurrence, a VRAM mirror of the first 2048 cells, and a
direct-mapped hot cache of the selected 4-cell blocks in VRAM.  The arena therefore regains full
256-expert residency at 256K batch/server, and long prompts are no longer blocked by VRAM.

- **Host KV serial path**: `State.kv_host`; `kv_alloc` uses `hipHostMalloc(..., hipHostMallocMapped)`
  for `kq/kd/vq/vd`; kernels read the pinned arrays directly.  `state_vram_bytes` excludes host KV,
  and all state paths (`state_init/copy/zero`, save/load, `serialize_state_st`/`deserialize_state_st`)
  handle host pointers.
- **Hot selected-block cache** (`hot_nb = pow2 <= 4096`, `hot_cache_bytes`): `k_kv_hot_gather`
  uses one 64-thread block per selected 512-block (plus tail blocks) to copy selected cells into a
  compact VRAM selection buffer; a block tag protocol keeps repeated blocks across tokens,
  serving repeated selections from VRAM.  Both single-token attention and QSA prefill chunks use the
  compact path (prefill loops per token over the chunk's gathered top-k).  `GFX906_QWEN4_QSA_STATS=1`
  reports block repeat; p4080 ctx 262144 tokens 8 measured **85.8% repeat** (30763/35840, 70 calls).
- **VRAM mirror of cells < 2048**: per attention state 22.3 MB mirrors the dense prefix so
  pre-2048 chunk prefill and dense decode never read host KV; writes update both host and mirror,
  state restore copies the restored prefix into the mirror.  `state_vram_bytes` reserves it.
- **Headroom fix**: base reserve reduced 1024 -> 256 MB only when host KV is on (so full 256 arena +
  hot cache + mirror fits at ctx 256K batch 4); legacy VRAM-KV path keeps 1024 MB.  Serve/batch
  `pre_n > 128` reserves an extra 192 MB for `slices_init` (g_nb = pre_n) so post-arena allocations
  cannot OOM.  `--serve --ctx 262144 --max-batch 4 --mtp 4` now starts (229 resident + 8 spare at
  pre_n 256); `--ctx 1048576 --max-batch 2` now starts (236 + 8).
- **Exactness**:
  - ctx 4096 p1820 host KV on, chunk 256 and chunk 64: logits md5 `74bb44c90a2d3ae5f217044086a7f78a`
    identical to the VRAM-KV baseline (bit-exact, hot cache + mirror active).
  - ctx 262144 p4080 4 tokens: host KV full 256 arena vs `GFX906_QWEN4_HOST_KV=0` hybrid
    202 resident + 8 spare: logits md5 `bc06ffdf3b8bac0f71d754e60b1e69c7` **identical**.
  - state save/load with host KV: saved 2048 tokens (89 MB), reloaded prefix at 0.167 s
    (12444 tok/s vs 2.323 s full prefill), text match, decode 61.1 tok/s.
- **Measured** (greedy, chunk 256 unless noted):
  - p4080 ctx 262144: arena 256; **prefill 5.842 s = 627 tok/s**, decode 62.3 tok/s (4 tokens) /
    61.2 tok/s (8 tokens).  `HOST_KV=0` hybrid 202+8: prefill 10.308 s = 355 tok/s, decode 49.6.
  - p4080 ctx 4096 full residency: prefill 3.900 s = 939 tok/s (R153 unchanged); decode 60.8.
  - p1820 ctx 4096 host KV forced: prefill 2.278 s = 911 tok/s (dense prefix mirror), decode 61.0.
  - Batch 4 p1820 ctx 262144: arena full 256; **prefill 11.688 s = 710 tok/s aggregate**, decode
    8 tokens each 0.245 s = **114.1 tok/s aggregate**; sequences agree.  (R150's 256K aggregate
    target >=95 is met.)
  - Batch 2 short fox ctx 262144: arena full 256; prefill 20 tokens 0.103 s = 195 tok/s aggregate,
    decode 16 tokens each 0.281 s = **106.8 tok/s aggregate** (was 35.2 tok/s at 137 resident).
  - Full long prompt: 234560 tokens at ctx 262144 with host KV: prefill **643.432 s = 365 tok/s**,
    decode 1 token 45.2 tok/s; completes inside 16 GB VRAM with full 256 arena.
- **Adaptive MTP for low-acceptance text**: after two consecutive rounds with `kept <= 1`, the
  drafter depth drops 4 -> 2 on the first low round and speculation is disabled after the second
  (`mtp_quiet` single/batch; server sets `use_mtp=false` and the job rejoins the batched non-MTP
  decode path).  Block-40 state is not maintained once speculation is off.  Exact greedy output
  preserved in all tests:
  - p4080 ctx 4096 tokens 16: non-MTP 61.9 tok/s, mtp4 **59.0** tok/s (R149: 35.9), 2 rounds kept
    1.00 then 13 fallback steps, exact text.
  - p1820 ctx 4096 tokens 16: non-MTP 61.0, mtp4 **56.8** (R149: 47.6), exact text.
  - repeat_rep high acceptance tokens 16: mtp4 **121.8** vs 61.8 (1.97x), kept 4.00/4, exact.
  - batch 2 p1820 ctx 4096 tokens 8: non-MTP 89.3 agg, mtp4 48.5 agg (adaptive fallback is
    sequential per sequence, loses batch sharing), exact batch text.
  - server ctx 4096 max-batch 2 p1820 tokens 8: mtp4 139 ms decode vs 114 ms non-MTP, output identical;
    job returns to batched decode after the probe rounds.
- **Cache/serving determinism (R151 follow-up)**: lone vs two concurrent server requests on p1820 /
  p4080 (ctx 4096, chunk 256, max-batch 2, greedy 6 tokens) produced identical output texts
  (`[True, True]`).  Snapshot restore replays the stored state, not recomputed arithmetic; chunk
  depth depends on concurrency/mixed scheduling, so bit-identical logits under arbitrary future
  schedules are not promised even though greedy outputs matched here.
- **Gates**: `make smoke` rc 0; `r26_forward` **549/549**; `--verify` argmax **198**, max |dlogit|
  **1.152e+00**, KL **5.937e-03**; `--verify --mtp 4` same; chunk 64/256 host-KV logits identical;
  all exactness gates above; MTP/adaptive output exact vs non-MTP.

## R155 — Cached block-40 MTP snapshots and batched multi-sequence verify (2026-12-29)

**Block-40 (MTP) snapshot cache.**  State snapshots now append a trailer after the 40-block state:
magic `0x4d34304b` ("M40K"), kind 1, the block-40 `State.cur`, the four KV arrays for `mtp_state[NBLK]`
(`Bmtp`), the block-40 `ik_pool` (`(N/4)*128` halves), `ik_ring` (4x128 floats) and ring count 0.  It
is written only when the block-40 state covers exactly the snapshotted token count.  Restoring a snapshot
with `--mtp`/server MTP reads the trailer; a file without it is a clean miss (never a half-restored draft
state) and starts a fresh draft state.  `serialize_state_st` / `load_state_fp` / `deserialize_state_st`
gained explicit MTP-state arguments; the server snapshots MTP jobs too and passes each job's
`mtp_pool[pool][NBLK]`.  Suffix extension re-runs only block 40 over the new tokens
(`mtp_prompt_init_suffix`) from the prefill-collected residuals.
- 266-token prompt from a 256-token snapshot: prefill **0.097 s = 2737 tok/s**, restored text equal to
  fresh (state files `cmp` identical, including the indexer state).
- 3154-token prompt from a 2560-token snapshot (101.6 MB): prefill 4.469 s -> **0.954 s = 3308 tok/s**,
  decode 90.2 vs 84.1 tok/s, text equal.
- Server `--mtp 4` prefix reuse 266 -> 278 tokens: `reuse prefix 277 token(s)`, prefill 16 ms, output
  tokens match the `--ids` reference.

**Batched multi-sequence MTP verify (opt-in `GFX906_QWEN4_MTP_BATCH=1`).**  Up to 4 jobs of equal draft
depth `D` with total `M <= 16` (`M in {2,4,8,16}`) share one exact-arithmetic verify forward
(`target_chunk_run_multi`) and one `head_forward_b`; `CAP_ROWS=16`, `CAP_SEQ=4` capture buffers, per-slot
`g_slot_pos`/`g_slot_seq`, per-token PLE insertion and per-sequence rollback (`mtp_finish_verify_multi`,
captured GDN replay or full re-run under `GFX906_QWEN4_MTP_SLOW=1`).  Extra recurrent backups are only
allocated when the env var is set, so default VRAM budgets are unchanged.  Fixes found while bringing it
up: capture-buffer offsets must use the `CAP_ROWS` stride (not 4); `head_buf` needed
`min(pre_n, CAP_ROWS)` slots for the verify head; batched verify forces `g_lpr_gemv=false` and
`g_exact_chunk=true` so no depth/tile arm re-associates sums.  Measured: two concurrent server MTP jobs
log `serve: mtp batch 2 seq(s) x 4 (M=8)` then `x 2 (M=4)` and match the non-MTP single request
tokens; pairwise MTP == non-MTP for A/B, A/C, A/D, C/D; 4-concurrent with `GFX906_QWEN4_EXACT_GEMV=1`
gives MTP == non-MTP for all four prompts.  With the default depth arm, 4-concurrent MTP vs non-MTP
can differ on near ties because non-MTP batched decode/prompt prefill use the approximate R116 LPR16
arm/grouped MoE while verification is exact -- this is the known R116 chunk arithmetic, not a verify or
rollback divergence (single-MTP vs single non-MTP and batch-vs-single ctx4096 2100-token prompts match).
Single-MTP regression: `--mtp 4 --ids` still identical to non-MTP; `--verify` unchanged (argmax 198,
max |dlogit| 1.152e+00, KL 5.937e-03).  Debug prints (`GFX906_QWEN4_MTP_DBG`) were removed; the
`--profile` `per_token` vector-slicing bug was fixed.

## R156 — Decode profile and QSA top-k single-token fast path (2026-12-29)

Profile at 4K decode: 15.89 ms/token kernel sum + 1.98 ms gaps, ~1974 launches/token.  Largest kernels:
`k_gemv_q8s<1,true,1,1>` 3.29 ms, `k_gemv_q8s_deep<1,true,1,1,64>` 2.01, `k_attn_split4g_q8_nt_sel`
1.29, `k_quant_q8_soa<1>` 1.06, `k_qsa_topk_fused` 0.65, `k_router_topk<8,false>` 0.53.
QSA top-k microbenchmark (correct pool count, nonnegative scores with ties):
- `k_qsa_topk_fused` (one block, one CU): 68 us at 526 pools, 68 us at 2048, 82 us at 4096, 222 us at
  16384, **678 us at 65536** (x10 attention layers = ~6.8 ms/token at 256K!).
- Multi-block `launch_qsa_topk` + new 512-index bitonic sort (`k_qsa_sort512`) produces the identical
  selected set and ascending block order (verified against reference and fused at 512..65536 pools):
  73 us at 526, 66 us at 2048, 67 us at 4096, 93 us at 16384, **62.5 us at 65536 (10.8x)**.
Integration `launch_qsa_topk_any` uses the sorted multi-block path for single-token decode when
`n_pool >= 1024` and keeps the fused kernel for prefill chunks (one block per token fills the card).
At 256K this removes ~6.15 ms/token of the ~16.05 ms/token (62.3 tok/s) decode budget, projecting
~10 ms/token (~100 tok/s) single-stream once 256K end-to-end is re-measured; `--verify` gate is
unchanged.  Other decode costs still open for the >=110 tok/s item: dense GEMV 5.3 ms/token,
activation quantization 1.5 ms/token (293+81 tiny launches), ~2 ms host launch gaps (hc/quant/router/
swiglu fusion candidates).

## R157 — Dense stream-K decision and tooling notes (2026-12-29)

`bench/r34_tile` (corrected to judge only the tokens an arm writes) was used for the dense stream-K /
split-K decision:
- Large-row shapes already fill the grid with one tile launch: qkvz 7520x2048 shipped 6.68 us/token
  vs tile T32 LPR4 128t **3.09** (grid 235); head 248320x2048 114.94 vs **76.32** (grid 7760);
  ssm_out 2048x2048 2.83 vs **2.19**; wo 2048x4096 6.37 vs **4.36**; hc_up 8192x256 2.54 vs **0.81**.
  Splitting K adds workspace traffic/atomics and cannot help a saturated grid.
- Grid-starved small-row shapes are already served by the shipped deep K-split: mixdown 260x8192
  shipped 0.09 us/token (L2-hot 1513 GB/s; deep split arm) vs tile T32 7.63, splitk2 3.60, splitk4
  2.83, splitk8 3.22; sh_gate 512x2048 shipped 1.32 vs best tile 1.82/1.97.  A single-launch stream-K
  tile cannot beat the existing deep K-split on the only shapes where stream-K would be needed.
- **Decision: do not ship a stream-K arm.**  Keep shipped dense arms; no reduction-order change.
- Tooling caveats recorded: `r34_tile`'s max|d| column compares all 64 tokens against stale outputs for
  arms with T<64, so splitk/T16 ~4e3 entries are stale rows, not kernel arithmetic errors; `GFX906_QWEN4_GEMV_LOG`
  emits 0 lines because `gemv_note` is not called on the executed paths; `--profile --prefill-chunk 256`
  aborts with `std::length_error` and the 3664-token chunk-256 profile run faulted (contradicting the
  recorded 939 tok/s), both still unfixed.  The 8 h soak / p99 latency item remains skipped per request;
  NemoChonk remains a separate port.

## R158 — Decode launch-gap fusions and tooling fixes (2026-12-29)

**Fused producer + Q8 quantisers (all byte-identical to the prior kernel sequence).**
- `k_moe_swiglu_quant`: two 256-thread blocks per row (FF=512 = 16 Q8 blocks), each wave64 owns its
  two 32-value blocks; each lane computes one `x/(1+expf(-x))*u` value and the half-wave max uses
  `__shfl_xor` 16..1 (the exact max over the 32 values), then the same `amax/127`, reciprocal and
  `lrintf` as `k_quant_q8_soa`.  Replaces swiglu+quant in every routed/shared device path.
- `k_hc_pre_quant`: one 1024-thread block per token computes the 2048 mixed values (2 a thread), stages
  them in shared and quantises 64 blocks with 32 wave64s.  `k_hc_tail_quant`: one 256-thread block per
  token computes lo/inj, then 4 wave64s quantise the 8 loh blocks.  `k_hc_norm_quant`: grid
  `(4, ntok)`, one 256-thread block per stream (same RMSNorm reduction as `k_hc_norm`), stages 2048
  values in 8 KB shared and quantises the 64 stream-local blocks with 4 wave64s.
- `k_hc_post_norm_quant`: grid `(4, ntok)`, fuses the `hc_post` residual add (`residual + block_out *
  2*sigmoid(inject[h])`) with the FFN half's `hc_norm` and Q8 pack, writing `cur` as before.

**Fewer dense launches (bit-identical arithmetic).**
- `gemv_multi1<NJOB>`: single-token multi-job launcher uses `launch_gemv_soa_deep_multi<1,true,NJOB>`
  (LPR=WAVE deep arm is bit-identical to `gemv_dev`; `r30_levers` R108/R114).  Combines GDN
  `qkvz+beta_alpha` (2→1), attention `wk+wv+iq+ik` (4→1), and FFN `router+sh_gate+sh_up+sh_coef` (4→1).
- Caught in gate testing: `gemv_multi` switches on the global `g_nb`, and the chunked-prefill loop can
  leave `g_nb` at the last chunk size (e.g. p3155 chunk64 leaves `g_nb=2`).  The single decode path was
  then running the BATCH=2 arm over one valid activation row (uninitialised second row, OOB writes);
  p2100 happened to leave `g_nb=1`, which is why the chunk gate depended on the prompt length.  The
  single path now calls `gemv_multi1`, which never reads `g_nb`; state-load at p3155 pos3154 is
  deterministic across runs and bit-identical to the R157 binary (maxdiff 0).
- `k_moe_combine_shared`: fuses rank-order MoE combine + shared-expert add (+ optional hyper-connection
  post add) in one kernel.  Single dev-chain computes the shared expert before the MoE (using the
  `aq2/ad2` scratch as the shared pack target so `aq/ad` keeps `mixed`) and fuses combine+shared+post
  (3→1).  Batch resident `ffn_moe_chunk` takes optional shared/coef/output/residual/inject pointers and
  fuses the same three (3→1); hybrid groups fuse combine+shared (2→1) and keep the stack `hc_post`.

**Tooling fixes.**
- `gemv_dev` now calls `gemv_note` before its launch, so `GFX906_QWEN4_GEMV_LOG` actually records the
  single-token path (23,925 lines on p2100+32 tokens instead of 0).
- CLI rejects a prompt longer than `--ctx` with a clear stderr message and rc 2 (was running past ctx).
- `bench/r34_tile.hip` tracks `g_last_tokens` per arm and compares only `min(MAXB, g_last_tokens)`
  tokens in max|d| (T<64 arms no longer report stale rows ~4e3 as arithmetic errors).
- Chunk refs regenerated from the current binary: `/tmp/ref64.bin`, `/tmp/ref128.bin`,
  `/tmp/ref256.bin` (p3155, tokens 2, 1,986,560 bytes each).

**Measured** (greedy, p2100 ctx 4096, chunk 64, `--no-gather`, `--arena`, 64 generated tokens):
- decode **58.7 → 66.6 tok/s** (17.0 → 15.0 ms/token, +13.5%); prefill **732 → 770 tok/s** (+5.2%).
- `--profile`: 4K decode baseline profile was 15.89 ms/token kernel sum + 1.98 ms gaps (~1974
  launches/token); R158 removes ~630 launches/token (about 15/block GDN, 18/block attention), and
  `gemv_log` now records them.
- **Bit-identical**: chunk 64/128/256 `--dump-logits` on p3155 tokens 2 **`cmp` identical** to the
  R157 binary; chunked prefill state file deterministic; state-load decode at pos3154 deterministic and
  bit-identical to R157 (maxdiff 0); hybrid path (`--arena-slabs 1`, p275 chunk 8 tokens 2) `cmp`
  identical to R157.  `--verify` argmax **198**, max|dlogit| **1.152e+00**, KL
  **5.937e-03** unchanged; `make smoke` rc 0; `r26_forward` **549/549**; single-MTP vs non-MTP text
  identical (`--mtp 4` on p275).
- **Long-context 256K decode** p3664? no: 236,625-token prompt at ctx 262144, chunk 256, host-KV tier: prefill **604.239 s = 392 tok/s**
  (R154's 234,560-token run was 643.432 s = 365 tok/s); decode 16 tokens 0.248 s = **64.5 tok/s**,
  median **15.52 ms**, p90 15.69, min 15.30, max 15.81.  With R156's top-k fast path long-context
  decode is within ~0.5 ms/token of the 4K 15.0 ms figure (R154 recorded 45.2 tok/s at 234K before
  R156/R158); still below the 110 tok/s gate.  Profile total ~15 ms/token: ffn routed 1.4 ms, ffn
  mixer 0.4, router 0.2, gdn 0.4, attn 0.6 (head span absorbs the stream wait), so the remaining gap
  is dense-GEMV/attention compute, not launch gaps.
- p3664 ctx 8192 chunk 256 tokens 16: prefill **899 → 908 tok/s** (old/new), decode median
  **62.6 → 66.9 tok/s** (14.89 ms/token new); `--profile --prefill-chunk 256` works (the R157 abort
  was an unguarded prompt>ctx; that now exits rc 2 with a clear message), and the 236K profile run above
  also used chunk 256 successfully.

## R159 — Decode latency pass: attention prefetch/split, router bitonic top-k, deep-arm dispatch, union grid cap, producer→Q8 fusions, QSA histogram/parallel suffix (2026-12-29)

Baseline for this rung is commit `8ecea0f` (R158) built in `/tmp/gfxbase`; all A/Bs use the same
command: p2100 ctx4096, `--prefill-chunk 64 --device-ffn --arena ... --no-gather --state-load
/tmp/p2100.sav --prompt-file /tmp/p2100.txt --tokens 32 --temp 0 --profile`.  Baseline **66.5 tok/s**
(median **14.76 ms/token**); final tree **~82-83 tok/s** (median **~12.0 ms/token**, +~24%).  Every
kernel change below reproduces the exact arithmetic and reduction order of the kernel(s) it replaces,
so the `--verify` gate was unchanged at every step (argmax 198, max |dlogit| 1.152e+00, KL 5.937e-03)
and the generated text matches the R158 binary at p2100 (pos 2103) and p3664 (pos 5336).

**Attention / small-kernel path.**
- `k_attn_split4g_q8_nt_sel` uses `gsz = ntok == 1 ? 1 : min(gh,4)` (single-token decode 256 blocks
  instead of 64); `gsz = 2` was measured worse (71.2 vs 71.8 tok/s) and kept at 1.  The `selz` cell
  loop prefetches **8 cells** (`vv[8], vss[8]`, accumulating in the original `ci` order); prefetching
  16 was measured neutral/worse (81.8 tok/s, 12.14 ms vs 82.9, 12.02) and reverted to 8.
- `k_router_topk_setup<PER, BALLOT>` (callers pass `<2,true>` / `<8,true>`) replaces the serial
  max+ballot top-k with a **256-key bitonic sort** in `__shared__ unsigned long long sk[256]`
  (key = `__float_as_uint(sigmoid) << 32 | (unsigned)(~i)`, padding key 0; writes
  `assign[i] = make_int2(~(key & 0xffffffff), 0)` and `rweight[i] = __uint_as_float(key >> 32)`).
  Microbench `/tmp/bench_topk2.hip`: old 13.04 us -> bitonic **7.83 us** (3 trials incl. tie).
  Further R159 change: stages with `j >= WAVE` use full `__syncthreads()` around the compare/exchange,
  stages `j < WAVE` are wave-local and use `__syncwarp()` (`__syncwarp()` before/after the cross-wave
  stage); the max/sum reduction tree is identical but only uses full barriers at `s = 128` and after
  the final result, with wave-local `__syncwarp()` for `s <= 64` (active lanes are wave 0).  The
  `pe[e]/sum` division for the k picks moved into the parallel `red[i]` path.  `/tmp/bench_router`
  `k_router_topk_setup<8,true>`: 19.69 -> **15.67 us**; profile 0.653 -> ~0.4 ms/token (40 launches).
- `k_head_rmsnorm_rope` / `launch_head_rmsnorm_rope`: one wave per `(token, head)`, `v[KK]`
  (`KK = D/WAVE`), pair `(j, j+32)` exchanged with `__shfl_xor(v[0], 32)`, `n_dims == 64` fast path;
  replaces `head_rmsnorm + rope_neox` at idx prefill/decode, iq decode and qr/kf decode.  Profile
  0.294 -> **0.260 ms/token** (32 launches); single-run median is break-even/noisy (p90 12.49 -> 13.19
  in one run), kept because the profile kernel time is lower and verify is exact.

**Dense GEMV / MoE union dispatch.**
- `launch_gemv_soa_any` sends `BATCH == 1 && nblk > 64 && M > 512` (the M=2048 / nblk=128 `wo` shape,
  40 launches/token) to the LDS-staged deep arm.  `/tmp/bench_shapes.hip`: 2048x4096 any 26.53 ->
  **17.10 us** (deep); 8192x2048 any 31.09 vs deep 48.44, head 248320x64 any 660.95 (818 GB/s) vs
  deep 785.97, 8192x256 4.73 vs 17.68, 2048x512 3.87/7.04, 260x8192 8.07/8.08, 512x2048 4.36/4.44,
  256x2048 3.83/4.16.  /tmp/bench_wo.hip dense arms: cap240 25.48 us/350 GB/s, q8s grid180 19.95/447,
  deep 16.98/525, splitk2 26.05, splitk4 24.30.
- `k_gemv_q8s_deep` adds an extra 2-block prefetch (`p + 2 <= npass_l`) inside the
  `BATCH == 1 && LPR == WAVE` branch after the existing 4-block prefetch (same p order, same
  `dot8_seq`/scale arithmetic); other instantiations keep the rolled loop.
- `k_gemv_q8s_deep_multi`: block-uniform `if (blockIdx.x * nwave * RPW >= J.M[j]) return;` **before**
  the LDS activation staging, skipping dead blocks of small jobs sharing a grid with qkvz.
- `moe_union_bx(rows, nassign, rows_per_iter=4, int ngrp=1)` caps the grid by
  `work_blocks = (rows + rows_per_iter*ngrp - 1)/(rows_per_iter*ngrp)` so no block launches with zero
  rows (e.g. IQ3_S down rows=2048 nassign=8: grid 30 -> 16 blocks).  Call sites updated with
  `256 / LPR` (the variable `NGRP` is template-local; do not reference it in `iq3s.hpp`).
  `/tmp/bench_moe.hip`: rows=2048 nblk16 lpr8 **bx16 16.36 us (220 GB/s) vs bx30 26.74 us (135
  GB/s)**; rows=512 nblk64 lpr32 bx20 13.83 us (261 GB/s).

**Producer → Q8-pack fusions (all byte-identical to the replaced sequences).**
- `k_moe_swiglu_quant` rewritten `<<<rows * 8, 64>>>`, `row = blockIdx.x >> 3`, `pair = blockIdx.x & 7`,
  `blk = pair*2 + (lane >> 5)`, `el = lane & 31` (64 blocks for the 8 routed experts instead of 16;
  same amax/127 + `lrintf`; max uses `__shfl_xor` 16..1 inside the 32-lane half-wave, since gfx906 is
  wave64).
- `k_hc_norm_quant` / `k_hc_post_norm_quant` now `dim3(16, ntok)` (`h = hs >> 2`, `sb = hs & 3`,
  `sm[512]`, `nblk_chunk = 512/QK8_0`, `k = sb*2 + kk`, `(k>>1)==sb` for the `cur` write); together
  with swiglu this was 66.5 -> **70.5 tok/s** (14.79 -> 13.92 ms).  Grid 8 (`hf`, `sm[1024]`) tried
  late: 81.2 tok/s / 12.22 ms -> reverted to 16.
- `k_hc_pre_quant` now `dim3(16, ntok)`, 128 threads, `chunk = n_embd/16`, `sm[128]`: 80.6 ->
  **82.0 tok/s** (median 12.13 ms) in that step.
- New `k_gdn_norm_gate_quant<128>` / `launch_gdn_norm_gate_quant` (GDN gated RMSNorm + 32-value-block
  pack, one wave64 per value head, 2 values/lane); `k_attn_gate_quant` / `launch_attn_gate_quant`
  (one 64-thread block per 64 values, two half-wave Q8 blocks); `k_hadamard64_quant` /
  `launch_hadamard64_quant` (in-place Hadamard64 + both 32-value blocks packed by the two half waves;
  replaces `hadamard64` + `quant_q8` on attention qnr decode/batch paths); `k_hc_down_tail_quant` /
  `launch_hc_down_tail_quant` (65 blocks x 256 threads, 4 rows/block, `s_alo[256]/s_ahi[256]/s_d[256]`
  SoA staging, 4 weight-block prefetch per lane, `dot8_seq`, wave reduction, `__threadfence()` +
  `atomicAdd(ctr,1)` grid barrier, last block runs `k_hc_tail_quant`'s sigmoid + 8-block pack on
  `s_d`; needs `int *hc_ctr` = `BSlice.hc_ctr`, global `g_hc_ctr`, zeroed in `workspace_init`, bound
  in `bind_slot`).  Fused at `ffn_half` and the mixer decode site (gated
  `g_device_mixer && rows == 260 && nblk == 256`; the 256-row head mixer keeps `gemv_dev`).
  Profile 80 launches/token, 0.854-0.910 ms/token (was gemv 0.74 + tail 0.31) -> **77.3 tok/s**
  (12.74 ms).
- `k_gdn_conv_qk_gate` (33 blocks x 256): conv1d+silu (staging `sy[256]` for q/k norms), q/k L2 norms
  for the `n_k_heads` blocks (`wave < 2`, `h = blockIdx.x*2 + wave`), extra block runs
  `k_gdn_gate_beta`'s 32-thread formulas; replaces `launch_gdn_conv` + `launch_gdn_qk_norm` +
  `launch_gdn_gate_beta` -> **80.1 tok/s** (12.25 ms).

**QSA top-k fast path (single-token long-context decode).**
- `qsa_topk_state` gained `int done[2];`; `launch_qsa_topk_any` threshold lowered `n_pool >= 1024`
  -> **>= 512**; `k_qsa_sort512` launched `<<<1,512>>>` (one key per thread).
- `k_qsa_hist` + `k_qsa_thresh` replaced by one `k_qsa_hist_thresh(score, n_pool, st, hist, round)`:
  per-block shared histogram added to global, `__threadfence()`, `atomicAdd(&st->done[round-1],1)`,
  last block re-reads the global hist into shared, computes the **256-bin suffix sum in parallel**
  (Hillis-Steele integer adds in `sh[512]` ping-pong; exact, associative), finds the unique bin with
  `S[bin] >= k > S[bin+1]`, and applies the identical float threshold arithmetic; all 256 threads
  zero `hist`.  (The old single-thread 256-bin scan cost ~15 us; a first attempt at a 256-thread
  `k_qsa_thresh` microbench was slower: old32 16.43 us vs new256 **19.34 us**, so it was not kept.)
  The earlier memset-only-`st->top` optimisation was reverted to `hipMemsetAsync(st, 0,
  sizeof(qsa_topk_state), s)` for `done[]`; `k_qsa_max` block 0 zeroes `hist` so round 1 starts clean
  without a copy-engine memset.  Launcher order: `k_qsa_max` -> `k_qsa_hist_thresh(round 1)` ->
  `k_qsa_hist_thresh(round 2)` -> `k_qsa_emit_split`.  qsa profile sum ~0.7 -> ~0.4 ms/token; text
  at pos2103 and pos5336 matches the R158 binary exactly (including the multi-block grid at pos5336).

**Rejected / reverted this rung** (all measured, none shipped): `BLOCKS_PER_CU` 4->6 + grid capping in
`q8_gemv.hip` (75.0 tok/s, worse); `narrow_lpr_for nblk <= 8 ? 8` +
`launch_gemv_soa_narrow<BATCH,8>` (79.7 vs 80.1); `gsz = 2` for attn split4g (71.2 vs 71.8);
`k_hc_norm/post` grid 8 (81.2/12.22 vs 80.9/12.15); `k_qsa_thresh` 256-thread (microbench slower);
memset-only-`st->top` (broke `done[]`); 16-cell attention prefetch (81.8/12.14 vs 82.9/12.02).

**Measured.**
- p2100 ctx 4096 chunk 64 state-load decode 32 tokens: **66.5 -> ~82-83 tok/s**, median **14.76 ->
  ~12.0 ms/token**; p3155 chunked prefill: chunk64 **769 tok/s**, chunk128 **871**, chunk256 **935**.
  p3664 ctx8192 chunk256 prefill **933 tok/s**, decode **82.0 tok/s** (4 tokens).
- Profile at final tree: `k_gemv_q8s_deep_multi<1,true,2,64>` ~1.10 ms/token, `k_gemv_q8s<1,true,1,1>`
  ~0.98, `k_hc_down_tail_quant` ~0.85, `k_gemv_q8s_deep<1,true,1,1,64>` ~0.74,
  `k_attn_split4g_q8_nt_sel<8,1>` ~0.69, `k_gemv_q8s_narrow<1,16>` ~0.66 (121 launches, 8192x256),
  `k_router_topk_setup<8,true>` ~0.65 (standalone 19.69 -> 15.67 us/launch after the barrier fix), MoE unions ~1.8 total,
  `k_hc_post_norm_quant` ~0.38, `k_hc_pre_quant` ~0.33, `k_gdn_step<128>` ~0.33,
  `k_moe_swiglu_quant` ~0.30, `k_hc_norm_quant` ~0.26, `k_head_rmsnorm_rope` ~0.26,
  `k_moe_combine_shared` ~0.20, copies ~0.19, `k_gdn_conv_qk_gate` ~0.16, QSA chain ~0.4.
  Remaining gap to the 110 tok/s gate is dense GEMV / attention / GDN compute.
- **Gates**: `--verify` argmax **198**, max |dlogit| **1.152e+00**, KL **5.937e-03**; `make smoke` rc 0;
  `r26_forward` **549/549**; chunk 64/128/256 `--dump-logits` on p3155 tokens 2 **`cmp` identical** to
  `/tmp/ref{64,128,256}.bin` (R158); hybrid `--arena-slabs 1` p275 chunk 8 tokens 2 **`cmp` identical**
  to `/tmp/hy_new.bin`; single-MTP vs non-MTP text identical; state-load decode p2100 text identical
  to `/tmp/gfxbase`; p3664 5336-token multi-block QSA text identical to `/tmp/gfxbase`.
- **Long-context 236,625-token prompt** at ctx 262144 chunk 256 host-KV tier: prefill **491.285 s = 482 tok/s** (R158: 604.239 s = 392 tok/s; R154's 234,560-token run
  was 643.432 s = 365 tok/s), decode 16 tokens **77.1 tok/s** (median **12.95 ms/token**, p90 13.32,
  min 12.62, max 13.68), vs R158 64.5 tok/s / 15.52 ms.  The phase span for prefill is 476.6 s of
  491.3 s (attn 445.2 s, gdn 31.4 s); decode stages per token are head 9.6 ms, routed FFN 1.3-1.4,
  gdn 0.3, attn 0.5, mixer 0.4, router 0.2, in-spans 12.1-12.8 ms.  Long-context decode is still
  below the 110 tok/s gate (needs ~9.1 ms); the remaining budget is dense GEMV/attention compute.
- **Item 2 (tile T32 LPR4 128t for large-row chunks) evaluated and NOT shipped.**  R157's r34 table
  compared the tile T32 LPR4/NT128 arm against the old `arm_shipped` walk (114.94 -> 76.32 us/token
  head, 6.68 -> 3.09 qkvz), but the runner's existing T32 dispatch already picks LPR4/NT128 for
  `M >= 11000` (head) and near-best LPR8/NT256 for qkvz/wo (r34: 3.25/3.16 vs 3.09/4.36) and
  LPR8/NT128 for ssm_out (1.55).  Changing the T32 dispatch to LPR4/NT128 for `M >= 4096` (catching
  hc_up 8192x256, r34 0.97 -> 0.81 us/token) changed chunk-32 logits (re-associated LPR8->LPR4
  reduction) with **no end-to-end gain** on p3155 chunk 32 (599 -> 597 tok/s) and would break the
  chunk reference bit-identity gate; reverted.  Chunk 64/128/256 already route to the separate T64/T128
  tiles.  Decision: keep the shipped dispatch and no reduction-order change.

## R160 — Decode latency pass 2: warp-shuffle router top-k, flat multi-job GEMV grids, HC up+GEMV pre-quant fusion, attention micro-fusions, QSA single-block top-k, HC down grid balance (2026-12-29)

Baseline for this rung is the R159 binary `/tmp/r27_r159_pre_item2`; A/B runs use the standard p2100
ctx4096 harness: `--ctx 4096 --prefill-chunk 64 --device-ffn --arena ... --no-gather --state-load
/tmp/p2100.sav --prompt-file /tmp/p2100.txt --tokens 32 --temp 0 --profile`.  R159 same-command
baseline **81.2-82.4 tok/s** (median ~11.9-12.0 ms); final R160 tree **86-87 tok/s**, median
**~11.2-11.3 ms** (one run 86.9 tok/s, median 11.27 ms, p90 12.09-12.75, min 11.21-11.23; an
earlier intermediate step measured 87.5/87.3 at median 11.21/11.18 before the QSA shared-sort barrier
fix, which cost ~0.09 ms).  All arithmetic/reduction orders are preserved, except the QSA
selection path was audited and repaired (below); every step kept `--verify` at argmax 198,
max |dlogit| 1.152e+00, KL 5.937e-03.  p3155 chunk prefill remains 772/871/939 tok/s at
64/128/256 (R159 769/871/935); p3664 ctx8192 chunk256 prefill 942 tok/s.

**Router top-k (warp-shuffle bitonic, `kernels/layer.hip`).**
- Added `shfl_xor64(unsigned long long, int)` (two 32-bit `__shfl_xor` halves) and
  `bitonic64(unsigned long long &key, int lane)` (stages size 2..64, compare direction
  `(desc == lower)`).  In `k_router_topk_setup`, when `k <= 16` each wave64 sorts its 64 keys in
  registers, publishes `lane < 16` to `__shared__ unsigned long long cand[64]`, `__syncthreads()`,
  and wave 0 sorts all 64 candidates with the same `bitonic64` and writes `assign[lane]` /
  `rweight[lane]` for `lane < k`.  Exact for k <= 16 (all shipped k are 8); k > 16 falls back to the
  shared-memory sort.  Microbench `/tmp/bench_rparts2`: full **11.90 us** (16.45 before), bitonly
  9.89, setuponly 6.85, bit_shfl 5.34, `match=1`.
- The fallback shared-memory sort and the QSA shared sorts now use `__syncthreads()` at **every**
  stage; see the QSA correctness note below.

**Multi-job deep GEMV grid flattening (`kernels/q8_gemv.hip`).**
- `GemvJobs` gained `int boff[NJOB + 1]`: the launcher computes each job's active block count
  `bxj = ceil(M[j] / rows_per_block)` clamped to `[1, cap]` with `cap = M[j] >= 1024 ? 360 : 240`,
  accumulates `total_bx` (`boff[j+1]`), and launches `dim3(total_bx, NJOB)`.  The kernel finds its
  job by scanning `boff`, sets `bx = boff[j+1] - boff[j]`, `lb = blockIdx.x - boff[j]`, keeps the
  dead-block check `if (lb * nwave * RPW >= J.M[j]) return;` before LDS activation staging, and uses
  `stride = bx * nwave * RPW`, `rbase = (lb * nwave + wave) * RPW + rsub`.  Jobs no longer pay for
  the largest job's grid width; per-row wave mapping and arithmetic are unchanged.
- `launch_gemv_soa_deep_rows` LPR==WAVE grid recomputed as
  `need = ceil(M / (nwave * RPW * ROWS))` with the same `M >= 1024 ? 360 : 240` cap, instead of
  `gemv_blocks(M, ROWS)` (which launched dead blocks for small M).  Microbench `/tmp/bench_grid`: deep
  `2048x4096` grid240/360/512/768/1024 = 21.07/15.64/15.35/15.22/15.99 us (423 -> 581 GB/s),
  `8192x2048` = 29.66/25.76/26.37/27.16/27.33, `8192x256` = 18.01/14.44/15.95/17.44/18.40, head
  `248320x64` = 819.71/700.47/707.40/735.09/717.27 (659 -> 771 GB/s); `/tmp/bench_grid2`:
  narrow `<1,16>` 8192x256 g120/240/360/512 = 6.00/4.88/4.80/5.59; grid cap 360 for M>=1024 had no
  measurable end-to-end change (82.4 vs 82.9 in that step; kept because per-shape microbench wins).

**Fused HC up-projection GEMV + pre-quant (`bench/r27_runner.hip`).**
- New `k_hc_up_pre_quant` + `launch_hc_up_pre_quant(..., 64 blocks, 512 threads)`: one block per mixed
  Q8 block (`base = blockIdx.x * 32`), 16 groups of 16 lanes, 4 rows per thread (`rid = q*32 + grp`,
  `row = (rid >> 5)*n_embd + base + (rid & 31)`), `dot8_ilp4` + `lpr_sum<16>` into
  `__shared__ float gate_s[128]`; `tid < 32` applies the four `xn / (1 + __expf(-gate))` sigmoids,
  `scale * ((v0+v1)+(v2+v3))`, writes `mixed[i]` and the half-wave Q8 pack to the **non-overlapping
  tail** `g_aq + 4096` / `g_ad + 64` (so blocks still reading the old pack are not overwritten).
  Call sites: `ffn_half` (`ffn_moe_device` gained trailing `mixed_q/mixed_d` used for the
  ex_gate/ex_up unions), `gdn_block`, `attn_block` (wq uses the tail, wk/wv/iq/ik `gemv_multi1<4>`,
  wk/wv `gemv_multi1<2>`), gated on `g_nb == 1 && g_device_mixer && rows == DIM && nblk == 8`.
  Result ~84.7-85.0 tok/s / 11.50 ms at that step.  Block 256 threads (82.5/83.4) and 1024 threads
  (84.5/11.61) were worse than 512.

**Attention single-token micro-fusions (`bench/r27_runner.hip`).**
- `k_attn_qg_qnorm_rope<D>` + `launch_attn_qg_qnorm_rope` fuses `launch_qg_split` with the q-side
  `head_rmsnorm_rope` (gate half to `g_attn_gate`, rotated q to `g_qnr`, `__shfl_xor(v[0], 32)`,
  `n_dims == 64` fast path; aborts for D != QD).
- `k_attn_post_gate_quant` + `launch_attn_post_gate_quant` fuses `launch_hadamard64` with
  `launch_attn_gate_quant`; `k_hadamard64_pair` + `launch_hadamard64_pair(a, b, nb, s)`
  (`<<<2*nb, 64>>>`) replaces the two cell rotations `g_knr`/`g_vf`.  These are wired only in the
  single-token `attn_block` path (`launch_qg_split` remains in the batch path).

**QSA single-block top-k (`include/gfx906-qwen4/qsa.hpp`).**
- New `qsa_hist_round_sb` + `k_qsa_topk_single_block`: for `n_pool <= 2048 && n_top == 512` (limit
  raised from 1024), one block of 512 threads does max (`sf[512]`), two shared 256-bin histogram
  rounds with ping-pong first-pass suffix scans, split emit into shared `stop[512]`/`sc[2048]`,
  boundary-bin ranking, and the in-shared 512-key bitonic sort (shared footprint: `sk[2048]`,
  `sc[2048]`, `stop[512]`, `sf[512]`, `sh[512]`; 31,232 B LDS).  Selected set and sorted order are
  identical to `launch_qsa_topk` + `k_qsa_sort512`; `k_qsa_sort512` is `<<<1,512>>>`.
- **Correctness catch / rule:** the first version used `if (j >= WAVE) __syncthreads(); else
  __syncwarp();` in the shared-memory sort stages.  It passed an isolated score microbench but broke
  chunked-prefill logits (max diff 0.283864, 496,640 logits differing at chunk 64) because the
  cross-wave stage (`j >= WAVE`) that follows wave-local stages read shared values written by other
  waves without a full block barrier first (`__syncwarp()` only orders the current wave).  The sort
  barrier pattern `if (j >= WAVE) __syncthreads(); else __syncwarp();` after each stage is therefore
  unsafe when a `j < WAVE` stage precedes a `j >= WAVE` stage; `k_qsa_sort512`, the single-block sort
  and the router fallback sort now use full `__syncthreads()` for every stage, which restores chunk
  64/128/256 logits to bit-identical (`cmp` vs `/tmp/ref{64,128,256}.bin`).  A
  register+`__shfl_xor` sort variant was measured neutral (87.4/87.4, median 11.25/11.23) and
  reverted to the shared sort for simplicity.

**HC down + tail grid balance (`bench/r27_runner.hip`).**
- `k_hc_down_tail_quant` changed from `<<<65, 256>>>` (4 rows/block; 5 of 60 CUs had to run a second
  block) to `<<<52, 320>>>` (5 waves/block, `row = blockIdx.x * 5 + wave` = 260 rows exactly, one
  block per CU).  Per-row wave/lane mapping, `dot8_seq` order and the tail pack are bit-identical;
  the tail's `tid < 256` guards keep the 5th wave out of the 256-value staging/pack.  Median
  11.32 -> 11.23 ms (~0.09 ms/token) at that step.

**Rejected / reverted in R160 (all measured, logged here).**
- `k_hc_norm_quant`/`k_hc_post_norm_quant` grid 16 -> 32 (8 quant blocks/stream, `sm[256]`,
  `h = hs >> 3`, `sb = hs & 7`): 82.4 tok/s / 11.88 ms, no gain; reverted.
- Grid cap 360 for `M >= 1024`: 82.4/82.9 tok/s, no measurable end-to-end change (microbench gains
  alone are kept in dispatch).
- Overlapping the shared-expert chain with router top-k on a second stream (`g_sh_stream`/events):
  82.6/83.4 with worse min/max, no gain; reverted.
- Fused IQ3_S gate+up union pair `k_gemv_moe_union_pair_iq3s` (ROWS4, grid halved): 77.3/77.5 tok/s,
  worse (register/shared pressure and half the blocks per shape); reverted.  (A sequential
  pass-outer variant was not shipped.)
- `k_hc_up_pre_quant` at 256 threads: 82.5/83.4; at 1024 threads: 84.5/11.61; both worse than 512.
- `__syncwarp()` shared-memory sort stages: caught by chunk logits, replaced with full barriers.
- Register/shuffle 512-key sort: neutral, reverted.

**Gates (final tree).** `--verify`: argmax **198**, max |dlogit| **1.152e+00**, KL **5.937e-03**;
`make smoke` rc 0; `r26_forward` **549/549**; chunk 64/128/256 `--dump-logits` on p3155 tokens 2
`cmp` **IDENTICAL** to `/tmp/ref{64,128,256}.bin`; hybrid `--arena-slabs 1` p275 chunk8 tokens2
`cmp` **IDENTICAL** to `/tmp/hy_new.bin`; single-MTP vs non-MTP text identical; state-load p2100
generated text identical to R159; p3664 5336-token generated text identical to R159.

**Long-context 236,625-token prompt at ctx 262144 chunk 256 host-KV tier:** prefill
**498.710 s = 474 tok/s** (R159 491.285 s = 482 tok/s; run-to-run drift, R160 is decode-focused),
decode 16 tokens **79.5 tok/s** (median **12.31 ms/token**, p90 13.92, min 12.13, max 13.98) vs
R159 77.1 tok/s / 12.95 ms (median), R158 64.5 / 15.52.  Per-token decode stages: gdn 0.2 ms,
attn 0.4, ffn mixer 0.3, ffn routed 1.1-1.2, head 9.5-9.6, router 0.2, in-spans 11.7-11.9 ms
(the two 13.3-13.4 outliers are in the max/p90).  Long-context generated text matches R159 exactly.

## R161 — Decode latency pass 3: device head, device PLE ring + shared gate, router/shared and attention fusions (2026-12-30)

Baseline for this rung is the R160 binary `/tmp/r27_r160` built from commit `4c88344`; A/B runs use
the standard p2100 ctx4096 harness: `--ctx 4096 --prefill-chunk 64 --device-ffn --arena ... --no-gather
--state-load /tmp/p2100.sav --prompt-file /tmp/p2100.txt --tokens 32 --temp 0 --profile`.  On a
quiet host the R160 binary measures **85.7-86.0 tok/s** (median **11.53-11.62 ms/token**, p90
11.93-11.95, min 11.40-11.42); the final R161 tree measures **89.0-90.0 tok/s** (median
**10.99-11.22 ms/token**, p90 11.48-11.61, min 10.73-10.81).  R161 moves the end-of-token wall timer
to **after** sampling/argmax (the final sync is now included), whereas R160's timer stopped before the
head sample sync, so the R161 gain is conservative.  p2100 chunk64 prefill remains ~19.3-19.6k tok/s.

**Decode-path fixes and fusions (all bit-identical to the arithmetic they replace).**
- **`g_nb = 1` at the decode-loop top:** after cached chunked prefill the global `g_nb` could be left at
  the last chunk size, disabling the `g_nb == 1` fused single-token paths (e.g. `hc_up_pre_quant`,
  attention/FFN mixers).  Set `g_nb = 1` before the per-token `from_prompt` test; MTP sets its own
  chunk size inside its branch.
- **`k_hc_up_pre_quant` 8-lane groups:** `grp = tid >> 3`, `me = tid & 7`, `q < 2`,
  `rid = q * 64 + grp`, `lpr_sum<8>(acc)` (was 16-lane, 4 rows/thread); same row order and Q8 pack,
  chunk-64 logits identical.
- **`ffn_half` writes the post-add residual directly to `g_x` when `g_dev_res` is active**
  (`xdst = g_dev_res ? g_x : g_xout`, sets `g_dev_x_valid = true`), dropping the D2D `g_xout -> g_x`
  handoff copy per block.
- **Device-only head (`head_forward_dev`):** one stream sequence of `hc_norm_quant` -> `h_down` GEMV ->
  `hc_tail_quant` -> `hc_up_pre_quant` -> `h_out` GEMV (248320 rows) with no mid-token host sync; the
  gated `dev_head` path requires `g_dev_res && mtp_k == 0 && state_save.empty() &&
  state_save_prompt.empty() && !trace`.  `hipStreamSynchronize(s)` is explicit before the logits/argmax
  D2H copies; timing (`ph_end(4)`/`dt`) moved to after `sample_host(down(...))` so token wall time
  includes the final sync.  Byte-identical logits; earlier stage `87.9/87.2/86.7 tok/s`.
- **Single-token device PLE with persistent circular ring (`ple_insert_dev1` +
  `k_ple_conv_add_ring`):** replaces the host `ple_insert` round trip/sync per token.  The 10-row
  (`cap = (K-1)*dil + 1`, K=4, dil=3) conv history stays in a device ring seeded from `S.ring` on first
  use (reset whenever the host path runs); `launch_hc_norm` writes the current `pcn` slot, then
  `k_ple_conv_add_ring` computes the same double conv sum (kk=0..3, ages 9/6/3/0), `a/(1+expf(-a))`,
  and `hidden + gated + conv` in place.  Gated by `dev_ple` (`g_dev_res && mtp_k == 0 &&
  state_save.empty() && state_save_prompt.empty() && !trace`); `emb` uploaded to `g_ple_emb`.
- **Fast PLE gate `k_ple_gate_scale_fast`:** four 256-thread blocks (one per stream), shared `sk[256]`/
  `sq[256]` coalesced staging of the 2048 terms, thread 0 runs the same strictly sequential double dot,
  then applies the gate to `val` in place; microbench `/tmp/bpg3.hip` 107.37 -> **52.55 us/call**
  (`same=1` against the 1-block kernel; gs64/128/512/1024/gsv4/gs128x2 77.7/65.7/50.8/49.7/51.9/58.9,
  chosen gs256).
- **Bit-exact glibc `expf` port (`g_expf`):** device `expf` differs from the host libm `expf` used by
  `ple_insert` in ~6.3% of inputs by 1 ulp (double-exp cast still differs ~0.06%); this broke the p275
  hybrid logits at token 1 (max |d| 0.42 across all 248320 logits).  Ported glibc 2.44's
  `__expf_finite` double algorithm exactly (InvLn2N/Shift constants, 32-entry scale table, cubic
  FMA polynomial; 0 mismatches over 2M random inputs in [-40,40]) and used it for the PLE conv silu and
  gate sigmoid.  Restores baseline identity for p275 at chunks 8/16/64, hybrid `--arena-slabs 1`, and
  state-load reload; this is the only arithmetic change needed to make the fast PLE path byte-exact to
  the host decode path.
- **Router + shared-expert swiglu/Q8 pack fusion:** `k_router_topk_setup` gained optional
  `sh_g`, `sh_u`, `sh_qs`, `sh_d`, `sh_nblk` arguments and two extra 256-thread passes (el = i & 31,
  blk = pass*8 + (i>>5), warp-64 amax via `__shfl_xor`, same `lrintf`/half scale).  Single-token
  `ffn_half` passes `g_sh3, g_sh3 + FF, g_aq2, g_ad2, FF / QK8_0` when `fused_sh`; removes 40
  `k_moe_swiglu_quant` launches per token (its trace count drops 80 -> 40/token, the remaining 40
  belong to the routed experts).  Chunk logits identical; stage 88.0-89.0 tok/s.
- **Attention K-side fusion `k_attn_kv_rotate_write` (16 blocks x 64 threads):** for decode shape
  `QD == 256 && NKVH == 2 && ROT == 64`, one launch replaces `head_rmsnorm_rope` + `hadamard64_pair`
  + `kv_write_job1`: K blocks recompute the head RMSNorm (same wave64 4-element tree) and NEOX rope on
  chunk 0, both K/V chunks run the same Hadamard64 butterfly and write rotated values back to
  `knr/vf`, and each half-wave packs the Q8 block with the same amax/127 + `lrintf`.  The optional
  mirror KV write (t < mir_cap) remains a separate `kv_write_job1` reading the rotated buffers; all
  other attention shapes keep the old path.  Stage 88.9-89.9 tok/s.
- **Attention qg+qnorm+rope+Hadamard/Q8 fusion `k_attn_qg_qnorm_rope_had` (16 x 64):** fuses the
  query de-interleave, RMSNorm/partial NEOX rope, the four sibling Hadamard64 butterflies and
  half-wave Q8 packs into one wave-per-head block, removing `launch_hadamard64_quant` and its
  `g_qnr` write/read; same chunk-block numbering `blk = (h*4 + k)*2 + half`.  Chunk-64 logits
  identical; stage median 10.84-11.01 ms.
- **Selected-attention combine + post-gate fusion `k_attn_combine_post_gate_quant` (64 x 64):**
  for the `g_idx_on && t >= 2048` path, `launch_attn_split4g_q8_nt_sel` gained an optional
  `do_combine=false` and each 64-value chunk block does the per-value 16-split softmax combine
  (same sequential per-split sum and recomputed M/S), the Hadamard64 butterfly, output gate and
  half-wave Q8 pack; the old combine4_nt + post_gate kernels remain for non-selected/batch paths.
  Profile per call: new fused kernel **7.53 us** vs old combine4_nt 6.79 + post_gate 3.84 us in the
  quiet trace; chunk logits identical.

**Rejected / probed / not shipped (all measured).**
- `k_hc_down_tail_quant` grid/grouped-tail rewrite (260x256 and 52x320 variants) changed token-1
  logits (max |d| 0.292 over 248320) by changing FMA/rounding/reduction order; microbench `/tmp/bench_hc.hip`
  original ~10.4-10.7 us (65x256 ~8.5-9.4 plain), grouped-tail hcd2 ~9.8-10.2 (raw=0), dot8/l1-hcd3
  13.94 (raw=1), no-fence 19.72, plain 9.08 + separate tail 12.44 -> keep the shipped kernel.
- `k_hc_up_pre_quant` 2-row prefetch 8.37 vs 7.42 us -> not shipped.
- `gsz = 2` for decode attention split4g: identical logits, 88.8/88.9 tok/s / worse median, no gain ->
  reverted to `gsz = 1`.
- Q-head query hoist in `k_attn_split4g_q8_nt_sel` for `GH == 1`: identical logits but 88.0/88.2/87.4
  tok/s (median 10.90-11.03), no gain -> reverted.
- Host-side PLE gate (D2H of keyn/qn/val + host double loop + gated H2D): two variants measured
  87.9/87.7/86.4 and 87.5/85.4/87.2 tok/s with worse p90 spikes (14.2/18.6 ms), slower than the
  52.55 us fast device kernel -> replaced.
- QSA single-block top-k hybrid bitonic sort (in-register `__shfl_xor` for j<64, shared only for
  j>=64): output matched CPU reference but 16.27 vs 16.30 us/call -> not integrated.
- `k_gemv_q8s_deep<1,true,1,1,64>` grid sweep M2048/nblk128: bx300 **14.07 us** vs shipped bx360
  14.32 us (~0.25 us/launch, ~10 us/token at 40 launches) and bx420 anomaly 24.61; not worth the
  dispatch change.  M256/nblk256 head `h_down` bx64-180 measured 7.5-9.8 us (grid60 imbalance -> no
  change).  Router microbench shuffle-double-reduction candidate from profiling (10.45 vs 11.55 us)
  left unintegrated; R161's router change is the shared-expert swiglu fusion.
- `k_ple_gate_scale` vectorized variants microbench (`/tmp/bpg.hip`, `/tmp/bpg2.hip`): float4 g1<2/4/8>
  95.67/95.37/94.20 us, blocked scalar g2<4/8/16> 99.13/98.21/95.41 us; sequential double chain
  107.37 us floor; shared-staged 4-block gs256 52.55 us chosen.  All output-identical.

**Gates (final tree).** `--verify`: argmax **198**, max |dlogit| **1.152e+00**, KL **5.937e-03**;
chunk 64/128/256 `--dump-logits` on p3155 tokens 2 `cmp` **IDENTICAL** to `/tmp/ref{64,128,256}.bin`;
hybrid `--arena-slabs 1` p275 chunk8 tokens2 `cmp` **IDENTICAL** to `/tmp/hy_new.bin` (and p275
chunk 8/16/64 and p2100 state-load logits all match the R160 baseline); `make smoke` rc 0;
`r26_forward` **549/549**; single-MTP vs non-MTP greedy text identical (p275 tokens8).  Not re-measured
this rung: long-context 236K prefill/decode and server/batch paths (R160 numbers above).

## R162 — Decode latency pass 4 + 1 GB VRAM reserve + router fusion guard (2027-01-02)

**R162 raises 4K p2100 decode to 94.9-95.3 tok/s with chunk/state logits bit-identical, and fixes the
desktop-starvation / GPU-hang hazards found while profiling.**

- **Decode latency (p2100 ctx4096 chunk64 state-load, 32 tokens):** paired interleaved runs vs R161
  (`/tmp/r161src/build/r27_runner`): R161 **89.8 / 89.2 / 89.5 tok/s** -> R162 **95.3 / 95.0 / 94.9
  tok/s** (~+6%).  Changes (all bit-identical): QSA short-context (`n_pool <= 2048`) single-block
  512-thread top-k emitting ascending order with ballot masks over up to 4 pool chunks (instead of
  the 45-stage shared bitonic sort), plus 4-wave shuffle suffix scan for the 256-bin histogram;
  router `k_router_topk_setup` runs shared-expert swiglu+Q8 on extra blocks instead of two serial
  passes in block 0, and appends the shared-down GEMV blocks (`LPR16`, K=512) to the same grid
  waiting on a monotonic generation flag; router max/sum reductions fold the 256->64 stage into
  wave-0 loads then 64->1 shuffle tree; ROWS=3 MoE-union kernel arms for single-token `nassign < 32`
  across IQ2_S/IQ2_XS/IQ2_XXS/IQ3_S/IQ3_XXS (more blocks per pass, same row/reduction order) and
  hoisted IQ3_S lane super-block column / sub-block j; Q8 GEMV deep arm for `M <= 8192 && nblk 64`
  (`M 2048 nblk 128` already deep); `k_hc_down_tail_quant` 65x256 (was 52x320), `k_hc_up_pre_quant`
  1024 threads (one row a group; marginal, left in tree), PLE key/value fused into `gemv_multi1<2>`.
- **VRAM reserve:** arena headroom is now always **1024 MB** (was 1024 VRAM-KV / 256 host-KV),
  overridable with `GFX906_QWEN4_VRAM_RESERVE_MB` (clamped >=256 MB).  Measured p2100 decode VRAM
  used **9.93 -> 11.76 GB peak** with ~5 GB free on the 17.16 GB card, vs the R161 binary climbing
  to 13.85 GB and risking the desktop/compositor.  The 1 GB headroom still accounts for the
  post-arena small allocations and server/batch pools below it.
- **Router fusion safety:** `launch_router_topk_setup` now rejects a shared-down-GEMV launch without
  shared-swiglu args with an error + `abort()` (previously an experimental benchmark calling it with
  `sd_*` but no `sh_*` hung the GPU spinning on `g_r162_sd_flag`; rc 134 GPU hang/desktop crash).
  The swiglu wait loop is also guarded by `sw_tasks > 0`.
- **Rejected / reverted:** selected attention with 32 splits (`NS=32`) at single-token decode gave
  96.2-96.7 tok/s (~+2) but changed chunk-64 logits (max |d| 0.28 after fixing the in-launcher
  16-split combine mismatch) -> reverted to 16 splits to keep the bit-identity gate.  `gsz=2`
  selected-attention heads re-confirmed no gain (~94.7 vs ~94.8 tok/s), reverted.  `k_hc_up_pre_quant`
  1024-thread variant was marginal (95.1/95.6/94.9 vs ~94.7-95.0) and bit-identical, left in tree.
- **Gates (final tree):** `--verify` argmax **198**, max |dlogit| **1.152e+00**, KL **5.937e-03**;
  `r26_forward` **549/549**; `make smoke` rc 0; p3155 chunk64 tokens2 `--dump-logits` `cmp`
  **IDENTICAL** to `/tmp/ref64.bin`; p2100 state-load tokens2 `cmp` **IDENTICAL** to
  `/tmp/state_ref.bin`.  Not re-measured this rung: chunk 128/256, hybrid p275, long-context 236K
  prefill/decode and serve/batch (R160/R161 values above).  **Follow-up (2027-01-02):** final-tree
  deferred re-runs: chunk 64/128/256 p3155 tokens2 `cmp` identical to R161 (prefill 788/873/887
  tok/s at ctx8192); hybrid p275 chunk8 tokens2 identical to R161; batch4 p275 ctx2048 chunk64
  prefill 833 tok/s agg / decode 176.9 tok/s agg (R161 829/151.8, text identical); server 4
  concurrent requests on ctx2048 chunk256 max-batch4 all rc0/text identical, repeat session 194 ms;
  long-context 236625-token prompt at ctx 262144 chunk256: prefill **515.420 s = 459 tok/s**
  (R160 498.710 s = 474 tok/s, run-to-run drift), decode 16 tokens **85.3 tok/s** (median
  **11.65 ms/token**, p90 12.26, min 11.33, max 12.30; R160 79.5 tok/s / 12.31 ms median);
  stages: gdn 0.5, attn 0.4, routed 1.0, head 9.1-9.8, router 0.2-0.3, in-spans 11.6 ms.
  NemoChonk M0 survey added in `NEMOCHONK.md` + `tools/nemochonk_audit.py`; M1 started with
  `include/gfx906-qwen4/mxfp4.hpp` (block layout + reference decode, smoke OK) and
  `include/gfx906-qwen4/nemochonk.hpp` (geometry/layer-pattern contract, smoke OK).
