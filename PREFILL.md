# Prefill: where it stands and what would close it

Plan written after reading `README.md`, `PLAN.md` (§3.1.1 rules, §3.4/3.6/3.7, §7 items 4-5),
`MEASUREMENTS.md` R109-R114, and the code paths that actually run a prompt
(`bench/r27_runner.hip`'s chunk loop and both block halves, `kernels/q8_gemv.hip`'s deep/multi
arms).  Status: plan only, nothing here is measured beyond what the R-entries already measured.
Line numbers are as of the R114 tree.

**Updated by R153 (2026-12-20):** re-measured the current tree at chunk 256: 3664-token prompt
ctx 4096 **3.900 s = 939 tok/s** (full 256), 29320-token prompt ctx 32768 **32.446 s = 904 tok/s**
(full 256).  P5's >=500 tok/s at 32K numeric gate is met; dense-tail / per-token remainder / GDN scan
still leave a gap to llama.cpp, and K-split stream-K remains the unpriced dense item.  Gates unchanged:
`verify` KL 5.937e-03 / argmax 198, chunks bit-identical, smoke rc0, `r26_forward` 549/549.

**Updated by R150 (2026-12-20):** hybrid residency cliff fixed for prefill and decode on the current
tree.  Spare expert slabs are now a KTOP-entry LRU cache across tokens, and the hybrid `ffn_half_b`
path reads the whole chunk's router picks once per block, partitions consecutive tokens into groups
whose distinct non-resident experts fit the spare cache, and runs each group through `ffn_moe_chunk`
with subset activation/output offsets (no per-token router/sync; only a group that gathers a new expert
syncs before modifying spare slots/map).  Exactness: `--dump-logits` code300 at `--arena-slabs
256/246/200` is byte-identical (md5 `fef061b0ada91cd95695ba1672ad6986`).  Measured single-seq chunk
256: p7.3K at ctx 128K **79.0 -> 11.935 s = 614 tok/s** (6.6x), decode 43.9 -> 55.9 tok/s; ctx 256K
**139.9 -> 22.892 s = 320 tok/s** (6.2x), decode 31.2 -> 43.5 tok/s; 7.3K ctx 8K full unchanged
~850; 29.3K ctx 32768 full **904 tok/s**.  Memory budget healed: `state_bytes` double-counted KV
(4x instead of 2x); serve/batch skip unused global `st`/MTP state and headroom includes Bmtp KV; clean
error when pools+spare exceed VRAM.  ctx 256K max-batch 4 starts (6 resident + 8 spare), ctx 1M
max-batch 1 starts (7 + 8), ctx 1M max-batch 2 / 256K max-batch 4+mtp4 reject cleanly.  Still open:
256K >=95 tok/s aggregate (batch2 short fox measures 35.2 tok/s aggregate with 137 resident) and
>=110 tok/s single decode.

**Updated by R151 (2026-12-20):** cache v2: snapshot serialization reserves exact payload once and
issues async D2H copies with one sync; disk writes are temp+rename atomic; server startup scans
`--cache-dir/*.q4state` headers/tokens/last_x into a metadata index (synthetic `@disk:<file>` keys,
metadata cap max(64 MB, cache_mem_cap/8)); memory hits deserialize without copying bytes, disk hits
promote into the bounded LRU when they fit; idle scheduler flushes pending snapshots.  Measured 69.5 MB
snapshot spilled with `--cache-mem-mb 1`, restart indexed it and reused 23 tokens with 38.2 ms suffix
prefill.

**Updated by R152 (2026-12-20):** server productization: SSE streaming on completion/completions/chat,
client-disconnect cancellation (socket poll 40 ms -> cancelled job 499, pending erased, pool freed), ChatML
`/v1/chat/completions`, `/v1/models`, `/stats`, expanded `/health`, structured OpenAI errors, n_predict
clamped to ctx.  Verified stream text matches non-stream, cancellation frees slot, 30 s 3-client soak
213 requests 0 errors stable fds +46 MB bounded cache; 8 h soak open.

**Updated by R149 (2026-12-17):** MTP now works with the QSA indexer active (`g_idx_on`, ctx > 2048
and long/server/state runs).  Trunk verify always captures GDN inputs plus per-token raw indexer
keys (`g_cap_ik`), pre-verify indexer ring and the up-to-two affected pool entries (~180 KB), and
on reject `mtp_finish_verify` restores/replays the accepted-prefix indexer state alongside the GDN
recurrence, so stale draft ring/pool entries cannot leak.  Block-40 Bmtp builds its indexer state
during prompt init/draft; `mtp_draft` snapshots Bmtp ring/pool and raw keys per draft step, and
`mtp_commit_draft_indexer` restores/replays only the accepted prefix on mismatch.  Measured ctx
4096 chunk 256 (single-seq full residency): 3501-token repetitive prompt 60.0 -> 123.8 tok/s with
mtp4 (2.06x, kept 4.00/4, exact); 2041-token prompt crossing pos 2048 61.0 -> 117.7 tok/s (1.93x,
kept 4.00/4, exact); p4080 3664-token random prompt 59.9 -> 35.9 tok/s (kept 1.00/4, exact; low
draft acceptance, prefill +57 ms); p1820 2076-token random prompt 59.9 -> 47.6 tok/s (kept 1.78/4,
9 rounds, rerun 9 ms, exact rollback).  Server ctx4096 max-batch 1 tokens identical; batch2 ctx4096
tokens agree and match non-MTP but MTP headroom drops residency 256 -> 247 experts/block (hybrid).
Gates unchanged: verify KL 5.937e-03 / argmax 198, fox mtp4 exact, smoke rc 0, `r26_forward`
549/549.

**Updated by R148 (2026-12-17):** MTP wired into `--batch N` and `--serve`.  Each batch sequence
and each server pool slot owns a block-40 MTP state; prompt residuals are captured flat during
pure/mixed chunked prefill and `mtp_prompt_init` fills the MTP KV on prompt completion.  Server
pure decode runs one MTP round per greedy job per scheduler iteration, non-greedy requests keep the
batched decode path, and mixed prefill+decode passes update an MTP job's KV token-by-token with
`mtp_block_only` so speculation resumes exactly.  MTP jobs rebuild prompts on admission (session
snapshots are skipped/rebuild-on-restore, since the cache has no block-40 KV); single-seq
`--state-load` with `--mtp` warns and rebuilds.  `st_bak` now stores only the 30 GDN recurrent
states instead of all 40 blocks.  Measured full-residency: server single fox 16 tok ctx1024
max-batch 2 decode 212.4 -> 121.1 ms with mtp4 (wall 0.303 -> 0.214 s, tokens identical); batch 2
fox 32 tok ctx1024 aggregate decode 111.0 -> 132.4 tok/s (1.19x); batch 4 ctx512 aggregate
159.9 -> 133.4 tok/s (sequential per-sequence rounds lose batch-4 sharing).  At ctx 1024
max-batch 4 / batch 4, block-40 arena headroom drops residency 256 -> 246 experts/block (hybrid);
ctx 1024 max-batch 2 and ctx 512 batch 4 stay full-resident.  Gates unchanged: verify KL
5.937e-03 / argmax 198, smoke rc 0, `r26_forward` 549/549.

**Updated by R147 (2026-12-16):** exact `--mtp 4` and GDN-only rollback.  Depth-4 verify was
diverging from single-token greedy because `BATCH=4` took the `hc_split` K-split arm and grouped MoE;
`g_exact_chunk` disables both in the verify chunk.  The context-sized `mtp_bak` state copy/replay is
gone (stale KV cells past the accepted prefix are overwritten before they are read), and a draft
mismatch now restores the 30 GDN states and replays the accepted prefix's GDN state kernels from
captured `qkvz`/gate/beta instead of re-running 40 blocks (rerun 124 -> 4 ms on code300).  Exact token
match on fox 120, code300 64 and p240b 96 for both `--mtp 2` and `--mtp 4`; measured fox 72.7 -> 138.6
tok/s with mtp4 (1.91x), code300 70.1 -> 117.2 tok/s with mtp4 (1.67x, kept 3.32/4), p240b 96 tok
72.1 -> 85.7 with mtp2 (1.19x, kept 1.70/2) and 77.6 with mtp4.  MTP prefill staging at 3664 tokens
costs +13 ms (3.978 -> 3.991 s).  `--mtp` is rejected when the QSA indexer is active (pos >= 2048)
and still not wired into server/batch paths.

**Updated by R146 (2026-12-16):** MTP self-speculative decode (`--mtp 2`, greedy) on the GSQ-RCO
single-file block 40 + `nextn.*` head.  Prompt residuals captured during chunk prefill populate the
MTP KV cache; each round drafts 2 tokens, verifies a 2-token trunk chunk with a single batched head
read, and rolls back accepted prefix on misfire (verification uses single-token PLE arithmetic to
stay bit-identical to non-MTP greedy).  Exact token match on fox (120 tok) and `/tmp/p240b.txt`
(96 tok).  Measured fox 48 tok 70.8 -> 95.8 tok/s (1.35x), p240b 32 tok 69.3 -> 79.6 tok/s (1.15x);
p240b 96 tok slower (65.3 vs 69.2) when acceptance drops.  N=4 faster on fox (143 tok/s) but rejected
for greedy divergence from depth-4 batch arithmetic; not yet in server/batch paths.

**Updated by R140 (2026-12-16):** exact session prefix-state cache (`--state-load`, `--state-save`,
`--state-save-prompt`): saves attention KV prefix, QSA pool/ring, GDN conv/recurrent state, PLE conv
ring, residual and token history, and resumes from a matching prefix.  Chunked checkpoints align to
`max(pre_n, 4)` so resumed suffix arithmetic is bit-identical to a fresh prompt.  On `/tmp/p4080.txt`
(3664 tokens) ctx 4096 chunk 256 the checkpoint is at 3584 tokens (106 MB); extending to 3667 tokens
prefills in **0.192 s (19124 tok/s)** vs **3.882 s (944 tok/s)** fresh, bit-identical dump.  Default
single-run prefill unchanged; gates chunk 64/128/256 bit-identical, verify KL 5.937e-03 / argmax 198,
smoke rc0, r26_forward 549/549.

**Updated by R139 (2026-12-16):** two bit-identical follow-ups to R138: `k_gemm_q8_tile64` stages
weight rows with a padded stride of 5 int4 instead of 4 (LDS bank conflicts 8-way -> 4-way, VGPR
128 -> 120; profile tile64 904.4 -> 879.5 ms), and grouped MoE defaults to **bx=8** row blocks a
group (the staged kernels run ~60 VGPRs so more CTAs/CU stay busy; faster at every chunk 8-256).
Chunk 256 3 paired runs: R138 3.891 s median = 942-946 tok/s vs R139 **3.848 s median = 952-954
tok/s** (-1.1%); profile 3762.3 -> 3720.3 ms.  Wins grow at smaller chunks: chunk 64 748 -> 775
tok/s (-3.4%), 128 856 -> 877 (-2.5%), 32 580 -> 610 (-5.0%), 16 360 -> 384 (-6.5%), 8 249 -> 285
(-12.4%).  Rejected: lowering the multi-GEMV tile64 threshold (faster but changes reduction LPR
16->4, not bit-identical); int4 staging stores (no gain).  Gates unchanged: chunks 64/128/256
bit-identical, `--verify` KL 5.937e-03 / argmax 198, smoke rc0, r26_forward 549/549.  Decode and
long-context hybrid prefill are untouched/not re-run.

**Updated by R138 (2026-12-16):** the grouped MoE inner loop now stages each group's Q8 activations
in LDS instead of registers (`k_gemv_moe_group_*_lds`; stride-12 ints for IQ3_S/IQ2_XS/IQ3_XXS, SoA
int4 for IQ2_S/IQ2_XXS), with per-format G: IQ3_S **G=8**, the other four formats **G=4**.  On the
3664-token full-residency prompt at `--prefill-chunk 256`, 3 interleaved pairs: R137
4.096 s median = 894 tok/s vs R138 **3.935 s median = 930-934 tok/s** (**-3.9% time**); chunk 64
718 -> 739 tok/s (-2.9%).  Profile total 3982.3 -> 3762.3 ms; grouped MoE 1481.9 -> 1271.9 ms
(IQ3_S 794.1 -> 663.9, IQ2_S 301.2 -> 270.4, IQ2_XXS 132.9 -> 119.1, IQ2_XS 119.2 -> 101.0,
IQ3_XXS 123.6 -> 103.5).  Decode and long-context hybrid prefill (ctx 128K/256K, non-resident path)
are untouched; full-residency 274-token and 7K-30K prompts were not re-measured.  Gates: chunks
64/128/256 bit-identical, `--verify` KL 5.937e-03 / argmax 198, smoke rc0, r26_forward 549/549.

**Updated by R137 (2026-12-16):** the hybrid staging-slab allocation now reserves one slab per
projection whenever the device chain is on (the host FFN path is the only reader of per-token copies),
removing the 3 GB blocker at chunk 256.  `--prefill-chunk 256` now fits at ctx 128K/256K hybrid
residency: same-session paired 7.3K prompt ctx 128K chunk64 **80.494 s = 91 tok/s** vs chunk256
**79.003 s = 93 tok/s** (-1.85%, decode 44.0 vs 43.9); ctx 256K chunk256 **139.857 s = 52 tok/s**
(fits, 202 experts) vs chunk64 **141.017 s = 52 tok/s** (-0.8%, decode 31.2 vs 31.7).  The batch
path now runs the QSA indexer per slot (`gemv_multi<5>`, `idx_update_one`, gathered attention at
pos>=2048); verified on 2199/2749-token prompts with `--batch 2` (argmax exact, KL 5.88e-03 /
6.38e-04 vs prefill reference, sequences agree bit-identical).  Rejected: tile64 512-thread/T128
arms and depth-64 split-K (6-8% slower; profile 4175 -> 4321 ms), GDN nt8 RPG2/4 (175 -> 225/359 ms).
4K prefill unchanged (3 paired medians 4.095 vs 4.113 s, within drift).  Gates: chunks 64/128/256
bit-identical, `--verify` KL 5.937e-03 / argmax 198, smoke rc0, r26_forward 549/549.

**Updated by R136 (2026-12-15):** items 1 and 2 of the R135 follow-up.  Added **rung 36** to the
harness: at 2052 prompt tokens (513 real pools, first top-512 rejection) the fused QSA score is 9.54e-07
vs the reference, top-512 selection and 2048-cell expansion are **exactly** llama.cpp's golden, and
the gathered attention output is 8.15e-03 from llama.cpp's `attn_pregate-3`; `r26_forward` is now
**37 rungs, 549/549**.  Grouped MoE bx tuned per format (2-3 blocks a group at nassign>=512 instead
of 7; small chunks keep the old rule) and the ng==4 specialization kept only in iq3s/iq2xs/iq3xxs:
3664-token prompt **4.141/4.157/4.153 s = 882 tok/s median** (paired R135 4.209 s / 871, **-1.33%**),
group profile 1594.5 -> 1513.2 ms (-5.1%).  Rejected iq3s LPR16 slots1, iq3s ROWS=4, iq2s/iq2xxs ng
specialization.  Long-context measurements now cover p7.3K at ctx 8192 full residency (R136 prefill
865 tok/s, decode 58.1 vs R134 775 / 57.2), p29.3K at ctx 32768 (842 tok/s), and p7.3K at ctx
131072/262144 hybrid residency (prefill 69/42 tok/s, decode 37.8/23.0); full 128K/256K-token prefill
is blocked by the 16 GB arena/KV hybrid constraint and is recorded in MEASUREMENTS R136.  Gates:
chunks 64/128/256 bit-identical, `--verify` KL 5.937e-03 / argmax 198, smoke rc0, r26 549/549.

**Updated by R135 (2026-12-15):** items 3/6(b) (batched QSA indexer at >2048 cells),
item 4 (MoE grouped G=4 inner-loop predicate removal), and item 2's small-nblk WAVE/4 arm landed;
item 5 (chunk-parallel GDN scan) and the dense leftovers in item 6 are assessed/deferred (below).
The indexer's batched score/top-k/expand kernels are wired into both the chunked and single-token
runner paths (indexer q/k projections folded into the attention `gemv_multi<5>` launch, pooled-key
cache plus 4-token ring in state, gathered `k_attn_split4g_q8_nt_sel` for the cell list).  Selection
matches llama.cpp's own golden top-512 exactly at 2051/2052 tokens, and the O(ctx^2) attention term
is gone: **3664 tokens 4.205 s median = 871 tok/s** (paired R134 4.264 s / 859, -1.4%),
**p8k 8.593 s = 853**, **p16k 17.401 s = 842** (R134 26.015 s / 563), **p30k 35.407 s = 847**
(R134 114.983 s / 261, -69% time).  MoE grouped G=4 guards removed: group profile total
1626.1 -> 1547.1 ms over ~4K (-4.9%), bit-identical.  Gates: chunks 64/128/256 bit-identical to
R133, `--verify` KL 5.937e-03 / argmax 198, smoke ok, r26_forward 545/545; the qsa_nt and attn_sel
unit tests pass, and p2048/2049/2050b logits are bit-identical to R134 while p2051/2052 differ only
by the intended top-512 block drop.  Rejected/wash: iq3s ROWS=1 for nblk16, tile64 half-warp weight
staging.  Details in R135.

**Updated by R134 (2026-12-15):** three bit-identical prefill changes -- `dot8_seq` in the tiled/deep
kernels, hoisted IQ1_M activation `delta*sum(a)` sums, and LPR16 slots1 for grouped nblk16
IQ2_S/IQ2_XXS/IQ2_XS/IQ3_XXS -- cut the 3664-token prompt (chunk 256) from **4.418 s to 4.248 s
(median, 4 interleaved pairs, -3.84%, ~863 tok/s)**; the 274-token prompt went 0.394 -> 0.379-0.383 s
(~720 tok/s in that session).  `r26_forward`'s dense-weight split-halves repack was also fixed:
**545/545** again.  Chunk 64/128/256 logits bit-identical to R133, `--verify` unchanged (KL
5.937e-03, argmax 198), smoke ok, decode 32 tokens at 4K neutral/slightly better.  At 4K attention is
only ~7% and its average prefix is below the indexer's 2051-cell top_k, so the indexer is the 8K+ lever;
the remaining 4K time is 41% grouped MoE and 22% tile64.  Rejected list in R134.

**Updated by R133 (2026-12-15):** the dense `k_gemm_q8_tile64` now maps **four rows x 8 tokens** per
lane group (same `acc[4][8]` footprint, same LPR=4 reduction, bit-identical) so each staged activation
load feeds four rows instead of one: tile64 **75.2 -> 64.4 ms** in the 274-prompt profile and the full
3664-token prompt (chunk 256) **4.503 -> 4.364 s = 814 -> 840 tok/s** over three interleaved pairs (+3.1%).
`--verify` unchanged (KL 5.937e-03, argmax 198), chunked logits bit-identical at 64/128/256, decode 64.1
tok/s both, `make smoke` ok.  Rejected in the same pass: tile128 for all nblk / RR2 (slower or neutral),
multi-job tile64 threshold 1024 (neutral), BATCH=64 deep split-K (slower), single-chain dot reassociation
(noisy <1%), grouped IQ3_S LPR64+G8 (slower), grouped IQ2 ROWS=2 (within drift).  `r26_forward` was
already failing rung 3 on clean R132 (94/451 full); fixed in R134 (545/545).

**Updated by R132 (2026-12-14):** the prefill path is now **0.388-0.392 s on the 274-token prompt =
~700 tok/s at `--prefill-chunk 256`** (up from 304-308 at R126), with `--verify` **KL 5.937e-03, max
|dlogit| 1.152e+00, argmax 198**.  Landed after R126: GDN reads q/k from global (R127); chunk sizes
64/128/256 and a multi-job dense tile with per-shape LPR/NT arms (R127/R128); grouped MoE unions driven by
a device descriptor list for IQ3_S/IQ2_S/IQ3_XXS/IQ2_XXS/IQ2_XS at G=4, with IQ1_M left on the plain union
(R129/R131); dense weights stored as 16 B halves, flattened deep staging/reduction and rank-major combine
(R130); HC rewrite and device-side PLE with exact batched projections (R131); shared-weight T=64/T=128
tiles for depth >= 64 and a capped grouped grid (R131b); and the GDN exact-tree LPR16/LPR8 rewrite with
pseudo-lane mapping, coalesced float4 q/k loads and 3 LDS exchanges per reduction at LPR8 (R132; GDN step
microbench 603 -> 410 us, saving ~6 ms/chunk).  Rejected along the way: software prefetch of the tile's
next weight block (7.09 -> 8.43 us/tok), relaxing tile launch bounds (qkvz 174 -> 708-910 us), K-split of
the grouped MoE kernel (1.6-5.2x slower), G != 4 grouped unions, batched split-K reduce for deep kernels
(404 vs 407 ms), and the old scalar-load LPR16/LPR8 twins (the new mapped twins win).  The full 3664/4096
prompt ladder has not been re-run after R130-R132; last R127 baseline was 353-355 tok/s on 3664 tokens.

**Updated by R126 (2026-12-13):** three of the plan's remaining items were measured and only one landed.
(a) **The union's budget was a flat 480 blocks, so chunk 32 ran *one* block an assignment** -- 277 tok/s
against 295-298 at bx 3-12 (3664-token prompt, interleaved pairs).  The rule is now **seven blocks an
assignment** (`max(480, 7*nassign)` above nassign 32, R85's 240 below): **chunk 32 276-278 -> 304-308 (+10%)**,
chunk 16 +1%, chunk 8 and decode unchanged.  (b) **Stream-K as a split plus a reduce kernel is refuted**: slower
than the unsplit tile on every shape (qkvz 7.16/9.44/13.54 against 5.58 for 2/4/8 slices, wo 5.88/6.40/8.65
against 5.20), because the shapes that looked starved were not.  (c) **The dense win was T=32 with one row a
lane group** (16 rows a CTA, 256 threads), not T and 32 rows as R123 swept them: qkvz 5.59 -> 4.63, ssm_out
2.55 -> 1.96, wo 5.20 -> 4.02, hc_up 2.45 -> 1.86, sh_gate 1.78 -> 0.92, mixdown 5.46 -> 2.71, head unchanged;
landed for depth 32 (`GFX906_QWEN4_TILE16` restores R125's arm), +4% at chunk 32 on top of (a).  **T=64 is refuted**
(10.02 against 4.63 on qkvz, 3.78 against 2.40 on ssm_out: registers plus 36 KB of LDS).  (d) **Expert
grouping is now refuted on both arguments**: the grouped kernel that R124 asked for (`bench/r35_group`, one
CTA per distinct expert, the weight block in registers across its assignments) reads 36% fewer bytes from
DRAM and is **1.4-1.7x slower**, because the shipped union already issues 115 MB in 205 us -- **556 GB/s of
issued bytes**, with TCC_HIT 55-63% serving the duplicates.  (e) `k_gdn_step_nt`'s `row_chunk` is not a
lever (8/16/32 equal, 64/128 worse): the step is the 16-token dependent chain, i.e. item 7's scan.
**Prefill is now 304-308 tok/s at 4080 prompt tokens (chunk 32) and 297-298 at 235**, 3.0x behind llama.cpp's
914-922 rather than 3.2x.  Verification: `--verify` KL unchanged at every arm, the union grid and the T=32 arm
both bit-identical to their predecessors, chunked prefill bit-identical to the sequential run at chunks
2/4/8/16/32 under `GFX906_QWEN4_EXACT_GEMV=1`, 545 rungs, smoke ok, decode 73.1/73.5.

**Updated by R125 (2026-12-13):** the K-loop tile from `bench/r34_tile` is now an arm of the engine
(`k_gemm_q8_tile` -- 32 rows a CTA, `acc[2][16]` in registers across the K walk, one 16-block K-slice of the
activation in LDS, one reduction a (row, token)), taken when depth >= 16 and the shape has >= 1024 rows;
`GFX906_QWEN4_NO_TILE` restores the walk.  **Chunk 16 275 -> 286-287, chunk 32 263 -> 280** at 4080 tokens
(+11 and +17, four interleaved pairs each), i.e. **286-287 tok/s** -- 1.48x this session's start.  `--verify`
unchanged at every depth (1.257e-02 / 1.143e-02 / 1.078e-02, argmax 198) but it never reaches depth 16, so
the arm is held to the per-GEMV check in `r34_tile` (max |d| 3-5e-04) and to the LPR arm's own drift over a
long prompt (0.331 against its 0.302); `GFX906_QWEN4_EXACT_GEMV=1` still turns it off and the chunked path is
bit-identical at 16 and 32.

**Updated by R124 (2026-12-13):** the byte argument for expert grouping (§3 item 3) is measured and gone.
Sorting the assignment list by slot -- adjacent `blockIdx.y` values then share an expert, its slab read once
from DRAM and the rest of its readers served by L2, which is the cheap half of the same idea -- changes
**nothing**: 255/253 at chunk 8, 272/264 at 16, 265/265 at 32 (240 tokens) and 251/251, 271/271, 265/265 at
4080.  The unions issue 393 MB a token in 0.98 ms, i.e. 401 GB/s against a 745 GB/s ceiling, so what is left
of grouping is load/store-unit pressure, not bytes -- and that is `bench/r28_union`'s question before it is a
kernel's.  Order for the remainder (§7): the dense tile (+5-7%, `bench/r34_tile`), then fusing the per-token
remainder (~154 launches a token, 0.5-0.9 ms at 3-7 us each), then grouping.

**Updated by R122 (2026-12-13):** the dense half is now readable per *shape* (`GFX906_QWEN4_GEMV_LOG` +
`tools/gemv_join.py`), and it says something the plans assumed otherwise: at chunk 16 the dense half is
1.42-1.50 ms a token, concentrated in two shapes -- the hyper-connection projections (260 x 8192, 3 blocks of
240 at depth 4, 78 GB/s) and `hc_*_up` (8192 x 256, half a row's lanes idle) -- and **every launch is ~28 us
whether it reads 2.2 MB or 26 MB**.  So it is at 3% of the card's int8 issue rate and 10% of its bandwidth at
once: latency-bound on per-lane work, not depth-starved.  The tempting refinement -- split only the shapes
whose staged activation misses the LDS -- was measured and is 30 tok/s *worse* at every threshold (232-234
against 263), because depth doubles the inner loop while the weight loads are hidden either way.  What did
land is R117's K-split for the 260-row shapes by default: **264-268 tok/s at 4080 tokens** (12 of 12
interleaved pairs ahead, median +1.7%), decode untouched (gated to depth >= 4).  The consequence for §3: the
dense half's fix is a *different decomposition* -- a K-loop GEMM keeping a 16x16 accumulator in registers so
one weight block feeds 16 tokens with one set of instructions -- not a deeper chunk, and R115's 0.6-0.9 ms
floor stands for that reason.

**Updated by R121 (2026-12-13):** the chunk ladder climbs again -- **8 -> 16 is +7%** where it was -14%, and
`--prefill-chunk 32` exists. rocprofv3 at chunk 8 vs 16 (240-token prompt, by family) put the whole of the
loss in the dense half (1.54 -> 2.32 ms a token; the unions are unchanged at 1.0), and at launch granularity
the same kernel costs 2-2.5x more per token at depth 16 than at 8: 36 KB of staged activation is one block a
CU. So the fix is a *policy*, not a kernel -- past depth 8, `gemv_batch`/`gemv_multi` split into 8s even when
the LDS would hold the deeper launch (`GFX906_QWEN4_NO_SPLIT16` restores it; bit-identical, a launch boundary does
not change a row's order). **265-272 tok/s at 4080 tokens** (chunk 16), 261-263 at chunk 32. Chunk 32 is
within noise of 16 on its own -- what it is *for* is §3 item 3: `nassign` 256 reads 63% of a layer's experts
once (393 -> 250 MB a token). Verification unchanged: KL 1.257e-02 single/batch, 9.574e-03 chunk 8/16/32,
argmax 198; chunked prefill bit-identical at 16 and 32 under `GFX906_QWEN4_EXACT_GEMV=1` and split-vs-unsplit
identical under the shipped arm too.

**Updated by R120 (2026-12-13):** **217 -> 234-247** at 235 tokens and **193 -> 234-247** at 4096, in two
parts. (a) The attention block's per-token part is gone: the split attention, its combine, the Hadamard on
its output, the gate and the q8 pack were **five launches a token an attention layer** and are now five a
*chunk* (`blockIdx.z` = the token, per-token scratch for the split accumulators) -- 0.37 ms a token at 235
tokens, 0.89 at 4096, because a per-token launch at position `pos` reads `pos+1` cells and eight of those in
series leave 60 CUs waiting: it was **occupancy-bound, not launch-bound** (the 43.75 launches' 3.7 us floor
is only 0.16 ms). (b) The union GEMV's `grid.x` was `240/nassign` -- right at R85's nassign 8, wrong at a
chunk's: nassign 64 asked for **3** blocks of 448 and ran at 341 GB/s against 441, so `moe_union_bx` doubles
the budget past 32 (`r28_union` measures 84.5 -> 65.3 us for 28.8 MB) for +3-4%; `rows/iter 2` is another
15% and is an instantiation job, not a question. Launches a prompt token: 330 -> ~286. Both changes are
bit-identical (chunks 4/8/16 under `GFX906_QWEN4_EXACT_GEMV=1`, and the union's grid is a schedule not a result:
every union kernel's row loop is strided); KL unchanged (1.257e-02 single/batch, 9.574e-03 chunk 8/16,
argmax 198); 545 rungs; decode and `--batch` untouched. The chunk ladder did not move (chunk 4 180, **8**
234-247, 16 209-212), so §3 item 2 still buys nothing on its own; what is left is the two structural items:
expert bytes (393 of the 642 MB) and the dense half's depth.

**Updated by R119 (2026-12-12):** the gap has been decomposed, and it is **depth**, not kernel speed.  This
engine reads **642 MB a prompt token** at chunk 8 (249 dense + 393 experts) in 4.62 ms = 139 GB/s.  llama.cpp's
byte count is not directly measurable and this file holds two models of it -- 394 MB unamortised (R110) and
28.5 MB grouped (the R112-era entry) -- and its own ubatch sweep (64/512/1024/2048 -> 468/922/1049/1024 tok/s)
decides for the grouped one: halving bytes per token buys 1.13x, so its prefill is *not* bandwidth-bound.  What
matters for this engine is its own three measured terms: **1.61 ms of dense bytes (depth)**, **1.36 ms of expert
bytes (no grouping)** and **1.65 ms of per-token work**.  With llama.cpp's amortisation and grouping, the weight
half would be 25 MB = 0.18 ms here and the token would be per-token-work-bound at ~550 tok/s.  The two stages
kernel work cannot lift are the expert *formats* (170-376 GB/s, R24/R30; the union is at 255 across nine
launcher variants) and the 260-row hyper-connection projections (a 33-block dependent-load chain).  R119 also
corrects R117's split-K claim (the loop never ran the split on the shapes it was written for; with it fixed the
arm is a wash with a better KL) and records that this box drifts ~5% between runs.

**Updated by R118 (2026-12-12):** the per-token remainder fell.  The attention block's q/k/v prep (de-interleave,
norms, ropes, four Hadamards, the q8 pack, the cell writes) is one launch a chunk, and the GDN conv and delta
rule walk the chunk in one launch with the ring/state row in registers.  Prefill **198 -> 207-208** at 235
tokens, **177 -> 190-193** at 4096, `--batch 4` 161.7 -> 166-168, decode 74.4.  Launches a token 467 -> 330,
GPU 4.97 -> 4.62 ms.  Item 4 is now **done for the prefill chunk** (the step is 0.18 ms, down from 0.28) and
the batch path still runs the per-token conv/step, because its slots are independent sequences.

**Updated by R117 (2026-12-12):** the profile was read one shape at a time, and the dense half's problem
was not the deep arm: the attention block's `wo` (2048x4096) was running at **depth 1**, ten times a token,
84 MB a token, because it sat inside the per-token loop with the KV cell.  It is one launch a chunk now, and
the shallow expert `down` (nblk 8) stopped giving a row 32 lanes when it has 8 blocks.  Prefill
**181-186 -> 198** tok/s at 235 tokens, **160 -> 177** at 4096, `--batch 4` 151 -> 161.7.  The KL moved from
8.997e-03 (below the harness) to 1.257e-02 (inside R83's band) with the lane change; `GFX906_QWEN4_NO_LPR8`
restores the old arm.  `#pragma unroll 2` in the deep walk was measured and is *slower* (5%, register
pressure); the split-K arm R117 reported as slower never actually ran on those shapes -- R119 found the bug,
and with the split active it is a wash with a better KL.

**Updated by R116 (2026-12-12):** item 5 is **done** -- the attention block no longer touches the host
(query rotation+pack and the output gate are kernels now, and the `hipStreamSynchronize` between them is
gone), and three of the five GDN state kernels take `grid.y` = the token.  Prefill **131 -> 181-186** tok/s
at 235 tokens, **119 -> 160** at 4096, `--batch 4` 120 -> 151, and decode 65.8 -> **72.1** at 4K from the
removed sync alone.  The depth arm (16 lanes a row) is what the chunk paths now ship: it is not
bit-identical, so `GFX906_QWEN4_EXACT_GEMV=1` keeps the exact arms for bisecting, and the KL against the harness
is *lower* with it on (7.762e-03 vs 8.997e-03, harness 9.127e-03).  Item 2 was re-priced again: a longer
chunk buys only the part of the profile that scales with the weights, which is 33% of it now (§4).

**Updated by R115 (2026-12-12):** item 6(a) is **done** (the padded KV prefix and its four copies a
token are gone; +2% at 235 tokens, +2% at 4096, 662 -> 584 launches a token).  Item 1 was built and
measured both ways in `bench/r31_tile.hip` / `bench/r32_deep.hip` and its price was wrong: the dense
half is limited by the **64-lane reduction**, not by the weight bytes, so the "16-64 token tile -> 0.35
ms" target is not reachable that way and its floor in this structure is ~0.6-0.9 ms.  See §3, item 1.

## 1. Where prefill stands

| | value | source |
| --- | --- | --- |
| prefill, 274-token prompt | **~720 tok/s** = 0.379-0.383 s, `--prefill-chunk 256` (indexer gate off below 2048; chunks bit-identical through R136) | R134-R136 |
| prefill, 3664-token prompt | **952-954 tok/s** = 3.840-3.851 s median 3.848, `--prefill-chunk 256` (3 pairs vs R138 3.891 s median 942-946, -1.1%); chunk 64 775 vs 748 tok/s, chunk 128 877 vs 856, chunk 32 610 vs 580, chunk 16 384 vs 360, chunk 8 285 vs 249 | R139 |
| prefill, 7.3K / 14.7K / 30K prompt | **853 / 842 / 847 tok/s** = 8.593 / 17.401 / 35.407 s (flat: indexer truncates attention; R134 was 776 / 563 / 261) | R135 |
| prefill, 7.3K prompt at ctx 128K / 256K | **93 / 52 tok/s** = 79.0 / 139.9 s at chunk 256 (hybrid residency 235 / 202 experts, `--no-gather`; unchanged by R138, grouped MoE path needs full residency); same-session paired chunk64 91 / 52 tok/s = 80.5 / 141.0 s (chunk256 -1.85% / -0.8%); decode 43.9 / 31.2 tok/s; R136 chunk64 (slower session) 69 / 42 tok/s = 106.6 / 172.5 s; full 128K prompt still blocked by 16 GB arena/KV | R137 |
| prefill, 7.3K prompt full residency (ctx 8K) | **865 tok/s** = 8.472 s (R134 775); decode 58.1 tok/s (R134 57.2) | R136 |
| llama.cpp, same file/card | **914-922 tok/s** pp4096 (= 1.08 ms/token) | R110 |
| decode N=1, ctx 4K / 128K / 256K | **72.3 / 66.6 / 66.8** tok/s (must not regress; this box drifts ~5%, see R119) | R119 |
| launches a prompt token | **~286** at chunk 8 (was 330), ~1/3 fewer per token at chunk 16, ~1/4 at chunk 32 | R120/R126 |
| bytes read a prompt token | **642 MB** (249 dense + 393 experts), 152 GB/s effective at 4.2 ms | R119/R120 |
| llama.cpp, the same (pp4096) | **28.5 MB** if its `mul_mat_id` grouping is counted, 394 MB if not -- its own ubatch sweep says the former | R110, R112-era |

Cost model per prompt token, **chunk 16 (R126 profile, 274 tokens, 3.16 ms/token)**: dense Q8 **1.32**
(22 launches, of which the tile 0.451 and `deep_multi` 0.522), MoE unions **0.98** (8.8, at 330-400 GB/s
issued and 55-63% of it served by L2), hyper-connection **0.27** (26 launches), GDN step+conv 0.26 (4.4),
packs 0.11 (28), MoE misc 0.10 (11.7), router+attention+head 0.08 (4).  Nothing in that list is at a launch
floor any more except the packs and the hc family, and the two biggest items are byte- or chain-bound
rather than scheduling-bound -- which is why R124/R126 refuted both of the plan's remaining "structural"
items and why what is left is the per-shape dense work and the indexer.

Cost model per prompt token, chunk 8 (R118 profile, 235 tokens): dense GEMV/GEMM **1.61** (56
launches; the deep arm 0.62, the 260-row hyper-connection 0.34 at 126 GB/s in 33 blocks, the
multi-job arms 0.53), MoE unions **1.36** (16, 300-350 GB/s -- R85's measured ceiling for the union
kernel), attention+cell 0.32 (33), GDN state **0.30** (20), MoE misc 0.26 (27), hyper-connection 0.25
(47), packs 0.25 (60, at the 3.7 us launch floor), copies 0.17 (45), other 0.10 (26).  Wall is 5.0 ms
a token unprofiled, so ~0.4 ms of that is host time.  The two biggest items are exactly the two a
chunk of hundreds of tokens would collapse; everything else is at or near a launch floor, so what is
left is the attention kernel's own 30 launches a token and a dozen 2-5% removals.  **R120 did the attention
half of that** (five launches a token an attention layer become five a chunk) and it was worth more than the
launch count: 0.37 ms a token at 235 tokens, 0.89 at 4096, because those launches were occupancy-bound.

Bytes view (R119): **642 MB a token** at chunk 8 (249 dense, because the dense half reads its weights once
per chunk, + 393 experts, because the union reads every assignment's slab and does not group), in three
measured terms: **1.61 ms dense bytes + 1.36 ms expert bytes + 1.65 ms per-token work**.  With llama.cpp's
amortisation (0.49 MB dense) and its `mul_mat_id` grouping (24.6 MB experts) the weight half would be
25 MB = 0.18 ms at this engine's own 139 GB/s, i.e. the token would be per-token-work-bound at ~550
tok/s -- which is why the plan is the three structural items below and not faster kernels.

## 2. The three measured causes

1. **Depth**: 4-8 against 4096.  The dense read per token is `1.99/depth` GB.
2. **The remainder does not amortise**: ~6 ms of the 10.2 ms profile is per token by construction
   (unions, GDN state, topk+setup, swiglu, packs, staging copies, the tail).
3. ~~**Host round trips**~~ (gone in R116): `attn_block_b` (r27_runner.hip:1642) synchronised the stream and copied the
   **whole KV prefix** four times per token per attention layer (1660-1680) into the padded
   `pkq/pvq/pkd/pvd` buffers, then does the q Hadamard, its Q8 pack and the output gate on the host.
   At 118 tokens that is free; at 4096 it is ~70 MB a token, at 32768 ~0.6 GB.

A fourth fact the docs only imply: **the runner never calls the indexer** (`launch_qsa_*` appears
only in `bench/r24_qsa.hip` and `bench/r26_forward.hip`).  Attention is full-prefix in decode as
well as prefill -- 10 layers x 262144 cells x 1152 B = 3 GB a token at 256K, which is why N=1 at
256K is 58 tok/s (R113).  That is P4's item, but the same fix costs prefill a great deal at 32K.

## 3. The plan, ordered by gain per hour of risk

### 0. Re-profile at the target geometry (1/2 day)

R113's table comes from a 118-token prompt.  Take rocprofv3 at 4096 **and** 32768, chunk 8, and
split `copies` / `other` / host.  The O(ctx) terms (prefix copies, attention read) are invisible at
118 tokens and are what the 32K gate will hit.  Everything below is priced off that table.

### 1. A weight-streamed tile GEMM, 16-32 tokens deep -> **built, measured, re-priced: not as staged in R115. R119 re-prices it as the only way to depth 32+**

R119's accounting is the reason it comes back: the dense half reads 249 MB a token because the LDS now holds
the *activation* for the whole chunk (`BATCH*nblk*36` bytes), which caps depth at 8 (18 KB) and makes 16
(36 KB, 1 block a CU) measurably slower.  The shape that reads the weights once per 32-64 tokens needs the
opposite layout -- the activation rows in registers, a few per lane, with the weight tile streamed past them.
R115's tile staged the activation per row group and was staging-bound; that is a different kernel from the one
this needs.

The plan above assumed the dense half is byte-bound and that depth is what the `BATCH*nblk*36` LDS
budget denies.  `bench/r31_tile.hip` (the K-sliced tile, staged per row group) and `bench/r32_deep.hip`
(the shipped arm with one knob at a time, plus a mode decomposition) say otherwise -- us per token:

| arm | head 248320x2048 | qkvz 7520x2048 | bit-exact? |
| --- | --- | --- | --- |
| deep B=1 | 721 | 27.4 | yes |
| deep B=4 | 201-227 | 7.9 | yes |
| deep B=8 (shipped) | 270 | 9.4 | yes |
| deep B=8, reduction removed | **128** | **5.5** | (a decomposition, not a candidate) |
| 16 lanes a row (LPR=16), B=8 | **137** | 7.6 | no: max abs d 4.9e-04 |
| K-sliced tile, staged per row group, 32x2 | 415 | 13.6 | yes |
| rows-per-wave 4 at the same depth (`8x4`) | 389 | 16.4 | yes |

1. **At depth 8 the reduction is 2.13x on the head.**  `wave_sum` is ~6 bpermute+add steps per
   (row, token); with ~800k row-units a token it costs more instructions than the 7.8M `sdot4` the
   whole dense half needs.  At depth 4 it is only 1.04x, because depth 4 is memory-bound (632 GB/s of
   the card's 745) -- which is why **B=4 is still the fastest per token**, and why depth 8 halves the
   bytes only to spend them on instructions.  Depth 16 collapses (423 us) for the LDS reason: 36 KB of
   staged activation is one block a CU.
2. **`LPR < 64` recovers it and reassociates**: 16 lanes a row, four rows in one wave, `log2(16)` shuffle
   steps serving all four -- 137 us/token on the head at depth 8.  Worth ~0.5 ms a token (~7%) and it
   costs the chunked-prefill bit-identity check.  Not landed; the price is measured, so it is a decision,
   not a research question.
3. **Rows per wave does not help** (dividing the LDS traffic by `ROWS` was the other candidate): `8x4` is
   slower than `8x2` on every shape, so the LDS read was never the limit -- the register file is
   (`ROWS*T` accumulators plus `ROWS` weight blocks live at once).
4. **The K-sliced tile is staging-bound**: one slice of `T` activations costs `T*nblk*36` bytes per *row
   group*, and a group is only `nwave*ROWS` rows (16-32), so the staging costs more than the weights it
   amortises (head: 860 MB of activation staging against 508 MB of weights).  Amortising it needs per-
   (row, token) totals in LDS, which needs a reduction per (row, token) per slice -- the cost this item
   was meant to remove.

So the honest target for the dense half in this structure is **0.6-0.9 ms a token**, and the way past it
is the reduction, not the bytes.  Nothing here gets both: every arm that cuts the reduction either
reassociates the sum (LPR) or moves the same bytes (the tile).

### 2. Chunk 32 by decoupling chunk size from GEMM depth -> **DONE in R121/R125/R126: chunk 32 is the shipped fastest arm (304-308 tok/s)**, and chunk 64 is refuted (T=64 loses 2x in the tile, R126).  The chunk is a lever only where the tile can take its depth.

R116 measured the ladder end to end (235-token prompt): chunk 4 152, chunk 8 **181**, chunk 12 and 16
152.  Two arms later than this plan said so: the deep table says a longer chunk *is* cheaper per token
on the 2048-wide shapes (head 140 us a token at B=8 against 121 at B=16, 114 at B=24), and split-K
(which is what would make a deep chunk fit the LDS) is worse at every depth.  Past depth 8 the engine
loses more on occupancy than it gains on weight reads, and the parts that do not scale with the
weights (unions, GDN, packs, the tail -- 67% of the profile now) do not get shorter at all.  So the
plan below is still right *mechanically*, but its payoff is the "unions 0.79x" term only, ~5%, and it
should be done **after** item 3, which is what wants the chunk.

`gemv_batch<BATCH>` already splits recursively (r27_runner.hip:656) and the workspace slices are
already stacks (the `SF/S2/SI` macros at 578), so chunk 32 is:

- extend the `gemv_b` / `gemv_multi` switches (r27_runner.hip:686, 706) to loop sub-batches of the
  largest instantiated depth -- bit-identical by construction, since splitting a launch does not
  change a row's summation order;
- extend the `--prefill-chunk` guard and the leftover ladder (2258-2283);
- accept the scratch cost: ~300-400 MB, because the `sg/su/sd` staging slices are 4 MB per slot
  (SB at 606).  That is 2-3% of the arena at 128K -- make them conditional on the miss path.
- Verification is free: chunked prefill must stay bit-identical to the sequential run at each chunk
  size (4/8/16/32), which is the check that caught both silent bugs in R111/R112.

### 3. MoE grouping at `nassign = N*KTOP` -> **REFUTED twice: bytes (R124) and re-issue (R126)**.  The shipped union already issues at 556 GB/s with a 55-63% L2 hit rate; a grouped kernel reads 36% fewer bytes and takes 1.4-1.7x longer (`bench/r35_group`).  Closed until the formats change.

R113 already stacked the assignments, so 32 tokens is 256 assignments and `ffn_moe_chunk`
(r27_runner.hip:1348) is one group already.  What is missing is reading an expert's weights **once**
when several tokens of the chunk pick it: a 32-token chunk touches ~63% of a layer's 256 experts
once, i.e. ~7.7 MB a token instead of 393.

- **R2 measured expert-major order 2-56% slower at B=4** (it hot-spots the memory path), so this
  needs a paired arm in `r30_levers`: grouped vs interleaved at nassign 32/64/128/256, on the
  shipped IQ3_S/Q4_K blocks, with the combine's order untouched (rank-major per token) so the
  arithmetic and the KL stay put.
- Interaction with P4: at 4K every expert is resident; at 128K/256K the arena holds 84%/55% and the
  chunk's misses go to the SSD tier.  Prefill's memory pressure *is* the arena, so measure this at
  both contexts.

### 4. A chunk-resident GDN step (2-3 days) -> **DONE in R118** for the prefill chunk: 0.28 -> 0.18 ms (the step), 0.75 -> 0.30 ms (the category).  The batch path still runs the per-token conv/step because its slots are independent sequences; batching that needs a job array (a `k_gdn_step_nt` with per-token state pointers), ~1/3 of the win for twice the plumbing.

The item the docs name but nobody has built.  R54: 2.10 MB of fp32 state a layer, 12.6 us cold
(333 GB/s) x 30 layers = 0.38 ms, plus 0.32 ms of four ramp-bound launches -- **the state stream is
81% of the step**, and a token visits 30 states.

The recurrence has to stay serial in the token axis, but it does not need to *reload* the state.
The existing decomposition (32 lanes/state row, 8 rows a block) holds 1024 floats over 256 threads,
i.e. 4 registers a lane: `k_gdn_step` can take `ntok = N` and loop the chunk inside, reading the
state once and writing it once per **chunk**, with each token's q/k/v/gate/beta from global.

- Arithmetic order unchanged, so it should still be 4.3e-07 against the CPU reference (R54) and
  bit-comparable to the current chain -- verify on `r23_gdn`'s ladder plus `r26_forward`'s ten-token
  recurrent rung, which is exactly the test a wrong state carry fails (4.79 off, R63).
- Same trick for the conv state: the window can be rebuilt from the chunk's own inputs, so the conv
  also becomes `grid.y` = token instead of a loop.
- The associative (WY/FLA) scan is the real 500+ item and has **no reference to copy** (llama.cpp's
  own `gated_delta_net` updates the state serially inside the kernel, R110).  Keep it as item 7.

### 5. Everything per-token becomes `grid.y` or device-side (2 days) -> copies/packs/launches 1.6 -> ~0.5, host 1.8 -> ~0.4 -> **DONE in R116** (7.7 -> 5.85 ms, 131 -> 181 tok/s)

R112 did this to the hyper-connection family (4 launches each -> one a chunk, pure win) and it was
right.  R116 did it to the attention block's host round trip (query rotation+pack, output gate) and to
three of the five GDN state kernels.  What that measured, for the items that are left:

- The host round trip was worth **more than its copies**: 0.47 ms of copies, but 1.9 ms of wall, because
  the `hipStreamSynchronize` in front of the first copy waits for a stream that still has the attention
  kernel queued on it -- 10 times a token.  It was in the *decode* path too, which is why decode moved
  65.8 -> 72.1 without anyone touching it.  A sync is never priced by the bytes it moves.
- R83's "keep the host `expf` for bit-exactness" rule no longer buys what it did: once the depth arm
  reassociates the GEMVs, a bit-identical *model* output is not on the table anyway, and the device
  sigmoid measured 8.997e-03 against the host arm's 9.717e-03 (both in band, both argmax 198).  The env
  knob pattern (`GFX906_QWEN4_EXACT_GEMV`, `GFX906_QWEN4_LPR_MIN`) is how the arms stay comparable.
- The conv and the delta-rule step are the two that *cannot* take `grid.y` in a prefill chunk: every
  token updates the same state, so their order is the recurrence.  Batching them means a token loop
  *inside* the kernel (and a chunked scan if the tokens' updates were independent, which they are not
  here).  That is item 4, still open, and it is now the largest per-token item on the GDN side (72
  launches, 0.44 ms).

### 6. Attention at prefill: drop the padded copy, wire the indexer (3-4 days) -- **(a) DONE R115, (b) DONE R135)**

Two separate fixes, both against kernels that already exist and are measured:

- (a) **DONE (R115)**: the four prefix `hipMemcpy2DAsync` a token were a layout rearrangement into
  `pkq/pvq/pkd/pvd`; the kernel now takes the cache's cell stride (`cstride`) and reads it in place.
  Bit-identical, 0.18 ms and an O(ctx) term a token, and the second KV layout is never allocated.
- (b) **DONE (R135)**: batched score/top-k/expand kernels are wired for both chunked prefill and
  the single-token decode path when `ctx > 2048` and prompt+generated exceeds 2048; top-512 blocks
  match llama.cpp's golden exactly, p8k/16k/30k are flat at 842-853 tok/s instead of O(ctx^2)
  776 -> 563 -> 261, and the old full-prefix attention remains the fallback below the gate.
- This is also the fix for 256K decode's 58 tok/s (item 4 of P4), so it pays twice.

### 7. Only if the gate still matters after 1-6

Chunk-parallel GDN scan (associative, no reference to copy); MTP -- the head is already loaded
(`blk.40`, R106-v), a draft costs ~1 ms, and it breaks even at ~20% accept for k=1.

## 4. Trajectory

| after | ms/token (235-token prompt, chunk 8) | tok/s |
| --- | --- | --- |
| today (R144) | single-stream prefill unchanged since R139 (~950 tok/s at chunk 256); R140 exact prefix-state cache and R141 persistent memory server reuse session state across turns (3664-token prompt extension 3.957 s -> 0.215 s wall); R143 `--batch N --prefill-chunk P` batches multiple sequences (~950 tok/s aggregate prefill, 91-156 tok/s aggregate decode); R144 continuous-batching `--serve` admits up to `--max-batch 4` concurrent HTTP sessions (4x p240b: 1.305 s wall vs 1.752 s sequential, ~985 tok/s aggregate prefill, ~164 tok/s aggregate decode); R145 defers/fast-serializes snapshots, shares prefix checkpoints across sessions, and runs mixed prefill+decode in one engine pass | **950-985** aggregate on 2-4 sequences; single-stream ~952-954 (3664-token prompt) |
| R126 baseline | **3.25-3.29** at chunk 32, 3.5-3.6 at chunk 16 | **304-308** (chunk 32; 282-283 at 16) |
| +3 (per-token remainder: merge the packs, hc families) | -- | +2-3%, untouched |
| ~~+1 expert grouping~~ | -- | **refuted, R124 and R126** |
| +2 (dense: the tile at T=32/16 rows landed, R126) | -0.15 | **done** (part of today's row) |
| next real item: K-split tile **with stream-K** (one launch, in-CTA fixup; the split+reduce form is refuted, R126) | ~-0.2 | ~325-340, unmeasured |
| per-shape `deep_multi`/hc work at 8-64 CTAs (0.41 ms a token at 25-113 GB/s) | ~-0.15 | ~+4%, unmeasured |
| the same at chunk 512, i.e. llama.cpp's structure end to end | ~1.1 | ~900 -- needs the dense rewrite *and* a grouping that grouping does not provide |
| +6(b) (the indexer at 32K) | -- | what makes the 32K gate possible at all |

The order is deliberate: +3 is mechanical and depth-independent -- **its attention half is done (R120)**, and
it delivered the row; what is left of it is the packs, and R107's measurement says a *dependent* pack chain
cannot be merged for time (the tail's 0.15 ms is 0.08 us a launch), so +3 has little left in it.  +1 is the
largest single item (the
experts are 393 of the 642 MB) and the union kernel is already depth-free, and +2 is the only rewrite
left.  P5's 500 tok/s at 32K is not in this table, and its projections were re-priced twice already
(R115 for item 1, R116 for item 2) -- the honest read of R119 is that the table above *is* that target
reached by structure rather than by a faster kernel: 500 needs chunk 128 with grouping, 900 needs
chunk 512 with grouping and the dense rewrite.

The measured floors, for anyone re-pricing this later: dense 1.61 ms at depth 8 (155 GB/s, and 400 GB/s
on the shapes that fill the card -- the 0.34 ms that does not is a 33-block dependent-load chain);
experts 1.36 ms at the format's own 170-376 GB/s decode ceiling (R24/R30) and the union's 255 GB/s
across nine launcher variants -- no kernel work moves it, only fewer bytes; per-token work 1.65 ms in
330 launches (now ~286 after R120), ~0.4 ms of which is launch gaps at the 3.7 us floor -- and R120 is the
warning that a launch count is not a price: 43.75 launches' floor was 0.16 ms, the measured win 0.89 at 4096.

## 5. Not to do (already refuted, do not re-derive)

- CUDA graphs (R40/R46: 0%).
- Streams on a dependent chain (R106-A, R107).
- Fusing dependent kernels: the `__syncthreads` between phases costs the overlap the fusion saves
  (R107: 80 launches removed, bit-identical, 63.3 vs 63.2 tok/s).
- Depth 16 with `acc[16]` in registers (R112: spills, 84 tok/s).
- Sorting experts without measuring (R2), and then the grouped kernel that sorts them for real (R126: 36%
  fewer DRAM bytes, 1.4-1.7x *slower* -- the shipped union already issues 115 MB in 205 us, 556 GB/s).
- Stream-K as a K-split plus a reduce kernel (R126: slower than the unsplit tile at 2, 4 and 8 slices on
  every shape, including the 64-block `wo`; only the 9-block 260-row shape wins and it already K-splits).
- The *old* T=64 row-block-doubling tile (R126: registers plus 36 KB of LDS, 10.02 against 4.63 us a token on qkvz).  The shared-weight T=64/T=128 tiles landed in R131b are a different design and win (0.398-0.412 s chunk 256).
- A flat block budget for the union (R126: `480 / nassign` asks for one block an assignment at chunk 32,
  which is 277 against 295-298 -- seven blocks an assignment is the rule).
- `k_gdn_step_nt`'s `row_chunk` as a lever (R126: 8/16/32 equal, 64/128 worse -- it is the token chain).
- fp16 GDN/KV state for speed (R75: the cell's format is a correctness decision and f16 doubles KV).

## 6. Verification ladder for every item

- `--verify`: **argmax 198, max|dlogit| 1.152e+00, KL 5.937e-03** after R131b/R132 chunk-256 device PLE +
  mapped GDN LPR8 (was 1.257e-02 before the reduction/layout changes; harness golden 9.127e-03).
- Chunked prefill **bit-identical** to the sequential run at each chunk size (R111/R112: this is the
  check that caught a pack clobbering `mixed` and a wrong stacked row stride; the KL caught a
  consistently-wrong arm that every agreement check passed).  R115 still passes it at chunks 4/8/16
  after the KV-stride change; an `LPR < 64` dense arm would **retire** this check, which is the real
  price of §3 item 1's remaining 0.5 ms (the replacement is `--verify` KL on every arm plus a max abs
  diff against the single-row arm in `r32_deep`).
- `make smoke`; `r26_forward` **545 of 545** (harness split-layout repack fixed in R134); `r23_gdn` ladder for item 4; `r24_qsa` for item 6(b).
- Paired, interleaved arms only -- the card drifts 3-4% between runs (R114).
- Decode N=1 at 4K/128K/256K must not regress; `--batch 2/4` must not regress.

Items 1/2/3/5 are exactness-preserving by construction.  Items 4 and 6(b) reassociate or select, so
they need the KL and rungs 26/35 re-measured, with R68's saturation result as the prior (3 links no
worse than 2, so 40 layers do not compound a single stage's change).

## 7. Open questions that need a measurement before committing

1. ~~Which expert ordering wins at nassign 256?~~  Answered by R124/R126: none, and the kernel that would
   exploit the ordering loses.  The open form of the question is the *formats* (170-376 GB/s decode ceiling,
   R24/R30) -- nothing in the schedule moves the union any more.
2. Does a **stream-K** tile (one launch, the K-slice fixup inside the CTA that finishes last, so no workspace
   pass) recover what the split+reduce form lost in R126?  It is the only dense item left with a price on it
   (`bench/r34_tile` has the split arm to extend).
3. How much of the 1.8 ms of host time is the per-token `hipStreamSynchronize` in `attn_block_b`
   rather than the arithmetic?  (Item 0 answers this; it decides whether 5 is 2 days or 4.)
4. Whether a 32-token chunk's KV writes can be done as one launch (48 cells is the current batched
   form, R35) -- the in-chunk causal order means the cell order *is* the mask (R65).

**Updated by R154 (2026-12-20):** long-context KV moved to a pinned host tier at ctx >= 131072
(`GFX906_QWEN4_HOST_KV` override), with a VRAM mirror of cells < 2048 and a direct-mapped VRAM hot
cache of the QSA-selected 4-cell blocks (85.8% block repeat measured on p4080 at 256K).  Full 256
arena residency now fits at ctx 256K batch 4; p4080 ctx 262144 prefill 178 -> **627 tok/s**
(decode 62.3), batch 4 p1820 ctx 262144 prefill 210 -> **710 tok/s aggregate**, decode **114.1
tok/s aggregate** (256K target >=95 met), batch 2 short fox ctx 262144 decode **106.8 tok/s
aggregate** (was 35.2); 234560-token prompt at ctx 262144 completed in 643.4 s = **365 tok/s**.
Host KV on/off logits are byte-identical (ctx 4096 md5 `74bb44c9…`, ctx 262144 p4080 md5
`bc06ffdf…`); adaptive MTP drops draft depth 4 -> 2 -> off after low-acceptance rounds, recovering
p4080 random 35.9 -> **59.0 tok/s** (non-MTP 61.9) while keeping 1.97x on repetitive prompts.  P5's
dense tail / K-split stream-K item remains unpriced and untouched (no arithmetic or reduction-order
changes).

**Updated by R155/R156/R157 (2026-12-29):** block-40 MTP state is now part of the state snapshot trailer
(clean miss without it; suffix extension re-runs only block 40), giving 2560->3154 token prefill
4.469 -> **0.954 s (3308 tok/s)** with identical state files/text; server `--mtp 4` prefix reuse
works.  Batched multi-sequence MTP verify is opt-in (`GFX906_QWEN4_MTP_BATCH=1`, up to 4 jobs, M<=16,
exact arms forced) and matches non-MTP pairwise and under `EXACT_GEMV=1` at 4 concurrent.  The single-token
fused QSA top-k was a 678 us/layer (65536 pools) single-CU bottleneck; decode now takes multi-block
`launch_qsa_topk` + 512-index sort (62.5 us/layer, 10.8x, identical set/order), keeping fused for
prefill chunks and for n_pool < 1024.  This projects ~16.05 -> ~10 ms/token at 256K (~100 tok/s), still
below the 110 single-stream gate; dense GEMV (5.3 ms), quantization launches (~1.5 ms) and ~2 ms launch
gaps remain.  Dense stream-K is closed as not worth shipping: large-row grids are saturated (tile T32
LDR4 128t beats shipped on qkvz/head/etc.) and grid-starved mixdown is already 0.09 us/token with the
shipped deep K-split; r34 splitk arms are slower.  Gates unchanged: verify argmax 198, max|dlogit|
1.152e+00, KL 5.937e-03; single-MTP exact; smoke/r26 pending final re-run.  Unfixed tooling: GEMV log
0 lines, `--profile` chunk256 `std::length_error` and 3664-token fault, r34 stale-token max|d| column.


**Updated by R158 (2026-12-29):** fused producer+Q8 kernels (`hc_norm/pre/tail`, swiglu, hc_post+norm),
single-token `gemv_multi1` (GDN/attention/FFN job groups) and `k_moe_combine_shared` (+hc_post) remove
~630 launches/token (~15/block GDN, ~18/block attention) with chunk-64/128/256 logits cmp-identical to
R157.  p2100 ctx4096 chunk64: decode **58.7 -> 66.6 tok/s** (17.0 -> 15.0 ms/token), prefill **732 -> 770
tok/s**.  p3664 ctx8192: prefill 899 -> 908 tok/s, decode 62.6 -> 66.9 tok/s.  End-to-end 236,625-token
prompt at ctx 262144: prefill **604.239 s = 392 tok/s** (R154 234,560 tokens 365 tok/s), decode 16
tokens **64.5 tok/s** (median 15.52 ms/token, p90 15.69).  Tooling: GEMV log records `gemv_dev`; prompt
longer than `--ctx` returns rc 2 instead of overflowing; `--profile --prefill-chunk 256` runs on the
236K prompt and p3664 ctx8192; chunk refs `/tmp/ref{64,128,256}.bin` regenerated; r34_tile stale-row
max|d| fixed.  Verify KL 5.937e-03 / argmax 198, smoke rc0, r26 549/549, single-MTP exact.


**Updated by R159 (2026-12-29):** decode-latency pass (bit-identical producer→Q8 fusions, QSA
histogram/parallel suffix, router bitonic/syncwarp, attention prefetch/split, deep GEMV dispatch and
`moe_union_bx` cap) also cuts the 236,625-token ctx262144 prefill to **491.285 s = 482 tok/s** (R158
604.239 s = 392 tok/s) and decode 16 tokens to **77.1 tok/s** (median 12.95 ms/token, p90 13.32; R158
64.5 / 15.52).  p3155 chunked prefill 64/128/256 = 769/871/935 tok/s; p3664 ctx8192 chunk256 prefill
933 tok/s, decode 82.0 tok/s.  Verify argmax 198 / max|dlogit| 1.152e+00 / KL 5.937e-03; chunk
64/128/256 logits cmp-identical to R158 refs; smoke rc0, r26 549/549, hybrid and single-MTP text
identical.  Optional T32 LPR4 128t large-row dispatch evaluated (r34) but no end-to-end gain and it
re-associates chunk32 sums, so not shipped.  Still open: single-stream >=110 tok/s at 256K (remaining
profile is dense GEMV/attention/GDN compute).

**Updated by R160 (2026-12-29):** second decode-latency pass: router warp-shuffle bitonic
(`11.90 us` vs `16.45`), flat active-block ranges for multi-job deep GEMV (360 cap for M>=1024),
fused `k_hc_up_pre_quant` (up GEMV + pre-quant to non-overlapping tail), single-token attention
micro-fusions (`qg+qnorm+rope`, `hadamard+gate_quant`, `hadamard64_pair`), QSA single-block top-k
for `n_pool <= 2048`, and `k_hc_down_tail_quant` 52x320 grid (260 rows exact).  p2100 4K decode
**~81-82 -> 85-87 tok/s** (median ~12.0 -> ~11.2-11.3 ms/token); p3155 chunk64/128/256 = 772/871/939
tok/s; p3664 ctx8192 chunk256 prefill 942 tok/s.  Shared-memory sort stages now use full
`__syncthreads()` (a wave-local `__syncwarp()` barrier pattern broke chunk logits on the cross-wave
stage); `--verify` 198 / 1.152e+00 /
5.937e-03, smoke rc0, r26 549/549, chunk 64/128/256 and hybrid logits cmp-identical, single-MTP and
p2100/p5336 text identical.  **Long 236K R160:** prefill 498.710 s = 474 tok/s (R159 482, drift), decode 16 tokens **79.5 tok/s**, median **12.31 ms/token** (p90 13.92, min 12.13, max 13.98; R159 77.1 / 12.95); text matches R159.

**Updated by R161 (2026-12-30):** third decode-latency pass: decode-loop `g_nb=1` fix, `hc_up`
8-lane groups, direct `g_x` residual handoff, device-only head + final-sync wall timing, single-token
device PLE persistent ring + shared-staged gate kernel (`107 -> 52.55 us`) with bit-exact glibc
`expf` port (`g_expf`), router+shared-expert swiglu fusion (40 fewer launches/token), and attention
K-rotate/write, qg+qnorm+rope+Hadamard, and combine+post-gate fusions.  p2100 4K decode
**85.7-86.0 -> 89.0-90.0 tok/s** (median 11.53-11.62 -> **10.99-11.22 ms/token**, p90 11.48-11.61,
timer now includes the final sample sync); p2100 chunk64 prefill ~19.3-19.6k tok/s.  Gates:
`--verify` 198 / 1.152e+00 / 5.937e-03, chunk 64/128/256 and hybrid p275 logits cmp-identical to
R160 refs, p275 chunks 8/16/64 and p2100 state-load logits match R160, smoke rc0, r26 549/549,
single-MTP vs non-MTP text identical.  Long 236K and serve/batch not re-measured this rung; still
open: single-stream >=110 tok/s (remaining dense GEMV/attention/GDN + 248320-row head).
