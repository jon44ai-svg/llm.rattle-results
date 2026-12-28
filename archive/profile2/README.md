# profile2 — engine-v11 per-phase timers (2026-12-27)

Machine/threads: **VM (AMD EPYC 9D64, AVX-512), single thread
`taskset -c 1` [VM t1]** (cpu1 quietest in /proc/stat delta sample),
unproved Rattle build, real `Qwen3-0.6B-Q4_K_M.gguf`
(H=1024 L=28 NQ=16 NKV=8 D=128 I=3072 V=151936 tied).
Workload pp128 (`../engine-v11/ids_pp128.txt`) + gen128
(= 1 prefill token + 127 decode steps, pos 128–254).
Nothing published, nothing edited outside this dir.

Run: `bash build.sh && python3 run_profile.py`
(4 rounds interleaved: prof_orig / prof_rep, uninstrumented
`../engine-v11/engine_v11` ctl_orig sandwich ×3; logs `run_*.txt`,
`summary.txt`, `results.json`; `run_profile.py --summary-only`
regenerates summary from results.json).

## Instrumentation / correctness

`transform.py` (anchor-asserted, 22 replacements) derives
`engine_profile.rt` from `../engine-v11/engine.rt`: `Instant` timers
around existing `main` segments into 22 prefill + 21 decode `Prof`
buckets, printed `prof <p|d> <name> ns=`. Only non-timer change:
decode `matvec_rep(wo/down)` split into `quantize_input` +
`matvec_q_rep` (exactly its body) so quantize times apart; plus a
qstats snapshot after prefill (quantize_block-only subset).
Model types from GGUF header: q/k/wo/gate/up all Q4_K; **attn_v and
ffn_down are 14×Q4_K + 14×Q6_K**; token_embd/logits Q6_K
(Q4 381.7M elem, Q6 214.3M; orig 390.5 MB, repacked 457.7 MB —
matches engine weights line exactly).

Correctness: gen_sha `6f9867799d6f` identical across all 11 runs
(ctl + prof × both modes, = v11 bench); Q1 smoke = Paris ids.
Bucket sums leave `other` = 0.01% prefill / 0.08% decode.
Timer overhead inside noise: ctl_orig pp 54.16 / dec 29.52 median
vs prof_orig pp 54.00 / dec 28.08 (ranges overlap; paired rounds
mixed sign).

Window caveat: absolutes this window ran ~4–6% under the stated
v11 medians (pp56 / decode30; ggml pp117 / tg38). **Percent shares
are the claim** (median of 4, ranges in summary.txt; a steal spike
landing in one segment widens a few bucket ranges, e.g. mm_down
17.3–20.4%). ms/unit below = share × stated median
(pp 17.857 ms/tok, decode 33.333 ms/step; ggml 8.547 / 26.316).
Load+repack (~1.6–2.3 s) excluded from both phases, as in v11 timing.

## Prefill breakdown — orig-drop chunk64 (best pp)

| bucket | % | ms/tok |
|---|---:|---:|
| mm_down (½Q4 ½Q6) | 18.09 | 3.231 |
| mm_up + mm_gate (Q4) | 15.55 + 15.30 | 2.776 + 2.732 |
| mm_q + mm_wo (Q4) | 9.94 + 9.79 | 1.774 + 1.748 |
| mm_v (½Q4 ½Q6) | 5.94 | 1.061 |
| **resid (scatter-add out_c→xc)** | **5.14** | **0.918** |
| mm_k (Q4) | 4.85 | 0.866 |
| attn (SIMD) | 4.24 | 0.757 |
| transpose (q/k/v/gate/up out) | 2.01 | 0.358 |
| qk_norm_rope_kv / silu | 1.62 / 1.62 | 0.290 / 0.289 |
| quant_repack total (4 sites) | 3.51 | 0.627 |
| final_logits (once, /128) | 1.27 | 0.227 |
| norms / embed / zero / sample / other | 0.45 | 0.080 |
| **matmat total** | **79.89** | **14.266** |
| everything else | 20.11 | 3.591 |

Matmat = 440.4M MAC/tok at **30.9 GMAC/s** (pure-Q4 roles
322.96M elem at 32.7 GMAC/s; mixed v+down implies Q6 ≈23.4 GMAC/s
solving per-type rates; per-role 31.7–33.9 Q4, v 27.7, down 27.3).
ggml pp117 gap = 9.31 ms/tok: zeroing *all* non-matmat only reaches
70 tok/s; hitting 117 with non-matmat fixed needs matmat **2.88×**
(14.27→4.96 ms). Matmat 1.5× ⇒ 76 tok/s, 2× ⇒ 93, 3× ⇒ 120.
Data movement is the #2 block: resid+transpose+quant_repack =
10.66% (1.90 ms/tok). Resid alone (5.14%) is the strided
`xc[t*h+i] += out_c[i*t_count+t]` loop — cache-hostile on the xc
side. Attention is down to 4.24% (scalar era: 17.9% in profile/).

Repack chunk128 prefill (pp 46.1 vs 54.0 raw medians, RSS 514 vs
873 MiB): same shape, matmat 81.49% share but raw matmat
17.7 vs 14.8 ms/tok (+19%) despite chunk128 vs 64 — weight
extract/transpose inside `matmat_rep_*` costs more than orig n4
unpack saves. One repack win: final_logits raw 10.0 ms once vs
orig-drop 30.2 ms (arena int-simd Q6 matvec vs r32 repack kernel).

## Decode breakdown — prof_orig (decode code identical both modes)

| bucket | % | ms/step |
|---|---:|---:|
| **mv_logits (Q6 tied emb)** | **22.66** | **7.553** |
| mv_down (½Q4 ½Q6) | 13.05 | 4.350 |
| mv_up + mv_gate (Q4) | 12.49 + 12.23 | 4.164 + 4.076 |
| attn (SIMD, avg pos ~191) | 10.39 | 3.462 |
| mv_q + mv_wo (Q4) | 8.44 + 8.22 | 2.814 + 2.741 |
| mv_k + mv_v | 4.42 + 4.21 | 1.474 + 1.404 |
| silu / kv_write | 0.83 / 0.68 | 0.277 / 0.227 |
| quant_wo+down / norm_quant total | 0.75 / 0.56 | 0.252 / 0.186 |
| head_norm+rope / sample / resid+embed+other | 0.33 / 0.12 / 0.14 | 0.113 / 0.040 / 0.047 |
| **matvec total** | **85.93** | **28.642** |
| everything else | 14.07 | 4.691 |

Per-type solve (pure-Q4 roles + mixed v/down + Q6 logits):
**Q4 matvec = 18.01 ms/step (54.0%), 226.6 MB repacked at
12.6 GB/s; Q6 = 10.55 ms (31.7%), 231.0 MB at 21.9 GB/s**
(logits 167.7 MB at 22.2, implied Q6 v/down 21.1). Q4 kernel is
op-bound (nibble extract/casts), Q6 near stream bandwidth — same
verdict as profile/, now with exact mixed-type accounting.
ggml tg38 gap = 7.02 ms/step: zeroing all non-matvec only reaches
34.9 tok/s, but **Q4 at Q6's bandwidth closes the gap alone**:
Q4→20 GB/s saves 6.67 ms ⇒ 37.5 tok/s; →22 GB/s saves 7.70 ⇒
39.0 tok/s (> ggml 38). Attention 10.39% at pos~191
(21.9M FMA/step, 6.3 GFMA/s; scalar era 33.7%) scales linearly:
at pos 1024 attn ≈18.6 ms, total ≈48.4 ms/step (20.7 tok/s) if
the rest is fixed. Quantize_block-only subset = 1.03% of decode
(3.51% of prefill, = quant_repack buckets); norms/rope/sample/
embed/resid together <1.2% — not levers.

Decode layout anomaly (flag, don't over-claim): prof_rep decode
buckets shift vs prof_orig (mv_logits raw 8.97 vs 8.04 ms/step,
kv_write 0.38 vs 0.24) while totals overlap (28.61 vs 28.08 tok/s
medians) — same decode code, so allocation/page-placement
sensitivity of the repacked tensors. Headline decode table uses
prof_orig.

## Top targets

**Prefill**
1. **Matmat throughput (79.89%, 14.27 ms/tok, 30.9 GMAC/s).**
   Wider row tile sharing act load+cast (n4→n8/16), i8-dot
   formulation; Q6 matmat (23.4 GMAC/s implied) lags Q4 (32.7).
   1.5× ⇒ pp76, 2× ⇒ pp93; ggml 117 needs 2.88× with rest fixed
   (AVX-512-VNNI ceiling on this VM — portable SIMD won't match;
   retest transfer on 3450U AVX2).
2. **Data movement (10.66%, 1.90 ms/tok): resid 5.14% +
   transpose 2.01% + quant_repack 3.51%.** Blocked (tile) transpose-
   add for resid, blocked transpose_rt, fuse into matmat epilogue
   where possible. Resid→0.1 ms alone ⇒ pp58.7 (+4.8%); halving
   the block ⇒ ~pp59. Cheap vs kernel work, do first.
3. Attn+qk_norm_rope_kv+silu = 7.48% (1.34 ms/tok); attn grows
   with context, silu is scalar exp (86k/tok). Small easy win:
   orig-drop final_logits via repack r32 kernel instead of arena
   matvec saves ~20 ms/pp128 ≈ +0.9% pp, bit-identical per
   repack-kernel contract.

**Decode**
1. **Q4 matvec kernel (54.0% of step, 12.6 vs Q6 21.9 GB/s).**
   Pre-split nibbles at repack / i8-lane dot / fewer casts.
   →20 GB/s ⇒ 37.5 tok/s, →22 ⇒ 39.0 ≈ ggml tg38. Biggest single
   lever in either phase relative to its gap.
2. **Logits Q6 bloat (22.66%, 167.7 MB repacked vs 127.6 MB
   orig).** Slim Q6 repack (276→~216 B/block) saves ~1.75 ms/step
   at current BW ⇒ ~31.7 tok/s alone; requantizing tied-emb
   logits to Q4 only pays after target 1 and is a quality change.
3. **Attention scaling (10.39% @pos191 → ~39% @pos1024).**
   GQA pair-sharing in decode (each KV head read by 2 Q heads),
   reduce_sum restructure. Prerequisite for long-context claims.
   Small: kv_write scalar copy 0.68% → SIMD copy like prefill.

## Files

- `transform.py`, `engine_profile.rt` (generated), `build.sh`,
  `engine_profile`, `run_profile.py`, `run_*.txt` (11 runs),
  `summary.txt`, `results.json`, `smoke_q1.txt`,
  `run_profile_stdout.txt`.
