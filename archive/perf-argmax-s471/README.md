# perf-argmax-s471 — decode argmax fuse logits probe, exact (s471, 2026-12-28)

Foreign-C micro spike + audit only; shipped `engine-v19-kvauto`
and candidate `engine-v19-kvauto-decode2` untouched, nothing
integrated, no promotion (Jon's call). Disjoint dir on
`quill/s471`. No downloads, no VNNI, no Qwen 3.5/3.8/4.

## Audit: fusion already shipped (s153), what remains

`argmax_r32_q6` (s153, engine-v18-argmax) is present verbatim in
shipped `engine-v19-kvauto/engine.rt:1677` and in decode2
(`:1678`), and range-split in threaded (kind 9). Greedy
(`temp<=0 && !debug && !score && rep_kind==2`, decode step and
repack prefill final token) computes the Q6 r32 logits matvec
and selects best value/index in-register per 32-row group:
no `logits[151936]` store, no separate argmax pass.

Remaining unfused / overhead, by path:

| path | form | why / price class |
|---|---|---|
| greedy decode + prefill-final, repack Q6 out | fused `argmax_r32_q6` | shipped; residual = `mask_bias` load 151936 f32 = 608 KiB/step + gt/2 selects/`cur+=32` per group (4748 groups) |
| sampling `temp>0` | full logits + `sample_token` | needs distribution/top-k (s472 row); not argmax-fusable as-is |
| `--debug` | full logits | top5 + checksum need all logits |
| `--score` | full logits | logsumexp/NLL need all logits |
| prefill-final, `--prefill orig-drop` (`arena_opt.is_some()`) | arena matvec + `argmax_masked_simd` | once per prompt, not per decode step |
| output `rep_kind != 2` (non-Q6 / non-qualifying shape) | `matvec_q_rep` + `argmax_masked_simd` | no fused kernel for Q4 r64-nib / fallback output; Qwen3-0.6B tied head is Q6 so shipped path is fused |

Mask structure (measured from `Qwen3-0.6B-Q4_K_M.gguf`
`tokenizer.ggml.token_type`, 151936 entries): NORMAL 151643,
UNUSED 267, CONTROL 20, USER_DEFINED 6. Generatable =
NORMAL/UNKNOWN (+ stop/think specials), so masked ids are
exactly the last 293 ids (151643..151935) = last 10 of 4748
row-groups (groups 4738..4747). The 608 KiB `mask_bias` stream
per decode step is therefore 99.8% zeros.

Candidate exact refinement ("split"): run the fused loop
bias-free for groups `[0, first_masked_group)` and with the
existing bias add for `[first_masked_group, groups)`, where
`first_masked_group` is computed once at startup from the mask
(generic: applying bias from the first masked group onward is
exact for any mask, since bias is 0.0 on generatable lanes and
`x + 0.0 == x` for all finite x and ±0; NaN lanes stay NaN and
fail strict-`>` either way). For Qwen3-0.6B this skips 4738 of
4748 bias vector loads. Same init (-1e6, idx 0), strict-`>`,
smallest-index tie-break as `argmax_masked_simd`.

This probe prices: cur (shipped epilogue), curAA (A/A control),
split (exact candidate), nobias (upper bound, not exact alone),
unfused (store logits + separate masked argmax pass, re-pricing
the s153 fusion itself). Epilogue-only C micro (AVX2, 4x
`__m256` = 32 lanes, mirroring `argmax_r32_q6`): `out_acc`
synthesized in-register (`acc += inc`, common to all variants,
labelled dilution), `mask_bias` rotating over 32 buffers
(19.5 MiB) so it is not L2-hot; in-engine it is evicted by the
167.7 MB Q6 head stream each step, so rotating is a model, not
DRAM-exact. Absolute us/step delta is the translation input,
not the epilogue ratio.

## Hypotheses (written before runs, rule 12)

- H1 (exactness): cur, split and unfused all return the scalar
  oracle index (`argmax_masked_simd` semantics: init -1e6/idx0,
  strict `>`, masked -1e30, smallest-index tie) on random
  logits and adversarial cases [VM t1]: ties across lanes and
  groups, masked global max, all values < -1e6, max in first
  group, max in tail masked-region group (generatable special),
  NaN lane, +0/-0 tie, all-masked-but-one. Why: split only
  drops `+0.0` adds on provably generatable lanes.
- H2 (bias price): split vs cur paired per-round median
  epilogue time [VM t1, rotating32] is >=1.5x faster, absolute
  saving 5-30 us/step. Why: 608 KiB bias stream at effective
  20-100 GB/s (L3/DRAM mix under sibling load) = 6-30 us;
  gt/select/cur compute is 4748 groups x ~12 vector ops, a few
  us, common to both.
- H3 (decode translation): H2 saving / decode step (32.7 ms at
  bench-fair6 30.55 tok/s [VM t1]; profile2 normed 33.3 ms) is
  0.02-0.09% — far below a 1.01 decode gate. Even the full
  unfused->cur delta is <0.2% decode (s153 ceiling: sample
  bucket 0.12% + 608 KiB store vs 167.7 MB head weights).
  Predicted verdict: no integration claim; split is an exact
  free bundle-only change if argmax is touched for other
  reasons, not worth its own promotion/bench cycle.
- H4 (noise floor): curAA/cur paired median [VM t1] within
  0.98-1.02; per-round range may exceed +-5% at loadavg ~6.8
  (wave16 siblings). Component ratios inside the A/A range are
  inconclusive, not wins.
- H5 (unfused re-price): unfused epilogue+pass >=1.8x cur
  epilogue time [VM t1, rotating32] (extra 608 KiB store +
  608 KiB logits reload + bias reload), absolute delta
  <60 us/step, confirming s153 fusion was structural, not a
  measurable decode win.

Gate: integration/bundling claim only if H1 exact AND modelled
decode gain >=1.01. H3 predicts the gate fails on arithmetic;
then the row closes as priced-null with split recorded as
bundle-only. Exactness failure of split at any case kills the
candidate regardless of speed.

## Hypotheses checked (2026-12-28, `run.txt`; wall-clock first
attempt in `run_wall_contended.txt`)

Method note: first runs used wall clock at loadavg 12-13.5
(wave16 siblings, 9-15 runnable on 4 vCPU): absolutes inflated
~11x (cur ~296-306 us) and A/A paired range [0.33, 2.20] —
unusable. Timing switched to `CLOCK_THREAD_CPUTIME_ID`
(excludes steal/descheduling), 25 rounds x 100 iters, order
rotated, bias rotating 32 buffers, `taskset -c 3` [VM t1].
Hypotheses above were not edited. Micro split branches per
group on `rg >= first_masked_group`; an engine form would split
the loop in two, marginally better, immaterial to the gate.

| # | predicted | measured [VM t1, CPU-time] | verdict |
|---|---|---|---|
| H1 | cur/split/unfused == oracle, all cases | 24/24 PASS both runs (random, ties, masked max, all < -1e6 -> idx0, first-group max, tail-special max, NaN + +0/-0 tie -> 200, all-masked-but-one with first_masked_group=0) | held |
| H2 | split >=1.5x cur epilogue, saving 5-30 us/step | paired median 1.435 / 1.531 (2 runs), median cur 26.79/28.69 us -> split 18.35/19.38 us, saving 8.4/9.3 us/step; nobias 18.48/18.98 us ~= split (tail 10 groups negligible) | held (run1 ratio just under the 1.5 line; saving inside range) |
| H3 | saving 0.02-0.09% of decode, << 1.01 gate | 9 us / 32.7 ms = 0.028% decode; gate needs ~327 us/step, ~35x more than exists | held |
| H4 | A/A median 0.98-1.02, range may exceed +-5% | CPU-time A/A median 0.984/0.998, range [0.52, 1.18]; wall-clock A/A failed outright (see method note) | held on CPU-time; wall-clock inconclusive |
| H5 | unfused >=1.8x cur, delta <60 us/step | unfused 51.67/54.84 us = 1.92x/1.89x cur, delta 24.9/26.2 us/step = 0.08% decode | held |

## Verdict

Fusion is already shipped and exact; the only residual on the
greedy path is the 608 KiB `mask_bias` stream (99.8% zeros,
masked = last 293 ids / last 10 groups), worth ~9 us/step =
0.028% decode [VM t1, modelled from epilogue micro]. Split-loop
bias-skip is exact (H1, generic for any mask via
first_masked_group) and removes essentially all of it
(split ~= nobias), but the 1.01 integration gate fails by ~35x:
**priced null, bundle-only** — take it free if `argmax_r32_q6`
is touched for another reason (e.g. threaded range split or a
Q4-output fused argmax), do not spend a promotion/bench cycle
on it. Unfused paths (sampling/debug/score/orig-drop-prefill/
rep_kind!=2) are priced at +25 us/step where they occur and
remain by necessity (distribution/top5/logsumexp) or
once-per-prompt; s153 fusion confirmed structural (0.08%
decode), consistent with its ceiling analysis. No engine
change, no promotion claim.
