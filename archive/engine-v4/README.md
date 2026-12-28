# engine-v4 — n4 prefill integration (2026-12-26/27)

Machine/threads: **VM (AMD EPYC 9D64, 4 vCPU), single thread
`taskset -c 3` [VM t1]**, unproved Rattle build, real
`Qwen3-0.6B-Q4_K_M.gguf`. Copied from `../engine-v2` by
`transform.py` (assert-checked patches; rerun it to regenerate
`engine.rt`). No Colab, nothing published, nothing edited
outside this dir.

Run: `bash build.sh && taskset -c 3 ./engine_v4
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf --prompt "What is the
capital of France?" --gen 32`; benches: `python3 bench.py`
(pp128 gen16 + Q3 gen128, v4-origdrop / v4-repack /
engine-repack interleaved, order rotating per round; summary
`bench.txt`).

## What changed vs engine-v2

Prefill Q4 tlane4 → **perf-prefill2 `n4`** (named accumulators,
scales/mins precomputed per (row-tile, block); attn_q T=128
28.2–28.3 vs tlane4 24.5–24.9 Gelem/s [VM t1]), in **both**
prefill paths:

1. **Orig layout** (`--prefill orig-drop`): `matmat_tlane4_q4`
   replaced by `matmat_n4_q4` = perf-prefill2 `variants.rt`
   `q4_n4` verbatim except fn name, dropped unused `at16`
   param, `q4k_scale_min` → `scale_min`. Arena kept through
   first prefill, dropped before decode (unchanged).
2. **Repack-native** (default `--prefill repack`, no arena):
   `matmat_rep_q4` inner loop gets the same n4 treatment —
   array accumulators `s_acc[i]`/`acc_a[i]` become named
   `s_acc_0..3`/`acc_a_0..3` etc. (scales/mins were already
   precomputed there); r64-nib → `wu_all` transpose unchanged.
3. **Q6 unchanged — tlane is the best variant.** perf-prefill2
   ffn_down Q6_K T=128: tlane 21.4 Gelem/s, every named/R>1/
   dual/f32/l16 variant cliffs to 2.5–7.4 (full-unroll codegen).
   Engine-v2 already ran tlane Q6 (orig) and named-single-row
   tlane-shape Q6 (repack), so both stay as-is.

Untouched: repacked decode (r64-nib/r32-i8), tokenizer,
sampler, streaming load, RSS reporting. Same integer S/M/T
and per-row f32 epilogue order (b ascending) ⇒ bit-identical.

Note on `n2d64` (29.2 attn point value): not adopted — task
specified n4, and perf-prefill2 left n2d64 stream-untested
while n4/n4d64 have streaming numbers; n4 is the control with
the clean +14–20%.

## Correctness: PASS — bit-identical

- Q1 text prompt, both modes (`run_q1_text.txt`,
  `run_q1_origdrop.txt`): prompt_ids/gen ids/checksum
  diff-identical to each other and to
  `../engine-v2/run_q1_text.txt`; text "The capital of France
  is **Paris**.", checksum `-18227157389004.9257812500`.
- Bench checksums identical across all 18 runs and equal to
  engine-repack/engine-v2: pp128 `-86947640145379.765625`
  (9/9), Q3 gen128 `-742640486125744.0` (9/9). This pins
  n4-orig == n4-repack == tlane4-orig prefill.

## Timings [VM t1] (`bench.txt`, load avg 0.7→1.3)

pp128 prefill tok/s (3 rounds, median [range]) and Q3
decode128 tok/s (127 steps):

| | pp128 prefill | Q3 prefill (42) | decode128 | peak RSS pp128/Q3 |
|---|---:|---:|---:|---:|
| **v4 orig-drop (n4)** | **38.3** [37.5–38.4] | **29.7** [29.3–30.5] | 22.0 [21.1–22.0] | 870k / 857k KiB |
| v4 repack (n4, default) | 32.2 [31.2–32.3] | 24.5 [24.3–24.7] | 21.7 [20.5–22.0] | **489k / 495k KiB** |
| engine-repack (tlane4) | 34.7 [34.3–35.0] | 26.2 [26.0–28.1] | **23.6** [23.2–24.0] | 878k / 884k KiB |

- **n4 orig-drop pp128 38.3 vs tlane4 34.7 = +10%** engine
  level (kernel +14% attn_q, diluted by Q6 tlane + non-matmat;
  perf-prefill2 extrapolated ~39 from 35 — landed 38.3).
  Q3-prompt prefill +13% median.
- **n4 repack-native 32.2** vs engine-v2 repack quiet-window
  29.3–29.8 (≈+8–10%, cross-session) — named accumulators
  help there too, but the r64-nib transpose still costs:
  −16% vs n4 orig, −7% vs tlane4 orig. It buys peak RSS
  489k vs 870k KiB. Closing the gap needs a decode layout
  whose rows are n4-ready without transpose (unchanged
  conclusion from engine-v2, now against a faster orig).
- Decode128: v4 21.7–22.0 vs engine-repack 23.6 (−7%) in the
  same interleaved rounds. Decode kernels are untouched
  repack; this is the inherited engine-v2 delta (masked
  top5/argmax scan over 152k ids per step; engine-v2 README
  saw the same direction, 23.5 vs 25.5 best-quiet), not n4.
- Load: v4-repack 1.4–1.6 s, v4-origdrop 1.6–2.0 s (first
  run 3.3 s cold), engine-repack 1.4–1.5 s (no tokenizer).

Tradeoff unchanged in shape, better numbers: orig-drop is
the fast prefill (38.3 pp128) at 870k KiB peak; repack
default is 32.2 at 489k KiB peak, arena never resident.

## Files

- `engine.rt`, `transform.py`, `build.sh`, `engine_v4`,
  `bench.py`, `bench.txt`
- `ids_q1.txt`, `ids_q3.txt`, `ids_pp128.txt`, `decode.py`
  (copied from engine-v2)
- `run_q1_text.txt`, `run_q1_origdrop.txt`
- `run_{pp128,q3gen128}_{v4origdrop,v4repack,repack}_{1,2,3}.txt`
