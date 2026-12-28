# engine-v18-argmax — s153 fused greedy argmax (2026-12-27)

engine-v17 + anchor-asserted `transform.py`: greedy (`temp<=0`,
`!debug`) with Q6_K repacked output (`rep_kind==2`, Qwen3-0.6B
tied token_embd, 151936×1024) uses new `argmax_r32_q6` — the
exact `matvec_r32_q6` per-32-row-group accumulator, `mask_bias`
lanes added in-register, strict-`>` SIMD select of best
value/index per group, smallest-index tie-break in the final
reduce (init −1e6, masked bias −1e30: identical semantics to
`argmax_masked_simd`). **No `logits[151936]` store, no separate
argmax pass** at the decode step and the repack-mode prefill
final token. Sampling (`temp>0`), `--debug` (top5/checksum),
orig-drop prefill (arena matvec) and non-Q6-repack outputs keep
the full-logits path untouched. Per-row arithmetic order
unchanged; no numerics change on the greedy path.

Build: `bash build.sh` (unproved `-O3`, compiler
`~/workspace/openrattle-01736db1/rattle/build/rattle`); engine.rt
6,523 lines sha256 `057262cb…ba5`; binary 756,128 B (v17
747,392 B). Model sha256 `ac2d9771…` (verified prefix).

## Gates — PASS

- **Simplify: zero notes** in `build.log`.
- **Paris**: "The capital of France is **Paris**." (`run_paris.txt`).
- **gen_sha identical**: pp128 gen128 `6f9867799d6f` single-valued
  across all 12 bench runs (v17/v18 × rep/orig × 3 rounds).
- **Debug path identical**: `--debug` top5/gen/checksum diff vs
  fresh-built v17 empty (`run_paris_debug.txt`).
- **Sampling path**: `--temp 0.7 --top-k 40 --seed 42` runs,
  Paris (`run_paris_temp.txt`).

## Bench [VM t1] paired — noise-bound, no speed claim

`ROUNDS=3 python3 bench.py` (`bench.txt`), pp128 gen128,
`taskset -c 3`, order rotates. **Extreme sibling contention**
(loadavg 8.6→6.6; decode absolutes 3.4–5.7 tok/s vs ~30 quiet):
paired ratios swing ±30–80% round to round, prefill control
included (v18rep paired_pp [1.704, 0.749, 1.218], paired_dec
median 0.985 [1.143, 0.674, 0.985]; v18orig paired_pp
[0.678, 1.811, 0.896], paired_dec median 1.070
[1.070, 1.097, 0.981]). Magnitudes untrusted; re-bench quiet
before quoting.

Ceiling says why: profile2 decode sample bucket is 0.12%
(0.040 ms/step of 33.333) and the eliminated logits store is
608 KiB against 167.7 MB of Q6 weights in `mv_logits`
(22.66%, 7.553 ms/step) — total saving ≲0.07 ms/step,
**≲0.2% decode**, below this VM's paired noise floor even
quiet (±~2.5% per v17 README). Value is structural (one less
pass + store, exact greedy), not a measurable decode win;
keep if free, don't chase further (bias load 608 KiB remains;
mask-specials shortcut would be model-specific).
