# bench-s564-swiglu-staging — SwiGLU staging quiet rerun (s564)

Quiet rerun owed by s466 (`bench-s466-swiglu`): block-staged
prefill SwiGLU+quantize fusion on shipped `engine-v19-kvauto`
(default `--kv f32`), Qwen3-0.6B Q4_K_M, `--prefill orig-drop
--chunk 64`, [VM t1] `taskset -c 3`, rotation-interleaved same
session. s466 proved both stagings bit-identical; speed was
inconclusive (loadavg 2.80–13.13, paired spread 0.098–0.46).
Decode staging is s496's owed rerun, NOT this row (group:
prefill; disjoint from wave35 siblings).

Arms (transform.py copied from s466, anchor-asserted against
current shipped source; generated `engine_ftmp.rt` /
`engine_fact.rt` must diff-empty vs s466's copies):

- `ship`: shipped source unmodified. Per layer-chunk: gate/up
  matmats, scalar SwiGLU over all `n*ffn` writing `act_c`, then
  `quantize_repack(act_c)` (`quantize_block` + strided ActsT
  scatter), down matmat.
- `ftmp`: per (token, 256-block) SwiGLU into contiguous
  `[f32; 256]` tmp (same f32 expression/order), immediately
  unchanged SIMD `quantize_block(tmp)`, scatter exactly as
  shipped; `act_c` never written by the SwiGLU pass. Saves the
  `act_c` dirty write + cold re-read (768 KiB/layer-chunk at
  n=64, ffn=3072).
- `fact`: same staging into the `act_c` block slice, quantize
  from it immediately. Saves only the cold re-read; control
  separating the two traffic terms.

Exactness argument (s466, re-verified here): identical silu f32
values into identical `quantize_block`, identical scatter
indices/values, identical tail zeros => ActsT bit-identical =>
gen ids bit-identical. `stats.ns` excludes the fused quantize,
so the engine `quant` ms line is accounting-only across arms;
calls/blocks must match.

Workloads: primary pp512 gen8 (ids_pp128 x4, chunk64), 11
rounds x 3 arms (s466 pre-registered 7; raised to 11 because
the effect ceiling is sub-1% and median-of-11 paired ratios
resolves it against round noise better — gate fractions scaled
accordingly, thresholds unchanged). Secondary pp128 gen32, 5
rounds (identity pin + consistency). s147 naive fusion stays
ruled out, not retested.

## Hypotheses

Written before any s564 build/run (Jon rule 12):

- H1 identity [VM t1]: pp128 gen32 gen_sha `ff4a1374eb22`
  every arm/run (s463/s466 pin); pp512 gen8 gen_sha
  `63db45683bfb` every arm/run (s466 measured); quant
  calls/blocks 17840/124784 (pp128) and 58136/406928 (pp512)
  identical across arms. Why: exactness argument above; only
  loop staging changes, and s466 already held this under load.
- H2 ftmp speed [VM t1]: pp512 paired pp vs ship median
  0.998–1.008. Why: ceiling small — s147 profile silu 1.62% +
  quant_down 1.32% of prefill, fusion saves only the act_c
  write+re-read fraction (~0.2–0.5%); block staging keeps
  silu/quantize/scatter in shipped vectorizable shapes, so no
  s147-style regression expected. Ship-candidate gate (s466,
  unchanged): paired median >= 1.005 AND >= 8/11 rounds > 1.0
  (s466: >= 5/7); below that, drop the fusion — ceiling does
  not justify shipped-engine churn.
- H3 fact speed [VM t1]: pp512 paired pp vs ship median
  0.998–1.006, and fact <= ftmp + 0.003. Why: fact keeps the
  act_c dirty write ftmp removes; if fact > ftmp materially,
  tmp-array codegen, not traffic, is the term that matters.
- H4 pp128 consistency [VM t1]: pp128 paired pp medians same
  sign/order as pp512 within ±0.01. Why: same per-token work;
  pp128 shorter, contention noise larger.
- H5 decode [VM t1]: paired decode vs ship within 0.97–1.03
  (pp128 gen32). Why: decode code untouched; gen32 noise is
  the risk to this band.
- H6 quiet gate [VM t1]: absolutes quotable only if ship
  pp512 median >= 50 tok/s (quiet bench-fair6 ship pp128
  65.75; s466 steal gave 8.71–10.22) — loadavg alone missed
  steal in s496, so the absolute is the gate. If paired pp512
  spread (max-min) > 0.02, a sub-1% effect is inconclusive
  and the H2 gate cannot pass on this evidence. Abort rule:
  after pp512 round 3, if spread > 0.05 and load1m > 3, stop
  (s466/s496 precedent: remaining rounds cannot change the
  verdict, only steal sibling CPU); exactness from completed
  runs. Wave35 siblings share this 4-vCPU VM, so contention
  is the main risk to this row being "quiet" at all.

## Hypotheses checked

The quiet window never existed. Load1m was 1.38 at the first
run and 3.89–16.58 thereafter (wave35+ siblings benching
concurrently on the 4-vCPU VM); ship pp512 median 9.27 tok/s
[VM t1] vs ~65 quiet (~7x steal, same as s466). 10 of 33
pp512 runs were OOM-killed (rc=-9, rounds 4–7, sibling memory
pressure; engine peak hwm ~959 MB pp512) and `run.py`'s
summary then crashed on their `None` pp — `results.json` /
`summary.txt` here are generated post-hoc from `run.log`
(disclosed in both), and run.py's median now filters `None`.
Deviation disclosed: the H6 abort rule (stop after round 3 if
spread > 0.05 and load1m > 3) was pre-registered but not
implemented in run.py and the run was backgrounded unmonitored,
so it ran all 48 runs (~52 min wall) into contention instead
of aborting — the s466/s496 mistake repeated at the process
level, not the design level. Completed: 38/48 runs rc=0
(pp512 23/33, pp128 15/15). Evidence: `run.log`,
`run_*.txt`, `results.json`, `summary.txt`, `build.log`
(exactly one known simplify note per binary; ship 870,336 B,
ftmp/fact 878,704 B; generated variant sources differ from
s466's only in the `s564` comment tag).

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 | pp128 `ff4a1374eb22`, pp512 `63db45683bfb`, quant counts equal | pp128 15/15 `ff4a1374eb22`; pp512 23/23 completed `63db45683bfb`; quant 17840/124784 + 58136/406928 identical all completed arms | held | block-staged fusion (both stagings) bit-identical, third confirmation (s466, s496-decode, s564); exactness is closed |
| H2 | ftmp pp512 paired 0.998–1.008; gate >=1.005 + >=8/11 | paired median 0.9492, spread 2.6318, 3/7 complete rounds >1 | inconclusive | spread 130x the 0.02 line; no speed claim, gate not met on this evidence |
| H3 | fact pp512 paired 0.998–1.006, fact <= ftmp+0.003 | paired median 1.0034, spread 1.7599; fact/ftmp median 1.0579 | inconclusive | ordering is contention noise; traffic-vs-codegen still unresolved |
| H4 | pp128 same sign/order as pp512 ±0.01 | pp128 ftmp 1.0173 / fact 1.0300 vs pp512 0.9492 / 1.0034 | inconclusive | signs flip between workloads under this load |
| H5 | decode paired 0.97–1.03 (pp128) | ftmp tg median 1.0020 spread 0.3945; fact 0.9980 spread 0.2821 | inconclusive | medians inside band, spreads 14–20x band width; band unmeasurable here |
| H6 | absolutes only if ship pp512 median >=50; spread >0.02 => inconclusive; abort r3 if spread >0.05 + load>3 | ship median 9.27; spread 2.63; abort condition met but not implemented/enforced (see deviation) | held (gate) / failed (enforcement) | absolutes not quotable; speed inconclusive per pre-registered rule |

Verdict: **exact, speed still unknown — do not ship, do not
drop, and do not rerun into a shared VM.** Three rows
(s466, s496, s564) have now spent bench time proving
exactness under contention that hid a sub-1% effect; the
binding constraint is a genuinely quiet slot, not rounds.
Owed rerun, unchanged arms/gates (`bash
bench-s564-swiglu-staging/build.sh && python3
bench-s564-swiglu-staging/run.py`, pp512x11 + pp128x5),
only when a pre-flight ship probe shows pp >= 50 [VM t1]
AND load1m < 1.5 sustained — i.e. a serialized bench slot
with no sibling benches, not a "quiet" row launched in
parallel with twelve others. Ship-candidate gate stays
paired median >= 1.005 AND >= 8/11 rounds > 1.0, else drop
(ceiling ~0.2–0.5%). No promotion, no shipped-source change
in this row.
