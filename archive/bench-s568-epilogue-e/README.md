# bench-s568-epilogue-e — epilogue E (register-accumulate) engine probe (s568)

Row s568: "epilogue E engine probe". Disjoint dir
`bench-s568-epilogue-e/`; no shipped-engine edit, no promotion,
no downloads, no VNNI, no .kanban/STATUS edits (parent syncs).

## Background

s461 (`perf-epilogue-s461/`) probed Q6_K prefill epilogue
variants in foreign C. Variant E (regacc: exact association,
f32 accumulator kept across all B blocks, `out` load/store once
instead of per block) was the only exact win in isolation
(paired 1.125–1.149 of the epilogue micro [VM t1]), but s461
parked it with an unmeasured caveat: shipped loop order is
row-tile -> block -> token-chunk, so E needs token-chunk outer /
block inner, redoing weight unpack (`wc`/`wu`) per token chunk
(2x at shipped `--chunk 64`, t_count=64, c=0..2) or caching it
for all blocks. Modelled epilogue share ~0.5% of Q6 matmat.
This row measures E in the real engine, where the unpack-redo
cost and any rattle codegen cliff (named-accumulator / SSA
`simplify` class) actually show up.

## Arms

Shipped engine `engine-v19-kvauto` (default `--kv f32`),
Qwen3-0.6B Q4_K_M, `--prefill orig-drop --chunk 64`,
[VM t1] `taskset -c 3`, rotation-interleaved same session.

- `ship`: shipped source unmodified.
- `ereg`: `matmat_n4_q4` AND `matmat_n8_q6` restructured
  r -> c -> b. Per (row-tile, token-chunk c): named
  `eacc_i = Simd::<f32,32>::splat(0.0)` (i=0..4 Q4, i=0..8 Q6)
  held across the whole block loop; epilogue becomes
  `eacc_i = eacc_i + dv * (splat(ds_i)*s_i - splat(dmin_i)*m_i)`
  (Q4) / `eacc_i = eacc_i + dv * splat(ds_i) * t_i` (Q6) —
  identical f32 expression/association per element as shipped;
  `eacc_i` stored to `out` once after the block loop.
  Weight unpack + ds/scales extraction redo per c (2x at
  chunk64); act loads unchanged in count; `out` zeroing at fn
  entry retained in both arms (redundant in ereg, conservative
  against E). Anchor-asserted textual transform
  (`transform.py`); dot kernels byte-identical.

Exactness argument: per output element, shipped computes
`((0 + term_b0) + term_b1) + ...` via out RMW; ereg computes
the same sum in the same b order in eacc_i. Same terms, same
association => bit-identical out => identical gen ids.

Workloads: primary pp512 gen8 (ids_pp128 x4, 8 chunks of 64),
7 rounds; secondary pp128 gen32, 5 rounds; 2 arms alternating
order per round.

## Hypotheses

Written before any s568 build/run (Jon rule 12). Speed
[VM t1] paired medians, ereg/ship.

- H1 identity: pp128 gen32 gen_sha `ff4a1374eb22` every
  arm/run (s463/s466 pin); pp512 gen8 single gen_sha across
  arms/runs (`63db45683bfb` per s466). Why: exactness argument
  above; only loop order + accumulator residence change.
- H2 pp512 speed: paired pp median 0.93–0.99 (regression).
  Why: saving is out RMW only, ~0.5% of Q6 matmat (s461) and
  similar order Q4; cost is 2x weight unpack (Q4 wu extract +
  scale_min, Q6 wc extract) plus 2x weight-block re-read,
  which s461 modelled as eating the micro gain many times
  over. Ship-candidate gate (expected to fail): paired median
  >= 1.005 AND >= 6/7 rounds > 1.0.
- H3 pp128 consistency: paired pp median same direction as
  pp512, within ±0.02 of it. Why: same per-token work/chunk;
  pp128 shorter, noisier under contention.
- H4 decode: paired decode within 0.97–1.03 (pp128 gen32).
  Why: decode path (matvec) untouched; only prefill matmat
  restructured. Contention is the risk to this band.
- H5 load/spread: loadavg 1m was 7.6 at write time (wave36
  siblings), so absolutes are steal-affected and only paired
  ratios are quoted. A regression claim requires >= 6/7 pp512
  rounds < 1.0; if paired spread (max-min) > 0.04 and the
  median is within 0.01 of 1.0, speed is inconclusive, not
  claimed either way. Build log must show no new `simplify`
  note for the restructured fns beyond the one known
  attn_head_prefill_simd_f16 note per binary (s466); a new
  note = codegen cliff, reported as such.

## Hypotheses checked

Deviation from the pre-registered plan, disclosed: only 1
complete paired round finished. Wave36 siblings saturated the
4-vCPU/8-GiB VM (loadavg 1m 7.4–16.7 across attempts; ship
pp512 7.11 tok/s vs 65.75 quiet bench-fair6 [VM t1], ~9x
steal). Subsequent runs were OOM-killed rc=-9 three times
(pp512 r2 ereg at loadavg 10.9; pp128 r1 ship at 14.2–15.5;
attempt2 pp512 r1 ship on a 2.6->16.7 spike) — ship and ereg
alike, VM pressure, not an ereg property (peak HWM ~959 MiB
both arms). Remaining rounds were not run: they could not
meet the H5 claim rule under this load and each attempt
steals memory/CPU from siblings. Evidence: `results.json`,
`summary.txt`, `run_*_attempt1.txt` (completed pair),
`*_killed/aborted.txt` + `run_aborted_load.log`,
`run_pp128.log`, `run_attempt2.log`, `build.log` (ship
870,336 B, ereg 878,528 B; exactly one known simplify note
per binary, attn_head_prefill_simd_f16 — no new cliff note
for the restructured fns).

| # | Predicted | Measured [VM t1] | Verdict | Changes |
|---|---|---|---|---|
| H1 | pp128 gen_sha `ff4a1374eb22`; pp512 single sha `63db45683bfb` | pp512 gen8 `63db45683bfb` both arms, gen ids identical line-for-line; pp128 run OOM-killed before completion, pin unmeasured | held where measured (pp512); pp128 unmeasured | E restructure (Q4+Q6) is bit-identical to shipped at pp512 gen8; exactness argument stands |
| H2 | pp512 paired pp 0.93–0.99; ship gate >=1.005 + >=6/7 >1 | single paired round 0.9142 (6.50/7.11, loadavg 7.4–8.3) | direction held, magnitude below band; formally inconclusive (1 round, H5 rule unmet); ship gate **failed** | unpack-redo cost is at least as large as modelled, plausibly larger; no integration |
| H3 | pp128 paired same direction ±0.02 of pp512 | no completed pp128 run (OOM) | unmeasured | — |
| H4 | decode paired 0.97–1.03 | pp512 gen8 paired tg 1.0351 (3.54/3.42, 7 decode steps) | failed as stated / noise | gen8 decode under 9x steal is not a decode measurement; decode code untouched + H1 identity |
| H5 | load>=2 paired only; regression claim needs >=6/7 rounds <1; no new simplify note | loadavg 7.4–16.7, absolutes steal-affected; 1/1 rounds <1; build log 1 known simplify/binary | held (rule applied: no regression claim) | speed declared inconclusive, not claimed |

Verdict: **exact, ship gate failed — do not integrate E.**
The s461 caveat is confirmed in direction in-engine: holding
the f32 accumulator across blocks (out stored once) does not
pay for redoing weight unpack per token chunk at chunk64;
the one completed paired round regressed 8.6% [VM t1
contended], worse than the 1–7% pre-registered band, though
a single contended round cannot price it precisely. E would
need the unpack cached across chunks (49 KiB-class wc/wu
cache per tile, s461) or chunk32 (c=1, no unpack redo, but
chunk64 is the shipped headline mode) to be worth re-probing;
neither is this row. Quiet rerun owed only if a precise
price is wanted: `bash bench-s568-epilogue-e/build.sh &&
python3 bench-s568-epilogue-e/run.py` (pp512 x7 + pp128 x5)
at loadavg 1m < 1.5 [VM t1]. No promotion, no shipped-source
change in this row.
