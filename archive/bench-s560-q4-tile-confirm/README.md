# bench-s560-q4-tile-confirm — Q4 tile n4 confirm quiet (s560)

Confirm (quiet) of s459 (`perf-prefill-tile-s459/`): shipped
`engine-v19-kvauto` Q4_K prefill `matmat_n4_q4` vs generated n8/n16
mirrors (same `transform_tile.py`, anchor-asserted). s459 was
sibling-contended (loadavg 3.4–5.1, absolutes 15–21 tok/s) yet paired
n8/n4 0.9025 [0.8772–0.9593], n16/n4 0.6541, decode A/A in gate, and
concluded no quiet rerun owed. Refill2 s560 asks for that quiet
confirm anyway: does the paired ordering/effect size survive a quiet
window, with quotable absolutes? Nothing integrated/promoted; shipped
engine untouched. No downloads, no VNNI, no promotion (Jon gates).

Method (identical to s459 for comparability): build n4 (shipped
source verbatim), n8, n16 unproved -O3 to /tmp/s560. Exactness:
pp128/gen128 `--prefill orig-drop --chunk 64`, gen_sha must equal
shipped pin `6f9867799d6f` for every tile. Bench: same flags, gen32,
taskset -c 3 [VM t1], Latin-square interleaved rounds, paired ratio
per round vs n4 same round, median + range. Quiet gate: start bench
only when loadavg1m < 1.5 (wait, bounded); if load rebounds during
rounds, absolutes are steal-affected and only paired ratios claim.
Qwen3-0.6B Q4_K_M, ids `engine-v17/ids_pp128.txt`.

## Hypotheses

Written before any build/run of this confirm (rule 12). Never edit
this section after results exist.

- H1 exactness [VM t1]: n4/n8/n16 pp128/gen128 gen_sha all
  `6f9867799d6f`, and one gen32 sha across all bench runs. Why:
  identical transform/source as s459, which was exact; only the
  load window changes.
- H2 n8 speed [VM t1]: paired pp128 n8/n4 median 0.85–0.95x, all
  rounds < 1.00. Why: s459 paired 0.9025 with tight range under
  contention; register/accumulator pressure at R=8 is structural,
  not a contention artifact, so quiet should reproduce ~0.90.
- H3 n16 speed [VM t1]: paired pp128 n16/n4 median 0.58–0.72x and
  n16/n8 < 0.85x. Why: s459 0.6541 / 0.7153; spill/codegen cliff
  is structural.
- H4 decode A/A control [VM t1]: paired decode n8/n4 and n16/n4
  medians within 0.97–1.03x. Why: decode path untouched; outside
  this gate the window indicts itself and H2/H3 downgrade to
  inconclusive.
- H5 quiet absolutes [VM t1]: if loadavg1m stays < 1.5, n4 pp128
  median 55–75 tok/s and decode median 26–36 tok/s (vs s459
  contended 16.72 pp; fair6 kvauto 65.75/30.55). If the quiet gate
  cannot be met, absolutes are not quoted and this row is a paired
  confirm only.
- H6 decision: keep shipped n4 unless a challenger is exact AND
  paired pp median >= 1.03x with range mostly > 1.00. Prediction:
  no challenger clears it; tile-width lever stays closed at R=4..16
  for portable SIMD, now with quiet evidence.

## Hypotheses checked

Quiet gate was NOT met: sibling waves kept loadavg1m 5.3–16.7 for
~50 min of bounded waiting (troughs 2.2 at 04:03 UTC and 1.6–2.8 at
04:11–04:12 UTC, both with MemAvailable <1.4 GB; two bench starts
OOM-killed, `run-fast-oom.txt`/`run-fast.txt`). Final paired run
(`run-rounds.txt`, `results-rounds.json`): 7 Latin-square rounds
pp128/gen8 (gen32 shortened to gen8 to fit the window; prefill is
engine-timed separately), taskset -c 3 [VM t1 contended], load
5.30–7.55 during rounds, absolutes ~10 tok/s pp — unquotable, paired
same-round ratios only. Builds 8/17/16 s, sizes 869856/906768/
935520 B, byte-identical sizes to s459, one known simplify note each.

| # | Predicted | Measured [VM t1 contended] | Verdict |
|---|---|---|---|
| H1 | gen_sha `6f9867799d6f` all tiles; one gen32 sha | n4+n8 gen128 pin (`run-attempt1-contended.txt`), n16 gen128 pin (`exact-n16.txt`, 128 ids); gen8 sha `e1fb5bee642d` all 21 rounds (gen32 not run) | held (exact; gen8 substituted for gen32) |
| H2 | n8/n4 pp median 0.85–0.95, all rounds <1 | median **0.9293** [0.7896–1.0757], 6/7 rounds <1 (s459: 0.9025) | mostly held — median in range, one contended round >1 |
| H3 | n16/n4 0.58–0.72, n16/n8 <0.85 | n16/n4 **0.5747** [0.4478–0.6645], n16/n8 **0.6184** (s459: 0.6541/0.7153) | held in direction, slightly stronger than range — n16 cliff confirmed |
| H4 | decode paired medians 0.97–1.03 | n8/n4 0.9765, n16/n4 0.9830 (ranges wide, gen8) | held — window does not indict H2/H3 medians |
| H5 | quiet absolutes n4 pp 55–75 if load<1.5 | load never <1.5 with memory headroom; n4 pp median 10.04 contended | failed (condition) — no quiet absolutes; paired confirm only |
| H6 | keep n4, no challenger >=1.03 | best challenger n8 0.9293 paired | held — do not integrate n8/n16 |

What it changes: second independent paired replication of s459
(n8 ~0.90–0.93x, n16 ~0.57–0.65x vs n4, exact, decode control in
gate) — Q4 tile-width lever stays closed at R=4..16, shipped n4 is
the optimum. The literal "quiet" absolutes remain unmeasured; a
genuinely quiet rerun is `bash build.sh && python3 bench.py 7` in
this dir when loadavg1m <1.5 and MemAvailable >3 GB, but no decision
waits on it. Nothing integrated/promoted; shipped
`engine-v19-kvauto` untouched.
