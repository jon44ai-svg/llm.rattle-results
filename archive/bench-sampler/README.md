# bench-sampler — s193 temp/top-k sweep v17 vs v18-topk (2026-12-27)

Paired interleaved bench of the sampler across temp/top-k,
extending s182 (k20/k40 @ temp 0.7) to k5/k256, temp 1.0,
and controls. `engine-v19-topk` was not in this base
(PR #56 unmerged at claim), so the candidate is
`engine-v18-topk`; the v19 stack retains this sampler
unchanged (s189 seeded-identical, temp paired 1.67×).

Method (`bench.py`, raw `bench.txt`): fresh unproved builds
of `engine-v17/engine.rt` and `engine-v18-topk/engine.rt`
(zero `simplify` notes, `build_*.log`), pp64 (first 64 of
`engine-v17/ids_pp128.txt`) gen32 seed 42, `taskset -c 3`
[VM t1], 3 rounds, engine order alternates, config order
rotates. **Seeded-identical gate PASS**: gen ids identical
v17 vs v18 for every config every round (gen_sha
single-valued per config).

**Contention severe and worsening**: loadavg 3.25 → 6.46
(round starts) → 4.85 end on 4 vCPU; decode absolutes
1.5–22.9 tok/s vs ~28–30 quiet [VM t1] are **not
quotable**. Paired same-round ratios are the claim;
controls validate them (greedy/k0/k300 medians ~1.0).

## Results [VM t1, contended, paired median v18/v17]

| config | paired dec | ratios | paired pp |
|---|---:|---|---:|
| greedy (control) | 1.006 | 0.913, 1.499, 1.006 | 1.021 |
| temp 0.7 k5 | **2.757** | 1.752, 3.344, 2.757 | 2.025 |
| temp 0.7 k20 | **1.792** | 0.863, 1.792, 2.048 | 0.826 |
| temp 0.7 k40 | **1.965** | 1.876, 1.965, 2.239 | 1.055 |
| temp 0.7 k256 | **1.716** | 1.810, 1.716, 1.589 | 0.989 |
| temp 1.0 k20 | **1.801** | 1.801, 1.546, 2.097 | 0.993 |
| temp 0.7 k0 (control, full softmax) | 0.979 | 0.979, 1.109, 0.856 | 0.986 |
| temp 0.7 k300 (control, fallback) | 0.979 | 0.979, 0.839, 1.487 | 0.915 |

- Threshold-select gain holds across the whole
  `0 < k ≤ 256` range and temp 0.7–1.0: paired decode
  **1.72–2.76×** [VM t1 contended], consistent with s182
  k20 1.73× / k40 ~1.7–2.1× and perf-topk's predicted
  restoration to greedy-class speed. k256 (cap edge) does
  not degrade: insertion shifts stay bounded in practice.
- Controls behave: greedy, k0 and k300 (v17 paths in v18)
  paired medians 0.98–1.01 — no sampler regression, and
  the ratio noise floor under this contention is roughly
  ±10% on medians (individual rounds swing more, e.g.
  greedy r2 1.499 during a quota collapse).
- k5 paired **prefill** 2.025× is real, not noise (v18 pp
  44.8–45.5 vs v17 22.1–31.3 all rounds): prefill timing
  includes sampling the first generated token, and at
  pp64 one v17 full-sort (~35–54 ms quiet, perf-topk) is
  comparable to the whole prefill. Short-prompt temp>0
  time-to-first-token benefits most.
- Note gen_sha for k20/k40/k256/k0/k300 coincide
  (`36049369a689`): same seeded draws land inside top-20
  for this prompt, so wider k doesn't change ids here.

Quiet-machine absolute temp tok/s still owed (bench-quiet
harness, s185/s190); nothing here changes the adoption
case — seeded-identical, controls ~1.0, gain 1.7×+ at
every measured k/temp.

## s274 combine rerun (2026-12-27) [VM t1]

`bench_combine.py` (raw `bench-combine.txt`): v17 vs
`engine-v19-full-combine-strict --kv f32 --load-threads 1`,
same pp64/gen32/seed42/3 rounds, binaries reused from
bench-quiet attempt-5 builds (v17 zero simplify, combine 1
known note). Loadavg low (~0.3-1.3). **Seeded-identical
PASS all configs.** Paired dec medians: greedy 1.016,
t0.7 k5 1.782 / k20 1.789 / k40 1.769 / k256 1.760,
t1.0 k20 1.781; controls k0 1.019, k300 1.026.
Combine temp decode ~24.0-24.3 tok/s vs v17 ~13.5
[VM t1] — top-k gain in final candidate confirmed at
low load, consistent with s193 contended ratios.

## s297 optstrict rerun (2026-12-27) [VM t1]

`bench_optstrict.py` (raw `bench-optstrict.txt`): v17 vs
`engine-v19-optstrict-kvguard --kv f32 --load-threads 1`,
pp64/gen32/seed42/3 rounds, binaries reused from bench-quiet
attempt-6 builds. Loadavg end 1.08. **Seeded-identical PASS
all configs.** Paired dec medians: greedy 1.046, t0.7
k5 1.792 / k20 1.811 / k40 1.823 / k256 1.791, t1.0k20
1.741; controls k0 1.039, k300 1.006. Optstrict temp
decode ~23.6-24.7 tok/s vs v17 ~13.4-13.6 [VM t1] —
top-k gain confirmed in optstrict candidate, consistent
with s274 combine.

## s352 final kvauto rerun — hypotheses (before run)

`bench_kvauto.py` ROUNDS=3 (raw `bench-final.txt`): v17 vs
`engine-v19-kvauto --kv auto --load-threads 1`, pp64/gen32/
seed42 [VM t1], fresh builds. H: seeded-identical PASS all
configs; paired dec temp configs **1.70–1.85x** (s321:
1.748–1.807 at ROUNDS=2), controls k0/k300 **0.95–1.05**,
greedy 0.95–1.10. Absolutes contention-dependent.

Result s352 [VM t1]: **seeded-identical PASS all
configs/rounds**. Paired dec medians: greedy 1.064,
t0.7 k5 1.742 / k20 1.757 / k40 1.777 / k256 1.775,
t1.0 k20 **1.883** (above predicted 1.70–1.85 band;
v17 median dec 12.36 depressed vs kvauto 24.05, ratios
1.807–2.125 — direction held, magnitude flattered by
contention, loadavg_start 2.83); controls k0 0.997,
k300 1.020. Hypothesis held except t1.0k20 magnitude.
Top-k gain confirmed on final candidate, consistent
with s321.

## s365 final2 kvauto rerun — hypotheses (before run)

`bench_kvauto.py` ROUNDS=3 (raw `bench-final2.txt`): v17 vs
`engine-v19-kvauto --kv auto --load-threads 1`, pp64/gen32/
seed42 [VM t1], fresh builds. Confirmation rerun after s352
t1.0k20 magnitude was flattered by contention. H:
seeded-identical PASS all configs; paired dec temp configs
**1.70–1.85x**, controls k0/k300 **0.95–1.05**, greedy
0.95–1.10. Absolutes contention-dependent.

Result s365 [VM t1]: **seeded-identical PASS all
configs/rounds**; controls held (k0 1.003, k300 1.003,
greedy 1.005). Paired dec temp medians **1.285–1.501**
(k5 1.471 / k20 1.501 / k40 1.285 / k256 1.325 / t1.0k20
1.489) — **below predicted 1.70–1.85 band: magnitude
hypothesis failed under severe contention** (loadavg_end
2.65; absolutes dec ~8.3–8.8 kvauto vs ~24 quiet, v17
~5.5–6.0 vs ~13.5 — quota throttling compresses the
ratio). Direction + exactness held; s352/s321 magnitudes
stand, this rerun does not supersede them.

## s450 sampler quiet absolute — hypotheses (before run)

Rank47: top-k win is real but quiet-machine absolute temp
tok/s evidence is thin (s193 contended absolutes not quotable;
s274/s297/s352 pp64/gen32 low-load only). This run:
`bench_s450.py` (raw `bench-s450.txt`), `engine-v19-kvauto`
only, fresh unproved build (1 simplify note gated), pp128
(`engine-v17/ids_pp128.txt`) gen128 seed42, `taskset -c 3`
[VM t1], `--kv f32 --load-threads 1`, 3 rounds interleaved
(config order rotates), loadavg recorded per round. Configs:
greedy (temp 0), t0.7 k20, t0.7 k40, t1.0 k40, and t0.7 k0
(full-softmax path, top-k disabled) as in-binary control.

## Hypotheses

- H1 gate: seeded-identical repeat PASS — gen_sha identical
  across all 3 rounds per config [VM t1], and greedy
  gen_sha == `6f9867799d6f` (shipped pp128/gen128 gate);
  sampler is seeded-deterministic (s189/s352).
- H2 absolute: greedy decode median **22–29 tok/s** [VM t1]
  at quiet load (s274/s352 temp ~24 at pp64/gen32; longer
  ctx here costs some decode).
- H3 temp ≈ greedy: paired same-round decode ratio vs
  greedy **0.97–1.03** for t0.7k20, t0.7k40, t1.0k40
  [VM t1] — threshold-select top-k restored greedy-class
  speed (perf-topk prediction, s274 absolutes ~24.0–24.3).
- H4 control cost: t0.7k0 paired decode ratio vs greedy
  **0.50–0.65** [VM t1] (v17 full-sort temp ~13.5 vs
  greedy ~24–25 in s274/s297) — the top-k win quantified
  in absolute tok/s inside one binary.
- H5 prefill control: paired pp ratio vs greedy
  **0.97–1.03** all configs [VM t1]; sampler touches only
  the first generated token, diluted at pp128.
- H6 quiet: loadavg1 stays **< 1.5** at every round start
  [VM, 4 vCPU]; if exceeded, absolutes are labelled
  contended and only paired ratios are claimed (s365 lesson).

## Hypotheses checked (s450)

Method note: temp configs stop early at im_end (t0.7k20
gen=123, t1.0k40 gen=106, others 128); decode tok/s is over
actual tokens, seeded gate compares full id lists. First
attempt aborted on a gen==128 assert after greedy r1
(dec 15.38, gen_sha `6f9867799d6f`); assert fixed, rerun is
`bench-s450.txt`. **Contention severe throughout** (other
wave workers benching, incl. a gen4096 run): loadavg1
1.95 start → 3.92 peak → 2.38 end on 4 vCPU. Absolutes are
**not quiet and not quotable**; quiet absolute rerun parked.

| # | predicted [VM t1] | measured [VM t1, contended] | verdict |
|---|---|---|---|
| H1 | seeded-identical repeat PASS, greedy sha `6f9867799d6f` | PASS all 5 configs × 3 rounds; greedy sha exact; temp shas k20 `7c09491c1956`, k40 `0502eed405a8`, t1.0k40 `6b28e4514ae2`, k0 `ac594ef7738e` | **held** |
| H2 | greedy dec median 22–29 tok/s quiet | median 14.76 (9.72/15.28/14.76) | **inconclusive** — no quiet window; absolutes ~40% under s274-class numbers |
| H3 | temp paired dec vs greedy 0.97–1.03 | medians k20 0.833, k40 0.787, t1.0k40 0.871; least-contended r3: 1.021/1.047/1.039 | **inconclusive** — median failed, r3 supports; quota swings within rounds break pairing |
| H4 | t0.7k0 paired dec 0.50–0.65 | median 0.580 (0.453/0.580/0.599), dec median 8.84 vs greedy 14.76 | **held** — full-softmax cost ~1.7× decode time in-binary, even contended |
| H5 | paired pp 0.97–1.03 all configs | k0 0.979 held; k20 0.513, k40 0.694, t1.0k40 0.686 | **failed as measured** — pp is same code, so this is the contention signature (r1/r2 pp 13.6–19.7 vs r3 29.4–30.3), not a sampler effect; invalidates H3 medians |
| H6 | loadavg1 < 1.5 every round start | 1.95 / 3.92 / 3.03 | **failed** — quiet precondition never met |

What it changes: gate + H4 stand (seeded determinism at
pp128/gen128, k0 control cost). The Rank47 quiet absolute
temp tok/s is still owed — rerun `bench_s450.py` unchanged
when loadavg1 < 1.5 sustained (script + hypotheses already
committed; no new hypotheses needed for the rerun, append
its checked table). Do not quote s450 absolutes
(greedy 14.76 / t0.7k40 10.17 dec medians) as quiet numbers.
