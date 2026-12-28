# s492 thread min-bytes autotune sweep

Candidate: `engine-v19-kvauto-threaded` (s447, default
`--threads 1`, nothing promoted; shipped engine untouched).
Question: what should `--min-bytes` be at `--threads 2`, and
can an autotuner pick it from a short probe without chasing
noise? s447 probed only 0 / 1.5M (default) / 2M at t2, 3
rounds, phase-noisy (min0 decode paired vs default median
0.956, min2m 0.895).

Key structure, derived from the code before any run:
`pool_run` parallelizes iff `work_bytes >= min_bytes`, and
decode `work_bytes` takes only six distinct values for
Qwen3-0.6B Q4_K_M (Q4 rep = 152 B/row-block, Q6 rep =
276 B/row-block; 28 layers, 197 pool calls/decode step):

| tensor | bytes | calls/step |
|---|---|---|
| wk (all) + wv Q4 (14 layers) | 622,592 | 42 |
| wv Q6 (14 layers) | 1,130,496 | 14 |
| wq + wo | 1,245,184 | 56 |
| gate + up + down Q4 (14) | 1,867,776 | 70 |
| down Q6 (14 layers) | 3,391,488 | 14 |
| argmax logits Q6 | 167,737,344 | 1 |

So the threshold only matters by equivalence class:
par_calls/step = 197 / 155 / 141 / 85 / 15 / 1 / 0 for
min_bytes in (-inf,622592] / (622592,1130496] /
(1130496,1245184] / (1245184,1867776] / (1867776,3391488] /
(3391488,167737344] / (167737344,inf). The 1.5M default is
the 85 class; 1.3M is the *same* class (built-in A/A).
Prefill work = bytes x t_count (chunk128), smallest
79.7M, so every rep <= 4M parallelizes all prefill; 200M
leaves only gate/up/down prefill parallel.
An autotuner therefore only ever needs to probe one
representative per class (7 probes), never a continuum.

Protocol [VM t1/t2]: pp128/gen64, taskset 0-3,
`--load-threads 1`, spin 1000, 5 order-rotated rounds,
configs t1, t2 x min_bytes {0, 700000, 1200000, 1300000,
1500000 (default), 2000000, 4000000, 200000000}. Paired
per-round vs same-round t2-default and vs t1; absolutes
are steal-affected (loadavg ~3-4.5, parallel agents),
only paired ratios are claims. Plus gen128 exactness
checks at min0 / min200M vs pin `6f9867799d6f`.
Binary rebuilt fresh from `engine-v19-kvauto-threaded/
engine.rt` to /tmp/s492 (build.log here; transform not
rerun, no other dir touched).

## Hypotheses

Written before any s492 build or run.

- H1 exactness [VM t2]: gen64 gen_sha identical across
  all 9 configs incl. t1; gen128 at min0 and min200M ==
  pin `6f9867799d6f`. Why: row partition, per-row
  accumulation order unchanged at any threshold (s447 H1).
- H2 breakpoint map (deterministic, load-independent):
  pool decode par_calls/step exactly 197 (min0), 155
  (700k), 141 (1.2M), 85 (1.3M and 1.5M), 15 (2M), 1
  (4M), 0 (200M); prefill par fraction 1.0 for reps
  <= 4M and < 0.6 at 200M. Why: table above.
- H3 A/A noise floor [VM t2]: 1.3M vs 1.5M (identical
  dispatch set) paired decode median within 1.00+-0.03.
  If |median-1| > 0.05 the VM is too noisy to autotune
  decode min_bytes at gen64 probe length.
- H4 decode class effect [VM t2 paired vs default]:
  no class beats the 1.5M default by > 5% median;
  min0/700k in 0.92-1.05 (wider parallel set vs dispatch
  + quota, s447 min0 0.956), 2M in 0.85-1.00 (s447
  0.895), 4M (argmax only) in 0.80-0.98, 200M in
  0.75-0.95 vs default but within +-5% of t1 (serial +
  parked workers). Adoption line: a class is an autotune
  pick only if it beats default by > max(3%, A/A spread).
- H5 prefill [VM t2 paired vs default]: reps <= 4M
  within 1.00+-0.03 (identical prefill dispatch); 200M
  prefill <= 0.90x default (most prefill serial).
- H6 autotune policy: selector (`autotune.py`, pure
  function over paired medians) with margin
  max(3%, A/A spread) and a prefill guard (>= 0.97x
  default) picks the default unless a class clears the
  margin — i.e. on this VM it is expected to keep 1.5M.
  Probe cost in-engine would be 7 classes x gen32
  (~2.3 s decode at 30 tok/s [VM t2] estimate, no reload);
  the Python prototype's per-probe model reload (~1.8 s
  load) is a prototype artifact, not claimed as the
  in-engine cost. Selector unit tests cover: clear win
  picks winner, sub-margin win keeps default, prefill
  regression vetoes, A/A spread widens margin.
- H7 fence: no t4 claim (VM quota ~1.5 CPU makes t4
  meaningless here); min_bytes optimum at t4 / on
  unquota'd hardware (3450U, phone A78) is a separate
  measurement. No promotion, no default change (Jon).

## Replication (added after run1, before run2)

Run1 (loadavg 1m 2.05->0.47, parallel wave contending):
H2 breakpoint map exact in all 45 runs and H1 gen64 sha
identical, but H3 A/A failed its noise gate (1.3M vs 1.5M
paired decode median 0.946, per-round [1.500, 0.944,
0.946, 0.605, 1.134]; prefill median 0.804) — by the
pre-registered rule the VM was too noisy at gen64 to
autotune decode min_bytes in that window, so run1 timing
medians (e.g. min1200k decode 1.251) are not claims.
Run2 replicates the identical protocol/hypotheses in a
quieter window (loadavg 1m ~0.9 at start); run1 files
preserved as `sweep_run1.*` + `run1/`. If run2 A/A also
fails H3, the verdict is abstain/keep-default on this VM,
not a pick from either run.

## Hypotheses checked

Two full sweeps (`sweep_run1.txt/.json` + `run1/`,
`sweep.txt/.json` + `run_*.txt`), 45 runs each [VM t1/t2]
pp128/gen64; loadavg 1m 2.05->0.47 (run1), 1.18->2.80
(run2) — parallel agents contending throughout.

- H1 held: gen64 sha `ce659502ff46` identical across all
  9 configs in both runs (90 runs); gen128 at min0 and
  min200M both == pin `6f9867799d6f`
  (`check_gen128_min*.txt`).
- H2 held exactly: par/step 197/155/141/85/85/15/1/0 in
  every run (asserted in `sweep.py`; +1 prefill-argmax
  call in decode stats accounted). Prefill par fraction
  1.000 for reps <= 4M, 0.429 at 200M (84/196, gate/up/
  down only) — inside the < 0.6 prediction. The class
  table is the durable result: an autotuner probes at
  most 7 representatives, and any threshold inside a
  class interval is provably identical dispatch.
- H3 failed both runs: A/A (1.3M vs 1.5M, same dispatch)
  paired decode median 0.946 (run1) / 0.887 (run2),
  prefill 0.804 / 0.972. Per the pre-registered gate
  (> 0.05 = too noisy), neither run's timing medians are
  claims. Contended-VM phase swings dominate gen64
  probes; paired-within-round does not rescue it when
  load phase changes inside a round (~60-90 s/round).
- H4 inconclusive (noise gate): run1 medians vs default
  decode min0 0.985, 700k 0.974, 1200k 1.251, 2m 1.020,
  4m 1.119, 200m 1.040; run2 min0 0.845, 700k 0.860,
  1200k 1.037, 2m 0.957, 4m 0.962, 200m 0.931 — sign/
  magnitude flip between runs for the same classes, so
  no class effect is established either way. 200m vs t1
  decode median 0.976 (run1) / 1.034 (run2), consistent
  with serial+parked ~= t1 but not a claim under H3.
- H5 inconclusive (noise gate): prefill medians vs
  default ranged 0.80-1.17 across reps <= 4M despite
  identical prefill dispatch; 200m prefill 0.992 / 0.899
  vs the <= 0.90 prediction — direction only in run2.
- H6 held as policy, hardened post-hoc: selector kept
  default on both runs (`autotune.txt`), initially via
  prefill vetoes — the wrong reason, since run1 min1200k
  decode 1.251 would clear a margin widened only by the
  A/A median spread. Added disclosed abstain gate
  (A/A spread > 0.05 => keep default, probe inconclusive)
  + unit test; `test_autotune.py` 6/6. Probe-cost
  estimate unmeasured in-engine (no engine change made).
- H7 held: no t4/unquota'd claim, no promotion, default
  `--min-bytes 1500000` and `--threads 1` unchanged.

Verdict: min-bytes autotune on this VM must abstain —
the measurement window, not the selector, is the
blocker. Ship-ready pieces: the 7-class representative
set (exact, load-independent) and the margin+prefill+
abstain selector. Next measurement that can actually
pick: same sweep on unquota'd hardware (3450U t2/t4 or
phone) or a genuinely quiet VM window, where H3's A/A
gate passes first; only then read H4/H5. A longer probe
(gen256+) or interleaving configs within one process
(in-engine probe, no reload, sub-round pairing) would
also shrink phase noise — in-engine probing is the
right eventual form regardless.
