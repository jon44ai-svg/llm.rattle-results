# bench-s531-parload-confirm — s531 loader parallel load confirm [VM load tN]

Row s531: "Loader parallel load confirm" (loader refill;
siblings s529 metadata audit / s530 mmap design / s525 loadmode
quiet are disjoint dirs; no engine edit, no promotion).

Question: independently confirm, on a binary freshly built from
this clone's shipped `engine-v19-kvauto` source, that parallel
load (a) is bit-identical to serial, (b) actually pays vs serial
in paired rounds, (c) auto (`--load-threads 0`) resolves to the
t4 path, (d) CLI guards reject out-of-range values, and
(e) orig-drop output is thread-count invariant. This is a
confirm, not a scale redo: s493 already mapped t1..t8 and left
two open items — t4 anomaly under contention (paired t4/t1
0.9486, t4/t2 1.1439, t3 best 0.7560) and a quiet rerun owed
before any auto-cap change. s531 re-tests t1/t3/t4/auto only.

Code facts (shipped `engine-v19-kvauto/engine.rt`):
- `--load-threads` 0..8, 0 = auto `min(available_parallelism,4)`
  (line ~7031/7114/7154); bad value fails naming `(0..8)`.
- Only repack mode consults it: `repack_stream(..., load_threads)`
  per tensor (197 tensors), scoped threads fill disjoint
  row-group ranges of a preallocated tensor (s229 in-place).
  Orig-drop calls serial `repack_one` regardless of the flag
  (flag still printed on the weights line).
- `load_s` = header+tokenizer+repack; `repack_s` = fill only.

## Method (planned)

Fresh build: `OUT=/tmp/s531 engine-v19-kvauto/build.sh`
(unproved -O3, expect one known simplify note, 870,416 B class).
Model Qwen3-0.6B Q4_K_M `~/workspace/models/`
(sha256 `ac2d9771...d524a`), pp128 ids from
`engine-v19-kvauto/ids_pp128.txt`, gen16, default `--kv f32`,
`--prefill repack --chunk 128`, NO taskset (load threads need
cores; label [VM load tN], never compare absolutes to [VM t1]).
One warmup auto run (pagecache, excluded), then 6 rounds x
4 arms {t1,t3,t4,auto0}, order rotated by round. Plus 2
orig-drop runs (t1,t4) and 2 guard runs (`--load-threads 9`,
`--load-threads abc`; expect reject before load).
Headline = paired per-round load_s ratios vs t1, auto/t4, t4/t3;
median + round spread. Loadavg recorded per run.

## Hypotheses

Written and committed before any s531 build/run [VM load tN]:

- H1 identity: all 24 repack runs + warmup rc=0, fallback=0,
  q4_tensors=168, q6_tensors=29, single gen_sha `a029403d25f2`
  (s493 gen16 pin), printed load_threads == requested
  (auto prints 4). Why: threads change scheduling only;
  disjoint in-place group fill is byte-identical by s229 design.
- H2 auto == t4 path: paired auto/t4 load_s median 0.90-1.10.
  Why: auto resolves to min(avail=4,4)=4, same code path; any
  deviation is round noise/contention, not a distinct path.
- H3 parallel pays: paired t3/t1 load_s median 0.65-0.95 and
  t4/t1 median 0.70-1.00; confirm criterion = at least one of
  t3/t4 median < 0.95 with majority of its rounds < 1.0.
  Why: s493 t3/t1 0.7560 (6/6 rounds <0.95), t4/t1 0.9486
  contended; s484 t4/t1 0.70 in a quieter window. Wave
  contention now is heavier (loadavg 1m ~16 at writing), so
  ranges are wide; paired rotation is the defence.
- H4 t4 anomaly replicates in direction: paired t4/t3 load_s
  median >= 0.95 (predicted 0.95-1.30). Why: s493 t4/t2
  1.1439 session 1 and 1.2875 addendum, t3 best arm; if t4/t3
  median < 0.90 here, the anomaly was window-specific and the
  auto cap 4 looks fine again. Either way no cap change on
  contended evidence alone (s493 gate stands).
- H5 RSS flat: median peak HWM t4 minus t1 within +/-40,000
  KiB, all repack arms 460-530k KiB. Why: in-place fill, no
  fragments; s493 medians 495,012-495,308 KiB across t1..t8.
- H6 guards: `--load-threads 9` and `--load-threads abc` both
  rc != 0, message naming `(0..8)`, no weights line. Why:
  parse arm `Some(n) if n <= 8` else fail (line ~7114).
- H7 orig-drop invariant: orig t1 and orig t4 both rc=0,
  mode=orig-drop, arena_bytes > 0, gen_sha == H1 pin.
  Why: orig-drop never passes load_threads to a parallel
  path; output must not depend on the flag.
- H8 contention: loadavg 1m > 4.0 before at least half the
  runs (wave28 siblings). If so absolutes are steal-affected
  and only paired ratios + identity + RSS are conclusions;
  the s493 quiet-rerun debt for the auto-cap decision remains.

## Hypotheses (A/A addendum, written after session 1, before addendum run)

Session 1 auto/t4 paired median came out 1.1204 (5/6 rounds
> 1), outside H2's 0.90-1.10, while auto printed load_threads=4
and gen_sha matched — same code path, so either contention
aliasing (loadavg decayed 15.0 -> 2.5 across the session) or
something real in resolution timing. Addendum isolates it:
`run_aa.py`, same binary/model/pp128/gen16, 8 pairs of
{auto0, t4} in ABBA/BAAB alternating order (position-balanced
within pair), paired auto/t4 load_s per pair.

- A1 identity: all 16 runs rc=0, fallback=0, gen_sha
  `a029403d25f2`, both arms print load_threads=4.
- A2 A/A equivalence: paired auto/t4 load_s median 0.95-1.05
  with rounds split (neither arm wins >= 7/8 pairs). Why:
  identical resolved thread count and fill path; session-1
  1.12 is predicted to be decaying-contention aliasing. If
  median >= 1.08 again with auto losing >= 7/8, H2 failure is
  real and resolution/startup timing needs a code look before
  trusting auto == t4.

## Hypotheses checked

Session 1 run 2026-12-28 ~05:09-05:13 IST, hypotheses commit
`2ddcad0`, fresh build 870,416 B sha256 `b1a44b99...` (one known
simplify note), model `ac2d9771...`. **Contended, decaying**:
loadavg 1m 14.91 at start -> 2.50 by round 6; >4.0 before
19/24 runs. Absolutes NOT quotable; paired medians + identity
+ RSS only. Median load_s [VM load tN]: t1 1.931, t3 1.869,
t4 1.861, auto 2.094 (round-1 t1 outlier 5.985 s at loadavg
15 inflates round-1 ratios; medians used). Paired load_s:
t3/t1 0.9173 (4/6 <1), t4/t1 0.8931 (4/6), auto/t1 0.9890
(3/6), auto/t4 1.1204 (1/6), t4/t3 0.9749 (t4 faster 4/6).
A/A addendum ~05:13-05:15 IST, commit `4109779`, loadavg 1m
2.66 -> 0.77 (last run spike 3.22): paired auto/t4 pairs
[1.110, 0.766, 0.944, 1.610, 0.993, 1.106, 0.860, 1.169],
median 1.0498, auto slower 4/8.

| # | predicted | measured [VM load tN] | verdict | changes |
|---|---|---|---|---|
| H1 | one gen_sha a029403d25f2, fallback=0, auto=4 | single sha 25/25 incl warmup, q4=168 q6=29, threads==requested | held | parallel load bit-identical to serial on fresh shipped-source build |
| H2 | auto/t4 0.90-1.10 | session1 1.1204, 5/6 rounds auto slower | failed session 1 | resolved by A/A addendum (A2): aliasing, not a distinct path |
| H3 | t3/t1 0.65-0.95, t4/t1 0.70-1.00, >=1 arm median <0.95 majority <1 | t3 0.9173 (4/6), t4 0.8931 (4/6) | held | parallel load pays confirmed, but gain under heavy decaying contention is ~8-11% paired, weaker than s493 t3 -24%; rounds 5-6 both arms >1 vs t1 as loadavg fell |
| H4 | t4/t3 >= 0.95 (0.95-1.30) | 0.9749, t4 faster in 4/6 rounds | held literally, anomaly not replicated | s493 t4 collapse did not reproduce here; t4 ~= t3 within noise. No cap change either way on contended data; s493 quiet-rerun debt stands |
| H5 | HWM t4-t1 within +/-40k KiB, 460-530k | medians t1 495,440 / t3 495,126 / t4 495,208 / auto 495,150 KiB, diff -232 | held | RSS flat in load threads re-confirmed |
| H6 | 9/abc reject naming (0..8), no weights | both rc=1, `error: bad --load-threads "9"/"abc" (0..8)` | held | CLI guard confirmed |
| H7 | orig t1/t4 same gen_sha, arena>0 | both a029403d25f2, mode=orig-drop, arena 390,753,280 B, HWM ~872.7k KiB | held | orig-drop output thread-invariant; flag printed but unused there |
| H8 | loadavg>4 half the runs, paired-only | 19/24, decaying 15.0->2.5 | held | absolutes not quotable; decaying contention aliases arm order (see H2) |
| A1 | addendum one gen_sha, threads=4 both | 16/16 a029403d25f2, fallback=0, load_threads=4 | held | auto resolution = 4 confirmed again |
| A2 | auto/t4 median 0.95-1.05, split rounds | 1.0498, auto slower 4/8, pair spread 0.77-1.61 | held (edge) | auto == t4 timing within A/A noise; session-1 H2 failure was contention aliasing. A/A spread itself is huge (+/-30-60% pairs) — load_s paired ratios under wave load carry ~10%+ median uncertainty |

## Gate + recommendation

Gate: **parallel load CONFIRMED** on fresh shipped-source
build — bit-identical output at t1/t3/t4/auto and orig-drop
t1/t4, guards reject, RSS flat, auto resolves to 4 and is
A/A-equivalent to explicit t4. Perf: paired t3/t1 0.917 /
t4/t1 0.893 under heavy decaying contention [VM load tN];
t4 anomaly from s493 did not replicate (t4/t3 0.975).
Do not change `min(avail,4)` on this evidence: A/A pair
spread shows contended load_s cannot resolve t3-vs-t4 cap
differences; s493's quiet/unquota'd rerun remains the owed
gate for any cap decision. No engine change, no promotion.

Files: run.py, run_aa.py, run.log, run_aa.log, summary.txt,
results.json, results_aa.json, run_*.txt / aa_*.txt (raw).
