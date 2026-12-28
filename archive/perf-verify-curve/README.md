# perf-verify-curve — s425 small-N verify cost curve N=2..8 (2026-12-28)

Rank 22. Speculation stays NO-GO until c(N) is known; s200
(`perf-verify/`) was a spike at N∈{4,5,8,9}, not the curve, and
s169 (`perf-speculative/`) priced the existing prefill chunk at
n=4..32. This row fills N=2..8 for both surfaces that exist or
could exist today, gate: bit-identical logits vs N serial decodes,
labelled c(N) [VM t1].

## Surfaces (audited before measuring, engine-v19-kvauto @1bc2d66)

- **No verify path in the engine.** No `--verify`; prefill computes
  "logits only at the last prompt position" (engine.rt header), so a
  batched pass cannot return N logit vectors today.
- `--score` is teacher-forced **serial** decode: `can_batch = !score`
  disables chunked prefill, each position runs the decode step with
  full logits. Its c(N) = N by construction; it is the baseline a
  verify must beat, and the only per-position-logits surface.
- Prefill chunk is the only batched path: 32-lane padded
  (`t_count=ceil(n/32)*32`), s169 measured c≈15 flat for n≤32.
- The candidate verify arithmetic is s200's row-lane batched matvec
  (decode layouts, N activation columns sharing weight load/extract).
  s425 extends that probe to the full N=1..8 curve. Limits: synthetic
  weights/activations, matvec aggregate only (85.7% of decode step,
  profile2); attention/norm/quantize excluded, converted via
  c_step_est = 0.857·c_matvec + 0.143·N as in s200. No VNNI.

## Hypotheses

Metric: c(N) = T_N/T_1, paired same-round interleaved rotated order,
median of rounds, `taskset -c 3` [VM t1], load recorded. Engine
ratios same-run (prefill_s × decode_tok_s). Absolutes unquotable
under sibling contention; only paired/same-run ratios claimed.

- **H1 (curve shape):** c_matvec(N) is near-linear ≈0.80–0.88·N with
  no knee at small N: c(2)∈[1.55,1.85], c(3)∈[2.35,2.70],
  c(6)∈[4.8,5.4], c(7)∈[5.6,6.3]; c(4),c(5),c(8) reproduce s200
  within ±10% (3.34–3.37 / 4.03–4.12 / 6.96–8.10). Why: dominant
  `vpmullw` lane multiplies scale exactly with N; shared
  load/extract is a minority (s200). Pass = all of c(2),c(3),c(6),
  c(7) in range; fail = any outside (a knee below range would
  reopen speculation; above range worsens it).
- **H2 (speculation gate):** c_step_est(N=5) ∈ [4.0,4.4], i.e.
  s169 gate c(k=4)≤2.2 FAILs again, and even c_step_est(2) > 1.5.
  Pass (hypothesis held) = both true → NO-GO stands for row-lane
  verify at every N=2..8, not just k=4.
- **H3 (bit-identical gate, kernel level):** batched-N output is
  bitwise identical to N serial N=1 runs for every N=2..8, on the
  aggregate gate shape (Q4 3072×1024) **and** the logits shape
  (Q6 151936×1024), bad=0; scalar-oracle check also bad=0. Why:
  per-token i16 split arithmetic is unchanged by column batching.
  This is the logits gate at the only level a verify kernel exists;
  engine-level N-logit verify cannot be run (no surface, above).
- **H4 (engine surfaces):** (a) `--score` fed a greedy-generated
  stream reports top1 == actual next token at every scored position
  (serial-path identity vs decode; any miss = logits differ between
  score and decode paths). (b) Prefill-as-verify c_engine(N),
  N=2..8, chunk32, is flat in N within noise, all in [10,22] steps
  (32-lane padding dominates; s169 n=4:17.1, n=8:15.1). Pass =
  (a) exact and (b) no monotone trend toward ≤8.
- **H5 (anchor, weak):** probe T_1 / engine decode-step time
  (same session, [VM t1]) ∈ [0.70,1.00], consistent with matvec
  ≈85.7% of step. Contention-sensitive; inconclusive is an
  acceptable outcome and does not block H1–H4 (ratios paired).

## Method

`verify_curve.c` = s200 `verify_bench.c` generalized (Ns 1..8,
dispatch 1..8, per-N exactness incl. logits shape); `build.sh`;
rounds=5 default. Engine: candidate copy build of
`engine-v19-kvauto/engine.rt` (read-only reference, output /tmp),
Qwen3-0.6B Q4_K_M, `engine_probe.py` for H4/H5. Small probes,
taskset -c 3, loadavg recorded per run.

## Results [VM t1]

Kernel probe, adjacent-paired c (T1 bracketed before/after each N),
pooled run2+run3, 8 samples/N, loadavg 0.5–11.6 across runs
(sibling bursts; absolutes throttled ~5–10× by shared CPU quota,
only paired ratios claimed). Run1 (s200 same-round pairing) is
kept as estimator-failure evidence: bursts inside multi-second
rounds gave c(N=4)<c(N=3); adjacent pairing fixed coherence.

| N | c_matvec med [range] | c/N | c_step_est |
|---:|---|---:|---:|
| 1 | 1.050 [0.750..1.420] (self-check) | — | 1.043 |
| 2 | 1.547 [1.346..2.001] | 0.774 | 1.612 |
| 3 | 2.350 [1.757..3.347] | 0.783 | 2.443 |
| 4 | 3.652 [2.372..4.523] | 0.913 | 3.702 |
| 5 | 4.091 [3.121..4.992] | 0.818 | 4.221 |
| 6 | 5.465 [5.099..6.507] | 0.911 | 5.541 |
| 7 | 6.492 [5.297..7.579] | 0.927 | 6.565 |
| 8 | 7.067 [6.545..9.570] | 0.883 | 7.200 |

Engine (candidate copy of engine-v19-kvauto, chunk32, kv f32,
loadavg 4.4–9.8, `engine_run.txt`): `--score` top1 == greedy next
token at 32/32 generated positions; serial score step 92.6 ms vs
decode step 88.7 ms same-session contended (score adds full-vocab
logsumexp). Prefill-as-verify c_engine(N) medians N=2..8:
21.2 / 20.1 / 19.8 / 19.8 / 19.3 / 16.9 / 19.2 steps — flat, one
contended rep at N=7 (13.95); all other reps 18.4–22.4.

Exactness: oracle bad=0; batched-vs-serial bitwise bad_tokens=0
for every N=2..8 on gate (Q4 3072×1024) and logits
(Q6 151936×1024) shapes, all runs.

## Hypotheses checked

- **H1 partially held.** Shape as predicted: near-linear, no knee,
  c/N 0.77–0.93. Point ranges missed at edges: c(2)=1.547 vs
  [1.55,1.85] (below by 0.003), c(3)=2.350 at lower edge,
  c(6)=5.465 vs [4.8,5.4], c(7)=6.492 vs [5.6,6.3] (above).
  s200 reproduction: c(5)=4.091 ✓ in [4.03,4.12], c(8)=7.067 ✓ in
  [6.96,8.10], c(4)=3.652 ~+9% over s200 3.34–3.37. Estimator
  noise is large (N=1 self-check med 1.050, range 0.75–1.42), so
  edge misses are within noise; the decision-relevant claim —
  no small-N knee, sharing buys only ~10–20% — held.
- **H2 held.** c_step_est(5)=4.221 ∈ [4.0,4.4], gate ≤2.2 FAILs
  by ~1.9×; c_step_est(2)=1.612 > 1.5. Row-lane verify loses at
  every N=2..8: even N=2 costs 1.61 steps to yield ≤2 tokens
  before acceptance losses. **Speculation NO-GO stands**, now on
  the full curve, not just k=4.
- **H3 held.** Bit-identical batched vs serial logits-shape (and
  gate-shape) outputs, all N=2..8, bad=0. Arithmetic form is
  verify-safe; speed is the blocker. Engine-level N-logit gate
  remains un-runnable: no verify surface exists (prefill logits
  last-position only).
- **H4 held.** (a) `--score` top1 exact 32/32 on greedy stream —
  score and decode logits agree at argmax level (full-logit
  identity not exposed; score argmax is unmasked, decode masked,
  no masked-argmax case arose). (b) c_engine flat ≈19–21 ∈
  [10,22], no trend to ≤8; slightly worse than s169's ~15–17
  (v19-kvauto chunk32, heavier contention; same-run ratio).
- **H5 inconclusive** (as allowed): probe T1 brackets 153–531 ms
  vs engine decode step 88.7 ms, measured at different loads;
  shared-quota throttling makes cross-run absolutes meaningless.
  The 0.857 matvec fraction remains profile2's, unre-anchored.

What changes: c(N) is now known for both existing surfaces
(prefill chunk ≈19–21 flat; serial score = N) and the candidate
row-lane kernel (curve above). No N in 2..8 makes speculation
pay with prompt-lookup acceptance (s169) or even α=1 at N≥3
(c_step_est(3)=2.44 < 3 only marginally, acceptance <1 kills it;
N=2 c=1.61 needs tok/round >1.61, s169 pooled max 1.23). Next
spike remains a dot-form verify (VNNI/tlane, s200) — not this
row, and VNNI is gated tonight. Row done: curve + gate measured,
NO-GO confirmed with full N range.

## Reproduce

```bash
bash build.sh && taskset -c 3 ./verify_curve 4   # kernel curve
python3 engine_probe.py                          # needs /tmp/s425/engine
```
Engine build: rattle build --unproved -O3 of
`../engine-v19-kvauto/engine.rt` (read-only), one known simplify
note. Files: `verify_curve.c`, `build.sh`, `run1.txt` (discarded
estimator), `run2.txt`, `run3.txt`, `engine_probe.py`,
`engine_run.txt`.
