# bench-s473-kvwrite-f16 — decode kv_write f16 confirm paired (s473)

Candidate: `perf-kvwrite-s423/engine.rt` (s423 branchless
Simd<u32,16> f32->f16 `kv16_store`, parked: exact, f16
paired decode median 0.9864 [VM t1] at loadavg1 1.3-1.7,
below the >=1.005 gate; f32 layout-noise control 1.0119).
Shipped: `engine-v19-kvauto/engine.rt` (default f32,
`--kv f16` scalar `f32_to_f16` x57,344/token decode).
This row confirms or overturns the s423 park with more
rounds + a same-session f32 control. No promotion here;
Jon decides. Disjoint: only this dir + s473 kanban row.

Protocol [VM t1]: Qwen3-0.6B-Q4_K_M, pp128 ids
(`engine-v17/ids_pp128.txt`), `--gen 128 --chunk 128`
(s423 used gen64; gen128 gives shipped-pin gen_sha and
127 decode steps, less timing noise, same kv_write/token),
`taskset -c 2` (s423 used c3; at write time 5 sibling
benches were pinned to c3 and loadavg1 was 3.5-8.6, so
absolutes are not comparable to s423 — paired ratio is
the estimand, both arms same core). ABBA/BAAB rounds,
round ratio = mean(cand decode_tok_s)/mean(base).
Blocks of [f16, f16, f32] x5: 10 f16 rounds (40 runs) +
5 f32 control rounds (20 runs), temporally interleaved.
f32 d==128 kv_write is untouched by the candidate (s146
already SIMD), so f32 ratio estimates binary-layout +
noise bias; DiD = median_f16 / median_f32.

Verdict rule (pre-registered): promote-worthy only if
median f16 >= 1.005 AND >=7/10 f16 rounds >= 1.005 AND
DiD >= 1.005. Confirm-park if median f16 < 1.005 AND
>=7/10 f16 rounds < 1.005. Otherwise inconclusive-noise.

## Hypotheses

Written before any s473 build/run, 2026-12-28 ~01:42 UTC
(loadavg 8.60/5.60/4.26). Metric [VM t1] unless stated.

- H1 exactness (pass/fail): every run gen_sha == shipped
  pin for its mode: f16 `4a9dee8c4031`, f32
  `6f9867799d6f`, both binaries, 60/60 runs. Why: s423
  proved vector conversion bit-identical (2,042,496
  patterns, 0 mismatches) and pins held there.
- H2 f16 decode: median paired ratio 0.98-1.00, i.e.
  < 1.005 gate, >=7/10 rounds < 1.005 -> confirm-park.
  Why: s423 quieter rerun median 0.9864; branchless
  vector path pays ~30 ops + variable shifts vs cheap
  predictable-branch scalar in situ; no F16C either side.
- H3 f32 control: median paired ratio 0.99-1.02
  (layout/noise only, s423 saw 1.0119); DiD 0.97-1.00,
  < 1.005. Why: candidate does not touch d==128 f32
  kv_write, so any f32 offset is bias, not effect.
- H4 absolutes: shipped f16 decode median well below
  quiet 30-32 tok/s (predicted 12-30) under sibling
  load; not gated. Prefill paired f16 ratio secondary,
  predicted 0.98-1.02 (kv_write is a smaller prefill
  share; matmat dominates).
- H5 build: both unproved -O3, exactly one known
  simplify note each (`attn_head_prefill_simd_f16`);
  sizes ~870 KB shipped / ~883 KB candidate (s423).
  Source sha256: shipped `544fb7dfb174...`, candidate
  `18ba8c230643...` (asserted in build.sh).

## Hypotheses checked

Run 2026-12-28 01:43-01:56 UTC, 60/60 runs (`run.log`,
`results.jsonl`), loadavg1 during runs 1.12-13.49
(sibling wave benches; cell CPU quota shared, core
pinning does not isolate). [VM t1 taskset -c 2]

- H1 exactness: **held.** Pins 60/60: f16 every run
  `4a9dee8c4031`, f32 every run `6f9867799d6f`, both
  binaries. Candidate exactness re-confirmed.
- H2 f16 decode: **median held, round clause failed.**
  Round ratios [0.9399, 0.9709, 1.0326, 0.9394, 0.9535,
  0.8830, 1.1519, 1.0082, 1.0821, 1.0342], median
  0.9896 (predicted 0.98-1.00), geomean 0.9968, but
  only 5/10 rounds < 1.005 (predicted >=7/10).
  Round-ratio log SD 0.074 — contention noise is ~7%,
  an order above the 0.5% gate.
- H3 f32 control: **failed.** Median 0.9690 (predicted
  0.99-1.02), geomean 0.9455, ratios [0.8914, 0.8581,
  0.9690, 1.0379, 0.9824]. DiD 1.0213 (predicted
  0.97-1.00); block DiD median 1.0717 exploratory.
  The control itself is biased/noisy at this load, so
  DiD cannot rescue a 0.5%-level estimate; it also
  contradicts s423 DiD 0.9748, confirming noise, not
  a hidden f16 gain.
- H4 absolutes: **held** (shipped f16 median decode
  17.97, cand 18.37 tok/s, predicted 12-30; f32 base
  19.88/cand 18.61). Prefill f16 median ratio 1.0476,
  outside predicted 0.98-1.02 — same noise, not a
  claim.
- H5 build: **held.** Source sha256 asserted OK;
  870,336 B base / 882,848 B cand, one known simplify
  note each (`build.log`), matching s423 sizes.

## Verdict: INCONCLUSIVE-NOISE; park stands

Pre-registered rule: neither promote-worthy (median
0.9896 < 1.005) nor confirm-park (only 5/10 rounds
< 1.005). Exactness is confirmed (60/60 pins); speed
at the >=1.005 gate is not resolvable under sibling
load (control median itself 0.969). Decision unchanged
from s423: candidate stays parked, not promoted —
burden of proof (>=1.005 paired, quiet) met in neither
s423 (0.9864 at load 1.3-1.7) nor s473. A confirm at
0.5% precision needs a quiet window (loadavg1 <~1.2,
no sibling benches), s423 protocol, >=10 f16 rounds +
f32 control; do not re-run under wave load.
