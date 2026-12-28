# bench-s572-kvwrite-f16-bundle — kvwrite f16 bundle price (s572)

Question: what does the s423 SIMD `kv_write` f16 candidate
(branchless Simd<u32,16> f32->f16 `kv16_store`, exact) cost or
earn when *bundled* onto the current decode promotion candidate
`engine-v19-kvauto-decode2` (s413/s414 Q4/Q6 slice-hoist; quiet
paired decode 1.0639x, pp 0.9825x vs shipped [VM t1],
bench-decode2), instead of onto shipped alone (s423 median f16
0.9864 at loadavg1 1.3-1.7; s473 confirm median 0.9896,
inconclusive-noise, park stands)? Three arms, same session:
shipped `engine-v19-kvauto`, decode2, bundle = decode2 + s423
transform applied to the decode2 source (`transform.py` here,
anchor-asserted; kv section untouched by decode2, so anchors
must match exactly once or the build stops). No promotion, no
shipped-engine change; Jon decides any bundle composition.
Disjoint: only this dir + s572 kanban row.

Protocol [VM t1]: Qwen3-0.6B-Q4_K_M, pp128 ids
(`engine-v17/ids_pp128.txt`), `--gen 128 --chunk 128`,
`taskset -c 2`, fresh process per run, memguard waits for
MemAvailable >= 900 MiB before each run (<=300 s, else the run
is recorded blocked and skipped). Blocks of [f16, f16, f32] x6:
12 f16 rounds (3 arms once each per round, order = all 6
permutations x2, Latin-balanced) + 6 f32 control rounds
(bundle vs decode2 ABBA/BAAB; f32 d==128 kv_write is untouched
by kvwrite, so f32 ratio = binary-layout/noise bias;
DiD = median f16 bundle/decode2 / median f32 bundle/decode2).
Round ratio = per-round arm decode_tok_s quotient; claim =
median of round ratios. Source sha256 asserted in build.sh:
shipped `544fb7dfb174...`, decode2 `09b60057bb0a...`,
s423 candidate reference `18ba8c230643...` (not an arm here).

Decision rule (pre-registered): kvwrite earns a slot in the
decode bundle only if median f16 bundle/decode2 >= 1.005 AND
DiD >= 1.005. If median < 1.005, recommend bundle = decode2
alone (kvwrite excluded) — burden of proof is on the added
code, so inconclusive-noise also excludes. Bundle/shipped is
reported as the total bundle price either way.

## Hypotheses

Written before any s572 transform/build/run, 2026-12-28
(loadavg1 ~10.9, sibling overnight waves; absolutes will be
steal-affected, paired ratios are the estimand). Metric
[VM t1] unless stated.

- H1 exactness (pass/fail): every run gen_sha == shipped pin
  for its mode, all 3 arms: f16 `4a9dee8c4031`, f32
  `6f9867799d6f` (60/60 if no memguard blocks). Why: decode2
  is kernel-order-identical (bench-decode2 H1 held) and s423
  vector conversion is bit-identical (2,042,496 patterns,
  0 mismatches; s473 pins 60/60).
- H2 total bundle price: median f16 decode bundle/shipped
  1.03-1.08. Why: decode2 f32 quiet gain 1.0639 should mostly
  transfer to f16 (same Q4/Q6 decode kernels), minus kvwrite
  drag of ~0-1.5% (s423/s473 medians 0.986-0.990).
- H3 incremental kvwrite in bundle: median f16 decode
  bundle/decode2 0.98-1.00, i.e. below the 1.005 slot gate,
  with a majority of rounds < 1.005. Why: no mechanism for
  decode2 to change kvwrite economics — scalar conversion is
  cheap in situ (predictable branches, no F16C either side),
  branchless vector path pays ~30 ops + variable shifts
  (s423 H3). Expected verdict: exclude kvwrite from bundle.
- H4 decode2 transfer: median f16 decode decode2/shipped
  1.03-1.09. Why: H2 mechanism without kvwrite drag; if this
  fails while H2 holds, kvwrite is somehow helping in bundle
  and H3's mechanism story is wrong.
- H5 f32 control: median f32 decode bundle/decode2
  0.98-1.02 (layout/noise only; s423 control 1.0119, s473
  control 0.9690 under heavier load — wider here would mean
  DiD is unusable and H3 rests on the raw median alone).
  DiD predicted 0.97-1.01, < 1.005.
- H6 prefill (secondary): median f16 prefill bundle/shipped
  0.96-1.02 (decode2 pp cost 0.9825 quiet; kvwrite is a
  smaller prefill share, matmat dominates). Not gated.
- H7 build: all three unproved -O3, exactly one known
  simplify note each (`attn_head_prefill_simd_f16`);
  bundle binary = decode2 binary + 8-16 KB (s423 delta over
  shipped was +12,512 B). Transform anchors each match
  exactly once in the decode2 source.
- H8 contention: loadavg1 stays > 2 for most runs; shipped
  f16 decode absolute median well below quiet ~30 tok/s
  (predicted 12-28); round-ratio log SD >= 0.03, so a 0.5%
  effect is not resolvable — H3 is a direction/burden-of-proof
  call, not a precise price, unless the median lands far
  from 1.0.

## Hypotheses checked

Run 2026-12-28 03:58-04:18 UTC, 60/60 runs, 0 memguard
blocks (`run.log`, `results.jsonl`), loadavg1 2.2-16.6
during runs (sibling waves; steal regime changed repeatedly
mid-round). [VM t1 taskset -c 2]

- H1 exactness: **held.** Pins 60/60: f16 every arm
  `4a9dee8c4031`, f32 `6f9867799d6f`. Bundle source
  sha256 `fdf47d83aa38...` (`build.log`).
- H2 total bundle price 1.03-1.08: **median in range,
  mechanism not credited.** Median f16 bundle/shipped
  decode 1.0476 (geomean 1.1176, rounds 0.8788-2.0055,
  logSD 0.2179). With H4/H5 failed, this median cannot be
  decomposed into decode2 gain minus kvwrite drag; it is a
  noise-regime number, not a quotable bundle price.
- H3 incremental kvwrite 0.98-1.00, majority <1.005:
  **failed raw, held after control.** Raw median f16
  bundle/decode2 1.0909 (10/12 rounds >=1.005, logSD
  0.2632) — but the f32 control, where kvwrite is inert,
  shows the same +9% (H5), and DiD = 0.9995. The raw gain
  is binary-layout/regime bias, not kvwrite; the
  control-adjusted kvwrite price in bundle is ~1.000,
  consistent with s423/s473 (no gain), not with a real
  +9% conversion saving (57,344 conversions cannot be 9%
  of a decode step; s423 micro bound was ~1.18 ms of
  ~30 ms even before in-situ scalar cheapness).
- H4 decode2 transfer 1.03-1.09: **failed.** Median f16
  decode2/shipped 0.9468 (geomean 0.9584, logSD 0.2559,
  4/12 >=1.005). Either decode2's quiet f32 gain does not
  transfer to f16, or (more likely at logSD 0.26) this
  session cannot measure a ~6% effect. bench-decode2's
  quiet 1.0639 [VM t1] remains the decode2 price; this
  run neither confirms nor overturns it.
- H5 f32 control 0.98-1.02: **failed; DiD held.** Control
  median 1.0914 (rounds 0.9841-1.1929, logSD 0.0731,
  5/6 >=1.005) — a systematic bundle-binary advantage
  where kvwrite cannot act. DiD 0.9995, inside predicted
  0.97-1.01 and below the 1.005 slot gate. Lesson: at
  this load, layout bias (~9%) dwarfs every effect priced
  here except via the control; raw paired medians without
  an inert-mode control would have falsely promoted
  kvwrite.
- H6 prefill bundle/shipped 0.96-1.02: **failed.** Median
  1.0732, logSD 0.4528 (one round 4.3965, steal regime
  break). Not gated, not quotable.
- H7 build: **held.** One known simplify note each
  (`attn_head_prefill_simd_f16`); sizes shipped 870,576 /
  decode2 866,480 / bundle 878,912 B; bundle-decode2
  +12,432 B inside predicted 8-16 KB; transform anchors
  matched exactly once on decode2 source.
- H8 contention: **held, worse than predicted.** Shipped
  f16 decode absolute median 14.37 tok/s (predicted
  12-28; quiet ~30); round-ratio logSD 0.22-0.26 vs
  predicted >=0.03. Absolutes: f16 shipped 14.37 /
  decode2 12.50 / bundle 15.07, f32 decode2 15.09 /
  bundle 16.52 tok/s [VM t1] — steal-affected, do not
  quote as engine speeds.

## Verdict: EXCLUDE kvwrite from the decode bundle

Pre-registered rule: slot requires median f16
bundle/decode2 >= 1.005 AND DiD >= 1.005. Raw median
1.0909 passes, DiD 0.9995 fails — the apparent gain is
present at full size in the inert f32 control, so it is
not kvwrite. Recommend bundle = decode2 alone; kvwrite
f16 stays parked (s423/s473/s572 three sessions, exact
every time, control-adjusted price ~1.000/0.986/0.990,
never >=1.005). Total bundle-vs-shipped f16 price is
unresolved by this session (H2/H4); pricing it needs a
quiet window (loadavg1 <~1.2, no sibling benches) with
the same 3-arm + f32-control design, which is reusable
as-is (`bench.py`, resume-capable). No promotion here;
Jon decides.
