# perf-topk-threshold-s472 — decode sampler top-k threshold/cap probe (s472)

Question: shipped threshold-select sampler (s182/s189, in
engine-v19-kvauto) is gated `0 < top_k <= 256`; `top_k > 256`
falls back to collect+full-sort of ~151.6k candidates
(bench-sampler: k300 control paired decode ~1.0 vs v17, i.e.
~1.7x slower temp decode than k<=256). perf-topk (s154) measured
only k=20/40 and guessed "for much larger k (>=128, unmeasured)
dispatch to heap". This probe measures the k-sweep crossover
threshold-insertion vs partial-heap vs binary-insert threshold
vs full-sort, to price (a) whether 256 is the right threshold
cap, (b) whether a heap dispatch above it removes the k=257
cliff, (c) adversarial (ascending-id) worst case.

Method: standalone C proxy (same style as perf-topk s154; NOT
engine/Rattle code, no repo code executed), gcc -O3
-march=native, vocab 151936, ~151.6k generatable (tail +
scattered mask, masked logits = 1e30 so exclusion is checked),
k in {20,64,128,256,512,1024,4096}, dists normal+peaks /
0.5-quantized ties / ascending adversarial, 4 rotating logit
sets, variants order-rotated interleaved rounds, `taskset -c 3`
[VM t1]. Sibling waves running: absolutes contended, paired
same-round ratios + medians are the claim. Exactness: every
variant vs full-sort reference, exact id + float bits, all
dists x sets x k. Instrumented counts (insertions, shift
moves, heap replacements) on one set explain the curves.
Order contract: desc logit, ties asc id.

## Hypotheses (written before the run, 2026-12-28 ~03:42 IST)

- H1 exactness: bad=0 for threshold / binsert / heap vs
  full-sort across all dists (incl. heavy ties, masked 1e30)
  x k up to 4096 [VM t1]. Strict-> threshold + shift-while-<
  and heap replace-only-on-strictly-better preserve tie order.
- H2 realistic (normal+peaks) threshold curve: ~flat
  0.13–0.30 ms/call contended at k<=256 [VM t1] (s154:
  0.153–0.167 at k20), then insertion shifts
  ~(k ln(N/k)) inserts x ~k/2 moves make it rise:
  k1024 >= 3x k256, k4096 >= 10x k256 and within 3x of
  full-sort. Crossover vs heap between k64 and k512.
- H3 heap flat: partial-heap realistic median within
  0.15–0.60 ms/call contended for ALL k<=4096 [VM t1]
  (replacements ~k ln(N/k), sift log k; scan dominates),
  i.e. >=20x faster than full-sort at k512–4096 — a heap
  dispatch above the threshold cap removes the k=257 cliff
  (engine-level expectation: temp decode back to
  greedy-class ~1.7x vs current k>256 fallback, per
  bench-sampler k300 control; Rattle scalar heap still
  needs its own gate, this is a C proxy).
- H4 adversarial ascending: threshold collapses O(N*k/2)
  moves — k256 >= 10x its realistic k256 time and slower
  than full-sort by k512; heap stays <= 5x its realistic
  time at every k (N replacements x log k sift). Real
  logits are ~random in id order, so this bounds worst
  case, it does not set the realistic cap.
- H5 binsert (binary search + memmove) vs linear-shift
  threshold: <=1.2x at k<=256 realistic (scan-bound),
  1.5–4x faster where shift-bound (k>=1024 realistic,
  ascending k>=128) — moves remain O(k) per insert, so
  it delays but does not remove the crossover.
- H6 full-sort flat in k: normal-dist median within
  +/-25% between k256 and k1024 [VM t1 contended]
  (s154: 51.9–54.2 ms k20/40 contended; absolutes here
  load-dependent, flatness is the claim).
- Decision gate: recommend dispatch threshold k<=K*,
  heap K*<k<=4096 (or k<generatable), full-sort only
  k=0 / k>=generatable, iff H1+H3 hold and heap realistic
  <= 2x threshold at K*; K* = largest k where threshold
  realistic median <= heap median. If heap loses at all
  k<=4096 realistic, recommend raising threshold cap to
  the measured crossover instead. No engine promotion
  (Jon's call); Rattle implementation + seeded gate owed
  before any ship claim.

## Results [VM t1, contended loadavg ~7.6-9.4, 4 vCPU]

Raw: `run1.txt` (exactness+counts+9-round sweep),
`run2-curve.txt` / `run3-curve-min.txt` (normal k-curve
interleaved across k, 15/31 rounds). Contention artifact
found and handled: ~17.5 ms quota-stall quanta land inside
longer calls (single-rep traces: threshold k512 reps
0.82 ms with occasional 15.8/17.9/39.9 ms; heap k4096 min
2.48 ms, median 17.5 ms). Medians of >=1 ms calls and
paired ratios against a stall-hit variant are therefore
inflated; **min/p25 over 31 interleaved rounds** is the
curve estimator below, paired ratios quoted only where
both sides are sub-ms.

Exactness: **bad=0, checked=219,600, ALL EXACT**
(3 dists x 4 sets x 7 k x 3 variants vs full-sort).

Counts (set0, normal): inserts = heap replacements exactly
at every k (188 @k20, 1,635 @256, 5,070 @1024, 15,095
@4096, matching k ln(N/k)); threshold shift moves
1,845 / 227,633 / 2,850,634 / 34,785,699 — moves, not
inserts, are the threshold cost. Ties ~0.6x the inserts.
Ascending: ~151.6k inserts/replacements at every k,
moves 38.6M @k256, 612M @k4096.

Normal-dist curve, min ms/call [VM t1 contended, run3]:

| k | threshold | binsert | heap |
|---:|---:|---:|---:|
| 128 | **0.176** | 0.181 | 0.185 |
| 256 | 0.319 | 0.271 | **0.270** |
| 512 | 0.816 | 0.475 | **0.435** |
| 1024 | 2.545 | 0.927 | **0.753** |
| 2048 | 38.360 | 2.070 | **1.345** |
| 4096 | 219.345 | 20.246 | **2.446** |

(run1 medians k20: threshold 0.112 / heap 0.117;
k64: 0.131 / 0.145. Full-sort median contended:
normal 200.9 ms @k256, 202.1 @k1024; ties 123.8/123.8;
ascending 36.5 @k256, 67.3 @k1024. s154 quieter full-sort
~52 ms — absolutes load-bound, ratios/flatness claim.)

- Crossover realistic: threshold wins k<=128, heap wins
  k>=256 (min ratio heap/threshold 0.85 @256, 0.53 @512,
  0.30 @1024, 0.035 @2048, 0.011 @4096). Scalar shift
  collapses past k1024 (buf outgrows L1 while logits
  stream): threshold k4096 min 219 ms is worse than
  full-sort. Binsert (memmove) delays collapse ~10x at
  k4096 but still loses to heap everywhere k>=256.
- Heap is the only variant flat-ish to k4096: min
  0.435 ms @512, 0.753 @1024, 2.446 @4096 [VM t1] —
  vs ~33 ms decode step, +1.3% / +2.3% / +7.4%.
  Same-run median vs full-sort: 700x @k256, 259x @k1024.
- Ascending adversarial (run1 medians): threshold
  305 ms @k256 (908x its realistic time, already slower
  than full-sort 36.5 ms), 4,589 ms @k4096; heap
  62 ms @k256, 104 ms @k4096 (4.9-43.6x paired vs
  threshold but far above its realistic time); binsert
  best of the selectors @k128-512, full-sort wins
  k>=256. Bounds worst case only; real logits are
  ~random in id order.

## Hypotheses checked

| # | predicted | measured [VM t1 contended] | verdict |
|---|---|---|---|
| H1 | bad=0 all dists/k | bad=0, checked=219,600 | **held** |
| H2 | thr flat k<=256, k1024 >=3x k256, k4096 >=10x & within 3x full-sort, crossover k64-512 | min 0.176@128/0.319@256; k1024 8.0x k256; k4096 687x k256, ~full-sort-or-worse; crossover k128-256 | **held except k4096 far worse than predicted** (scalar-shift cache collapse) |
| H3 | heap 0.15-0.60 ms all k<=4096, >=20x vs full-sort k512-4096 | min 0.435@512, 0.753@1024, 2.446@4096; 259-700x vs full-sort same-run | **direction held, 0.60 ms ceiling failed k>=1024** — still <=7.4% of decode step |
| H4 | ascending thr >=10x realistic @256, slower than full-sort by k512; heap <=5x realistic | thr 908x, slower than full-sort already @256; heap 217x its realistic @256 median | **threshold half held (earlier), heap half failed** |
| H5 | binsert <=1.2x k<=256, 1.5-4x shift-bound | paired 0.93-1.02 k<=128, 1.18-1.28 @256, 1.7 @512, min-ratio 2.7 @1024, 10.8 @4096; ascending 6.5-8.9x | **held, exceeded at k4096** |
| H6 | full-sort flat k256 vs k1024 +/-25% | normal 200.9->202.1 ms (+0.6%), ties 123.76->123.80 | **held** |

## Recommendation (decision gate)

Keep threshold-select for `0 < k <= 256` as shipped
(heap is 18% faster at k256 but by 0.049 ms = 0.15% of
decode step; no churn). Add **partial-heap dispatch for
`256 < k <= 4096`** (measured bound; k>4096 unprobed,
keep full-sort there and for k=0 / k>=generatable).
This removes the k=257 cliff: C-proxy sampler cost at
k512 drops full-sort-class (~52-201 ms contended range)
to heap min 0.435 ms [VM t1]; engine expectation temp
decode k257-4096 back to greedy-class (~1.7x vs current
fallback per bench-sampler k300 control), minus <0.5 ms
at k<=512. Owed before ship: Rattle heap implementation
(scalar sift may differ from C proxy), seeded-identical
gate vs current fallback at k300/k512/k4096 incl. ties,
paired [VM t1] temp decode. No promotion (Jon's call).
Adversarial-id-order logits remain full-sort territory
for every selector; not a realistic dispatch input.

Reproduce: `gcc -O3 -march=native -o topk_threshold_bench
topk_threshold_bench.c -lm && taskset -c 3
./topk_threshold_bench` (sweep) / `./topk_threshold_bench
curve` (k-curve) / `single <variant 0=thr,1=bin,2=heap>
<k> <reps>`.
