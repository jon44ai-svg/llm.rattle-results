# engine-v19 — combined candidate (s184)

Stack of the four merged v18 transforms on engine-v17, applied
sequentially by `transform.py` (imports each sibling transform
with redirected input/output; anchor assertions all live):

1. `engine-v18-i16fix` (s181) — split-16 i16 reduce, exact fix
   for the reachable 60960 wrap.
2. `engine-v18-fusedrope` (s146) — `qk_norm_rope_kv` fusion.
3. `engine-v18-argmax` (s153) — fused greedy `argmax_r32_q6`.
4. `engine-v18-simdquant` (s183) — `Simd<f32,8>` quantize_block.

**Order/conflicts:** functional anchors are disjoint (different
functions/call sites), so stacking order is not load-bearing;
merge order used. Only labelling anchors conflict — all four
rewrite the banner `println!`, fusedrope+argmax prepend header
comments, argmax asserts exactly 2 `engine_v17` occurrences
(fusedrope's usage string breaks that). `transform.py`
normalises banner/header/usage back to v17 form between stages
and relabels v19 once at the end. No functional text is touched
by normalisation.

**Excluded:** s182 top-k threshold-select — not merged when
s184 was claimed; sampling (`temp>0`) still full-sorts. Stack
it as stage 5 when it lands (its sampler anchors are disjoint
from argmax's greedy dispatch, but verify).

## Gates [VM t1]

- Build unproved `-O3`, pinned compiler: **zero `simplify`
  notes** (`build.log`); binary 755,672 B vs fresh v17
  747,392 B. engine.rt 6,684 lines, sha256 `d0aedac0…`.
- **Paris**: "The capital of France is **Paris**."
  (`run_paris.txt`).
- **gen_sha `6f9867799d6f`** pp128 gen128 in **both** modes
  (rep `--chunk 128`, orig `--prefill orig-drop --chunk 64`;
  `run_pp128gen128_v19{rep,orig}.txt`).
- **`--debug` identical** vs fresh-built v17: top5/gen/checksum
  lines diff empty, checksum `-18188490943612.0820312500` both
  (`run_paris_debug_v{17,19}.txt`).

## Bench [VM t1] paired — noise-bound, no speed claim

`bench.py` pp128 gen32, 5 rounds, order-rotated, taskset -c 3
(`bench.txt`). Sibling contention severe (loadavg 2.6–6.4 on
4 vCPU; absolutes ~3× below quiet v17). Paired ratios vs v17
same round: v19rep pp median 0.602 [0.455–0.962], dec 0.910
[0.308–1.046]; v19orig pp 0.962 [0.581–1.560], dec 1.048
[0.520–1.420]. The orig control swings as much as rep, so
nothing here resolves the expected ≤~1% combined effect
(fusedrope ceiling ~1.6% prefill, argmax ~0.2% decode,
simdquant ~+0.4%, i16fix ~0). gen_sha single-valued
`ff4a1374eb22` (gen32) across all 20 runs. Quiet-VM paired
re-bench (s185 harness) required before quoting any speedup;
correctness gates above are the s184 claim.
