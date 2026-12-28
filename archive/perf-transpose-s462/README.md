# perf-transpose-s462 — prefill transpose blocked price, paired (s462, 2026-12-28)

Foreign-C micro spike only; shipped `engine-v19-kvauto` untouched,
nothing integrated, no promotion. Disjoint dir on `quill/s462`.

Context: s405/s406 (`perf-prefill5/`) priced row-blocked
transpose/resid-add around the v13 8x8 SIMD tile under sibling
contention (loadavg ~2.5-3.9), ratio-of-medians only: rb128 add
1.041/1.121/1.083, copy 1.012/0.953/1.054 (rows 1024/3072/2048,
T=128) [VM t1 contended]. DEAD-ENDS #16 closed loop-order blocking
beyond the 8x8 tile, reopening only on a quiet profile showing resid
share >~3% (rb128 bundling only). This row re-prices it paired:
per-round ratios vs current, an A/A control to price noise, the
engine-weighted per-layer composite, and a rotating-buffer composite
(matmat between calls evicts; hot same-buffer micro is a floor on
time / ceiling on share translation).

Engine call mix per layer, Qwen3-0.6B (H=1024 L=28 NQ=16 NKV=8
D=128 I=3072, profile2), chunk T=128: copy q rows=2048, k 1024,
v 1024, gate 3072, up 3072; resid-add rows=1024 x2. Variants:
cur (t-outer, engine order), curAA (identical A/A control),
rb64/rb128/rb256/rb512 (row-block outer, t inner), tb32 (32-wide
t-block outer, rows inner, t inner), rb128tb32 (both). All use the
same AVX2 8x8 tile as s405/s406 mirroring `transpose8_tile`.
Exactness: memcmp vs scalar oracle per shape/variant before timing.

## Hypotheses (written before runs, rule 12)

- H1 (exactness): every variant bit-identical to scalar oracle
  (memcmp) for copy and add at rows 1024/2048/3072, T=128.
  Why: loop order only; tile arithmetic unchanged.
- H2 (blocked component price): best blocked variant paired
  per-round median vs cur [VM t1] is 1.00-1.10 on the
  engine-weighted composite (hot), i.e. below the 1.10 component
  gate; rb128 is the best or tied-best blocked variant, rb64
  <=1.00, rb512 ~cur. Why: s405/s406 contended rb128 ~1.04-1.12
  add / ~0.95-1.05 copy, and copy dominates the weighted mix
  (10240 copy rows vs 2048 resid rows per layer).
- H3 (noise floor): curAA/cur paired median [VM t1] within
  0.99-1.01 with per-round range mostly inside +-3%; if the A/A
  range is wider, component ratios inside that range are
  inconclusive, not wins. Why: interleaved rotation on one pinned
  core; siblings may still contend (loadavg recorded per run).
- H4 (share / pp128 translation): cur composite (hot) x28 layers
  is 50-90 ms per pp128, i.e. ~2.5-4.5% of the bench-fair6
  pp128 wall (128 tok at 65.75 tok/s = 1947 ms [VM t1], paired
  absolutes steal-affected, so share is modelled, labelled as
  such). At that share a pp128 >=1.01 gate needs component
  >=~1.3x; H2 predicts it fails on arithmetic even if rb128
  holds. Rotating-buffer (8 sets) composite cur time >=1.3x hot
  cur (eviction between calls in-engine), raising modelled share
  but not the blocked ratio by more than +-0.05.
- H5 (tb32): tb32 and rb128tb32 paired composite within +-0.03
  of rb128 [VM t1]; no t-blocking form reaches 1.15. Why: dst
  write pattern is already 8-wide contiguous per tile row; the
  cost is shuffle/load-port bound (profile2/s419 pattern), not
  dst-stream bound.

Gate: integration/bundling claim only if exact AND best blocked
paired composite >=1.10 AND modelled pp128 gain >=1.01 at the
measured share; otherwise honest null, DEAD-ENDS #16 stands.

Method: `transpose.c`, gcc -O3 -mavx2, taskset -c 3 [VM t1],
interleaved rounds with rotating variant order, per-round paired
ratio vs cur in the same round (median + range reported).
Per-shape: rows 1024/2048/3072 copy + 1024 add, T=128, 2000
reps/round, 15 rounds. Composite: one layer's 5 copies + 2
resid-adds per rep, 400 reps/round, 15 rounds, hot (1 buffer set)
and rot8 (8 rotating sets). Two full runs.

## Hypotheses checked

Two runs, taskset -c 3 [VM t1]; NOT quiet — loadavg 1.55 at run1
start, 3.22 between runs, 8.04 at run2 end (siblings). Paired
per-round medians are the claim; absolutes steal-affected
(composite cur hot 2154 vs 965 us/layer run1 vs run2). Log:
`run.txt`.

Composite (engine-weighted per layer) paired median vs cur:

| variant | hot run1 | hot run2 | rot8 run1 | rot8 run2 |
|---|---:|---:|---:|---:|
| curAA (A/A) | 0.991 | 0.952 | 1.011 | 0.896 |
| rb64 | 0.845 | 0.882 | 0.831 | 0.827 |
| rb128 | 0.958 | 0.994 | 0.930 | 0.890 |
| rb256 | 1.029 | 0.986 | 1.020 | 0.997 |
| rb512 | **1.041** | **1.094** | **1.066** | **1.022** |
| tb32 | 0.444 | 0.437 | 0.520 | 0.531 |
| rb128tb32 | 0.450 | 0.417 | 0.540 | 0.543 |

Per-shape paired medians (run1/run2): rb512 copy rows3072
1.061/1.082, rows2048 1.073/1.031, rows1024 1.005/1.000, resid-add
1024 1.009/1.017; rb256 copy 3072 1.063/1.113 but composite ~1.0;
rb128 copy 1024 0.902/0.960 (small rows hurt by blocking).

| # | Predicted | Measured [VM t1, contended] | Verdict |
|---|---|---|---|
| H1 | exact all | memcmp exact, all 8 variants, copy+add, both runs | held |
| H2 | best blocked composite 1.00-1.10, rb128 best, rb64 <=1.00 | best rb512 1.041/1.094 hot, 1.066/1.022 rot8; rb128 0.89-0.99 composite; rb64 0.83-0.88 | range + rb64 held; **rb128-best failed** — larger block (512) is the only consistent signal, still <1.10 gate |
| H3 | A/A median 0.99-1.01, range ~+-3% | medians 0.896-1.011, per-round ranges up to [0.66..1.65] | **failed** — steal swamps per-round; medians over 15 rounds + 2 runs are the usable signal, small ratios (<~1.03) inconclusive alone |
| H4 | cur x28 = 50-90 ms/pp128, share 2.5-4.5%; rot8 >=1.3x hot | hot 60.3/27.0 ms (3.1%/1.4% of 1947 ms modelled), rot8 59.3/62.9 ms (3.0%/3.2%); rot8/hot 0.98x run1, 2.33x run2 | share ~3% at rot8 held-ish; rot8/hot **inconclusive** (contention). pp128 gate arithmetic: rb512 at 1.094 & 3.2% share => modelled pp128 x1.0028; 1.01 needs share ~11.6% or component ~1.45x — gate fails by a wide margin regardless of quiet rerun |
| H5 | tb32 within +-0.03 of rb128, none >=1.15 | tb32 composite 0.42-0.54, resid-add 0.19-0.20 | **failed, worse than predicted** — t-blocking is catastrophic (dst columns stride by rows; add form re-reads evicted dst), definitively dead |

What it changes: honest null for standalone integration; gate
(exact + composite >=1.10 + modelled pp128 >=1.01) not met,
DEAD-ENDS #16 stands. Only reusable signal: if transpose code is
touched for another reason, rb512 (not rb128) loop order is
~1.02-1.09 component, modelled ~+0.2% pp128 — bundle-only, never
a row of its own. tb32 forms should not be retried. A truly quiet
rerun would narrow rb512's number but cannot flip the gate
(arithmetic above), so none is owed.
