# s407 — quiet lane16 prefill rerun, epilogue priced, exactness order pinned

Row: "Quiet lane16 prefill rerun with epilogue priced" (Rank4).
Prior evidence (contended, loadavg 2.7–3.9): s392–s394 in
`../README.md` + `docs/PREFILL-INTEGRATION.md` gate-1 update —
lane16 1.30/1.53× dot16 time, 5.89/5.86× vs foreign per-token
naive `epi1`, unpack ~3% of lane16 if per-prefill (0 with
load-time repack); lane f32 epilogue NOT bitwise vs scalar
epi1 (max_abs_diff 3.66e-4 at |out|~1e2). Still owed: quiet
rerun, pinned epilogue arithmetic order, engine-side g.
Nothing integrated; foreign-C trust is Jon's, not taken here.

Method: copy of `../bench_epi.c` trimmed to the live variants
(`epi1` denominator, `dot16` ceiling, `unpack`, `lane8`,
`lane16`; dead row-major epi8/epi16/full16 dropped to shorten
rounds), same shape/regime (2048×1024, T=128, stream 28
tensors, Q4_K-style scales), interleaved rounds, paired
same-round ratios, `taskset -c 3` [VM t1]. Plus a pinned-order
scalar reference (below) checked bitwise against lane8/lane16.

Pinned epilogue order (the s382 gate-2 pin, stated exactly):
per 256-col block blk ascending, integer S/M exact, then
`term = fmaf(-dmin, (float)M, d * (float)S)` (one rounding for
the product `d*(float)S`, FMA for the min term), then
`acc = fmaf(ad, term, acc)`, acc init +0. Lane kernel already
computes exactly this (`fnmadd`+`fmadd`); the old scalar epi1
used separate mul/sub/mul/add rounding, hence 3.66e-4. The
pinned reference is scalar epi1 with only that order changed.

Engine-side g bound (arithmetic, no engine run): Qwen3-0.6B
per-layer matmat elems = q 2048×1024 + k/v 1024×1024×2 +
o 1024×2048 + gate/up/down 3072×1024×3 = 15,728,640;
×28 layers = 440,401,920 elems/token (lm_head excluded,
last-token only at pp128). bench-fair6 baseline engine
pp 65.75 tok/s [VM t1] ⇒ 28.96 Gelem/s if matmat were 100%
of pp time. True engine matmat rate = 28.96/f (f = matmat
fraction of pp), so g = lane16_rate × f / 28.96 ≤
g_max = lane16_rate / 28.96. Caveats: lane bench is Q4_K-like
2048×1024 only (Q6_K tensors unpriced, scale ops ~double),
act Q8 quant excluded (shared), absolutes cross-window vs
bench-fair6 — so also report dot16-calibrated lane rate
(44.695 Gelem/s quiet dot-only s381 run4 ÷ measured
lane16/dot16 time ratio) and only claim g direction if raw
and calibrated agree.

## Hypotheses

Written before any s407 run (rule 12). All [VM t1],
`taskset -c 3`, stream regime, paired same-round medians.

- H1 (exactness order pinned): lane16 and lane8 bitwise
  identical to the pinned-order scalar reference
  (max_abs_diff = 0, full 2048×128 output), lane16 repeat
  run bitwise identical to itself, and lane16 vs old epi1
  max_abs_diff in 1e-4..5e-4 (reproducing s392–s394's
  3.66e-4) — the diff is rounding order only, S/M integer
  exact. Pass/fail.
- H2 (quiet gate): loadavg1 ≤ 1.8 at start and ≤ 2.0 at end,
  and derived lane16/dot16 paired range max/min ≤ 1.25.
  If violated, the run is labelled contended/inconclusive
  and retried (max 3 attempts); only a gate-passing run is
  quoted as quiet. Why: s381 run4 quiet was 1.46→1.36 with
  tight ranges; s392–s394 at 2.7–3.9 gave 1.30 vs 1.53 spread.
- H3 (epilogue price, quiet): lane16/dot16 paired time ratio
  median 1.20–1.60× (contended 1.30/1.53), i.e. lane epilogue
  retains 62–83% of dot-loop rate; lane16 vs epi1 paired
  ≥ 4.5× (contended 5.86–5.89; quiet epi1 also speeds up, so
  some shrink allowed). Why: vector scales/no hsum is real
  but bounded work per 16-row group.
- H4 (unpack price, quiet): unpack/lane16 paired time ratio
  ≤ 6% (contended ~2.8–3.7% by medians) — per-prefill unpack
  is small, load-time repack makes it 0. Why: 3 MiB traffic
  vs 268M dot elems per tensor.
- H5 (engine-side g): lane16 absolute 26–38 Gelem/s quiet
  (s381 dot-only 44.695 ÷ H3 ratio), hence g_max =
  lane16/28.96 in 0.90–1.31 and g at f=0.8 in 0.72–1.05 —
  i.e. lane16 does NOT clear the s394 crossing condition
  (g ≳ 2.5 at f=0.8 to reach ggml pp), and pp gain
  1/((1−f)+f/g) at f=0.8 is ≤ ~1.04×. Why: 5.9× was vs
  naive foreign epi1 (2.6–4.4 Gelem/s); current engine
  portable prefill already implies ≥28.96 Gelem/s matmat,
  an order above epi1. If H5 holds, integration case
  collapses on speed alone, independent of foreign-C trust.

## Results [VM t1] (run1/run2 rounds=5, run3 rounds=7, taskset -c 3)

Exactness (all 3 runs): lane8/lane16 bitwise vs pinned-order
scalar reference (max_abs_diff=0, full output), lane16 repeat
bitwise, pinned vs old epi1 max_abs_diff 3.66e-4 (exactly the
s392–s394 lane diff — rounding order only, now pinned),
unpack memcmp OK, f64 oracle 1.02e-4. ALL EXACT.

Timing was quota/sibling-crushed all 3 attempts despite low
starting loadavg (before 1.76/0.91/0.48; after 1.08/0.39/9.56
— run3 siblings burst mid-run; per-CPU ~45% busy on all 4
vCPUs under the shared ~1.5-CPU quota). Absolutes unquotable
(dot16 9.40/6.37/6.26 Gelem/s vs 44.695 quiet s381; lane16
6.44/5.83/6.28). Paired medians run1/run2/run3: lane16/dot16
time 1.222 [0.763..1.760] / 1.092 [0.792..1.768] / 1.069
[0.653..1.447]; lane16 vs epi1 4.05/4.62/3.70×; unpack/lane16
time 0.007/0.014/0.009; lane16/lane8 time 1.219/1.176/1.186
(lane16 slower than lane8 in all 3, reversing s392–s394's
slight lane16 edge — contention or B16 register pressure,
unresolved). No run passes the H2 quiet gate (range max/min
2.31/2.23/2.22 ≫ 1.25), so no quiet magnitude is quoted.

Engine-side g (calibrated bound, raw absolutes invalid):
lane16 rate = 44.695 ÷ lane16/dot16 ratio. Across s407
medians 1.069–1.222 and s392–s394 1.304/1.529: calibrated
lane16 29.2–41.8 Gelem/s, g_max = lane/28.96 = 1.01–1.44,
g at f=0.8 = 0.81–1.16, pp gain at f=0.8 = 0.84–1.12×.
Crossing ggml needs pp ×1.828 (120.17/65.75 bench-fair6);
even at f=1, g_max ≤ 1.44 < 1.828, and reaching it would
need lane16/dot16 ≤ 0.85, seen in no run (5 medians
1.07–1.53). Caveats stand: Q6_K unpriced, act quant
excluded, calibration assumes s381 dot16 window transfers.

## Hypotheses checked

| # | Predicted [VM t1] | Measured [VM t1] | Verdict |
|---|---|---|---|
| H1 | lane8/16 bitwise vs pinned, repeat bitwise, vs epi1 1e-4..5e-4 | bitwise OK max_abs_diff=0 all 3 runs; repeat OK; 3.66e-4 | **held** — epilogue order pinned (fmaf term/acc per blk ascending); gate-2 exactness form exists |
| H2 | quiet: loadavg1 ≤1.8→≤2.0 and lane16/dot16 range max/min ≤1.25 | loadavg ok at starts, run3 ended 9.56; range ratios 2.31/2.23/2.22 | **failed** all 3 attempts — shared-quota/sibling bursts; quiet rerun still owed, absolutes unquotable |
| H3 | lane16/dot16 1.20–1.60, lane16 vs epi1 ≥4.5× | 1.222/1.092/1.069; 4.05/4.62/3.70× | **inconclusive** (contended; medians below range, ranges straddle it) — not quoted as quiet pricing |
| H4 | unpack/lane16 ≤6% | 0.7%/1.4%/0.9% paired medians | held even contended — unpack is noise; repack-at-load → 0 |
| H5 | lane16 26–38 Gelem/s raw, g_max 0.90–1.31, no ggml crossing | raw 5.83–6.44 (quota, invalid); calibrated 29.2–41.8, g_max 1.01–1.44, g@f=0.8 0.81–1.16 | raw range **failed** (quota); conclusion held via calibration — g ≪ 2.5 needed, pp gain ≤1.12× at f=0.8, crossing impossible at f=1 under bound |

What it changes: exactness order is pinned and proven
bitwise (H1) and unpack is priced negligible (H4), but the
quiet lane16 magnitude remains unmeasured (H2/H3) — row
parked, not done, requeue for a genuinely quiet window.
Independently, the engine-side g bound (H5) says lane16
prefill cannot cross ggml pp and likely gains ≤~1.1× pp at
f=0.8 even if quiet numbers land at the favourable end, so
the integration case is weak on speed alone; foreign-C
trust (Jon's) should not be spent on this kernel for
prefill unless a quiet run contradicts the bound
(lane16/dot16 ≤0.85) or Q6_K/engine-shape effects favour
it. Nothing integrated.
