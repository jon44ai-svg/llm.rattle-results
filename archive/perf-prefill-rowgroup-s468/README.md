# perf-prefill-rowgroup-s468 — prefill row-group scheduling probe (s468)

Shipped `engine-v19-kvauto` orig-drop prefill loop nest in both
kernels (`matmat_n4_q4` tile=4 rows, `matmat_n8_q6` tile=8 rows) is

```
for tile r:  for col-block b:  for token-chunk c:  dot + epilogue RMW out[r..]
```

so the whole ActsT activation slab (`cols*t_count` B of qs: 64 KiB
at cols=1024, 192 KiB at cols=3072, t_count=64) is re-streamed from
L2 for every 4/8-row tile, while each tile's out slice (1-2 KiB)
stays hot across b. This probe re-schedules by row-group G:

```
for group g of G rows:  for col-block b:  for tile r in group:  ...
```

The per-b activation slice is only 256*64 = 16 KiB qs (+bsums/d),
reused across G/4 (Q4) or G/8 (Q6) tiles while L1-hot; the costs
are (a) out group slice `G*64*4` B (8 KiB at G=32, 16 KiB G=64,
32 KiB G=128) read-modify-written once per b instead of once per
tile, and (b) weight blocks for fixed b are strided by
`blocks*144` B (Q4) instead of streamed sequentially.
Exactness argument: every out element still receives its b
contributions in ascending b order with identical integer sums and
f32 epilogue association; only the interleaving across rows
changes, so output must be bit-identical for any G.

Disjoint from neighbours: s459 swept tile width (4/8/16 rows per
tile, nest unchanged — n4 optimum, wider loses); s463 swept chunk
T; s139 `perf-cacheblock` was a synthetic C/VNNI microbench
(unpack/scales/epilogue excluded, token-major acts, Rb tile loop),
flat +-1% for Rb<=256 [VM t1] — it never ran the shipped nest,
ActsT layout, unpack, or epilogue RMW in-engine. Threading row
partition (engine-threaded2 / THREADPOOL-DESIGN) is a different
axis (which core), not single-thread schedule order. Repack-mode
kernels (`matmat_rep_q4/q6`, already 64/32-row-group outer) are
out of scope: orig-drop is the shipped headline mode.

Arms (all from shipped source via `transform_rowgroup.py`,
anchor-asserted head/tail loop-nest rewrite in both kernels, no
arithmetic change): `ship` (verbatim), `g32`, `g64`, `g128`,
`gall` (G=10^6, i.e. pure block-major: b outer, all tiles inner).
Method: build unproved -O3; exactness pp128/gen128
`--prefill orig-drop --chunk 64` gen_sha = shipped pin
`6f9867799d6f` for every arm; bench pp128/gen32 same flags,
`taskset -c 3` [VM t1], 5 rotation-interleaved rounds, paired
ratio per round vs `ship` in the same round, median + range.
Absolutes labelled [VM t1], contention-sensitive; paired medians
are the claim. Nothing integrated/promoted; shipped untouched.

## Hypotheses

Written before any s468 build/run (Jon rule 12). Never edit this
section after results exist.

- H1 exactness [VM t1]: gen_sha `6f9867799d6f` for ship/g32/g64/
  g128/gall at pp128/gen128, and one identical gen32 sha across
  all bench runs. Why: b-order per out element and all arithmetic
  unchanged (see exactness argument above).
- H2 grouped speed [VM t1]: paired pp128 prefill_tok_s vs ship
  median g32 0.99-1.04x, g64 1.00-1.06x, g128 1.00-1.06x, with
  the best arm g64 or g128. Why: 16 KiB act slice goes L1-hot
  across 8-32 tiles instead of a 64-192 KiB L2 re-stream per tile,
  but dot MACs dominate and s139's synthetic loop-order sweep was
  flat, so the win is bounded to a few percent; G>=64 is needed
  for enough tile reuse to cover strided weight access.
- H3 block-major loses [VM t1]: gall paired pp128 median
  0.92-1.00x vs ship, and gall < best grouped arm. Why: out
  matrix (256-768 KiB) is RMW-swept once per b and weight stride
  span is maximal, evicting the act slice the schedule exists to
  keep hot (cf. s139 large-tile/token-outer losses 0.58-0.96x).
- H4 decode invariance [VM t1]: paired decode_tok_s median vs
  ship within 0.97-1.03x for every arm (A/A control). Why: decode
  path untouched; a larger deviation indicts the bench window and
  downgrades H2/H3 to inconclusive.
- H5 decision gate [VM t1]: integrate a row-group candidate only
  if exact (H1) AND paired pp128 median >= 1.03x vs ship with
  paired range mostly > 1.00. Prediction: no arm clears it (best
  grouped arm lands 1.00-1.03x), so shipped nest stays and
  single-thread row-group scheduling closes as a lever; next
  prefill lever remains repack layout / asm-fn dot / fusion.
- H6 load [VM t1]: if loadavg 1m >= 2.0 during rounds, absolutes
  are steal-affected and only paired ratios are quoted (wave15
  agents run in parallel on this VM).

## Hypotheses checked

Run 03:34-03:56 IST 2026-12-28 [VM t1], 30/30 rc=0 (5 exact
gen128 + 25 bench gen32). Builds 17-26 s each, one known
`attn_head_prefill_simd_f16` simplify note per binary, sizes
ship 870,016 B vs grouped 874,032-874,112 B. Wave15 siblings
saturated the 4-vCPU VM throughout: loadavg 1m 8.68 at bench
start, 1.58-13.49 across runs, 5.69 at end. Absolutes are ~8x
steal-depressed (ship pp median 7.78 vs 65.75 tok/s quiet-era
bench-fair6 [VM t1]) and unquotable; paired ranges span
0.68-2.93x, so **all speed hypotheses are inconclusive** — the
decode A/A control itself failed its band, which by H4's own
terms downgrades H2/H3. Exactness is not affected by contention
and is decisive. Medians [VM t1 contended] pp/tg tok/s: ship
7.78/3.77, g32 8.75/3.50, g64 5.99/4.18, g128 8.21/3.92, gall
8.15/4.08. Paired pp medians vs ship: g32 1.023 [0.756-2.698],
g64 0.986 [0.684-1.707], g128 1.032 [0.891-2.932], gall 1.180
[0.897-2.322] (round 1 ship collapsed to 3.51 tok/s at load
13.49, inflating every round-1 ratio).

| # | predicted | measured [VM t1 contended] | verdict | changes |
|---|---|---|---|---|
| H1 | gen_sha `6f9867799d6f` all arms; one gen32 sha | all 5 arms `6f9867799d6f` pp128/gen128; gen32 `ff4a1374eb22` all 25 runs | held | row-group scheduling is bit-exact at G=32/64/128/all in both Q4 n4 and Q6 n8 kernels; any future schedule change needs no numerics gate beyond gen_sha |
| H2 | g32 0.99-1.04, g64/g128 1.00-1.06, best g64/g128 | paired medians 1.023/0.986/1.032, ranges 0.68-2.93 | inconclusive | medians nominally in/near band but spread swamps a <=6% effect; no ordering claim |
| H3 | gall 0.92-1.00, below best grouped | gall paired median 1.180 [0.897-2.322], nominally best | inconclusive | nominal result contradicts prediction but decode control for gall is 1.154 [0.806-1.698] on untouched code, so the window, not the schedule, explains it; block-major neither cleared nor condemned |
| H4 | decode paired medians 0.97-1.03 all arms | g32 1.106, g64 0.987, g128 1.095, gall 1.154; ranges 0.57-2.60 | failed | bench window indicts itself; H2/H3/H5 speed readings void |
| H5 | no arm >=1.03 with range mostly >1; keep shipped nest | g128 median 1.032 but range 0.891-2.932; gall 1.180 range 0.897-2.322 | inconclusive (gate not cleared) | do not integrate; shipped nest stays by default, lever NOT closed — prediction untested at usable precision |
| H6 | load >=2.0 => paired only | loadavg 1m 8.68 start, up to 13.49 in rounds | held | absolutes steal-affected; even paired ratios unusable at this saturation |

Post-hoc sensitivity (not a gate): rounds 2-5 only (dropping the
round-1 ship collapse) paired pp medians g32 0.898, g64 0.849,
g128 1.000, gall 1.107, with decode controls 1.071/0.901/1.050/
1.321 — still noise-dominated, no conclusion drawn.

Verdict: exactness proven for the whole row-group family
(G=32/64/128/block-major, both kernels, gen_sha pin); speed
unmeasured. Nothing integrated or promoted; shipped
`engine-v19-kvauto` untouched. Owed quiet follow-up before any
decision: same 5 arms pp128/gen32 interleaved [VM t1] at
loadavg <1.5 (binaries rebuild via `build.sh`, ~2 min), where a
1.03x gate is resolvable; until then row-group scheduling stays
an open, exactness-cleared lever, neither adopted nor closed.
Evidence: `results.json`, `run1.txt`, `build.log` in this dir;
variant diff vs shipped `engine.rt` is loop-nest head/tail only
in `matmat_n4_q4`/`matmat_n8_q6` (`transform_rowgroup.py`,
anchor-asserted).
