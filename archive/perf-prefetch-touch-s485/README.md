# perf-prefetch-touch-s485 — prefetch "touch" (early-load) decode sweep, exact (s485, 2026-12-28)

Foreign-C micro spike + audit only; shipped `engine-v19-kvauto`
and candidate `engine-v19-kvauto-decode2` untouched, nothing
integrated, no promotion (Jon's call). Disjoint dir on
`quill/s485`; no .kanban/STATUS edits from this worker.
No downloads, no VNNI, no Qwen 3.5/3.8/4. All numbers
[VM t1], `taskset -c 3`, CPU-time
(`CLOCK_THREAD_CPUTIME_ID`, excludes steal/descheduling
under wave19 sibling load); paired same-round ratio vs
`none` is the claim, absolutes labelled steal-affected.

## Why touch, and what s130 left open

s130 (`perf-prefetch/`) swept hardware `prefetcht0`/`prefetchnta`
distance over the repacked Q4 r64-nib / Q6 r32-i8 decode
streams and found no winning distance [VM t1] (small d ~1.00x,
d8+/NTA a few-% loss; Q4 stream cell unmeasurable under
contention). It also established the Rattle constraint that
motivates this row: pinned Open Rattle exposes **no prefetch
intrinsic** (`hint.rt`: only `black_box`/`spin_loop`), and
baseline codegen emits nothing for `Intrinsic::Prefetch`.
The only prefetch-shaped thing expressible in Rattle today is
an **early load ("touch")** — load a byte/word ahead of use
and sink it (the form `perf-prefill2` used). Touch differs
from `prefetcht0` in ways that could matter either way:
it is a real load (occupies a load port + a register, can
stall if the sink is not truly off the critical path, and
the compiler may hoist/sink/eliminate it), but it also
forces the line into L1 with demand-load priority rather
than prefetch priority. s130 never priced touch, never
included the meta (scales/mins/d) streams or epilogue, and
its Q4 stream cell was unmeasurable. This row prices touch
on the full decode op shape.

## Micro design (`touch.c`, written after hypotheses below)

AVX2 intrinsics mirroring shipped decode op shape (widen to
i16, `vpmullw`, i16 acc halves, i32/f32 epilogue; no
VNNI/zmm, `-march=x86-64-v3 -ffp-contract=off`). Layouts as
shipped SoA: Q4 r64-nib (u 8192 B + scales/mins 512 B each
+ d/dmin 256 B per (rg,b), 64 rows x 256 cols) and Q6
r32-i8 (c 8192 B + scales 512 B + d 128 B per (rg,b),
32 rows x 256 cols), acts = Q8K (qs[256], bsums[16], d).
Synthetic deterministic weights in valid ranges.

Touch placement = where Rattle could put it: once per
j-step (j = 32-col sub-block, 1024 B of u/c) at the top of
the j loop, loading from `u/c + d*64 B` ahead of the
current j chunk (d in cache lines), bounds-guarded to the
same (rg,b) chunk so no out-of-bounds or cross-tensor
touch; value sunk into a separate accumulator returned and
printed, never folded into `out` — so `out` must be
bit-identical across all variants by construction, and the
sink proves the loads were not eliminated (sink differs by
variant, disassembly checked for the touch loads).

Variants per type:
- `none` (baseline), `noneAA` (A/A control, identical code,
  separate allocation).
- `t1B-d{1,2,4,8,16,32}`: 1-byte touch at d lines ahead.
- `t8B-d8`, `t32B-d8`: 8-byte / 32-byte (one ymm) touch at
  d8 — width sweep at fixed distance.
- `t1B-d8+meta`: 1-byte touch of u/c at d8 **plus** 1-byte
  touch of each meta array (scales/mins/d/dmin or
  scales/d) one j-step ahead.
- `pf-d8`: `prefetcht0` at d8, control tying back to s130
  in this harness (full op shape, meta included).

Shapes: streaming primary — Q4 57344x1024 (34.9 MB
repacked, s483-comparable), Q6 32768x1024 (36.2 MB);
cache-resident secondary — Q4 2048x1024, Q6 1024x3072.
Interleaved rounds, rotating variant order, per-round
CPU-time, paired ratio vs `none` same round, median paired
ratio is the claim. Exactness: full-output memcmp of every
variant vs `none`, both types/shapes, plus scalar oracle
on checked groups. C-vs-Rattle caveat: prices touch under
an AVX2 kernel of the same op shape; Rattle codegen may
schedule/eliminate touches differently, so any adoption
needs an engine-side paired bench + disassembly check that
the touch load survives.

## Hypotheses (written before runs, rule 12)

Machine [VM t1], `taskset -c 3`, CPU-time, paired median
vs `none`.

- H1 (exactness): every variant bit-identical (memcmp) to
  `none`, both types and shapes; scalar oracle matches.
  Why: touch values never enter `out`; arithmetic and
  accumulation order unchanged.
- H2 (touch distance, streaming): best `t1B-d*` paired
  0.98-1.02 both types, no distance >1.02. Why: s130
  showed the hardware prefetcher already tracks the purely
  sequential repacked stream; a demand load ahead adds
  load-port pressure (~1 extra load per 16 stream loads at
  one touch per j-step... per 1024 B chunk) with nothing
  left to hide. If anything, large d (16/32) is slightly
  worse (L1 pollution / evicting lines not yet consumed).
- H3 (touch vs prefetch control): `pf-d8` paired
  0.97-1.01 streaming, within ~2% of `t1B-d8`. Why: s130
  d8 T0 was 0.92-0.95 L3 / 0.94-0.97 stream-Q6 in a
  scales-free kernel; with meta+epilogue diluting, the
  loss shrinks toward 1.00. A large touch-vs-pf gap
  (>3%) would indict load-port vs prefetch-port mechanics.
- H4 (width): `t32B-d8` <= `t1B-d8` paired (within 1% or
  worse), `t8B-d8` between. Why: one byte already pulls
  the whole 64 B line; wider touches only add register /
  port pressure. (In Rattle a wider touch may be the only
  form that survives codegen — priced here anyway.)
- H5 (meta touch): `t1B-d8+meta` paired within 0.99-1.01
  of `t1B-d8` streaming. Why: meta is 15.8% (Q4) / 7.2%
  (Q6) of bytes on already-sequential streams (s483: 3-5
  clean streams prefetch fine); touching them adds 3-4
  extra loads per j-step for no uncovered latency.
- H6 (A/A noise): `noneAA/none` paired median 0.99-1.01
  streaming. Why: CPU-time + same-round pairing cancels
  steal. If H6 fails, sub-2% claims are inconclusive.
- H7 (resident): all touch variants paired 0.98-1.01
  resident. Why: no DRAM latency to hide; only port
  pressure remains, so touch can only tie or lose small.
- Gate: recommend an engine-side touch bench only if some
  exact variant beats `none` by >1.02 paired streaming
  beyond the A/A spread, replicated across runs; 1.00-1.02
  = park (codegen-survival risk not worth noise), <1.00 =
  reject touch for decode and close the prefetch family
  (s130 pf + s485 touch) for sequential decode.

## Follow-up hypotheses (written before diagnostic runs)

Run1 (loadavg 1.4-4.9, exactness all ok, TOTAL_BAD=0):
Q6 stream t1B-d8/t8B-d8/t1B-d8+meta paired 0.65/0.55/0.62
while t1B-d16 1.097, t1B-d32 1.066, t32B-d8 1.079, pf-d8
1.039; Q4 stream noneAA 0.958, t1B-d4 0.905, rest
0.97-1.02. H2/H6 as written are already in trouble; a
genuine 35-45% loss from one byte load per 512 B (Q6 j
step) or a genuine 10% win at d16 both contradict s130's
pf null, so mechanism controls are required before any
claim: (a) sink-chain: `sink += byte` serialises touches
— next touch's add waits on this load; at Q6 j-step
~27 ns [VM t1] vs DRAM latency, a missing touch line can
stall the chain, and distance/width change scheduling;
(b) code placement: each mode is a separate function, loop
alignment differs, Q4 A/A 0.958 shows placement noise at
the few-% level streaming. Controls added: `noneB`
(duplicate none function, same allocation), `t1B-d16B`
(duplicate d16 function), `t1B-d8-rot8` (8 rotating sinks,
breaks the dependency chain 8x, same touch address).
- F1: if Q6 d16 win is real, t1B-d16 and t1B-d16B both
  paired >=1.04 Q6 stream in run2, and noneB/none within
  0.99-1.01. If placement, d16B differs from d16 by >3%
  or noneB is off by >2%.
- F2: if sink-chain causes the Q6 d8 collapse,
  t1B-d8-rot8 paired >=0.95 Q6 stream (vs 0.65 chained);
  if it also collapses (<0.80), the cause is the touch
  address/stream interaction itself, not the sink.
- F3: Q4 stream noneAA replicates 0.94-0.98 (allocation
  placement) while noneB (same allocation, duplicate
  code) is 0.99-1.01 — separating allocation vs code
  placement noise. Either way H6 fails as written and
  sub-4% Q4 stream claims are inconclusive.
- Gate unchanged, but a variant only counts if its
  duplicate control replicates it beyond both A/A spreads.

## Results [VM t1] (run1 = 12 variants, run2-3 = +controls)

Loadavg 1.0-6.1 (wave19 siblings); CPU-time, 25 paired
rounds/run, rotating order. Exactness: every variant
bit-identical (memcmp) to `none`, both types/shapes, all
runs (156 exact-ok lines, 0 mismatch); oracle maxrel
Q4 1.8e-05 / Q6 7.2e-07; TOTAL_BAD=0 all runs. No
zmm/VNNI in disassembly; touch load present (1 `movzbl`
in t1B kernels), sinks nonzero and distance-dependent.

Paired median vs `none`, streaming (run1/run2/run3):

| variant | Q4 57344x1024 | Q6 32768x1024 |
|---|---:|---:|
| t1B-d1 / d2 | 1.00/1.00/1.00, 1.02/1.01/1.00 | 1.01/1.03/1.01, 1.01/1.01/1.00 |
| t1B-d4 | 0.90/0.82/0.80 | 1.01/1.00/1.00 |
| t1B-d8 | 1.00/1.10/1.14 | 0.65/0.64/0.61 |
| t1B-d16 | 1.00/1.07/1.14 | 1.10/1.07/1.10 |
| t1B-d32 | 0.97/1.10/1.17 | 1.07/1.06/1.11 |
| t8B-d8 / t32B-d8 | 1.01/1.10/1.12, 1.02/1.11/1.13 | 0.55/0.63/0.60, 1.08/1.07/1.08 |
| t1B-d8+meta | 0.98/1.06/1.07 | 0.62/0.64/0.61 |
| pf-d8 | 1.01/1.09/1.13 | 1.04/1.08/1.10 |
| noneAA (alloc) | 0.96/1.08/0.95 | 0.99/1.09/1.03 |
| noneB (dup code) | -/0.98/1.02 | -/1.00/0.99 |
| t1B-d16B (dup) | -/1.09/1.14 | -/1.08/1.10 |
| t1B-d8-rot8 | -/1.09/1.10 | -/0.65/0.70 |

Resident paired: mostly 0.97-1.03 both types all runs
(Q6 t1B-d8-rot8 0.91 outlier; Q6 d8-family 0.93-0.99).
Absolutes (steal-affected): streaming `none` 14.1-15.1
GB/s Q4, 17.3-18.9 GB/s Q6 [VM t1]; d16/pf variants
reach ~16.0 / ~19-20 GB/s [VM t1] in run2-3.

Reading: there is a **collapse distance** and a **win
distance**, type-dependent. Q4: d4 (+256 B) collapses
0.80-0.90, d8+ (+512 B) wins up to 1.10-1.17. Q6: d8
(+512 B, exactly next 512 B j-chunk) collapses 0.61-0.65
for 1B/8B/meta/rot8 touches but not t32B (1.07-1.08) or
pf; d16+ (+1024 B) wins 1.06-1.11. Small d (1-2) is
~1.00 everywhere. `pf-d8` wins like touch (1.04-1.13),
contradicting s130's pf null — difference: s130 was
segment-interleaved (variant segments may train the
prefetcher for d0 segments), scales/epilogue-free, under
severe contention; here full op shape, whole-tensor
paired rounds, moderate contention. Plausible mechanism:
under sibling DRAM contention the hardware prefetcher's
effective distance shrinks; a software touch/pf with
>=512-1024 B lead restores it, while a touch landing
exactly on a stride-aliasing offset (next-chunk start)
poisons prefetcher training / L1 sets. Run1 Q4 (none
already 15.1 GB/s, touch ~1.00) vs run2-3 Q4 (none
14.1-14.6, touch 1.07-1.17) shows the win is
contention/placement-state dependent, not a fixed
kernel property. Allocation placement alone swings
noneAA 0.95-1.09 streaming — but touch-vs-none is
same-allocation paired and d16B duplicate-code replicates
d16 within 1-2%, noneB ~1.00, so the within-harness win
is not a code/allocation artifact.

## Hypotheses checked

- H1 exactness: **held**. All variants memcmp-identical,
  oracle within 1.8e-05, TOTAL_BAD=0 x3 runs.
- H2 touch distance 0.98-1.02, none >1.02: **failed**.
  d16/d32 paired 1.06-1.17 streaming [VM t1] in run2-3
  (Q6 also run1); collapse distances 0.61-0.90. The
  hardware prefetcher does not fully track the stream
  under this contention/op-shape.
- H3 pf-d8 0.97-1.01, near touch: **failed on level,
  held on parity**. pf-d8 1.04-1.13, within ~1% of best
  touch — touch and pf are interchangeable here; s130
  null does not transfer to this harness/state.
- H4 width t32B <= t1B at d8: **failed Q6, held Q4**.
  Q6 t32B-d8 1.07-1.08 vs t1B-d8 0.61-0.65 (width
  escapes the collapse); Q4 widths within 1% at d8.
- H5 meta touch ~ plain: **failed**. +meta is 2-7%
  below plain t1B-d8 Q4 and inherits the Q6 collapse;
  extra meta loads buy nothing. Do not touch meta.
- H6 A/A 0.99-1.01: **failed** for allocation A/A
  (0.95-1.09 streaming); duplicate-code noneB held
  (0.98-1.02). Allocation placement is a first-order
  noise term streaming; same-allocation pairing +
  duplicate controls are mandatory (as done here).
- H7 resident 0.98-1.01: **mostly held** (0.97-1.03
  typical; Q6 rot8 0.91, d8-family down to 0.93).
  No resident win; touch is a streaming-only lever.
- F1 d16 duplicate replicates, noneB ~1.00: **held**
  both types run2-3. Win is not code placement.
- F2 sink-chain causes Q6 d8 collapse: **rejected**.
  rot8 collapses too (0.65/0.70); cause is touch
  address/stride interaction, not the sink dependency.
- F3 allocation vs code placement: **partially held**.
  noneB ~1.00 as predicted; noneAA did not replicate
  its run1 value (0.96 -> 1.08 -> 0.95 Q4), i.e.
  allocation placement is run-random, not a fixed
  slow/fast allocation.

## Recommendation

Gate met within-harness: **t1B-d16** (both types; Q4
d8/d32 and Q6 d32 equivalent) beats `none` by >1.02
paired streaming, replicated x2-3 runs and by duplicate
control, exact. This earns an **engine-side paired bench**
(not adoption): touch once per j-step at +1024 B (d16)
in Q4/Q6 decode, sink via black_box-equivalent, with
(1) disassembly proof the touch load survives Rattle
codegen and is scheduled at j-step top, (2) gen_sha
bit-identical, (3) paired [VM t1] tg vs shipped, and
(4) a quiet-machine replication, since run1-Q4/s130 show
the win may vanish without contention. Avoid d4 (Q4)
and d8 (Q6) collapse distances entirely; do not touch
meta; pf-d8 is equally good in C but unexpressible in
Rattle today, so touch is the only shippable form.
