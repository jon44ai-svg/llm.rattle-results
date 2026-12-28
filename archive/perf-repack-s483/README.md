# perf-repack-s483 — repack layout A/B exact: single-stream interleaved meta vs shipped SoA (s483, 2026-12-28)

Foreign-C micro spike + audit only; shipped
`engine-v19-kvauto` and candidate `engine-v19-kvauto-decode2`
untouched, nothing integrated, no promotion (Jon's call).
Disjoint dir on `quill/s483`. No downloads, no VNNI, no
Qwen 3.5/3.8/4. All numbers [VM t1], CPU-time
(`CLOCK_THREAD_CPUTIME_ID`, excludes steal/descheduling
under wave18 sibling load), `taskset -c 3`.

## Audit: shipped repack layout (read pre-run)

Decode repack (decode2 `engine.rt:1461+`, same layout in
shipped): Q4_K -> r64-nib, 152 B/block/row (u 128 + scales
8 + mins 8 + d 4 + dmin 4), Q6_K -> r32-i8, 276 B/block/row
(c 256 + scales 16 + d 4). Each field is its own `Vec`
allocation, indexed `[rg][b][...]`: a decode matvec streams
**5 separate arrays** for Q4 (u/scales/mins/d/dmin) and
**3** for Q6 (c/scales/d), each advancing at a different
rate (per (rg,b): Q4 u 8192 B vs scales/mins 512 B each vs
d/dmin 256 B each; Q6 c 8192 B vs scales 512 B vs d 128 B).
Per token the whole repacked store streams (~450 MB class),
so the meta arrays are 5 extra hardware-prefetch streams +
TLB footprints interleaved with the u/c stream, and meta
for a block lives far from its u/c bytes.

Candidate layout ("int", single-stream interleaved): one
allocation, per (rg,b) record
`[u 8192 | scales 512 | mins 512 | d 256 | dmin 256]`
= 9728 B (Q4) / `[c 8192 | scales 512 | d 128]` = 8832 B
(Q6). Identical bytes/block, identical values, identical
kernel arithmetic and accumulation/epilogue order — only
placement changes, so output must be bit-identical by
construction. Converter-only change in-engine (plus the
prefill/embed meta readers); no kernel math change.
Not previously A/B'd: perf-repack (2026-12-26) varied lane
count/nibble-vs-u8, perf-repack-q6n8 varied prefill tiling;
field placement was never isolated.

## Micro design (`repack.c`)

AVX2 intrinsics mirroring the shipped kernel op shape
(u8/i8 widen to i16, `vpmullw`, i16 acc halves, i32
epilogue, f32 out; no VNNI/zmm, `-march=x86-64-v3` so the
width story is AVX2-honest, not AVX-512). Synthetic
deterministic weights in valid ranges (nibbles 0..15,
scales/mins 0..63, Q6 c -32..31, scales i8, d/dmin small
f32), acts qs in [-127,127] with bsums. Variants per type:
`soa` (shipped placement), `soaAA` (A/A control, identical
code, separate allocation), `int` (interleaved record).
Exactness: full output memcmp soa vs soaAA vs int, plus a
scalar oracle over the first groups of each shape.
Shapes: streaming primary — Q4 57344x1024 (= 28x attn_q,
34.9 MB repacked), Q6 32768x1024 (36.2 MB, logits-head
class slice); cache-resident secondary — Q4 2048x1024,
Q6 1024x3072 (ffn_down). Both > / < the 16 MiB L3 resp.
Interleaved rounds with rotating variant order, per-round
CPU-time, paired ratio vs soa same round, median paired
ratio is the claim; absolutes labelled steal-affected.
C-vs-Rattle caveat: prices placement under an AVX2 kernel
of the same op shape; transfer to the Rattle build needs
an engine-side paired bench before any adoption.

## Hypotheses (written before runs, rule 12)

Machine [VM t1], `taskset -c 3`, CPU-time, paired median.

- H1 (exactness): int and soaAA outputs bit-identical
  (memcmp) to soa for both types and both shapes, and
  scalar oracle matches soa on checked groups. Why: same
  values, same op/accumulation order, placement only.
- H2 (Q4 streaming): int/soa paired 1.00-1.04. Why: one
  prefetch stream + one TLB footprint instead of five, and
  meta lines arrive with their u block; but meta is only
  15.8% of bytes and modern prefetchers track several
  streams, so the win is bounded small.
- H3 (Q6 streaming): int/soa paired 1.00-1.03, <= Q4's
  effect. Why: 3 streams instead of 5, meta 7.2% of bytes.
- H4 (A/A noise): soaAA/soa paired median within
  0.99-1.01 streaming. Why: CPU-time + same-round pairing
  cancels steal; residual is allocation placement/DRAM
  phase. If H4 fails, H2/H3 are inconclusive at that size.
- H5 (cache-resident): int/soa paired 0.99-1.01 both
  types. Why: resident shapes have no DRAM/TLB stream
  pressure; placement should not matter in L2/L3.
- Gate: adopt-for-engine-bench only if streaming paired
  median > 1.02 and beyond the A/A spread; 1.00-1.02 =
  park (converter+reader churn not worth noise), < 1.00 =
  reject single-stream placement.

## Smoke + follow-up hypotheses (written before follow-up runs)

A first smoke run (exactness all pass) showed naive `int`
at ~0.49-0.53x streaming paired — H2/H3 as written are
already failed; see Hypotheses checked. Mechanism guess:
per-j meta reads at record+8192 interleave in time with
the u/c stream, breaking hardware stream prefetch of the
8192 B u/c chunk (address order jumps +7 KiB and back
every 1 KiB), whereas SoA gives the prefetcher 3-5 clean
sequential streams. That confounds layout with access
schedule, so the follow-up is a 2x2 factorial adding a
"2pass" schedule (same layout, same arithmetic order:
raw per-j sums first over the whole u/c chunk, then meta
sequentially; S/M/T accumulation still j-ascending):
`soa2p` and `int2p`, exactness-gated the same way.

Follow-up hypotheses [VM t1], paired median, before runs:
- F1: int2p/soa2p streaming 1.00-1.03 both types. Why:
  both schedules are then clean sequential streams; int
  keeps one stream/TLB footprint vs 3-5.
- F2: soa2p/soa streaming 0.98-1.02. Why: schedule only
  reorders meta reads; SoA streams already prefetch.
- F3: int/soa streaming replicates 0.45-0.60 (smoke-
  informed). Why: prefetch-stream breakage is structural.
- F4: int2p/soa2p resident 0.99-1.01. Why: no DRAM
  stream pressure when resident.
- Gate unchanged: engine-bench only if the best exact
  layout/schedule beats shipped soa by >1.02 paired
  streaming beyond A/A spread.

## Placement-control hypotheses (before diagnostic runs)

Runs 1-2 (loadavg ~6): soa2p/soa streaming Q4 1.05/1.09,
Q6 1.10/1.13; int2p/soa2p Q4 0.55/0.54 but Q6 1.12/1.03;
A/A streaming up to 1.23 (Q6 run1) — allocation placement
under sibling DRAM contention may confound layout. Add
controls: `int2pB` (second interleaved allocation, same
bytes) and `soaAA2p` (2pass on the AA allocation).
- F5: if Q4 int2p slowness is structural, int2pB/soa2p
  also 0.50-0.65 streaming; if placement, int2pB differs
  from int2p by >20% paired.
- F6: soaAA2p/soa2p streaming within A/A spread
  (~0.95-1.10 under this load); a larger gap indicts
  placement for the soa2p/soa claim too.

## Results [VM t1] (run.txt = 5-variant, run2.txt = 7-variant controls)

Loadavg ~5.3-6.8 throughout (wave18 siblings); CPU-time,
41 paired rounds/run, rotating order. Exactness: every
variant bit-identical (memcmp) to soa, both types/shapes,
all runs; scalar oracle bad=0; TOTAL_BAD=0. No zmm/VNNI
in disassembly (`-march=x86-64-v3 -ffp-contract=off`).

Paired median ratios, streaming (range over 4 runs =
run.txt 1-2 + run2.txt 1-2; resident in logs):

| ratio | Q4 57344x1024 | Q6 32768x1024 |
|---|---:|---:|
| soaAA/soa (A/A) | 0.94-1.06 | 0.92-1.23 |
| int/soa (fused meta) | 0.50-0.55 | 0.41-0.49 |
| soa2p/soa (schedule only) | 1.03-1.13 | 1.08-1.13 |
| int2p/soa | 0.53-0.60 | 1.01-1.24 |
| int2p/soa2p (layout, same schedule) | 0.49-0.55 | 0.93-1.12 |
| int2pB/soa2p (2nd alloc) | 0.53-0.53 | 0.95-1.02 |
| soaAA2p/soa2p (placement ctl) | 1.00-1.00 | 0.94-1.00 |

Resident paired medians: int/soa Q4 0.94-0.95, Q6
0.79-0.84; soa2p/soa 1.01-1.04 both; int2p/soa2p Q4
0.93-0.96, Q6 0.97-1.01. Absolutes (steal-affected,
run2.txt run1): Q4 stream soa 25.4 / soa2p 26.9 /
int2p 14.5 Gelem/s; Q6 stream soa 15.7 / soa2p 17.4 /
int2p 19.3 Gelem/s (that run's soa was placement-slow,
A/A 1.23 — quote paired only).

## Hypotheses checked

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 exact | memcmp identical + oracle 0 | exact_all=1, oracle_bad=0, all runs | held | layout/schedule changes are exactness-safe |
| H2 Q4 int 1.00-1.04 | int/soa 0.50-0.55 stream | **failed, 2x slow** | reject interleaved Q4 |
| H3 Q6 int 1.00-1.03 | int/soa 0.41-0.49 stream | **failed, 2x slow** | reject interleaved fused-meta |
| H4 A/A 0.99-1.01 | 0.92-1.23 stream medians | failed under load | small (<~5%) streaming claims inconclusive here; only large effects quotable |
| H5 resident 0.99-1.01 | int/soa 0.79-0.95 resident | failed | interleaving hurts even resident (fused) |
| F1 int2p/soa2p 1.00-1.03 | Q4 0.49-0.55, Q6 0.93-1.12 | failed Q4, ~held Q6 | Q4 interleaved structural, mechanism not isolated (9728 B record / 1536 B meta vs Q6 8832/640; prefetch-stream breakage alone doesn't explain 2pass Q4) |
| F2 soa2p/soa 0.98-1.02 | Q4 1.03-1.13, Q6 1.08-1.13 stream; 1.01-1.04 resident | **failed upward** | 2pass schedule is the win: deferring meta reads/widening until after the u/c chunk beats shipped fused-meta order in this AVX2 mirror, 4/4 runs both types |
| F3 int/soa 0.45-0.60 | Q4 0.50-0.55, Q6 0.41-0.49 | held (Q6 below) | fused interleaved collapse replicates |
| F4 int2p/soa2p resident 0.99-1.01 | Q4 0.93-0.96, Q6 0.97-1.01 | failed Q4 | as F1 |
| F5 int2pB structural 0.50-0.65 | Q4 0.53/0.53 | held | not allocation placement |
| F6 soaAA2p/soa2p ~A/A | Q4 1.00/1.00, Q6 1.00/0.94 | held | soa2p win not placement |

Net: **layout verdict — keep shipped SoA placement;
single-stream interleaved meta is rejected** (exact but
~2x slower streaming fused, Q4 still ~2x under 2pass,
Q6 only ties soa2p). **Schedule finding — soa2p**
(raw per-j sums first, meta after, same SoA layout,
bit-exact) paired +3..13% Q4 / +8..13% Q6 streaming
in this C mirror, beyond typical A/A, placement-
controlled. Caveat: C fused-meta baseline may allocate
registers worse than Rattle decode2's slice-hoist
kernel, so transfer is unproven — next step is an
engine-side candidate (decode2 + 2pass meta deferral,
gen_sha gate + paired bench), Jon's call, no promotion
here. Gate applied: interleaved fails the >1.02 gate;
soa2p passes it in-micro and earns the engine bench.
