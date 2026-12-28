# bench-s465-gateup — prefill gate+up fused matmat probe (s465)

Shipped engine `engine-v19-kvauto` (default `--kv f32`), Qwen3-0.6B
Q4_K_M (H=1024 L=28 I=3072), pp128 + gen32, `--prefill orig-drop
--chunk 64`, [VM t1] `taskset -c 3`, 7 rounds rotation-interleaved.
Exactness arm pp128/gen128 per binary; repack-mode gen32 fallback
run per binary (no speed claim there).

Context: s144 fused gate+up *decode* matvec (bit-identical, no
measurable win; acts already shared, redundant traffic 0.03%) and
explicitly left "a fused prefill pair is a separate experiment".
Prefill today: `quantize_repack(hn_c)` once into ActsT, then
`matmat_any(wgate)` + transpose, `matmat_any(wup)` + transpose
(engine.rt ~7726). In orig-drop both are Q4_K `matmat_n4_q4`,
which already shares each act load+cast across 4 rows. Gate+up
are 2x1024x3072 = 6.29M of 15.73M matmat MAC/token/layer = 40%
of prefill matmat flops. Fusion cannot save quantization (shared),
weight bytes (both stream), or transposes (kept, to stay disjoint
from s466 swiglu fusion); the only levers are act/bsums locality
and act-load sharing, paid for with accumulator pressure.

Arms (`transform.py`, anchor-asserted, from shipped source):
- `ship`: unmodified shipped source.
- `quad`: loop-order fusion only. Per row-quad r, call the shipped
  `matmat_n4_q4` on gate rows r..r+4 then up rows r..r+4 (same
  ActsT), so the second quad re-reads ActsT (qs 64 KiB at T=64)
  after ~4.6 KiB of weight traffic instead of after the full
  1.77 MB gate sweep. Accumulator count unchanged (n4). Needs one
  extra row-major scratch `up_c` (chunk_t*ffn f32 = 768 KiB at
  chunk64) so both outputs exist before the two transposes.
- `inner`: accumulator fusion. Generated `matmat_gateup_pair`
  mirroring n4 with 8 named row accumulator sets (4 gate + 4 up),
  one shared act load+cast and bsums per k/j, per-row integer sums
  and f32 epilogue order identical to n4. Same `up_c` scratch.
- Both variants dispatch only when arena present (orig-drop) and
  gate/up are equal-shape Q4_K with rows%4==0; otherwise the exact
  shipped two `matmat_any` calls (repack mode untouched).

## Hypotheses

Written before any s465 build/run (Jon rule 12), 2026-12-28
~03:32 IST, loadavg 1m 1.14 (wave15 siblings running):

- H1 exact [VM t1]: pp128/gen128 gen_sha `6f9867799d6f` (shipped
  pin) for ship/quad/inner, and pp128/gen32 gen_sha
  `ff4a1374eb22` in every bench + repack-fallback run. Why: per-row
  integer S/M sums, b-ascending f32 epilogue association, and
  transpose/swiglu are unchanged; only loop order / which rows
  share an act load changes.
- H2 quad speed [VM t1]: paired pp quad/ship median 0.99-1.03.
  Why: no accumulator pressure added and act locality improves,
  but ActsT is only 64 KiB and may already stay L2-resident across
  the gate sweep, capping the gain; per-quad call overhead
  (768 quads/layer/chunk) is negligible vs per-quad work
  (4 rows x 1024 cols x T=64).
- H3 inner speed [VM t1]: paired pp inner/ship median 0.93-0.98,
  i.e. a loss. Why: inner is an n8 row tile across two tensors;
  s459 measured n8/n4 paired pp 0.9025 [VM t1] when applied to all
  Q4 matmats, and gate+up are ~40% of matmat flops, giving
  ~1/(0.6+0.4/0.9025) = 0.957 if kernel time tracks flops.
  Shared bsums/dv loads are second-order vs spill pressure.
- H4 decode control [VM t1]: paired decode (gen32) medians for
  quad/ship and inner/ship within 0.97-1.03. Why: decode code
  untouched; outside this band the window indicts itself.
- H5 build [VM t1]: each binary builds unproved -O3 with exactly
  the one known `attn_head_prefill_simd_f16` simplify note, no new
  note for the pair fn. Why: inner mirrors n4's vector epilogue;
  quad adds no kernel code. (A new simplify note on inner would
  itself explain a larger H3 loss.)
- H6 load [VM t1]: if loadavg 1m >= 2.0 during rounds, absolutes
  are steal-affected and only paired same-round ratios are quoted.

## Hypotheses checked

Run 03:33-03:53 IST 2026-12-28 [VM t1], 27/27 rc=0 (6 exact +
21 bench). Wave15 siblings saturated the VM far beyond s459/s463
windows: loadavg 1m 1.23-12.44 before bench runs, absolutes
~8x steal-depressed (ship pp median 8.16 vs ~65.75 quiet-era
[VM t1], decode 3.27 vs ~30). Paired ranges span 0.58-2.24, so
this window cannot resolve the predicted +-5% effects; speed
verdicts below are inconclusive, exactness/build are not.
Medians [VM t1 contended] pp/tg tok/s: ship 8.16/3.27,
quad 7.71/4.18, inner 6.82/3.20. Peak HWM median KiB:
ship 872,856, quad 873,584 (+728), inner 873,676 (+820) — the
768 KiB `up_c` scratch, as designed. Builds 20/25/22 s,
870,016 / 874,200 / 907,056 B.

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 | gen128 `6f9867799d6f` all arms; gen32 `ff4a1374eb22` bench+repack | exactly that: 3/3 gen128 pin, 21/21 bench + 3/3 repack fallback `ff4a1374eb22` | held | both fusions bit-identical incl. fallback dispatch; exactness gate reusable for a quiet rerun |
| H2 | quad/ship pp paired median 0.99-1.03 | 0.9449, paired [0.5787-2.2449] | inconclusive | range swamps band and decode control failed (H4); quad neither wins nor loses on this evidence |
| H3 | inner/ship pp paired median 0.93-0.98 (loss) | 0.7595, paired [0.5829-1.8057], 5/7 rounds <1 | inconclusive, direction as predicted | consistent with s459 n8 loss but magnitude unquotable here; inner stays deprioritized, no quiet rerun owed for it alone |
| H4 | decode paired medians 0.97-1.03 | quad 1.1355 [0.628-2.8245], inner 1.1679 [0.7982-1.9574] | failed | window indicts itself exactly as pre-registered; no speed claim from this run |
| H5 | one known simplify note per binary | exactly `attn_head_prefill_simd_f16` in ship/quad/inner (`build.log`) | held | inner's loss direction is accumulator pressure (s459 class), not a simplify cliff |
| H6 | load >=2.0 => paired only | loadavg 1m up to 12.44; absolutes ~8x depressed | held | quote paired medians/ranges only, and even they are inconclusive per H4 |

Verdict: do not integrate either variant on this evidence.
Exactness is settled for both granularities; speed is not.
Owed quiet follow-up (only quad is worth it — inner is an n8
tile and s459 already closed that lever at 0.9025 paired):
rerun `bench.py 7` unchanged at loadavg 1m <1.5 [VM t1] and
judge quad/ship pp against the H2 band with H4 as gate; if
quad lands <=1.00 there, gate+up prefill fusion is closed at
both granularities (matching s144's decode null) and the
remaining FFN lever is transpose/swiglu epilogue fusion
(s466 territory), not matmat pairing. Evidence: `results.json`,
`summary.txt`, `run.log`, `build.log` in this dir; binaries in
`/tmp/s465` (local only).
