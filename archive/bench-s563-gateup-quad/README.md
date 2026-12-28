# bench-s563-gateup-quad — gateup quad quiet rerun (s563)

Owed quiet follow-up from s465 (`bench-s465-gateup/`): loop-order
gate+up prefill fusion (`quad`: per row-quad, shipped
`matmat_n4_q4` on gate rows then up rows against the same ActsT,
extra `up_c` scratch 768 KiB at chunk64) was bit-identical but
speed-inconclusive in a saturated window (paired pp 0.9449,
range [0.58-2.24], decode control failed). s465 verdict: rerun
at loadavg 1m <1.5 [VM t1], judge quad/ship pp vs 0.99-1.03
with decode control as gate; if quad <=1.00 there, gate+up
prefill fusion is closed at both granularities (inner = n8 tile,
already closed by s459 0.9025 paired; not re-run here).

Shipped engine `engine-v19-kvauto` (default `--kv f32`),
Qwen3-0.6B Q4_K_M (H=1024 L=28 I=3072), pp128 + gen32,
`--prefill orig-drop --chunk 64`, [VM t1] `taskset -c 3`,
9 rounds AB/BA-alternating paired vs ship. Exactness arm
pp128/gen128 orig-drop + pp128/gen32 repack fallback per arm.
Transform reused verbatim from s465 (`../bench-s465-gateup/
transform.py quad`, anchor-asserted; s465 dir untouched).
Disjoint: only this dir + s563 kanban row. No promotion,
no downloads, no VNNI (Jon gates); integration is Jon's call.

Quiet protocol: before bench rounds, poll loadavg 1m every 20 s
for up to 8 min waiting for <1.5; if it never drops (wave35
siblings s560-s562/s564 share the VM), run anyway paired and
let H4/H6 decide conclusive vs inconclusive — do not stall the
overnight queue, and do not quote absolutes under contention.

## Hypotheses

Written before any s563 build/run (Jon rule 12), 2026-12-28
~05:46 IST, loadavg 1m 2.69 (wave35 siblings running):

- H1 exact [VM t1]: pp128/gen128 gen_sha `6f9867799d6f`
  (shipped pin) for ship and quad, and pp128/gen32 gen_sha
  `ff4a1374eb22` in every bench + repack-fallback run. Why:
  s465 already proved this transform bit-identical (3/3 gen128
  pin, 21/21 + 3/3 gen32); same source, same transform.
- H2 quad speed [VM t1]: paired pp quad/ship median 0.99-1.03
  IF the window is quiet (H6). Why: s465 H2 reasoning unchanged
  — no accumulator pressure added, ActsT (64 KiB at T=64) stays
  hot across gate/up quads instead of re-read after the 1.77 MB
  gate sweep, but ActsT may already be L2-resident, capping
  gain; 768 quad calls/layer/chunk overhead negligible.
  Decision line pre-registered: median >1.01 with H4 passing =
  candidate worth Jon's integration call; median <=1.00 with
  H4 passing = fusion closed; 1.00-1.01 = null, closed for
  practical purposes (scratch + complexity not worth <=1%).
- H3 RSS [VM t1]: quad peak HWM = ship + ~768 KiB (the `up_c`
  scratch at chunk64), within +-256 KiB of that delta. Why:
  s465 measured +728 KiB median under contention.
- H4 decode control [VM t1]: paired decode (gen32) quad/ship
  median within 0.97-1.03. Why: decode code untouched;
  outside this band the window indicts itself and H2 is
  inconclusive regardless of its median (s465/s495 precedent).
- H5 build [VM t1]: each binary builds unproved -O3 with
  exactly the one known `attn_head_prefill_simd_f16` simplify
  note, no new note. Why: quad adds no kernel code, only loop
  order around shipped n4 (s465 H5 held).
- H6 load [VM t1]: quiet = loadavg 1m <1.5 at bench start and
  median load_before 1m <2.0 across rounds. If not quiet,
  absolutes are steal-affected, only paired ratios quoted,
  and H2 verdict is at best directional unless H4 passes AND
  paired pp range width <0.10.

## Hypotheses checked

Run history (all 2026-12-28 IST [VM t1]): hypotheses committed
`ac27d6f` before build; builds ship 17 s / quad 16 s, sizes
870,016 / 874,200 B (identical to s465). Attempt 1
(`run1-oom.log`): exact 4/4 passed, quiet-wait 480 s never
reached load1m <1.5 (rose 4.8->10.36 as wave35 siblings
started), round-1 quad OOM-killed (rc=-9, load ~14, 6 GiB
cgroup, orig-drop RSS ~873 MB/arm). Attempt 2
(`run2-oom.log`): exact 4/4 passed again, quiet dip to 1.51
then thundering herd to load 13.85-16.00, ship OOM-killed
3/3 retries. Attempt 3 (`run3-gatewait.log`): per-run
load+memory gate never opened in 730 s+ (avail fell to
0.37 GB); killed by hand. Final run 06:34-06:41 IST
(`run.log`, exact skipped — already proven twice above):
per-run memory gate only (avail >=1.4 GB, jittered), 7 AB/BA
rounds, 14/14 rc=0, load_before 1m 5.94-7.59 — contended,
not quiet. Medians [VM t1 contended] pp/tg tok/s: ship
11.10/5.17, quad 10.03/5.43 (absolutes ~6x steal-depressed
vs ~65.75/30 quiet-era; paired only).

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 | gen128 `6f9867799d6f` both arms; gen32 `ff4a1374eb22` bench+repack | exactly that: exact 4/4 in each of attempts 1+2 (gen128 pin ship+quad, repack gen32 `ff4a1374eb22`), 14/14 final bench runs `ff4a1374eb22` | held | quad bit-identical on shipped kvauto, third confirmation (s465 + s563 x2) |
| H2 | quad/ship pp paired median 0.99-1.03 if quiet; >1.01 candidate, <=1.00 closed (H4 passing) | 0.8834, paired [0.7462-1.1933], 6/7 rounds <1, load 5.94-7.59 | inconclusive, direction = loss | H6 range-width gate (0.4471 >> 0.10) blocks the pre-registered closure claim; but two contended windows now point the same way (s465 0.9449, s563 0.8834) with no window showing a win — do not integrate; a truly quiet single-agent slot is the only way to close it formally, and it is deprioritized below levers with a demonstrated upside |
| H3 | quad HWM = ship + ~768 KiB +-256 | median delta +820 KiB (873,628 vs 872,808) | held | `up_c` scratch cost as designed |
| H4 | decode paired median 0.97-1.03 | 1.0023, paired [0.9513-1.1629] | held (median) | control median passes unlike s465/s495, which strengthens H2's direction; range still wide, so magnitude unquotable |
| H5 | one known simplify note per binary | exactly `attn_head_prefill_simd_f16` in ship/quad (`build.log`) | held | no simplify cliff; quad's direction is loop-order/cache behaviour, not codegen |
| H6 | quiet = load1m <1.5 start, median load_before <2.0; else paired only, H2 directional unless H4 + range width <0.10 | load_before 5.94-7.59, pp range width 0.4471 | held (as guard) | absolutes unquotable; H2 capped at directional exactly as pre-registered |

Exploratory only (not pre-registered, no claim): pp/decode
ratio-of-ratios paired median 0.8786 [0.6476-1.0711] — no
hidden win behind contention; if anything quad's prefill
loop order hurts under cache pressure (gate/up weight streams
alternating every 4 rows evict each other / ActsT), opposite
of the locality hope. That mechanism would also predict a
smaller-or-null effect quiet, not a win.

Verdict: do not integrate quad. Exactness settled; speed
directionally negative in two independent contended windows,
formally inconclusive per H6. Gate+up prefill fusion joins
s144 decode fusion as no-demonstrated-win; remaining FFN
lever is transpose/swiglu epilogue fusion (s466/s564
territory), not matmat pairing. Quiet rerun owed only if a
single-agent window exists — do not spend another wave slot
on it. Promotion/integration is Jon's call regardless.
Evidence: `results.json`, `summary.txt`, `run.log`,
`run1-oom.log`, `run2-oom.log`, `run3-gatewait.log`,
`build.log` in this dir; binaries in `/tmp/s563` (local only).
Harness lesson: in overnight waves, quiet-wait gates cause
thundering-herd OOMs; per-run memory gate (avail >=1.4 GB)
+ jitter + rc=-9 retry is the working pattern.
