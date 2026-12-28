# bench-s446-t124-scaling — t1/t2/t4 scaling, quota-bound VM (s446)

Original row: unquota'd t4/t8 fair bench vs ggml. This VM cannot
answer that: 4 vCPUs visible (AMD EPYC 9D64 host) but ~1.5-CPU
shared quota with other agents running, so t4 here is oversubscribed
and t8 would be pure contention theatre. Fallback actually run:
paired t1/t2/t4 scaling for both contenders in the same session,
every number labelled [VM tN] with the quota caveat. Nothing here
is an unquota'd verdict; that still needs Jon's 3450U (4C/8T) or a
quiet/unquota'd host. No shipped engine touched, no promotion.

Arms, all Qwen3-0.6B Q4_K_M (`ac2d9771…d524a`), pp128 + gen128,
5 rounds, arm order rotated by round (position/phase balance),
nested pinning t1=`taskset -c 3`, t2=`-c 2-3`, t4=`-c 0-3`:
- E = `engine-v19-kvauto-threaded` (s447 candidate, default
  `--threads 1`; only threaded engine — shipped `engine-v19-kvauto`
  is serial), built from committed `engine.rt`
  (sha256 `e5e508ee…`) unproved -O3 pinned compiler, binary+log in
  /tmp/s446 + this dir, `--prefill orig-drop --chunk 64`
  (fair6 fastest-prefill config), `--load-threads 1`,
  `--threads {1,2,4}`, pool defaults `--spin 1000
  --min-bytes 1500000` (s447 defaults, untuned here).
- G = ggml llama-bench b13368 prebuilt, `-p 128 -n 128 -r 1
  -t {1,2,4} -ngl 0` (tg128 depth-0 vs engine decode ctx128–254,
  engine handicapped as in fair5/fair6).

Claims are paired per-round ratios only (scaling within contender,
E/G within thread count). Absolutes are load/steal-affected.

## Hypotheses

Written and committed before any s446 build or run (Jon rule 12):
- H1 identity [VM t1/t2/t4]: E gen_sha `6f9867799d6f` at every
  thread count, 128 gen ids, rc=0. Why: s447 H1 held at t1/t2/t4
  (row partitions, per-row order unchanged); orig-drop chunk64
  t1==t2 there too.
- H2 E prefill scaling [VM paired]: t2/t1 1.10–1.40, t4/t1
  1.10–1.60, t4/t2 0.90–1.25. Why: s447 repack pp t2/t1 paired
  median 1.243; orig-drop kinds 3/5 parallelize the same matmats,
  but ~1.5-CPU quota caps t4 far below 4x and may make it regress
  vs t2 (spin/park + oversubscription).
- H3 E decode scaling [VM paired]: t2/t1 0.90–1.25, t4/t1
  0.90–1.40 — wide on purpose. Why: s447 decode was inconclusive
  (bench paired median 0.988, sweep 1.244 at same defaults);
  min_bytes leaves small matvecs serial, dispatch/wait under quota
  ate the parallel set. A median inside this range with wide
  per-round spread = still inconclusive, not a scaling claim.
- H4 G scaling [VM paired]: pp t2/t1 1.20–1.70, t4/t1 1.30–2.20;
  tg t2/t1 1.00–1.40, t4/t1 1.00–1.60. Why: ggml threading is
  mature and pp is compute-bound, but the same ~1.5-CPU quota and
  shared bandwidth cap both; tg is bandwidth-bound so scales less.
- H5 E/G ratio [VM paired, per t]: pp t1 0.47–0.60, t2 0.40–0.60,
  t4 0.35–0.60; decode t1 0.68–0.84, t2/t4 0.60–0.90. Why: fair6
  t1 paired 0.5382 pp / 0.7734 decode; if G scales at least as well
  as E (H4 vs H2/H3), the ratio holds or worsens with threads —
  threading alone does not close the gap on this VM.
- H6 quota signature [VM]: neither contender's pp t4/t1 paired
  median exceeds 2.0. Why: ~1.5 effective CPUs cannot sustain >2x
  compute scaling; if it does, the quota belief (or phase pairing)
  is wrong and absolutes/ratios need re-examination.
- H7 absolutes [VM t1]: E pp 55–75 / decode 25–34 tok/s; G pp
  100–135 / tg 33–43 tok/s. Why: fair6 A 65.75/30.55, C
  120.17/39.50 [VM t1] under load 2.54→1.48; E here adds pool
  serial-branch overhead at t1 (s447 H6: expected <0.1%,
  unmeasured vs kvauto).

## Hypotheses checked

Run 2026-12-28 ~02:39–02:43 IST, loadavg 1m 0.63–1.11 before
runs (quiet window). Build: 893,496 B (same size as s447),
exactly one simplify note (`attn_head_prefill_simd_f16`),
binary sha256 `7657c30b…` (`build.log`). Medians [VM tN] pp/tg
tok/s: E t1 65.12/31.84, t2 84.65/39.49, t4 76.97/28.67;
G t1 124.02/39.00, t2 153.27/38.84, t4 117.06/23.41.
Paired medians below; per-round values in `summary.txt`.

| # | predicted | measured [VM paired] | verdict | changes |
|---|---|---|---|---|
| H1 | gen_sha 6f9867799d6f all t | single gen_sha, 128 ids, rc=0 all 30 runs | held | threaded exact at t4 too |
| H2 | E pp t2/t1 1.10–1.40, t4/t1 1.10–1.60, t4/t2 0.90–1.25 | 1.2965 / 1.1789 / 0.9079 | held | t2 is E prefill optimum here; t4 regresses vs t2 |
| H3 | E dec t2/t1 0.90–1.25, t4/t1 0.90–1.40 | 1.2902 (rounds 1.18–1.44) / 0.9279 | failed above (t2) | decode t2 scaling is real in a quiet window at orig-drop; s447 inconclusive was load/config, not pool design |
| H4 | G pp t2/t1 1.20–1.70, t4/t1 1.30–2.20; tg 1.00–1.40 / 1.00–1.60 | pp 1.2450 / 0.9415; tg 1.0095 / 0.6074 | t2 held, t4 failed below | ggml t4 collapses under quota, decode worst (tg t4/t2 0.6009) |
| H5 | E/G pp t1 .47–.60 t2 .40–.60 t4 .35–.60; dec t1 .68–.84 t2/t4 .60–.90 | pp .5216 / .5538 / .6084; dec .8026 / 1.0401 / 1.2051 | pp t1/t2 held, rest failed above | threading closes decode gap at t2 and reverses it at t4 on THIS VM — see caveat |
| H6 | neither pp t4/t1 > 2.0 | E 1.1789, G 0.9415 | held | quota signature confirmed; t4 oversubscribed for both |
| H7 | E t1 pp 55–75 dec 25–34; G t1 100–135 / 33–43 | E 65.12/31.84, G 124.02/39.00 | held | t1 absolutes consistent with fair6 in quiet window |

Caveat that governs H5: E/G decode >1 at t2/t4 is a quota-bound
result, not an unquota'd win. At t4 both contenders decode slower
than their own t1 (E 0.9279x, G 0.6074x paired) — the ratio
flatters E because ggml's 4-thread decode collapses harder under
~1.5-CPU quota. At t2 the parity is more meaningful (E dec scales
1.2902x, G 1.0095x; medians 39.49 vs 38.84 tok/s [VM t2]) but
still quota-shaped: 2 threads partially fit the quota, and ggml
decode is bandwidth-bound so it gains little even unquota'd.
Prefill gap persists at every t (E/G pp 0.52–0.61); best [VM]
configs are E t2 (84.65 pp) vs G t2 (153.27 pp). Pool stats
corroborate: E t2 decode dispatch ~3 us/call, wait ~20 us/call;
t4 dispatch 10–21, wait 119–162 us/call — oversubscription, not
sync design, is the t4 cost. Unquota'd t4/t8 verdict still owed
on 3450U-class hardware; on this VM `--threads 2` is the ceiling
worth using, t4 never. No promotion (Jon's call); shipped engine
unchanged. Evidence: `results.json`, `summary.txt`, `run.log`,
`run_r*.txt`, `build.log` in this dir.
