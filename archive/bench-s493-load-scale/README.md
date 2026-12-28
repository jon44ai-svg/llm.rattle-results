# bench-s493-load-scale — s493 thread load parallel scale bench [VM load tN]

Row s493: "Thread load parallel scale bench" (threading refill;
siblings s489 t2-decode / s490 t2-prefill / s491 false-sharing /
s492 min-bytes are the compute pool — this row is the *load*
path, disjoint dir, no engine edit, no promotion).

Question: how does shipped parallel load actually scale with
`--load-threads` 1/2/3/4/6/8, where is the optimum on this VM,
does oversubscription (t6/t8 > 4 vCPU) regress, and is the
auto cap `min(available_parallelism,4)` right? Prior data is
two-point only: s484 repack t4/t1 paired load_s 0.6996 (4 rounds,
contended), s218 pre-s229 fragment parload t2 0.692 / t4 0.596
vs serial under severe contention, perf-loadtime micro
pread+sim t2 x1.3-1.5 / t4 x2.7-3.2 (no engine, no zero-init,
no per-tensor spawn). No t3, no t6/t8, no RSS-by-t anywhere.

Code facts (shipped `engine-v19-kvauto/engine.rt`):
- `--load-threads` 0..8, 0 = auto `min(avail,4)`; only the
  `repack` prefill mode consults it (orig-drop load is serial,
  s484 H2) — so all arms are `--prefill repack --chunk 128`.
- s229 in-place fill: full repacked tensor preallocated
  (`vec![0; ..]`, serial zero-init inside `repack_s`), scoped
  threads fill disjoint row-group ranges, no fragment concat.
  t1 runs the exact v17 serial fill, no spawn.
- Spawn granularity is per tensor: 197 tensors (168 Q4 + 29 Q6),
  each spawning t-1 scoped threads (t capped at group count per
  tensor), each thread opens the GGUF and allocates one
  row-group buffer (<= ~108 KiB). t8 = up to ~1379 spawns/load.
- `load_s` = header+tokenizer+repack; `repack_s` is the tensor
  fill phase only, so load-repack ~= tokenizer build (~0.39 s
  in s484 raw) + header, expected thread-invariant.

## Method (planned)

Existing binary `/tmp/s458/engine_v19kvauto` (sha256
`6a36ba28...`, 870,416 B, same binary as s452/s484; shipped
source, not rebuilt — rebuild would add contention, not signal).
Model Qwen3-0.6B Q4_K_M `~/workspace/models/`
(sha256 `ac2d9771...d524a`), pp128 ids from
`engine-v19-kvauto/ids_pp128.txt`, gen16, default `--kv f32`,
NO taskset (load threads need cores; label [VM load tN], never
compare absolutes to [VM t1] benches). One warmup/auto run
(`--load-threads 0`, pagecache warm + auto gate, excluded from
paired stats), then 6 rounds x 6 arms, arm order rotated by
round (full position balance over 6 rounds):

- t1/t2/t3/t4/t6/t8 = `--load-threads {1,2,3,4,6,8}`

Per run: loadavg before/after, wall, weights line (load_s,
repack_s, load_threads, fallback), rss/HWM stages, gen_sha.
Headline = paired per-round load_s ratios vs t1 (and t4/t2,
t6/t4, t8/t4), median + round spread. Absolutes labelled
steal-affected if loadavg high (wave20 siblings running).

## Hypotheses

Written and committed before any s493 run [VM load tN]:

- H1 identity: all 36 runs + warmup rc=0, fallback=0, single
  gen_sha `a029403d25f2` (s484 gen16 value), printed
  load_threads == requested; warmup auto prints 4
  (min(avail=4,4)). Why: threads change scheduling only;
  in-place disjoint group fill is byte-identical by s229 design.
- H2 t2 pays: paired t2/t1 load_s median 0.62-0.88. Why: s484
  t4/t1 was 0.70 contended and s218 t2 0.69; ~1.5-CPU quota
  caps ideal 0.50, serial zero-init + tokenizer residual
  (~0.41 s of ~2.4-2.8 s) further floors the ratio (Amdahl:
  even infinite fill speedup caps load ratio at ~0.15-0.17).
- H3 diminishing to t4: paired t3/t1 0.55-0.85, t4/t1
  0.50-0.82, and t4/t2 0.78-1.02 (t4 at most ~22% better
  than t2, possibly no better). Why: quota ~1.5 CPU + serial
  phases; s446 compute pool already regressed t4 vs t2, load
  fill is more parallel (no barrier per matvec) so t4 should
  hold up better than compute did, but not scale linearly.
- H4 oversubscription does not pay: paired t6/t4 and t8/t4
  medians both >= 0.95 (predicted 0.95-1.20 and 0.95-1.30).
  Why: 4 vCPU / ~1.5 quota, per-tensor spawn count grows
  linearly in t, small tensors cap t at group count anyway.
  If either median < 0.90, spawn/quota reasoning is wrong and
  raising the auto cap deserves a quiet-host test.
- H5 optimum in {t2,t3,t4}: the arm with lowest median load_s
  is t2, t3 or t4 — not t1, t6 or t8. Why: H2-H4 combined.
  This is the auto-cap verdict: cap 4 is right iff t4 is
  within noise of optimum and t6/t8 do not beat it (H4).
- H6 phase decomposition: median repack_s/load_s > 0.70 in
  every arm, and paired residual (load_s-repack_s) t8/t1
  median 0.70-1.40 (thread-invariant header+tokenizer).
  Why: s484 rep t1 repack/load = 2.318/2.826 = 0.82, t4
  1.675/2.036 = 0.82; residual is tokenizer build + header,
  no threads involved. If residual grows with t, spawn/join
  or zero-init is leaking outside repack_s accounting.
- H7 RSS flat in t: median peak HWM t8 minus t1 within
  +/-40,000 KiB, all arms 460-530k KiB. Why: in-place fill
  (no fragments), per-thread buffer <= ~108 KiB + touched
  stack; s484 rep HWM ~495k KiB at gen16 both t1 and t4.
- H8 contention: loadavg 1m > 2.0 for at least half the runs
  (wave20 siblings s489-s492 + parent). If so absolutes are
  steal-affected and only paired ratios + RSS + identity are
  quoted as conclusions; a quiet rerun is owed before quoting
  absolute load_s or changing the auto cap.

## Hypotheses (CPU-work addendum, written after session 1, before addendum run)

Session 1 wall ratios were contention-dominated (see checked).
Addendum isolates total CPU work, which steal inflates far less
than wall: `run_cpu.py`, same binary/model, 1-token prompt,
gen1 (load dominates; prefill/decode ~nil), arms t1/t2/t3/t4/
t6/t8, 4 rounds, order rotated in reverse (breaks session-1
order aliasing), child user+sys from `getrusage(RUSAGE_CHILDREN)`
deltas, plus internal load_s/repack_s and gen_sha.

- C1 identity: all 24 runs rc=0, fallback=0, one gen_sha.
- C2 CPU work grows with t: paired (user+sys) t2/t1 median
  0.95-1.15, t4/t1 1.00-1.30, t8/t1 1.05-1.45. Why: same
  bytes repacked, plus per-tensor spawn/join (up to ~1379
  spawns at t8), parallel page faults on the zero-init store,
  allocator contention. If t8/t1 CPU ~1.0, oversubscription
  cost is pure scheduling/steal, not extra work.
- C3 sys share rises: median sys/(user+sys) at t8 > at t1.
  Why: spawn, mmap/fault, pread syscalls multiply with threads.
- C4 load_s direction replicates weakly: paired t3/t1 load_s
  median < 1.0, t6/t4 and t8/t4 medians >= 0.90. Why:
  session-1 t3 was the only arm < t1 in all 6 rounds; t6/t8
  beating t4 there is suspected contention aliasing, not a
  real oversubscription win.

## Hypotheses checked

Session 1 run 2026-12-28 ~04:11-04:17 IST, hypotheses commit
`2309a13`, binary sha256 `6a36ba28...`, model `ac2d9771...`.
**Contended throughout**: loadavg 1m 2.12 at start, >2.0 before
22/36 runs, up to 5.13; absolutes inflated ~1.5-2x vs s484 and
are NOT quotable — paired per-round medians + RSS + identity
only. Addendum ~04:19-04:21 IST, commit `93b35af`, loadavg
1m 3.8-5.9. Medians [VM load tN] session 1 load_s: t1 3.296,
t2 2.915, t3 **2.507**, t4 2.997, t6 2.582, t8 2.837.
Paired load_s vs t1: t2 0.9038, t3 **0.7560**, t4 0.9486,
t6 0.8196, t8 0.8941; t4/t2 1.1439, t6/t4 0.8554,
t8/t4 0.9431, t3/t2 0.8602. Full table in `summary.txt`.

| # | predicted | measured [VM load tN] | verdict | changes |
|---|---|---|---|---|
| H1 | one gen_sha a029403d25f2, fallback=0, auto=4 | single sha 37/37 incl warmup, auto printed 4, load_threads==requested all | held | exactness gate passes at t6/t8 too |
| H2 | t2/t1 0.62-0.88 | 0.9038, rounds 0.52-1.05; addendum 0.9095 | failed above, wide | t2 load gain under wave contention is ~10%, not s218/s484-era ~30%; spread crosses 1.0 so even sign is per-round unstable |
| H3 | t3/t1 0.55-0.85, t4/t1 0.50-0.82, t4/t2 0.78-1.02 | t3 0.7560 (all 6 rounds <0.95); t4 0.9486; t4/t2 1.1439 (5/6 rounds >1) | t3 held, t4 failed | **t4 anomaly**: t4 is worse than t2 and barely beats t1 under contention, contradicting s484 t4/t1 0.70 in its window |
| H4 | t6/t4, t8/t4 >= 0.95 | 0.8554 / 0.9431 | failed below | not an oversubscription win: t6/t1 0.8196 and t8/t1 0.8941 still lose to t3 0.7560; t6/t8 "beat t4" only because t4 is anomalously slow here |
| H5 | optimum median in {t2,t3,t4} | t3 lowest median (2.507 s), t6 second | held literally | auto cap 4 is NOT supported on this VM under contention — cap picks the worst of t2-t6; but see caveat before changing anything |
| H6 | repack share >0.70 all; residual t8/t1 0.70-1.40 | share 0.766-0.791; residual paired 0.9142 (rounds 0.65-1.36) | held | residual (tokenizer+header ~0.56-0.68 s contended) is thread-invariant; Amdahl floor is real |
| H7 | HWM t8-t1 within +/-40k KiB, arms 460-530k | medians 495,012-495,308 KiB, diff -296 KiB | held | RSS flat in t confirmed; in-place fill has no fragment cost |
| H8 | loadavg>2 half the runs, paired-only | 22/36, max 5.13 | held | absolutes not quotable; quiet rerun owed for cap decision |
| C1 | addendum one gen_sha | `1d2028ddcd74` 24/24, fallback=0 | held | identity at 1-token prompt too |
| C2 | CPU t2/t1 0.95-1.15, t4/t1 1.00-1.30, t8/t1 1.05-1.45 | 1.0484 / 1.0993 / 1.2068, tight rounds; t3 1.082, t6 1.114 | held | CPU work grows monotonically with t: +5% t2, +8% t3, +10% t4, +11% t6, +21% t8 vs t1 — oversubscription burns real CPU, steal-independent |
| C3 | sys share t8 > t1 | 0.317 vs 0.255, monotone in t | held | spawn/fault/pread sys cost is the growth term (sys med 0.498->0.745 s) |
| C4 | t3/t1 <1; t6/t4, t8/t4 >=0.90 | t3/t1 0.8501; t6/t4 0.8282; t8/t4 0.9244; t4/t2 1.2875 (4/4 rounds >1) | partial: t4 anomaly replicated | reverse rotation + different prompt reproduces t4>t2 in 9/10 rounds across sessions — not order aliasing; mechanism unproven (quota-period throttling at exactly-vCPU thread count is a guess, not measured) |

## Gate + recommendation

Gate: exactness PASS (single gen_sha both sessions, fallback=0,
auto=4); paired scale curve measured. Perf verdict is
**inconclusive for changing the auto cap**: under wave
contention on this ~1.5-CPU-quota VM the curve is
t3 (0.756) < t6 (0.820) < t8 (0.894) ~ t2 (0.904) < t4 (0.949)
< t1 paired load_s, i.e. parallel load still pays at t3
(-24%) but the shipped auto choice t4 pays least of the
parallel arms — the opposite of s484's window (t4/t1 0.70).
Two robust, steal-independent facts: (1) CPU work grows
monotonically with load threads (+21% at t8, sys-driven), so
t6/t8 are never free even where wall looks flat; (2) RSS is
flat in t (~495k KiB). Do not change `min(avail,4)` on this
evidence: t4's collapse may be quota/contention-specific
(4 runnable threads vs ~1.5 CPU quota + sibling agents) and
s484/s218 measured t4 fine in other windows. Owed: quiet-VM
(or unquota'd) rerun of t2/t3/t4/t6 paired load_s before any
cap change; if t4 still loses to t3 quiet, cap 3 is the
candidate. No engine change, no promotion.

Files: run.py, run_cpu.py, run.log, run_cpu.log, summary.txt,
results.json, results_cpu.json, run_*.txt / cpu_*.txt (raw).
