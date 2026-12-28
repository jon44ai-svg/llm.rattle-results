# bench-s503-kv-longctx — KV long-ctx degradation profile (s503, 2026-12-28)

Disjoint dir only: no kanban / STATUS / shipped-engine files touched.
Shipped `engine-v19-kvauto` binary `/tmp/bench6/engine_v19kvauto`
(sha256 `c2a52b29…00a0e`, same pin as `bench-fair6/`), Qwen3-0.6B
Q4_K_M (sha256 `ac2d9771…524a`), prompt = `ids_pp128.txt` pattern
repeated to ctx, greedy gen 32, `--prefill orig-drop --chunk 64`
(bench-fair6 shipped config), fresh process per run, `taskset -c 3`
**[VM t1]** for every number. Ladder ctx 128/512/1024/2048 ×
`--kv f32|f16`, 2 rounds; round 1 ascending ctx, round 2 exact
reverse, kv order alternates per ctx so each f32/f16 pair is adjacent
(AB/BA). Raw per-run logs `run_*.txt`, machine results
`results.json`, computed table `summary.txt`, harness `run.py`.

Memory gate (per run, before starting): predicted RSS =
460 MiB base + KV (f32 224 KiB/token of cap=ctx+32, f16 112 KiB/token;
s163/s231 formula) and MemAvailable must be >= predicted + 256 MiB,
waiting up to 240 s sampling every 10 s, else the run is recorded
blocked and skipped — never started into sibling OOM. ctx4096 is
excluded by design: f32 RSS 1,386,904 KiB (s231) needs the s420
1.59 GiB gate, and MemAvailable at design time (2026-12-28
04:27 IST) was 1,084,944 kB with loadavg1 6.75 — this profile caps
at ctx2048 (f32 predicted RSS ~915 MiB, gate ~1,171 MiB) instead of
repeating the s273/s290/s328/s336/s420 ctx4096 no-run. Contention
caveat: sibling overnight waves are running, so absolutes are
steal-affected and unquotable as quiet values; adjacent paired
ratios and within-round ctx128-normalised degradation are the claim.

## Hypotheses

Written and committed before any s503 run (CLAUDE rule 12):

- H1 (gate): ctx2048 f32 [VM t1] is admitted at least once in
  2 rounds (MemAvailable reaches >= ~1,171 MiB within a 240 s wait)
  but ctx4096 f32 would not be (needs 1,667,236 kB, s420 gate;
  design-time sample 1,084,944 kB). Why: MemAvailable has been
  oscillating ~1.0–1.4 GiB tonight, above the 2048 gate sometimes,
  far below the 4096 gate. Fail line: both ctx2048 f32 runs blocked
  => profile truncates at ctx1024 and says so.
- H2 (decode degradation, f32): within-round tg(ctx)/tg(128)
  [VM t1] median-of-rounds lands 512: 0.82–0.97, 1024: 0.65–0.85,
  2048: 0.50–0.72. Why: s163 modeled quiet step(ctx) ~31 +
  0.0112·ctx ms gives 0.88/0.76/0.60; s163 contended measured
  1024/128 = 0.74; contention compresses ratios toward 1.
- H3 (f16 mitigation grows with ctx): adjacent paired f16/f32
  decode ratio [VM t1] median 0.92–1.03 at ctx128 (s296 short-ctx
  paired dec 0.954; conversion cost, little KV traffic to save),
  rising to 0.98–1.15 at ctx2048; paired prefill f16/f32 at
  ctx2048 0.95–1.20 (s231 ctx4096 single contended pair pp 1.221 /
  dec 1.149 is an upper-flavoured bound, not the expectation).
- H4 (RSS exactness): f16−f32 peak RSS delta [VM t1] =
  −112 KiB × cap ±8 MiB per ctx: 128: −17.5, 512: −59.5,
  1024: −115.5, 2048: −227.5 MiB. Why: KV formula exact in
  s163/s231 (−229,496 KiB at cap2080 vs −232,960 predicted by
  112 KiB×2080 = 227.5 MiB; allocator granularity a few MiB).
- H5 (correctness): gen_sha identical across the 2 reps within each
  (ctx, kv) [VM t1]; cross-kv identical at ctx>=512 (repeated
  pattern saturates to the EOS continuation `d58d6e2e9553`, s163/
  s231), may differ at ctx128 (f16 numerics, cf. gen128 pins
  f32 `6f9867799d6f` vs f16 `4a9dee8c4031`).
- H6 (prefill degradation, f32): within-round pp(ctx)/pp(128)
  [VM t1] at ctx2048 lands 0.50–0.85. Why: prefill attention is
  O(ctx²) per chunk against O(ctx) matmat, so pp tok/s must fall,
  but chunk-64 orig-drop matmat still dominates at 2048 for a
  0.6B model; s163 contended pp 1024/128 was 0.78 late-regime.

## Gate correction + interruption (2026-12-28, before resume run)

Hypotheses above are unchanged. Two method facts learned from
round 1, disclosed before resuming:

- The pre-run gate base (460 MiB) was the repack-mode RSS base;
  `--prefill orig-drop` base RSS is ~817–821 MiB (ctx128 peak hwm
  872,800 KiB f32 / 858,468 KiB f16 minus KV 35,840/17,920 KiB
  [VM t1]), matching s452 orig 873 MiB. So round-1 gates
  under-predicted RSS by ~360 MiB: e.g. ctx2048 f32 actual peak
  1,304,028 KiB vs gate need 1,199,104 KiB as computed then.
  No OOM occurred (MemAvailable rose during the round), but the
  gate as pre-registered was not the protection claimed.
  `run.py` BASE_MIB corrected 460 -> 820 before resume, so resumed
  gates need predicted(820 MiB base + KV) + 256 MiB; ctx2048 f32
  need = 1,531 MiB. Corrected ctx4096 f32 orig-drop RSS would be
  ~820+899 = 1,719 MiB, gate ~1,975 MiB — even further out of reach.
- The VM restarted ~04:57 IST during r2p2 (ctx2048 f16, killed
  mid-prefill at chunk pos 1024; partial raw log overwritten by
  the resume rerun). 9/16 runs completed and are in `run.log`;
  resume (`run.py --resume-r2p2`) reruns r2p2–r2p8 only, prior
  recs loaded from `run.log`. Round 2 therefore straddles the
  restart: r2p1 pre-restart contended, r2p2+ post-restart.
  Adjacent-pair and within-round ratios crossing that boundary
  (ctx2048 pair, ctx128-normalised round-2 degradation) must be
  read with that regime break stated.

## Results

11/16 runs completed [VM t1]; round 1 complete (8/8), round 2
only r2p1 ctx2048 f32 + ctx128 pair. The other 5 round-2 runs
(r2p2–r2p6, ctx512–2048) were OOM-killed rc=-9 post-restart
(runtime reported `oomKills=5`, shared-memory limit 6 GiB) despite
passing the corrected MemAvailable gate — the gate measures host
MemAvailable, not the shared cgroup budget sibling waves consume.
Engine binary rebuilt after the restart wiped /tmp: same size
870,416 B, one known simplify note (`build-resume.log`), sha256
`eedf9f80…ce77` vs pre-restart pin `c2a52b29…00a0e`; gen_sha pins
below match pre-restart runs exactly, so numerics are the same
engine. Raw: `run_*.txt`, `run.log`, `run-resume.log`,
`results.json`, `summary.txt`.

RSS profile (peak hwm KiB [VM t1], the solid result):

| ctx | f32 KiB | f16 KiB | f16−f32 KiB | predicted KiB |
|---:|---:|---:|---:|---:|
| 128 | 872,800 / 872,808 | 858,468 / 858,536 | −14,332 / −14,272 | −17,920 |
| 512 | 959,156 | 901,748 | −57,408 | −60,928 |
| 1024 | 1,074,112 | 959,356 | −114,756 | −118,272 |
| 2048 | 1,304,028 / 1,304,032 | 1,074,592 | −229,436 | −232,960 |

f32 RSS slope 128→2048 = 431,228 KiB / 1920 tok = 224.6 KiB/tok;
f16 = 216,124 / 1920 = 112.6 KiB/tok [VM t1] — KV formula exact,
f16 carries a constant ~+3.5 MiB extra vs formula at every ctx.

Speed profile: **contention-swamped, no quotable degradation
curve.** Absolutes pp 3.85–16.77 / tg 1.42–16.84 tok/s [VM t1]
vs quiet shipped pp128 65.75 / tg 30.55 [VM t1] (bench-fair6).
Same config ctx2048 f32: tg 16.84 (r1p8, load falling) vs 3.34
(r2p1) [VM t1] — a 5.0x swing between adjacent rounds. Within-
round degradation ratios came out >1 (f32 tg ctx2048/ctx128 =
5.36 / 1.46 per round [VM t1]), which is physically impossible
for attention growth and proves load regime, not ctx, drove the
numbers. Adjacent paired f16/f32 tg [VM t1]: ctx128 0.723/0.620,
512 0.650, 1024 0.902, 2048 0.267 (load fell during the f32 arm);
pp pairs 0.555/0.711, 0.577, 0.819, 0.345. All <1, but pairs are
minutes apart under loadavg1 swinging ~1–16, so this does not
overturn s231/s296 — it shows pair adjacency at this prefill
length is not adjacency in load regime. Decode-step fit slopes
are negative (−110 / −130 us/ctx-token [VM t1]) for the same
reason; do not quote.

Correctness: gen_sha [VM t1] identical within every (ctx, kv)
across reps incl. across the restart/rebuild; cross-kv identical
`d58d6e2e9553` at ctx512/1024/2048 (EOS 18, 17 steps), differing
at ctx128 (f32 `ff4a1374eb22` vs f16 `a9400605ca46`, 31 steps).

## Hypotheses checked

- H1 (gate): **partly held, gate design failed.** ctx2048 f32
  admitted and completed both rounds [VM t1]; ctx4096 correctly
  excluded. But the pre-run gate under-predicted orig-drop RSS
  by ~360 MiB (base correction above), and even the corrected
  MemAvailable gate did not prevent 5 cgroup OOM kills in
  round 2. Next gate must budget shared-cgroup memory / sibling
  waves, or use `--prefill repack` (base ~460 MiB, s452) to
  halve exposure. Corrected ctx4096 needs: orig-drop f32 gate
  ~1,975 MiB, repack f32 ~1,615 MiB, repack f16 ~1,165 MiB.
- H2 (decode degradation f32): **inconclusive — measurement
  failed, not the physics.** Measured tg ctx/ctx128 [VM t1]
  512: 1.58, 1024: 0.78, 2048: 5.36/1.46 vs predicted
  0.82–0.97 / 0.65–0.85 / 0.50–0.72. Only 1024 landed in range;
  >1 ratios prove contention dominated. s163 modeled curve
  (0.88/0.76/0.60) stands untested by s503. Rerun needs a load
  gate (loadavg1 < ~2 sustained) or idle machine, plus an A/A
  control pair to prove regime stability before the ladder.
- H3 (f16 mitigation): **inconclusive.** Paired f16/f32 tg
  [VM t1] 0.62–0.90 (2048: 0.27) vs predicted 0.92–1.03 at 128
  rising to 0.98–1.15 at 2048 — all below range, but pair arms
  ran minutes apart across load swings up to 5x, so no f16
  speed claim either way. s231 direction (positive at 4096,
  magnitude unproven) unchanged.
- H4 (RSS): **held.** f16−f32 deltas [VM t1] within 3.5 MiB of
  −112 KiB×cap at every ctx (table above), inside the ±8 MiB
  line; systematic +3.5 MiB f16 constant noted.
- H5 (correctness): **held exactly** as predicted, incl.
  cross-restart/rebuild gen_sha identity and ctx128 cross-kv
  split.
- H6 (prefill degradation): **inconclusive**, same contention
  failure as H2: f32 pp ctx2048/ctx128 = 2.42/1.01 [VM t1] vs
  predicted 0.50–0.85.

Verdict: KV memory profile settled at ctx128–2048 for the
shipped orig-drop config [VM t1] (224.6 vs 112.6 KiB/tok slopes,
f16 saving −229,436 KiB at ctx2048); speed degradation profile
still owed on a quiet/load-gated machine. Cheapest valid rerun:
`--prefill repack` (RSS base −360 MiB, ctx4096 f16 gate
~1,165 MiB becomes feasible), loadavg1 gate, A/A control first,
gen 32, same ladder + ctx4096 f16-only arm. Do not rerun this
orig-drop ladder inside parallel overnight waves — 5 OOM kills
and a 5x same-config swing is the measured cost.
