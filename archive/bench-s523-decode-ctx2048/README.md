# bench-s523-decode-ctx2048 — decode ctx2048 fair + memory gate (s523)

Disjoint dir only; no kanban/STATUS/shipped-engine edits. Jon go-ahead
overnight 2026-12-28. Qwen3-0.6B Q4_K_M, [VM t1] `taskset -c 3`,
fresh process per run, 3 rounds paired interleaved E/G, G/E, E/G.

- E = shipped `engine-v19-kvauto` (binary `/tmp/bench6/engine_v19kvauto`,
  fair6 build, sha256 `c2a52b29...00a0e`), default `--kv f32`
  (cap=2048+32=2080 < 4096, auto would also resolve f32),
  `--prefill repack --chunk 128`, prompt = `ids_pp128.txt` x16
  (2048 ids, same repeated pattern as s163), `--gen 32`.
  Repack not orig-drop: orig-drop keeps the orig arena through
  prefill (fair6 HWM 873 MB at cap256), so at cap2080 peak would be
  ~1.24 GB; repack peak is KV-bound (below). Decode path/gen ids are
  prefill-mode invariant (fair5); prefill speed is NOT claimed here.
- G = ggml llama-bench b13368 `-p 0 -n 32 -d 2048 -r 1 -t 1 -ngl 0
  --no-warmup` (depth-2048 tg32; KV f16 default, disclosed asymmetry:
  E f32 KV vs G f16 KV is the shipped-default comparison, and half
  the point at ctx2048). `--no-warmup` matches E fresh-process/no
  warmup and halves G depth-fill cost; page cache is warm from
  prior rounds for both.
- Fairness limits: same model/quant/threads/cpu, decode at ctx~2048
  both arms (unlike fair6 tg depth-0 handicap). Prompt content
  differs (E repeated ids, G synthetic depth fill) — decode tok/s
  at fixed ctx is content-independent to first order; gen identity
  is E-internal only. E decode window may be short if EOS fires
  (H1), disclosed in results.

## Memory gate (admission, checked before every E arm)

E peak estimate: KV f32 cap2080 x 224 KiB = 455 MiB + base
~461-478 MiB (s163 RSS minus KV at ctx1024/4096) = ~916-933 MiB
RSS/HWM. Gate: `MemAvailable >= 1,197,056 kB` (est. peak
~935,000 kB + 256 MiB headroom so siblings are not OOM-killed /
swapped, s420 precedent). Runner samples /proc/meminfo every 20 s
up to 10 min before round 1 and up to 3 min before later E arms;
if the gate never admits, honest no-run/partial with sampled
evidence, no numbers invented. G arm (f16 KV 227 MiB + mmap
weights) is smaller; same gate checked before it for symmetry
with the shorter wait.

## Hypotheses

Written and committed before any s523 run (Jon rule 12):
- H1 identity [VM t1]: E gen_sha identical all rounds, gen_n=18,
  sha `d58d6e2e9553` (EOS continuation s163 measured at ctx1024 and
  ctx4096 with this pattern/repack/chunk128; v19 transforms are
  bit-identical). rc=0 all arms.
- H2 E decode [VM t1]: 15-22 tok/s if loadavg1 <1.5 (modeled
  ~18.5: ~31 ms non-attention + ~23 ms attention at ctx2048,
  s163/perf-attention-next). If contended, absolutes labelled
  steal-affected and only paired ratio claimed.
- H3 G decode [VM t1]: tg32@depth2048 23-32 tok/s quiet (39.50 at
  depth0 fair6; f16-KV attention adds ~8-14 ms/step).
- H4 ratio [VM t1 paired]: E/G decode paired median 0.55-0.75,
  below fair6 ctx128 paired 0.7734 — f32-KV attention traffic
  (455 MiB cache, 224 KiB/token read per step) hurts E more as
  ctx grows; G f16 KV reads half. Ratio >=0.7734 would refute
  the ctx-degradation story at 2048.
- H5 memory [VM]: E HWM 880-990 MiB; gate admits within 10 min
  (MemAvailable was ~1.10 GiB at write time, just under gate;
  wave siblings freeing/allocating decides). No OOM/swap storm:
  SwapFree does not collapse during E arms.
- H6 prefill cost disclosed [VM t1]: E prefill 2048 takes
  40-120 s/run quiet (quadratic attention), dominating wall time;
  decode window ~1 s. Any wall-time quote must separate them.

## Amendment before run (binary rebuild)

`/tmp/bench6/engine_v19kvauto` was reaped between hypothesis
commit and launch (runner exited before any gate sample/arm).
Rebuilt from the same committed `engine-v19-kvauto/engine.rt`
with the build.sh rattle invocation (unproved -O3, threads 2)
directly to `/tmp/s523/engine_v19kvauto`, log `build.log` here,
so no shipped-engine dir files are rewritten (disjoint). New
binary sha256 recorded in results.json meta; H1 gen_sha is the
identity check that the rebuild is the same engine.

## Hypotheses checked

Run 2026-12-28 04:58 IST [VM t1], stopped by operator; verdict
**parked inconclusive — no decode numbers, none invented.**
Evidence: `run.log`, `results.json`, `summary.txt`,
`run_r1p1_E_kvauto.txt`, `run_r1p2_G_ggml.txt`, `build.log`
(rebuilt binary 870,416 B = s314 size, sha256 `e1103f6c...f805`,
one known simplify note). Sibling wave benches (s515/s520-s527)
were running engines/llama-bench simultaneously throughout.

Gate samples before E r1: MemAvailable 746,832 -> **16,924** ->
4,299,172 kB in 40 s, loadavg1 7.42 -> 17.62. Gate admitted on
the 4.30 GB sample; E then ran 319.3 s of prefill (chunks
pos0..896, per-128-chunk ms 14,613 escalating to 79,612) and was
**OOM-killed rc=-9** before finishing prefill (rss after_load
455,256 kB, HWM 475,812 kB at that stage; KV 455 MiB not yet
fully touched). Loadavg1 fell to 1.08 by its death, back to
10.40 during G r1 depth fill (>120 s, no tg line), at which
point the runner was stopped: within-round load swings 1->17
make paired ratios measure contention geometry, not engines
(s489 lesson), and each further E arm re-rolls the OOM dice
against siblings.

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 | gen_sha d58d6e2e9553, gen_n=18, rc=0 | gen_n=0, rc=-9 prefill | inconclusive | identity untested at ctx2048; rerun quiet |
| H2 | E tg 15-22 quiet | no decode reached | inconclusive | modeled ~18.5 stands untested |
| H3 | G tg 23-32 quiet | depth fill unfinished | inconclusive | — |
| H4 | paired E/G 0.55-0.75 | no pair | inconclusive | ctx-degradation story untested at 2048 |
| H5 | HWM 880-990 MiB, gate admits, no OOM | gate admitted in 40 s; **OOM-killed anyway**; HWM-so-far 475,812 kB | **failed** | point-in-time MemAvailable gate is insufficient when prefill exposure is minutes and siblings swing MemAvailable 17 MB<->4.3 GB in 20 s; future long-ctx gates need sustained admission (e.g. >=gate for 60 s + loadavg1 <2) or an idle VM |
| H6 | prefill 40-120 s quiet dominates | >319 s contended, unfinished at chunk 8/16 | held (direction, worse) | prefill exposure is the blocker, not decode; consider shorter gen cannot help — prompt fill is the cost |

Next step: rerun on idle VM / after wave drains with sustained
gate (MemAvailable >=1,197,056 kB for 60 s AND loadavg1 <2.0),
same `run.py` arms; or Colab/other machine labelled as such.
Row should stay doing/blocked, not done: no fair ctx2048 decode
ratio exists yet.
