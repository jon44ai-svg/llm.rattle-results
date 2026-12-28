# bench-s521-pp1024 — pp1024 fair ggml + memory gate (s521)

Gate: same-session interleaved A vs C **[VM t1]**, hypotheses
committed before any build/run of this bench (Jon rule 12).
Extends s411 pp512 (paired A/C **0.5227 [VM t1]**, A peak RSS
~959,100 KiB) and fair6 pp128 (paired A/C **0.5382 [VM t1]**);
those are cross-session baselines, directional only — the pp1024
same-session ratio + RSS ratio are the claims. Memory gate:
peak RSS of both arms measured the same way (`wait4` ru_maxrss,
KiB on Linux), not A-self-report vs nothing.

## Contenders / method [VM t1]

- **A** = shipped `engine-v19-kvauto` orig-drop, built from this
  worktree's committed `engine.rt` (sha256
  `544fb7dfb174c3fe8b807cda1460bd64d64b338062841067551d1434ad6813e4`)
  with the exact `engine-v19-kvauto/build.sh` rattle invocation
  (`--unproved -O3 --threads 2`, same library crates), binary to
  `/tmp/s521/engine_v19kvauto` (transform not re-run; `build.sh`
  would overwrite tracked `engine-v19-kvauto/build.log`, outside
  this bench dir). Run: `--ids <ids_pp1024.csv> --gen 32
  --prefill orig-drop --chunk 64`, default KV (cap 1056 < 4096,
  so kvauto stays f32).
- **C** = ggml llama-bench prebuilt b13368 at
  `~/workspace/llm-test-vm/llama-b13368/llama-b13368/llama-bench`,
  `-p 1024 -n 32 -r 1 -t 1 -ngl 0` (default ubatch 512, so two
  ubatches; default KV f16).
- Model, same file both: `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`
  sha256 `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`.
- pp1024 ids: `ids_pp1024.txt` = `engine-v19-kvauto/ids_pp128.txt`
  (128 ids) tiled ×8, 1024 ids, sha256
  `6ef1df7796d815ce8e879be4678196495ba45570a2490aa21522bdb80ed09ee6`.
  Shape-matched, not token-matched vs ggml synthetic prompt
  (as pp128/pp512 were).
- 5 rounds, order alternating A,C / C,A, back-to-back interleaved,
  both `taskset -c 3` **[VM t1]**. Per run: loadavg before/after,
  `/proc/stat` steal delta cpu3 + all-cpu, wall, rc, and peak RSS
  via `os.wait4` ru_maxrss (same instrument both arms; A also
  self-reports hwm_kb for cross-check). Shared VM: paired ratios
  + medians are the claim, absolutes window-bound. Nothing
  dropped; contended rounds kept and disclosed.
- Verify first (not in ratios): Q1 Paris gen_sha `1b5d1aac0789`,
  pp128 gen128 gen_sha `6f9867799d6f`. Bench A runs must be
  single-valued gen_sha, fallback=0, prefill_tokens=1024, rc=0.
- Caveats: ggml zen4 (AVX-512/VNNI) vs portable SIMD engine —
  north-star gap as-is. KV asymmetry is part of the shipped
  defaults being gated: A f32 KV at cap 1056 vs C f16 KV.
  Decode secondary (engine ctx 1024+, EOS-short, vs ggml tg32
  depth 0). Load/repack excluded from tok/s both sides, included
  in peak RSS both sides (that is the memory gate).

## Hypotheses

Committed before build/run; metric labelled [VM t1], range or
pass/fail line, why. Never edited after results exist.

- H1 (headline speed): pp1024 paired-median A/C **[VM t1]** in
  **0.46–0.55**. Why: pp128 0.5382 / pp512 0.5227 cross-session;
  A's attention share grows with ctx and chunk stays 64, C splits
  into 2×512 ubatches (no new reuse class), so gap restates or
  widens slightly, not collapses.
- H2 (absolutes, window-bound): A pp1024 median **48–62 tok/s
  [VM t1]**, C pp1024 median **90–120 tok/s [VM t1]**. Why:
  A pp512 58.48 minus attention-share growth; C pp512 111.32
  (already below its pp128 ~122) minus further KV/attention cost.
- H3 (noise gate): paired pp1024 A/C spread (max−min)/median
  **≤15% [VM t1]** over 5 rounds. Fail = inconclusive at n=5
  (s411 attempt-1 lesson: quota-collapse phases do not cancel).
- H4 (correctness): verify pins as above **[VM t1]**; all 5 bench
  A runs single gen_sha, fallback=0, prefill_tokens=1024, rc=0,
  banner kv=f32. Why: shipped engine, no numerics change here.
- H5 (memory gate): median peak RSS **[VM t1]** A **950–1200
  MiB**, C **450–900 MiB**; A/C RSS ratio **1.30–1.80**, so the
  gate line **A ≤ 1.50× C peak RSS** is predicted to **fail
  narrowly**. Why: A pp512 HWM ~937 MiB + f32 KV growth cap
  544→1056 (~+117 MiB: 28 layers × 8 KV heads × 128 dim × 2 ×
  4 B × 512 tok) ≈ 1050 MiB; C touches mmap'd ~484 MB weights +
  f16 KV (~121 MiB at 1056) + compute buffers ≈ 650–750 MiB.
  Cross-check: A ru_maxrss vs A self-reported hwm within 5%.
- H6 (secondary decode): decode/tg32 A/C paired median **[VM t1]**
  in **0.50–0.80**, below pp512's 0.6695. Why: engine decode at
  ctx 1024+ (EOS-short sample) vs ggml depth-0 tg32.

## Files

- `run.py` — runner (verify + 5 alternating rounds; raw
  `run_*.txt`, `results.json`, `summary.txt`)
- `ids_pp1024.txt` — pp128 ids tiled ×8 (above)
- `build.log` — A build log (binary in `/tmp/s521/`, not committed)

## Results [VM t1] — memory gate PASS, speed inconclusive (contention)

Four attempts, same protocol/hypotheses (committed `c6790f4`
before build/run; A binary sha256
`4ce9b661ab0f8cee80312e28c696ef2901f31bb7fd417345d293c06e05347d86`,
870,416 B, one known simplify note, `build.log`). Shared-VM wave
contention defeated the speed gate every time; peak RSS is
contention-invariant and reproduced exactly, so the memory gate
is the quotable result and the pp1024 speed ratio is parked for
a quiet window. Nothing dropped; all attempts preserved.

- attempt0 (`attempt0-restart/`): VM restarted mid-verify-q1.
- attempt1 (`attempt1-contended/`): loadavg 1m 1.73–13.58, r1 A
  OOM-killed (rc −9), A pp1024 5.01–15.00 / C 5.54–44.12 tok/s
  [VM t1] — quota collapse, inconclusive. Runner then crashed
  summarising the killed run; fixed to record INCOMPLETE
  (tooling only, protocol/hypotheses unchanged).
- attempt2 (`attempt2-contended/`, 03:28–03:37Z): load_before 1m
  2.55–4.91; A pp median 21.54, C 39.06 tok/s [VM t1], paired
  A/C median 0.6681, spread 47.1% — H3 fail, inconclusive.
- attempt3 (`attempt3-contended/`, 03:39–03:44Z, best window):
  load_before 1m 1.67–3.70; A pp1024 vals 38.41/48.65/43.99/
  48.45/46.27 median **46.27**, C 93.01/97.44/86.74/92.23/96.80
  median **93.01 tok/s [VM t1]**; paired A/C
  0.4130/0.4993/0.5071/0.5253/0.4780, median **0.4993**, spread
  **22.5%** — H3 gate (≤15%) failed, so 0.4993 is directional
  (~0.50, in H1 range), **not** a fair headline. Sensitivity
  excluding round 1 (load 3.70 start): paired median 0.5032,
  spread 9.4% [VM t1] — disclosed, not promoted.
  Decode/tg32 paired median 0.5678, spread 22.5% [VM t1],
  secondary/inconclusive likewise.
- attempt4 (`attempt4-contended/`): load collapsed 1.66→15.20,
  A r4/r5 OOM-killed (rc −9), C pp1024 fell to 3.59 tok/s
  [VM t1] — inconclusive; stopped retrying (4 attempts).

### Memory gate [VM t1] (quotable)

Median peak RSS (`wait4` ru_maxrss, same instrument both arms),
attempts 2 and 3 identical to 4 significant figures:

| arm [VM t1] | peak RSS vals KiB (attempt3) | median |
|---|---|---:|
| A kvauto orig-drop f32 KV cap1056 | 1074048/1074036/1074044/1074104/1074044 | **1048.9 MiB** |
| C ggml b13368 f16 KV | 802528/802508/802628/802848/802596 | **783.8 MiB** |

- **A/C peak-RSS ratio 1.338 [VM t1]** (attempt2 1.3381,
  attempt3 1.3382; attempt1 completed runs A 1074044–1074108 KiB,
  C 801980–802688 KiB, same ratio) → **gate A ≤ 1.50× C PASS**,
  with 265.1 MiB absolute excess. A ru_maxrss = A self-reported
  hwm exactly (0.0% all runs), so the engine's own RSS reporting
  is trustworthy for future gates.
- Correctness every attempt [VM t1]: verify Q1 Paris gen_sha
  `1b5d1aac0789`, pp128 gen_sha `6f9867799d6f`; completed bench
  A runs single gen_sha `d58d6e2e9553` (same as pp512 pin),
  gen_n=18 EOS, decode_steps=17, fallback=0,
  prefill_tokens=1024, banner `v19-kvauto … kv=f32`.

## Hypotheses checked

| # | predicted [VM t1] | measured [VM t1] | held/failed | what it changes |
|---|---|---|---|---|
| H1 | pp1024 paired A/C 0.46–0.55 | best attempt3 median 0.4993, spread 22.5% | **inconclusive** (in range, H3 gate failed) | Directional ~0.50 vs pp512 0.5227/pp128 0.5382: gap may widen slightly at pp1024; needs quiet rerun before quoting. Row parked, not done. |
| H2 | A 48–62, C 90–120 tok/s | attempt3 A 46.27, C 93.01 median; other attempts far lower | **inconclusive** (contention) | Absolutes unquotable this wave; C in range even contended, A just below — rerun quiet. |
| H3 | paired spread ≤15% | 47.1% (att2), 22.5% (att3), att1/4 incomplete OOM | **failed** | Gate worked: no speed claim. Wave-parallel benching on this VM cannot pass a 15% spread gate at pp1024; schedule fair benches in quiet windows (loadavg 1m ≲1.5 sustained), as s411 attempt2 had. |
| H4 | Paris/pp128 pins, single bench sha, fallback=0, 1024 tok, kv=f32 | all exactly, every attempt; bench sha `d58d6e2e9553` | **held** | pp1024 identity pin established; shipped kvauto correct at cap 1056. |
| H5 | A RSS 950–1200 MiB, C 450–900, ratio 1.30–1.80, gate ≤1.50 predicted fail narrowly | A 1048.9 MiB, C 783.8 MiB, ratio **1.338**, gate **PASS** | ranges/ratio **held**; gate-fail prediction **failed** | Memory is not a blocker at pp1024: A is 1.34× ggml peak RSS, inside 1.50×. ggml RSS higher than the ~700 MiB guess (compute buffers); f32-KV cost as predicted. Future memory gates can use A self-hwm alone (exact vs ru_maxrss). |
| H6 | decode A/C 0.50–0.80 | attempt3 paired median 0.5678, spread 22.5% | **inconclusive** | In range directionally; secondary anyway (ctx1024+ vs depth-0). |

Verdict for s521: **memory gate done — PASS (A 1048.9 vs C
783.8 MiB, 1.338× [VM t1])**; pp1024 fair speed ratio **parked**
for a quiet window (4 contended attempts, best directional
paired median 0.4993 [VM t1], H3 spread gate failed). Do not
quote a pp1024 A/C speed ratio from this bench.
