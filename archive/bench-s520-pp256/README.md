# bench-s520-pp256 — pp256 fair ggml, shipped + decode2 (s520)

Jon go-ahead overnight 2026-12-28. Disjoint dir; no engine code
changed, no promotion (Jon's call), no downloads.

## Contenders / method [VM t1]

- **A** = shipped `engine-v19-kvauto`, committed `engine.rt`
  sha256 `544fb7dfb174c3fe8b807cda1460bd64d64b338062841067551d1434ad6813e4`,
  default `--kv f32`, `--prefill orig-drop --chunk 64`.
- **D** = candidate `engine-v19-kvauto-decode2`, committed
  `engine.rt` sha256
  `09b60057bb0a5ccd1f06749d2bc23724c5091af911a4c5970e1fc6c7f90b6fa2`,
  same flags. Built direct from committed `engine.rt` with the
  exact `build.sh` rattle invocation (`--unproved -O3 --threads 2`,
  same library crates), binaries to `/tmp/s520/`; transform not
  re-run (it only regenerates committed `engine.rt` and would
  overwrite tracked files outside this disjoint dir).
- **C** = ggml llama-bench prebuilt b13368 at
  `~/workspace/llm-test-vm/llama-b13368/llama-b13368/llama-bench`,
  `-p 256 -n 128 -r 1 -t 1 -ngl 0`.
- Model, same file all arms:
  `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf` sha256
  `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`.
- pp256 ids: `ids_pp256.txt` = `engine-v19-kvauto/ids_pp128.txt`
  (128 ids, sha256
  `ddcf2ed8ba5864dd450c59f27e1c076bfc93ca7896ad960f11448618fd374910`)
  tiled ×2, 256 ids, sha256
  `ce1c1027773aa60e71a52068a1b543a619842451c09cf9bf404ddd4cdba89076`
  (same construction as bench-pp512 s411). Shape-matched, not
  token-matched vs ggml synthetic prompt (as pp128/pp512 were).
- Engine `--gen 128`; ggml `-n 128`. Primary metric pp256.
  Decode secondary/caveated: engine steps at ctx 256+ (may
  EOS-stop short, as pp512 did at gen_n=18) vs ggml tg128 at
  depth 0 — engine handicapped.
- 5 rounds, cyclic Latin-square order A,D,C / D,C,A / C,A,D
  (then repeat), back-to-back interleaved one window, all
  `taskset -c 3` **[VM t1]**. Per run: loadavg before/after,
  `/proc/stat` steal delta cpu3 + all-cpu. Shared VM: paired
  per-round ratios + medians are the claim, absolutes
  window-bound. Nothing dropped; contended rounds kept and
  disclosed.
- Verify first (not in ratios) [VM t1], both engines: Q1
  "What is the capital of France?" `--gen 32 --prefill orig-drop`
  (Paris, gen_sha `1b5d1aac0789`) and pp128 `--gen 128
  --prefill orig-drop --chunk 64` (gen_sha `6f9867799d6f`).
  Bench engine runs must be single-valued gen_sha, A == D,
  fallback=0, prefill_tokens=256, rc=0.
- Caveats: ggml zen4 backend (AVX-512/VNNI) vs portable SIMD
  engine — north-star gap as-is, not ISA-matched. Load/repack
  excluded from tok/s all sides. Cross-session pp128/pp512
  comparisons directional only; pp256 ratios are same-session.

## Hypotheses

Written and committed before any build/run of this bench
(Jon rule 12). Metric labelled [VM t1], range/pass-fail, why.

- H1 identity [VM t1]: A and D verify Paris gen_sha
  `1b5d1aac0789` and pp128 gen_sha `6f9867799d6f`; all 10 bench
  engine runs single-valued gen_sha with A == D, fallback=0,
  prefill_tokens=256, rc=0. Why: decode2 is kernel-only
  same-order (bench-decode2 H1 held at pp128); no numerics
  change in this bench.
- H2 headline [VM t1]: pp256 paired-median A/C in **0.50–0.56**.
  Why: interpolation of same-method paired ratios pp128
  0.5382 (bench-fair6) and pp512 0.5227 (bench-pp512); gap
  restated across lengths, pp256 should land between/near.
- H3 decode2 prefill [VM t1]: pp256 paired-median D/A in
  **0.96–1.02**. Why: pp128 paired D/A pp 0.9825
  (bench-decode2); slice-hoist is a decode kernel change with
  small pp cost, length should not flip it.
- H4 decode2 vs ggml + decode [VM t1]: pp256 paired-median
  D/C in **0.48–0.57** (≈ H2×H3); secondary decode paired
  D/A in **1.02–1.09** if engine decode_steps ≥ 32 (else
  inconclusive-short-sample), and A/C decode in **0.65–0.80**.
  Why: pp128 D/A decode 1.0639; A/C decode 0.7734 at pp128
  ctx128+ and 0.6695 at pp512 ctx512+ (tg32), pp256 ctx in
  between vs ggml depth-0 tg128.
- H5 absolutes, window-bound [VM t1]: A pp256 median
  **55–70 tok/s**, D **54–69**, C **105–130**. Why: A pp128
  65.75–67.80 / pp512 58.48; C pp128 120.17 / pp512 111.32
  in recent windows, widened for shared-VM contention
  (loadavg 1m ~0.9 but 5m/15m ~3.7/4.6 at write time).
- H6 noise gate [VM t1]: paired pp256 ratio spread
  (max−min)/median **≤15%** for each of A/C, D/C, D/A across
  5 rounds. Why: interleaving cancels slow contention phases
  in ratios (pp512 attempt 2 spread 5.3%). Fail (>15%) =
  that ratio inconclusive at n=5, needs more rounds/quieter
  window, not a verdict; attempt preserved either way.

## Files

- `run.py` — runner (verify both engines + 5 cyclic rounds;
  writes raw `run_*.txt`, `results.json`, `summary.txt`)
- `ids_pp256.txt` — pp128 ids tiled ×2 (above)
- `build.log` — A+D build log (binaries in `/tmp/s520/`,
  not committed)

## Results [VM t1] — inconclusive (noise gate failed, all attempts)

Hypotheses above committed `9480fe9` before any build/run.
Binaries `/tmp/s520/engine_v19kvauto` sha256
`2c385064284e7386e8d590fcc4741d4469a99e6b55011b0ec2f46ec607504035`
(870,416 B), `engine_decode2` sha256
`a626c1b3ef6f65bb7bd24a9abf2cc0d093f746fab5a14fa2a4049205b51f4f3a`
(866,160 B), one known simplify note each (`build.log`; VM
restarted mid-first-build, rebuilt, no runs lost). Three
attempts, same protocol/hypotheses, all preserved:

- **Attempt 1** (`attempt1/`, 03:04:17Z): verify gate stopped
  the bench — A verify runs rc=-9 (OOM-killed, shared-VM
  memory), D verify passed Paris `1b5d1aac0789` + pp128
  `6f9867799d6f` but at 2.32/3.88 tok/s pp (quota collapse,
  load_s 35.6/27.9 s vs ~1.5 s normal). No bench rounds run.
- **Attempt 2** (`attempt2/`, 03:37:37–03:40:23Z, best window,
  loadavg 1m 1.72–3.70 during rounds): verify 4/4 pass.
  Medians [VM t1]: A pp256 **61.13** / tg 28.09, D pp256
  **61.28** / tg 29.99, C pp256 **119.15** / tg 36.15 tok/s.
  Paired medians [VM t1]: A/C pp **0.5138** (by round
  0.5131/0.5138/0.5900/0.5053/0.6744, spread 32.9%), D/C pp
  **0.5090** (spread 70.3%), D/A pp **1.0073** (spread
  33.0%); decode A/C 0.7615, D/C 0.7968, D/A 1.0676.
  Round 5 collapsed for all arms (A 30.30, D 35.15, C 44.93
  pp tok/s), r1 D low (50.59), r3 C low (96.17) — paired
  spreads all >15%, so per pre-registered H6 these ratios
  are **inconclusive at n=5**, not a verdict. Sensitivity
  (disclosed, not headline): excluding collapsed r5, A/C pp
  paired median 0.5134 (spread 16.5%); excluding r1+r5,
  D/A pp 1.0073 (9.8%), D/A tg 1.0676 (9.5%), A/C tg
  0.7499 (2.0%) — medians barely move, spread is the failure.
- **Attempt 3** (`attempt3/`, 03:45:06–03:55:48Z): verify 4/4
  pass, then quota collapse (loadavg 1m 1.69→8.33; medians
  A/D/C pp 18.56/11.76/29.09 tok/s [VM t1], paired spreads
  68–225%). Inconclusive, nothing quoted from it.
- Correctness [VM t1] held in attempts 2+3: bench gen_sha
  single-valued `d58d6e2e9553` for A and D (same pin as
  bench-pp512), gen_n=18 EOS, decode_steps=17, fallback=0,
  prefill_tokens=256, rc=0 all 20 engine bench runs; banner
  `v19-kvauto … chunk=64 … kv=f32`. C backend
  `libggml-cpu-zen4.so`, build `7b923e60a (13368)`.
- No quieter window followed (loadavg 1m 15+ by 04:07Z,
  fleet waves); stopped at 3 attempts rather than cherry-pick.

## Hypotheses checked

| # | predicted [VM t1] | measured [VM t1] | held/failed | what it changes |
|---|---|---|---|---|
| H1 | Paris `1b5d1aac0789`, pp128 `6f9867799d6f` A+D; bench sha single A==D, fallback=0, 256 tok | exactly so in attempts 2+3 (bench sha `d58d6e2e9553`); attempt 1 A verify OOM-killed before output | **held** (identity) | decode2 exact at pp256 too; `d58d6e2e9553` is the pp256/gen128 pin |
| H2 | A/C pp256 paired 0.50–0.56 | attempt2 paired median 0.5138, spread 32.9% | **inconclusive** (median in range, H6 gate failed) | directional only: consistent with pp128 0.5382 / pp512 0.5227 restating; needs quiet rerun to quote |
| H3 | D/A pp256 paired 0.96–1.02 | attempt2 paired median 1.0073, spread 33.0% | **inconclusive** (median in range, gate failed) | no evidence of pp256-specific decode2 pp cost; pp128 -1.8% not reproduced in median |
| H4 | D/C pp 0.48–0.57; D/A decode 1.02–1.09 if steps≥32; A/C decode 0.65–0.80 | D/C pp median 0.5090 (spread 70.3%); decode_steps=17 (<32) so D/A decode inconclusive-short by pre-reg (median 1.0676); A/C decode median 0.7615 | **inconclusive** | EOS-short decode at pp256 (gen_n=18) — future pp256 decode claims need a non-EOS prompt or forced-length decode |
| H5 | A pp 55–70, D 54–69, C 105–130 tok/s | attempt2 medians 61.13 / 61.28 / 119.15 | **held** (attempt2 medians; attempt3 absolutes collapsed) | absolutes as expected in a merely-busy window |
| H6 | paired pp spread ≤15% each ratio | attempt2 32.9/70.3/33.0%; attempt3 225/68/83% | **failed** | gate worked: no pp256 ratio quoted as verdict. Interleaving does not cancel quota-collapse phases (cf. bench-pp512 attempt1); rerun same protocol in quiet window |

Verdict for s520: **inconclusive — rerun needed** in a quiet
window (same `run.py`, hypotheses unchanged). Best-window
medians [VM t1] suggest pp256 A/C ≈0.51, D/A pp ≈1.01, but
per H6 that is not a quotable claim. No promotion implication
either way (Jon's call regardless).
