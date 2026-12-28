# bench-pp512 — pp512 fair interleaved ggml bench (s411)

Gate: same-session interleaved A vs C **[VM t1]**, hypotheses
committed before any build/run of this bench. Row s411: fair ggml
benches so far are pp128; does pp512 understate or restate the
prefill gap? Baseline given for tonight: pp128 paired A/C
**0.5382 [VM t1]** (not re-measured here; cross-session, so the
pp512-vs-pp128 comparison is directional, the pp512 A/C ratio
itself is the same-session claim).

## Contenders / method [VM t1]

- **A** = shipped `engine-v19-kvauto` orig-drop, built from this
  worktree's committed `engine.rt` (sha256
  `544fb7dfb174c3fe8b807cda1460bd64d64b338062841067551d1434ad6813e4`)
  with the exact `engine-v19-kvauto/build.sh` rattle invocation
  (`--unproved -O3 --threads 2`, same library crates), binary to
  `OUT=/tmp/s411/engine_v19kvauto` (transform not re-run: it only
  regenerates the committed `engine.rt`; `build.sh` would also
  overwrite the tracked `engine-v19-kvauto/build.log`, outside
  this bench dir). Run: `--ids <ids_pp512.csv> --gen 32
  --prefill orig-drop --chunk 64`, default KV (f32; cap 544).
- **C** = ggml llama-bench prebuilt b13368 at
  `~/workspace/llm-test-vm/llama-b13368/llama-b13368/llama-bench`,
  `-p 512 -n 32 -r 1 -t 1 -ngl 0`.
- Why `-n 32` / `--gen 32`, not 128: the row metric is pp512.
  Engine pp512 generation EOS-stops early (~gen 18 in the
  engine-v17 pp512 probe), so `--gen 128` would not lengthen the
  engine decode sample, only ggml's tg; n32 keeps the secondary
  decode sample closer in length and the window short on a
  shared VM. Decode is secondary/caveated (below), never the
  headline.
- Model, same file both: `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`
  sha256 `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`.
- pp512 ids: `ids_pp512.txt` in this dir = `engine-v19-kvauto/
  ids_pp128.txt` (128 ids, sha256
  `ddcf2ed8ba5864dd450c59f27e1c076bfc93ca7896ad960f11448618fd374910`)
  tiled ×4, deterministic, 512 ids, sha256
  `4ac063a4d7ae5ca6ea6d028f27e4af7400f5453cb05e25f66592ad33ba07f941`
  (same construction as engine-v8/v17 `ids_pp512.txt`).
  Token values do not change prefill FLOPs/shapes; ggml
  llama-bench pp512 uses its own synthetic prompt, so this is a
  shape-matched, not token-matched, pp comparison (as pp128 was).
- 5 rounds, order alternating A,C / C,A per round, back-to-back
  interleaved in one window, both pinned `taskset -c 3` **[VM t1]**.
  Per run: loadavg before/after, `/proc/stat` steal delta cpu3 +
  all-cpu. VM is shared (~1.5-CPU quota, other workers): paired
  per-round ratios + medians are the claim, absolutes are
  window-bound. Nothing dropped; any contended round is kept
  and disclosed, sensitivity noted if it moves the verdict.
- Verify first (not in ratios) [VM t1]: Q1 "What is the capital
  of France?" `--gen 32 --prefill orig-drop` (Paris; known
  gen_sha `1b5d1aac0789`) and pp128 `--gen 128 --prefill
  orig-drop --chunk 64` (known gen_sha `6f9867799d6f`, f32 pin).
  Bench A runs must be single-valued gen_sha, fallback=0,
  prefill_tokens=512, rc=0.
- Caveats: ggml zen4 backend (AVX-512/VNNI) vs portable SIMD
  engine — the north-star gap as-is, not ISA-matched. Decode:
  engine steps at ctx 512+ after pp512 (EOS-short) vs ggml tg32
  at depth 0 — engine handicapped, secondary only. Load/repack
  excluded from tok/s both sides.

## Hypotheses

Committed before the run; metric labelled [VM t1], range/pass-fail,
why. Never edited after results exist.

- H1 (headline): pp512 paired-median A/C ratio **[VM t1]** in
  **0.38–0.52**, i.e. pass = below the pp128 paired baseline
  0.5382 — pp512 restates/worsens the gap, pp128 does not
  understate it. Why: A's prefill matmat chunk is capped at 64
  tokens whatever the prompt length and its attention share
  grows with ctx (engine-v8: pp512 absolute ~9% below pp128),
  while ggml gets one 512-token ubatch (default ubatch 512) so
  its matmat weight-reuse/efficiency rises from pp128 to pp512.
- H2 (absolutes, window-bound): A pp512 median **52–66 tok/s
  [VM t1]** and C pp512 median **125–175 tok/s [VM t1]**. Why:
  A pp128 ~64–66 tok/s in recent windows minus the ~9% pp512
  attention-share drop, widened for shared-VM contention; C
  pp128 ~122 tok/s plus larger-ubatch efficiency gain.
- H3 (noise gate): paired pp512 A/C ratios spread
  (max−min)/median **≤15% [VM t1]** across 5 rounds despite the
  shared VM. Why: interleaving pairs each A with an adjacent C,
  so slow contention phases cancel in the ratio even if
  absolutes swing. Fail (>15%) = ratio inconclusive at n=5,
  needs more rounds / quieter window, not a verdict.
- H4 (correctness): verify Q1 Paris gen_sha `1b5d1aac0789` and
  pp128 gen_sha `6f9867799d6f` **[VM t1]**; all 5 bench A runs
  single-valued gen_sha, fallback=0, prefill_tokens=512, rc=0,
  banner `v19-kvauto` kv=f32. Why: shipped engine, default f32
  at cap 544, no numerics change in this bench.
- H5 (secondary decode): tg/decode A/C median ratio **[VM t1]**
  in **0.50–0.80**, below the pp128 decode ratio (~0.75).
  Why: engine decode at ctx 512+ (longer attention, EOS-short
  ~17-step sample) vs ggml tg32 at depth 0. Wide range because
  the engine sample is short; not a headline claim either way.

## Files

- `run.py` — runner (verify + 5 alternating rounds; writes raw
  `run_*.txt`, `results.json`, `summary.txt`)
- `ids_pp512.txt` — pp128 ids tiled ×4 (above)
- `build.log` — A build log (binary in `/tmp/s411/`, not committed)

## Results [VM t1] (attempt 2, headline)

Window 2026-12-27T23:11:01–23:13:05Z, 5 rounds alternating
A,C / C,A, `taskset -c 3` both. A binary sha256
`0b4dac5c332b71ce59b5424e789327b16e44d281cfa5d8335f4bf4a538ec2f1b`
(870,416 B, one known simplify note, `build.log`); C backend
`libggml-cpu-zen4.so`, build `7b923e60a (13368)`.

| contender [VM t1] | pp512 runs (by round) | pp512 median (range) | decode/tg32 runs | decode median (range) |
|---|---|---:|---|---:|
| A kvauto orig-drop chunk64 [VM t1] | 55.89, 58.48, 58.19, 58.81, 58.79 | **58.48 (55.89–58.81)** | 27.28, 28.56, 27.50, 28.62, 28.56 | **28.56 (27.28–28.62)** |
| C ggml b13368 [VM t1] | 110.81, 109.95, 111.32, 111.42, 112.58 | **111.32 (109.95–112.58)** | 42.85, 41.84, 41.54, 42.75, 40.79 | **41.84 (40.79–42.85)** |

- **pp512 A/C [VM t1]: paired median 0.5227×** (paired by round
  0.5044/0.5319/0.5227/0.5278/0.5222, spread 5.3%); median ratio
  0.5253×; **C leads pp512 1.904× [VM t1]**. Vs the pp128 paired
  baseline 0.5382 (cross-session): pp512 is 1.5 points lower —
  **pp512 essentially restates the pp128 prefill gap; pp128 does
  not materially understate it, and pp512 does not materially
  worsen it.** Sensitivity excluding round 1 (A's low round):
  paired median 0.5253× [VM t1], verdict unchanged.
- Decode/tg32 A/C [VM t1]: paired median 0.6695× (0.6366–0.7002),
  median ratio 0.6826×, C leads 1.465× — secondary only (engine
  ctx 512+, 17 EOS-short steps, vs ggml depth-0 tg32).
- Load/steal [VM t1]: loadavg 1m 1.00–1.28 before every bench
  run; cpu3 steal 0.61–1.75% per run. Spreads: A pp 5.0%, C pp
  2.4% [VM t1]. A peak RSS ~959,100 KiB; load_s 1.49–2.08 s,
  repack_s 0.93–1.38 s (excluded from tok/s).
- Correctness [VM t1]: verify Q1 Paris gen_sha `1b5d1aac0789`,
  verify pp128 gen128 gen_sha `6f9867799d6f` (pp128 64.25 tok/s
  in that verify run, not a ratio input); all 5 bench A runs
  gen_sha `d58d6e2e9553` single-valued, gen_n=18 (EOS),
  decode_steps=17, fallback=0, prefill_tokens=512, rc=0, banner
  `v19-kvauto … chunk=64 … kv=f32`.

### Attempt 1 (inconclusive, preserved in `attempt1/`)

Same protocol, 23:00:30–23:09:17Z: a quota/contention phase
collapsed absolutes mid-window (loadavg 1m 0.51 → 10.61; A pp512
5.18 → 30.14, C pp512 34.80 → 113.81 tok/s [VM t1] across
rounds; paired A/C spread 127.1%). Per pre-registered H3 that
attempt is inconclusive and excluded from the headline; nothing
from it is quoted as a ratio. Its correctness gates all held
(same gen_shas as attempt 2). Attempt 2 ran ~2 min after
attempt 1 ended, once loadavg 1m fell to ~1.0, same commands,
same hypotheses (no edits between attempts).

## Hypotheses checked

| # | predicted [VM t1] | measured [VM t1] | held/failed | what it changes |
|---|---|---|---|---|
| H1 | pp512 paired A/C 0.38–0.52, below pp128 0.5382 | paired median **0.5227**, median ratio 0.5253 | **range failed narrowly** (+0.0027 above top); direction held | Drop the "ggml gains more at pp512 / gap worsens" belief: gap restates (~0.52–0.54 both lengths). Quote pp512 0.523× / C lead 1.90× [VM t1] alongside pp128; no new row needed for length-scaling of the gap. |
| H2 | A pp512 52–66, C pp512 125–175 tok/s | A **58.48**, C **111.32** tok/s median | A held; **C failed** (below range) | ggml pp512 is *slower* than its pp128 (~122), not faster — larger ubatch does not win here; attention/KV cost at 512 dominates any matmat reuse gain for both sides. Future pp512 absolutes for C: expect ~110 [VM t1], not 125+. |
| H3 | paired spread ≤15% | attempt 1: 127.1%; attempt 2: **5.3%** | failed attempt 1, **held attempt 2** | Gate worked as designed: attempt 1 discarded as inconclusive (preserved), attempt 2 is the claim. Interleaving does not cancel quota-collapse phases on this VM — check loadavg trend, not just start value, before benching. |
| H4 | Paris `1b5d1aac0789`, pp128 `6f9867799d6f`, bench sha single, fallback=0, 512 tokens | all exactly as predicted, both attempts; bench gen_sha `d58d6e2e9553`, gen_n=18 EOS | **held** | Shipped kvauto orig-drop identity confirmed at pp512; `d58d6e2e9553` is now the pp512/gen32 pin. |
| H5 | decode A/C 0.50–0.80, below ~0.75 | paired median **0.6695**, median ratio 0.6826 | **held** | Long-ctx decode handicap is real but bounded; still secondary (EOS-short, depth mismatch), do not quote as tg ratio. |

Verdict for s411: **done** — pp512 fair interleaved ratio
measured same-session [VM t1] (0.5227× paired median, C lead
1.904×); pp128 was not understating the prefill gap.
