# bench-fair4 — interleaved engine-v12 vs ggml [VM t1], engine-threaded2 vs ggml [VM t2] (2026-12-27)

Machine: **VM (AMD EPYC 9D64, AVX-512, 4 vCPU presented, ~1.5-CPU
shared quota)**. [VM t1] = single thread `taskset -c 1` (same CPU as
bench-fair3); [VM t2] = 2 threads `taskset -c 1,3`. Every number
below carries its [VM t1]/[VM t2] label; **never compare a [VM t2]
engine number to a [VM t1] ggml number**.
Model (same file all runs):
`~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`
sha256 `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`.
Engine-v12 binary sha256
`098a42275a598c56f2fc86fc44d5068533e01d1f681a60116f53008154956515`;
engine-threaded2 binary sha256
`3d9d8857cc89ae295ec3cf69d779824d12580be2745d2771d6d4c011067b8b8c`.
No Colab, nothing published.

## Attempts / which window is primary (contention disclosure)

Sibling-agent quota contention made absolutes bimodal (full speed vs
~1/2–1/3 speed) in two of three attempts. All three are kept on disk;
the **primary window is attempt 2**, chosen because its absolutes sit
at the known uncontended values ([VM t1] ggml pp128 median 122.74 vs
124.03 in bench-fair2 / 117.51 in bench-fair3; [VM t1] v12 orig-drop
pp128 median 57.18 vs 58.72 probe in engine-v12 README) and its
spreads are smallest — note its pp ratios are the *least*
engine-favorable of the three attempts, so this is not cherry-picking
a ratio.

| attempt | window (IST) | loadavg 1m start→end | state |
|---|---|---|---|
| 1 `run1-contended/` | 04:26–04:31 | 2.70→1.22 | half-speed phases; [VM t1] medians ggml 60.66/19.58, v12orig 30.43/15.22, v12rep 33.48/26.61 tok/s pp/tg — ruined, not quoted |
| **2 primary (top level)** | **04:32–04:36** | 0.71→2.53 | mostly full speed, isolated outliers (below); results in this README |
| 3 `run3-contended/` | 04:37–04:44 | 1.84→2.66 | ~1/3–1/2 speed; [VM t1] medians ggml 58.02/17.72, v12orig 28.36/13.65, v12rep 26.51/19.40 tok/s pp/tg — ruined, not quoted |

Pooled paired-median ratios over all 15 rounds/section (appendix,
contention included): [VM t1] v12orig/ggml pp 0.496, decode 0.770;
[VM t1] v12rep/ggml pp 0.450, decode 0.744; [VM t2] thr2orig/ggml
pp 0.451, decode 0.890; [VM t2] thr2rep/ggml pp 0.435, decode 0.857.

## Method (primary window)

3 contenders × 5 rounds per section, Latin-square order cycling
(each contender in each position; rounds 4–5 repeat orders 1–2),
back-to-back interleaved, same window per section:

- [VM t1] R1/R4: ggml, v12 orig-drop, v12 repack; R2/R5: v12
  orig-drop, v12 repack, ggml; R3: v12 repack, ggml, v12 orig-drop.
- [VM t2] same scheme with ggml `-t 2`, threaded2 orig-drop,
  threaded2 repack.

Exact commands:

```
# [VM t1]
taskset -c 1 ~/workspace/tools/llama.cpp-prebuilt/llama-b13368/llama-bench \
  -m ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf -p 128 -n 128 -r 1 -t 1 -ngl 0
taskset -c 1 ~/workspace/llm-rattle-tier0/engine-v12/engine_v12 \
  ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf \
  --ids "$(tr ' ' ',' < ~/workspace/llm-rattle-tier0/engine-v12/ids_pp128.txt)" \
  --gen 128 --prefill orig-drop --chunk 64   # v12orig [VM t1]
  # v12rep [VM t1]: --gen 128 --chunk 128    (default repack)
# [VM t2]
taskset -c 1,3 ~/workspace/tools/llama.cpp-prebuilt/llama-b13368/llama-bench \
  -m ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf -p 128 -n 128 -r 1 -t 2 -ngl 0
taskset -c 1,3 ~/workspace/llm-rattle-tier0/engine-threaded2/engine_threaded2 \
  ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf \
  --ids "$(tr ' ' ',' < ~/workspace/llm-rattle-tier0/engine-v12/ids_pp128.txt)" \
  --gen 128 --prefill orig-drop --chunk 64 \
  --threads 2 --spin 1000 --min-bytes 1500000   # thr2orig [VM t2]
  # thr2rep [VM t2]: --gen 128 --chunk 128 + same thread flags
```

Runner `run.py` (adapted from `../bench-fair3/run.py`; argv
`verify|t1|t2|all`, `ROUNDS` env default 5; per-run loadavg +
`/proc/stat` pinned-cpu/all-cpu steal), raw logs
`run_<section>_r<round>p<pos>_<name>.txt` + `run_verify_*.txt`,
parsed `results.json`, `summary.txt`, `run.log`. ggml = prebuilt
b13368 `7b923e60a`, CPU backend `libggml-cpu-zen4.so`
(AVX-512/VNNI class), llama-bench defaults otherwise (warmup on,
batch 2048/ubatch 512, fa auto, repack default). Engine = portable
SIMD, no AVX-512/VNNI/asm; pp128 prefill + gen128 (127 decode steps,
ctx 128–254).

## Correctness (unchanged vs v12 known values)

Verify section [VM t1], all PASS in primary window (and gen_sha
identical in attempts 1/3; attempt-1 `verify_pass=false` in its
results.json is only a checksum string-format mismatch,
`-1477719662488382.5` expected vs `-1477719662488382.5000000000`
printed — numerically identical):

- Q1 "What is the capital of France?" gen32, orig-drop and repack
  [VM t1]: gen ids `785,6722,315,9625,374,3070,59604,334,13,151645`,
  gen_sha `1b5d1aac0789` — identical to engine-v12 README.
- pp128 gen128 `--attn w --debug`, orig-drop and repack [VM t1]:
  checksum `-1477719662488382.5000000000`, gen_sha `dec864eb86fb` —
  identical to engine-v12 README.
- Bench gen_sha `6f9867799d6f` in all 20 engine runs [VM t1]+[VM t2]
  (gen_n=128, fallback=0, all rc=0).

## Results [VM t1], tok/s (primary window, median of 5)

| contender [VM t1] | pp128 runs (by round) | pp128 median (best) | decode/tg128 runs | decode median (best) |
|---|---|---:|---|---:|
| ggml prebuilt b13368 [VM t1] | 122.74, 90.90, 119.31, 123.76, 123.90 | **122.74 (123.90)** | 39.94, 27.56, 38.69, 39.16, 38.95 | **38.95 (39.94)** |
| v12 orig-drop chunk64 [VM t1] | 57.18, 49.36, 59.17, 58.30, 56.30 | **57.18 (59.17)** | 31.06, 27.63, 27.83, 29.72, 28.30 | **28.30 (31.06)** |
| v12 repack chunk128 [VM t1] | 49.56, 49.68, 37.09, 42.56, 51.87 | **49.56 (51.87)** | 28.76, 28.98, 19.02, 26.26, 27.61 | **27.61 (28.98)** |

Ratios [VM t1] (median ratio; paired per-round median in parens):

- v12 orig-drop / ggml [VM t1]: pp128 **0.466×** (paired 0.471;
  rounds 0.466/0.543/0.496/0.471/0.454), decode **0.727×** (paired
  0.759; 0.778/1.003/0.719/0.759/0.727). I.e. ggml leads pp128
  2.15×, decode 1.38× [VM t1] (median ratios).
- v12 repack / ggml [VM t1]: pp128 **0.404×** (paired 0.404;
  0.404/0.547/0.311/0.344/0.419), decode **0.709×** (paired 0.709;
  0.720/1.052/0.492/0.671/0.709). I.e. ggml leads pp128 2.48×,
  decode 1.41× [VM t1] (median ratios).
- v12 orig-drop / v12 repack [VM t1]: pp128 **1.154×**, decode
  **1.025×** (peak RSS ~873k KiB orig-drop vs ~514k KiB repack
  [VM t1]).

Trajectory vs `../bench-fair3` (v11, [VM t1], earlier window — not
paired): orig pp ratio 0.458→0.466, decode 0.762→0.727 (paired
0.744→0.759); repack pp 0.391→0.404, decode 0.720→0.709. Consistent
with v12's prefill-only change (+7.6% orig / +10.6% repack paired vs
v11 in engine-v12 README; ggml absolutes also rose this window,
[VM t1] pp128 median 117.51→122.74, tg128 37.74→38.95, absorbing
part of it in ratio terms). Decode untouched by v12; decode ratio
movement is window noise.

## Results [VM t2], tok/s (primary window, median of 5)

| contender [VM t2] | pp128 runs (by round) | pp128 median (best) | decode/tg128 runs | decode median (best) |
|---|---|---:|---|---:|
| ggml prebuilt b13368 `-t 2` [VM t2] | 150.14, 176.99, 168.96, 146.46, 175.96 | **168.96 (176.99)** | 30.41, 42.84, 43.20, 40.38, 43.77 | **42.84 (43.77)** |
| threaded2 orig-drop chunk64 [VM t2] | 79.59, 76.91, 79.54, 78.53, 79.08 | **79.08 (79.59)** | 40.28, 37.14, 39.37, 36.44, 29.92 | **37.14 (40.28)** |
| threaded2 repack chunk128 [VM t2] | 72.77, 70.10, 78.55, 67.28, 70.29 | **70.29 (78.55)** | 38.64, 38.89, 36.26, 30.38, 31.61 | **36.26 (38.89)** |

Ratios [VM t2] (median ratio; paired per-round median in parens):

- threaded2 orig-drop / ggml [VM t2]: pp128 **0.468×** (paired
  0.471; rounds 0.530/0.435/0.471/0.536/0.449), decode **0.867×**
  (paired 0.902; 1.325/0.867/0.911/0.902/0.684). I.e. ggml leads
  pp128 2.14×, decode 1.15× [VM t2] (median ratios).
- threaded2 repack / ggml [VM t2]: pp128 **0.416×** (paired 0.459;
  0.485/0.396/0.465/0.459/0.400), decode **0.846×** (paired 0.839;
  1.271/0.908/0.839/0.752/0.722). I.e. ggml leads pp128 2.40×,
  decode 1.18× [VM t2] (median ratios).
- threaded2 orig-drop / threaded2 repack [VM t2]: pp128 **1.125×**,
  decode **1.024×** (peak RSS ~873k KiB orig-drop vs ~514k KiB
  repack [VM t2]).

## Load / steal caveat (primary window)

Loadavg (1m) 0.71 at start → 0.82–2.03 during [VM t1] → 1.81–2.72
during [VM t2] → 2.53 at end (sibling agents active throughout).
Steal: [VM t1] cpu1 0.48–2.27% of elapsed jiffies per run (all-cpu
0.28–0.97%); [VM t2] cpu1 0.44–1.70%, cpu3 0.45–2.24% (all-cpu
0.26–1.12%). Steal does not explain the outliers — the binding
constraint is the shared ~1.5-CPU quota (throttled time is not
steal). Named outliers in the primary window, kept in all medians:
[VM t1] round 2 ggml slow (pp128 90.90, tg128 27.56 — inflates that
round's paired decode ratios above 1.0), [VM t1] round 3 v12 repack
slow (pp128 37.09, decode 19.02); [VM t2] round 1 ggml tg128 slow
(30.41 — inflates paired decode ratios to 1.27–1.32), [VM t2]
rounds 4–5 engine decode dip (~30–32 vs 36–40 tok/s). Spreads
(max−min)/median: [VM t1] pp128 17–30%, decode 12–36%; [VM t2]
pp128 3–18%, decode 24–31% — each driven by the named single
outliers; medians of 5 are robust to them, paired medians likewise,
but individual paired rounds are not. Quote median ratios (or
paired medians) with the [VM t1]/[VM t2] label; do not quote
best-of or single rounds. Rerun in a quiet window to pin absolutes
tighter; attempts 1/3 show absolutes can collapse 2–3× under quota
contention while pooled paired ratios stay within ~0.03–0.05 of the
primary window's.

## Fairness caveats (read before quoting)

1. **Decode context differs**: llama-bench tg128 runs at depth 0
   (ctx ~0–127) [VM t1] and [VM t2]; engine decode is 127 steps at
   ctx 128–254 after its pp128. Engine decode is handicapped vs
   tg128 (longer attention); pp128 is like-for-like.
2. **ISA differs**: ggml prebuilt uses the zen4 backend
   (AVX-512/VNNI/BF16 available on this EPYC) [VM t1]/[VM t2];
   engine-v12/threaded2 are portable SIMD only. This is the
   north-star gap as-is, not an ISA-matched comparison.
3. **Threading/quota [VM t2]**: 2 threads pinned to cpu1,3 under a
   ~1.5-CPU shared quota — [VM t2] scaling here is quota-capped for
   both sides and does not extrapolate to unquota'd hardware.
4. Engine load+repack excluded from tok/s ([VM t1] load_s
   1.25–1.94 s, repack_s 1.03–1.60 s; [VM t2] load_s 1.26–1.86 s,
   repack_s 1.03–1.55 s), as model load is excluded from llama-bench
   tok/s. Engine peak RSS ~873k KiB orig-drop / ~514k KiB repack
   [VM t1]/[VM t2] vs ggml mmap of the 372.65 MiB file.

## Files

- `run.py` — runner (verify/t1/t2/all, ROUNDS env)
- `run_verify_*.txt`, `run_t1_r*_*.txt`, `run_t2_r*_*.txt` — raw
  logs, primary window (command line is first line of each)
- `results.json`, `summary.txt`, `run.log` — parsed primary window
- `run1-contended/`, `run3-contended/` — full raw logs + results for
  the two contention-ruined attempts (same file layout)
