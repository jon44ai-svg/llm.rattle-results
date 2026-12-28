# bench-fair2 — interleaved engine-v7 vs ggml prebuilt (2026-12-27)

Machine: **VM (AMD EPYC 9D64, AVX-512, 4 vCPU), single thread
`taskset -c 3` [VM t1]** (same CPU as engine-v7's own bench).
Model (same file all runs):
`~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`
sha256 `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`.
Window 00:25:30–00:26:50 UTC (02:25–02:26 IST), 9 runs, all rc=0.
No Colab, nothing published.

## Method

3 contenders × 3 rounds, Latin-square order (each in each
position once), back-to-back, same window:

- R1: ggml, v7 orig-drop, v7 repack
- R2: v7 orig-drop, v7 repack, ggml
- R3: v7 repack, ggml, v7 orig-drop

Exact commands [VM t1]:

```
taskset -c 3 ~/workspace/tools/llama.cpp-prebuilt/llama-b13368/llama-bench \
  -m ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf -p 128 -n 128 -r 1 -t 1 -ngl 0
taskset -c 3 ~/workspace/llm-rattle-tier0/engine-v7/engine_v7 \
  ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf \
  --ids "$(tr ' ' ',' < ~/workspace/llm-rattle-tier0/engine-v7/ids_pp128.txt)" \
  --gen 128 --prefill orig-drop        # or: --prefill repack
```

Runner `run.py` (per-run loadavg + `/proc/stat` cpu3/all-cpu
steal), raw logs `run_r<round>p<pos>_<name>.txt`, parsed
`results.json`, `summary.txt`, `run.log`. ggml = prebuilt b13368
`7b923e60a`, CPU backend `libggml-cpu-zen4.so` (AVX-512/VNNI
class), llama-bench defaults otherwise (warmup on, batch
2048/ubatch 512, fa auto, repack default). Engine = v7 portable
SIMD, no AVX-512/VNNI/asm; pp128 prefill + gen128 (127 decode
steps, ctx 128–254). Engine `gen_sha=6f9867799d6f` in all 6 runs
(= v7 default), gen_n=128, fallback=0. (Log-header display bug in
the first `run.py` dropped `--ids` from the printed engine
command; execution was correct and headers were rewritten to the
actual executed command, `run.py` fixed.)

## Results [VM t1], tok/s

| contender | pp128 runs (by round) | pp128 median (best) | tg/decode runs | tg median (best) |
|---|---|---:|---|---:|
| ggml prebuilt b13368 | 120.90, 124.64, 124.03 | **124.03 (124.64)** | 38.65, 38.55, 40.33 | **38.65 (40.33)** |
| v7 orig-drop | 46.90, 49.23, 48.35 | **48.35 (49.23)** | 27.33, 28.09, 29.53 | **28.09 (29.53)** |
| v7 repack | 39.10, 39.42, 39.55 | **39.42 (39.55)** | 27.61, 28.33, 27.30 | **27.61 (28.33)** |

Ratios [VM t1] (median ratio; paired per-round median in parens):

- v7 orig-drop / ggml: pp128 **0.390×** (paired 0.390;
  rounds 0.388/0.395/0.390), decode **0.727×** (paired 0.729;
  0.707/0.729/0.732). I.e. ggml leads pp128 2.57×, decode 1.38×.
- v7 repack / ggml: pp128 **0.318×** (paired 0.319;
  0.323/0.316/0.319), decode **0.714×** (paired 0.714;
  0.714/0.735/0.677). I.e. ggml leads pp128 3.15×, decode 1.40×.
- v7 orig-drop / v7 repack: pp128 **1.227×**, decode **1.017×**
  (orig-drop peak RSS ~870k KiB vs repack ~514k KiB).

Context: this window is quieter than engine-v7's own bench
(orig-drop median there 45.9 pp / 27.8 decode, loadavg ~0.9–2.3);
here orig-drop 48.35/28.09 and ggml pp128 124.03 vs 117.73 in
`../bench-fair` (tg 38.65 vs 39.23 there). Vs bench-fair's
engine-repack (0.29× pp / 0.55× decode of ggml), v7 orig-drop
closes to 0.39× / 0.73× [VM t1] — different engine versions and
windows, so treat as trajectory, not a paired delta.

## Load / steal caveat

Loadavg (1m) 0.80 at start → 0.97 before the last run → 1.06 at
end. cpu3 steal 0.33–1.88% of elapsed jiffies per run (all-cpu
0.17–0.70%). Spreads are tight (pp128 ±~1.5% ggml, ±~2.4%
orig-drop, ±~0.6% repack; decode ±~2–4%), so this window was
quiet — but it is still a shared VM: absolute numbers shift with
host contention, the interleaved ratios are the trustworthy part.
First ggml run wall 12.24 s vs 6.37/6.05 s later (cold page
cache/load); its pp128 120.90 is the ggml min but within 3% of
median, and load is excluded from tok/s on both sides.

## Fairness caveats (read before quoting)

1. **Decode context differs**: llama-bench tg128 runs at depth 0
   (ctx ~0–127); engine decode is 127 steps at ctx 128–254 after
   its pp128. Engine decode is handicapped vs tg128 (longer
   attention); pp128 is like-for-like.
2. **ISA differs**: ggml prebuilt uses the zen4 backend
   (AVX-512/VNNI/BF16 available on this EPYC); engine-v7 is
   portable SIMD only. This is the north-star gap as-is, not an
   ISA-matched comparison.
3. Engine load+repack excluded from tok/s (load_s 1.28–2.07 s,
   repack_s 1.04–1.70 s [VM t1]), as model load is excluded from
   llama-bench tok/s. Engine peak RSS ~870k KiB orig-drop /
   ~514k KiB repack vs ggml mmap of the 372.65 MiB file.
