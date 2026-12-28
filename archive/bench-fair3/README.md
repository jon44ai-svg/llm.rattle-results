# bench-fair3 — interleaved engine-v11 vs ggml prebuilt (2026-12-27)

Machine: **VM (AMD EPYC 9D64, AVX-512, 4 vCPU), single thread
`taskset -c 1` [VM t1]** (same CPU as engine-v11's own bench).
Model (same file all runs):
`~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`
sha256 `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`.
Engine binary sha256
`4347f233d9e5b7facdc435ff4e37bd075837450e384ad1e8006a22f100f5ec0f`.
Window 01:24:50–01:26:06 UTC (03:24–03:26 IST), 9 runs, all rc=0.
No Colab, nothing published.

## Method

3 contenders × 3 rounds, Latin-square order (each in each
position once), back-to-back, same window:

- R1: ggml, v11 orig-drop, v11 repack
- R2: v11 orig-drop, v11 repack, ggml
- R3: v11 repack, ggml, v11 orig-drop

Exact commands [VM t1] (v11 configs = `../engine-v11/bench.py`
v11orig/v11rep exactly):

```
taskset -c 1 ~/workspace/tools/llama.cpp-prebuilt/llama-b13368/llama-bench \
  -m ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf -p 128 -n 128 -r 1 -t 1 -ngl 0
taskset -c 1 ~/workspace/llm-rattle-tier0/engine-v11/engine_v11 \
  ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf \
  --ids "$(tr ' ' ',' < ~/workspace/llm-rattle-tier0/engine-v11/ids_pp128.txt)" \
  --gen 128 --prefill orig-drop --chunk 64   # v11orig
  # v11rep: --gen 128 --chunk 128           (default repack)
```

Runner `run.py` (per-run loadavg + `/proc/stat` cpu1/all-cpu
steal), raw logs `run_r<round>p<pos>_<name>.txt`, parsed
`results.json`, `summary.txt`, `run.log`. ggml = prebuilt b13368
`7b923e60a`, CPU backend `libggml-cpu-zen4.so` (AVX-512/VNNI
class), llama-bench defaults otherwise (warmup on, batch
2048/ubatch 512, fa auto, repack default). Engine = v11 portable
SIMD, no AVX-512/VNNI/asm; pp128 prefill + gen128 (127 decode
steps, ctx 128–254). Engine `gen_sha=6f9867799d6f` in all 6 runs
(= v11 bench value), gen_n=128, fallback=0.

## Results [VM t1], tok/s

| contender | pp128 runs (by round) | pp128 median (best) | tg/decode runs | tg median (best) |
|---|---|---:|---|---:|
| ggml prebuilt b13368 | 116.12, 117.51, 119.49 | **117.51 (119.49)** | 36.08, 38.65, 37.74 | **37.74 (38.65)** |
| v11 orig-drop chunk64 | 52.37, 53.86, 55.42 | **53.86 (55.42)** | 26.44, 28.75, 29.47 | **28.75 (29.47)** |
| v11 repack chunk128 | 46.74, 45.82, 45.97 | **45.97 (46.74)** | 26.74, 27.41, 27.18 | **27.18 (27.41)** |

Ratios [VM t1] (median ratio; paired per-round median in parens):

- v11 orig-drop / ggml: pp128 **0.458×** (paired 0.458;
  rounds 0.451/0.458/0.464), decode **0.762×** (paired 0.744;
  0.733/0.744/0.781). I.e. ggml leads pp128 2.18×, decode 1.31×.
- v11 repack / ggml: pp128 **0.391×** (paired 0.390;
  0.403/0.390/0.385), decode **0.720×** (paired 0.720;
  0.741/0.709/0.720). I.e. ggml leads pp128 2.56×, decode 1.39×.
- v11 orig-drop / v11 repack: pp128 **1.172×**, decode **1.058×**
  (orig-drop peak RSS ~873k KiB vs repack ~514k KiB).

Trajectory vs `../bench-fair2` (v7, cpu3, earlier window — not
paired, different CPU/window/chunk): orig pp ratio 0.390→0.458,
decode 0.727→0.762; repack pp 0.318→0.391, decode 0.714→0.720.

## Load / steal caveat

Loadavg (1m) 0.65 at start → 1.44 before R3 → 1.36 at end
(sibling agents active). cpu1 steal 0.61–2.31% of elapsed
jiffies per run (all-cpu 0.35–0.89%). Absolutes here sit below
engine-v11's own bench medians (orig ~55–56 pp / repack ~48–49
pp / decode ~29–31) and ggml pp128 117.51 vs 124.03 in
bench-fair2 — this window was slower for everyone; the
interleaved ratios are the trustworthy part, absolutes are
phase-dependent. Spreads: pp128 ±~1.4% ggml, ±~2.8% orig,
±~1.0% repack; decode ±~3.4% ggml, ±~5.3% orig, ±~1.2% repack
(orig decode median ratio 0.762 vs paired 0.744 — quote the
paired figure if one number is needed). First ggml run wall
8.23 s vs 6.50/6.48 s later (cold page cache/load); load is
excluded from tok/s on both sides.

## Fairness caveats (read before quoting)

1. **Decode context differs**: llama-bench tg128 runs at depth 0
   (ctx ~0–127); engine decode is 127 steps at ctx 128–254 after
   its pp128. Engine decode is handicapped vs tg128 (longer
   attention); pp128 is like-for-like.
2. **ISA differs**: ggml prebuilt uses the zen4 backend
   (AVX-512/VNNI/BF16 available on this EPYC); engine-v11 is
   portable SIMD only. This is the north-star gap as-is, not an
   ISA-matched comparison.
3. Engine load+repack excluded from tok/s (load_s 1.21–2.45 s,
   repack_s 0.98–2.03 s [VM t1]), as model load is excluded from
   llama-bench tok/s. Engine peak RSS ~873k KiB orig-drop /
   ~514k KiB repack vs ggml mmap of the 372.65 MiB file.
