# bench-fair — interleaved engine-repack vs ggml (2026-12-26)

Machine: **VM (AMD EPYC 9D64, 4 vCPU)**. Every number below is
**[VM t1]** unless marked **[VM t4]**. Model (same file all engines):
`~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`
sha256 `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`.
Window 22:50:31–22:52:19 UTC (00:50–00:52 IST), 11 runs, all rc=0.
No Colab, nothing published.

## Method

3 rounds, Latin-square order (each engine in each position once),
same window, back-to-back:

- R1: prebuilt, engine, source
- R2: engine, source, prebuilt
- R3: source, prebuilt, engine
- then prebuilt t4 ×2

Exact commands (t1; t4 = `taskset -c 0-3 … -t 4`):

```
taskset -c 0 ~/workspace/tools/llama.cpp-prebuilt/llama-b13368/llama-bench \
  -m ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf -p 128 -n 128 -r 1 -t 1 -ngl 0
taskset -c 0 ~/workspace/llama.cpp/build-perf/bin/llama-bench \
  -m ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf -p 128 -n 128 -r 1 -t 1 -ngl 0
taskset -c 0 ~/workspace/llm-rattle-tier0/engine-repack/engine_repack \
  ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf \
  "$(tr ' ' ',' < ~/workspace/llm-rattle-tier0/engine-repack/ids_pp128.txt)" 128
```

Runner: `run.py` (per-run loadavg + /proc/stat steal), raw logs
`run_*.txt`, parsed `results.json`, `summary.txt`, `run.log`.
Prebuilt = b13368 `7b923e60a`, CPU backend `libggml-cpu-zen4.so`
(AVX-512/VNNI class). Source = build 13621 `2d190d496`,
`GGML_NATIVE=ON`, Release. Engine = portable SIMD, no
AVX-512/VNNI/asm (per engine-repack README). llama-bench defaults
otherwise (warmup on, batch 2048/ubatch 512, fa auto, repack
default). Engine checksum identical all 3 runs
(`-1477719662488382.5`); decode_steps=127.

## Results [VM t1], tok/s

| engine | pp128 runs | pp128 median (best) | tg/decode runs | tg median (best) |
|---|---|---|---|---|
| ggml prebuilt b13368 | 117.73, 121.98, 113.50 | **117.73 (121.98)** | 39.68, 37.30, 39.23 | **39.23 (39.68)** |
| ggml source 13621 | 109.36, 105.31, 114.36 | **109.36 (114.36)** | 35.14, 34.67, 38.11 | **35.14 (38.11)** |
| engine-repack | 34.24, 33.71, 34.92 | **34.24 (34.92)** | 21.16, 21.70, 21.46 | **21.46 (21.70)** |

Ratios (medians) [VM t1]: engine pp128 = **0.29× prebuilt,
0.31× source**; engine decode = **0.55× prebuilt, 0.61× source**.
Prebuilt = 1.08× source pp128, 1.12× source tg128 [VM t1].

Prebuilt **[VM t4]**: pp128 93.19 / 80.10 (median 86.64),
tg128 13.96 / 9.85 (median 11.91) — *slower than [VM t1]* with
wide spread; consistent with a shared-CPU quota/contention on
this VM, not usable as thread scaling.

## Load / steal caveat

Loadavg (1m) 0.90→1.29 across the t1 window, 0.76 at end.
cpu0 steal 0.60–1.71% of elapsed jiffies per t1 run
(all-cpu steal 0.74% on both t4 runs). Spreads are tight
(engine tg ±~1.3%, ggml tg ±~3–5%), so this window was quiet —
but it is still a shared VM: absolute numbers can shift with
host contention, ratios from this interleaved window are the
trustworthy part.

## Fairness caveats (read before quoting)

1. **Decode context differs**: llama-bench tg128 runs at depth 0
   (ctx ~0–127); engine decode is 127 steps at ctx 128–254 after
   its pp128, and includes per-step top5+checksum bench overhead.
   Engine decode is handicapped vs tg128; pp128 is like-for-like.
2. **ISA differs**: ggml prebuilt uses the zen4 backend
   (AVX-512/VNNI/BF16 available on this EPYC), source is
   native-built; engine-repack is portable SIMD only.
3. **Earlier ggml numbers do not reproduce**: OVERNIGHT notes
   [VM t1] prebuilt pp128 27.50±10.86 / tg128 7.30 and source
   pp128 61.19 / tg128 16.17 — 2–5× slower than this window,
   while engine-repack reproduces (pp128 34.2 vs 35.7 earlier;
   decode 21.5 here at ctx128+ vs 25.5 earlier at ctx42+, the
   gap expected from longer attention + top5). The earlier
   ggml window was evidently heavily contended (note its huge
   ±); "engine beats ggml decode" from that window is **not**
   supported same-window. In this fair window ggml leads both
   pp128 (~3.4×) and decode (~1.8×) [VM t1].
4. Engine load+repack 1.39–1.97 s [VM t1] (repack 0.95–1.52 s)
   is excluded from its tok/s, as model load is excluded from
   llama-bench tok/s; engine RSS ~884 MB (orig arena + repacked)
   vs ggml mmap of the 373 MiB file.
