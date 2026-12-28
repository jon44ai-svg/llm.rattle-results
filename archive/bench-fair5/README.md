# bench-fair5 — final fair same-window bench: engine-v17 vs ggml [VM t1] (2026-12-27)

Machine: **VM (AMD EPYC 9D64, AVX-512, 4 vCPU presented, ~1.5-CPU
shared quota)**. Every number below is **[VM t1]**: single thread,
all contenders pinned `taskset -c 3` (cpu3 chosen for this bench;
bench-fair4 used cpu1 — absolutes across benches are not paired).
Window 05:53:43–05:56:09 IST (03:53:43–03:56:09 UTC), one attempt,
no reruns. No Colab, nothing published.

Model (same file all runs):
`~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf` (Qwen3-0.6B Q4_K_M)
sha256 `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`.
Engine-v17 (`~/workspace/llm-rattle-tier0/engine-v17/engine_v17`,
v15 + pair_fused decode attn + think mask) sha256
`fbfcc9751d30e0ec2b51b0035d977ec22287ee5802e29a636f3452f76adb105f`.
ggml = llama.cpp prebuilt b13368 `7b923e60a`, CPU backend
`libggml-cpu-zen4.so` (AVX-512/VNNI class).

## Verdict [VM t1]

**North star not reached: ggml still leads.** Best engine config
(v17 orig-drop) is **52.8% of ggml pp128 and 75.1% of ggml
decode/tg128 [VM t1]** (median ratios; paired medians 53.0% /
76.7%). I.e. ggml leads pp128 **1.89×** and decode **1.33×
[VM t1]**. Vs bench-fair4 v12 orig-drop (46.6% pp / 72.7% decode
[VM t1], different window, cpu1): ratios improved +6.2 pp-points
prefill, +2.4 decode-points — but v17's own change is decode-only,
so the prefill gain must come from intervening versions (v13–v15)
and/or window/CPU differences, not from pair_fused decode attn.
ggml absolutes were near-identical across the two windows
(pp128 median 122.74→122.01, tg128 38.95→37.89 tok/s [VM t1]),
while v17 orig-drop absolutes rose (pp128 57.18→64.39, decode
28.30→28.45 tok/s [VM t1]) and v17 repack likewise (pp128
49.56→57.29, decode 27.61→28.22 tok/s [VM t1]).

## Results [VM t1], tok/s (median of 5 interleaved rounds)

| contender [VM t1] | pp128 runs (by round) | pp128 median (range) | decode/tg128 runs | decode median (range) |
|---|---|---:|---|---:|
| ggml prebuilt b13368 [VM t1] | 122.01, 121.41, 124.41, 123.41, 111.64 | **122.01 (111.64–124.41)** | 37.30, 37.89, 40.61, 38.38, 36.78 | **37.89 (36.78–40.61)** |
| v17 orig-drop chunk64 [VM t1] | 61.63, 64.39, 65.67, 66.41, 59.69 | **64.39 (59.69–66.41)** | 29.87, 29.41, 28.09, 28.45, 28.20 | **28.45 (28.09–29.87)** |
| v17 repack chunk128 [VM t1] | 55.97, 57.29, 59.36, 58.50, 53.72 | **57.29 (53.72–59.36)** | 27.41, 30.54, 30.00, 28.22, 24.09 | **28.22 (24.09–30.54)** |

Ratios v17/ggml [VM t1] (median ratio; paired per-round median and
per-round paired ratios in parens):

- v17 orig-drop / ggml [VM t1]: pp128 **0.528×** (paired 0.530;
  rounds 0.505/0.530/0.528/0.538/0.535), decode **0.751×**
  (paired 0.767; 0.801/0.776/0.692/0.741/0.767). ggml leads
  pp128 1.89×, decode 1.33× [VM t1].
- v17 repack / ggml [VM t1]: pp128 **0.470×** (paired 0.474;
  0.459/0.472/0.477/0.474/0.481), decode **0.745×** (paired
  0.735; 0.735/0.806/0.739/0.735/0.655). ggml leads pp128
  2.13×, decode 1.34× [VM t1].
- v17 orig-drop / v17 repack [VM t1]: pp128 **1.124×**, decode
  **1.008×** (peak RSS median 872,888 KiB orig-drop vs 513,912
  KiB repack [VM t1]; ranges 872,804–872,892 / 513,908–513,916).

Spreads (max−min)/median [VM t1]: pp128 9.8–10.5% all contenders;
decode ggml 10.1%, v17 orig-drop 6.3%, v17 repack 22.9% (round-5
dip, below). Quote median or paired-median ratios with the
[VM t1] label; do not quote best-of or single rounds.

## Method

Adapted from `../bench-fair4/run.py` (t1 section only; cpu3 instead
of cpu1; v17 instead of v12; no t2 section). 3 contenders × 5
rounds, Latin-square order rotating each round (R1/R4: ggml,
v17orig, v17rep; R2/R5: v17orig, v17rep, ggml; R3: v17rep, ggml,
v17orig), back-to-back interleaved in one window. Per run:
loadavg before/after, `/proc/stat` steal delta for cpu3 + all-cpu.
Verify section ran first on cpu3 [VM t1] (not part of ratios).

Exact commands:

```
taskset -c 3 ~/workspace/tools/llama.cpp-prebuilt/llama-b13368/llama-bench \
  -m ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf -p 128 -n 128 -r 1 -t 1 -ngl 0
taskset -c 3 ~/workspace/llm-rattle-tier0/engine-v17/engine_v17 \
  ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf \
  --ids "$(tr ' ' ',' < ~/workspace/llm-rattle-tier0/engine-v17/ids_pp128.txt)" \
  --gen 128 --prefill orig-drop --chunk 64   # v17orig [VM t1]
  # v17rep [VM t1]: --gen 128 --chunk 128    (default repack)
```

(llama-bench defaults otherwise: warmup on, batch 2048/ubatch 512,
fa auto, repack default. Engine: pp128 prefill + gen128 = 127
decode steps at ctx 128–254.)

## Correctness [VM t1]

- Bench gen_sha **`6f9867799d6f` in all 10 engine runs [VM t1]**
  (gen_n=128, fallback=0, all rc=0) — bit-identical generation as
  required for v17.
- Verify [VM t1], all PASS: Q1 "What is the capital of France?"
  gen32 orig-drop + repack gen_sha `1b5d1aac0789`; pp128 gen128
  `--attn w --debug` orig-drop + repack checksum
  `-1477719662488382.5000000000`, gen_sha `dec864eb86fb`.

## Load / contention disclosure [VM t1]

Loadavg 1m: 0.25 at start → 0.57–0.63 in round 1, rising to
1.05–1.19 by round 5 → 1.15 at end (5m/15m 0.92/0.95). Steal on
cpu3: 0.84–2.28% of elapsed jiffies in rounds 1–4 [VM t1].
**Round 5 was mildly contended**: cpu3 steal 2.01% (v17orig),
6.87% (v17rep), 5.88% (ggml) [VM t1]; v17rep decode dipped to
24.09 and ggml pp128 to 111.64 tok/s [VM t1]. Round 5 is kept in
all headline medians (nothing dropped). Sensitivity, excluding
round 5 only: median ratios v17orig/ggml pp 0.530, decode 0.759;
v17rep/ggml pp 0.472, decode 0.763 [VM t1] — headline conclusions
unchanged. Unlike bench-fair4, no half-speed quota-collapse phase
occurred; absolutes sit at known uncontended values throughout.

## Fairness caveats (read before quoting)

1. **Decode context differs**: llama-bench tg128 runs at depth 0
   (ctx ~0–127) [VM t1]; engine decode is 127 steps at ctx
   128–254 after its pp128. Engine decode is handicapped vs tg128
   (longer attention); pp128 is like-for-like.
2. **ISA differs**: ggml prebuilt uses the zen4 backend
   (AVX-512/VNNI/BF16 available on this EPYC) [VM t1]; engine-v17
   is portable SIMD only. This is the north-star gap as-is, not an
   ISA-matched comparison.
3. **VM steal / shared quota**: ~1.5-CPU shared quota; throttled
   time is not steal, so steal% understates contention. Round 5
   shows the effect; medians of 5 + paired medians are robust to
   it, individual rounds are not.
4. Engine load+repack excluded from tok/s [VM t1] (load_s
   1.36–1.76 s, repack_s 1.07–1.31 s across engine runs), as model
   load is excluded from llama-bench tok/s. Engine peak RSS
   ~873k KiB orig-drop / ~514k KiB repack [VM t1] vs ggml mmap of
   the 372.65 MiB file.

## Files

- `run.py` — runner (verify|t1|all, ROUNDS env default 5)
- `run_verify_*.txt`, `run_t1_r*_*.txt` — raw logs (command line is
  first line of each)
- `results.json` — meta + verify + per-run parsed values (pp/tg,
  gen_sha, fallback, RSS, loadavg, steal) + summary
- `summary.txt`, `run.log` — parsed summary / full runner output
