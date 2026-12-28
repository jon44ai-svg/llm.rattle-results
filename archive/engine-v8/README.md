# engine-v8 — v7 + prefill `--chunk 32|64|128` (2026-12-27)

Machine/threads: **VM (AMD EPYC 9D64, AVX-512, 4 vCPU), single
thread `taskset -c 3` [VM t1]**, unproved Rattle build, real
`Qwen3-0.6B-Q4_K_M.gguf` (H=1024 L=28 NQ=16 NKV=8 D=128).
Derived from `../engine-v7/engine.rt` by anchor-asserted
`transform.py` (run by `build.sh`, ~4.4 s; diff vs v7 is 135
lines, 5,759 vs 5,730). No Colab,
nothing published, nothing edited outside this dir.

Run: `bash build.sh && taskset -c 3 ./engine_v8
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf --prompt "What is the
capital of France?" --gen 32` (add `--prefill orig-drop` for the
fastest prefill, `--chunk N` to override); bench:
`python3 bench.py` (all contenders, gen16) or
`python3 bench.py orig|rep` (focused, gen1, more rounds);
bit-identical check: `python3 check.py`.

## What changed vs v7 (prefill chunk plumbing only)

`--chunk 32|64|128` sets the **max** prefill chunk; default is
auto — **64 orig-drop / 128 repack** (the bench winners below);
32 reproduces v7 chunking. Buffers are allocated at the max, but
each chunk runs `t_count = ceil(n/32)*32` lanes (n = actual
tokens), so the tail chunk shrinks instead of padding to the
full chunk: pad lanes never exceed v7's chunk-32 padding (e.g.
Q1's 40-token prompt runs one `n=40 t=64` chunk at chunk 64 and
128 alike; a 129-token prompt at chunk 128 runs 128 + `n=1 t=32`,
not 128 + 128). No kernel changes were needed: every matmat
kernel (orig n4-Q4/tlane-Q4/tlane-Q6, repack n4-Q4/tlane-Q6)
already loops `c < t_count/32` over 32-token SIMD subchunks with
the per-(row-tile,block) weight unpack (orig) / repacked-layout
transpose (repack) outside that loop, so a bigger chunk
amortizes unpack/transpose over 64/128 tokens; prefill attention
already takes `n` and reads causal KV, so it just gets a larger
n with identical per-token arithmetic/order. Also: prefill
RMSNorm loops shrink `chunk_t -> n` (pad lanes were computed
then discarded by `quantize_repack`), xc zeroing shrinks to
`t_count*h`, chunk log gains `t=<lanes>`, banner is
`v8 attn=... chunk=N`. Decode (r64-nib-x16-u4 Q4, r32-i8 Q6),
attention kernels, norms, RoPE, sampler, load/repack untouched.
Bad values are rejected (`--chunk 48` → `error: bad --chunk "48"
(32|64|128)`, rc=1).

## Correctness / ids (bit-identical to v7 at every chunk)

`python3 check.py` → **CHECK PASS** (6 pairs, volatile
timing/rss/chunk/step/quant/banner lines stripped, rest diffed
vs stored v7 logs):

- **Q1 Paris** at default (auto 128 repack), `--chunk 32/64/128`,
  and orig-drop default (auto 64): "The capital of France is
  **Paris**.", gen ids `785,6722,315,9625,374,3070,59604,334,13,
  151645` — identical to v7.
- Q1 `--chunk 128 --attn w --debug`: top5/checksum identical to
  v7 (checksum `-18227157389004.9257812500`).
- pp128 gen128 `--chunk 128 --attn w --debug`: gen ids +
  checksum `-1477719662488382.5` identical to v7w, gen_sha
  `dec864eb86fb`.
- Bench gen_sha is a single value across all contenders within
  each workload (pp128 gen16 `a029403d25f2`, pp512 gen16
  `617d918ce155`, gen1 `a4e00d7e6aa8`) — ids do not move.

## Timings [VM t1] prefill tok/s, median [range], paired vs v7

VM contention phases (other agents; decode control swung
18–30 tok/s in `bench.txt`) make absolutes phase-dependent, so
**paired per-round ratios are the claim**; the focused reruns
below were the cleanest phases. pp512 prompt is `ids_pp128.txt`
tiled ×4 (`ids_pp512.txt`, timing-only).

Orig-drop (`bench_orig.txt`, gen1, pp128 6 rounds / pp512 4):

| | pp128 | paired | pp512 | paired | peak RSS pp128 |
|---|---:|---:|---:|---:|---:|
| v7 (chunk32) | 48.36 [46.4–49.5] | 1.000 | 43.81 [43.1–43.9] | 1.000 | 869k KiB |
| **v8 chunk64** | **49.69** [46.7–51.5] | **1.035** | **45.06** [44.4–45.8] | **1.028** | 871k KiB |
| v8 chunk128 | 47.65 [46.2–48.7] | 0.991 | 43.86 [43.0–44.3] | 1.001 | 876k KiB |

Repack (`bench_rep.txt` pp128 gen1 6 rounds; pp512 from
`bench.txt` gen16 3 rounds — `bench_rep.txt` pp512 hit a
loadavg-5.3 phase, absolutes unusable, paired chunk128 median
there was 1.120, consistent):

| | pp128 | paired | pp512 | paired | peak RSS pp128 |
|---|---:|---:|---:|---:|---:|
| v7 (chunk32) | 39.48 [39.0–40.3] | 1.000 | 34.64 [33.5–35.1] | 1.000 | 487k KiB |
| v8 chunk64 | 43.91 [42.9–44.7] | 1.112 | 37.39 [37.4–38.3] | 1.079 | 490k KiB |
| **v8 chunk128** | **44.36** [44.2–45.4] | **1.129** | **38.79** [37.4–39.4] | **1.106** | 494k KiB |

- **Orig-drop: chunk64 +3.5% pp128 / +2.8% pp512; chunk128
  ~0%** (unpack amortization is eaten by ActsT `col*T` / out
  `row*T` stride cache cost at T=128 — hypothesis, not
  profiled). Headline pp128 orig-drop: 48.4 → **49.7 tok/s**.
- **Repack: chunk128 +12.9% pp128 / +10.6% pp512**, chunk64
  close behind; every pp128 round paired ≥1.097. The repacked
  layout transpose (16 KiB per row-group/block) dominates, so
  amortization wins all the way to 128. Repack pp128 39.5 →
  44.4 tok/s, still below orig-drop chunk64 at ~384 MB more RSS.
- pp512 gains are slightly smaller than pp128 (attention share
  grows, chunk size doesn't change attention work/order).
- RSS cost of bigger buffers is small: +2.4 MB chunk64 / +7 MB
  chunk128 orig-drop, +2.4/+6.9 MB repack (pp128 gen1 peaks).
- Decode unchanged by construction (no decode code touched);
  bench decode medians were contention-dominated, not claimed.

Next candidates (not done): blocked ActsT layout
(`[block][c][col][32]`) to make orig chunk128 pay, transpose_rt
loop order at large T, chunk 256 for repack, threading.

## Files

- `engine.rt` (generated, 5,759 lines), `transform.py`,
  `build.sh`, `engine_v8`, `bench.py`, `check.py`
- `bench.txt` (all contenders gen16), `bench_orig.txt`,
  `bench_rep.txt` (focused gen1 reruns); logs
  `run_{pp128,pp512}gen16_<name>_<round>.txt`,
  `run2_{pp128,pp512}gen1_<name>_<round>.txt`
- `ids_q1.txt`, `ids_q3.txt`, `ids_pp128.txt`, `decode.py`
  (copied from engine-v7), `ids_pp512.txt` (pp128 tiled ×4)
- `run_q1_{text,chunk32,chunk64,chunk128,origdefault}.txt`,
  `run_q1_wdebug_chunk128.txt`,
  `run_pp128gen128_v8wdebug_chunk128.txt`
