# engine-v6 — v5 + SIMD prefill attention (2026-12-27)

Machine/threads: **VM (AMD EPYC 9D64, AVX-512, 4 vCPU), single
thread `taskset -c 3` [VM t1]**, unproved Rattle build, real
`Qwen3-0.6B-Q4_K_M.gguf` (H=1024 L=28 NQ=16 NKV=8 D=128, GQA
group=2). Derived from `../engine-v5/engine.rt` by
anchor-asserted `transform.py` (run by `build.sh`, ~3.6 s).
No Colab, nothing published, nothing edited outside this dir.

Run: `bash build.sh && taskset -c 3 ./engine_v6
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf --prompt "What is the
capital of France?" --gen 32`; bench: `python3 bench.py`
(pp128 gen128, 5 contenders × 3 rotating rounds; `bench.txt` =
run2, `bench_run1.txt` = run1, run logs are run2's).

## What changed vs v5 (prefill attention only)

Profile target: prefill attention 17.9%, 5.23 ms/tok (scalar in
v5; decode attention was already SIMD). Chunk stays **T=32**.
Per layer/chunk the KV-fill loop (head-norm, RoPE, KV store) now
runs for all chunk tokens first, then one attention phase over
the filled KV (causal `s <= chunk_start+t`, earlier chunks via
KV cache):

- **`--attn simd` (default)**: per query token, SIMD f32 dot
  over KV (4 accumulators × `Simd<f32,16>`, same chunking +
  `reduce_sum` order as v5 decode `attn_decode_simd`) + 8-acc
  SIMD weighted-V, scalar softmax, plain mul+add (no `mul_add`).
  **GQA share**: group==2 heads (2·kv, 2·kv+1) are computed as
  a pair, each K/V vector loaded once for both heads
  (`attn_prefill_pair`); other group sizes use the same kernels
  one head at a time (`attn_head_prefill_simd`). d!=128 falls
  back to the scalar loop.
- **`--attn w`**: exact-order scalar dot (paired heads share the
  K element load; per-dot i order unchanged) + SIMD weighted-V,
  now in **prefill and decode** ⇒ **bit-identical to v5 `--attn
  w` / v4** (see ids below).
- **`--attn exact`**: original v5 scalar prefill loop, extracted
  verbatim by `transform.py` as the fallback; decode exact as v5.
- KV-store copy SIMD when d==128 (bit-identical). Extra memory:
  second scores/probs pair, 2·cap·4 B (2 KiB at cap 256).
  Decode, matmat, norms, RoPE, sampler untouched.

## Correctness / ids

- **Q1 Paris** (`run_q1_text.txt`, default): "The capital of
  France is **Paris**.", gen ids `785,6722,315,9625,374,3070,
  59604,334,13,151645` — **identical to v5** Q1.
- **`--attn w --debug` bit-identical to v5**: Q1
  (`run_q1_wdebug.txt`) prompt_ids/top5/gen/checksum
  diff-identical to `../engine-v5/run_q1_wdebug.txt` (checksum
  `-18227157389004.9257812500`); `--attn exact --debug` also
  identical (`run_q1_exactdebug.txt`). pp128 gen128 w-debug:
  gen_sha `dec864eb86fb`, checksum `-1477719662488382.5` in all
  6 bench runs = v5w/v4. This pins paired exact dot + SIMD
  weighted-V + SIMD KV copy + fill/attention split as exact.
- **Default SIMD ids change** (prefill dot reorder, ~1e-6 rel,
  amplified by Q8_K quantize flips — same mechanism as v5
  decode SIMD): pp128 gen128 gen_sha **`6f9867799d6f`** in all
  12 default bench runs (both layouts) vs v5 default
  `03207e622a34` and w `dec864eb86fb`. First 17 gen ids identical
  to both (`198,32313,11,279,1196,374,10161,911,279,6672,1948,
  12914,323,87457,13,6771,752`), diverge at **gen17** (v6
  `1438` vs v5 `1191`); text remains coherent ("…difference
  between JavaScript and TypeScript…"). Use `--attn w` when
  exact ids matter.

## Timings [VM t1] pp128 gen128 (127 decode steps, pos 128–254)

Two interleaved bench runs, 6 runs/contender total, loadavg
~0.9–1.4 with contention spikes in both runs (ranges show them;
medians robust). Median [range]:

| | pp128 prefill | decode128 | pp ms/tok | peak RSS |
|---|---:|---:|---:|---:|
| v5 orig-drop | 41.3 [40.0–42.2] | 27.8 [26.0–28.7] | 24.24 | 870k KiB |
| **v6 orig-drop** | **48.5** [35.6–49.1] | 27.0 [19.8–28.3] | **20.63** | 870k KiB |
| v5 repack | 33.6 [20.1–35.1] | 25.1 [20.0–26.6] | 29.75 | 514k KiB |
| **v6 repack** | **39.4** [23.9–39.8] | 27.0 [17.8–28.0] | **25.38** | 514k KiB |
| v6w --debug (bit-identical) | 37.1 [32.5–37.5] | 22.9 [15.5–23.6] | 26.98 | 514k KiB |

- **Prefill: v6 orig-drop 48.5 vs v5 41.3 = +17.5%**
  (20.63 vs 24.24 ms/tok, −3.61 ms/tok); **repack 39.4 vs
  33.6 = +17.2%** (−4.37 ms/tok). Run1 medians alone:
  orig 48.9 vs 41.1, repack 39.2 vs 34.3. Consistent with
  removing most of the profiled 5.23 ms/tok scalar attention
  (residual = SIMD dot/V + scalar softmax exp + head-norm/RoPE/
  KV-store, depending on profile scope).
- **Bit-identical w prefill also gains**: 37.1 vs v5 repack
  33.6 = +10.3% (SIMD weighted-V + KV copy; scalar dot kept).
  SIMD dot is the remaining ~+6% (39.4 vs 37.1) and is the part
  that changes ids.
- **Decode unchanged by construction** (code untouched; ids
  differ after gen17): medians 27.0/27.0 v6 vs 27.8/25.1 v5
  are contention noise, best runs ~28.3–28.7 both. v6w-debug
  decode 22.9 matches v5w-debug class (exact dot + top5).
- Orig-drop remains fastest prefill (48.5) at 870k KiB peak;
  repack default 39.4 at 514k KiB. RSS unchanged vs v5 (+16 KiB
  from the scores/probs pair).

Next candidates (not done): scalar softmax exp (3.7M exps at
pp128), head-norm/RoPE/KV-fill scalar parts, t-blocked/flash
score layout reusing K across the 32 query tokens, larger chunk.

## Files

- `engine.rt` (generated, 5,692 lines), `transform.py`,
  `build.sh`, `engine_v6`, `bench.py`, `bench.txt`,
  `bench_run1.txt`
- `ids_q1.txt`, `ids_q3.txt`, `ids_pp128.txt`, `decode.py`
  (copied from engine-v5)
- `run_q1_{text,wdebug,exactdebug}.txt`
- `run_pp128gen128_{v5origdrop,v6origdrop,v5repack,v6repack,
  v6wdebug}_{1,2,3}.txt` (run2 logs)
