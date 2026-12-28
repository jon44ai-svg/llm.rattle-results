# engine-v5 — v4 (n4 prefill) + v3 decode cuts merge (2026-12-27)

Machine/threads: **VM (AMD EPYC 9D64, 4 vCPU), single thread
`taskset -c 3` [VM t1]**, unproved Rattle build, real
`Qwen3-0.6B-Q4_K_M.gguf`. Derived from `../engine-v4/engine.rt`
by anchor-asserted `transform.py` (run by `build.sh`); v3 pieces
ported from `../engine-v3/transform.py`. No Colab, nothing
published, nothing edited outside this dir.

Run: `bash build.sh && taskset -c 3 ./engine_v5
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf --prompt "What is the
capital of France?" --gen 32`; bench: `python3 bench.py`
(pp128 gen128, 6 contenders × 3 rotating rounds; `bench.txt` =
run2, `bench_run1.txt` = run1, run logs are run2's).

## Flags (new; v4 flags unchanged)

- `--attn simd` *(default)* — full SIMD f32 decode attention.
- `--attn w` — scalar exact-order dot + SIMD weighted-V,
  **bit-identical to v4** (ids, top5, checksum; see below).
- `--attn exact` — original scalar attention loop.
- `--debug` — top5 + checksum in the timed loop (v4 default
  behavior). Default: neither; greedy = masked SIMD argmax,
  temp>0 sampler skips its top5 scan.

## What was ported from engine-v3

- **SIMD f32 decode attention** (d==128, else scalar fallback):
  4-accumulator `Simd<f32,16>` dot + one `reduce_sum`,
  8-accumulator weighted-V, scalar softmax, plain mul+add
  (no `mul_add`). Prefill attention unchanged (scalar), as v3.
- **RoPE table**: cos/sin `[cap][d/2]` precomputed with the
  original `powf/cos/sin` formula (bit-identical values), SIMD
  apply when `(d/2)%16==0`; prefill + decode.
- **Fused RMSNorm+Q8_K quantize** in decode (attn/ffn/output
  norms): same ss order, same `y=x*w*inv`, `quantize_block` on
  the same y per 256-block ⇒ bit-identical acts. (v4/v2 already
  extract norm weights to f32 Vecs at load, so v3's extraction
  step was already present.) Head-norm in place, no scratch
  copy (prefill + decode, bit-identical).
- **No top5/checksum by default**: greedy is a masked SIMD
  argmax (f32 mask bias 0 / −1e30 added to logits, lane max +
  index select under strict `>`, exact first-max tie-break over
  generatable ids = masked top5[0]); `--debug` re-enables
  top5+checksum exactly as v4.
- Not ported: v3 `c` compare mode (diagnostic; v3 `attncmp`
  evidence stands), v3 norm extraction (already in v4).

Extra memory vs v4: RoPE table (cap×64×8 B; 128 KiB at cap
256) + mask bias (vocab×4 B ≈ 594 KiB). Peak RSS pp128gen128:
514,224 KiB repack vs v4 514,076 (same run; KV cap dominates),
870,368 orig-drop vs v4 870,228.

## Correctness / ids: default CHANGES ids, `w` bit-identical

- **Q1 Paris text** (`run_q1_text.txt`, default): "The capital
  of France is **Paris**.", gen ids identical to v4, no top5
  lines. Orig-drop default (`run_q1_origdrop.txt`) same ids/text.
- **`--attn w --debug` bit-identical to v4**: Q1
  (`run_q1_wdebug.txt`) prompt_ids/gen ids/every top5/checksum
  diff-identical to `../engine-v4/run_q1_text.txt` (checksum
  `-18227157389004.9257812500`); Q3 gen128
  (`run_q3gen128_v5wdebug.txt`) diff-identical to v4 (checksum
  `-742640486125744.0`); pp128 gen128 bench checksum
  `-1477719662488382.5` = v4 in all 6 v5wdebug runs. This pins
  RoPE table, fused norm+quantize, head-norm-in-place, masked
  argmax, and w-attention exact in the merged engine.
- **Default SIMD ids change** (same mechanism as v3: ~1e-6 rel
  attn diff from dot reorder, amplified by Q8_K quantize
  flips): Q3 gen128 diverges at **gen14** (first 14 ids
  identical, `run_q3gen128_v5.txt`); pp128 gen128 gen_sha
  `03207e622a34` in all 12 default bench runs — exactly v3's
  SIMD trajectory sha — vs `dec864eb86fb` for v4/v5w/v5wdebug.
  Q1 ids unchanged. Use `--attn w` when exact ids matter.
- Temp sampler (`--temp 0.7 --top-k 20 --seed 42`): ids match
  with/without `--debug` (`run_q1_temp{,_wdebug}.txt`), Paris.

## Timings [VM t1] pp128 gen128 (127 decode steps, pos 128–254)

Two interleaved bench runs, 6 runs/contender total, loadavg
~1.0–1.3; median [range]. Decode delta vs v4 includes top5
removal except v5wdebug (apples-to-apples).

| | pp128 prefill | decode128 | ms/step | peak RSS |
|---|---:|---:|---:|---:|
| v4 repack | 32.3 [30.6–34.2] | 19.5 [18.6–20.7] | 51.3 | 514k KiB |
| v4 orig-drop | 38.8 [38.2–40.7] | 19.7 [18.3–20.4] | 50.7 | 870k KiB |
| **v5 repack (default)** | **33.2** [28.3–34.3] | **25.0** [17.6–27.3] | 40.1 | 514k KiB |
| **v5 orig-drop** | **40.1** [38.8–41.5] | **26.9** [22.7–28.2] | 37.2 | 870k KiB |
| v5w (bit-identical) | 32.8 [32.0–34.9] | 22.2 [20.4–23.8] | 45.0 | 514k KiB |
| v5w --debug | 33.1 [30.4–33.7] | 21.9 [19.9–23.1] | 45.6 | 514k KiB |

(Ranges include one contention-spiked v5repack round in run1,
17.6 decode; run2 medians: v5repack 25.0, v5origdrop 27.0,
v4repack 19.3, v4origdrop 19.7.)

- **Decode: v5 default 25.0 vs v4 repack 19.5 = +28%**
  (40.1 vs 51.3 ms/step); orig-drop 26.9 vs 19.7 = +36%.
  Consistent with v3's 27.8 best / ~26 median on the same
  workload (v3 base was engine-repack, no tokenizer/sampler).
- **v5w bit-identical decode 22.2 vs v4 19.5 = +14%**;
  v5wdebug 21.9 (+12%) is the pure w-attention+RoPE+fused
  gain with top5 kept; dropping top5/checksum is worth
  ~1–4% on top; the SIMD dot is the rest (25.0 vs 22.2) and
  is the part that changes ids.
- **Prefill +~3% both layouts** (33.2 vs 32.3 repack, 40.1 vs
  38.8 orig-drop) — RoPE table in prefill; n4 paths untouched.
  Orig-drop remains the fast prefill (40.1) at 870k KiB peak;
  repack default 33.2 at 514k KiB.
- **Unexplained: v5 orig-drop decode (26.9) > v5 repack
  decode (25.0)** in both runs, though decode code/ids are
  identical after the arena drop and v4 orig/repack decode
  are equal (19.7/19.5). Suspect allocator layout (arena
  alloc/free shifts KV/buffer placement vs streamed repack);
  not investigated here — worth a look, ~7% decode is on the
  table for the default repack mode if it's alignment.
- Load ~1.3 s repack / ~1.8 s orig-drop, as v4.

## Files

- `engine.rt` (generated, 5,329 lines), `transform.py`,
  `build.sh`, `engine_v5`, `bench.py`, `bench.txt`,
  `bench_run1.txt`
- `ids_q1.txt`, `ids_q3.txt`, `ids_pp128.txt`, `decode.py`
  (copied from engine-v4)
- `run_q1_{text,wdebug,origdrop,temp,temp_wdebug}.txt`,
  `run_q3gen128_{v5,v5wdebug}.txt`
- `run_pp128gen128_{v4repack,v4origdrop,v5repack,v5origdrop,
  v5w,v5wdebug}_{1,2,3}.txt` (run2 logs)
