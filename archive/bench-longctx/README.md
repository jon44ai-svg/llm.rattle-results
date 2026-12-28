# bench-longctx — decode tok/s vs context length (s163, 2026-12-27)

Engine-v17 (`~/workspace/llm.rattle-build/engine_v17`, unproved build),
Qwen3-0.6B Q4_K_M, greedy gen 32, `--prefill repack --chunk 128`,
fresh process per run, `taskset -c 3` **[VM t1]** for every number
below. Prompt = `engine-v17/ids_pp128.txt` pattern repeated to ctx
tokens. Raw log: `results.txt`; script: `bench.py`
(`python3 bench-longctx/bench.py --ctx 128,1024,4096,8192 --reps 5,3,3,1`
on a quiet machine).

## Limits (evidence)

- GGUF metadata (read from the model file): `qwen3.context_length=40960`,
  block_count 28, head_count 16, head_count_kv 8, key_length 128.
  Engine enforces `prompt+gen <= context_length`
  (`engine-v17/engine.rt`: "prompt+gen {} exceeds context_length {}").
  So 32k is *allowed* by the cap — memory/time are the blockers.
- KV cache is f32, allocated `layers*nkv*cap*d` per K and V
  (`engine.rt` kcache/vcache): 2*28*8*128*4 B = **224 KiB/token**
  of cap (prompt+gen). KV alone: ctx128 35 MiB, ctx1024 231 MiB,
  ctx4096 903 MiB, ctx8192 1.76 GiB, ctx32768 **7.02 GiB**.
- This VM has 7997 MiB RAM total. ctx32768 KV (7.02 GiB) + weights
  (~0.47 GiB RSS at ctx128) + OS/daemon exceeds RAM before prefill
  starts: **32k infeasible on this VM**, not attempted (would OOM
  sibling agents). Prefill attention is also O(ctx^2).
- ctx8192 not attempted in this run: est. RSS ~2.3 GB vs 1.3–1.8 GB
  available during the run (siblings), and prefill extrapolated from
  ctx4096's contended 6.43 tok/s [VM t1] with quadratic attention is
  >35 min for one rep. Script supports it; needs a quiet machine.

## Measured [VM t1] — heavily contended, read the caveat

Sibling agents saturated the ~1.5-CPU quota throughout: loadavg rose
2.2 -> 8.5 during the sequence, and the drift controls prove absolutes
are not comparable across the run (ctx128 decode 10.54 median early ->
4.35 late [VM t1]; ctx1024 9.10 -> 3.22 [VM t1]). Uncontended v17
decode is ~30 tok/s at ctx~191 [VM t1] (engine-v17 README); nothing
here is near that. The usable signal is the *late, same-regime*
adjacent sequence 4096 -> 1024 -> 128 at loadavg ~7–8, plus RSS.

| ctx | reps | decode tok/s [VM t1] | prefill s [VM t1] | decode steps | RSS end KiB | gen_sha |
|---:|---:|---:|---:|---:|---:|---|
| 128 (early) | 3 | median 10.54 [6.70–10.86] | median 8.39 | 31 | 492,3xx | ff4a1374eb22 |
| 1024 (early) | 1 | 9.10 | 74.28 | 17 (EOS) | 691,756 | d58d6e2e9553 |
| 4096 | 1 | 2.29 | 636.60 | 17 (EOS) | 1,381,436 | d58d6e2e9553 |
| 1024 (late control) | 1 | 3.22 | 159.26 | 17 (EOS) | 691,760 | d58d6e2e9553 |
| 128 (late control) | 1 | 4.35 | 15.53 | 31 | 492,320 | ff4a1374eb22 |

- Same-regime ratios (late sequence, loadavg 6.9–7.9):
  ctx1024/ctx128 decode = 3.22/4.35 = **0.74** [VM t1 contended];
  ctx4096/ctx128 = 2.29/4.35 = **0.53** [VM t1 contended];
  ctx4096/ctx1024 = **0.71** [VM t1 contended]. Early-regime
  ctx1024/ctx128 = 9.10/10.54 = 0.86 [VM t1 contended] — contention
  compresses ratios, so treat these as bounds, not the quiet truth.
- RSS matches the KV formula: ctx128->4096 RSS delta 889 MB vs
  predicted KV delta 868 MiB [VM t1].
- Correctness: gen_sha identical across every repeat of a ctx
  (incl. an earlier pilot pair), and ctx1024/ctx4096 produce the
  same 18-token generation (EOS at 18, sha d58d6e2e9553, text
  "You are Qwen, created by Alibaba Cloud…") — repeated-pattern
  prompt saturates to the same continuation. ctx128 text is the
  JS-vs-TS answer. No NaN/garbage at 4k.
- Prefill cost disclosed: even contended, prefill dominates wall
  time (ctx4096: 636.6 s prefill vs ~7.4 s decode [VM t1]);
  decode-only tok/s is the engine's own timing line.

## Modeled quiet-machine extrapolation (not measured)

From perf-attention-next pair_fused decode attention
1.558/5.569/22.898 ms/token at ctx128/512/2048 [VM t1]
(~11.2 us per ctx token) + ~31 ms non-attention step
(v17 ~30 tok/s at ctx~191 [VM t1]): step(ctx) ~ 31 + 0.0112*ctx ms
=> decode ~30.8 / 23.5 / 13.0 / 8.1 / 2.5 tok/s at
ctx128/1k/4k/8k/32k [VM t1 modeled]. Attention passes half the
decode step around ctx~2.8k. f16 KV (s149 lane) halves KV bytes
and attention traffic; that is the lever this bench points at.

## Verdict

Decode degradation is real and attention-driven: measured
0.53x at ctx4096 vs ctx128 in the same contention regime [VM t1],
modeled ~0.42x quiet [VM t1 modeled]. 8k/32k need a quiet,
bigger-RAM machine (32k KV alone 7.02 GiB); rerun `bench.py`
there before quoting absolutes.
