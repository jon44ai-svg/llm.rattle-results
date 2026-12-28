# perf-decode-next — Q4 decode kernel next slice (2026-12-27)

Machine/threads: **VM (AMD EPYC 9D64, 4 vCPU), single thread
`taskset -c 0` [VM t1]**, unproved Rattle build, real
`Qwen3-0.6B-Q4_K_M.gguf`. Loadavg 1.17→2.03 across runs 2–9
(sibling v15 bench in parallel; steal spikes visible as
`ratio_best_round` ≫ 1 outliers — ignore that column).
**Paired interleaved AB/BA median-of-rounds ratio vs the current
engine kernel is the claim** (attn_q 120 rounds, ffn_gate 100,
stream28 25, ffn_down 100, token_embd 15; ranges = runs 5–9,
final code; run1 = wave-1 9 variants, runs 2–4 = wave-2,
kept for the trail). No Colab, nothing published, nothing
edited outside this dir.

Run: `bash build.sh && taskset -c 0 ./perf_decode_next
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf > rattle.txt &&
python3 check.py rattle.txt` (CHECK PASS runs 5–9,
`rattle.txt` = run9).

Files: `gen_body.py` (variant/kernel generator → `body.rt`),
`transform.py` (perf-intdot head + engine-v14 decode
structs/converters/base kernels verbatim + body →
`perf_decode_next.rt`), `build.sh` (tees `build.log`),
`check.py`, binary `perf_decode_next`, `run1–9.txt`.

## Slice choice

profile2: Q4 matvec = 54.0% of decode step at 12.6 GB/s
repacked vs Q6 31.7% at 21.9 GB/s — but per-element rates are
similar (~21 vs ~20 Gelem/s), so Q4 is extract/op-bound, not
traffic-bound. Already closed before this slice: pre-split
280 B, centered, fold, dual-group ILP (perf-decode2); Q6
lohi/r64/r16/fold/AoS (perf-decode-q6); logits Q4 requant
+~2% at quality cost (perf-logits, not adopted). Untried
levers tested here, all on the current 152 B/block r64-nib
layout unless noted: chain-interleave (Q6's 2acci win,
untested on Q4's halves), pre-broadcast activations,
unroll/load-ahead scheduling, slice-hoisted addressing
(bounds-check/address recompute), i16 pre-cast scale/min
meta (168 B/block), q16 pre-cast activations, i32
accumulators (madd-fusion probe).

Shapes: attn_q blk.0 **2048×1024** Q4 (task text said
1024×1024; real q rows = 16 heads × 128), ffn_gate blk.0
3072×1024 Q4, stream28 = 28× attn_q (decode-streaming
proxy), ffn_down blk.0 1024×3072 Q6, token_embd/logits
151936×1024 Q6 streaming.

## Result: slice-hoist + meta16 + u8 stack, +2.6% stream

**`slice-meta16-u8` paired median ratio vs base x16-u4:
attn_q 1.031–1.090 (med 1.036), ffn_gate 1.006–1.053
(med 1.045), stream28 1.014–1.032 (med 1.026)** — positive
on every shape in all 5 final runs. Base stream ≈
23.4–25.4 Gelem/s (14.2–14.6 GB/s repacked); combo ≈
24.4–25.5 Gelem/s at 168 B/block (16.0–16.7 GB/s repacked,
i.e. it wins despite +10.5% traffic).

The three changes, each ~+0–3% alone, stack:
1. **Slice-hoist**: `let u = &rep.u[block_range]`, same for
   scales/mins; inner offsets relative to the block slice
   instead of `u_base + (j*32+k)*32` into the whole tensor.
   Apparently removes per-load bounds-check/address
   recompute the compiler couldn't hoist.
2. **meta16**: scales/mins pre-cast to i16 at repack
   (168 vs 152 B/block); epilogue cast u8→i16→i32 becomes
   i16→i32. Alone: cache +~2%, stream ~1.000 (traffic
   cancels cast saving); with slice+u8 the stream win
   survives.
3. **u8**: k-unroll ×8 within each 16-col half (base ×4).

Kernel-only fallback if the +24 MB is unwanted:
**`slice-u8`** (same 152 B layout/converter): attn
1.012–1.059, gate 1.014–1.059, stream 0.999–1.031
(med 1.014). Roughly half the stream gain, zero layout
change.

## Variants (paired median ratio vs base, runs 5–9)

| variant | B/blk | attn_q | ffn_gate | stream28 |
|---|---:|---:|---:|---:|
| **slice-meta16-u8** | **168** | **1.031–1.090** | **1.006–1.053** | **1.014–1.032** |
| slice-u8 | 152 | 1.012–1.059 | 1.014–1.059 | 0.999–1.031 |
| slice-u4 | 152 | 0.993–1.037 | 0.986–1.026 | 1.001–1.025 |
| u8 | 152 | 0.978–1.052 | 0.973–1.016 | 0.998–1.016 |
| meta16 | 168 | 0.985–1.045 | 0.971–1.027 | 0.990–1.007 |
| meta16-u8 | 168 | 0.985–1.044 | 0.980–1.015 | 0.992–1.009 |
| 2acci-u2 | 152 | 0.929–0.961 | 0.917–0.966 | 0.959–0.967 |
| 2acci-u4 | 152 | 0.927–0.956 | 0.912–0.953 | 0.936–0.960 |
| la-u4 (load-ahead) | 152 | 0.931–0.979 | 0.919–0.953 | 0.918–0.945 |
| q16-u4 (pre-cast acts) | 152 | 0.883–1.028 | 0.878–0.997 | 0.901–0.979 |
| pb-halves-u4 (pre-bcast, build timed) | 152 | 0.796–0.914 | 0.810–0.904 | 0.644–0.678 |
| pb-excl (build not timed, bound) | 152 | 0.806–0.920 | 0.806–0.910 | 0.650–0.675 |
| pb-2acci-u2 | 152 | 0.720–0.831 | 0.722–0.803 | 0.613–0.646 |
| i32acc | 152 | 0.539–0.560 | 0.539–0.565 | 0.552–0.593 |

Q6 (base = r32-i8-2acci): pb ffn_down 0.796–0.838 /
token_embd 0.517–0.558; pb-excl 0.815–0.854 / 0.515–0.576;
q16 0.962–0.977 / 0.985–0.998. **No Q6 win; logits kernel
unchanged.**

Verdicts on the losers:
- **2acci does not transfer Q6→Q4** (−4–6%): Q4 already
  has 4 independent chains (ae/ao/be/bo); interleaving
  even/odd k only adds scheduling pressure. Closed.
- **Pre-broadcast activations are catastrophic in stream**
  (−33% Q4 stream, −46% Q6 logits, even excluding build;
  build itself is only 0.73 µs @cols1024 / 2.2 µs @3072):
  64 B actvec load per k triples load bytes and the 64 KB
  actvec is evicted by streaming weights. Broadcast was
  never the bottleneck. Closed for Q4 and Q6.
- **Load-ahead** −5%: compiler scheduling already optimal;
  explicit v0..v3/q0..q3 bindings only pin registers.
- **q16** ≤ parity (one steal-hit run at 0.88): scalar
  i8→i16 cast before splat is free (fused broadcast).
- **i32acc** 0.54–0.59×: no madd fusion; cast-per-k
  (vpmovsxwd×4) + vpaddd dominates. Portable-SIMD madd
  remains unavailable; asm `maddubs` is the only route
  to that op class (proved kernel exists, not integrated).

## Correctness / simplify gate

- **Bit-exact**: every variant `bad_bits=0`,
  `max_abs_diff=0.0` vs base kernel on attn_q (2048 rows),
  ffn_gate (3072), and Q6 variants on ffn_down (1024) +
  token_embd (all 151936 rows), all runs.
- **Scalar oracle**: base kernels bit-identical to
  perf-intdot scalar integer path (`q4k_row_int`/
  `q6k_row_int`, exact S/M/T) on all attn_q/gate/down rows
  + 16 sampled logits rows, `bad_bits=0` — harness wiring
  validated independently of the engine.
- **Simplify refusal absent**: `build.log` contains zero
  simplify notes (check.py greps and fails otherwise).
- Disassembly: no zmm, no `vpmaddubsw`/`vpmaddwd`/
  `vpdpbusd`/`vfmadd`; inner loop `vpmovzxbw` + and/shift
  + `vpmullw` + `vpaddw`, i16×32 (2 ymm / 4 NEON) as base.

## Size + load-time cost

meta16: Q4 repacked 152→168 B/block; whole-model Q4
(1,490,944 blocks) 226.6→250.5 MB (**+23.9 MB**, repacked
store 457.7→~481.6 MB). Converter change is trivial
(write i16 scales/mins; or keep u8 arrays for prefill
`matmat_rep_q4`/row-extract and add i16 copies for decode
— same total bytes, zero prefill risk; recommended).
slice-u8: no size/layout/converter change at all.

## Decode projection

profile2 shares: Q4 matvec 54.0% of step. Stream ratio is
the decode-relevant one (weights stream through 458 MB):
- slice-meta16-u8 @1.026: step ×(1 − 0.540×(1 − 1/1.026))
  = ×0.9863 ⇒ **decode +1.4% tok/s** (28.30 → ~28.7
  [VM t1] at v12's ctx128–254 handicap; range over
  1.014–1.032 ⇒ +0.8–1.7%).
- slice-u8 @1.014: ×0.9925 ⇒ +0.75% (28.30 → ~28.5),
  no layout change.
Cache-shape ratios (attn/gate +3.6–4.5%) suggest the
in-engine gain may land above the stream estimate for
smaller tensors, but do not headline that — engine
integration paired bench is the measurement that counts.
This does not close the ggml gap (38.95 tg128) alone;
remaining decode levers by share: logits Q6 22.66%
(requant +~2% at quality cost, or slim repack),
attention 10.39% @pos191 (GQA KV-share design exists in
repo perf-attention, unimplemented in engine; grows with
ctx), Q4 asm maddubs path.

## Verdict: SHIP slice-meta16-u8 (or slice-u8 if +24 MB rejected)

Integration recipe (coordinator):
1. `convert_q4_nib64`: additionally emit `scales16`/`mins16`
   Vec<i16> (same [rg][blk][j][e|o] order, cast from the
   u8 values); keep u8 arrays for prefill paths.
   `repq4nib64_bytes` += (scales16+mins16)×2.
2. Replace `q4_sm_nib64` body with `q4_sm_slice_meta16_u8`
   from `body.rt` (generated by `gen_body.py:slice_kernel
   (..., 8, True)`), taking `meta` slices; matvec wrapper
   unchanged. Bit-identical S/M by construction (same
   integer ops/order; only addressing, meta width, unroll).
3. Gate: simplify-note grep on build log + bit-identical
   ids/checksums vs v14 (gen_sha `6f9867799d6f` pp128
   gen128) + paired decode bench; expect +~1–1.5%.
4. Retest on Jon's 3450U (AVX2, same mechanism) and phone
   (NEON: slice-hoist is addressing, should transfer;
   meta16 traffic +10.5% may not pay at LPDDR4X bandwidth
   — slice-u8 is the ARM-safe fallback).
