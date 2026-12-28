# perf-decode-q6 — Q6_K decode kernel v2 (2026-12-27)

Machine/threads: **VM (AMD EPYC 9D64, 4 vCPU), single thread
`taskset -c 0` [VM t1]**, unproved Rattle build, real
`Qwen3-0.6B-Q4_K_M.gguf`. Baseline = perf-repack **r32-i8**
(276 B/block, token_embd stream 14.9–16.3 GB/s orig there).
ffn_down: all 23 variants interleaved round-robin, 120 rounds.
token_embd: each variant interleaved-paired vs r32-i8 anchor,
20 rounds. Best-of-rounds; ranges over runs 4–6 (final code;
runs 1–3 = iter-1 19 variants, kept for the trail). VM steal was
heavy (anchor best 7.7–8.7 ms across pair windows), so **paired
ratios are the claim**, not absolute token GB/s. No Colab, nothing
published, nothing edited outside this dir.

Run: `bash build.sh && taskset -c 0 ./perf_decode_q6
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf > rattle.txt &&
python3 check.py rattle.txt` (CHECK PASS runs 1–6, `rattle.txt`
= run6).

Files: `body.rt` (layouts/converters/kernels/checks/bench),
`transform.py` (perf-intdot head verbatim + body →
`perf_decode_q6.rt`), `build.sh`, `check.py`, binary
`perf_decode_q6`, `run1–6.txt`.

## Result: interleave the two i16 accumulator chains (2acci)

**`r32-i8-2acci` — same 276 B/block layout and converter as
r32-i8, kernel-only change: ffn_down 26.46–26.66 Gelem/s
(21.70–21.87 GB/s orig), token_embd paired 1.019–1.034× vs
r32-i8 in runs 4–6 (1.019–1.038× over all 6 runs).** Token abs
in its pair windows 14.50–17.00 GB/s orig (steal-wide); vs ggml
AVX2 vec_dot denominator Q6 13.8 GB/s orig that is ~105–123%,
vs r32-i8's 108–118% in perf-repack — the paired +2–4% is the
honest delta. int-simd token here: 4.57–4.60 GB/s orig.

The change: baseline accumulates cols 0–7 into `acc_a`, then
8–15 into `acc_b` (two sequential dependent `vpaddw` chains,
each 8 deep, issued back-to-back). 2acci assigns even cols to
`acc_a`, odd cols to `acc_b`, interleaved in one k loop — same
op count, same widening, but the two chains issue alternately
and the scheduler/compiler keeps both pipes fed. Plain manual
unroll (u4/u8, sequential halves) also helps ffn (+5–8%) and
token (+1–4% paired) but less than 2acci on ffn; combining
2acci+u4 regresses both (ffn 20.6–21.6, token 0.954–0.962×) —
the unrolled body apparently blocks whatever scheduling 2acci
unlocks. Disassembly: no zmm, no `vpmaddubsw`/`vpmaddwd`/
`vpdpbusd`/`vfmadd`; inner loop `vpmovsxbw`+`vpbroadcastw`+
`vpmullw`+`vpaddw`, i16×32 vectors (2 ymm / 4 NEON).

## Variants (GB/s orig; ffn_down cache-ish, token_embd stream)

| variant | B/blk | ffn Gelem/s | ffn GB/s | token GB/s | token vs paired r32-i8 |
|---|---:|---:|---:|---:|---:|
| r32-i8 (baseline) | 276 | 24.18–24.51 | 19.84–20.10 | anchor 13.98–16.55 | — |
| **r32-i8-2acci** | **276** | **26.46–26.66** | **21.70–21.87** | 14.50–17.00 | **1.019–1.034×** |
| r32-i8-u4 | 276 | 25.71–26.00 | 21.09–21.32 | 14.92–16.68 | 1.009–1.019× |
| r32-i8-u8 | 276 | 24.79–25.04 | 20.33–20.54 | 14.16–16.77 | 1.013–1.044× |
| r32-i8-4acc | 276 | 23.91–24.43 | 19.61–20.04 | 13.43–15.89 | 0.937–0.970× |
| r32-i8-2acci-u4 | 276 | 20.57–21.60 | 16.87–17.72 | 14.29–15.38 | 0.954–0.962× |
| r32-i8-2acci-j2 | 276 | 20.71–21.51 | 16.99–17.64 | 6.37–6.57 | 0.415–0.441× |
| r32-i8-presplat | 276 | 19.32–20.31 | 15.85–16.66 | 8.54–9.12 | 0.544–0.595× |
| dual-r32-i8 | 276 | 25.52–26.29 | 20.93–21.57 | 13.46–14.67 | 0.887–0.927× |
| dual-r32-i8-2acci | 276 | 25.99–26.23 | 21.32–21.52 | 13.79–14.35 | 0.918–0.937× |
| r16-i8 | 276 | 15.38–15.92 | 12.62–13.06 | 12.02–12.42 | 0.737–0.835× |
| dual-r16-i8 | 276 | 20.11–20.35 | 16.50–16.69 | 10.96–12.05 | 0.687–0.801× |
| r64-i8 | 276 | 19.97–20.40 | 16.38–16.73 | 13.21–14.67 | 0.861–0.940× |
| r64-i8-u4 | 276 | 21.99–22.35 | 18.04–18.33 | 13.59–13.95 | 0.893–0.945× |
| r64-i8-4acc | 276 | 16.08–16.49 | 13.19–13.53 | 10.04–10.76 | 0.658–0.691× |
| r32-i8-aos | 276 | 9.60–10.39 | 7.87–8.53 | 7.67–8.03 | 0.488–0.528× |
| r32-i8-s16 | 292 | 20.99–22.70 | 17.22–18.62 | 14.49–15.05 | 0.946–1.002× |
| r32-i8-s16-2acci | 292 | 21.76–22.91 | 17.85–18.80 | 13.72–16.20 | 0.902–1.049× |
| r32-fold | 320 | 13.56–13.83 | 11.13–11.34 | 10.41–10.57 | 0.676–0.705× |
| r64-lohi-x16 | 212 | 15.57–16.07 | 12.77–13.18 | 12.38–12.55 | 0.807–0.847× |
| r64-lohi-b8 | 212 | 13.82–13.97 | 11.33–11.46 | 10.69–11.04 | 0.688–0.731× |
| r64-lohi-x16-u2 | 212 | 15.27–15.45 | 12.53–12.67 | 11.68–11.80 | 0.733–0.793× |
| r32-lohi-x16 | 212 | 14.35–14.77 | 11.77–12.12 | 11.26–11.75 | 0.724–0.769× |

Task variants as specified, verdicts:

- **x16 extract** (`r64-lohi-x16`, packed lo4 row-pair +
  hi2 quad-packed, 212 B/blk ≈ orig 210; `D = Σq·lo + 16·Σq·hi
  − 32·bsum`, extract in i16 domain per the decode2 lesson):
  −15–19% token, −34% ffn vs r32-i8. x16 extract beats byte
  extract clearly (b8 −27–31% token, so the decode2 mechanism
  transfers), but Q6 packing adds ~56% more vec ops/elem
  (lo+hi dual accumulators, 6 extract ops per 2 cols) to save
  only 23% traffic (276→212 B) — compute-bound, unlike Q4
  nibble pairing where one byte carries both rows' full value.
  Closed at 212 B; the traffic saving does not pay.
- **Unroll**: u4/u8 +1–4% token paired, +3–8% ffn; 2acci
  (chain interleave, no unroll) beats both and is the only
  change that is positive in every run. 4acc, 2acci-u4,
  2acci-j2 all regress — more chains/unroll ≠ more ILP here,
  register pressure and scheduling cliffs dominate (j2 token
  0.42× despite ffn 0.85×: two subblock streams 512 B apart
  apparently defeat the streamer; presplat and AoS show the
  same ~0.5× token cliff — extra/offset load streams hurt
  this kernel far beyond their op count).
- **r64**: confirms perf-repack regression (token 0.86–0.94×,
  ffn 0.82×); u4 recovers ffn to 22.0–22.4 but token stays
  <1. r16 much worse (0.74–0.84× token). Width 32 is the
  sweet spot, as with Q4 r64-nib's i16×32 parity vectors.
- **Dual group ILP**: dual-r32 ffn ≈ 2acci (25.5–26.3) but
  token 0.89–0.93×; dual-2acci same pattern. Not latency-bound
  in stream; extra live accumulators/stream splitting cost
  more than the ILP gains. Closed (same verdict as decode2
  dual for Q4).
- **Layout ablations**: s16 scales (292 B) noise-level token
  (0.95–1.00×; one +10% window in run1 did not repeat),
  worse ffn; fold (320 B, a=d·scale f32) −30% token, closed
  like Q4 fold; AoS single-stream 0.49–0.53×, closed.

## Correctness (CHECK PASS, runs 1–6)

- **Exact integer T** vs unpacked scalar, ffn_down all
  1024 rows × 12 blocks × 3 activation sets (pattern/alt/zero):
  bad=0 for all 22 non-fold variants. token_embd sampled
  9 rows × 4 blocks × 2 act sets: bad=0, all 22.
- **Fold exactness**: D_j exact integer per subblock and
  a bit-exact vs recomputed d·scale (bad_d=bad_a=0, ffn all
  rows × pattern/alt, token sampled).
- **Matvec**: non-fold variants bit-identical to int-simd
  baseline on ffn_down and token_embd all 151936 rows
  (max_abs_diff 0.0, bad_bits 0, argmax 88607 unchanged).
  Fold max_abs_diff ≤4.8e-7 (f32 order), reported not gated.

## Size + load-time cost

Whole-model Q6_K (837,120 blocks, 175.8 MB orig): 212 B/blk →
177.5 MB (+1.7), **276 → 231.0 MB (+55.3, unchanged from
r32-i8)**, 292 → 244.4 MB, 320 → 267.9 MB. **2acci keeps
r32-i8's layout, converter and size** — adoption is kernel-only.
Converter (ffn warm best-of-20): r32-i8 362–374 ns/block,
lohi 954–975 (2.6×, scalar u_at path), AoS 639–645, s16/fold
derive from r32 convert (308–367). Token single-shot incl.
first-touch: r32-i8 892–916 ns/block, lohi 1653–1978.

## Decode implication

Q6 stream at 2acci ≈ r32-i8 × 1.02–1.04; with Q4
r64-nib-x16-u4 stream 13.48–13.97 GB/s orig (perf-decode2)
and Q6 ~15.5–16.5 (perf-repack window × paired ratio):
whole-model matvec ≈ 214.7/13.7 + 175.8/16.0 ≈ **26–27
ms/token ⇒ 37–38 tok/s matvec ceiling [VM t1]**, up ~1 tok/s
from perf-decode2's estimate. Before norms/attention/
quantize/overhead and full-model streaming; engine integration
is the measurement that counts. 2acci is a pure scheduling
change, so it should transfer to Jon's 3450U (AVX2) and likely
NEON, but retest there — chain-interleave wins are
compiler/scheduler-specific.

**Recommendation: adopt r32-i8-2acci as the Q6 decode kernel**
(same layout/converter as r32-i8); close lohi packing, dual
group, r64/r16, fold, AoS, presplat for Q6 decode.
