# perf-q8_0-matmat — s440 Q8_0 prefill matmat synthetic gate (2026-12-28)

Synthetic foreign-C spike, **not integrated**; shipped engine
untouched, no downloads, no VNNI (AVX2 only, so the form also runs
on Jon's 3450U). No Q8_0 kernel exists in-tree yet — engines only
size-validate type 8 (32 elems / 34 B block) and reject it — so this
is the first Q8_0 dot form, priced before any engine dispatch work
(Qwen4 Q8_0 quant, s322 lineage).

Design under test: Q8_0 weights x Q8_0-quantized activations (the
ggml pairing for this type), prefill matmat rows x cols x T tokens.
Per 32-elem block: exact int32 dot of the int8 codes, then f32
epilogue `acc += (d_w * d_a) * (float)isum`, blocks accumulated in
k order. Kernel input is SoA (int8 codes contiguous 32 B/block,
scales pre-decoded f32) — i.e. it assumes a load-time weight
scale-split and quantize-time act scale decode; raw AoS 34 B block
walking / f16 decode per use and activation quantization are
**excluded** and not priced here. Reference oracle walks the raw
AoS Q8_0 blocks (f16 `d` + 32 int8) scalar-ly with the same
epilogue order; a separate f64 dequant oracle checks semantics.

Variants: `scalar` (plain C, generic x86-64, autovectorization
allowed), `maddubs_b1/b4/b8` (AVX2 `pmaddubsw` sign/abs trick,
ggml-style, B tokens share each weight load; domain qs in
[-127,127] — pair sums 2*127*127=32258 fit int16), `widen_b4`
(AVX2 `pmovsx` widen to int16 + `pmaddwd`, B=4; exact for the full
int8 range including -128). Shapes: A = 2048x1024, B = 1024x3072
(Qwen3-0.6B attn-q-like / ffn-down-like), T=128, weights
L3-resident across reps (cache regime, labelled as such).
Interleaved rotated rounds, `taskset -c 3` [VM t1], median +
paired same-round ratios; absolutes quotable only if loadavg
stays low, paired ratios are the claim either way.
Gelem/s = rows*cols*T / time (1 elem = 1 MAC).

Run: `bash build.sh && taskset -c 3 ./bench` (raw log `run1.txt`).

## Hypotheses

Written before any run (rule 12); never edited after results exist.

- H1 (exactness): every variant is **bit-identical** (full-output
  memcmp) vs the scalar AoS dequant reference on both shapes with
  qs in [-127,127], and f64-oracle max rel err < 1e-5 on sampled
  outputs. Why: int32 block dot is exact in all forms and the f32
  epilogue order is identical by construction
  (`-ffp-contract=off`, no fast-math). Edge prediction:
  `widen_b4` and `scalar` stay bit-identical on an edge set
  containing qs=-128, +127, 0 and zero scales, while `maddubs_*`
  **mismatches** on -128 (abs/sign overflow: (-128)*(-128) comes
  out negative) — a real domain restriction a loader/quantizer
  would have to guarantee, not a bug to discover later.
- H2 (speed vs scalar): `maddubs_b4` paired ratio vs `scalar`
  >= 2.5x on shape A [VM t1], absolute median >= 8 Gelem/s if
  loadavg1 <= 2 during the run. Why: per 32 elems the AVX2 form
  is ~10 instructions (sign, pmaddubsw, pmaddwd, hsum, epilogue)
  vs scalar's per-element widen/multiply/add; the per-block hsum
  + f32 epilogue (Q8_0's 32-elem scale granularity) caps it well
  below the unpack-free dot-loop ceilings in perf-prefill4.
- H3 (token blocking): `maddubs_b4` >= 1.25x `maddubs_b1` paired
  [VM t1] (weight load + abs shared over 4 tokens), and
  `maddubs_b8` within 0.90-1.15x of `maddubs_b4` (act loads,
  per-token sign and hsum dominate once weights are shared;
  B=8 accumulator pressure offsets further sharing).
- H4 (full-range form price): `widen_b4` paired ratio vs
  `maddubs_b4` in 0.65-0.90x [VM t1] — two widen+pmaddwd pairs
  per token-block instead of sign+pmaddubsw+pmaddwd. Decision
  rule fixed now: if widen >= 0.85x maddubs, recommend widen
  (full int8 range, no domain guarantee needed); if < 0.85x,
  recommend maddubs only with an explicit qs>=-127 guarantee
  enforced at load/quantize.
- H5 (shape scaling): best-variant Gelem/s on shape B
  (1024x3072) within +/-20% of shape A [VM t1] — same per-block
  epilogue density; only act footprint (384 KiB codes) and row
  count change. A large miss means cache/act-stream effects, not
  instruction mix, bound the kernel and the SoA layout needs work
  before integration.

## Hypotheses checked

Two runs (`run1.txt`, `run2.txt`), loadavg1 0.83/0.79 throughout —
quiet window, absolutes quotable [VM t1], cache regime, T=128.
Exactness identical both runs. Medians below are run1/run2.

| # | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H1 | all bit-identical vs AoS reference, f64 ratio <1e-5; maddubs mismatches on -128 edge, widen/scalar exact | 0 mismatches all variants, both shapes (262144 + 131072 outputs); f64 max-abs-diff/max-abs-ref 7.5e-8 (A), 2.5e-7 (B); edge: scalar/widen 0/64, maddubs_b1/b4/b8 56/64 differ | **held**, incl. the -128 domain restriction |
| H2 | maddubs_b4 >=2.5x scalar paired, >=8 Gelem/s | A: 3.11/2.89x, 13.88/13.95 Gelem/s; B: 2.72/3.18x, 14.13/14.15 Gelem/s | **held** |
| H3 | b4 >=1.25x b1; b8 within 0.90-1.15x b4 | b1 paired vs b4 = 0.933/0.932 (A), 0.925/0.921 (B), i.e. b4 only ~1.07-1.09x b1; b8 vs b4 = 1.034/1.026 (A), 1.042/1.027 (B) | b4 leg **failed**; b8 leg held. Weight-load sharing is worth ~7%, not 25% — per-token act load + sign + hsum + epilogue dominate at 32-elem scale granularity |
| H4 | widen_b4 0.65-0.90x maddubs_b4; >=0.85x => recommend widen | widen vs maddubs_b4 paired 0.955/0.947 (A), 0.960/0.942 (B); 13.23-13.54 Gelem/s | prediction **failed** (widen far closer than expected); decision rule fires: **recommend widen** — ~5% price for full int8 range, no qs>=-127 guarantee to enforce at load/quantize |
| H5 | shape B within +/-20% of A | best variant B/A = 14.66/14.30, 14.37/14.24 Gelem/s (+2.5%/+0.9%); widen +2.3%/+1.0% | **held** — instruction mix (hsum/epilogue density), not cache, bounds this form |

What it changes:

- Q8_0 prefill kernel form is settled for integration purposes:
  AVX2 widen (`pmovsx`+`pmaddwd`), token-block B=4, SoA codes +
  pre-decoded f32 scales, ~13.2-13.5 Gelem/s [VM t1 cache T=128],
  bit-identical vs raw-block dequant reference including -128.
  `widen_b8` is the obvious untested follow-up (maddubs B8 bought
  +3-4% over B4); do not claim it until measured.
- The maddubs/ggml sign trick buys only ~5% here and carries the
  -128 correctness hole (56/64 edge outputs wrong); not worth a
  loader-side domain guarantee. This differs from Q4_K, where
  maddubs operands are naturally unsigned/safe.
- Still unpriced (excluded by design, next rows if pursued):
  raw AoS 34 B walking vs the assumed SoA scale-split, Q8_0
  activation quantization cost, decode matvec form, stream-regime
  (weights > L3) rate, and engine dispatch/integration. Synthetic
  scale magnitudes here are larger than typical activations; that
  does not affect integer exactness or instruction mix, but the
  f64-oracle ratio should be re-checked on real-file scales once
  a Q8_0 file is authorised/loaded. Nothing integrated; shipped
  engine untouched.
