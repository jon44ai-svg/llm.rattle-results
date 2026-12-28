# perf-kvwrite-s423 — SIMD kv_write copy (s423, Rank 20)

Base: shipped `engine-v19-kvauto/engine.rt` (candidate copy in
this dir only; no promotion). Model Qwen3-0.6B-Q4_K_M
(nkv=8, d=128, 28 layers), [VM t1] `taskset -c 3`.

## Premise check (before experiment)

Row premise "kv_write scalar copy 0.68% of decode"
(profile2, pre-s146) is **stale for the shipped engine**:
s146 `qk_norm_rope_kv` already SIMD-stores K (RoPE output
direct to kcache) and SIMD-copies V for d==128, `--kv f32`
(the default). Remaining scalar kv_write in kvauto:

1. `--kv f16`, d==128: per 16-lane chunk, `.to_array()` +
   scalar `f32_to_f16` x64/head (K lo/hi, V lo/hi).
   28*8*128*2 = 57,344 scalar conversions/token.
2. d!=128 fallback: fully scalar K/V copy (f32 and f16).

Candidate: branchless Simd<u32,16> f32->f16 (RNE, subnormal,
inf/NaN, overflow — same semantics as scalar `f32_to_f16`)
+ Simd copy in d!=128 f32 fallback (16-chunk + scalar tail);
d!=128 f16 uses the vector converter per 16-chunk + tail.

## Hypotheses

Committed before any s423 build/run. Metric [VM t1].

- H1 exactness (pass/fail): candidate pp128/gen128 gen_sha
  == shipped pins: `--kv f32` `6f9867799d6f`, `--kv f16`
  `4a9dee8c4031`. Why: copy/conversion only; vector RNE
  replicates scalar bit-for-bit incl. ties/subnormals.
  Cache bytes bit-identical follows if conversion is exact
  on all inputs — checked separately by exhaustive-boundary
  + random python model of the vector algorithm vs scalar
  semantics (all exp x frac boundary classes, >=2M random
  bit patterns, 0 mismatches predicted).
- H2 f32 decode paired ratio candidate/base = 1.000
  (0.995-1.005): d==128 f32 path untouched, so the row
  gate "quiet paired decode >=1.005" **cannot pass in
  default mode** — premise already shipped in s146.
  Predicted verdict for default mode: park/no-op, not a
  regression hunt.
- H3 f16 decode paired ratio >=1.005 (predicted
  1.005-1.020): removing 57,344 scalar conversions/token
  (~0.2-0.5 ms of a ~30 ms step, cf. profile2 scalar
  kv_write 0.227 ms/step for plain copy) for ~3.6k vector
  ops. Pass line 1.005, paired interleaved, taskset 3.
- H4 micro-probe (C AVX2 branchless emulation of the same
  op sequence vs scalar f32_to_f16 loop, 57,344 elems,
  paired interleaved [VM t1]): SIMD >=3x scalar
  (predicted 3-8x); scalar >=0.15 ms/token-equivalent.
  Proxy only — engine paired ratio (H3) is the gate.
- H5 build: unproved -O3, exactly one known simplify note
  (attn_head_prefill_simd_f16, as kvauto). d!=128 path:
  exactness by construction (chunk copy + tail, same
  values); no d!=128 model on VM, so no engine gate there
  — stated, not claimed.
- Load caveat: VM shared; if loadavg >~2 during engine
  bench, H3 is inconclusive (not failed) and the row parks
  on exactness + micro, per task instructions.

## Hypotheses checked

- H1 exactness: **held.** Vector-algorithm python model vs
  scalar semantics: 2,042,496 patterns (all sign x exp x
  frac boundary classes + 2M random), 0 mismatches
  (`check.txt`). Candidate pp128/gen128 gen_sha f32
  `6f9867799d6f`, f16 `4a9dee8c4031` = shipped pins;
  bench gen64 single sha per mode across base+cand
  (f16 `abee7ac0b291`, f32 `ce659502ff46`). Cache bytes
  bit-identical by exact conversion + identical stores.
- H2 f32 decode: **failed as predicted-range, in the
  flattering direction** — paired median 1.0119
  [1.0142/1.0113/1.0119], loadavg1 1.7-2.0, absolutes
  ~30-32 tok/s. d==128 f32 code untouched, so this is
  binary-layout/noise, not kv_write. It sets the noise
  floor: ~±1.2% paired at this load. Row gate >=1.005 in
  default mode remains meaningless (already SIMD, s146).
- H3 f16 decode >=1.005: **not established / failed.**
  First bench (loadavg1 2.4-3.9, absolutes 6.8-29.6
  tok/s) median 1.0620 — steal noise, discarded as gate
  evidence. Quieter rerun (loadavg1 1.3-1.7, absolutes
  28.9-31.1 tok/s, `bench2.txt`): median paired 0.9864
  [0.9783/0.9970/1.0175/0.9859/0.9864]. Below pass line
  and below the f32 layout-noise control. Why: in-engine
  scalar conversion is cheaper than the micro proxy
  (predictable branches, superscalar; no F16C emitted in
  either binary — objdump vcvtps2ph count 0/0), while
  branchless Simd<u32,16> pays ~30 vector ops incl. 36
  variable-shift sites (vpsrlvd/vpsllvd) per binary.
- H4 micro: **held as proxy, misleading as predictor.**
  C AVX2 branchless vs scalar, 57,344 elems, paired
  interleaved taskset 3 (`micro.txt`): exact 0/57344,
  median ratio 4.40x, scalar ~1.52 ms/token-equiv,
  SIMD ~0.35, saved ~1.18 (loadavg ~2.9, absolutes
  inflated). Engine did not reproduce it (H3) — gcc
  scalar loop != Rattle/LLVM scalar codegen in situ.
- H5 build: **held.** Candidate 882,848 B vs base
  870,336 B, one known simplify note each. d!=128 path
  exact by construction, no engine gate (no such model).
- Load caveat: **fired.** Quiet gate impossible this
  shift (loadavg1 never <1.26); per instructions the
  engine gate parks on exactness + micro.

## Verdict: PARKED (candidate kept, not promoted)

Exactness proven; speed not. Default-mode kv_write was
already SIMD (s146) so the row as written is done-by-
prior-work for f32; the f16 remainder does not clear
>=1.005 with this branchless formulation. Next attempt
if revived: narrower Simd<u32,8>, or normal-range fast
path with scalar fixup for rare lanes, benched quiet
with an A/A layout control (H2 shows 1.012 is noise).
Files: transform.py, engine.rt (candidate), build.sh,
check.py/check.txt, bench.py/bench.txt/bench2.txt,
micro.c/micro.txt. Binaries /tmp/s423 (not committed).
