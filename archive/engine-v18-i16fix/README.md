# engine-v18-i16fix — s181: Q4_K i16 reduce wrap is reachable, fixed

Verdict: **reachable overflow in engine-v17**, not just a contract
edge. `q4k_block_sm_simd` summed a 32-subblock in
`Simd<i16,32>.reduce_sum()`; the reachable |sum| is 60960, past
i16. Fixed here by two 16-lane i16 reduces widened to i32
(anchor transform from `../engine-v17/engine.rt`, banner only
otherwise). Bit-identical wherever v17 did not wrap.

## Bound analysis (engine-v17 source)

- Nibble `u`: `byte & 0x0f` / `byte >> 4` → **[0, 15]**, raw GGUF
  weight bits, unconstrained.
- Activation `q`: `quantize_block` takes signed `max` by amax
  (first wins ties), `iscale = -127/max`, `q = min(127,
  nearest_int(iscale*x))`. For finite x, `|x/max| <= 1`, so
  `iscale*x` in [-127, 127] and **q in [-127, 127]**. q=-128 is
  unreachable (no lower clamp exists or is needed); both +127
  (x = -max) and -127 (x = max) are reachable.
- Subblock: 32 consecutive (u, q) pairs under one 6-bit scale.
  Per-product |u*q| <= 1905 fits i16; the 32-sum reaches
  **32*15*127 = 60960 > 32767** (and -60960 < -32768): wraps.
- Constructive reachability through the real quantizer
  (`test_bound.py`, faithful port): x[0]=+1 sets max,
  x[32..64]=-1 ties amax so max is unchanged → q=+127 on the
  whole subblock j=1; packed bytes 0xf0 → high nibble 15.
  Exact 60960, v17 i16 reduce **-4576**. Mirror: subblock x=max
  → q=-127, exact -60960 → **+4576**. No engine invariant
  (RMSNorm output, weights, scales) prevents this input class;
  whether the shipped Qwen weights + a real activation ever hit
  it is luck, not a bound.
- Other i16 accumulators in v17 are already safe by splitting:
  repack/prefill Q4 use 16+16 (|half| <= 30480), Q6 uses 8+8 of
  (u-32) in [-32,31] (|half| <= 8*32*127 = 32512). Only
  `q4k_block_sm_simd` (matvec_q path) was unsplit.

## Fix

Split-16, same shape as the other Q4 kernels: two
`Simd<i16,16>` reduces, each |sum| <= 16*15*127 = **30480**,
widened to i32 before adding. Exact integer arithmetic; no
numerics change on non-wrapping inputs.

## Gates

- `test_bound.py` (`test_bound.txt`): arithmetic bounds,
  constructive quantizer reachability both signs, q-range over
  20k random/extreme blocks, new reduce exact on corners +
  200k random subblocks, old differs iff exact leaves i16.
  PASS.
- `test_i16.rt` (`test_i16.txt`): compiled Rattle regression,
  old -4576/+4576 vs new 60960/-60960, normal-range agreement
  15360. PASS.
- Build (`build.log`): unproved -O3, pinned compiler 01736db1,
  zero `simplify` notes; binary 747,848 B (v17 747,392 B).
- Paris prompt: "The capital of France is **Paris**." [VM t1]
- Bench/gen_sha: see `bench.txt` (paired v17 vs v18, pp128
  gen128, both modes, taskset -c 3 [VM t1]; gen_sha asserted
  `6f9867799d6f` every run — bit-identical normal inputs).
  Contention was severe (loadavg 4.8–8.6, absolutes ~6x
  depressed vs quiet [VM t1]); paired medians: rep pp 0.915 /
  dec 0.894, orig pp 1.064 / dec 1.042 [VM t1], ranges all
  straddle 1 — no measurable cost within noise; sequential
  re-run before quoting absolutes.

## Reproduce

```bash
cd engine-v18-i16fix
bash build.sh                 # transform + tests + v17/v18/test bins to /tmp/s181
ROUNDS=3 python3 bench.py 2>&1 | tee bench.txt
```

Files: `transform.py`, `engine.rt` (generated), `build.sh`,
`build.log`, `test_bound.py/.txt`, `test_i16.rt/.txt`,
`bench.py`, `bench.txt`. Binaries in /tmp/s181, not committed.
Note for merge: notebook ENGINE_DIR/gen_sha unchanged in value
(gen_sha identical), but rule 11 wants the notebook params
checked when this becomes the shipped engine.
