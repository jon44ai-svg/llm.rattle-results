# perf-f16-norm-rope-s451 — F16/BF16 norm + rope tables (s451, Rank 48)

Question: some GGUFs store norms as F16 (ggml type 1) or BF16
(type 30); shipped `engine-v19-kvauto` is F32-centric. Is there
an exact F16/BF16 norm/rope-table path, what error does f16
table *storage* introduce where it is not exact, and does the
halved table bandwidth buy speed [VM t1]?

## Code facts (read from engine-v19-kvauto/engine.rt, pre-run)

- `expect_tensor(is_norm=true)` requires `GGML_F32` (0); any
  F16/BF16 norm tensor rejects at validation. Matvec tensors
  require Q4_K/Q6_K. `type_block` already size-validates F16
  (1 elem, 2 B) but has no BF16 (30) entry, so a BF16 tensor
  fails size validation before the norm check.
- `load_norm` asserts F32 and copies norms out to `Vec<f32>`
  (attn/ffn h, q/k d per layer + output h). Qwen3-0.6B
  (H1024 L28 D128): 28*(2*1024+2*128)+1024 = 65,536 elems
  = 256 KiB f32 / 128 KiB f16-or-bf16.
- RoPE table: `rope_cos`/`rope_sin` f32 `[cap][d/2]`, built
  once with `theta.powf(-2i/d)`, `ang.cos()/sin()`
  (banner `rope_table_bytes = cap*half*8`). cap 256: 128 KiB
  f32; cap 40960: 20 MiB f32 / 10 MiB f16. Per decode token
  only one row (64 cos + 64 sin = 512 B f32) is touched,
  reused across 28 layers.
- Consumers are f32 SIMD (`rmsnorm_into`,
  `rmsnorm_quant_fused`, `head_norm_fast`,
  `qk_norm_rope_kv`, `rope_table_inplace`), all
  `Simd<f32,16>` loads of the weight/table slice. An f16
  storage path must widen 16 lanes per load, Rattle-side via
  the existing `kv16_load` shift trick (no F16C intrinsic in
  the engine; scalar `f16_to_f32` also exists), bf16 via
  `<<16` reinterpret.
- Decode table traffic upper bound: norms ~58k elems/token
  (232 KiB f32, but L2/L3-resident across tokens) + rope row
  512 B, vs ~397 MB of matvec weights/token. Even a free
  halving is <=0.03% of decode bytes.

## Hypotheses

Written before any s451 probe/bench run [VM t1]:

- H1 (exactness, promotion): exhaustive f16->f32 and
  bf16->f32 promotion is exact for every finite value and
  inf, and f32->f16 / f32->bf16 (RNE) round-trips every
  finite/inf f16/bf16 bit pattern identically; only NaN
  payloads are canonicalized by the engine's `f32_to_f16`.
  Therefore (a) accepting F16/BF16 norm tensors and
  promoting at load, and (b) keeping source-f16/bf16 bits in
  storage and widening per use, are both bit-identical vs
  the f32-promoted reference — the row gate passes by
  construction for source-typed norms. Why: f16 (10-bit
  mantissa, exp range inside f32) and bf16 (7-bit mantissa,
  same exponent as f32) are strict subsets of f32 values.
- H2 (exactness, downconversion): storing an F32-source norm
  or the computed f32 rope table as f16 is NOT bit-identical:
  rope cos/sin in [-1,1] get max abs error <= 2^-11
  (4.88e-4, half-ulp at 1.0), RMS ~1e-4; bf16 rope max abs
  error <= 2^-8 (3.91e-3), ~8x worse. Real Qwen3-0.6B norm
  weights (read from the local GGUF, no download) downconvert
  to f16 with max rel error <= 2^-11 and no overflow/
  subnormal cases (expect all |w| in [1e-3, 1e2]); bf16 max
  rel error <= 2^-8. Either would change gen_sha vs the f32
  pin, so downconversion fails the exactness gate and is a
  quality-gated opt-in at best, never a default.
- H3 (paired load speed, realistic sizes) [VM t1]: at
  norm-table size (65,536 elems; 256 KiB f32 fits the 1 MiB
  L2) f16 widening load (F16C and kv16-style shift trick)
  is 0.95-1.10x the f32 load time — L2 bandwidth is not the
  bottleneck, conversion ops eat the saving; bf16 `<<16`
  widening is the cheapest, 1.00-1.15x. At rope-row size
  (128 elems, L1-resident, repeated) f16/bf16 are neutral
  to slower, 0.90-1.05x. Why: tables are cache-resident;
  decode is bound by matvec weight streaming, not tables.
- H4 (paired load speed, streaming ceiling) [VM t1]: for a
  DRAM-sized table (16M elems, 64 MiB f32) f16 storage
  reaches 1.3-1.8x f32 elems/s with F16C widening and
  1.1-1.5x with the shift trick; bf16 similar to F16C.
  This is a ceiling that the real norm/rope access pattern
  (resident, row-wise) never reaches, so H3+H4 together
  predict: no measurable decode/prefill gain from f16 table
  storage; the value is GGUF compatibility (H1) and rope
  memory at long cap (20->10 MiB at cap 40960, lossy per H2).
- Method: `probe.py` (exhaustive promotion/roundtrip, real
  norm + rope downconversion error stats) and `micro.c`
  (interleaved ABBA paired rounds, `taskset -c 3`, median
  ratio, load recorded). C/F16C numbers are an upper bound
  for a Rattle path, which would use the shift trick.

## Results

`probe.py` -> `probe.txt`; `micro.c` (gcc -O3 -march=native,
`taskset -c 3`, load ~1.2) -> `micro.txt` [VM t1]. First micro
version was single-accumulator FMA-latency bound (0.175
ns/elem all variants) and was discarded; shipped version uses
4 accumulators. C widening is 8-wide AVX2; engine
`Simd<f32,16>`/`kv16_load` is 16-wide, so shift-trick op count
per elem is the same but absolute ns/elem will differ.

Exactness (`probe.txt`):

- Exhaustive: f16 finite 63,488 + inf 2, bf16 finite 65,280
  + inf 2 — promotion low-bits zero and RNE roundtrip
  bit-identical for every finite/inf pattern, both formats.
  NaN payloads survive numpy/RNE roundtrip (2046/2046,
  254/254); engine `f32_to_f16` canonicalizes NaN — moot,
  norms/rope are finite-guarded.
- Real norms (Qwen3-0.6B-Q4_K_M.gguf, 113 tensors, 65,536
  elems, |w| 4.05e-6..192): **0 changed** under f32->f16 and
  f32->bf16. All 65,536 values are bf16-exact (low 16 bits
  zero; bf16-origin weights promoted to F32 in the GGUF),
  exponents 109..134, and even the 31 values below 2^-14 are
  f16-representable. Verified independently via struct 'e'
  sampling. So for this model f16 *and* bf16 norm storage are
  bit-identical — but only because of bf16 origin; an
  arbitrary F32 norm GGUF is not guaranteed (checked-exact:
  verify roundtrip per element at load, fall back to f32).
- Rope table downconversion (theta=1e6, d=128): f16 max abs
  err 2.441e-4 (=2^-12), RMS 9.25e-5 (cap256) / 1.071e-4
  (cap4096) / 1.155e-4 (cap40960); ~96.5-99.96% of entries
  change. bf16 max 1.953e-3 (=2^-9), RMS 7.07e-4..9.09e-4.
  Large max_rel values are near-zero sin entries (abs err
  still <= bound). Rotation output error per element
  <= (|a|+|b|)*2.44e-4 for f16.

Paired load bench [VM t1] (`micro.txt`, median paired ratio
vs f32, 11 interleaved rounds):

| workload | f32 ns/el | f16c | f16shift (Rattle path) | bf16 |
|---|---:|---:|---:|---:|
| norm65k (L2) | 0.0895 | 0.996x | **0.422x** | 1.002x |
| rope128 (L1) | 0.0910 | 1.003x | **0.418x** | 0.995x |
| stream16M (DRAM) | 0.3222 | 2.261x | 1.511x | 2.279x |

Resident tables: widening buys nothing (F16C/bf16 neutral),
and the Rattle-realistic f16 shift trick is 2.4x *slower*
than plain f32 load — integer op count dominates when bytes
are already in cache. Streaming ceiling is real (2.26x) but
the norm/rope access pattern never streams.

## Hypotheses checked

- H1 held: exhaustive finite/inf promotion + roundtrip
  identical, both formats. Gate consequence: accepting
  F16(1)/BF16(30) norm tensors and promoting at load
  (`load_norm`: existing scalar `f16_to_f32`; bf16 =
  `bits<<16`), plus `type_block` BF16 (1,2) and
  `expect_tensor` norm types {0,1,30}, is bit-identical vs
  the f32-promoted reference. This compatibility path is the
  deliverable; it changes no numerics, speed, or memory.
- H2 rope held (f16 max 2.44e-4 <= 4.88e-4 bound, RMS
  ~1.1e-4; bf16 1.95e-3 <= 3.91e-3); norm part **failed in
  the favorable direction**: predicted rel err up to 2^-11,
  measured exactly 0 on all 65,536 real norm weights (bf16
  origin). Belief update: checked-exact bf16 norm storage is
  available for bf16-origin GGUFs, gated on a load-time
  roundtrip check + f32 fallback, never assumed. Rope
  downconversion remains lossy and fails the exactness gate.
- H3 held for F16C (0.996x/1.003x) and bf16 (1.002x/0.995x,
  low end of range); **failed for f16shift** (0.422x/0.418x
  vs predicted 0.95-1.10x). Since shift-trick is the only
  f16 widening Rattle currently has, internal f16 table
  storage is a resident-speed loss, not neutral. Next-row
  consequence: do not store norms/rope as f16 for speed;
  bf16 storage is speed-neutral resident.
- H4 held/exceeded: streaming f16c 2.261x, bf16 2.279x
  (predicted 1.3-1.8x), f16shift 1.511x (top of 1.1-1.5x).
  Ceiling unreachable in the real pattern (H3), so no
  decode/prefill gain is predicted from table storage;
  table bytes are <=0.03% of decode weight bytes anyway.

## Verdict

- **Do (exact, Rank-48 core):** F16/BF16 norm *input* path —
  validate types {F32,F16,BF16} for norms, promote to f32 at
  load. Bit-identical gate passes by H1 exhaustive proof;
  unblocks GGUFs whose norms are not F32. Small, contained
  (validation + `load_norm`), no kernel changes.
- **Optional, memory-only:** checked-exact bf16 norm storage
  (verify low-16-zero/roundtrip at load, else f32) saves
  128 KiB and is resident-speed-neutral (1.002x [VM t1]),
  but touches 4 consumer sites incl. fused qk-norm for no
  speed gain. Defer unless memory pressure appears. Note
  source-F16 norms cannot go to bf16 storage exactly
  (10->7 mantissa bits) — promote those to f32.
- **Reject:** f16 internal storage for norms/rope (0.42x
  resident load via the only Rattle widening path; rope
  additionally lossy, max err 2.44e-4) and bf16 rope
  storage as default (lossy 1.95e-3 max, speed-neutral,
  saves 10 MiB only at cap 40960). A long-ctx rope-memory
  opt-in would need its own quality gate like kv-f16; not
  justified by speed.
- No engine change made in this row (probe only, per task);
  no promotion. Implementation row should carry the H1 gate
  as: synthetic F16/BF16-norm GGUF gen_sha == f32-promoted
  reference gen_sha.
