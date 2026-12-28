# perf-rope-table-s475 — decode rope table cache exact probe (s475, 2026-12-28)

Foreign-C micro spike + audit only; shipped `engine-v19-kvauto`
and candidate `engine-v19-kvauto-decode2` untouched, nothing
integrated, no promotion (Jon's call). Disjoint dir on
`quill/s475`. No downloads, no VNNI, no Qwen 3.5/3.8/4.
Disjoint from s451 (f16/bf16 table *storage*: lossy for rope,
0.42x resident via shift trick — rejected there) and s146
fusedrope (norm+rope+KV fusion, shipped): this row prices the
table *itself* — build cost, per-token row access, and exact
alternatives that keep f32 values bit-identical.

## Audit (read from engine-v19-kvauto/engine.rt, pre-run)

- Table: `rope_cos`/`rope_sin` f32 `[cap][d/2]`, built once at
  startup (`engine.rt:7456`): for every `(pos, i)`,
  `freq = theta.powf(-2i/d)`, `ang = pos*freq`,
  `cos=ang.cos()`, `sin=ang.sin()`. `freq` depends only on `i`,
  so `powf` is recomputed `cap` times per `i` (cap*64 powf for
  d=128). Banner `rope_table_bytes = cap*half*8` (cap 256 =
  128 KiB, cap 4096 = 2 MiB, cap 40960 = 20 MiB).
- Decode consumer `qk_norm_rope_kv` (d==128, `:2734`): per
  layer, per head (nq=16 Q + nkv=8 K for Qwen3-0.6B), per
  16-lane chunk (4), it reloads `cv`/`sv` `Simd<f32,16>` from
  row `pos` — the same 512 B row, 24 heads x 4 chunks x 2 =
  192 vector loads/layer, x28 layers = 5376 loads/token, all
  nominally L1 hits on one row. Whether Rattle/LLVM CSEs these
  across head iterations (q/k stores in between) is unknown;
  the C micro prices reload-vs-register-hoist as the bound.
- Prefill touches each position's row once per layer (chunk
  loop), so every table row is used ~28x in prefill and the
  decode row 28x per token. No row is built unused except
  positions past an early stop, and `cap = prompt+gen` bounds
  that waste to the un-generated tail.
- Exact alternatives priced:
  1. `freqhoist` build: compute `freq[64]` once (64 powf),
     then `ang=pos*freq[i]`, cos/sin per element. Same powf
     inputs => same freq bits, same ang, same libm calls.
  2. `onfly` row cache: keep only `freq[64]` (256 B); per
     token compute the 64 cos + 64 sin for `pos` once into a
     512 B row buffer, reuse across all 28 layers/24 heads.
     Deletes the table (memory + build) at a per-token trig
     cost. Prefill would compute each row once per position
     (same total trig as freqhoist build, spread out).
  3. `hoist` apply: load cv[4]/sv[4] vectors once per layer
     (or token) and reuse across heads vs shipped reload.
  4. `sincosf` row compute: one glibc call per i instead of
     cosf+sinf — exact only if bits match separate calls.

## Hypotheses (written before runs, rule 12)

Machine [VM t1], `taskset -c 3`, interleaved paired rounds,
A/A control, median paired ratio; load recorded (parallel
wave contention expected, absolutes steal-affected).

- H1 (exactness): `freqhoist` table is bit-identical
  (memcmp) to shipped-formula table for cap 4096, d=128,
  theta=1e6 (Qwen3-0.6B) and theta=1e4 synthetic; `onfly`
  rows bit-identical for every pos < 4096. Why: identical
  powf inputs, identical `pos*freq` f32 mul, identical
  cosf/sinf calls — only hoisting/reordering of *when* the
  same calls happen. `sincosf` predicted NOT guaranteed:
  glibc may use a different kernel; expect 0 or few-ulp
  diffs on some entries — if any bit differs it fails the
  exact gate regardless of speed.
- H2 (build cost) [VM t1]: shipped build at cap 4096
  (262144 powf+cosf+sinf) costs 8-30 ms; `freqhoist`
  (262144 cosf+sinf, 64 powf) is 1.5-3x faster; at cap 256
  shipped build 0.5-2 ms. Why: powf is the most expensive
  of the three libm calls and is cap-fold redundant.
  Consequence if held: freqhoist is a free exact startup
  win, largest at long cap (cap 40960: shipped 80-300 ms).
- H3 (onfly per-token cost) [VM t1]: computing one row
  (64 cosf + 64 sinf scalar) costs 1-5 us/token. Decode
  step is ~33 ms at 30 tok/s [VM t1], so onfly adds
  0.003-0.015% of decode — unmeasurable in-engine — while
  deleting cap*512 B table + its build. Break-even vs
  freqhoist build: onfly total trig for T generated+prompt
  positions equals freqhoist build trig at T=cap, so onfly
  never loses on trig count and wins whenever generation
  stops early or cap >> positions actually used; it loses
  only the (tiny) per-token latency placement. Predicted
  verdict: onfly exact + memory/startup win, decode-neutral.
- H4 (apply reload vs hoist) [VM t1]: rope apply for
  24 heads x d128 (q+k, no norm/KV in micro) reload-form
  vs register-hoisted cv/sv: hoist 1.00-1.25x faster in
  the isolated micro (192 L1 loads/layer-equivalent vs 8),
  but apply itself is <=1% of decode (s146 ceiling:
  head_norm+rope 0.33% decode), so even 1.25x micro =
  <=0.1% decode — below paired-bench resolution under
  contention. A/A spread predicted 0.97-1.03; if A/A
  spread exceeds the hoist effect, H4 is inconclusive
  in-engine and hoist is not worth code churn alone.
- H5 (cache footprint): decode row (512 B) stays L1 across
  layers only if matvec streams between layers don't evict
  it — they do (MBs of weights per layer), so each layer's
  first cv/sv load is an L2/L3 hit on a 2 MiB (cap4096)
  table, subsequent heads L1. Onfly row buffer (512 B,
  written once/token) has the same eviction profile.
  Predicted: no measurable difference; footprint argument
  favours onfly only at cap 40960 (20 MiB table vs 256 B
  freq) for RSS, not speed.

## Method

`probe.c` (gcc -O3 -march=x86-64-v3 + AVX512F for __m512
mirroring engine Simd<f32,16>; no VNNI intrinsics):
exactness memcmp first, then paired interleaved timing of
build variants (cap 256/4096/40960), onfly row compute,
apply reload/hoist/A-A. Checksums printed so nothing is
optimized away. C/libm numbers bound the Rattle path
(same libm cosf/sinf/powf family; Rattle f32::cos lowers
to libm — assumed, flagged if build log says otherwise).

## Results [VM t1, taskset -c 3, loadavg 7.7-9.7 — heavy wave contention]

Two runs (`run1.txt`, `run2.txt`), absolutes steal-inflated,
paired ratios + exactness are the claims.

Exactness (both runs identical):
- `freqhoist` memcmp-identical to shipped formula, cap 4096,
  theta=1e6 and theta=1e4. `onfly` rows identical 4096/4096
  positions, both thetas.
- `sincosf` also bit-identical on this glibc (0/524288 entries
  differ, max 0 ulp) — but that is a glibc-version property,
  not a portable guarantee, and it was not faster
  (3.69-3.80 us/row vs onfly 3.70-3.99). No reason to use it;
  Rattle has no sincos surface assumed.
- Apply reload vs register-hoist: q/k memcmp-identical over
  256 positions.

Build (median ms/build, paired speedup cur/freqhoist):
| cap | table | cur r1/r2 | freqhoist r1/r2 | paired |
|---:|---:|---:|---:|---:|
| 256 | 128 KiB | 1.91/2.78 | 0.73/1.06 | 2.53/2.66x |
| 4096 | 2 MiB | 52.7/62.4 | 19.9/26.0 | 2.78/2.54x |
| 40960 | 20 MiB | 653/602 | 286/271 | 2.31/2.34x |

Onfly row: 3.70/3.99 us per token (64 cosf+64 sinf scalar,
contended; quiet likely ~2-3 us). Apply 24 heads: reload
2.79/2.36 us, hoist 2.26/1.20 us, A/A 3.69/3.33 us;
paired hoist 1.23/1.43x but paired A/A 0.88/0.71 — A/A
spread exceeds the effect, so apply numbers are
contention noise, not a measurement. Reload apply x28
layers = 66-78 us/token upper bound = ~0.2% of a 33 ms
decode step, consistent with the s146 ceiling.

## Hypotheses checked

- H1 held (stronger than predicted): freqhoist + onfly
  bit-identical everywhere tested; sincosf also identical
  here, contrary to the "expect diffs" lean — recorded as
  glibc-local, not relied on.
- H2 direction held, absolutes failed high: paired
  freqhoist speedup 2.31-2.78x (predicted 1.5-3x) at all
  caps; absolute ms exceeded predictions (cap4096 cur
  53-62 ms vs 8-30 predicted) under loadavg ~8-10, so
  quiet absolutes remain unmeasured — ratio is the claim.
  Free exact startup win, grows with cap.
- H3 held: onfly 3.7-4.0 us/token contended (predicted
  1-5), ~0.01% of decode step. Deletes table + build.
  Integration caveat found in audit: prefill is
  layer-outer/token-inner (`engine.rt:7618`), so onfly
  prefill needs a per-chunk row cache
  ([chunk][64] cos+sin, 32 KiB at chunk 64, computed once
  per chunk) — recomputing per layer would be 28x trig
  (~14 ms per 128-pos prefill) and lose. Decode needs one
  512 B row buffer computed before the layer loop.
- H4 inconclusive: A/A paired 0.88/0.71 under contention
  swamps the hoist effect (1.23/1.43x nominal). Ceiling
  math still bounds any hoist gain at <=0.2% decode
  (whole apply) and realistically <=0.05%; not worth a
  quiet re-bench or code churn on its own. If
  qk_norm_rope_kv is touched for onfly anyway, passing a
  row slice (pos=0) instead of table+pos is the natural
  form and lets the compiler hoist or not.
- H5 untested directly (no perf counters); footprint
  facts stand: onfly state is freq 256 B + row 512 B
  (+32 KiB chunk cache in prefill) vs cap*512 B table
  (20 MiB at cap 40960). RSS/startup argument only.

## Verdict

- **Do (exact, trivial): freqhoist build** — hoist
  `theta.powf(-2i/d)` out of the pos loop in the table
  build. Bit-identical by construction + memcmp here;
  2.3-2.8x faster table build [VM t1 paired, contended],
  saving ~1.2-1.7 ms at cap 256 and ~320-370 ms at
  cap 40960 (contended absolutes). One-loop change, no
  consumer/plumbing change. Gate on integration:
  gen_sha `6f9867799d6f` pp128/gen128 + Paris unchanged.
- **Do next (exact, small plumbing): onfly row cache** —
  freq[64] + per-token decode row + per-chunk prefill row
  cache; deletes cap*512 B table and remaining build
  (another 0.7-1.1 ms at cap 256, 271-286 ms at cap
  40960 contended) for 3.7-4.0 us/token trig (~0.01%
  decode). Worth it for long-cap startup/RSS and early-
  stop waste; decode-neutral. Same gen_sha/Paris gate,
  plus a long-cap (4096+) tiny-model identity check.
- **Reject/defer:** register-hoist apply as a standalone
  change (inconclusive, <=0.05% ceiling), sincosf (no
  gain, non-portable exactness), f16 table storage
  (already rejected s451, lossy).
- No engine change in this row (probe only); no promotion.
  C/libm exactness transfers to Rattle only if its
  f32::powf/cos/sin lower to the same libm calls with the
  same argument bits — the gen_sha gate on integration
  is the proof, this probe is the prediction.
