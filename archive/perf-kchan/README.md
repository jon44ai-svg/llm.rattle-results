# perf-kchan — kchan128 KV prototype vs f16 (s216, 2026-12-27)

Answers s203's open question: does the quality-passing per-channel Q8
KV form beat f16 KV on speed, or only on bytes? **Only on bytes.**
Best kchan128 variant is ~0.87× f16 attention at ctx1024 and
~0.92× at ctx4096 [VM t1 contended, paired median]; it halves KV
bytes again vs f16 (59,136 vs 114,688 B/tok). Memory play for
long ctx, not a speed play. f16 remains the default.

## Design

K int8 codes (stored u8 = code+128), scale per (layer, kvhead,
128-token block, channel) f32; V int8 per-row scale (s203
`kchan128-vtok`). Streamable with 128-token block buffering on
write (prefill naturally blocks; decode must buffer K rows until a
block fills or quantize the tail block with its partial amax —
tail handling not prototyped here).

Variants (`kchan.c`, decode attention, Qwen3-0.6B shape 28L nq16
nkv8 d128 GQA2, `taskset -c 3` [VM t1], EPYC 9D25, loadavg
~1.7–2.4 during final run; paired same-round ratio vs f16 is the
claim, absolutes are not):

- `kchan128-f`: q prescaled by channel scales per block
  (q_c·scale_c), float dequant dot, −128·Σqsf offset correction.
- `kchan128-i127g{4,8,16}`: prescaled q additionally quantized
  ±127 per channel-group (4/8/16 groups), `vpdpbusd` integer dot.
  Stored K is channel-permuted at quantize-on-write so dpbusd acc
  lanes are group-pure (g4: lane pair per group; g8: lane per
  group) — single accumulator, no per-group reduction, no K
  rowsum stored (offset correction uses Σqs per group, known at
  q-prep). q-prep (prescale+quantize) is included in timing,
  amortized over the 128 rows of a block.
- `kchan128-m63g8`: ±63 maddubs (AVX2) form.
- Controls: `f16K-vq8` (isolates V-q8 accumulate cost),
  `kchan128-i127g4-vf16` (86,912 B/tok hybrid).

## Bytes/token (28L × 8kv × d128)

| format | B/tok | ctx32768 KV |
|---|---:|---:|
| f32 | 229,376 | 7.02 GiB |
| f16 | 114,688 | 3.51 GiB |
| kchan128-vf16 | 86,912 | 2.65 GiB |
| kchan128-vtok | 59,136 | 1.80 GiB |

(59,136 = K8 28,672 + K scales 896 + V8 28,672 + V scales 896;
K scales f16 would give 58,688, untested quality.)

## Speed [VM t1 contended, paired median vs f16, results.txt]

| variant | ctx1024 (15 rounds) | ctx4096 (9 rounds) |
|---|---:|---:|
| kchan128-f | 0.881 | 0.933 |
| kchan128-i127g4 | 0.872 | 0.916 |
| kchan128-i127g8 | 0.858 | 0.910 |
| kchan128-i127g16 | 0.410 | 0.424 |
| kchan128-m63g8 | 0.666 | 0.703 |
| f16K-vq8 (control) | 0.935 | 0.959 |
| kchan128-i127g4-vf16 | 0.939 | 0.925 |

- No kchan form beats f16 at either ctx; ratio improves with ctx
  (bytes matter more) but does not cross 1.0 by ctx4096. A ctx32k
  point (where f16 KV is 3.51 GiB and DRAM-bound) is unmeasured —
  the only regime where kchan could plausibly win on speed.
- Integer dot does not rescue it: g4 ≈ float form. The costs are
  q-prep per block (prescale+quantize, scalar-heavy here — a fully
  vectorized prep is the obvious unimplemented optimization),
  V-q8 accumulate (~4–6% by the f16K-vq8 control), and int8→f32
  converts; halved bytes don't pay for them at ctx ≤4096.
  Contrast s150 per-row q8i (1.46–1.80× vs f32): that form had no
  per-block q-prep and is quality-dead on real KV (s203).
- g16/m63 are not competitive (per-group reduction / maddubs
  path); drop them.

## Quality replay (real KV, s203 dumps, replay.py)

Gate cos_min ≥ 0.99, KL_max ≤ 1e-2, 16 steps × 28L × 16 heads,
ctx≈2.2k, both prompts (full: replay_results.txt):

| variant | prose cos_min / KL_max | code cos_min / KL_max | gate |
|---|---|---|---|
| f16 | 0.99999 / 7.0e-6 | 0.99999 / 7.5e-6 | PASS |
| kchan128-f | 0.99509 / 2.0e-3 | 0.99778 / 9.8e-4 | PASS |
| kchan128-i127 (g1) | 0.98455 / 2.5e-2 | 0.98433 / 1.2e-2 | **FAIL** |
| kchan128-i127g4 | 0.99076 / 6.2e-3 | 0.99243 / 7.3e-3 | PASS |
| kchan128-i127g8 | 0.99327 / 3.5e-3 | 0.99167 / 3.2e-3 | PASS |
| kchan128-i127g16 | 0.99483 / 2.8e-3 | 0.99626 / 2.1e-3 | PASS |
| kchan128-m63g8 | 0.98809 / 1.0e-2 | 0.98883 / 1.2e-2 | **FAIL** |

New here: quantizing prescaled q to a single ±127 scale (g1)
breaks the gate — outlier channel scales make qsf itself
heavy-tailed. Grouping q scales (g4+) restores PASS with margin
growing in g; maddubs ±63 does not pass even at g8. So if kchan
is ever integrated, i127g4/g8 or the float form are the
quality-valid options; g4 is fastest and passes both prompts,
g8 has more margin at ~1% speed cost.

## Recommendation

1. Do not integrate kchan128 for speed at ctx ≤4096; f16 KV
   (s149/s188) stays default. This closes s203 recommendation 2's
   speed question at these ctx points [VM t1 contended — quiet
   re-bench owed before quoting absolutes, paired ratios are
   consistent across 3 runs].
2. Keep kchan128-i127g4 (or -f) as the documented fallback if a
   ctx≥16k–32k memory-bound target appears (1.80 GiB vs 3.51 GiB
   at ctx32768); gate then on a ctx32k paired bench vs f16,
   decode tail-block handling, and end-to-end gen/QA (s150
   gates 2–3 still owed).
3. Vectorized q-prep is the first optimization if revisited;
   current prep is scalar prescale + strided amax.

Rerun: `./run.sh` (bench, ~20 s contended);
`python3 replay.py <s203 kv dump> <label>` (quality, minutes
under contention; dumps are gitignored in perf-real-kv, regenerate
via its run.sh).
