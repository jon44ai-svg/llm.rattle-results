# perf-attention-next — decode attention: GQA pair-share (ship) + FMA (flagged)

Machine/threads: **VM, `taskset -c 3` [VM t1]**, unproved Rattle build
(`--unproved -O3 --threads 1`, no simplify notes in `build.log`).
Sibling contention throughout (loadavg 1.25–1.67, recorded per run in
`run{1..5}.txt`); **paired same-round ratio pooled over 5 runs x 6
rounds = 30 pairs per ctx/variant is the claim**, min-ratio (best
sample each) as secondary. Nothing published, no Colab, writes only
in this dir.

Choice: **microbench harness** (`gen.py` -> `attn_next.rt`, 1,442
lines), not an engine copy. Unit = one decode token, all 28 layers,
Qwen3-0.6B shape nq16 nkv8 d128, KV layout `[L][nkv][ctx][d]` f32
(cap=ctx), inputs q,k ~ U[-1.5,1.5], v ~ U[-0.5,0.5] (score std
~0.75). Hot-KV caveat: reps reuse KV (ctx128 KV = 28 MiB shared /
56 MiB naive reads, L3-ish; ctx2048 = 448/896 MiB, streaming). In
real decode 372 MiB of weights stream between layers, so ctx128
ratios are if anything conservative for the traffic halving.

## Current engine path (engine-v15 `attn_decode_simd`, line 2414)

Per q head j (kv=j/2): 4-acc SIMD dot over K rows -> scores[],
scalar exp/denom, probs[] pre-divided in a separate pass, 8-acc
SIMD weighted-V. **No GQA share in decode** — each KV head's K and V
rows are loaded group=2 times (56 MiB/token at ctx128). Prefill
already has the pair-share kernel (`attn_prefill_pair`, line 2624);
decode never got it. That asymmetry is the slice. `--attn w`
(scalar_dot) shares the same structure.

## Variants (all pair = kv outer, heads 2kv/2kv+1 share each K/V load)

| variant | change vs cur | numerics |
|---|---|---|
| `pair` | KV-share only, per-head order identical | **bit-identical** |
| `pair_fused` | pair + drop probs/=denom pass (`p=probs[s]/denom` in V loop, same f32 division) | **bit-identical** |
| `pair_online` | pair + single-pass online softmax (rescale on new max, final vec div) | changes: max_abs 7.5e-8..9.9e-8, rel_l2 3.2e-7..1.25e-6 |
| `pair_vexp` | pair_fused + `Simd::exp()` over score chunks (`use core::simd::StdFloat`) | **bit-identical** (scalarizes to same libm) |
| `pair_fma` | pair_fused + `mul_add` in dot and weighted-V | changes: max_abs 2.3e-8..6.0e-8, rel_l2 2.1e-7..3.8e-7 |
| `pair_fma_vexp` | both | = pair_fma bits |
| `pair_polyexp` | pair_fused + vector poly exp (clamp -40, x/128 Taylor deg7, square x7) | changes: max_abs 1.1e-7..3.7e-7, rel_l2 ~2.4e-6..2.8e-6 |
| `pair_fma_polyexp` | both | ~pair_polyexp error |

Bit-identity asserted in `check.py` over all 57,344 outputs x 3 ctx
for pair/pair_fused/pair_vexp. Error metrics vs cur on the inputs
above; no KL computed for kernel variants (output rel_l2 is the
proxy), KL only for f16 sim below.

## Paired results [VM t1] (30 pairs each; full table in check.txt)

| ctx | pair | pair_fused | pair_online | pair_vexp | pair_fma | pair_polyexp |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1.448 / 1.170 | **1.193 / 1.187** | 1.231 / 1.158 | 1.148 / 1.163 | **1.236 / 1.295** | 1.131 / 1.118 |
| 512 | 1.503 / 1.171 | **1.204 / 1.283** | 1.140 / 1.139 | 1.161 / 1.160 | **1.231 / 1.329** | 1.127 / 1.111 |
| 2048 | 1.220 / 1.280 | **1.169 / 1.286** | 1.113 / 1.157 | 1.223 / 1.170 | **1.237 / 1.362** | 1.161 / 1.176 |

(paired median / min-ratio.) Steal phases make individual paired
medians jumpy (p25 < 1.0 for some variants in check.txt); the
consistent read across ctx and both statistics: pair-share
~1.17–1.20x attention, FMA adds a further ~4–6%, online/vexp/
polyexp add nothing over pair_fused. Scalar exp is therefore not
the bottleneck at these ctx (polyexp replacing 57k exp/token at
ctx128 gains ~0), and online's single pass doesn't beat two passes
once loads are shared — K/V stream interleaving + rescale eats it.

Best absolute (cleanest sample): cur 1.849 / 7.142 / 29.448 ms per
token (ctx128/512/2048, 28 layers) -> pair_fused 1.558 / 5.569 /
22.898, pair_fma 1.428 / 5.376 / 21.628.

## Projection (profile2 decode attention share 10.39% at pos~191)

- pair_fused x1.193 at ctx128 -> **decode +1.7%**; modeled share
  growth (attn ~ctx, weights fixed): ctx512 share ~23.7% -> +4.2%,
  ctx2048 share ~55% -> +8.7%.
- pair_fma x1.236 -> decode +2.0% at ctx~191 (min-ratio x1.295 ->
  +2.4%), more at long ctx. Numerics-changing, needs id/QA gate.
- Prefill attention (4.24%) untouched: prefill already pair-shares;
  fused-div + FMA could apply there too, unmeasured here.

## f16 KV (evaluated, not prototyped as kernel)

Numerics sim in `check.py` (f64 math, KV rounded to f16, 1 layer):
rel_l2 2.4e-4..2.6e-4, max_abs 0.75e-5..3.3e-5, KL(p||p_f16)
mean ~1.3e-8 — quality-wise trivially safe vs FMA/polyexp errors
being 100x smaller in rel_l2 but f16 still tiny. Blocker is
mechanical: no f16 in Rattle core and no public Simd bitcast found
(`bits_to_floats` is pub(crate)), so vector f16->f32 conversion
isn't expressible today; scalar `f16_to_f32` per element would
kill it. Revisit if a bitcast/f16 cast lands; traffic would halve
again (ctx128 shared-f16 = 14 MiB/token per commandcode model).

## Verdict

- **SHIP `pair_fused`** (bit-identical, ~1.19x attention, ~+1.7%
  decode at ctx~191, growing with ctx). Zero precision risk.
- **SHIP-CANDIDATE `pair_fma`** behind the usual gen-id/QA gate
  (rel_l2 ~3e-7, strictly more accurate arithmetic; +~0.3–0.7%
  decode over pair_fused). Needs `use core::simd::StdFloat;`.
  Note FMA also exists on Jon's 3450U (AVX2+FMA) and NEON; verify
  the unproved backend emits vfmadd there, not a libcall.
- **NO-SHIP** online softmax, Simd exp, polyexp for decode
  attention: no gain over pair_fused, all change numerics (vexp
  doesn't, but gains nothing). Online still removes O(ctx) scratch
  if that ever matters; it doesn't here (scores/probs_b already
  allocated).
- f16 KV: deferred on missing vector convert, numerics fine.

## Integration recipe (coordinator)

1. In `attn_decode_simd` (engine-v15 line 2414): if `group == 2`,
   run the pair loop — adapt `attn_prefill_pair` (line 2624) to a
   single token (drop the `t` loop, qb=(2kv)*d, pos as-is), with
   two edits: delete the `probs[s] /= denom` pass and splat
   `probs[s] / denom` / `probs_b[s] / denom_b` in the V loop.
   Keep the scalar_dot branch pair-shared exactly as prefill does
   (exact-order dot per head, K element shared) so `--attn w`
   stays bit-identical too. Fall back to current per-head loop for
   group != 2.
2. Signature: add `scores_b`/`probs_b` params; caller at line 6074
   already allocates both (lines 5740–5741, for prefill). No new
   allocation, no layout change.
3. Optional FMA slice: `a = k.mul_add(q, a)` in dot,
   `o = v.mul_add(p, o)` in weighted-V (both pair and fallback
   paths, and prefill pair if wanted — measure prefill separately),
   plus `use core::simd::StdFloat;` at top.
4. Gate: bit-identical check vs v15 (gen_sha/checksum, `--attn w
   --debug`) for pair_fused; for FMA, gen-id hash + QA, expect
   low-bit logit drift. Bench paired pp128/gen128 + a long-ctx
   decode (ctx512+) where the gain is larger; label [VM t1].

## Files

- `gen.py` — generator (source of truth), `attn_next.rt` generated
- `build.sh` / `build.log` — unproved build, no simplify notes
- `run{1..5}.txt` — raw logs w/ loadavg, checks, raw round times
- `check.py` / `check.txt` — pooling, bit-identity assert, f16 sim,
  projections. Reproduce: `bash build.sh && taskset -c 3 ./attn_next`
