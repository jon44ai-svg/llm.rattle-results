# perf-verify — s200 small-n batched verify kernel spike (2026-12-27)

Machine: **VM, AMD EPYC 9D25, single thread `taskset -c 3` [VM t1]**.
**Severe sibling contention throughout** (loadavg 4.0–7.3 on a
~1.5-CPU quota; absolutes ~5× below quiet, unquotable). Headline is
the **same-round paired ratio c = T_N/T_1**, interleaved rotated
order, median of 5 rounds, reproduced in `run1.txt`/`run2.txt`.

## Verdict: gate FAIL — decode-layout row-lane batching gives c(k=4) ≈ 4.2, not ≤ 2.2

| N (tokens) | meaning | c_matvec paired med [VM t1] | range over 2 runs | c_step est* |
|---:|---|---:|---:|---:|
| 1 | decode | 1.000 | — | 1.000 |
| 4 | literal n=4 | 3.34 | 3.34–3.37 | 3.44 |
| 5 | verify k=4 | **4.12** | 4.03–4.12 | **4.17–4.25** |
| 8 | literal n=8 | 6.96 | 6.96–8.10 | 7.11 |
| 9 | verify k=8 | 7.80 | 7.80–8.44 | 7.97 |

\* c_step est = 0.857·c_matvec + 0.143·N (matvec is 85.7% of the
decode step, profile2; attention/norm/quantize scale ~per-token and
are excluded from this bench). Gate from s169 DESIGN §4:
c(k=4) ≤ 2.2 steps. **Measured ≈ 4.2 — FAIL by ~1.9×.** Even
c_matvec alone (4.03–4.12) fails; the non-matvec term is not the
problem. Per-type split (run2): Q4 c(N=5)=4.19, Q6 c(N=5)=3.80 —
Q6 shares slightly better (nearer bandwidth-bound in decode,
profile2), Q4 is op-bound and shares almost nothing.

## What was built

`verify_bench.c` — one decode step's full matvec aggregate
(596.0M elem, 457.7 MB repacked: 28× q/k/wo/gate/up Q4, v/down
½Q4+½Q6, Q6 logits 151936×1024) in engine-v17 repacked layouts
(Q4 r64-nib, Q6 r32-i8), synthetic weights/activations in valid
ranges (Q6 c∈[−32,31]). Kernel mirrors Rattle decode arithmetic
(i16 half-accumulators, k-split at 16 for Q4 / 8 for Q6 — the s181
bound; scale/min epilogue per 256-block) generalized to N
activation columns sharing each weight load + nibble/i8 extract,
N compile-time specialized {1,4,5,8,9}, AVX2 intrinsics.

Exactness (both runs): scalar-oracle bitwise match on dedicated
Q4 128×512 + Q6 64×512 matrices, all 9 tokens (`bad=0`);
batched-vs-single bitwise match on aggregate gate shape, all
9 tokens. So the arithmetic form is verify-safe (gen_sha identity
preservable); it is just not fast enough.

## Why sharing buys only ~20%

Decode matvec is kernel/compute-bound, not stream-bound (s118
roofline; Q4 at 12.6 GB/s vs 38.1 GB/s triad [VM t1]). The shared
part — weight load + nibble extract + cast — is a minority of ops;
the dominant `vpmullw` lane multiplies scale exactly with N
(1 lane-mult per elem-token). Hence c ≈ 0.82·N, not ~2. This
confirms s169's roofline argument from the other side: c(k=4)=2.2
means matching prefill's per-token rate (64.39 tok/s, tlane/VNNI
dot at ~38 Gelem/s) at n=5, which row-lane i16 multiply
(~1 elem/lane-instr) cannot do at any N.

## What a passing verify kernel needs (next spike, not this one)

A dot-product form, not row-lane multiply:
- **VNNI subblock-packed dot**: permute k so `vpdpbusd` lanes are
  Q4 subblocks j=0..7 (8 accumulators over k-groups of 4), then
  scale-madd + horizontal fold per 256-block. Pure-dot roofline
  ~44 Gelem/s cache [VM t1] (s133); epilogue fold is the risk.
  Needs a verify-specific weight repack (unpacked u8, ~596 MB)
  or on-the-fly nibble expansion — memory/convert cost to weigh.
- Or **tlane-8**: token lanes in 128-bit vectors (N=5 in 8 lanes,
  3/8 waste), reusing prefill arithmetic at small width.
- Either must re-clear: c(k=4) ≤ 2.2 paired [VM t1] on a quieter
  VM (contention here inflates absolutes; paired c reproduced
  within ~2% across runs, so the FAIL is not a contention artifact),
  bit-identical logits vs 5 decode steps, then s169's α gate
  (prompt-lookup pooled α≈0.25–0.29 still fails at c=2.2;
  copy/JSON or a real draft model only).

Recommendation: **do not integrate row-lane batched verify.**
Speculation stays NO-GO until a VNNI/tlane verify spike passes
c ≤ 2.2; that spike is also the multi-token decode kernel other
work wants, so it remains worth doing — as a new layout, not a
generalization of the decode kernel.

## Reproduce

```bash
bash build.sh && taskset -c 3 ./verify_bench 5
```

Files: `verify_bench.c`, `build.sh`, `run1.txt`, `run2.txt`.
