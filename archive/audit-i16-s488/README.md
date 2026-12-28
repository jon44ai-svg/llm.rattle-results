# audit-i16-s488 — i16 reduce/accumulate audit, all paths exact? (s488, 2026-12-28)

Audit only; shipped `engine-v19-kvauto`, candidates
`engine-v19-kvauto-decode2` / `-threaded` untouched, nothing
integrated, no promotion (Jon's call). Disjoint dir on
`quill/s488`. No downloads, no VNNI, no Qwen 3.5/3.8/4.
Exactness audit (no perf claim, no bench): bounds proof per
i16 site + adversarial wrap simulation (`audit.py`, Python
stdlib, deterministic) vs i32 oracle.

Scope "all paths": every i16 arithmetic/storage site in the
shipped engine (decode repack + orig fallback, prefill orig
tlane/n4/n8 + repack q4/q6/q6_n8, quantizer scalar+SIMD,
ActsT, argmax reuse), the same inventory in decode2/threaded
candidates, and the proved crates' `vpmaddubsw` pair sums.
Historical engine-v*/spike dirs are out of scope (superseded;
s181 already fixed the one reachable wrap there).

## Hypotheses (written before runs, rule 12)

- H1 (inventory): shipped i16 sites fall into exactly four
  shapes — (a) 16-term Q4 acc/reduce: nibble [0,15] x q,
  (b) 8-term Q6 acc: c=(u-32) [-32,31] x q, (c) Q6 orig
  paired add of 2 products, (d) bsums 16-term sum of q —
  plus range-trivial casts/storage. Why: grep inventory read
  pre-run; every kernel splits subblocks 16+16 (Q4) or 8+8
  (Q6) before widening to i32.
- H2 (exact under AllQ8): with q in [-127,127] every shape
  is i16-exact, worst |sum| = Q6 8-term 8*32*127 = 32512
  (margin 255 to 32767), Q4 16*15*127 = 30480, paired
  2*32*127 = 8128, bsums 16*127 = 2032. Simulation with
  adversarial extremal patterns will show 0 wraps.
- H3 (producer dependence): exactness is conditional on the
  quantizer never emitting q = -128. If q=-128 existed, Q6
  8-term accs (decode r32, prefill tlane/n8/rep/rep_n8)
  wrap (8*32*128 = 32768 -> -32768) while Q4/bsums/paired
  stay exact. The quantizer has no lower clamp, so the
  [-127,127] range must follow from iscale=-127/max with
  |x| <= amax plus f32 rounding slack << 0.5; adversarial
  f32 simulation (ties, huge/tiny amax, guard boundary)
  will show qs in [-127,127] always.
- H4 (candidates): decode2/threaded change unroll/order
  only; term counts per i16 acc identical to shipped, so
  the same bounds apply. Why: diff of i16 sites pre-read.
- H5 (proved crates): vpmaddubsw pair sums bounded
  2*15*127 = 3810 (Q4) / 2*63*127 = 16002 (Q6 u6), exact
  under AllU4/AllU6 x AllQ8 contracts already in the crate
  headers; no new exposure.

## Audit table (shipped engine-v19-kvauto; line nos at audit)

Producer contract: `quantize_block` (1182, SIMD; scalar twin
1125 uncalled) emits qs in [-127,127] (H3 below), bsums =
16-q sums in [-2032,2032]. `quantize_repack` copies both into
ActsT unchanged. All weight-side i16 values are nibbles
[0,15], centered Q6 c in [-32,31], or u8/i8 casts (exact).

| path | fn | i16 shape | worst |sum| | margin |
|---|---|---|---|---|
| quantizer bsums | quantize_block:1262 | reduce16 of q | 2032 | 30735 |
| quantizer narrow | quantize_block:1253 | i32->i16->i8, v in [-127,127] | — | exact cast |
| decode orig Q4 | q4k_block_sm_simd:1332 | 2x reduce16 nibble*q (s181 split) | 30480 | 2287 |
| decode orig Q6 | q6k_block_t_simd:1360 | paired add 2 c*q, then i32 | 8128 | 24639 |
| decode repack Q4 | q4_sm_nib64:1805 | 4 accs x 16 terms nibble*q | 30480 | 2287 |
| decode repack Q6 + argmax/logits | q6_t_r32:1629 | 2 accs x 8 terms c*q | **32512** | **255** |
| prefill orig Q4 tlane | q4k_block_sm_tlane:2139 | 2 accs x 16 | 30480 | 2287 |
| prefill orig Q4 n4 | matmat_n4_q4:2365 | 8 accs x 16 | 30480 | 2287 |
| prefill orig Q6 tlane | q6k_block_t_tlane:2213 | 2 accs x 8 | 32512 | 255 |
| prefill orig Q6 n8 | matmat_n8_q6:2519 | 16 accs x 8 | 32512 | 255 |
| prefill repack Q4 | matmat_rep_q4:5648 | 8 accs x 16 | 30480 | 2287 |
| prefill repack Q6 | matmat_rep_q6:5785 | 2 accs x 8 | 32512 | 255 |
| prefill repack Q6 n8 | matmat_rep_q6_n8:5891 | 16 accs x 8 | 32512 | 255 |
| storage | wu/wc/wu_all/wc_all, bsums, ActsT | nibble [0,15] / c [-32,31] / bsums | — | exact |
| casts | u8->i16 bytes, scales/mins u8, Q6 scales i8 | widening | — | exact |
| proved crates | maddubs_dot / _u6 vpmaddubsw | pair sum | 3810 / 16002 | exact under contract |

Partial sums: triangle inequality, same bound at every step.
Products alone: Q4 <= 1905, Q6 <= 4064. After the i16 stage
everything widens to i32 before scale/bsums-pair adds
(bsums pair added in i32, :1334/:1866). No other i16
arithmetic exists in the shipped file: inventory scan
(`audit.py`) = 137 i16 lines / 17 fns, all accounted above
(+ `q8k_zero`, ActsT alloc in main, 1 storage line each).

## Hypotheses checked

- H1 inventory: **held.** 4 shapes + casts/storage; scan
  output in `run.txt`.
- H2 exact under AllQ8: **held.** Adversarial simulation
  20k trials/shape (extremal/alt/random/sparse), 0 wraps;
  worst sums exactly the predicted bounds. Tightest is Q6
  8-term: 32512, margin 255 (0.78% of range) — exact but
  with no headroom for a wider split: 9 terms would wrap
  (9*4064 = 36576). Any future Q6 unroll must keep <=8
  terms per i16 acc (or split 4+4+... in i32).
- H3 producer dependence: **held, and it is the one real
  caveat.** q=-128 would wrap every Q6 8-term acc
  (32768 -> -32768; decode r32/argmax, prefill
  tlane/n8/rep/rep_n8) while Q4/bsums/paired stay exact.
  Quantizer never emits it: no lower clamp, but
  |iscale*x| <= 127*(1+2^-22) = 127.000030 << 127.5
  rounding threshold, and 3035 adversarial f32 blocks
  (amax ties both signs, scales 1e-36..3e38, random) all
  gave qs in [-127,127]. This matches the known s173/
  PRODUCER-OBLIGATIONS gap: AllQ8 is load-bearing for Q6,
  not just Q4. Recommendation (not done here, Jon's call):
  a debug assert qs>=-127 in quantize_block, or document
  the 8-term cap at q6_t_r32 — cheap insurance if the
  quantizer ever changes (e.g. a -128-emitting variant).
- H4 candidates: **held.** decode2 = 155 i16 lines (unroll
  x8 Q4 / x4 Q6 in decode kernels), threaded = 137 (range
  fns renamed); same 17 fns, same terms/acc (16 Q4, 8 Q6),
  same bounds. No candidate introduces a wider i16 acc.
- H5 proved crates: **held.** Pair bounds 3810/16002 as
  stated in crate headers, under AllU4/AllU6 x AllQ8.

Verdict: **all shipped/candidate i16 paths exact** under
the quantizer's AllQ8 range, which itself holds by
construction + simulation. No code change needed; the
8-term Q6 cap and q>=-127 dependence are the fences to
keep. `audit.py` rerunnable: `python3 audit.py` (exit 0,
ALL PASS, `run.txt`).
