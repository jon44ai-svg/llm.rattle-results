# perf-repack-soa2p-s584 — soa2p schedule in-engine candidate (s584, 2026-12-28)

Candidate only; shipped `engine-v19-kvauto` untouched, no
promotion (Jon's call). Disjoint dir on `quill/s584`.
No downloads, no VNNI, no Qwen 3.5/3.8/4. All numbers
[VM t1], `taskset -c 3`, paired interleaved rounds under
sibling contention (loadavg ~8-9 at write time); absolutes
are steal-affected, paired medians are the claim.

## What

s483 (`perf-repack-s483/`) rejected interleaved layout but
found the **soa2p schedule** — raw per-j sums over the whole
u/c chunk first, meta (scales/mins) read+widened after, same
SoA layout, bit-exact — paired +3..13% Q4 / +8..13% Q6
streaming in an AVX2 C mirror, placement-controlled. Its
named next step: engine-side candidate (decode2 + 2pass
meta deferral, gen_sha gate + paired bench). This row is
that candidate.

`transform.py` derives `engine.rt` from
`engine-v19-kvauto-decode2/engine.rt` changing only the two
decode kernels:

- `q4_sm_nib64`: j=0..7 raw even/odd i32 sums computed over
  the full 8192 B u chunk first (named vars, inner k-loops
  identical to decode2 slice-hoist/u8), then scales/mins
  pass j-ascending, same S/M accumulation order.
- `q6_t_r32`: j=0..15 raw i32 sums over the full 8192 B c
  chunk first (inner k-unroll4 identical), then scales pass
  j-ascending, same T accumulation order.

Layouts, converters, prefill matmat, attention, sampler:
unchanged. Integer arithmetic identical per accumulator, so
output must be bit-identical by construction.

Risk priced in advance: raw live set is 16x Simd<i32,32>
(Q4) / 16x Simd<i32,32> (Q6) vs 4 accumulators fused —
register spill in the Rattle codegen could eat the stream
win that C (raw[8][4] ymm) kept. That is the transfer
question; s483's caveat was exactly that its C fused-meta
baseline may allocate worse than decode2.

## Hypotheses (written before runs, rule 12)

Machine [VM t1], paired median of interleaved rounds,
pp128/gen128, decode_tok_s from the engine timing line.

- H1 exactness [VM t1]: candidate gen_sha pp128/gen128
  `--kv auto` = `6f9867799d6f` and `--kv f16` =
  `4a9dee8c4031` (shipped pins), every bench round too.
  Why: same values, same per-accumulator order, schedule
  only.
- H2 decode [VM t1]: candidate/decode2 paired median
  1.00-1.06. Why: s483 micro streaming +3..13% on the
  matvec share of decode, diluted by attn/norm/quant/
  sampler (~non-matvec share), offset by raw live-set
  spill risk and decode2's slice-hoist baseline being
  stronger than s483's C fused baseline. Below 1.00 means
  spill/codegen ate it; above 1.06 means the C mirror
  understated the stream effect in-engine.
- H3 prefill [VM t1]: candidate/decode2 paired median
  0.99-1.01. Why: prefill matmat kernels untouched;
  pp128 chunk path does not call the decode kernels.
  A prefill move indicts contention/order bias in H2.
- H4 noise floor [VM t1]: A/A (decode2 vs itself, separate
  process, same rotation) paired median 0.98-1.02, with
  per-round spread possibly wider under loadavg ~8-9.
  H2 counts only beyond the A/A deviation.

Gate: decode paired median >1.02 and beyond A/A deviation
= candidate earns a quiet confirm + promotion discussion
(Jon's call, not here); 1.00-1.02 = park (schedule churn
not worth noise, keep decode2); <1.00 = reject whole-chunk
2pass in Rattle form, next form if any is split-half 2pass
(defer meta by 4 j's, halving raw live set) as a new row.
Exactness failure = bug, reported, not tuned around.

## Hypotheses checked (2026-12-28, `run.txt`, 5 rounds x 3 arms)

Loadavg ~5.5-6.9 (4 cores, wave39 siblings) throughout;
absolutes heavily steal-affected (tg 3.8-5.1 tok/s vs
quiet-class ~25), paired same-round ratios only. Round 0
base was an outlier burst (pp 2.99 / tg 1.88 vs ~9 / ~5
every other run, first base process after the f16 gate);
medians quoted both as-registered (n=5) and r1-r4 (n=4) —
verdict identical either way. Build: both arms clean, one
expected `simplify` note each (attn_head_prefill_simd_f16).

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 exact | sha auto 6f9867799d6f, f16 4a9dee8c4031 | both pins exact, sha PASS all 16 runs | held | schedule change exactness-safe in-engine |
| H2 decode 1.00-1.06 | cand/base tg median 0.8767 (n=5), 0.8534 (r1-r4); every r1-r4 round 0.81-0.91 | **failed downward** | whole-chunk 2pass rejected in Rattle form |
| H3 prefill 0.99-1.01 | cand/base pp median 0.9789 (n=5), 0.9658 (r1-r4); aa pp 1.0342 / 0.9935 | failed mildly | pp kernels untouched, so ~3% pp dip is contention/order or code-size; far smaller than tg effect, does not explain it |
| H4 A/A 0.98-1.02 | aa/base tg median 0.9633 (n=5), 0.9446 (r1-r4), rounds 0.92-1.07 | failed under load | noise floor ~±5%; cand tg deficit (~15% r1-r4, cand/aa median 0.8772, all 4 rounds <0.96) is ~3x that floor, quotable |

Net: **reject whole-chunk soa2p in-engine** — exact but
~12-15% slower decode paired [VM t1 contended], opposite
sign to s483's C mirror (+3..13%). Mechanism consistent
with the priced-in risk: 16x Simd<i32,32> raw live set
spills / serializes in Rattle codegen where C kept
raw[8][4] ymm resident; decode2's fused slice-hoist was
already the stronger baseline s483 caveated. Gate applied:
<1.00, no quiet confirm owed, no promotion. Only surviving
form is split-half 2pass (defer meta by 4 j's, raw live set
halved) as a new row if Jon wants it — expected value now
low given the sign flip, not started here. Shipped
engine-v19-kvauto and decode2 candidate unchanged.
