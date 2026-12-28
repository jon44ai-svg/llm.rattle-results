# perf-decode-lean51 — s412/s413/s414 decode kernels (2026-12-28)

Candidate: `engine-v19-kvauto-decode2/` = shipped
`engine-v19-kvauto` + Q4 slice-hoist+u8 (s413, kernel-only
152 B layout) + Q6 slice-hoist+k-unroll4 (s414, same r32-i8
layout). No layout/converter change, no foreign code.

## Hypotheses (written before any lean51 run)

- H1 (s413): candidate gen_sha pp128/gen128 == `6f9867799d6f`
  f32/auto and `4a9dee8c4031` f16 [VM t1]; accumulation order
  per accumulator unchanged, integer exact.
- H2 (s413 gate): paired interleaved decode candidate/shipped
  median >= 1.01 [VM t1] (pp128/gen128, AB/BA rounds).
  Why: slice-u8 stream med 1.014 in perf-decode-next, Q4 is
  ~54% of step, so engine decode ~1.007 from Q4 alone; Q6
  slice-hoist may add. Gate may fail honestly.
- H3 (s412 gate): Q4 paired matvec >= 1.20 / toward 20 GB/s
  orig-equivalent [VM t1] will FAIL portable: best known stack
  slice-meta16-u8 stream med 1.026 (16.0-16.7 GB/s repacked,
  ~14.3 orig-equiv); 20 orig-equiv needs ~35.6 Gelem/s, the
  VNNI/maddubs op class portable Simd lacks (i32acc 0.54x).
  Expect candidate decode gain 1.00-1.02, closing s412 as
  trust-gated, not a portable-kernel row.
- H4 (s414 gate): Q6 paired matvec >= 1.10 [VM t1] will FAIL:
  slice-hoist was +1-3% on Q4, Q6 2acci already scheduling-
  tuned, pb/q16/lohi/fold closed. Expect 0.99-1.03 kernel,
  visible only as part of H2 engine decode. Logits bit-
  identical via H1 gen_sha + score pin.

## Hypotheses checked [VM t1]

Bench: `bench1.txt`, 7 AB/BA pp128/gen128 rounds, loadavg
3.35->2.11, absolutes unquotable (ship decode 3.84-10.67
tok/s vs quiet ~23). Candidate build 866,160 B, 1 known
simplify; `check.py` ALL PASS.

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| H1 | gen_sha pins both modes | auto `6f9867799d6f`, f16 `4a9dee8c4031`, score 316 lines ppl 23.2243, tiny boundary exact | held — bit-identical |
| H2 | paired decode >=1.01 | median **1.019**, rounds [1.211,0.865,1.019,0.988,1.033,1.712,0.967] | **inconclusive** — median passes, range is steal noise; quiet rerun owed before promotion claim |
| H3 | s412 >=1.20 portable fails | engine decode median 1.019 contended; best portable stack prior stream 1.026 | held — 20 GB/s orig-equiv is VNNI/maddubs territory, trust-gated; close as portable row |
| H4 | s414 >=1.10 fails | no isolated Q6 win measurable; combined candidate median 1.019 | held — Q6 slice-hoist/u4 at most small, gate not met; logits identical per H1 |

Prefill paired median 0.990 (decode kernels only, noise).
Candidate kept for quiet rerun; nothing shipped.
