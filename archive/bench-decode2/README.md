# bench-decode2 — s457 quiet paired candidate bench

Candidate `engine-v19-kvauto-decode2` (Jewel s413/s414: Q4/Q6
slice-hoist) vs shipped `engine-v19-kvauto`, both default f32,
`--prefill orig-drop --chunk 64`, pp128 gen128, taskset -c 3,
5 rounds AB/BA interleaved [VM t1]. Promotion is Jon's call.

## Hypotheses
Before any run:
- H1 identity [VM t1]: both gen_sha `6f9867799d6f`, Paris true.
  Why kernel-only same order claim in candidate README.
- H2 decode [VM t1]: candidate/shipped paired decode 1.00–1.06.
  Why slice-hoist removes decode slice overhead, Q6 logits hot.
- H3 prefill [VM t1]: paired pp 0.98–1.02. Why decode kernels.
- H4 absolutes [VM t1]: shipped pp 60–72, dec 27–33 if load<1.5.
  Why bench-fair6 65.75/30.55 at load 2.5→1.5.

## Hypotheses checked
Medians [VM t1]: shipped pp67.80/dec31.90, decode2 pp66.43/dec33.74.
Paired decode2/shipped pp 0.9825, decode 1.0639. Load 0.94-1.06.
| H1 identity | gen_sha 6f9867799d6f Paris | held | candidate exact |
| H2 decode 1.00-1.06 | 1.0639 paired | held direction, above range | +6.4% decode, promotion candidate for Jon |
| H3 pp 0.98-1.02 | 0.9825 | held (edge) | small pp cost |
| H4 shipped pp60-72 dec27-33 | 67.80/31.90 | held | quiet absolutes quotable |
Net: decode2 is a promotion candidate (Jon decides), decode
+6.4% paired [VM t1] for pp -1.8% paired.
