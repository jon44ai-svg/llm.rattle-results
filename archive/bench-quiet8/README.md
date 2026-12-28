# bench-quiet8 — quiet serial reruns s433 s458 s450 s423 s407

Coordinator serial, taskset -c 3, load recorded each run [VM t1].

## Hypotheses
Before any quiet8 run:
- H433 decode2/ggml paired pp 0.52-0.56, dec 0.80-0.86 [VM t1].
  Why fair6 A/C .5382/.7734 x decode2 dec 1.0639, pp .9825.
- H458 orig/repack paired pp 1.08-1.20, dec 0.98-1.04, RSS
  orig ~873MiB repack ~513MiB [VM t1]. Why s452/s458 paired.
- H450 temp/greedy decode paired 0.92-1.00 seeded identical
  repeat [VM t1]. Why top-k sampler cost small vs matvec.
- H423 kvwrite candidate/shipped f16 decode paired 1.000-1.010
  gen_sha exact [VM t1]. Why kv_write 0.68% ceiling.
- H407 lane16 epilogue priced ratio within prior bound, exact
  order [VM t1]. Why s407 exactness pinned, quiet owed.
- Hload loadavg 1m <1.5 most runs; else paired only.

## Hypotheses checked
Load ramped 1.16-2.39 (s433/s458), 1.17-1.34 (s450/s423): Hload
FAILED, paired ratios only, absolutes not quotable.
- H433 pp paired 0.5736 (pred .52-.56, above), dec 0.8124
  (pred .80-.86 held) [VM t1] decode2/ggml.
- H458 orig/repack pp paired 1.0981 held, dec 1.0419 above
  range, RSS 873/513MiB held [VM t1].
- H450 temp/greedy dec paired ~1.002-1.004, seeded PASS,
  t0.7k0 control 0.599 [VM t1]; absolutes dec ~29.5-29.9
  contended-ish.
- H423 kvwrite f16 paired 1.0261 above 1.000-1.010 range,
  gen_sha single exact [VM t1]; candidate promising, needs
  confirm (ceiling argument says noise/trend may inflate).
- H407 exact ALL, lane16/lane8 time 1.118, lane16/dot16
  0.947 [VM t1]; lane16 not faster than lane8.
