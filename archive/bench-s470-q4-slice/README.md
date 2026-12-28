# bench-s470-q4-slice — Decode Q4 slice-hoist confirm paired exact

Isolates Q4 from decode2 (s413 Q4 slice+u8 + s414 Q6 slice,
combined paired decode 1.0639x s457 [VM t1]). Q6 untouched here.
Variants, all from shipped `engine-v19-kvauto/engine.rt`:
- A base: shipped Q4 x16-u4, whole-tensor addressing.
- B slice-u4: Q4 block slices hoisted only, unroll stays x4.
- C slice-u8: Q4 slice-hoist + k-unroll x8 (s413 Q4 half only).
pp128 gen128, `--prefill orig-drop --chunk 64`, default kv f32,
taskset -c 3, rotated interleaved rounds [VM t1]. No promotion.

## Hypotheses
Before any run:
- H1 exact [VM t1]: A/B/C gen_sha all `6f9867799d6f`, Paris true.
  Why addressing/unroll only, per-accumulator order unchanged.
- H2 B/A decode [VM t1]: paired 1.000-1.020. Why perf-decode-next
  slice-u4 stream 1.001-1.025, Q4 ~54% of decode step, so engine
  effect roughly half the kernel effect.
- H3 C/A decode [VM t1]: paired 1.005-1.035, and C>=B. Why
  slice-u8 stream med 1.014, cache shapes 1.014-1.059; s457
  combined +6.4% suggests in-engine > stream projection, but
  part of that may be Q6/noise, so range stays below 1.064.
- H4 prefill [VM t1]: B/A and C/A paired pp 0.98-1.02. Why decode
  matvec kernel only; prefill matmat path untouched.
- H5 absolutes [VM t1]: A decode 27-34 tok/s if loadavg1m <2;
  if load >=2 absolutes steal-affected, paired ratios only.
  Why s457 shipped 31.90 at load ~1, wave16 siblings running now.

## Hypotheses checked
Exactness confirmed; perf NOT confirmed — VM never quiet.
Attempt 1 (7 rounds): load1m 1.03-9.44, absolutes tg 2.34-9.96
(vs ~31.9 quiet s457) [VM t1]; paired tg B/A median 1.0192
(range 0.6257-2.3379), C/A 1.0654 (0.4811-1.6905), C/B 0.9799.
Attempt 2 after load1m<1.6 wait (5 rounds): load rebounded
0.94-6.72 during runs; paired tg B/A median 1.0579
(0.8762-3.9704), C/A 1.0286 (0.7648-4.1213), C/B 1.0160.
Least-contended rounds 3-5 attempt 2 (tg ~27-32): B/A
0.9526/0.8762/1.0579, C/A 0.7648/1.0286/1.0749 — noise >> the
1-3% effect. Outside-q4 source identical A=B=C (gen.py assert +
strip-q4 compare); same single known simplify note per build.
| H1 exact gen_sha 6f9867799d6f Paris | all 36 bench runs + 6 verify, Paris true | held | Q4 slice/u8 exact in-engine, Q6 untouched |
| H2 B/A tg 1.000-1.020 | medians 1.019/1.058, ranges span 0.63-3.97 | inconclusive | hoist-only effect unmeasured at this load |
| H3 C/A tg 1.005-1.035, C>=B | medians 1.065/1.029, C/B 0.980/1.016 | inconclusive | Q4 share of s457 +6.4% unattributed |
| H4 pp 0.98-1.02 | paired pp medians 0.95-1.08, wild ranges | inconclusive | no pp claim |
| H5 A tg 27-34 if load<2 | load condition failed both attempts | failed (condition) | quiet gate still owed |
Net: do not quote a Q4 slice-hoist speedup from s470. s457
combined decode2 1.0639x [VM t1] quiet remains the only quiet
evidence; rerun this harness (run_quiet.py, binaries /tmp/s470,
regen via gen.py+build.sh) in a genuinely quiet window to
attribute Q4 vs Q6. No promotion change.
