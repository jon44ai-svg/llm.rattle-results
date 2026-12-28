# engine-v14r8 — v14 + Q4 prefill R8 tile (separate candidate, NO-SHIP)

Machine/threads: **VM (AMD EPYC 9D64, 4 vCPU), single thread
`taskset -c 2` [VM t1]**, unproved `--unproved -O3`, real
`Qwen3-0.6B-Q4_K_M.gguf`. Derived from `../engine.rt` (v14)
by `transform.py` (kernel generated: R=8 named s/m i32 acc,
acc_a/acc_b i16, act load+cast shared across 8 rows, vector
i16 unpack `wu [[i16;256];8]`, vector f32 epilogue same
association as n4; dispatch Q4 rows%8 -> `matmat_n8_q4`,
rows%4 -> n4 fallback). 6,297 vs 6,085 lines. Repack
untouched (control). Nothing published, no Colab.

Gate/correctness: build.log zero simplify notes (none for
`matmat_n8_q4`); `python3 check.py` CHECK PASS, 8 log pairs
bit-identical vs v14 (Q1 gen_sha `1b5d1aac0789`, pp128 wdebug
checksum `-1477719662488382.5` gen_sha `dec864eb86fb`,
tail13 `3a362b0f6531`; bench gen32 `ff4a1374eb22`, gen8
`e1fb5bee642d`, single-valued).

Timings [VM t1, cpu2] pp128 paired vs v14, loadavg ~0.9–1.3:
gen32 x5 (`bench.txt`) orig medians 62.29 -> 61.92, paired
**1.016** [0.941–1.050], repack control 1.004; gen8 x7
(`bench_probe.txt`) 65.53 -> 63.56, paired **0.959**
[0.934–1.093], repack 0.997. **Pooled n=12 orig median
0.961** (5/12 > 1), repack 1.001. `matmat_n8_q4` is
34,336 B (vs n4 19,136 B): 16 i32 s/m accumulators +
compiler unroll -> register/icache pressure eats the
act-sharing win (Q6 n8 has only 8 acc and won).

Verdict: **NO-SHIP** — keep v14 n4+vector-epilogue. Rerun
only if a leaner R8 form (e.g. s/m fused acc, less unroll)
appears; retest would still be needed on 3450U/NEON.
