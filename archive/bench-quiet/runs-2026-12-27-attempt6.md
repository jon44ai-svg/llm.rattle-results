# bench-quiet attempt 6 — 2026-12-27 (s296+s298) [VM t1]

**Outcome: QUIET RUN COMPLETE, exit 0.** Command:
`quiet_bench.py --candidates
v17,optstrictf32,optstrictf16,parload2t1,parload2t2,parload2
--rounds 7 --wait 600`, pp128/gen128 rep, `taskset -c 3`
(parload2t2 pinned 3,1 / parload2 3,1,2,0 for load threads).
Per-run loadavg1 <=0.91 in tail rounds; sustained 60s gate
each round. Raw: `runs-2026-12-27-attempt6.txt`.

gen_sha PASS: v17=optstrictf32=parload2*=6f9867799d6f,
optstrictf16=4a9dee8c4031.

| candidate | pp med | dec med | load_s med | paired pp | paired dec | paired load |
|---|---:|---:|---:|---|---|---|
| v17 | 47.97 | 22.79 | 1.984 | 1.000 | 1.000 | 1.000 |
| optstrictf32 | 48.39 | 23.48 | 1.625 | 1.008 [0.974,1.041] | 1.033 [0.997,1.067] | 0.955 |
| optstrictf16 | 44.52 | 21.69 | 1.703 | 0.928 [0.887,0.966] | 0.954 [0.920,1.015] | 0.974 |
| parload2t1 | 48.12 | 23.05 | 1.648 | 1.009 | 1.007 | 0.888 [0.396,1.649] |
| parload2t2 | 47.92 | 22.67 | 1.107 | 1.001 | 0.980 | 0.547 [0.300,0.936] |
| parload2 (t4) | 48.39 | 23.01 | 1.420 | 1.001 | 0.984 | 0.779 [0.366,1.249] |

Read: optstrict f32 no regression (dec paired 1.033, range
straddles 1.0 — neutrality-to-small-gain, as combinef32
s272). optstrict f16 short-ctx cost is real this run: pp
0.928 / dec 0.954 paired vs v17 (kv16 mask+select and/or
f16 attn simplify note); worse than combinef16 dec 0.991
s272, so f16 default-on short-ctx not supported; long-ctx
memory case unchanged. Parload2 load: t2 paired 0.547 is
the clean win; t1 0.888 and t4 0.779 medians with wide
cache-driven ranges — t4 does not beat t2 on this VM
(quota), t1 no concat penalty evident. Load absolutes are
warm-cache; cold load still unmeasured.
