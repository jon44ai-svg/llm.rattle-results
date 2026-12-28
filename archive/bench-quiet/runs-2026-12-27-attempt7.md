# bench-quiet attempt 7 — 2026-12-27 (s320+s322) [VM t1]

## Hypotheses (written before run, rule 12)
- H1 kvauto (--kv auto, cap<T4096 -> f32) paired dec vs v17
  [VM t1] 1.00-1.05, pp ~1.00: same code as optstrictf32
  (s296 dec 1.033) + shapepolicy/kv-auto load-time checks only,
  no decode-path change; gen_sha 6f9867799d6f exact.
- H2 kvautof16 paired dec 0.93-0.99, pp 0.90-0.96 [VM t1]:
  f16 short-ctx cost as optstrictf16 s296 (0.954/0.928);
  gen_sha 4a9dee8c4031.
- H3 load kvauto paired load_s t1 0.85-1.0, t2 0.45-0.65,
  t4 0.65-0.9 [VM t1/t2/t4 load]: parload2 as s298, t2 clean
  win, t4 not beating t2 under quota; warm-cache ranges wide.
- H4 (s321 sampler) kvauto temp dec paired 1.7-1.9x vs v17
  [VM t1], seeded ids identical, controls ~1.0: top-k stack
  unchanged from optstrict s297 (1.79-1.82x).

Command: quiet_bench.py --candidates
v17,kvauto,kvautof16,kvautot2,kvautot4 --rounds 7 --wait 600
(kvauto/kvautof16 --load-threads 1; t2/t4 wider pin, load claim).

## Outcome: NO QUIET RUN (honest abort x2 + wrap stop)
Try1 exit 3: loadavg1 2.90 after r1 kvauto, discarded.
Try2 exit 3: 4 full rounds clean (loadavg1 <=1.02, gen_sha
exact both modes every run), loadavg1 1.62 after r5
kvautot4, aborted, numbers discarded per harness rule.
Try3 stopped at wrap request before completion; raw partial
in runs-2026-12-27-attempt7.txt, not quotable.
Candidates kvauto/kvautof16/kvautot2/kvautot4 added +
selftest PASS, so rerun is one command when siblings idle.
s322 load claim therefore unmeasured this wave (s298
parload2 numbers stand); partial load_s in raw file only.

## Hypotheses checked
| H | predicted | measured [VM t1] | verdict |
|---|---|---|---|
| H1 kvauto dec | 1.00-1.05 | no quiet run; gen_sha exact in aborted rounds | inconclusive |
| H2 kvautof16 dec | 0.93-0.99 | no quiet run; gen_sha 4a9dee8c4031 exact | inconclusive |
| H3 load t1/t2/t4 | 0.85-1/0.45-0.65/0.65-0.9 | aborted, discarded | inconclusive |
| H4 sampler (s321) | 1.7-1.9x, ids identical | 1.748-1.807x temp, controls 0.996/0.998, seeded PASS (ROUNDS=2, bench-sampler/bench-kvauto.txt) | held |
