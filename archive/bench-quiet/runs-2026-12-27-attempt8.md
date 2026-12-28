# bench-quiet attempt 8 — 2026-12-27 (s332 retry) [VM t1]

## Hypotheses (written before run, rule 12)
- H1 kvauto (--kv auto, cap<T4096 -> f32) paired dec vs v17
  [VM t1] 1.00-1.05, pp 0.98-1.02: optstrictf32 s296 dec
  1.033 + load-time-only shapepolicy/kv-auto checks, no
  decode-path change; gen_sha 6f9867799d6f exact.
- H2 kvautof16 paired dec 0.93-0.99, pp 0.90-0.96 [VM t1]:
  f16 short-ctx cost as optstrictf16 s296 (0.954/0.928);
  gen_sha 4a9dee8c4031 exact.
- H3 load paired load_s kvauto(t1) 0.85-1.0, t2 0.45-0.65,
  t4 0.65-0.9 [VM t1/t2/t4 load]: parload2 as s298, t2 clean
  win, t4 not beating t2 under quota; warm-cache ranges wide.
- H4 admission itself may fail/abort: sibling lean agents run
  in parallel on this 4-vCPU VM (attempt7 aborted x2); an
  honest no-run (exit 3, numbers discarded) is an acceptable
  outcome, not a reason to loosen the gate.

Command: quiet_bench.py --candidates
v17,kvauto,kvautof16,kvautot2,kvautot4 --rounds 7 --wait 600

## Outcome: COMPLETE exit 0 [VM t1]
7 rounds, gen_sha PASS both modes. v17 pp47.95/dec22.75.
kvauto paired pp 1.014 [0.988,1.139] / dec 1.040
[1.008,1.076] / load 0.909 [0.648,1.396].
kvautof16 pp 0.941 [0.920,1.066] / dec 0.960
[0.922,1.024] / load 0.799. kvautot2 load 0.719
[0.383,1.272], kvautot4 load 0.858 [0.413,1.178];
load ranges wide (warm-cache variance), medians only.
Raw: runs-2026-12-27-attempt8.txt.

## Hypotheses checked
| H | predicted | measured [VM t1] | verdict |
|---|---|---|---|
| H1 kvauto dec/pp | 1.00-1.05 / 0.98-1.02 | dec 1.040 [1.008,1.076], pp 1.014 | held; dec min>1 this run, still small |
| H2 kvautof16 dec/pp | 0.93-0.99 / 0.90-0.96 | dec 0.960, pp 0.941 | held; short-ctx f16 cost real |
| H3 load t1/t2/t4 | 0.85-1/0.45-0.65/0.65-0.9 | 0.909/0.719/0.858, wide ranges | t1/t4 held, t2 above band; load noisy |
| H4 admission may abort | honest no-run acceptable | completed exit 0, gates held | failed (good): quiet window found |
