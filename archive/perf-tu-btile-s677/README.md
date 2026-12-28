# perf-tu-btile-s677 — B-tile / register fix micro (P1-02)

Wave2 worker C, s677. Micro only: no engine change, no
promotion, no downloads. Foreign-C VNNI TU form is UNPROVED
(Jon-approved surface, shipped `engine-v20-vnni`); this dir
reimplements the current prefill TU `LANE(B)` form standalone
(`vnni_prefill.c`: lane=row16, B tokens per pass, greedy
dispatch prefers B=16) and prices B-tile / register-pressure
variants against it, bitwise-exact.

Lane01 P1-02 finding: live zmm in inner loop = acc[B]+S[B]+
M[B]+accf[B] = 4B (Q4); B=16 => 64 live vs 32 architectural
=> spill/reload; B=8 => 32 borderline; B=4 => 16 comfortable.
Q6 has no M (3B live; B=16 => 48, still spilling). Plus
`bsum[16][64][16]` int stack array = 64KB at B=16.

Variants (per-token arithmetic/order unchanged; integer S/M
and per-block f32 accf order identical => bitwise gate, plus
scalar oracle on a small shape):
- `B16` current greedy form (baseline arm).
- `B8`, `B4`, `B2`, `B1` smaller tiles, 2x/4x/8x/16x weight
  re-reads.
- `B16-nom` register fix: M[B] not live during j-loop;
  M recomputed in epilogue from bsum + minv reloads
  (Q4 only; live during j-loop 48 vs 64).
- `B16-noaccf` register fix: accf[B] kept in stack array,
  loaded/stored per block (live during j-loop 48 vs 64).
- `B8-nom` both reliefs at B=8 (live 16 during j-loop).

Shapes (Qwen3-0.6B classes), T=128 primary (pp128 chunk),
T=32 and T=512 secondary: Q4 gate 3072x1024, Q4 q 2048x1024,
Q6 down 1024x3072. Aggregate = pp128 layer-weighted sum
(q/k/o/gate/up Q4, v/down Q6, x28, head excluded as labelled;
k/o/v proxied by q/down shapes).

Method: serial benches only, `taskset -c 3` [VM t1], paired
interleaved AB/BA per-rep vs B16 in one process (median of
per-pair ratios; T128 61 pairs, T32 121, T512 21), load gate:
wait for loadavg1m < 2 (bounded 300s), else run labelled
paired-only/contended and absolutes are unquotable. Spill
evidence: rsp-relative accesses in each lane fn from objdump
(`spills.txt`). Files+tail: `run1.log`, `run2-t128.log`,
`results.json`.

## Hypotheses

Written before any build/run in this dir (CLAUDE rule 12).
Lane01 P1-02 prior: B=8 >= B=16 by 1.03-1.20x Q4 [VM t1],
B=4 within 0.9-1.05x of B=8, Q6 gap smaller.

- H677a exactness [VM t1]: every variant bitwise identical to
  B16 on every shape/T (memcmp bad=0), B16 bitwise vs scalar
  oracle on the small shape. Why: B only re-tiles tokens;
  per-token order pinned.
- H677b Q4 paired speed vs B16 [VM t1] at T=128: B8
  1.02-1.18, B4 0.95-1.12, B2 0.75-0.95, B1 0.55-0.80.
  Why: spill relief vs weight re-read from L2/L3 (gate 3MB).
- H677c register fixes [VM t1] Q4 T=128: B16-nom 1.00-1.10,
  B16-noaccf 0.98-1.06, B8-nom 1.02-1.20 vs B16. Why: each
  removes 16 live zmm; nom pays epilogue mullo chain,
  noaccf pays stack traffic per block.
- H677d Q6 paired speed vs B16 [VM t1] T=128: B8 0.98-1.10.
  Why: 3B live spills less at B=16.
- H677e aggregate pp128-weighted paired speed [VM t1]: best
  variant 1.01-1.15. Gate (lane01 P1-02): >=1.03 paired exact
  to propose dispatch change; honest kill if <1.02 (keep
  greedy B=16, close tile row); 1.02-1.03 = park/confirm.
- H677f A/A control [VM t1]: B16-vs-B16 paired median
  0.99-1.01; if outside, ratios inconclusive beyond spread.
- H677g spills: objdump rsp accesses in lane16 >> lane8 >
  lane4 (lane4 ~0 in inner loop). Why: 4B live vs 32 zmm.

## Hypotheses checked

Session1 [VM t1, EPYC 9D64, loadavg1m 1.49 start -> 5.07
after, paired-only] + session2 T128 confirm [loadavg1m 3.79
start after 300s gate wait -> 5.98, paired-only/contended].
Exactness bad=0 both sessions (oracle Q4/Q6 + bitwise all
variants/shapes/T). Absolutes unquotable (steal epochs);
paired medians + A/A are the claim.

- H677a exactness: HELD. bad=0 run1+run2.
- H677b Q4 B8 1.02-1.18 / B4 0.95-1.12 T128: FAILED high.
  Gate B8 1.837/1.878, B4 1.832/1.829 (sessions 1/2); q B8
  1.128/1.092, B4 1.092/1.288. B2 1.06-1.61, B1 0.54-0.80
  (B1 range held-ish, B2 above range). Spill cost at B16 is
  far larger than lane01 prior; weight re-read at B8/B4 is
  nearly free at these shapes (L2/L3 resident).
- H677c register fixes B16-nom 1.00-1.10 / B16-noaccf
  0.98-1.06 / B8-nom 1.02-1.20: B16-nom aggregate
  1.032/0.961, B16-noaccf 0.979/1.009 => both ~1.0, KILL
  as fixes (removing 16 of 64 live zmm does not unspill
  B16). B8-nom aggregate 1.178/1.280, worse than plain B8
  (epilogue M recompute costs) => KILL.
- H677d Q6 B8 0.98-1.10: FAILED high. Down B8 2.142/1.663,
  B4 2.125/2.114 T128; T512 B8 1.700, B4 1.956 (tight
  p25/p75). Q6 spills at B16 (48 live) cost more, not less.
- H677e aggregate best 1.01-1.15, gate >=1.03, kill <1.02:
  FAILED high, gate PASS by wide margin. Aggregate pp128
  B8 1.631/1.532, B4 1.604/1.713 (sessions 1/2). Dispatch
  change candidate: cap TU tile at B8 (or B4; B4 >= B8 on
  Q6/q, tie on gate) instead of greedy B16.
- H677f A/A 0.99-1.01: HELD (aggregate A/A 0.994/0.998;
  per-cell 0.979-1.021). T32 q6_down cell is an epoch
  artifact (B8 12.75) and is excluded from every claim;
  T128/T512 cells carry the verdict.
- H677g spills lane16 >> lane8 > lane4: HELD directionally
  (rsp_refs lane16 554, lane16nom 451, lane16noaccf 548,
  lane8 233, lane4 205, lane2 142, lane1 73; counts include
  bsum stack addressing, comparative only).

Verdict s677: B16 greedy tile is the prefill TU's biggest
measured lever: B8/B4 paired exact aggregate 1.53-1.71x
[VM t1 contended, 2 sessions]. Register fixes at B16 dead.
Next row (not this micro): engine candidate with TU dispatch
capped at B8/B4 (per-type choice from this data: B4 Q6,
B8-or-B4 Q4), gen_sha identity + paired pp128/pp512, quiet
+ Actions confirm; expect pp gain below micro aggregate
(TU ~70% of pp per s673, residue unchanged). No engine
change in this row, no promotion.
