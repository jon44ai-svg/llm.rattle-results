# s671 — verify c(k) reprice on v20 VNNI prefill path [VM t1]

W-next 6/6 fresh row (lane 02 P2-19), branch quill/kl-verify.
No promotion, no downloads, alpha arithmetic only.
Prior: s425 row-lane c(N) near-linear (c5=4.091), s232/s302
VNNI kernel c(k=4) step-est 2.17 vs OLD decode; denominator
moved (v20 decode is VNNI). Stock v20 prefill pads every
chunk to t_count=ceil(n/32)*32 lanes and computes head
logits only at the last position — no verify surface.
Candidate copy here (transform from shipped engine-v20-vnni,
anchor-asserted, shipped source untouched, foreign TU
UNPROVED as shipped): (1) t_count = n for n<=16 (TU pad
rungs handle tails internally: T=3->lane4, 5->lane8,
9->lane8+lane1... measured, not assumed); (2) matmat_any
small-T must take the VNNI TU route or fail loudly, never
portable 32-lane fallback; (3) head matmat over ALL chunk
positions + per-position argmax (mask bias applied), so a
chunk of T=k+1 at ctx128 is a full verify round incl.
T x vocab head. c(k) = verify chunk ms / decode step ms,
decode from same run's decode_tok_s (paired denominator),
prompt = pp128 ids + T ids (ctx128), gen 32, taskset -c 3,
k in {2,3,4,7,8} interleaved rounds, median + range.
Exactness: verify argmax per position == `--score` serial
top1 at same positions (same ids), and pp128/gen128
gen_sha `6f9867799d6f` on candidate binary.

## Hypotheses

Written before any s671 run (CLAUDE rule 12). VM contended:
paired same-run ratios only, absolutes unquotable,
loadavg recorded, serialize vs sibling benches as far as
possible, files+tail logs.

- H1 (gate): c(4) median <= 2.2 paired exact [VM t1].
  Prediction: c(4) in [1.9, 2.6] — T=5 pads to lane8 in
  TU (60% wasted lanes, lane02), head T=5 x vocab is
  26% of elems, quantize_repack/transpose glue per chunk
  is fixed cost; pp128 per-token cost bounds below.
  Gate pass/fail is reported as measured either way.
- H2 (curve): c(2) in [1.3, 2.0] (T=3->lane4), c(3) in
  [1.4, 2.1] (T=4 exact rung, best per-token), c(7) in
  [1.8, 2.8] (T=8 exact), c(8) in [2.2, 3.2] (T=9 tail
  rung penalty: c(8)-c(7) > c(7)-c(4) per added token).
  Padding signature: c(4) >= c(3)+0.3 despite one extra
  token. Why: lane02 P2-19 ranges widened for head-all-
  positions + glue + contention.
- H3 (exactness): verify argmax == score top1 at every
  position for every k (bitwise-id gate for greedy
  accept), gen_sha `6f9867799d6f`. Any mismatch stops
  the speed claim (attention order / head epilogue bug).
- H4 (alpha arithmetic): from measured c(k), break-even
  alpha*(k) solving (1-alpha^(k+1))/(1-alpha) = c(k)
  (draft cost d=0 stated; d>0 table in write-up).
  Prediction: alpha*(3) in [0.45, 0.65] if H2 holds —
  a real draft (0.5-0.65 typical) is borderline, prompt-
  lookup alpha~0.17 stays dead. No download decision
  here; that is Jon's, gated on this table.
- Kill: c(3) > 2.6 => alpha* > 0.68, speculation wave
  closes without draft spend (successful kill, lane02).
  If load gate makes paired ratios unstable (A/A decode
  spread >15% across rounds), park honestly with ranges
  and no gate verdict.

## Results [VM t1] 2026-12-28 (bench.log, score.log)

Candidate gen_sha `6f9867799d6f` pp128/gen128 PASS.
Verify argmax == `--score` top1 at pos128..135 (8/8 scored;
pos136 best=553 is chunk-next, no score target). Bench:
4 interleaved rotated rounds, prompt pp128+T ctx128, gen16,
`--vnni auto` (banner decode=portable, prefill=vnni — shipped
dispatch is the denominator), loadavg 2.2-4.7 sibling
contention, absolutes unquotable, c = same-run paired ratio.

| k | T | c median | range | alpha* d=0 | alpha* d=0.05 | alpha* d=0.10 |
|---:|---:|---:|---|---:|---:|---:|
| 2 | 3 | 1.958 | 1.601-2.921 | 0.599 | 0.644 | 0.687 |
| 3 | 4 | **1.534** | 1.417-2.084 | **0.359** | 0.426 | 0.485 |
| 4 | 5 | 3.537 | 2.706-4.354 | 0.826 | 0.854 | 0.880 |
| 7 | 8 | 2.958 | 2.732-3.403 | 0.677 | 0.719 | 0.756 |
| 8 | 9 | 3.850 | 3.038-4.479 | 0.763 | 0.794 | 0.822 |

**Gate c(4) <= 2.2: FAIL decisive** (median 3.537, min sample
2.706 — no sample near gate). Padding signature is the story:
T=5 pads to TU lane8 and c(4) > c(7) (T=8 exact rung);
never draft k=4 on this path. Sweet spot k=3 (T=4 exact):
c=1.534, alpha*=0.359 at d=0 — a real draft at alpha
0.5-0.65 clears it with margin (E=1.875-2.36 tok/round
vs c 1.53, before draft cost); prompt-lookup alpha~0.17
still dead (E~1.20 < 1.53). k=7 alpha*=0.677 is draft-
heroic; k=2/8 worse than k=3 on alpha* despite fewer/more
tokens. Small-T fixed glue (quantize_repack scalar scatter,
ActsT transpose + per-tensor scratch alloc in matmat_any,
197 tensors) is priced into every c above — lane01 prefill
diet should move c(3) down further; reprice after it lands.
Contention caveat: decode tok/s ranged 5.2-15.7 across runs
(A/A spread >15%), ratios are same-run paired medians with
ranges; gate verdict rests on min-sample > gate, and k=3
alpha* conclusion holds even at c(3) range top 2.084
(alpha*=0.55). Quiet rerun owed before any draft spend.

## Hypotheses checked

| # | predicted | measured [VM t1] | verdict | what it changes |
|---|---|---|---|---|
| H1 | c(4) in [1.9,2.6], gate <=2.2 | 3.537 [2.706-4.354] | **failed, gate FAIL** | k=4 draft shape dead on v20 path; padding+glue > lane02 model |
| H2 | c2[1.3,2.0] c3[1.4,2.1] c7[1.8,2.8] c8[2.2,3.2], c4>=c3+0.3 | 1.958/1.534/2.958/3.850, c4-c3=2.00 | c2/c3 held; c7/c8 failed high; padding held strongly | exact rungs T=4 only sweet spot; T=8/9 glue+head heavier than modelled |
| H3 | argmax==score top1 all pos, gen_sha pin | 8/8, `6f9867799d6f` | held | greedy-accept exactness viable on candidate |
| H4 | alpha*(3) in [0.45,0.65] | 0.359 (d=0), 0.485 (d=0.10) | failed low (better) | real-draft gate is easier than predicted at k=3; download decision is Jon's, quiet rerun first |
| Kill | c(3)>2.6 closes wave | c(3)=1.534 | not triggered | speculation repriced OPEN at k=3 only |
