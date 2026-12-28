# perf-tu-g4-s698 — decode TU g4 row-group interleave confirm + candidate

Wave 2 overnight 2026-12-29, s698 (s697 B-tile claimed by
wave1C `quill/s696-btile`, so this lane takes rank-2 s698 per
plan `docs/overnight-2026-12-29-plan.md` §2). Shipped engine
`engine-v20-residue` (s687), rollback `engine-v20-vnni`.
Foreign-C VNNI TU UNPROVED; no proof weakened.

Why: s676 micro (`archive/perf-tu-multiacc-s676/`) exploratory
g4 (4 row-groups g16 interleaved, shared ab load) aggregate
excl-head **1.201/1.236x**, incl-head 1.274/1.191 [VM t1
contended, exact bad=0]; g2 1.062-1.079. BUT s676 priced the
pre-s674 `matvec512` ab-load form. Shipped residue decode is
the s674 Q8K-direct form (`matvec512_q8k`): acts are
register-broadcast (`_mm512_set1_epi32(ab4)`), bsums read
from Q8K, no ab buffer. The ab-load sharing that powered g4
in s676 is mostly already harvested by s674; what remains
for g4 is broadcast sharing + 4 independent dpbusd acc
chains + w-load MLP across 4 row-groups. This row therefore
re-prices g4 against the CURRENT shipped form before any
engine work (row gate), then integrates only if it clears.

Micro (`micro.c`): standalone reimplementation of shipped
`matvec512_q8k` inner form (lane=row16, per-j single acc
dpbusd chain C=8 Q4 / C=4 Q6, broadcast acts, Q8K bsums,
identical S/M + f32 epilogue association) as `base`, vs
`g2`/`g4` row-group interleave sharing the broadcast
register. Shapes = s676 Qwen3-0.6B classes (Q4 q 2048x1024,
Q4 gate 3072x1024, Q6 down 1024x3072, Q6 head shard
16384x1024 as matvec store; engine head is argmax-bias
form, priced at engine level). Aggregate decode-token
weighted as s676. Paired interleaved AB/BA per-rep, median
ratio, A/A = base arm. Serial, taskset -c 3 [VM t1];
parallel overnight waves => contended, absolutes unquotable,
paired ratios + A/A are the claim.

## Hypotheses

Written and committed before any build/run in this dir
(CLAUDE rule 12). Priors: s676 g4 1.20-1.24 excl-head on
ab-load form; s674 already removed ab prep/load; acc2/acc4/
jpar within-j forms killed <1.02 (chain latency not binding
alone); decode TU body+head ~87% of decode step (s673).

- H1 exactness [VM t1]: g2/g4 bitwise identical to base on
  every shape (memcmp bad=0), base bitwise vs scalar oracle
  small shape. Why: per-row-group arithmetic/order unchanged,
  integer S/M identical, f32 epilogue untouched.
- H2 micro aggregate [VM t1]: g4 excl-head paired median
  **1.05-1.18x**, incl-head 1.04-1.15x; g2 excl-head
  1.02-1.08x. Why: broadcast share is cheaper than ab-load
  share (discount vs s676), but 4-chain ILP + w MLP remain;
  Q6 down (C=4, cols 3072) gains most, Q4 least.
  Gate (row): g4 aggregate >=1.05 paired exact => engine
  candidate; 1.02-1.05 => park, quiet/Actions confirm owed;
  <1.02 => kill, s674 already harvested the win.
- H3 A/A control [VM t1]: base-vs-base aggregate excl-head
  median 0.99-1.01; outside => ratios inconclusive beyond
  A/A spread, head shard expected steal-bimodal/inconclusive.
- H4 engine (only if H2 gate passes) [VM t1]: candidate
  `engine-v20-g4` (residue copy, g4 in `matvec512_q8k`
  incl. argmax-bias head, tail fallback rows%64) identity
  BIT-exact: check.py ALL PASS, gen_sha `6f9867799d6f` all
  `--vnni` modes, f16 `4a9dee8c4031`, Paris; KL vs shipped
  residue 0.0 by bitwise identity. Paired decode median
  **1.03-1.12x** vs shipped residue, pp 0.99-1.01x
  (prefill untouched). Kill/park: decode <1.03 paired or
  pp <0.99 sustained.
- H5 promotion: only per plan §5 (identity + KL parity +
  paired dec>=1.05/pp>=0.99 or pp>=1.05/dec>=0.99 on clean
  stratum RunPod/Actions + CI green + pointer-flip PR +
  rollback). Contended VM numbers alone => park as
  candidate for RunPod slot 2/3 stacking (with s697 B-tile),
  no pointer flip from this lane on VM evidence.

## Hypotheses checked


Filled 2026-12-29 ~01:15 IST. Exactness bad=0 every session
(VM + Actions, oracle + tail rows). A/A excl-head
0.999-1.004 clean strata.

- H1 exactness: HELD.
- H2 micro aggregate g4 1.05-1.18 excl-head: FAILED.
  [VM t1 contended EPYC 9D64] 5 sessions excl-head g4
  0.937/1.025/1.043/1.010/1.069 (epoch-sensitive, run1 was
  runtime-tail-bound codegen, fixed compile-time G).
  [GH Actions t1 Xeon 6975P-C, run 52405703374] 3 sessions
  excl-head g4 1.0245/1.0139/1.0202, incl-head
  1.0178/1.0102/1.0155, g2 excl 1.0257/1.0127/1.0187.
  [GH Actions t1 EPYC 9V45, run 52405812043] g4 excl
  0.9432/0.9709/0.9523, g2 excl 1.0059/1.0195/1.0108.
  Gate >=1.05 fails on both clean strata; g4 is
  CPU-dependent 0.95-1.02. s674 Q8K broadcast already
  harvested the shared-load win s676 priced at 1.20-1.24
  on the ab-load form.
- H3 A/A: HELD excl-head; head shard inconclusive VM,
  incl-head Actions consistent with excl.
- H4 engine: NOT RUN — micro gate failed, per row gate
  no engine candidate built. Identity/KL unchanged
  (shipped residue untouched).
- H5 promotion: NO. Nothing to promote; decode lever
  from row-group interleave is dead on current form.
  g2 ~1.01-1.02 both strata also below any useful gate.

Verdict s698: KILL g4 (and g2) decode interleave on
s674 Q8K form. Next decode lever is not row-group ILP;
see plan candidates s708 head Q6 / s704 threading.
Archive rule 13: this dir moves to archive/ on close
in the closing PR.

Addendum (landed s709, from closed duplicate PR #383):
[GH Actions t1 EPYC 9V74, run 52405974270] 5 sessions g4
excl-head 0.948/0.950/0.933/0.956/0.953, incl-head
0.921-0.940, g2 excl-head 0.963-0.971, A/A 0.998-1.001,
exact_bad=0 — consistent with the 9V45 EPYC stratum above,
below the 1.02 kill line. DEAD-ENDS entry 31 records the
closure (docs/DEAD-ENDS.md, s709 update).
