# bench-s570-q6-hoist — Q6 hoist u4 engine confirm (s570)

Row s570: "Q6 hoist u4 engine confirm" (Refill2 decode).
Disjoint dir only; no shipped-engine edit, no promotion, no
downloads, no VNNI, no .kanban/STATUS edits (parent syncs).

Question: does the Q6 slice-hoist+k-unroll4 form (s414, as in
`engine-v19-kvauto-decode2`) ALONE, applied to shipped
`engine-v19-kvauto` with Q4 untouched, (a) stay bit-identical
in-engine, and (b) move paired decode at all? Prior pricing:
s469 isolated logits probe C hoist+u4 = 1.0071x paired median
[VM t1] (B hoist-only 1.0149, gate >=1.02 not met); logits
~22.7% of decode step, so expected engine decode effect is
~+0.16% — below any paired noise floor. bench-decode2's
+6.4% combined decode is therefore predicted Q4-dominated;
this row is the engine-level confirm/null-bound, not a
speedup hunt. Q6 tensors also serve non-logits decode
matvecs (29 Q6 tensors), so share is somewhat above logits
alone, still small.

Method (planned): `make_variant.py` copies shipped
`engine-v19-kvauto/engine.rt` and replaces ONLY `q6_t_r32`
with the decode2 (s414) body, asserting the diff is confined
to that function (Q4 kernel byte-identical). Fresh builds of
both arms (unproved -O3, /tmp/s570-{ship,q6}), Qwen3-0.6B
Q4_K_M `~/workspace/models/`, pp128 ids, gen128, default
`--kv f32`, `--prefill orig-drop --chunk 64` (bench-decode2
method), taskset -c 3 [VM t1]. Arms: A shipped, B q6-hoist,
A2 shipped again (A/A noise control, same binary). 8 rounds,
arm order rotated per round; Paris verify per arm first.
Headline = paired per-round tg ratios B/A and A2/A, median +
spread; pp paired as null control (decode kernel only).
Loadavg recorded per run; siblings contended overnight, so
absolutes unquotable unless load < 1.5.

## Hypotheses

Written before any s570 build/run (rule 12):

- H1 exactness [VM t1]: A, B, A2 all gen_sha `6f9867799d6f`
  (pp128/gen128 pin), Paris true, rc=0. Why: same layout/
  converter, acc_a even / acc_b odd order kept, integer T
  exact, epilogue unchanged (s414/s469 bad_bits=0).
- H2 decode effect [VM t1]: paired B/A tg median
  0.99-1.01. Why: s469 C=1.0071 on logits (~22.7% share)
  implies ~+0.16% decode; even doubling Q6 share for
  non-logits tensors stays <0.5%, inside noise. A median
  >=1.02 would contradict s469 and imply engine-context
  interaction (code layout/icache), needing a quiet rerun
  before any claim; <=0.98 would say u4 hurts in-engine.
- H3 A/A control [VM t1]: paired A2/A tg median 0.99-1.01
  and |B/A - 1| not clearly larger than |A2/A - 1| spread.
  Why: same binary; if A/A median leaves 0.98-1.02, window
  is too contended and H2 downgrades to inconclusive.
- H4 prefill null [VM t1]: paired B/A pp median 0.98-1.02.
  Why: q6_t_r32 is decode matvec only; prefill matmat path
  untouched. Deviation = contention aliasing gauge.
- H5 decision: no promotion / no Q6 credit from this row
  either way (Jon's call; decode2 already the candidate).
  Confirm criterion = H1 held AND H2 in range with H3
  valid => "Q6 hoist+u4 exact, engine decode effect
  <=~1%, decode2 gain Q4-dominated" stands. If H1 fails,
  stop: variant is wrong, do not bench-quote it.
- H6 contention: loadavg 1m > 2.0 before at least half the
  runs (wave37 siblings; 10.36 at writing). If so absolutes
  steal-affected, paired medians + identity only.

## Method addendum (before any paired data)

First attempt aborted before completing round 1: loadavg 1m
14-16, verify tg 1.46-2.34 tok/s [VM t1] (quiet ~30), first
paired run >2 min — 24x gen128 would take ~50 min to bound a
predicted ~0.16% effect. Only verify output was seen (Paris
true both arms, verify gen_sha equal); no B/A paired ratio
exists. Partial run files deleted. Amended method: pp128 /
gen32, 6 rotated rounds x {A,B,A2} = 18 runs. H1 becomes:
single gen_sha across all 18 runs (gen32 pin not pre-known;
A is fresh-built shipped, so A==B equality is the exactness
test) + Paris verify. H2-H6 unchanged, except H3 A/A valid
window stays 0.98-1.02 and 6-round medians are coarser —
a B/A median inside 0.99-1.01 with A/A also inside is
"consistent with <=~1%", not a tighter bound.

## Method addendum 2 (still before any paired data)

Second attempt also aborted in round 1 (B incomplete, killed;
no paired ratio seen; only r1_A absolutes: load_s 28.7,
prefill 43.1 s, decode tg 1.1 [VM t1], loadavg 4.6-14.2).
pp128 prefill is ~43% of wall time and is not the metric
(H4 null only). Amended: pp16 (first 16 pp128 ids) / gen32,
6 rotated rounds x {A,B,A2}, everything else unchanged.
H1: single gen_sha across 18 runs + Paris verify. H4 pp
null now on pp16 (noisier, still a contention gauge only).

## Hypotheses checked

Run 2026-12-28 ~06:06-06:23 IST (VM clock 04:06-04:23 UTC),
hypotheses commits `16f3061`/`a3d2114`/`aa5e1e5` before any
paired data. Fresh builds: shipped 870,336 B
sha256 `21fada84...`, q6-hoist 870,176 B `33770cdd...`, one
known simplify each; `make_variant.py` asserts diff confined
to `q6_t_r32`. Session 1 OOM-killed in r2_A2 (sibling memory
pressure; engine resident ~848 MB orig-drop); `resume.py`
ran the 13 missing tags with retry (none needed), summary
over all 18 runs + 2 verify. **Severely contended**: loadavg
1m 4.4-15.2 before runs, tg medians 4.5-4.9 tok/s [VM t1]
vs quiet ~30 — absolutes unquotable, and see H3.

Paired [VM t1] (6 rounds, pp16/gen32): B/A tg median
**1.0126** wins 4/6, rounds [0.863, 0.509, 1.008, 1.017,
1.126, 1.133]; A2/A tg median **0.9521** wins 2/6, rounds
[0.727, 0.970, 0.838, 0.934, 1.056, 1.149]; B/A2 1.0776.
B/A pp median 0.9836; A2/A pp 0.8693. Exactness: single
gen_sha `b99d06514774` all 18 runs, rc=0 all, Paris true
both verify arms.

| # | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H1 | single gen_sha, Paris, rc=0 | `b99d06514774` x18, Paris x2, rc=0 x18 | **held** — Q6 hoist+u4 exact in-engine, Q4 untouched |
| H2 | B/A tg 0.99-1.01 | median 1.0126, spread 0.51-1.13 | **inconclusive** (H3 gate) — nominal +1.3% is inside A/A noise; neither confirms <=1% nor contradicts s469's ~+0.16% expectation |
| H3 | A/A tg 0.99-1.01, valid if 0.98-1.02 | A2/A median 0.9521 | **failed** — window too contended; per pre-registered rule H2 downgrades to inconclusive |
| H4 | B/A pp 0.98-1.02 | 0.9836 (A2/A pp 0.8693) | held nominally, but pp A/A shows same contention aliasing; gauge only |
| H5 | confirm = H1 + H2 in range + H3 valid | H1 only | **partial confirm**: exactness confirmed; speed confirm NOT achieved, no Q6 credit, no promotion (Jon's call) |
| H6 | load1m >2 before >=half | 18/18 runs, 4.4-15.2 | held — absolutes steal-affected |

What it changes: (1) s414 Q6 form is now engine-level
exactness-confirmed in isolation (not just probe/decode2
combined) — safe to keep in decode2 on correctness grounds;
(2) engine decode effect remains unmeasured: s469's bound
(logits 1.0071x, ~+0.16% decode, gate >=1.02 not met) is
still the best pricing, decode2's +6.4% stays
Q4-dominated by elimination, not by this row's speed data;
(3) a quiet paired rerun (load <1.5, pp128/gen128 as
originally planned) is owed only if a <=1% engine bound is
ever decision-relevant — expected value low. Nothing
integrated here (disjoint row).
