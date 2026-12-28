# perf-copy-chain — s427 gated copy-continuation chain gate decision (2026-12-28)

Rank 24. Row text: "Only if ranks 22+23 clear break-even. Gate:
identical greedy ids, copy-workload tok/s >=1.10 [VM t1],
hypotheses first." Ranks 22/23 did **not** clear break-even:

- s425 (`perf-verify-curve/`): row-lane verify c_step_est(N) [VM t1]
  N=2..8: 1.612 / 2.443 / 3.702 / 4.221 / 5.541 / 6.565 / 7.200 —
  near-linear, no knee; c(5)=4.221 vs gate ≤2.2.
- s426 (`perf-copy-acceptance/`): longest-match draft priced at
  that c(N): pooled_gen best speedup 1.007 (m5 k1), copy+JSON best
  1.058 (m3 k1) — both in the marginal band, below the s426 gate
  (pooled ≥1.05, or copy ≥1.10 with pooled ≥0.95) and below this
  row's copy ≥1.10 gate. NO-GO on both sides.

So the engine chain is gated off unless a chain form s426 did not
simulate changes the arithmetic. s426 used one fixed draft length k
for every round, one source occurrence per draft, and a match-length
gate m only. This row simulates, offline [VM], the three remaining
copy-chain levers against the same c(N), plus oracle ceilings, and
issues the go/no-go. No engine change, no downloads, draft cost
priced 0 (favourable to GO, as s426).

## Method (fixed before running)

Streams: the 7 exact-greedy gen streams of s169/s426
(`../perf-speculative/raw/gen_*.txt`, EOS dropped) — primary;
3 teacher-forced repo-s169 streams — secondary, cannot gate alone.
Groups: pooled_gen, copy_json (copy_para+json_people, the row's
copy workload), noncopy_gen, pooled_repo_s169. Pooled rows aggregate
rounds/tokens/cost, never average ratios.

Round semantics as s169/s426 (accept longest correct draft prefix,
+1 bonus/correction token; no draft = 1 plain step). Pricing
generalised to per-round draft length k_i: mean cost per round =
mean over rounds of c(k_i+1) for draft rounds, 1 for no-draft
rounds; speedup = tok/round / mean_cost, c = s425 c_step_est
[VM t1]. Reconstructed token stream asserted identical to target
every config (the identical-greedy-ids gate at sim level; an engine
build would still owe it, but only if this gate passes).

Variants (all longest-match source selection as s426: longest
context suffix occurring earlier with a known continuation, tie =
most recent):

- **fixed (replication):** m=2..5, k=1..7 (s426 grid subset).
- **adaptive-k:** k chosen per round from match length L:
  threshold policies k=1 if L<T else K (T=3..10, K=2..7), and
  ramp policies k=min(K, max(1, L-d)) (K=2..7, d=0..4), m=2..5.
  Rationale: long exact match ⇒ high per-token acceptance ⇒ a
  wider verify may pay only on those rounds.
- **chain re-lookup:** draft built token-by-token; after each
  drafted token, re-run longest-match on the draft-extended suffix
  against the known context and take that occurrence's next token
  (stop if best match < m or no continuation). m=2..5, k=1..7, and
  chain+adaptive-k (threshold/ramp on initial L). Rationale: switch
  source occurrence when a longer match exists for the extended
  suffix instead of committing to one occurrence's continuation.
- **agreement gate:** draft only if every occurrence of the matched
  suffix (at its full match length L, with continuation in context)
  agrees on the next token; m=2..5, k=1..7, plus agreement+adaptive-k
  threshold policies. Rationale: determinism of the continuation in
  context as a confidence signal beyond match length.
- **oracle ceilings (not implementable, bound only):** oracle-gate
  k=1 (draft only rounds where the draft token is correct, m=2..5)
  and oracle-k (draft length = accepted prefix length, min 1, cap 7,
  m=2..5, priced at the k actually used — a verify cannot know k in
  advance, so this overstates any real policy).

Decision gate, pre-registered (row gate + s426 gate): engine chain
is GO only if copy_json speedup ≥1.10 at some implementable config
**and** pooled_gen ≥0.95 at that same config (workload-gated), or
pooled_gen ≥1.05. Below that: NO-GO, chain not built; report the
c(N) scale factor that would flip the best config to the gate.

## Hypotheses

Offline sim [VM]; c(N) [VM t1] from s425. Predictions from s426
numbers (copy best 1.058 m3k1; pooled best 1.007 m5k1; copy m2k4
tok/round 1.701, coverage 0.292, α 0.600; mean match len pooled
2.7 / copy 3.8 at m2k4).

- **H1 (replication):** fixed-grid best speedups reproduce s426
  within ±0.002: pooled_gen 1.007 (m5 k1), copy_json 1.058 (m3 k1);
  reconstructed ids identical to target in every config.
  Fail = harness mismatch, results do not count.
- **H2 (adaptive-k):** best copy_json adaptive speedup
  ∈ [1.05, 1.10] and best pooled_gen ∈ [0.99, 1.02] — at most
  ~+0.04 over fixed-k best on copy, because rounds with L large
  enough to justify K≥3 are a small fraction (mean match 3.8) and
  c(4)=3.702/c(5)=4.221 price those rounds steeply. Predicted:
  does not clear 1.10.
- **H3 (chain re-lookup):** at matched (m,k), chain tok/round
  within ±0.02 of single-source on pooled_gen and copy_json, best
  speedup within ±0.01 of fixed best. Why: if draft token 1 is
  correct, the original occurrence already matches the extended
  suffix at L+1; a switch needs a strictly longer alternative,
  which is rare at gen context lengths; if token 1 is wrong the
  rest of the draft is irrelevant.
- **H4 (agreement gate):** α rises ≥0.10 vs same-(m,k) ungated on
  copy_json at k=1, but coverage falls ≥30% relative; best
  agreement (+adaptive) copy speedup ∈ [1.03, 1.09], still <1.10.
  Why: speedup 1.10 at k=1 needs coverage·(p−0.673) ≥ 0.10
  (p = draft-token acceptance); agreement buys p with coverage.
- **H5 (oracle ceilings):** oracle-gate k=1 copy speedup
  ∈ [1.08, 1.30] (the headroom a perfect confidence gate could
  unlock at c(2)=1.612 is real but bounded by correct-draft
  frequency); oracle-k copy ∈ [1.05, 1.35]. If even oracle-gate
  <1.10, no gating policy at k=1 can clear the row gate at this
  c(2) — a stronger NO-GO.
- **H6 (verdict + flip price):** no implementable config clears
  the gate → **NO-GO, chain not built**. Best copy config would
  need c(N) scaled by ∈ [0.80, 0.95] (i.e. verify ~5–20% cheaper
  across N, or c(2) ≲ 1.45 if the best config is k=1-dominated)
  to reach 1.10 — a cheaper verify kernel, not a better copy rule,
  remains the reopening lever, consistent with s425/s426.

## Results [VM offline sim; c(N) VM t1 from s425]

788 configs, 13.6 s (`study.py`, `results.txt`/`results.json`,
`run.log`). Audit: `longest_match` vs independent naive brute force
0 mismatches at every gen position incl. chain steps; token totals
asserted = target length every config (921 gen / 262 copy tokens).
Headline: **no implementable chain variant clears the gate — NO-GO,
chain not built.** Best copy config is agreement-gated m3 k1 at
1.066, still 0.034 under the row's 1.10; best pooled 1.009, under
1.05. The chain re-lookup itself changes tok/round by exactly 0.000
at every matched (m,k).

Best speedup per family (tok/round, coverage, α in results.txt):

| group | fixed | adapt-k | chain | chain+adapt | agree | agree+adapt | oracle-gate k1 | oracle-k |
|---|---|---|---|---|---|---|---|---|
| pooled_gen | 1.007 (m5k1) | 1.007 | 1.007 | 1.007 | **1.009** (m5k1) | 1.009 | 1.046 (m2) | 1.008 (m5) |
| copy_json | 1.058 (m3k1) | 1.058 | 1.058 | 1.058 | **1.066** (m3k1) | 1.057 | 1.105 (m2) | 1.038 (m3) |
| noncopy_gen | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.024 | — |
| pooled_repo_s169 (teacher-forced) | 0.998 | 0.997 | 0.998 | 0.997 | 1.000 | 0.999 | 1.034 | — |

Why each lever fails:

- **Adaptive-k adds nothing.** Best adaptive copy config
  (m3, T10, K2: widen to k=2 only at match ≥10) = 1.058, identical
  to fixed m3k1 to 3 decimals; every wider/earlier widening loses.
  Long-match rounds are too rare and c(3)=2.443 already prices a
  2-token draft above its acceptance value. Even **oracle-k**
  (draft length = accepted prefix, priced at the k used — not
  implementable) reaches only 1.038 copy / 1.008 pooled: widening
  the verify never pays at this c(N), however well chosen.
- **Chain re-lookup is a no-op on acceptance.** Tok/round diff vs
  single-source = 0.0000 at all 28 (m,k) on pooled and copy;
  speedup diff ∈ [−0.003, 0.000] pooled (chain fills drafts the
  single source truncated at context end, paying wider c(N) for
  tokens that do not raise acceptance). As predicted: a correct
  first draft token already extends the original match to L+1, and
  no strictly longer alternative occurrence exists at these
  context lengths.
- **Agreement gate is the only real gain, and it is small.**
  Copy m3k1: α 0.824→0.862, coverage 0.330→0.316, speedup
  1.058→1.066. Pooled m5k1: 1.007→1.009. It is a better confidence
  signal than match length alone, worth keeping in the drawer if
  verify ever gets cheaper, but it buys +0.008, not +0.042.
- **Oracle ceiling is barely above the gate.** Perfect gating at
  m2k1 (draft only when the token is correct — unimplementable)
  gives copy 1.105, pooled 1.046. So at c(2)=1.612 the entire
  headroom of *any* k=1 gating policy on copy is 1.105, and a real
  policy must also pay draft-lookup cost (priced 0 here; the best
  real config falls to 1.000 if lookup costs 0.25 decode steps per
  draft round, pooled best at 0.17 steps).

Flip price: best copy config (agree m3k1, 262 tok / 206 rounds /
65 draft rounds) reaches 1.10 if draft-round c(N) scales by
0.928, i.e. c(2) ≤ 1.495 vs s425 median 1.612 (−7.3%). Sensitivity:
s425's c_matvec(2) paired range was 1.346–2.001 (contended), i.e.
c_step(2) ∈ [1.440, 2.001], which spans the flip point — at the
range low end agree-m3k1 would price at 1.117, at the high end
0.967. That does not reopen the row: the gate was pre-registered
against the s425 median curve, the range is estimator noise under
sibling contention (s425 H1), and an engine build cannot be gated
on the favourable tail of a contended ratio. It does name the
exact re-gate measurement: a quiet paired c(2) ≤ 1.49 [VM t1]
(then agree-m3k1 copy ≈1.10 before lookup cost), or c(2) ≤ 1.44
for margin. Pooled can never flip by gating alone: best pooled
tok/round 1.041 caps speedup at 1.041 even with free verify.

Limits: 921 gen tokens / 7 prompts / one model, greedy only;
c_step_est is s425's contended paired-ratio estimate, not a shipped
verify kernel; draft lookup priced 0; per-round pricing charges
actual draft length (s426 charged nominal k — identical at k=1,
where all best configs sit); repo streams teacher-forced.

## Hypotheses checked

- **H1 held.** Replication exact: pooled fixed m5k1 1.0072, copy
  fixed m3k1 1.0581 (s426: 1.007 / 1.058); audit 0 mismatches;
  token totals = target in all 788 configs.
- **H2 held.** Adaptive-k best copy 1.058 ∈ [1.05, 1.10], pooled
  1.007 ∈ [0.99, 1.02]; gain over fixed-k ≈ 0.000, even smaller
  than the ≤+0.04 predicted. The winning "adaptive" policy
  essentially never widens (T10/K2). Drop adaptive-k as a lever at
  this c(N) shape.
- **H3 held emphatically.** Chain tok/round diff = 0.0000 at every
  (m,k) (predicted ±0.02); speedup diff ∈ [−0.003, 0.000]
  (predicted ±0.01). Re-lookup finds no better occurrence; chain
  continuation is not a missing piece.
- **H4 partially held.** Best agreement copy 1.066 ∈ [1.03, 1.09]
  and <1.10 as predicted, but the mechanism numbers missed:
  α gain at m3k1 only +0.038 (predicted ≥0.10) and coverage fell
  only 4% relative (predicted ≥30%) — agreement is mostly implied
  by a length-3 match already, so it filters few rounds, but the
  few it filters are disproportionately wrong. Net effect still
  the largest of any lever tested (+0.008 copy).
- **H5 partially held.** Oracle-gate copy 1.105 ∈ [1.08, 1.30]
  held — and it is the decision-relevant number: perfect gating
  clears 1.10 by only 0.005 before lookup cost. Oracle-k copy
  1.038 vs predicted [1.05, 1.35] failed low: even cheating on
  draft length, wider verify loses. Pooled oracle-gate 1.046
  < 1.05 pooled gate.
- **H6 held.** Verdict **NO-GO, chain not built**: best copy
  1.066 < 1.10 (same config pooled 0.997 ≥ 0.95, so the copy leg
  is the binding one), best pooled 1.009 < 1.05. Flip scale 0.928
  ∈ [0.80, 0.95] as predicted; c(2) flip point 1.495 vs predicted
  ≲1.45 — verify needs ~7% cheaper, not ~10%, because the
  agreement gate did slightly better than priced in. Reopening
  lever unchanged: cheaper verify (quiet paired c(2) ≤ 1.49
  [VM t1] re-gates agree-m3k1), or a real draft model; no
  copy-from-context rule — fixed, longest, adaptive, chained, or
  agreement-gated — clears the gate at s425's c(N).

What changes: s427 closes the gated copy-continuation chain row
as NO-GO by its own precondition (ranks 22+23 did not clear
break-even) and by simulation of every chain variant s426 left
open. Speculation reopens only on (a) quiet c(2) ≤ 1.49 paired
[VM t1] / dot-form verify clearing its gate, or (b) a real draft
with measured α above the s426 c_max numbers. Agreement gating
(+0.008 copy) is the one idea to carry into that future design.

## Reproduce

```bash
python3 study.py    # ~14 s, deterministic, no downloads
```

Files: `study.py`, `results.txt`, `results.json`, `run.log`.
