# s513 Proved sampler topk scope [VM static, no compiler/engine run]

Scope (disjoint): define the proved-crate scope for the sampler
threshold-select top-k only — `select_topk_masked` as shipped in
`engine-v19-kvauto/engine.rt` (s182, retained in v19 stack) and its
call-site contract in `sample_token`. No engine, crate, spec, CI, or
kanban file is edited by this row; no proof contract is weakened;
nothing is built or run. Perf claims are cited, not re-measured.

## Hypotheses
- H1: No proved sampler/top-k crate exists yet: `crates/` holds only
  matvec/matvec-q6/q4k-asm/q4k-block/q6k-block/q8k-quantize, and
  `select_topk_masked` carries no requires/ensures contract in the
  shipped engine (doc comment only) [VM static grep].
- H2: The exactness contract is fully stated by existing docs/code:
  masked scan, descending logit, ties ascending id (strict `>`
  insertion + strict `>` vs cached k-th threshold), `0 < top_k <= 256`
  at the call site, fewer-than-k generatable returns all sorted, and
  finite generatable logits assumed [VM static read].
- H3: The proof blockers are f32 order/NaN semantics and Vec/list
  mutation invariants, not arithmetic: the kernel is compare/shift
  only, so a v1 proof needs an f32 total-order-on-finite spec plus
  sorted-prefix / threshold / tie-priority invariants, mirroring the
  f32-spec blocker already recorded for q8k-quantize [VM static].
- H4: Correct v1 scope is `select_topk_masked` alone. Softmax
  exp/denominator, seeded RNG + cumulative walk, greedy SIMD argmax,
  want_top5 fill, and the k=0 / k>256 collect+sort fallback are
  out of scope (float exp and RNG are separate proof problems;
  fallback equivalence is the oracle statement, not the kernel).
- H5: Existing gates already pin the behaviour a proof must preserve:
  seeded ids identical v17 vs v18-topk across prompts/k/seed edges
  (s182) and paired temp decode 1.72-2.76x [VM t1 contended] /
  ~1.74-1.88x in later kvauto reruns, controls ~1.0 (s193/s352) —
  so the proved crate's oracle can reuse tie/mask/k-edge vectors
  plus those gen_sha gates, with no new bench owed by this row.
- H6: A skeleton crate mirroring q8k-quantize (PROOF-GOALS.md +
  specs/Lib.antt + src/main.rt harness, unproved until compiler
  gate) is the right next row, gated on the same f32-lemmas lane;
  claiming "proved" before a proved build log exists would be false.

## Findings [VM static]
- No sampler crate: `crates/` = matvec-proved, matvec-q6-proved,
  q4k-asm, q4k-block, q6k-block, q8k-quantize; grep topk/top_k/
  sampler over `crates/` = 0 files. `select_topk_masked`
  (engine-v19-kvauto/engine.rt:6787) has a doc contract only; the
  sole requires/ensures hit in lines 6778-6930 is prose in the
  `sample_token` doc comment. Shipped sampler is unproved.
- Call-site contract (engine.rt:6857,6878-6879): threshold path iff
  `temp > 0 && 0 < top_k <= 256`; `sel_k = 5 if want_top5 && top_k < 5 else top_k`
  (= max(top_k,5) when want_top5, given top_k>=1), so the kernel always sees `1 <= k <= 256`.
  That lower bound is load-bearing: at k=0 the kernel would read
  `cand_val[k-1]`. A proved contract must state `k >= 1` (and
  `mask.len() >= logits.len()`, indexed in lockstep) explicitly —
  neither is asserted in the kernel today.
- Kernel shape (6778-6836): clear buffers; collect first k
  generatable (`mask[i] != 0`) ascending id; stable insertion sort
  (strict `>`, ties keep ascending id); if fewer than k, return all
  sorted; else cache `thresh = cand_val[k-1]`, one masked scan
  inserting only on strict `> thresh`, shifting down, refreshing
  thresh. Compare/shift only — no float arithmetic, no exp, no RNG.
  Doc states the finite-generatable-logits assumption; NaN would
  silently never insert on strict `>`, so finiteness (or an explicit
  NaN-exclusion precondition) must be in the proved `requires`,
  not just the comment.
- Behaviour to preserve is already gated: s182 seeded ids identical
  to v17 (3 prompts x k20/k40/k5, edges k=1/k=300/k=0, debug top5),
  greedy gen_sha `6f9867799d6f`; s193 paired temp decode
  1.72-2.76x [VM t1 contended], controls 0.98-1.01; s352 kvauto
  rerun 1.74-1.88x, seeded-identical PASS. No bench is owed or run
  by this scope row; a proved extraction must re-pass those gates.

## Proved scope v1 (next row, not this row)
- Crate: `crates/sampler-topk/` mirroring q8k-quantize shape
  (PROOF-GOALS.md, specs/Lib.antt, src/main.rt harness + oracle
  vectors), skeleton first, "proved" only after a proved build log.
- Statement: for `1 <= k <= 256`, `mask.len() >= logits.len()`,
  finite generatable logits, output cand_id/cand_val equals the
  first `min(k, G)` of all generatable ids sorted by
  (logit descending, id ascending), with
  `cand_val[j] = logits[cand_id[j]]` and `mask[cand_id[j]] != 0`.
- Lemma decomposition: (a) first-k collect = ascending-id prefix of
  generatable; (b) insertion-sort loop invariant: sorted desc,
  ties asc id, multiset preserved; (c) threshold invariant:
  thresh = k-th value, every scanned generatable not inserted is
  `< thresh` or `= thresh` with larger id than the retained tie;
  (d) insert-shift preserves (b)+(c) and buffer length = k;
  (e) fewer-than-k early return = sort-all. (b)-(d) are the work;
  all are order/list lemmas. They need an f32 total-order-on-finite
  spec (cf. q8k-quantize PROOF-GOALS (a) f32 order/abs, classed
  mechanical there), but NOT the s238 rounding lane (q8k (b)+(c):
  add/div/mul rounding, to_bits) and no exp spec, since no
  arithmetic is performed — sampler v1 is strictly easier than
  q8k on the float-spec axis.
- Oracle vectors: ties at threshold (equal logit, later id must
  lose), mask holes, k=1, k=256, G<k, G=0 (call-site m=0 handling
  stays out of kernel scope), descending/ascending/random logits,
  -0.0/+0.0 tie, subnormal/extreme finite values. External oracle
  asserts full stdout (q4k-block pattern), not a substring.
- Anti-goals: no widened k range, no `>=` tie change, no NaN
  handling added to ease the proof, no softmax/RNG/argmax/fallback
  in v1, no local float model that misdescribes codegen `>`
  semantics. Any of those is an engine change with gen_sha
  re-gating, Jon's call.

## Hypotheses checked
| # | predicted | measured [VM static] | verdict |
|---|---|---|---|
| H1 | no sampler crate, no contract | 6 crates listed, 0 sampler hits; doc comment only | held |
| H2 | contract fully stated | stated, plus two unstated preconditions found: k>=1, mask.len()>=logits.len() | held, sharpened |
| H3 | blockers f32-order + Vec invariants | compare/shift only; q8k (a) f32-order mechanical, s238 rounding lane (b)+(c) not needed here | held, sharpened |
| H4 | v1 = kernel alone | exp/RNG/argmax/fallback separable at call site 6857-6907 | held |
| H5 | gates pin behaviour, no bench owed | s182 seeded-identical + s193/s352 paired ratios cited | held |
| H6 | skeleton next, proved only after build log | q8k-quantize shape exists to mirror; no build run here | held |

Changes: scope + lemma decomposition + oracle vectors above are the
deliverable; follow-up row = `crates/sampler-topk/` skeleton gated
on f32-order spec. Nothing built, run, promoted, or weakened.

## Retry verification (2026-12-28, disjoint)
Independent re-check of the uncommitted first attempt: every line
ref, crate list, and cited gate re-verified against
`engine-v19-kvauto/engine.rt`, `crates/`, `bench-sampler/README.md`,
`engine-v18-topk/README.md`. One correction: q8k f32-order (a) is
mechanical there; the s238 lane is rounding (b)+(c), which sampler
v1 does not need (above). `audit.py` transcribes the kernel and
checks it vs a brute-force (logit desc, id asc) oracle: 20,009
cases PASS (9 directed + 20,000 random; ties at threshold, mask
holes incl. mask=2, k=1/k=256, G<k, G=0, -0.0/+0.0, extremes) —
`run.txt`. NaN probe: scanned NaN never inserts (strict `>`), but
a NaN in the first-k collect is retained unsorted
(ids [0,2,1] for [NaN,1,2], k=3), so the finite-generatable
`requires` is load-bearing, not cosmetic. No engine/crate/spec/
CI/kanban file edited; nothing built, run (engine), or promoted.
