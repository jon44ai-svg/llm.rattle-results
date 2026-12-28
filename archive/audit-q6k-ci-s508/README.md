# s508 — proved q6k crate CI audit

Scope (disjoint from s507 q4k): the two Q6_K proved crates
`crates/q6k-block` (Stage B) and `crates/matvec-q6-proved`
(Stage C), their wiring in `.github/workflows/ci.yml`
(python / unproved / proved jobs), and the s343 static gate
`tools/check_proved_ci.py` as it applies to them. Read-only
audit: no ci.yml / tools / crate edits in this row (shared
files belong to the integrator; fixes proposed, not applied).
No compiler/Bazel run, no downloads, no promotion. Static +
oracle + mutation checks on [VM], stdlib python only.

## Hypotheses

Registered before any check ran (CLAUDE rule 12). Each is
pass/fail against files at branch head `576d9dd`.

- H1 (proved wiring complete): both q6 crates are staged
  (BUILD.bazel+src+specs+proofs), Bazel-built by exact target
  (`//examples/q6k-block:q6k_block`,
  `//examples/matvec-q6-proved:matvec_q6_proved`), run, and
  oracle-`--check`ed in the proved job; compiler sha256-verified
  and pinned; actions SHA-pinned. Expect: all present.
- H2 (per-push coverage asymmetry): `q6k-block` gets per-push
  coverage (python oracle `--selftest` + unproved build/oracle)
  but `matvec-q6-proved` gets none — no python selftest, no
  unproved build — so a Stage C source/oracle regression can
  land on main and only the dispatch/weekly proved job catches
  it. Expect: asymmetry confirmed by grep of ci.yml jobs.
- H3 (proof-breakage latency): for both crates, a
  `proofs/*.antt`-only breakage is invisible to python+unproved
  jobs (neither reads proofs/) and to push/PR triggers of the
  proved job (dispatch/schedule only, cron weekly Mon 03:17
  UTC): worst-case detection latency ~7 days on main. Expect:
  confirmed; no path-filtered proved trigger exists.
- H4 (s343 gate is substring-weak): `tools/check_proved_ci.py`
  passes today but mutations that break real q6 coverage still
  pass it — specifically (a) deleting the matvec-q6 oracle
  `--check` line, (b) deleting a q6 crate from the staging
  loop only, (c) renaming a Bazel target suffix
  (`:q6k_block` → `:q6k_block_typo`), (d) deleting the q6
  binary-run line. Expect: ≥3 of 4 mutations undetected,
  because checks are `c in CI` / `//examples/{c}:` /
  underscore-name-anywhere substrings, oracle lines unchecked.
- H5 (no holes/axioms): no `axiom`/`admit`/`sorry`/hole markers
  in either crate's src/specs/proofs; the only trusted surface
  is `epilogue_f32` (unconfined) in matvec-q6, as DESIGN.md
  states. Expect: clean grep except documented epilogue.
- H6 (duplication drift): Stage A/B content copied into
  matvec-q6 has not drifted: `specs/Maddubs.antt` byte-identical
  across crates; `proofs/Maddubs.antt` identical modulo crate
  rename; q6k-block `proofs/Lib.antt` content is a subset/
  prefix-shape of matvec-q6's (Stage C only adds). Expect:
  identical modulo rename; any other diff is a finding.
- H7 (oracle strength): both `oracle.py --selftest` pass
  locally [VM], and `--check` rejects a one-digit mutation of
  a valid output line (negative test; valid output synthesized
  from oracle's own expected constants where no binary exists
  locally). Expect: selftests pass, mutation rejected.
- H8 (doc staleness): crate PROOF-GOALS.md files still read as
  pre-verdict ("expected remaining goals" / "awaiting
  redispatch") although ci.yml + docs record dispatch
  52046339271 all-green with all 5 crates and warm repeat
  52047270350 — i.e. proved status is recorded in CI/docs, not
  in the crates. Expect: stale; no proved-green record inside
  either q6 crate dir.
- H9 (cache correctness): Bazel cache key includes
  `hashFiles('crates/**')` + compiler commit, save is
  success-only, so a q6 proof change cannot be masked by a
  stale exact-key cache; restore-keys fallback only reuses
  stdlib/logic artifacts (Bazel content-addresses actions).
  Expect: sound as written; oracle.py-only changes needlessly
  bust the exact key (cost, not correctness).

## Hypotheses checked

Run: `python3 audit-q6k-ci-s508/audit.py` [VM, stdlib, 5.7 s],
full output `run.txt`. No Bazel/compiler run — proved-green
status itself rests on recorded dispatch 52046339271 /
52047270350, not re-verified here.

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| H1 | both q6 staged+built+run+oracle in proved | all True both crates; stage copies BUILD/src/specs/proofs; sha256sum -c; pins present; 0 unpinned actions | held |
| H2 | matvec-q6 zero per-push coverage | python: q6k-block 1 / matvec-q6 0; unproved: 2 / 0; no matvec-q6 selftest or unproved build anywhere | held |
| H3 | proof breakage latency ~7 d | proved dispatch/schedule only, cron `17 3 * * 1` weekly, no `paths:` filter in ci.yml | held |
| H4 | ≥3/4 gate mutations undetected | 4/4 undetected (a oracle-line delete, b staging-loop drop, c target-suffix typo, d binary-run delete) + combined e undetected; control f (name gone) correctly fails | held, worse than predicted |
| H5 | no holes; only epilogue trusted | 0 axiom/admit/sorry/hole; `#[unconfined]` = next_u64/make_block_q/check_correctness/main (harness, both crates) + epilogue_f32 (matvec-q6 only); all kernel fns `#[total]` (8 / 11) | held (harness unconfined is by design, oracle-checked) |
| H6 | no Stage A/B drift | specs/Maddubs byte-identical; proofs/Maddubs identical modulo rename (893 lines); specs/Lib pure addition (+54/−0); proofs/Lib +579/−6 (5 import lines + `elem-q8`→`pub elem-q8`); Invariants +57/−2 imports; src +217/−17 (header comment) | held |
| H7 | selftests pass, --check strict | both selftest rc0 [VM]; synthetic expected (20 / 34 lines) rc0; one-digit mutant rc1; truncated rc1, both crates | held |
| H8 | PROOF-GOALS stale | neither crate mentions 52046339271; q6k "expected remaining"+"unproved only"; matvec-q6 awaiting×4, same phrases | held |
| H9 | cache sound | key `hashFiles('crates/**')`+commit, restore-keys fallback, save success-only, timeout 60 | held |

## Findings (ranked)

1. **s343 gate gives false assurance for q6 (H4).** Its PASS
   line claims "5 crates staged+built+run" but it checks only
   substrings: deleting either q6 oracle `--check` line,
   dropping matvec-q6 from the staging loop, typo-ing
   `:q6k_block`, or deleting the q6 binary run all still PASS.
   A refactor could silently drop proved q6 coverage and every
   per-push job stays green; only the weekly proved run (which
   would then not test q6 either, in cases a/b/d) — in case
   a/b/d nothing ever fails. Fix (integrator, shared file):
   in `tools/check_proved_ci.py` assert exact strings per
   crate: staging-loop membership, `//examples/{c}:{c_}`,
   `"$BIN/{c}/{c_}"`, and `crates/{c}/oracle.py --check`
   (q4k-block's oracle lives in kernels/ — s507's side).
   `audit.py` H1 block is a drop-in stricter check.
2. **matvec-q6-proved has zero per-push coverage (H2).**
   q6k-block: python selftest + unproved build/oracle per push.
   matvec-q6: neither — its oracle selftest (exhaustive unpack,
   T-bound attainment, f32 rounding pin) and an unproved
   build+oracle (34 lines) are free to add and catch Stage C
   source/oracle regressions on the PR, not ≤7 days later.
   Proposed ci.yml additions (integrator): python job
   `python3 crates/matvec-q6-proved/oracle.py --selftest`;
   unproved job build `matvec_q6_proved` from
   `crates/matvec-q6-proved/src/main.rt` + oracle `--check`,
   mirroring the q6k_block lines.
3. **Proof-only breakage latency ≤7 days (H3), both crates.**
   Accepted tradeoff (cold proved 11m41s, warm 1–4 min per
   ci.yml header) but note warm cost is now PR-affordable:
   a path-filtered proved job on `crates/**` PRs would close
   it; decision for Jon/integrator, not taken here. Until
   then, crate-touching PRs should dispatch proved manually.
4. **Crate docs stale (H8).** PROOF-GOALS.md in both q6 crates
   still reads pre-verdict; proved-green record lives only in
   ci.yml comment + docs/OVERNIGHT-2026-12-26.md. Append the
   52046339271/52047270350 verdict to both files (integrator;
   disjoint rule kept this row out of crate dirs).
5. No drift, no holes, oracles strict, cache sound (H5–H7,H9):
   Stage C copy discipline is intact — future Stage B fixes
   must still be applied twice (specs/proofs Lib + src are
   near-copies, +579-line superset), which is the standing
   drift risk H6 should be re-run against after any q6 edit.

## What this changes

- Next rows (proposed, not claimed): (i) strengthen
  check_proved_ci.py exact-string asserts + mutation tests;
  (ii) matvec-q6 per-push selftest+unproved oracle in ci.yml;
  (iii) PROOF-GOALS verdict append; (iv) Jon decision:
  path-filtered proved-on-PR vs weekly+manual dispatch.
- Belief dropped: "s343 PASS ⇒ q6 proved coverage wired" —
  it only proves the names appear somewhere in ci.yml.
