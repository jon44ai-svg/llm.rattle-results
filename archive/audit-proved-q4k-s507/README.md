# s507 Proved q4k crate CI audit [VM static, no compiler run]

Scope (disjoint from s508 q6k): crates/q4k-asm + crates/q4k-block,
their proved/unproved wiring in .github/workflows/ci.yml, and the
s343 drift gate tools/check_proved_ci.py as it applies to q4k.
No proof contract, spec, axiom, or CI gate is weakened by this row;
audit + mutation probes run on copies in /tmp only.

## Hypotheses
- H1: `python3 tools/check_proved_ci.py` passes on this tree
  [VM static] — s343 gate is wired into the python job and ci.yml
  still lists all 5 proved crates.
- H2: Zero proof holes in q4k crates: grep for
  assume/axiom/admit/sorry/trusted/hole over
  crates/q4k-asm + crates/q4k-block (src/specs/proofs) = 0 hits
  outside comments/docs — CLAUDE rule 5, proved rounds closed goals
  with lemmas, not holes.
- H3: Proved job stages (BUILD.bazel+src+specs+proofs), bazel-builds
  //examples/q4k-asm:q4k_asm + //examples/q4k-block:q4k_block, runs
  q4k_asm check and q4k_block | oracle.py --check, sha256-verifies
  compiler, dispatch/schedule-only — per docs/PROVED-CI-AUDIT.md.
- H4 (gate sensitivity, mutation on /tmp copies): s343 gate catches
  removing a q4k bazel target, but MISSES at least 2 of: (a) deleting
  the q4k-block oracle --check line, (b) dropping specs/proofs from
  the staging cp, (c) appending `|| true` to the q4k_block run —
  because it substring-matches crate names/targets, not step bodies.
- H5: q4k-asm has no external oracle.py (self-check `check` arg
  only); q4k-block's exactness in CI rests on
  kernels/q4k-block/oracle.py --check asserting the full stdout
  (known vectors + checksum), not a substring.
- H6: Bazel cache cannot serve a stale q4k proof for changed crate
  sources: key includes hashFiles('crates/**'), save is success-only;
  restore-keys fallback is safe only via Bazel content addressing.
  Residual gap (known s319/s343): proved job never runs on push/PR,
  so a proof-breaking q4k change merges and is caught at next
  dispatch/weekly schedule.

## Findings [VM static]
- Gate today: `python3 tools/check_proved_ci.py` PASS (5 crates).
  Oracle self-test PASS: 257 blocks, checksum=-5480483.
- Holes: 0 assume/axiom/admit/sorry/trusted/hole in q4k src/specs/
  proofs (hits are comments: "unproved build runs reference body",
  "bsums not trusted"). `#[unconfined]` (12x both crates) is only on
  harness/generator/main fns, not maddubs_dot/block_sm kernels.
  Contracts present: q4k-asm main.rt 11 requires/ensures lines,
  q4k-block 17; Within bounds |S|<=30723840, |M|<=2048256 in specs.
- CI proved job (ci.yml:464-497): stages q4k-asm+q4k-block
  (BUILD.bazel+src+specs+proofs), bazel builds :q4k_asm/:q4k_block,
  runs `q4k_asm check` (asserts asm==scalar at 32..1048576 +
  saturation vectors, main.rt:151-176) and q4k_block stdout through
  oracle.py --check (exact 8 block lines + 257-block checksum,
  check_output asserts equality, not substring). Compiler
  sha256-verified; dispatch/schedule-only; cache key
  bazel-v2-<compiler>-hashFiles('crates/**'), save success-only.
- GATE WEAKNESS (mutation probes on /tmp copies, real tree
  untouched): check_proved_ci.py catches dropping
  //examples/q4k-block:q4k_block (exit 1) but MISSES 6/7 weakenings
  (exit 0 PASS): deleting q4k-block oracle --check line; dropping
  specs/proofs from staging cp; `|| true` on q4k_block run;
  q4k_asm check->bench; continue-on-error on proved job; removing
  q4k-asm+q4k-block from staging loop. Cause: substring checks
  (`c in CI`, target prefix, binary name anywhere) — unproved job
  alone satisfies most. Recommended strengthening (not applied
  here, shared file / s508 disjointness — parent to wire once):
  parse proved job block only; assert exact staging loop + cp list,
  exact bazel target lines, exact run+oracle lines, and forbid
  continue-on-error/`|| true` in proved job except du/compiler-
  download steps.
- Residual: proved job never on push/PR (known s319/s343 gap);
  q4k-asm has no external oracle (self-check only, but asm-vs-scalar
  assert inside proved binary); restore-keys fallback relies on
  Bazel content addressing for stale-proof safety.

## Hypotheses checked
| # | predicted | measured [VM static] | verdict |
|---|---|---|---|
| H1 | gate PASS | PASS, exit 0 | held |
| H2 | 0 holes | 0 in code/specs/proofs; comment hits only | held |
| H3 | stage+build+run+oracle, sha, dispatch/sched | ci.yml:464-497 as predicted | held |
| H4 | catches target drop, misses >=2 of oracle/staging/\|\|true | catches target; misses all 3 + 3 more (6/7) | held, worse |
| H5 | q4k-asm self-check only; q4k-block oracle exact | no q4k-asm oracle.py; oracle asserts 8 lines+checksum equality | held |
| H6 | cache key crates/**, success-only save; push/PR gap | as predicted | held |
Changes: no contract/CI weakened; follow-up = strengthen
check_proved_ci.py per above (single shared edit, after s508).
