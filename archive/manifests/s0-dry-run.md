# Archive manifest (dry-run)

Base commit: `d12cb1eb384ced7889c55a1c35d03bd298fd33fff96e2cceec11cea8b642c54b`

Verdicts: archive-candidate 36, blocked 238, keep 31

## Archive candidates (no safety-check hits)

| dir | files | lines |
|---|---:|---:|
| bench-s460-q6k-tile | 142 | 13401 |
| bench-s490-t2-prefill | 23 | 5030 |
| bench-s520-pp256 | 54 | 5460 |
| bench-s521-pp1024 | 62 | 4465 |
| bench-s522-decode-ctx512 | 20 | 562 |
| bench-s524-t2-fair-ggml-decode2 | 14 | 683 |
| bench-s525-loadmode-quiet | 18 | 4249 |
| bench-s526-sampler-quiet | 5 | 331 |
| bench-s560-q4-tile-confirm | 12 | 1441 |
| bench-s563-gateup-quad | 10 | 887 |
| bench-s564-swiglu-staging | 58 | 21494 |
| bench-s568-epilogue-e | 19 | 8636 |
| bench-s570-q6-hoist | 31 | 10377 |
| bench-s571-q4-hoist | 27 | 8828 |
| bench-s572-kvwrite-f16-bundle | 8 | 8849 |
| docs-security-s558 | 1 | 111 |
| engine-v19-kvauto-embedcache | 12 | 9064 |
| engine-v19-kvauto-ropehoist-s574 | 10 | 8476 |
| kernel-q4-roofline2-s580 | 12 | 2252 |
| perf-argmax-orig-s578 | 85 | 28808 |
| perf-attn-pair-s573 | 5 | 807 |
| perf-dispatch-clock-s577 | 5 | 584 |
| perf-q5-integrate-s582 | 9 | 528 |
| perf-q6-roofline-s480 | 9 | 1465 |
| perf-repack-soa2p-s584 | 7 | 9232 |
| perf-topk-threshold-s472 | 5 | 449 |
| phone-s553-termux-build | 5 | 685 |
| phone-s554-pinning-prep | 5 | 860 |
| phone-s555-bench-harness | 5 | 1108 |
| release-packaging-s559 | 1 | 151 |
| sampler-threshold-s579 | 9 | 286 |
| tools-bench-summary-s551 | 5 | 621 |
| tools-board-recount-s549 | 4 | 900 |
| tools-hypotheses-checker-s552 | 5 | 2117 |
| tools-pr-ci-watcher-s550 | 4 | 683 |
| vnni-prefill | 9 | 673 |

Blocked means a safety check hit; a slice may still move
a blocked dir after updating pointers, naming it in the PR.

## Notes

Delta vs audit pin `4164e29` (S1 candidate list = 35 unreferenced dirs
excl. `colab-cache-manifest-s557`, ~163,900 lines):

- All 35 audit S1 dirs are still archive-candidates. None dropped.
- One addition: `vnni-prefill` (9 files, 673 lines), created after the
  pin by the still-open s416 VNNI lane. It has no safety-check hits only
  because no open row names it exactly. Exclude it from S1 until the
  s416 owner / Jon calls it landed or rejected; the generator cannot
  know lane ownership.
- Candidate total here: 36 dirs, 715 files, 164,553 lines (newline
  count; audit line counting differs by ~20 lines on the same set).
- Top-level dirs at base: 305 (302 at pin; archive/ itself now counts,
  plus post-pin additions). Verdicts: keep 31, archive-candidate 36,
  blocked 238.
- Mention-scan excludes raw `.kanban/` history by design: historical
  mentions resolve by prepending `archive/` (rule 13); only open kanban
  rows block (check 2). Counting superseded kanban lines would block
  14 of the audit's 35 on history alone.
- `colab-cache-manifest-s557` verdict is keep (keep-list): the audit
  reported `validate_manifest.py` dependents in two loader checks; at
  this base no exact-name reference exists outside the dir, so S5 must
  re-verify before folding it into `tools/`.
- check_links baseline at base: 411 md files, 79 relative links,
  0 broken (before S0 files; re-run in PR verification).
- CodeGraph evidence input not supplied for this dry-run: candidates
  rest on checks 1-3 minus CodeGraph dependents. S1 must supply it
  (CODEGRAPH_TELEMETRY=0) before moving anything.
