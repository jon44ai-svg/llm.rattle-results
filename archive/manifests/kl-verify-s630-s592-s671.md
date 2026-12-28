# Archive manifest (dry-run)

Base commit: `unknown`

Verdicts: archive-candidate 4, blocked 1, keep 36

## Archive candidates (no safety-check hits)

| dir | files | lines |
|---|---:|---:|
| perf-false-sharing-s592 | 12 | 17454 |
| perf-verify-ck-s671 | 9 | 9246 |
| profile-residue | 9 | 1588 |
| quality-kl-root-s630 | 23 | 1582572 |

Blocked means a safety check hit; a slice may still move
a blocked dir after updating pointers, naming it in the PR.
