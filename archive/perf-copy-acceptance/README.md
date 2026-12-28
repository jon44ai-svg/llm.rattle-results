# perf-copy-acceptance — s426 offline longest-match copy acceptance (2026-12-28)

Rank 23. s169 (`perf-speculative/`) measured fixed-n prompt-lookup:
copy/JSON 1.65–1.91 tok/round, pooled generation 1.20 (n2k4),
pooled NO-GO. s425 (`perf-verify-curve/`) then measured the
small-N verify cost curve c(N) [VM t1] with no knee. This row asks
the remaining draft-side question with **no engine change**: does
a longest-match (suffix / copy) draft — instead of fixed n=2/3 —
raise acceptance enough that, priced at s425's c(N), expected
speedup clears 1.0 anywhere that matters?

## Method (fixed before running)

Offline Python simulation [VM], no downloads, no engine build/run.

Streams (token ids already in repo, or tokenized locally):

- **gen (primary, exact for greedy):** the 7 s169 engine
  generations in `../perf-speculative/raw/gen_*.txt`
  (prompt_ids = context, gen ids = greedy argmax stream, trailing
  EOS dropped, as s169). Workloads: qa_sky, code_fib,
  list_primes, copy_para, json_people, count_words, essay_cache.
- **repo-s169 (teacher-forced):** the 3 s169 repo texts
  (`tok_repo_*.txt`), first 64 tokens context, rest target.
- **repo-expanded (teacher-forced, secondary):** 6 repo files
  capped at 12000 chars each, tokenized with the repo reference
  encoder (`tokenizer/encode/reference.py`) over the local
  Qwen3-0.6B GGUF vocab/merges (sha-verified as in
  `fuzz-tokenizer/`; no download): `docs/DEAD-ENDS.md` (prose),
  `perf-speculative/README.md` (prose), `README.md` (prose,
  overlaps repo-s169 at a longer cap), `perf-speculative/acceptance.py`
  (code), `perf-verify-curve/verify_curve.c` (code),
  `perf-speculative/acceptance.json` (structured JSON).
  First 64 tokens context, rest target. Teacher-forced repo
  acceptance is a copy-workload proxy and overstates free-running
  generation acceptance; it cannot by itself gate engine work.

Drafts, simulated in greedy speculative rounds exactly as s169
(accept longest correct draft prefix, +1 bonus/correction token
per verify round, no-draft round = 1 plain decode step):

- **fixed n=2,3** prompt-lookup (s169 baseline, replication check).
- **longest-match m=2,3,4,5:** longest suffix of the current
  context that occurs earlier in the context with at least one
  continuation token still inside the context; tie-break most
  recent occurrence; draft = up to k tokens following that
  occurrence (truncated to known context); no draft if the
  longest match is < m. Match-length stats recorded.
- Draft length k = 1..7, i.e. verify width N = k+1 = 2..8,
  covering the whole s425 curve.

Pricing at s425 c(N) [VM t1], c_step_est (matvec curve converted
0.857·c_matvec + 0.143·N): N=2: 1.612, 3: 2.443, 4: 3.702,
5: 4.221, 6: 5.541, 7: 6.565, 8: 7.200. Expected speedup vs
plain decode, draft cost ≈ 0, fallback rounds cost 1 step
(s169 formula):

    speedup = tok/round / (coverage·c(k+1) + (1−coverage)·1)

Also reported per config: coverage, α per drafted token,
tok/round, and break-even verify cost
c_max = (tok/round − (1−coverage)) / coverage (the c at which
speedup = 1.0), so the gap to s425's c is explicit. Pooled rows
aggregate rounds/tokens, never average ratios. Groups:
pooled_gen, pooled_repo_s169, pooled_repo_expanded,
copy+JSON (copy_para+json_people), noncopy_gen (the other 5 gen
streams), plus every stream individually.

Decision gate, pre-registered: engine work is GO only if
pooled_gen speedup ≥ 1.05 at some (m,k), or copy+JSON ≥ 1.10
with pooled_gen ≥ 0.95 (workload-gated). Anything in
1.00–1.05 is marginal/inconclusive, not a GO: s425's c(N) is a
contended paired-ratio estimate (e.g. c_matvec(2) range
1.346–2.001) and draft lookup cost is priced at 0 here.

## Hypotheses

Offline acceptance sim [VM]; c(N) [VM t1] from s425. Ranges are
predictions made before running `study.py`, from s169 fixed-n
numbers (pooled gen n2k4 tok/round 1.202, coverage 0.21, α 0.25;
copy_para 1.645, json_people 1.667; pooled repo n2k4 1.141).

- **H1 (sanity):** fixed-n replication reproduces s169 pooled
  tok/round within ±0.002 (gen n2k4 1.202, n3k4 1.126; repo-s169
  n2k4 1.141), and the reference encoder reproduces the s169
  `tok_repo_*` prompt_ids exactly for the same texts/caps
  (README 6000, engine-v17 README 6000, CLAUDE 3000 chars).
  Fail = harness/tokenizer mismatch; expanded-repo numbers then
  do not count.
- **H2 (longest-match gain, pooled gen, k=4):** m=2 tok/round
  ∈ [1.24, 1.38] (above fixed n2k4 1.202 — longer context picks
  better continuations) with coverage within ±0.03 of 0.21
  (draft existence for m=2 is the same bigram-repeat condition
  as n=2; only the chosen occurrence changes). m=3 tok/round
  ∈ [1.18, 1.32], α at least 0.03 above m=2 α, coverage
  ∈ [0.08, 0.16] (fewer, better drafts).
- **H3 (copy/structured, k=4):** copy+JSON pooled tok/round
  ∈ [1.75, 2.15] at m=2 or m=3; individually copy_para
  ∈ [1.70, 2.05], json_people ∈ [1.75, 2.20]. Why: these are
  the workloads where a long exact match exists to find.
- **H4 (speedup vs s425 c(N) — the decision):** pooled_gen
  speedup < 1.00 at every (m,k), best ∈ [0.85, 0.99] at k=1
  or k=2 (smallest verify width), and best k=4 speedup
  ∈ [0.68, 0.85] (c(5)=4.221 swamps tok/round ≈ 1.3 at
  coverage ≈ 0.2). Copy+JSON best speedup ∈ [0.95, 1.12],
  attained at k=1, with k=4 speedup < 0.95. Predicted verdict
  under the gate above: **NO-GO pooled; copy at best marginal.**
- **H5 (repo-expanded, teacher-forced):** m=2 k=4 tok/round
  ∈ [1.20, 1.45] pooled, k=4 speedup ∈ [0.70, 0.90], best-k
  speedup < 1.05; code/JSON streams beat prose streams by
  ≥ 0.10 tok/round at m=2 k=4 (repeated identifiers/structure
  copy better than prose).
- **H6 (k scaling / break-even gap):** pooled_gen m=2
  tok/round rises with k but speedup peaks at k ≤ 2 and falls
  ≥ 0.08 from its peak by k=7 (c(N) near-linear ≈ 0.85·N
  leaves no sweet spot at larger k). Break-even c_max for
  pooled_gen m=2 k=4 ∈ [1.8, 2.6] steps vs s425 c(5)=4.221 —
  verify would need to get ~40–55% cheaper before pooled
  longest-match speculation pays.

## Results [VM offline sim; c(N) VM t1 from s425]

Full grid in `results.txt` / `results.json` (`study.py`, 3.6 s);
`audit.py` / `audit.txt` verify the harness (below). Headline:
**longest-match barely beats fixed-n on generation, and priced at
s425's c(N) nothing clears the pre-registered gate — NO-GO stands,
now for the longest-match draft too, not just fixed-n.**

Acceptance at k=4 (coverage, α, tok/round) and best speedup over
all (m,k), speedup = tok/round/(coverage·c(k+1)+1−coverage):

| group | fixed2 k4 | longest m2 k4 | longest m3 k4 | best speedup (cfg) |
|---|---|---|---|---|
| pooled_gen (921 tok) | .205, .250, 1.202 | .201, .263, 1.209 | .111, .286, 1.126 | 1.007 (m5 k1) |
| copy+JSON | .310, .531, 1.658 | .292, .600, 1.701 | .207, .611, 1.506 | 1.058 (m3 k1) |
| noncopy_gen | .178, .123, 1.084 | .178, .123, 1.084 | .085, .073, 1.023 | 1.000 (m5 k1) |
| pooled_repo_s169 | .257, .138, 1.141 | .255, .142, 1.144 | .090, .242, 1.086 | 0.998 (m5 k1) |
| pooled_repo_expanded | .405, .316, 1.506 | .386, .363, 1.556 | .227, .499, 1.447 | 1.041 (m5 k1) |
| exp_prose | .270, .145, 1.156 | .269, .148, 1.159 | .109, .201, 1.088 | 0.995 (m5 k1) |
| exp_code_json | .546, .407, 1.872 | .516, .489, 1.997 | .355, .600, 1.841 | 1.076 (m4 k1) |

Per-stream k=4 longest m2 tok/round: copy_para 1.645 (unchanged
from fixed2), json_people 1.739 (fixed2 1.667), code_fib 1.111,
list_primes 1.159, qa_sky 1.026, essay_cache 1.060, count_words
1.000. Best per-stream speedup is always at k=1: json_people
1.064 (m3), copy_para 1.048 (m3), everything else ≤ 1.006.

Why the gain is tiny on gen: mean longest-match length on draft
rounds is only 2.7 tokens pooled_gen m2 k4 (3.8 copy+JSON), and
longest_m3 is **identical to fixed3 on every gen stream at every
k** — in ~200-token contexts the most recent trigram occurrence
is already (tied for) the longest match, so longest-match has
nothing extra to find. It only separates from fixed-n on the
longer repo streams. Raising m trades tok/round for selectivity:
pooled_gen k4 speedup rises m2 0.734 → m3 0.829 → m4 0.935 →
m5 0.947, and m5 k1 reaches 1.007 — but at coverage 0.054 and
tok/round 1.041, i.e. mostly not drafting; even a free verify
(c=1) caps that config at 1.041×, below the 1.05 gate, and any
real draft-lookup cost (priced 0 here) erases the 0.7% margin.
Speedup falls monotonically with k in every group (pooled_gen m2:
k1 0.979 → k7 0.555): at s425's near-linear c(N), draft length
beyond 1 never pays at these acceptance rates.

Repo-expanded caveat: the pooled expanded numbers are dominated
by `exp_json` (target 5960 tok, m2 k4 tok/round 3.088, mean match
21.2 tokens — `acceptance.json` is machine-generated repetitive
keys/numbers, and teacher-forcing lets longest-match copy exact
repeated blocks) and `exp_code_c` (1.767). Prose expanded
(1.159) matches repo-s169 (1.144). exp_json alone reaches 1.133
(m3 k1) teacher-forced; that is a copy-the-file proxy, not
free-running generation evidence, and does not gate engine work
per the method above.

Break-even arithmetic: pooled_gen m2 k4 c_max = 2.04 steps vs
s425 c(5) = 4.221 (verify must get ~52% cheaper to break even,
~59% cheaper — c ≤ 1.75 — to clear 1.05×); copy+JSON m2 k4
c_max = 3.40, and clearing the 1.10 workload gate needs
c(5) ≤ 2.87. Re-gate triggers unchanged in kind: a verify kernel
with c(5) ≲ 2.9 (copy-gated) or ≲ 1.75 (pooled), or a draft with
materially higher α than copy-from-context (real draft model) —
longest-match itself is not the missing piece.

Audit (`audit.txt`): fixed-n replication exact (below);
reference encoder reproduces all 3 s169 `tok_repo_*` id streams
exactly when fed the s169-commit (6c629ab) file contents —
current README/CLAUDE have drifted since s169, which is why
validation against current files is 1/3; expanded-repo
tokenization therefore counts. Brute-force longest-match check:
0 draft mismatches at all 6328 context positions of the gen +
repo-s169 streams.

Limits: 921 gen tokens / 7 prompts / one model, greedy only;
c_step_est is s425's contended paired-ratio estimate converted
from matvec (not a shipped verify kernel); draft cost priced 0;
teacher-forced repo streams overstate generation acceptance.

## Hypotheses checked

- **H1 partially held.** Fixed-n replication exact: pooled_gen
  n2k4 1.202, n3k4 1.126, repo-s169 n2k4 1.141, all within
  ±0.002 of s169. Tokenizer validation as written failed 2/3
  against current files (README, CLAUDE), but the audit shows
  the encoder is exact against the s169-commit contents of all
  3 files — file drift, not encoder mismatch. Expanded numbers
  count, with the drift noted. Belief updated: validate against
  pinned-commit contents, not working-tree files.
- **H2 failed.** Pooled_gen k4: m2 tok/round 1.209 vs predicted
  [1.24, 1.38] — only +0.007 over fixed2, not the expected
  continuation-quality gain; m3 1.126 vs [1.18, 1.32]. Coverage
  parts held (m2 0.201 within ±0.03 of 0.21; m3 0.111 in
  [0.08, 0.16]); α gap m3−m2 = 0.023 vs predicted ≥ 0.03.
  Why it failed: gen contexts are short, mean match 2.7 tokens,
  most-recent-trigram already longest — there is little longer
  context for longest-match to exploit. Drop the belief that
  suffix matching materially beats fixed-n at gen scale.
- **H3 failed (low).** Copy+JSON m2 k4 tok/round 1.701 vs
  [1.75, 2.15]; copy_para 1.645 vs [1.70, 2.05] (longest-match
  changed nothing there); json_people 1.739 vs [1.75, 2.20]
  (just below). Copy acceptance is real but capped ~1.65–1.74
  at k4 on these streams regardless of draft rule.
- **H4 partially held; verdict held.** Pooled_gen best speedup
  1.007 (m5 k1) vs predicted < 1.00, best ∈ [0.85, 0.99] —
  failed narrowly, via m4/m5 selectivity I underweighted; best
  k4 speedup 0.947 (m5) vs predicted [0.68, 0.85] — failed for
  the same reason (selective drafting wastes fewer verifies).
  Copy+JSON parts held: best 1.058 at k1 ∈ [0.95, 1.12], k4
  best 0.904 < 0.95. Under the pre-registered gate (pooled
  ≥ 1.05, or copy ≥ 1.10 with pooled ≥ 0.95) the verdict is
  **NO-GO**: 1.007 and 1.058 are both in the marginal band.
- **H5 partially held.** Pooled expanded m2 k4 tok/round 1.556
  vs [1.20, 1.45] — above range, driven by exp_json's repeated
  blocks (see caveat); k4 speedup 0.694 vs [0.70, 0.90] (just
  below the low edge); best-k speedup 1.041 < 1.05 held;
  code/JSON − prose = 1.997 − 1.159 = 0.838 ≥ 0.10 held
  emphatically. Teacher-forced structured text copies far
  better than prose; pooled expanded is not a representative
  workload mix.
- **H6 held.** Pooled_gen m2 tok/round rises k1 1.130 → k7
  1.220 while speedup peaks at k1 (0.979) and falls 0.424 by k7
  (≥ 0.08 predicted). Break-even c_max m2 k4 = 2.04 ∈ [1.8, 2.6]
  vs s425 c(5) = 4.221 — verify needs ~52% cut to break even
  pooled. No large-k sweet spot exists at this c(N) shape.

What changes: s426 closes the longest-match draft question —
acceptance table by workload measured, no engine change, and
the speculation NO-GO now rests on both sides (s425 c(N) too
steep, longest-match α too low at gen scale). Next speculation
work, if any, is a cheaper verify kernel or a real draft model
re-gated against the c_max numbers above, not a better
copy-from-context rule.

## Reproduce

```bash
python3 study.py    # ~4 s; needs local GGUF for expanded streams
python3 audit.py    # tokenizer vs s169 commit + brute-force drafts
```

Files: `study.py`, `results.txt`, `results.json`, `run.log`,
`audit.py`, `audit.txt`.
