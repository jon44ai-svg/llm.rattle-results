# qa-thinkfix — think-token mask fix + QA rerun (2026-12-27 ~04:37–04:41 IST)

Nothing published, repo untouched, no Colab. All runs greedy (temp 0,
engine defaults repack/simd) `taskset -c 3` **[VM t1]** on
`Qwen3-0.6B-Q4_K_M.gguf`, sibling load present (loadavg 0.59–2.71
across runs, per-run values in `commands.txt`) — speeds are
correctness-run numbers, not bench claims.

## TL;DR

- **Mask fix works.** `--think` gen[0] = 151667 `<think>` (regression
  gen8), `</think>` 151668 generated when reasoning ends. Empty-think
  and pp128 trajectories bit-identical to engine-v12.
- **Scorer (fixed `qa-bench/scorer.py`): 5/5 pass at gen 512 and
  5/5 at gen 1024** (exit 0 both; `scorer-report.md`,
  `scorer-report-1024.md`). Observed, not projected.
- **Fit/human: 5/5 at 512 and 1024.** Correct content present in all
  five at 512 already.
- **Strict complete final answers: 3/5 at gen 512** (Q3 final
  truncated mid-Summary, Q5 still inside think), **5/5 at gen 1024**
  (Q3 done at 532 tok, Q5 at 984 tok, both EOS-terminated; Q2 has a
  wrong trailing "since 2017" clause, main answer correct).
- **Ship verdict: ship the mask fix** (details §5).

## 1. The fix (mask only, 3 anchors)

`transform.py` copies `../engine-v12/engine.rt`
(sha256 `1229d7f8…425c3`, 5,880 lines) → `./engine.rt`
(sha256 `e134c4e8…8a8a8`, 5,887 lines), anchor-asserted, applying
exactly the fix specified in `../qa-fix/README.md` §3
(full diff: `engine-mask.diff`, 50 lines):

1. `generatable(kind, id, stop_a, stop_b, think_start, think_end)` —
   think pair generatable alongside stops 151645/151643.
2. `build_mask(..., think_start, think_end)` threads them through.
3. Call site passes `tok.think_start, tok.think_end`.

No other user-defined/control id unmasked (im_start 151644 etc. stay
masked). `build_mask` feeds both greedy paths (`mask_bias` →
`argmax_masked_simd`) and the top5/candidate paths (`mask[i]`
checks), so one change covers all sampling; only greedy was run here.
Build: `bash build.sh` (unproved, -O3, ~4 s) → `engine_thinkfix`
(sha256 `04ae5d35…4d9b9`).

Note: the engine decoder emits nothing for control/user-defined ids,
so `<think>`/`</think>`/EOS never appear in `text_begin..text_end`;
emission below is from gen ids. `answers.json` text is that exact
decoded text (comparable to qa-final), with think indices recorded
as extra fields.

## 2. Invariance / regression checks [VM t1]

| check | result |
|---|---|
| regression Q3 `--think --gen 8` | gen `151667,198,32313,11,279,1196,374,10161` — `<think>\nOkay, the user is asking`, intdot trajectory restored (`regression_q3_think_gen8.txt`) |
| Q1 empty-think gen32 | ids `785,6722,315,9625,374,3070,59604,334,13,151645`, gen_sha `1b5d1aac0789` — **identical to v12/qa-final**, text "The capital of France is **Paris**." |
| Q2 `--date` gen64, Q4 `--date` gen32 | gen ids + text **identical to qa-final** logs |
| pp128 gen128 (`--ids` ids_pp128.txt) | gen_sha **`6f9867799d6f` unchanged** (sha256 of comma-joined gen ids, first 12, bench.py definition); no think ids generated |
| Q3/Q5 gen512 ids vs gen1024 | exact prefixes (greedy determinism across cap) |

## 3. QA rerun — fit prompting, greedy [VM t1]

Prompts/flags replicate `~/workspace/llm.rattle/qa-final/commands.txt`:
Q1 empty-think gen32; Q2/Q4 `--date 26-12-2026` (date in system —
fit replication of qa-final, not today's 27-12) gen64/gen32;
Q3/Q5 `--think` gen512, plus gen1024 because both truncated at 512.
Scored with repo `qa-bench/scorer.py` (fixed sqrt(i) patterns) +
copied `current-facts.json` (POTUS Donald Trump, date 26-12-2026
injected). Raw logs: `q*.txt`, commands/loadavg/wall: `commands.txt`,
runner: `run_qa.py`, answers builder: `make_answers.py`.

| Q | prompt tok | gen tok | `<think>` / `</think>` idx | EOS | prefill tok/s | decode tok/s | scorer | strict final |
|---|---:|---:|---|---|---:|---:|---|---|
| Q1 capital (empty-think, gen32) | 40 | 10 | — / — (prefilled) | yes | 29.08 | 32.26 | pass | complete ✓ |
| Q2 POTUS (date, gen64) | 62 | 35 | — / — (prefilled) | yes | 33.35 | 18.54 | pass | complete ✓* |
| Q4 date (date, gen32) | 62 | 11 | — / — (prefilled) | yes | 31.65 | 20.69 | pass | complete ✓ |
| Q3 JS vs TS (think, gen512) | 38 | 512 (cap) | 0 / 268 | no | 21.28 | 19.33 | pass | truncated in Summary |
| Q5 sqrt(i) (think, gen512) | 41 | 512 (cap) | 0 / — | no | 23.58 | 18.65 | pass | none (in think) |
| Q3 JS vs TS (think, gen1024) | 38 | 532 | 0 / 268 | yes | 23.58 | 18.94 | pass | complete ✓ |
| Q5 sqrt(i) (think, gen1024) | 41 | 984 | 0 / 827 | yes | 24.03 | 11.97† | pass | complete ✓ |

\* Q2 trailing clause wrong (see below). † Q5-1024 ran into rising
sibling load (loadavg_after 2.71); decode number not comparable.
All speeds [VM t1] under load; Q1 decode 32.26 is a 9-step sample.

### Answers verbatim (final-answer portion; full text incl. think in logs/answers.json)

- **Q1:** "The capital of France is **Paris**."
- **Q2:** "The President of the United States is currently **Donald Trump**. As of the latest information available, he has been serving as the President since 2017." (name correct; "since 2017" wrong for the current term — model knowledge, not engine)
- **Q4:** "26-12-2026" (exact injected date, exact format)
- **Q3 final (after `</think>` @268; complete at gen1024, truncated at gen512 in Summary):** "The main difference between JavaScript and TypeScript is that **JavaScript** is a **client-side scripting language** used for web development, while **TypeScript** is a **superset of JavaScript** that adds **type checking** and **more advanced features**. Here's a breakdown: 1. **Type Checking** … at compile time … 2. **Syntax** … 3. **Use Case** … 4. **Compilation**: TypeScript is **compiled to JavaScript** … ### Summary: - **JavaScript** is flexible and widely used. - **TypeScript** adds type safety and advanced features, making it ideal for complex projects."
- **Q5:** at gen512 still in think, already derived "the square root of i is √2/2 + i√2/2" (polar form) before truncation mid-verification. Final (gen1024, after `</think>` @827): "The square root of the imaginary unit $ i $ is $ \frac{\sqrt{2}}{2} + i \frac{\sqrt{2}}{2} $. This is derived from the polar form of $ i $, where $ i = 1 \cdot e^{i\pi/2} $, and applying the square root formula … Thus, the square root is $ \frac{\sqrt{2}}{2} + i \frac{\sqrt{2}}{2} $."

## 4. Scores, kept separate

- **Scorer.py: 5/5 (gen512), 5/5 (gen1024).** Q3 passes on
  typing + compile mentions in think+final; Q5 passes on the
  √2/2+i√2/2 form derived inside think at 512. Scorer grades raw
  text incl. reasoning — that is its design, noted here so 5/5 is
  not read as "5 complete finals at 512".
- **Fit/human: 5/5 (512), 5/5 (1024).** Every question's correct
  content is present at 512; Q2's since-2017 clause is the only
  factual blemish.
- **Strict complete final answer: 3/5 (512) → 5/5 (1024).**
  At 512 Q3's final is cut mid-Summary and Q5 has no final yet.
  Budget implication: think-mode QA needs gen ≥ ~1024 for this
  model (Q5 think alone is 828 tok incl. tags).

Vs qa-final (v12 masked, same prompts): scorer 4/5+Q5 fail →
5/5; Q3/Q5 now start `<think>\nOkay, …` instead of `иров…` /
` really, …-1 + i` loop. Q1/Q2/Q4 byte-identical.

## 5. Ship verdict

**Ship it.** The patch is 3 anchors / mask-only, restores the
model's intended thinking-mode trajectory (gen[0]=151667, clean
`</think>` + final + EOS on both think questions at sufficient
gen), and provably does not perturb empty-think or pp128 greedy
trajectories (ids/gen_sha identical). Coordinator: apply the same
`generatable`/`build_mask` threading to the canonical engine source
(`engine-mask.diff` is the exact change vs engine-v12), keep the
gen8 first-token==151667 regression check, and use gen ≥1024 for
think-mode QA strict grading. Untested here: temp/top-k sampling
(shares the mask by construction), proved build, non-Qwen3
tokenizers where think ids may differ (ids come from
`find_special`, so this should generalize; a model without
`<think>` in vocab would need `find_special`'s fallback checked
before shipping blind).

## Files

`README.md` (this), `transform.py`, `build.sh`, `engine.rt`,
`engine_thinkfix`, `engine-mask.diff`, `run_qa.py`, `commands.txt`,
raw logs `regression_q3_think_gen8.txt`, `q1_*.txt`, `q2_*.txt`,
`q4_*.txt`, `pp128gen128.txt`, `q3_js_ts_think{512,1024}.txt`,
`q5_sqrt_i_think{512,1024}.txt` (+ empty `.stderr.txt` each),
`make_answers.py`, `answers.json` (gen512 set), `answers-1024.json`,
`current-facts.json` (copied from qa-final), `scorer-report.md`
(gen512), `scorer-report-1024.md`.
