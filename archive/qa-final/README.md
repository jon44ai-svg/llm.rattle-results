# qa-final — Jon 5 questions, engine-v12 (2026-12-27 03:53–03:55 IST)

Engine `../engine-v12/engine_v12` (sha256
`098a42275a598c56f2fc86fc44d5068533e01d1f681a60116f53008154956515`),
model `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf` (sha256
`ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`).
**[VM t1]** `taskset -c 3`, greedy (temp 0), engine defaults
(prefill=repack chunk128, attn=simd). Fit prompting: Q1 empty-think
(default), Q2/Q4 `--date 26-12-2026` (empty-think + date in system),
Q3/Q5 `--think --gen 512`. Gen caps Q1 32 / Q2 64 / Q4 32 (prior fit).
Questions verbatim from `../qa-bench/qa_questions.json`. Nothing published.
Reproduce: `bash run_qa.sh` (see `commands.txt`, `run_meta.txt`).

**Score: scorer 4/5 pass; strict final-answer 3/5** (Q3 never closes
think / emits a final answer; Q5 fails). This diverges from the
intdot-engine 5/5 (OVERNIGHT log 00:03 IST): v12 greedy think-mode
paths differ from token 0 (Q3 first gen id 58821 "иров", Q5 2167
" really" — neither emits `<think>` 151667).

Speed caveat: VM loadavg ~1.9–2.3 throughout (sibling agents), so
tok/s below are wall truth for these runs, **not** a clean bench —
v12 bench decode control was 27.2–27.7 tok/s [VM t1] in its window.

| Q | prompt tok | gen cap/actual | verdict | prefill tok/s | decode tok/s | wall s |
|---|---:|---:|---|---:|---:|---:|
| Q1 capital (empty-think) | 40 | 32/10 EOS | PASS | 20.31 | 15.86 | 5.314 |
| Q2 POTUS (`--date`) | 62 | 64/35 EOS | PASS | 28.58 | 20.80 | 7.439 |
| Q3 JS vs TS (`--think`) | 38 | 512/363 EOS | scorer PASS / strict INCOMPLETE | 16.37 | 15.21 | 29.666 |
| Q4 date (`--date`) | 62 | 32/11 EOS | PASS | 23.03 | 16.54 | 6.111 |
| Q5 sqrt(i) (`--think`) | 41 | 512/512 cap, no EOS | FAIL | 16.22 | 14.21 | 41.401 |

## Exact answers

Q1: `The capital of France is **Paris**.`

Q2: `The President of the United States is currently **Donald Trump**.
As of the latest information available, he has been serving as the
President since 2017.` (name correct; "since 2017" gloss wrong.)

Q3 (363 tok, EOS inside think, no `</think>`, no final answer; full
text in `q3_js_ts_think.txt` / `answers.json`): starts `иров\nOkay,
the user is asking…`, reasoning states TypeScript is a superset of
JavaScript adding type safety / compile-time validation, interfaces,
classes, modules; ends `…let me put it all together in a clear and
concise way.` Scorer passes it on raw text (superset + typing +
compile); "compiles/transpiles to JS" never stated.

Q4: `26-12-2026`

Q5 (512 tok cap, no EOS; full text in `q5_sqrt_i_think.txt`):
` really, i is the imaginary unit, … The square root of i is equal
to i^0.5. The square root of i is equal to -1 + i.` then
`The square root of i is equal to -1 + i.` repeated to the cap.
Wrong (correct: (1+i)/√2 ≈ 0.707+0.707i) and degenerate-looping.

## Files

`run_qa.sh`, `commands.txt`, `run_meta.txt`, raw engine logs
`q1_*.txt`…`q5_*.txt` (+ `.time.txt`, empty `.stderr.txt`),
`answers.json`, `current-facts.json`, `scorer-report.md`
(`../qa-bench/scorer.py`, exit 1 = 4/5 pass 1 fail).
