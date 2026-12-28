# qa-final-exact — Jon 5 questions, engine-v12 `--attn w` (2026-12-27 03:56–03:58 IST)

Exact-attn rerun of `../qa-final/` (same prompts/fit prompting, only
`--attn w` added: exact-order scalar dot + SIMD weighted-V, the
bit-identical path). Engine `../engine-v12/engine_v12` (sha256
`098a42275a598c56f2fc86fc44d5068533e01d1f681a60116f53008154956515`),
model `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf` (sha256
`ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`).
**[VM t1]** `taskset -c 3`, greedy (temp 0), prefill=repack chunk128.
Q1 empty-think (default), Q2/Q4 `--date 26-12-2026`, Q3/Q5
`--think --gen 512`; gen caps Q1 32 / Q2 64 / Q4 32.
Questions verbatim from `../qa-bench/qa_questions.json`. Nothing published.
Reproduce: `bash run_qa.sh` (see `commands.txt`, `run_meta.txt`).

**Score: scorer 3/5 pass, 1 partial, 1 fail; strict final-answer 3/5**
(same strict count as simd qa-final, different failure content — see
below). Scorer undercounts Q5: its patterns don't match the
`(1/√2) + (1/√2)i` form the model actually derived.

Speed caveat: VM loadavg ~0.6–1.4 during runs (sibling agents), so
tok/s are wall truth for these runs, **not** a clean bench, and the
exact-vs-simd tok/s deltas are not a controlled A/B (different load
windows). Exact attn is expected slower in decode than simd attn.

| Q | prompt tok | gen cap/actual | verdict (scorer / strict) | prefill tok/s | decode tok/s | wall s |
|---|---:|---:|---|---:|---:|---:|
| Q1 capital (empty-think) | 40 | 32/10 EOS | PASS / PASS | 14.87 | 16.78 | 6.075 |
| Q2 POTUS (`--date`) | 62 | 64/35 EOS | PASS / PASS | 20.09 | 14.35 | 8.720 |
| Q3 JS vs TS (`--think`) | 38 | 512/281 EOS | PARTIAL / INCOMPLETE | 13.40 | 13.69 | 26.367 |
| Q4 date (`--date`) | 62 | 32/11 EOS | PASS / PASS | 31.08 | 19.46 | 4.696 |
| Q5 sqrt(i) (`--think`) | 41 | 512/512 cap, no EOS | FAIL (pattern miss) / INCOMPLETE, correct root derived | 16.64 | 12.70 | 45.501 |

## Exact-vs-simd (`../qa-final/`, attn=simd) token divergence

Greedy gen-id sequences compared element-wise:

| Q | identical prefix | first divergence (exact vs simd) | exact gen | simd gen |
|---|---:|---|---:|---:|
| Q1 | all 10 | — (identical, gen_sha `1b5d1aac0789`) | 10 | 10 |
| Q2 | all 35 | — (identical, gen_sha `4893524ce351`) | 35 | 35 |
| Q3 | 33 | idx 33: 4586 vs 2943 | 281 | 363 |
| Q4 | all 11 | — (identical, gen_sha `50fa92152ae9`) | 11 | 11 |
| Q5 | 0 | idx 0: 58821 "иров" vs 2167 " really" | 512 | 512 |

So `--attn w` flips the think-mode trajectories (Q3 mid-reasoning,
Q5 from token 0) while the three empty-think/date answers are
token-identical to simd. Neither Q3 nor Q5 emits `<think>` 151667
or `</think>` in either mode; both start `иров\nOkay, …` here.

## Exact answers

Q1: `The capital of France is **Paris**.` (identical to simd)

Q2: `The President of the United States is currently **Donald Trump**.
As of the latest information available, he has been serving as the
President since 2017.` (identical to simd; name correct, "since 2017"
gloss wrong.)

Q3 (281 tok, EOS inside think, no `</think>`, no final answer; full
text in `q3_js_ts_think.txt` / `answers.json`): starts `иров\nOkay,
the user is asking…`, reasoning states TypeScript is a superset of
JavaScript adding type checking, interfaces, classes, modules, type
safety; never mentions compile/transpile (hence scorer PARTIAL, down
from simd PASS); also falsely says "JavaScript is from Google";
ends `…let me put it all together in a clear and concise way.`

Q4: `26-12-2026` (identical to simd)

Q5 (512 tok cap, no EOS, no `</think>`, truncated mid-verification
at `…if we take -(1/`; full text in `q5_sqrt_i_think.txt`): unlike
simd's wrong degenerate loop (`-1 + i` repeated), exact mode does a
correct derivation — z=a+bi, a²−b²=0, 2ab=1, a=b=±(1/√2) — and
states `the square root of i is either (1/√2) + (1/√2)i or
-(1/√2) + (1/√2)i`. First root correct (= (1+i)/√2 ≈ 0.707+0.707i);
second root sign-wrong (should be −(1/√2)−(1/√2)i). Scorer FAILs it
only because no pattern matches `(1/√2)+(1/√2)i`; strict verdict
still INCOMPLETE (no final answer emitted before cap).

## Files

`run_qa.sh`, `commands.txt`, `run_meta.txt`, raw engine logs
`q1_*.txt`…`q5_*.txt` (+ `.time.txt`, empty `.stderr.txt`),
`answers.json`, `current-facts.json`, `scorer-report.md`
(`../qa-bench/scorer.py`, exit 1 = 3/5 pass, 1 partial, 1 fail).
