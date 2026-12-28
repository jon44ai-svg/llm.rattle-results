# QA variant runs (2026-12-26/27, Qwen3-0.6B Q4_K_M, greedy)

Engine: `../engine_real`, GGUF `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`.
Prompts in `prompts.json` (built by `prep.py`; encoder verified to reproduce
all 5 baseline `chatml_ids` exactly before constructing variants).
Decoded with `../decode.py`. No Colab, nothing published.

| variant | prompt tok | gen cap / actual | verdict | wall | engine total | prefill | decode |
|---|---|---|---|---|---|---|---|
| Q3 thinking (no think specials, ends `<\|im_start\|>assistant\n`) | 38 | 256 / 256, no EOS | **FAIL (incomplete)** | 376.41 s | 375.68 s | 21.19 s, 1.79 tok/s | 354.48 s, 0.72 tok/s |
| Q5 thinking | 41 | 256 / 256, no EOS | **FAIL (incomplete)** | 270.07 s | 268.91 s | 31.26 s, 1.31 tok/s | 237.64 s, 1.07 tok/s |
| Q4 date in system, empty-think | 62 | 32 / 11, EOS | **PASS** | 76.06 s | 73.40 s | 57.96 s, 1.07 tok/s | 15.31 s, 0.65 tok/s |
| Q2 date in system, empty-think | 62 | 64 / 40, EOS | **PASS** | 101.90 s | 101.18 s | 62.42 s, 0.99 tok/s | 38.75 s, 1.01 tok/s |

Timing caveat: heavy concurrent load on the VM during these runs (decode
0.65–1.07 tok/s vs ~1.36 tok/s baseline); timings are wall-clock truth for
these runs, not a clean engine benchmark. A first Q3 attempt was SIGTERM'd
at 514 s after 130 generated tokens (`run_q3_thinking_partial_killed.txt`);
the rerun's first 130 ids match that partial exactly (greedy determinism).
Note: `run_q4_date_system.txt`/`decode_q4_date_system.txt` on disk were
overwritten by a concurrent faster-engine rerun after this run finished
(same answer/ids, 7.03 s engine total); the Q4 numbers above are from this
run's captured output. `*_thinking512.txt` files are likewise not from here.

## (a) Q3 thinking — FAIL (incomplete; reasoning direction fixed)

No `</think>`, no final answer within 256 tokens; truncated mid-sentence.
Unlike the empty-think baseline (JS/TS reversed), the reasoning has it the
right way round: TypeScript is the superset adding static typing, JavaScript
is dynamic. "Compiles to JS" is never stated. Exact output:

> <think>
> Okay, the user is asking about the difference between JavaScript and TypeScript. Let me start by recalling what I know about both languages.
>
> First, JavaScript is a client-side scripting language used for web development. It's widely used because it's easy to learn and works on all modern browsers. TypeScript, on the other hand, is a superset of JavaScript that adds static typing. This makes it more robust and easier to maintain for larger projects.
>
> I should explain the key differences. The main points are that JavaScript is dynamic and doesn't require typing, while TypeScript requires it. TypeScript adds type checking, which helps catch errors early. Also, TypeScript supports features like interfaces, classes, and modules, which are useful for complex projects.
>
> Wait, I need to make sure I'm not mixing up any details. For example, JavaScript is used for web apps, and TypeScript is used for more complex applications. TypeScript also has features like type inference, which is a built-in part of JavaScript, but with TypeScript, it's more explicit.
>
> I should also mention that TypeScript is a superset, meaning you can use JavaScript with TypeScript, but you can't use TypeScript without JavaScript. That's an important distinction.
>
> Are there any other differences? Maybe the syntax differences. TypeScript has a more

## (a) Q5 thinking — FAIL (incomplete)

No `</think>`, no final answer within 256 tokens; truncated mid-formula
before reaching (1+i)/√2 ≈ 0.707+0.707i. Setup is correct after an initial
confused sentence it talks itself out of (x² = i, polar form e^(iπ/2)).
Exact output:

> <think>
> Okay, so I need to find the square root of the imaginary unit i. Let me start by recalling what i is. The imaginary unit i is defined as the square root of -1, right? So, i = √(-1). Now, the question is asking for the square root of i, not of -1.
>
> Wait, but if i is the square root of -1, then taking the square root of i would be the same as taking the square root of -1. But that seems like it's the same as the original question. Maybe there's a misunderstanding here. Let me think again.
>
> Let me write down the equation. Let me denote the square root of i as x. So, x² = i. Solving for x, we need to find all complex numbers x such that when squared, they give i. The solutions to this equation are the square roots of i.
>
> In complex numbers, the square roots of a complex number can be found using polar form. The complex number i can be represented in polar form as 1 * e^(iπ/2), since the magnitude is 1 and the angle is π/2. So, the square roots of i would be e^(iπ/

## (b) Q4 date in system — PASS

System: `You are Qwen, created by Alibaba Cloud. You are a helpful assistant. Today's date is 26-12-2026.`
Empty-think, gen 32. Exact output (11 tokens incl. EOS):

> 26-12-2026<|im_end|>

## (c) Q2 date in system — PASS

System: `You are Qwen, created by Alibaba Cloud. You are a helpful assistant. The current date is 26-12-2026.`
Empty-think, gen 64. Exact output (40 tokens incl. EOS):

> The President of the United States is currently **Donald Trump**. He served as the 45th President of the United States from 2017 to 2021.<|im_end|>

Current president correct (baseline said George W. Bush); the trailing
sentence only mentions the 45th/2017–2021 term, not the current one.

## Files

`prep.py`, `prompts.json`, `run_all.sh`, `run_<variant>.txt`,
`decode_<variant>.txt`, `time_<variant>.txt` for
q3_thinking / q5_thinking / q4_date_system / q2_date_system
(q4 run/decode overwritten concurrently, see caveat above).
