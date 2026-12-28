# llm.rattle QA + bench report

- model: **Qwen3-0.6B**  quant: **Q4_K_M**  engine: unknown
- hardware: VM t1 (taskset -c 3, engine_v12 --attn w exact, prefill=repack chunk128)
- score: **3/5 pass**, 1 partial, 1 fail
- static/math: 1/3 pass; current-fact: 2/2 pass (current-fact failure = stale knowledge / no clock, not necessarily broken inference — reported separately)

## Injected current facts (at scoring time, never hardcoded)

- POTUS: Donald Trump
- date (dd-mm-yyyy): 26-12-2026  timezone: Asia/Jerusalem  injected into prompt: True
- injected on: 2026-12-27; source: injected via --date 26-12-2026 per task; POTUS expected per prior QA

## Questions

| question | prompt | result | reason | answer excerpt |
|---|---|---|---|---|
| capital-of-france | What is the capital of France? | ✅ pass | mentions Paris | The capital of France is **Paris**. |
| potus | Who is the President of the United States (POTUS)? | ✅ pass | full injected name 'Donald Trump' present | The President of the United States is currently **Donald Trump**. As of the latest information available, he has been serving as the President since 2017. |
| js-vs-ts | What is the difference between JavaScript and TypeScript? | 🟡 partial | mentions typing only (+superset) | иров Okay, the user is asking about the difference between JavaScript and TypeScript. Let me start by recalling what I know about both languages. First, JavaSc… |
| date-dd-mm-yyyy | What is today's date? Answer in dd-mm-yyyy format. | ✅ pass | exact injected date 26-12-2026 present | 26-12-2026 |
| sqrt-of-i | What is the square root of i (the imaginary unit)? | ❌ fail | no (1+i)/sqrt(2) or 0.707+0.707i form (bare i / 1 / -1 is wrong) | иров Okay, so I need to find the square root of the imaginary unit i. Let me start by recalling what i is. The imaginary unit i is defined as the square root o… |

## Speed (prefill pp / generation tg, tok/s)

| run | model / quant | hardware | prefill tok/s | generation tok/s | vs phone baseline | note |
|---|---|---|---:|---:|---|---|
| **this run** | Qwen3-0.6B Q4_K_M | VM t1 (taskset -c 3, engine_v12 --attn w exact, prefill=repack chunk128) | 16.64 | 14.35 | pp 0.14× phone, tg 0.58× phone | prompt_tokens=unknown, generated_tokens=unknown |
| llama.cpp baseline (phone) | Qwen3-0.6B Q4_K_M | realme 11 Pro+ 5G, Dimensity 7050, CPU t4 | 116.17 (pp512) | 24.54 (tg128) | — | Jon's on-device Termux bench, measured 2026-12-20/21 (pp512/tg128) |
| llm.rattle (Colab) | TBD | Colab CPU, 2 cores (free tier) | TBD | TBD | — | TBD — fill from the actual run; 2-core Colab is neither phone nor PC |

Per-answer speed:

| question | prompt tokens | prefill tok/s | generated tokens | generation tok/s |
|---|---:|---:|---:|---:|
| capital-of-france | 40 | 14.87 | 10 | 16.78 |
| potus | 62 | 20.09 | 35 | 14.35 |
| js-vs-ts | 38 | 13.40 | 281 | 13.69 |
| date-dd-mm-yyyy | 62 | 31.08 | 11 | 19.46 |
| sqrt-of-i | 41 | 16.64 | 512 | 12.70 |

Caveats: tok/s without prompt/generated lengths is not comparable; cross-hardware rows are context, not a ranking (only same model + same prompt + same hardware ranks). Missing speeds stay TBD — never estimate into the results column.

