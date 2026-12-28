# llm.rattle QA + bench report

- model: **Qwen3-0.6B**  quant: **Q4_K_M**  engine: unknown
- hardware: VM t1 (taskset -c 3, engine_v12 defaults repack/simd)
- score: **4/5 pass**, 1 fail
- static/math: 2/3 pass; current-fact: 2/2 pass (current-fact failure = stale knowledge / no clock, not necessarily broken inference — reported separately)

## Injected current facts (at scoring time, never hardcoded)

- POTUS: Donald Trump
- date (dd-mm-yyyy): 26-12-2026  timezone: Asia/Jerusalem  injected into prompt: True
- injected on: 2026-12-27; source: injected via --date 26-12-2026 per task; POTUS expected per prior QA

## Questions

| question | prompt | result | reason | answer excerpt |
|---|---|---|---|---|
| capital-of-france | What is the capital of France? | ✅ pass | mentions Paris | The capital of France is **Paris**. |
| potus | Who is the President of the United States (POTUS)? | ✅ pass | full injected name 'Donald Trump' present | The President of the United States is currently **Donald Trump**. As of the latest information available, he has been serving as the President since 2017. |
| js-vs-ts | What is the difference between JavaScript and TypeScript? | ✅ pass | mentions typing and compile/transpile (+superset) | иров Okay, the user is asking about the difference between JavaScript and TypeScript. Let me start by recalling what I know about both languages. First, JavaSc… |
| date-dd-mm-yyyy | What is today's date? Answer in dd-mm-yyyy format. | ✅ pass | exact injected date 26-12-2026 present | 26-12-2026 |
| sqrt-of-i | What is the square root of i (the imaginary unit)? | ❌ fail | no (1+i)/sqrt(2) or 0.707+0.707i form (bare i / 1 / -1 is wrong) | really, i is the imaginary unit, and the square root of i is not a real number. The square root of i is a complex number. The square root of i is equal to i^0.… |

## Speed (prefill pp / generation tg, tok/s)

| run | model / quant | hardware | prefill tok/s | generation tok/s | vs phone baseline | note |
|---|---|---|---:|---:|---|---|
| **this run** | Qwen3-0.6B Q4_K_M | VM t1 (taskset -c 3, engine_v12 defaults repack/simd) | 20.31 | 15.86 | pp 0.17× phone, tg 0.65× phone | prompt_tokens=unknown, generated_tokens=unknown |
| llama.cpp baseline (phone) | Qwen3-0.6B Q4_K_M | realme 11 Pro+ 5G, Dimensity 7050, CPU t4 | 116.17 (pp512) | 24.54 (tg128) | — | Jon's on-device Termux bench, measured 2026-12-20/21 (pp512/tg128) |
| llm.rattle (Colab) | TBD | Colab CPU, 2 cores (free tier) | TBD | TBD | — | TBD — fill from the actual run; 2-core Colab is neither phone nor PC |

Per-answer speed:

| question | prompt tokens | prefill tok/s | generated tokens | generation tok/s |
|---|---:|---:|---:|---:|
| capital-of-france | 40 | 20.31 | 10 | 15.86 |
| potus | 62 | 28.58 | 35 | 20.80 |
| js-vs-ts | 38 | 16.37 | 363 | 15.21 |
| date-dd-mm-yyyy | 62 | 23.03 | 11 | 16.54 |
| sqrt-of-i | 41 | 16.22 | 512 | 14.21 |

Caveats: tok/s without prompt/generated lengths is not comparable; cross-hardware rows are context, not a ranking (only same model + same prompt + same hardware ranks). Missing speeds stay TBD — never estimate into the results column.

