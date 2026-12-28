# perf-speculative — s169 speculative decoding: acceptance bench + design (2026-12-27)

Machine/threads: **VM, single thread `taskset -c 3` [VM t1]**,
engine-v17 binary (`~/workspace/llm.rattle-build/engine_v17`, unproved),
real Qwen3-0.6B Q4_K_M. **Heavy sibling contention throughout**
(loadavg ~4–5; decode absolutes ~11 tok/s vs 28.45 bench-fair5), so
only ratios measured inside one run / one stream are claimed.
No second model downloaded; draft = prompt-lookup (n-gram
self-speculation) only. Design + math in `DESIGN.md`.

## Verdict: NO-GO for prompt-lookup at v17's pp/dec ratio; verify kernel is the blocker, not acceptance

1. **Existing prefill chunk as verify is ~15 decode steps** for any
   n=4..32 (`c = prefill_s × decode_tok_s` same run [VM t1]:
   orig-drop chunk32 n=8 c≈15.1, chunk64 n=32 c≈16.5; flat in n —
   32-lane padding dominates). Max yield is k+1 ≤ 9 tokens, so
   break-even is impossible at any acceptance (speedup 0.25–0.66×).
2. **Even an ideal tlane-rate verify** (c = 0.442·(k+1) steps, from
   bench-fair5 pp 64.39 / dec 28.45 [VM t1]) only breaks even on
   copy/structured text. Pooled generations: **0.96–0.99×** at k=4.
3. Prompt-lookup acceptance itself is real but modest outside
   copy-heavy text: pooled gen tok/round **1.20 (n2k4) / 1.13 (n3k4)**,
   copy-para 1.65, JSON 1.67–1.91, QA ~1.00–1.03.
4. Speculation becomes interesting only with (a) a true small-n
   batched verify kernel at c ≲ 1.5 steps for k=4 (compute-roofline
   optimistic; see DESIGN.md), **and** (b) either copy/structured
   workloads or a draft with α ≳ 0.55 at that c. A real draft model
   (α~0.7) would clear it; prompt-lookup pooled (α≈0.25–0.29) does not.

## Acceptance bench (exact for greedy)

`acceptance.py --run` generates 7 prompts × gen160 greedy with the
engine (raw logs in `raw/`), tokenizes 3 repo texts with the engine
itself (`--raw`, prompt_ids), then simulates draft+verify rounds
against the actual greedy stream — acceptance is exact, not sampled:
verify accepts a draft token iff it equals the argmax, and the cached
gen stream is the argmax stream. Repo streams are teacher-forced
(draft from earlier context vs actual next tokens; copy-heavy proxy).
count_words hit EOS at 19 tokens; copy_para gen 102.

tok/round (coverage, α per drafted token) — full grid in
`acceptance.txt` / `acceptance.json`:

| stream | n2k4 | n3k4 | n2k8 | n3k8 |
|---|---:|---:|---:|---:|
| POOLED gen (7 prompts, 921 tok) | 1.202 (.21, .25) | 1.126 (.11, .29) | 1.226 (.19, .15) | 1.136 (.10, .17) |
| POOLED repo (5397 tok) | 1.141 (.26, .14) | 1.085 (.09, .24) | 1.150 (.25, .08) | 1.090 (.09, .13) |
| copy_para | 1.645 (.27, .59) | 1.417 (.21, .50) | 1.700 (.25, .35) | 1.478 (.17, .34) |
| json_people | 1.667 (.33, .50) | 1.569 (.21, .69) | 1.905 (.24, .48) | 1.633 (.17, .46) |
| code_fib | 1.111 (.13, .21) | 1.053 (.06, .22) | 1.119 (.13, .12) | 1.053 (.06, .12) |
| qa_sky / essay / primes | 1.03 / 1.06 / 1.16 | 1.00 / 1.04 / 1.01 | — | — |

n=2 maximizes tok/round; n=3 has higher α and better speedup per
verify cost (fewer wasted verifies). k>4 adds little tok/round and
much verify cost — k=4 is the design point.

## Verify cost bench

`verify_cost.py`: `--ids` prefixes n=4..128, chunk 32|64,
orig-drop|repack, gen 2, 2 reps (`verify_cost.txt/.json`).
c in decode steps [VM t1, contended, same-run ratio]:

| config | n=4 | n=8 | n=16 | n=32 | n=64 | n=128 |
|---|---:|---:|---:|---:|---:|---:|
| orig-drop chunk32 | 17.1 | 15.1 | 14.6 | 15.8 | — | 40.3 |
| orig-drop chunk64 | 19.4 | 16.3 | 16.8 | 16.5 | 28.9 | 56.2 |
| repack chunk32 | 19.2 | 17.0 | 18.6 | 25.1 | — | 57.1 |

Flat ~15–17 steps for n ≤ 32 = one padded 32-lane chunk; marginal
cost beyond that ≈0.44–0.52 steps/token (the pp/dec ratio). A verify
pass must therefore be a new small-n kernel, not a chunk call.

## Implied speedup (`analysis.py` → `analysis.txt`)

speedup = tok/round / (coverage·c + (1−coverage)·1):

| stream (cfg) | existing chunk c=15 | ideal tlane c=0.442(k+1) | optimistic batched c=1.5 (k4) |
|---|---:|---:|---:|
| POOLED gen n3k4 | 0.44× | 0.99× | 1.07× |
| POOLED gen n2k4 | 0.31× | 0.96× | 1.09× |
| POOLED repo n3k4 | 0.48× | 0.98× | 1.04× |
| copy_para n2k4 | 0.34× | 1.24× | 1.45× |
| json_people n3k4 | 0.40× | 1.26× | 1.42× |
| qa_sky n3k4 | 0.66× | 0.96× | 0.98× |

## Reproduce

```bash
python3 acceptance.py --run   # ~18 min under contention; raw/ cached after
python3 acceptance.py         # re-simulate from raw/ (~20 s)
python3 verify_cost.py        # ~7 min under contention
python3 analysis.py
```

Files: `acceptance.py/.txt/.json`, `verify_cost.py/.txt/.json`,
`analysis.py/.txt`, `raw/` (10 engine logs), `DESIGN.md`.
