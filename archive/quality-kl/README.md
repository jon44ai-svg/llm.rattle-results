# s430 — KL and top-20 quality harness vs ggml (Rank 27)

Gate (kanban s430): held-out KL + top-20 overlap vs ggml, raw
logs kept. CPU-llms lesson: judge against the original
distribution, not just argmax/QA.

## Method (planned, before any run)

- Model: `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`
  (sha256 `ac2d9771…524a`, re-verified in raw log).
- Ours: shipped `engine-v19-kvauto` source, `--kv f32`,
  `--score` teacher-forced path (token-by-token, full logits
  per position), anchor-patched copy in this dir only to also
  print raw unmasked top-K logits + logsumexp per position.
  No shipped-source edits.
- ggml: local prebuilt `~/workspace/llm-test-vm/llama-b13368/`
  (llama-perplexity has `--save-all-logits`/`--kl-divergence`;
  llama-server `/completion` `n_probs` is the fallback).
  Whichever surface yields per-position distributions aligned
  to exact token-id prefixes wins; if neither yields more
  than top-20, KL is parked with the exact blocker and only
  top-20 overlap is reported.
- Held-out text: `../bench-perplexity/corpus/alice.txt`
  (sha256 `c1d6f8d0…f55e`; used before only as an aggregate
  ppl gate, never tuned on per-token). Raw, no ChatML/BOS.
  Positions 16..47 inclusive (32 positions, skipping cold
  start); context = exact token-id prefix on both sides.
- Alignment gate before any number is quoted: ggml token ids
  for the text == engine `prompt_ids`, position by position.
- KL direction: KL(ggml || ours) in nats, per position, then
  mean/median/max. If only top-K (K<vocab) is available on
  either side, report truncated KL over the union of top-K
  sets + both tail masses + a tail correction estimate,
  labelled an estimate with its bound, never as exact KL.
- Machine label [VM t1]: `taskset -c 3`, ggml `-t 1`, load
  recorded in raw logs. Quality numbers should be
  load-independent; load is recorded anyway per bench hygiene.

## Hypotheses

Written and committed before any engine/ggml run for s430.

1. Tokenization gate [VM t1]: ggml ids for alice.txt ==
   engine `prompt_ids` exactly (same GGUF tokenizer, raw
   text, no BOS). Any mismatch = harness bug, stop.
2. ggml distribution surface [VM t1]: at least top-1000
   logprobs per position are obtainable (server `n_probs`
   or perplexity `--save-all-logits` parseable + alignable).
   If only top-20 is obtainable, KL parks honestly.
3. Top-1 agreement [VM t1]: >= 30/32 positions. Same
   weights/quant on both sides; only accumulation order and
   activation-quant details differ, and top-1 gaps are
   usually >> 0.1 logit (s166 gaps 2.5-5.8).
4. Top-20 overlap [VM t1]: mean >= 19/20, min >= 17/20.
   Rank churn should be confined to near-ties deep in the
   tail of the top-20.
5. KL(ggml || ours) [VM t1]: mean < 0.01 nats (pass line
   < 0.02), median < 0.005, max < 0.05. Why: identical
   Q4_K_M weights; expected logit deltas ~1e-2 scale
   (s166 expectation) give KL ~ 0.5*Var(delta) ~ 1e-4..1e-3,
   with headroom for activation-quant differences. A mean
   KL > 0.05 would mean a real numerics divergence (wrong
   scale/mask/rope), not accumulation noise — cf. KV-f16
   perturbation mean |dNLL| 0.23 (s204), which is a much
   larger perturbation than f32-vs-ggml should be.
6. Tail mass [VM t1]: if K=1000, tail mass < 0.005 on both
   sides at >= 30/32 positions, so truncated-KL error is
   < ~0.005 nats and cannot flip hypothesis 5.

## Results [VM t1] 2026-12-28

Exact full-vocab KL (not truncated): ggml llama-server
b13368 (commit `7b923e60a`) `/completion` accepts
`n_probs=151936` with exact token-id prefix prompts;
engine side is the anchor-patched kvauto `--score` dump
(`transform_kl.py`, 1 simplify note = same
`attn_head_prefill_simd_f16` as stock kvauto build).
32 positions (alice.txt pos 16..47), `--kv f32`, ggml
`-t 1`, both `taskset -c 3`; loadavg 2.57 at harness start,
3.70 at end (sibling contention; quality numbers are
load-independent, ggml A/A repeat identical). Raw logs:
`harness.log`, `raw_top1000.txt` (top-1000 logprobs both
sides per position), `engine_score_lines.txt`,
`server.log`, `run_meta.log`, `results.json` (per-position
rows). Full dumps not committed: engine_full.log 50.7 MB
sha256 `b5ea60ab…2003` kept locally (gitignored); ggml
full JSON ~14 MB/position, reproducible via `run.sh`
(~3.6 min under contention).

| metric [VM t1] | mean | median | min | max |
|---|---:|---:|---:|---:|
| KL(ggml\|\|ours) nats | **0.0498** | 0.0279 | 0.0016 | 0.3183 |
| KL(ours\|\|ggml) nats | 0.0506 | 0.0281 | 0.0014 | 0.2560 |
| top-20 overlap /20 | **17.78** | 18 | 15 | 19 |
| top-1 agreement | **28/32** | | | |
| tail mass >1000 (ggml / ours) | 0.0146 / 0.0159 | 0.0031 / 0.0045 | | 0.134 / 0.106 |
| target NLL (ggml / ours) | 3.931 / 3.850 | 2.451 / 2.874 | | |

Entropy ours − ggml = +0.117 nats mean (ours flatter).
Max |Δlogprob| within top-20 union: mean 1.18, max 3.29.
Worst positions: pos30 KL 0.318 (top1 ggml 700 vs ours 11),
pos32 KL 0.194 (ov20 15), pos18 KL 0.145, pos26 KL 0.129.
Mean target NLL is *lower* ours on these 32 (noisy, n=32;
not a quality claim) — the distribution differs from ggml
substantially without being obviously worse on target NLL.

Harness validity checks (sanity_check.log,
sanity_prefill.log): tokenization gate exact (319 ids both
sides); ggml A/A repeat identical; explicit
repeat/presence/frequency penalty = off identical to
default (no sampler-penalty contamination); engine
score-path logits == prefill-path top-5 at pos16 to 4
decimals (17.0017/16.2285/16.0778/14.6755/14.2184 both);
s166 capital prompt cross-check: ggml top-5 ids
12095,1112,7407,279,9625 vs ours 12095,7407,1112,279,304,
gaps from top1 differ by 0.03–0.16 logit — same 0.1-scale
divergence on an independent prompt, so this is engine
numerics, not harness misalignment. ggml logprob lse
≤0.0007 (renormalised in harness); ours printed vs
recomputed lse ≤0.0007 (print precision).

Interpretation: logit deltas are ~0.1 scale, an order of
magnitude above accumulation-order noise. Something in
the engine's numerics (activation quantization granularity,
repacked-kernel rounding, attention path — not isolated
here) moves the distribution measurably vs ggml. QA/top1
gates have been blind to this; KL is the gate that sees
it. Follow-up rows suggested: (a) KL vs ggml for
`--attn exact` and any exact-activation variant to isolate
the source; (b) adopt mean KL(ggml||ours) on this harness
as a regression gate for numerics-changing perf rows
(current baseline 0.0498 [VM t1], n=32 — widen positions/
texts before gating hard).

(Note: `results.json` `loadavg_start` was captured at end
of run, 3.70; harness.py fixed after the run to record
start+end. Numbers above are from harness.log/run_meta.log.)

## Hypotheses checked

| # | predicted | measured [VM t1] | verdict | what it changes |
|---|---|---|---|---|
| 1 | token ids exact | 319/319 equal | held | alignment trusted |
| 2 | ≥top-1000 ggml logprobs | full vocab 151936 via n_probs | held, exceeded | exact KL, no truncation |
| 3 | top-1 ≥30/32 | 28/32 | **failed** | top1 flips are real, not rare-tie noise |
| 4 | ov20 mean ≥19, min ≥17 | mean 17.78, min 15 | **failed** | rank churn well beyond near-ties |
| 5 | KL mean <0.01 (pass <0.02), median <0.005, max <0.05 | mean 0.0498, median 0.0279, max 0.318 | **failed** | belief dropped: engine ≠ ggml numerics at 1e-2 scale; ~0.1-logit deltas; isolate source (attn exact / activation quant) in follow-up rows |
| 6 | tail1000 <0.005 at ≥30/32 | mean 0.0146 ggml, max 0.134; median 0.0031 | **failed** | truncated-KL at K=1000 would have been biased; full-vocab route (hyp 2) was necessary |
