# perf-kvf16-gate — s149 KV-f16 quality gate (s188, 2026-12-27)

**Question:** does f16 KV storage (`../engine-v18-kvf16`, s149)
degrade model quality enough to block promotion? s149 halved
KV bytes/token (229,376 -> 114,688) but flagged median
|dlogit| ~0.27 and owed a perplexity/QA gate. This is that gate.

**Method [VM t1]:** `transform.py` stacks the s83 `--score`
patch (`../engine-v18-ppl`) onto the committed
`engine-v18-kvf16/engine.rt` — the ten anchor substitutions are
extracted as literals from the s83 transform and applied with
count==1 assertions, so the stack cannot drift from either
parent. Candidate `engine_kvf16ppl` (engine.rt 6,535 lines,
sha256 `beaf0f34…1b78a`, binary 760,592 B, unproved `-O3`;
same single `simplify` note as s149, in the unexercised
group!=2 prefill fallback). Baseline is `engine-v18-ppl`
(v17 + `--score`, generation arithmetic = v17, zero simplify
notes), rebuilt fresh. Model Qwen3-0.6B-Q4_K_M.gguf sha256
`ac2d9771…524a` (re-verified). Sequential, `taskset -c 3`
[VM t1], sibling contention throughout — quality numbers are
deterministic and contention-independent; timings are not
quoted.

`gate.py` runs both binaries on (1) the s83 Gettysburg text
(`../bench-perplexity/text.txt`, sha256 `9e3902db…4520`, raw,
316 tokens, 315 scored) teacher-forced, and (2) 8 static QA
prompts, greedy `--gen 32 --debug`. Raw logs:
`ppl_v17.txt`, `ppl_kvf16.txt`, `qa.txt`; numbers in
`summary.txt`.

## Results [VM t1]

Baseline reproduced s83 exactly (ppl 23.2243, top1 129/315),
so the comparison is against the published number, not a
drifted rerun.

| | mean NLL | ppl | top1 |
|---|---:|---:|---:|
| v17 (f32 KV) | 3.145201 | 23.2243 | 129/315 |
| kvf16 | 3.088904 | **21.9530** | 127/315 |

Delta mean NLL **-0.0563**, ppl ratio **0.9453** (excl. first
10 tokens: 21.1155 -> 19.9834, same direction). **Do not read
this as f16 KV improving the model:** per-token dNLL median
-0.0001, mean |dNLL| 0.3834, sd 0.6084, max |dNLL| 3.5501,
28.9% of tokens move >0.5 NLL, signs split 164/151 — the
perturbation is large per token and roughly unbiased, and the
mean delta is only ~1.6 naive SE (0.0343; tokens are
autocorrelated, so true SE is larger) on 315 tokens of one
19th-century text. Teacher-forced top1 agreement 276/315
(87.6%); top1 accuracy 127 vs 129 is a wash.

QA: expected-substring pass **7/8 both** (the JS/TS prompt
fails the `superset` substring within 32 tokens on both;
both answers are sane openings). Five short answers
(Paris/Tokyo/Jupiter/Au/42) and sqrt(-1) are token-identical;
the two long-form answers diverge at gen idx 18 (Hamlet) and
14 (JS/TS) into different but coherent wording. Gen-id
agreement 121/150 overall, pre-divergence top1 119/121,
|dlogit| median 0.1797 max 1.0215 — consistent with s149's
~0.27 median on pp128.

## Verdict: FLAG — quality gate passes, promotion still gated

No quality degradation is measurable on this gate: ppl is
not worse (nominally better, within noise), QA pass count is
unchanged, short answers are identical. That removes s149's
quality blocker. It does **not** by itself justify flipping
the default: the sample is small (315 scored tokens, 8
prompts, one model/quant), greedy trajectories do diverge on
long generations (2/8 here, pp128 at idx 17 in s149), and
s149's non-quality gates remain — quiet-VM speed rerun
(short-ctx was 0.946 paired under contention), the single
`simplify` note, and `kv16_load` not preserving inf/NaN.

Recommendation: ship f16 KV behind a flag (default on for
long-context/memory-bound runs is defensible given the exact
114,688 B/token halving); promote to unconditional default
after the quiet rerun confirms short-ctx neutrality. A larger
ppl corpus (wikitext-scale, several thousand tokens) would
shrink the delta SE enough to detect a ~0.01-NLL regression
if one exists — this gate can only rule out gross damage,
which it does.

## Reproduce

```bash
bash ../engine-v18-ppl/build.sh   # baseline binary
bash build.sh                     # candidate binary
python3 gate.py                   # writes summary.txt et al.
```
