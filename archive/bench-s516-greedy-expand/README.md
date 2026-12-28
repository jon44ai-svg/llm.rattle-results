# bench-s516-greedy-expand — greedy ggml diff expanded 3 -> 16 prompts

s516 (Quill, branch `quill/s516`, wave25). Jon overnight go-ahead;
hypotheses before / checked after (CLAUDE rule 12). Disjoint dir; no
kanban/STATUS/shipped-engine edits, no download, no promotion.

s429 diffed shipped `engine-v19-kvauto` vs ggml b13368 greedy-128 on
only 3 raw prompts (prefixes default 128/30/15, KV-f32 26/8/128, all
splits at ggml top-2 gaps 0.043-0.198). That is thin evidence for
"numerics only, no misalignment" across prompt types. s516 expands
to 16 raw prompts (`prompts.txt`: p0-p2 = s429 anchors, p3-p15 new:
factual, code, arithmetic, translation, sequence, story), greedy 64,
temp 0, Qwen3-0.6B Q4_K_M (`ac2d9771...d524a`), `taskset -c 3`
[VM t1]. Arms: A = kvauto default `--kv f32`, A16 = kvauto
`--kv f16`, C = ggml b13368 local prebuilt default (f16 KV, FA
auto), C32 = ggml KV f32 + no FA. Plus A repeat of p0/p5
(determinism). Correctness diff only; wall times not quoted.

## Hypotheses

Written and committed before any s516 build/run [VM t1]:

- H1 anchors: A gen first-64 equals s429 `greedy_A_p{0,1,2}` first-64;
  A-vs-C prefixes on p0/p1/p2 = default 64/30/15, KV-f32 26/8/64
  (s429 128-prefixes truncated at 64). Why: deterministic rerun of
  the exact s429 arms.
- H2 tokenizer: prompt ids identical across all 4 arms on all 16
  prompts. Why: s429/s165 ids equal; same GGUF vocab.
- H3 first token: A first gen token agrees with each ggml config on
  >=14/16 prompts. Why: prefill logits near-identical (s164 top-1
  agreement 281/315 teacher-forced, first position least drifted).
- H4 near-tie splits: every A-vs-C first divergence (either config,
  32 comparisons) has ggml top-2 gap <= 0.35 (s165 gate; s429 max
  0.198). A split at a large gap would signal real misalignment,
  not numerics.
- H5 prefix depth: median common prefix A vs C and A vs C32 each
  >= 10 of 64; >=2/16 full-64 matches per ggml config (anchors
  already give 1 each). Why: s429 median prefix 30 (default) /
  26 (kvf32) at gen 128.
- H6 config-noise baseline: the two ggml configs diverge from each
  other on >=8/16 prompts within 64 tokens. Why: s429 they split
  on 3/3; if ggml-vs-ggml splits as often as ours-vs-ggml, split
  rate alone is not evidence against us.
- H7 KV f16: A16 identical to A on >=8/16 prompts but diverges on
  >=1 (f16 KV numerics, cf. s429 ppl 21.9530 vs 23.2243); A repeat
  p0/p5 byte-identical gen (determinism).
- H8 build/pins: fresh kvauto build unproved -O3 succeeds with
  exactly 1 known `simplify` note; model + ggml tarball sha256
  match s429 pins; no download.

## Hypotheses checked

Run 2026-12-28 ~04:52-05:24 IST [VM t1], `run.py`. First attempt
SIGTERM'd under parallel-wave load (loadavg up to 17.6) after p0-p3;
resumed in chunks reusing complete raw outputs (`cached-reuse`),
hypotheses unchanged. Correctness diff, no speed claim (per-run
walls 10-91s under contention, not quoted). Evidence:
`results.json`, `summary.txt`, raw `greedy_*.txt`.

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 | anchors prefixes 64/30/15, 26/8/64; A=s429 first-64 | exact, all 3 | held | s429 reproduced |
| H2 | prompt ids equal, 4 arms x 16 | equal everywhere | held | tokenizer aligned |
| H3 | first token agree >=14/16 per config | 16/16 both configs | held | prefill argmax aligned |
| H4 | every split gap <=0.35 | 22/25 splits <=0.35; 3 above: p9 C 0.849, p6 C32 1.167, p15 C 0.549/C32 0.514 | **failed** | see below |
| H5 | median prefix >=10, full >=2/16 per config | median 17.0 (C) / 16.5 (C32); full 3/16, 4/16 | held | depth as s429 |
| H6 | ggml configs diverge >=8/16 | 14/16 (only p13/p14 identical) | held | split rate = config noise |
| H7 | A16 identical >=8/16, diverges >=1; repeat identical | identical only 4/16 (p0/p7/p12/p13), diverges 12/16; repeat p0/p5 identical | **failed** (identical count) | f16 KV flips greedy early, median A16 prefix 8 |
| H8 | 1 simplify note, pins match, no download | 870,336 B, 1 note; pins exact | held | — |

H4 failures, cross-config witnesses: p9 "quick brown fox" — C
splits at pos3 gap 0.849, but C32 follows A to pos13 and C-vs-C32
splits at the same pos3: the large gap is ggml-config-specific, A
sits with one ggml config. p15 "Water boils" — both ggml configs
split from A-f32 at pos10 gap ~0.51-0.55, but A16 (`--kv f16`)
is byte-identical to ggml-default for all 64 tokens: A-f32 is the
outlier, KV-precision numerics, and our f16 path matches ggml's
f16-KV path exactly here (also p14: A16 = C-default full-64 while
A-f32 splits at pos8). p6 C32 pos26 gap 1.167 has no clean witness
(C already split from A at pos16, gap 0.182) — the one split that
stays unexplained by a witness, though C-vs-C32 also split at
pos16 on this prompt. Net: 16-prompt expansion keeps the s429
verdict (first-token 16/16, median prefix ~17, ggml-vs-ggml splits
14/16) but the <=0.35 near-tie gate does not hold universally:
3/25 splits exceed it, 2 of 3 with a cross-config witness agreeing
with us. H7: `--kv f16` is not a near-no-op for greedy — it flips
12/16 sequences, median prefix 8 — consistent with s429 ppl moving
23.2243 -> 21.9530. No promotion/kanban/STATUS change.
