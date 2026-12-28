# s515 — ppl corpus expand (genre-disjoint second corpus)

Scope (disjoint): this dir only. Read-only over
`bench-perplexity/` (s83/s204 corpus + logs), shipped
`engine-v19-kvauto/engine.rt` (built to /tmp, not edited),
model `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`
(sha256 `ac2d9771…524a`, as s204). No downloads, no
promotion, no engine/board edits.

Why: the s204 corpus is 8 texts / 2,605 scored tokens, all
18th–19th-century English literary/oratory/legal prose.
A KV-precision or numerics regression that only bites
code, structured data, numbers, modern prose, or
non-English tokenization is invisible to it. `corpus2/`
adds 8 fixed texts in disjoint genres, all authored for
this row (no copied text, so no provenance question;
sha256 per text in `result.txt`): Python code, structured
data (JSON/CSV/markdown/TOML), technical prose, modern
dialogue, math/numbers, news-style prose, Hebrew, Chinese.
Each text scored separately, raw, teacher-forced,
`--score --kv f32|f16`, sequential `taskset -c 3`
[VM t1], shipped kvauto binary. Gettysburg anchor rerun
in both modes first. Old+new pooled stats reuse the
committed s204 `corpus_logs/` per-token lines (no rerun
of the other 7 old texts).

## Hypotheses

Registered before any scoring run (CLAUDE rule 12);
this file + corpus committed first.

- H1 (anchor identity): Gettysburg score+ppl lines
  byte-identical to s204 corpus_logs in both modes
  (f32 ppl 23.2243, f16 21.9530, 316 lines each) —
  same shipped engine/model/tokenizer as s327/s351.
- H2 (size): each corpus2 text scores 200–550 tokens,
  corpus2 total >= 2,400, so old+new >= 5,000 scored
  tokens (~2x s204). Why: English texts 1.3–1.7 KB at
  ~4 chars/token; Hebrew ~740 chars and Chinese ~350
  chars at fewer chars/token under Qwen BPE.
- H3 (modern genres score lower): corpus2 aggregate
  f32 ppl in 8–25, below the s204 aggregate 30.3212,
  and top1 >= 40% (s204: 967/2605 = 37.1%). Why:
  modern dialogue/news/technical/code/number patterns
  are far denser in pretraining than 19th-century
  oratory; authored text is also plainer than Moby-Dick.
- H4 (genre spread): max/min per-text f32 ppl ratio
  >= 2 across corpus2, with Hebrew the highest-ppl
  text (0.6B model, less Hebrew than English/Chinese
  in training; Qwen is Chinese-strong, so Chinese ppl
  lands below Hebrew). Structured data or math is the
  lowest (repetitive schema/arithmetic patterns).
- H5 (KV-f16 perturbation, no improvement claim):
  corpus2 delta mean NLL (f16-f32) within +/-0.02,
  sign unpredicted; per-token mean |dNLL| 0.15–0.35,
  teacher-forced top1 agreement 85–95%. Why: s204
  measured delta -0.0140, mean |dNLL| 0.2332,
  agreement 89.6% on the old corpus; rounding
  perturbation should be genre-independent in scale.
- H6 (pooled power): old+new pooled per-token dNLL
  naive SE < 0.006 (s204 alone: 0.0077), still
  understated under autocorrelation; pooled |delta|
  stays < 0.02, i.e. doubling the corpus across
  genres still shows no KV-f16 degradation beyond
  +/-0.02 NLL. A genre where f16 truly hurt by
  +0.05 NLL would show as that text's delta standing
  out from the other 15.
- H7 (well-formed): every run rc=0, all NLL finite,
  f32/f16 target ids identical per text (tokenization
  mode-independent), independent Python recompute of
  mean/ppl/top1 from score lines matches the engine
  ppl line for every run.

## Hypotheses checked

Run 2026-12-28 [VM t1] (quality only, no timing claim):
shipped `engine-v19-kvauto` rebuilt unproved to
`/tmp/s515/engine_v19kvauto` (sha256 `7c70bbd8…e9eef`,
one expected simplify note, `build.log`), model sha256
`ac2d9771…524a`. Deviation from the pre-run text: the 18
jobs ran as 4 parallel t1 processes (`taskset` cores
0–3) instead of sequential core 3 — scoring is
deterministic and H1 byte-identity confirms numerics
unchanged; no speed number is taken from this run.
First attempt was interrupted by a VM restart (`/tmp`
lost, 7/18 logs); all 18 jobs were rerun fresh for a
uniform log set (`logs/`, `result.txt`).

- H1 HELD: Gettysburg score+ppl lines byte-identical
  to s204 in both modes (316 lines; f32 ppl 23.2243,
  f16 21.9530). Same engine/model/tokenizer numerics.
- H2 MOSTLY HELD: corpus2 total 3,079 scored tokens
  (>= 2,400), pooled old+new 5,684 (>= 5,000, 2.18x
  s204). Per-text range missed at the top:
  structured-data scored 661 (predicted <= 550; JSON/
  CSV ids and numbers tokenize finer than prose);
  the other 7 landed 250–520.
- H3 HELD: corpus2 aggregate f32 ppl 11.5267
  (predicted 8–25, s204 30.3212), top1 1586/3079 =
  51.5% (predicted >= 40%). Modern/code/number genres
  are far easier for the 0.6B than 19th-century prose.
- H4 HELD with one miss: max/min per-text f32 ppl =
  127.74/3.16 = 40x (predicted >= 2); Hebrew highest
  (127.74), Chinese 19.40 as predicted. Lowest was
  code-python (3.16), not structured-data (3.75) or
  math (3.53) — the three repetitive genres cluster
  at 3.2–3.8, order among them was wrong.
- H5 PARTLY FAILED (perturbation smaller than
  predicted): corpus2 delta mean NLL +0.002554
  (within +/-0.02, held), top1 agreement 94.4%
  (85–95%, held), but per-token mean |dNLL| = 0.0970,
  below the predicted 0.15–0.35. Genre is NOT
  scale-independent: code/math/structured mean
  |dNLL| 0.045–0.055 with 97% top1 agreement, vs
  prose/Hebrew/Chinese 0.137–0.160 with 89–94%
  agreement (recomputed from `logs/`). Easy,
  peaked-logit tokens barely move under KV-f16
  rounding; s204's 0.2332 was all hard prose.
- H6 HELD: pooled naive SE 0.0039 (< 0.006; still
  understated under autocorrelation), pooled delta
  -0.005024 (|delta| < 0.02). No genre shows a +0.05
  f16 hurt: per-text deltas range -0.0068..+0.0223.
  Largest is Chinese +0.0223 (n=250, naive SE
  0.0135, ~1.6 SE before autocorrelation) — a watch
  item if a bigger Chinese text is ever added, not
  evidence of degradation. Doubling the corpus
  across genres still shows no KV-f16 degradation
  beyond +/-0.02 NLL; corpus2 alone is +0.0026,
  pooled -0.0050, i.e. sign flips by corpus, as
  expected for a rounding perturbation, not a bias.
- H7 HELD: all 18 runs rc=0, all NLL finite, f32/f16
  target ids identical per text, independent Python
  recompute of mean/ppl/top1 matched every engine
  ppl line (asserts in `run.py:parse`).

What it changes: the ppl gate now covers code,
structured data, numbers, modern prose, Hebrew and
Chinese at 5,684 pooled tokens; KV-f16 (and kvauto's
f16 leg) has no genre-localized quality hole at the
+/-0.02 NLL level on this corpus. Future corpus
additions should weight hard prose / non-English
(higher |dNLL|, more gate sensitivity per token) over
more code/structured text. No engine change, no
promotion implication.
