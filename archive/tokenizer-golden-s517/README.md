# tokenizer-golden-s517 — s517 golden expansion vs llama.cpp

2026-12-28 [VM]. Expands s435 `tokenizer-golden/` (578 rows, mode A
577/578, sole mismatch row 51 `<think>hidden</think>`). Disjoint
dir; no engine/tokenizer/kanban edits, no downloads, no promotion.
Ours = shipped `tokenizer/encode/reference.py` `ReferenceEncoder`
(never parses specials from text; the s456 `tokenizer-fix/`
candidate is NOT what is measured here). Reference = prebuilt
`llama-tokenize` b13368, model `Qwen3-0.6B-Q4_K_M.gguf`
(sha256 `ac2d9771…d524a`, asserted), exact bytes on stdin:
`--stdin --ids --no-bos --no-escape [--no-parse-special]`.

Corpus (`run_expand.py`, deterministic): **501 rows** — scripts 36
(Thai/Indic conjuncts/Georgian/Armenian/Ethiopic/Cherokee/
Mongolian/Myanmar/Khmer/Lao/Tibetan/Sinhala, halfwidth kana,
decomposed Hangul jamo, Arabic presentation forms, Persian ZWNJ,
bidi controls — none in s435), numbers 24 (Arabic-Indic/Devanagari/
Bengali/Thai digits, math digits, Roman, fractions, timestamps,
versions, IPs, base64-ish/hex in structured), format 37 (every
Unicode White_Space codepoint as `a<cp>b`, plus ZWSP/WJ/BOM/soft
hyphen/NEL/LS/PS), combining_emoji 24 (stacked marks, Indic vowel
signs, keycaps, subdivision-flag tag chars, VS15/VS16, ligatures),
structured 22 (markdown/LaTeX/regex/shell/UUID/JSON/HTML,
contraction case + curly apostrophe), specials 63 (all 6
user_defined + all 20 control literals alone — GGUF type-3/4 lists
asserted in-script — user_defined embedded/adjacent/nested/
partial/case variants, control embedded, unused `[PAD…]`
literals), fuzz517 295 kept of 300 generated (seed 517; script-
block, digit/punct, whitespace/format, special-fragment soup,
mixed words; deduped and s435 texts rejected). Overlap with the
s435 corpus is exactly 3 rows: the `<|endoftext|>`/`<|im_start|>`/
`<|im_end|>` literals repeated to complete the all-20 control set.

Mode A (`--no-parse-special`) on all 501 rows is the gate; mode B
(parse-special) on the 63 specials rows only, diagnostic. Gate
semantics: exit 0 iff mismatches are EXACTLY the predicted
added-token set below — a new divergence anywhere else exits 1.

## Hypotheses

Written before any s517 tokenization run [VM] (corpus counts above
are enumeration only, `--counts`, no reference invoked):

- **H1 (gate, mode A): exact 477/501; mismatch set == exactly the
  24 rows containing a user_defined literal** (ids 143–163, 174,
  and fuzz517 rows 273, 472 where fragment soup spells one).
  Why: s435 established BPE/pretokenizer id-for-id on 577 rows and
  s456 pinned the sole divergence class — llama.cpp parses
  user_defined (type 4) literals even under `--no-parse-special`,
  shipped `encode()` parses none. Risk to H1 is the new surface:
  Indic/Thai combining categories (Mn/Mc, not `\p{L}`), format
  chars (Cf), White_Space edges, math digits — if H1 fails, expect
  failures concentrated there (pretokenizer class table), not on
  structured/ASCII.
- **H2 (specials, mode A): all 20 control literals and the 4
  unused `[PAD…]` literals encode as ordinary bytes on BOTH
  sides** (exact, no type-3/5 id in reference ids). Why:
  `--no-parse-special` suppresses control parsing (s435 rows
  48–50); unused tokens are not added tokens in llama.cpp, so
  `[PAD151669]` should be plain text — this is the least certain
  prediction here.
- **H3 (mode B, specials subset): exact 17/63; mismatch set ==
  exactly the 46 rows containing a control or user_defined
  literal.** The 17 exact = partial/case-variant literals
  (`<Think>`, `<thin>`, `<|im_end`, …) + PAD literals. Why: mode B
  parses added tokens (control + user_defined, s435 H2) but
  matching is literal/case-sensitive, and PAD is not added.
- **H4 (our side): roundtrip `decode_bytes(encode(t)) == t`
  exact on 501/501, and our ids contain no type-3/4/5 id on any
  row** (incl. literal-special rows). Why: s207 fuzz 7,199/7,199
  with the same encoder; new scripts are still ordinary text to it.
- **H5 (corpus): overlap with s435 == exactly the 3 named control
  literals, 0 internal duplicates, corpus sha256 stable across
  runs.** Why: dedupe + fuzz rejection in `corpus()`; curated
  categories were written against s435's list.

## Results [VM]

Run: `python3 run_expand.py` (3m28s wall under overnight load;
501 mode-A + 63 mode-B llama-tokenize invocations, 8-way parallel),
exit 0, GATE PASS. Corpus sha256 `35d8e576…f0a904`
(`results.json`); `golden.jsonl` = per-row text_hex + our_ids +
refA_ids (501 rows, 10,695 our ids / 10,635 ref ids — the 60-id
difference is exactly the user_defined literals collapsing to
single special ids).

- **Mode A: 477/501 exact; mismatches exactly the 24 predicted
  user_defined-literal rows** (143–163, 174, fuzz 273, 472), 0
  unexpected, 0 missing. By category: scripts 36/36, numbers
  24/24, format 37/37, combining_emoji 24/24, structured 22/22,
  specials 41/63, fuzz517 293/295. E.g. `<tool_call>` ours
  `[27, 14172, 13429, 29]` vs ref `[151657]`; fuzz 472 `>|<think>`
  ours `[69844, 27, 26865, 29]` vs ref `[69844, 151667]` — the
  fragment soup really did spell the literal, and nothing else in
  295 fuzz rows diverged.
- **All 20 control literals + 4 `[PAD…]` literals exact in mode
  A** (ordinary bytes both sides; `[PAD151669]` ->
  `[42347, 1808, 16, 20, 16, 21, 21, 24, 60]` both). Unused
  tokens are not parsed as added tokens by llama.cpp in either
  mode (PAD rows also exact in mode B).
- **Mode B specials: 17/63 exact, mismatches exactly the 46
  predicted** control/user_defined-literal rows; partials,
  case variants and PAD exact.
- Our roundtrip 501/501 exact; no type-3/4/5 id in our output.
- Combined with s435: **1,076 unique texts golden-checked vs
  llama.cpp mode A, 1,051 exact, and every one of the 25
  mismatches is a user_defined-literal row** — no pretokenizer,
  script, whitespace, digit-system or emoji divergence found.
  This widens the s456 fix's target: with `tokenizer-fix/`
  semantics the combined corpus should go 1,076/1,076 mode A
  (its 20-edge check already covers the literal shapes used
  here, but it has not been run against this corpus — follow-up
  for whoever promotes it, not done in this disjoint dir).

## Hypotheses checked

| H | Predicted | Measured [VM] | Verdict |
|---|---|---|---|
| H1 gate | mode A 477/501, mismatches == 24 user_defined rows | 477/501, set identical, 0 unexpected/missing | held |
| H2 specials A | 20 control + 4 PAD ordinary both sides | all 24 exact, no type-3/5 ref id | held (PAD uncertainty resolved: not added) |
| H3 mode B | 17/63 exact, mismatches == 46 predicted | 17/63, set identical | held |
| H4 ours | roundtrip 501/501, no special ids | 501/501, 0 special ids | held |
| H5 corpus | overlap == 3 named, 0 dupes, sha stable | overlap ids 175–177, 0 dupes, sha `35d8e576…` | held |

Net: golden coverage nearly doubles (578 -> 1,076 unique texts)
with the divergence class unchanged and now sharply bounded:
shipped `encode()` == llama.cpp mode A id-for-id on everything
except literal user_defined tokens, across Thai/Indic/Georgian/
etc. scripts, all White_Space codepoints, format/bidi controls,
five digit systems, tag-char flags and 295 new fuzz rows. No
engine/tokenizer/kanban edit; promotion of the s456 fix remains
Jon's call.
