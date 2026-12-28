# s532 tokenizer added-token audit

2026-12-28 [VM static + real GGUF metadata]. Disjoint dir; no
engine/tokenizer/kanban edits, no downloads, no promotion.
Scope: added tokens = GGUF `token_type` 3 (control) + 4
(user_defined) in shipped `engine-v19-kvauto`, across resolve /
encode / decode / sampler-mask / stop / BOS-EOS metadata, plus
the parked s456 `tokenizer-fix/` candidate's added-token guards.
Explicitly NOT re-run: s435/s517 encode golden vs llama.cpp
(mode A divergence = user_defined literals, candidate parked),
s533 byte-fallback (type 6).

## Hypotheses

Written before running `audit.py` (CLAUDE rule 12). Predictions
from s435/s456/s517 docs + shipped-source reading only; the
script measures the real `Qwen3-0.6B-Q4_K_M.gguf` metadata and
pins the static claims with line-anchored greps.

- H1 (inventory): exactly 20 control + 6 user_defined + 267
  unused ids, all added ids >= 151643, no duplicate added
  symbol, no empty added symbol, no added symbol colliding
  with a normal/unknown symbol, no added symbol a prefix of
  another added symbol (so leftmost-longest vs first-match
  cannot diverge on this vocab). Why: s517 asserted 20+6
  lists in-script; unused = 151936 padded rows - 151669
  tokenizer vocab. Prefix/duplicate/collision are the
  unmeasured parts.
- H2 (resolve): `find_special` is first-match with NO duplicate
  check, so a duplicated `<|im_end|>` added symbol would
  silently resolve to the lower id and the twin would be
  sampler-masked (not a stop) — latent, not live on this
  vocab if H1 holds. The 5 resolved specials
  (im_start/im_end/think/think_end/endoftext) are distinct ids
  and think pair is type 4, others type 3.
- H3 (metadata vs hardcoded stops): GGUF eos_token_id ==
  endoftext (151643), NOT im_end; bos == endoftext too and
  add_bos=false, so the engine's hardcoded stop pair
  {im_end, endoftext} is a superset of metadata EOS and BOS
  insertion is dead on this model. pad/unk ids, if present,
  are never read by the engine (grep: no pad_token/unk_token
  in engine.rt) — a model whose EOS is a third added token
  would not stop on it.
- H4 (decode visibility): ALL type 3/4/5 decode to empty, so
  generated `<think>`/`</think>` (generatable, H5) are
  invisible in `text_begin..text_end` — thinking-mode output
  loses its markers in the printed text (ids still in `gen`
  lines). Tool tokens likewise. No literal-print path exists.
- H5 (sampler mask): generatable added ids == exactly
  {im_end, endoftext, think, /think}; the other 22 added ids
  (im_start, vision/tool/etc.) + all unused + padded rows
  >= tokenizer vocab are masked, so the model can never emit
  `<tool_call>` even if logits rank it first — tool use is
  structurally off, by design or not.
- H6 (prompt-id injection surface): `--ids` prompt path checks
  ids only against embedding rows (151936), not tokenizer
  vocab (151669) or kind, so unused/padded/added ids are
  accepted as prompt tokens; encode/chatml paths cannot
  produce them (asserted normal/unknown + push_special kind
  check). Benign for a local CLI, a real gap if ids ever come
  from untrusted input.
- H7 (candidate guards): s456 `tokenizer-fix/` rejects
  duplicate user_defined literals and skips empty ones at
  build (so its parse cannot hang on empty / diverge on
  duplicate), but shipped `find_special` has neither guard
  for control duplicates (H2) — promoting the candidate does
  not close H2.

## Results [VM]

`python3 audit.py` (results.txt, exit 0; model sha256
`ac2d97712095…`, same file as s435/s517). Inventory: vocab =
embedding rows = 151,936; kinds normal 151,643 / control 20 /
user_defined 6 / unused 267 — the 267 `[PAD151669]..[PAD151935]`
are **in-vocab** type-5 ids (contiguous), not rows beyond the
tokenizer vocab as H1 assumed. Added ids are exactly
151643..151668 contiguous (endoftext, im_start, im_end,
object/box/quad/vision/image/video, tool_call pair, fim/repo/
file_sep, tool_response pair, think pair): no duplicate, empty,
normal-colliding, or prefix-of-another added symbol, so
first-match vs leftmost-longest cannot diverge on this vocab.

Findings (gaps, none live-breaking on this model):
1. **H3 failed, usefully:** GGUF `eos_token_id=151645` =
   `<|im_end|>`, not endoftext; `bos/pad/unk_token_id` keys are
   **absent** (not endoftext-valued), `add_bos_token=false`.
   Engine reads eos/bos into cfg but stops are the hardcoded
   pair {im_end, endoftext} — a superset of metadata EOS here,
   BOS insertion doubly dead. Latent: a Qwen variant whose EOS
   is a third added token, or with add_bos=true + a bos id of
   normal kind, is unhandled/unvalidated (bos kind never
   checked; only `bos < vocab`).
2. **Decode invisibility (H4):** all 26 added + 267 unused ids
   decode empty; generated `<think>`/`</think>` are generatable
   yet invisible in printed text (visible only in `gen` id
   lines). Thinking-mode transcripts from stdout lose markers;
   no literal-print/skip-special flag exists.
3. **Tool tokens structurally masked (H5):** generatable added
   = {151643, 151645, 151667, 151668} only; `<tool_call>`
   151657 etc. (22 added) can never be sampled regardless of
   logits. Correct for text QA; tool use needs a mask change,
   not just a prompt.
4. **`--ids` surface (H6):** prompt ids checked only
   `< 151936`; any added/unused PAD id is accepted as a prompt
   token. Encode/chatml paths cannot produce them (assert +
   push_special kind check). Local-CLI benign; fence before
   ids ever come from untrusted input.
5. **Duplicate-added latent (H2/H7):** shipped `find_special`
   first-match, no duplicate check (twin stop would be masked,
   never stop). s456 candidate guards duplicate/empty
   user_defined for its parse, but promoting it does not add
   a control-duplicate guard. Cheapest close: duplicate check
   in `find_special` (fail on second match) — proposed, not
   done (disjoint audit; promotion is Jon's call).

Encode-side added-token semantics unchanged from s435/s517:
shipped parses none, llama.cpp mode A parses user_defined;
s456 candidate parked. Not re-measured here.

## Hypotheses checked

| H | Predicted | Measured [VM] | Verdict |
|---|---|---|---|
| H1 | 20/6/267, ids>=151643, no dup/empty/collision/prefix | exactly; added contiguous 151643..151668; PADs in-vocab (vocab==rows==151936, not beyond) | held, PAD placement corrected |
| H2 | first-match no dup check; 5 distinct, think type4 | as predicted (im_start 151644, im_end 151645, think 151667/8, endoftext 151643) | held (latent) |
| H3 | eos==endoftext, bos==endoftext, add_bos=false | eos==im_end 151645; bos/pad/unk keys absent; add_bos=false; stops hardcoded superset | **failed** — metadata is cleaner than assumed; latent third-EOS gap stands |
| H4 | all 3/4/5 decode empty, think invisible, no literal path | as predicted | held |
| H5 | generatable added == stops+think, tool masked | 4/26 generatable, tool_call 151657 masked | held |
| H6 | --ids checks embedding rows only | `<151936` only; PAD/added accepted; encode/chatml fenced | held |
| H7 | candidate dup/empty guards, shipped none | as predicted | held |

Net: added-token handling is sound on the real vocab; the
actionable items are policy/latent — find_special duplicate
guard, think-marker visibility in printed text, tool-token
mask if tool use is ever wanted, --ids kind fence. No engine
edit, no promotion; follow-ups for parent/Jon to row or drop.
