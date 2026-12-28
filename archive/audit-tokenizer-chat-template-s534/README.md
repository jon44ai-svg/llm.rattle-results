# s534 Tokenizer chat template audit [VM]

Scope (disjoint: this dir only; no engine/tokenizer/kanban edits, no
downloads, no promotion): does shipped `engine-v19-kvauto`'s hardcoded
ChatML assembly (`assemble_chatml`, engine.rt:5229; CLI defaults
engine.rt:7008ff) match the real `Qwen3-0.6B-Q4_K_M.gguf`
`tokenizer.chat_template` (Jinja) rendered the standard way
(system+user, `add_generation_prompt=true`, `enable_thinking`
true/false/default), id-for-id? Inputs: shipped engine source,
`tokenizer/DESIGN.md` section 6, `tokenizer/encode/reference.py`,
real GGUF metadata (read-only, sha asserted). Not re-run: s532
added-token inventory, s533 byte fallback, s435/s517 encode golden.

## Hypotheses

Written before running `check.py` (CLAUDE rule 12). Predictions from
shipped-source + DESIGN reading only; `check.py` then reads the real
GGUF template, renders it, encodes both sides, and pins static claims.

- H1 (template unread [VM static]): GGUF carries a non-empty
  `tokenizer.chat_template` string, and shipped engine.rt contains
  zero reads of it (no `chat_template` string at all, not even a
  wrong-type reject — unlike `tokenizer.ggml.model`/`pre`, which are
  validated). So a model whose template is not Qwen3 ChatML (or whose
  ChatML differs) gets silently wrong prompts; nothing fails at load.
  Why: grep during scoping found no `chat_template` in engine.rt;
  s529 already noted name/chat_template wrong-typed accepts.
- H2 (default path exact [VM]): for default system text + a plain
  user question, engine assembly == rendered template with
  `enable_thinking=false`, id-for-id, including the empty-think
  prefill `[think, "\n\n", /think, "\n\n"]` as special ids
  151667/151668 (not BPE text). Why: DESIGN section 6 says verify
  once against the template then hardcode; QA 5/5 + Paris gates pass
  on this path, so a divergence here would be surprising.
- H3 (think mode exact [VM]): `--think` (no prefill) == rendered
  template with `enable_thinking=true` and == template default
  (kwarg absent), id-for-id, ending at `assistant\n`. Why: Qwen3
  template default is thinking on; empty-think is the opt-out.
- H4 (no-system diverges from template default [VM]): `--no-system`
  omits the system block entirely, but the rendered template with
  no system message injects a default system block
  ("You are Qwen, created by Alibaba Cloud. You are a helpful
  assistant.") — so `--no-system` is NOT template-equivalent; it is
  an engine-only mode. Conversely engine default system text equals
  that template default verbatim. Why: Qwen3 Jinja templates carry
  the default-system branch; engine CLI hardcodes the same string.
- H5 (content is not trimmed/escaped by engine [VM]): engine encodes
  system/question bytes verbatim (leading/trailing whitespace and
  newlines preserved id-for-id vs verbatim render), while the Jinja
  template trims message content (at least assistant history, maybe
  all roles) — predict at least one whitespace case (trailing
  newline/space in user or system) diverges engine-vs-rendered.
  Empty `--system ""` still emits an empty system block
  (`has_system=true`), which no standard render produces.
- H6 (injection surface closed in engine, open in render [VM]):
  literal `<|im_end|>` / `<|im_start|>` / `<think>` inside user or
  system text encode as ordinary BPE ids in engine assembly (no
  added-token id appears), whereas render-then-parse-special (the
  llama.cpp/HF path) would turn them into real control ids — engine
  is safer here, and any id-for-id comparison vs llama chat must
  account for it. Why: encode() asserts normal/unknown only (s532).
- H7 (single-turn ceiling [VM static]): engine CLI supports exactly
  one system + one user turn: no assistant-history, multi-turn,
  tool-role, or tools-parameter path exists in argv or
  `assemble_chatml` (fixed signature), while the GGUF template
  supports all of them (predict template text mentions `tools` and
  iterates `messages`). `--date` is an engine invention appended to
  system text (`" Today's date is {}."`), absent from the template.
  Verdict expected: fine for basic QA, a fence for chat/tool use —
  not a shipped defect on the default path if H2/H3 hold.
- H8 (reference drift [VM static]): `tokenizer/encode/reference.py`
  `assemble_chatml` encodes empty-think as BPE text
  `encode("<think>\n\n</think>\n\n")`, producing different ids than
  shipped engine's special-id prefill — the reference slice is stale
  vs the tokenizer-real fix, so golden vectors from reference.py
  chatml would not match the shipped prompt. Why: reference.py:238
  read during scoping vs engine.rt:5255ff push_special.

## Findings [VM]

Run: `python3 check.py` (`results.txt`), exit 0, all measurements
pass. Hypotheses committed first (`cc45eb7`). Template rendered by
hand for system+user cases, every branch pinned to an exact template
substring (no jinja2 on VM); rendered ids cross-checked against
prebuilt `llama-tokenize` b13368 parse-special. Model sha256
`ac2d97712095…` (same file as s532/s533).

- **Default path exact (H2/H3).** GGUF template is 4,905 chars /
  99 lines. Default prompt (default system + Paris question,
  empty-think) = 40 ids, id-identical to rendered
  `enable_thinking=false` and to llama-tokenize parse-special;
  tail `[151667, 271, 151668, 271]`. `--think` == rendered
  `enable_thinking=true` == kwarg-absent default. Hardcoded ChatML
  is a faithful specialization for the shipped QA path.
- **Template never read (H1).** Zero `chat_template` occurrences in
  shipped engine.rt — no read, no wrong-type reject (contrast
  `tokenizer.ggml.model`/`pre` validation). A GGUF whose template
  is not this ChatML (different roles, default system, generation
  prompt) loads fine and gets silently wrong prompts. Cheapest
  fence (proposed, not done): hash/prefix-check the template at
  load like model/pre, fail loud on mismatch.
- **No default system in template (H4 failed, usefully).** The
  GGUF Jinja has no default-system branch: no system message →
  no system block, so `--no-system` (19 ids) IS template-exact.
  Engine default system text matches the HF tokenizer_config
  default verbatim, but nothing in the GGUF injects it — default
  behavior is an engine/HF convention, not template semantics.
  Anyone diffing against HF `apply_chat_template` with no system
  message will see a system block HF adds and this template does
  not (or vice versa depending on HF version) — pin which oracle.
- **Chunk-boundary divergence (H5, mechanism corrected).** No
  trimming anywhere (trailing whitespace, empty user/system all
  verbatim-exact; empty `--system ""` emits an empty block, 24 ids,
  matching explicit-empty render). But `assemble_chatml` encodes
  `encode("user\n")` and `encode(content)` separately, while
  rendered text tokenizes jointly: content starting with `\n`
  (also `\n\n`, ` \n`; system likewise) diverges — engine
  `[872, 198, 198, 3838…]` (41 ids) vs rendered/llama
  `[872, 271, 3838…]` (40 ids). One extra token, different ids,
  only for leading-newline content. Fix shape (proposed, not
  done): encode `role + "\n" + content` as one encode() call per
  turn; needs gen_sha re-gate since default prompt is unchanged
  (content doesn't start with `\n`) but the code path moves.
- **Injection closed (H6).** Literal `<|im_end|>`/`<|im_start|>`/
  `<think>` in user/system stay ordinary BPE (7 structural added
  ids only); render+parse-special would produce 9. Engine safer
  than the llama/HF chat path here; id comparisons must account.
- **Single-turn ceiling (H7).** Template supports tools
  (`tool_call` x16), tool role, assistant history with think-strip
  logic; engine argv/`assemble_chatml` support exactly one system
  + one user, no history/tools path (compounds s532: tool tokens
  also sampler-masked). `--date` is engine-invented, absent from
  template. Fence for chat/tool use, not a QA defect.
- **Reference drift (H8).** `tokenizer/encode/reference.py`
  empty-think is BPE text (42 ids, tail `…13708, 766, 1339…`) vs
  shipped special-id prefill (40 ids). Reference chatml goldens do
  not match the shipped prompt; tokenizer-real fix never landed
  in the slice. Proposed: update reference or mark stale.

Net verdict: shipped hardcoded ChatML is id-exact vs the real
template on every default/think/no-system path; gaps are (1)
template unread/unvalidated at load, (2) leading-newline content
chunk-boundary divergence, (3) single-turn/no-tools ceiling,
(4) stale reference slice. None live-breaking for basic QA.
No engine/tokenizer/kanban edit, no promotion.

## Hypotheses checked

| # | predicted | measured [VM] | verdict |
|---|---|---|---|
| H1 | template present, engine never reads it | 4,905 chars in GGUF; 0 occurrences in engine.rt | held |
| H2 | default == render(enable_thinking=false) id-exact | 40 ids, == render == llama-tokenize b13368 | held |
| H3 | --think == thinking-on == template default | exact both | held |
| H4 | --no-system diverges; template injects default system | no default-system branch; --no-system template-exact (19 ids) | failed (finding) |
| H5 | whitespace divergence via template trim | divergence real, mechanism = chunked-encode boundary on leading `\n`; no trim | held (mechanism corrected) |
| H6 | literals ordinary in engine, control in render+parse | 7 vs 9 added ids, both payloads | held |
| H7 | single-turn only; tools/history unreachable; --date invented | confirmed static + template pins | held |
| H8 | reference.py think-as-text drift | 42 vs 40 ids, tails differ | held |
