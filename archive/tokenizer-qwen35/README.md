# s107 — Qwen3.5 tokenizer / chat-template diff (synthetic/docs, no download)

Disjoint slice: this dir only. No kanban/STATUS/shipped-engine edits,
no Qwen3.5 download (gated, Jon explicit), no inference. Question:
what must change vs the shipped Qwen3 tokenizer path
(`tokenizer/encode/reference.py` qwen2-pattern scanner +
`assemble_chatml`, facts in `tokenizer/real/README.md`,
`tokenizer-golden/README.md`) before a qwen35 GGUF (s106 loader)
can be prompted correctly?

Sources read locally, nothing downloaded: llama.cpp checkout
`conversion/base.py` (pre-tokenizer hash table: Qwen3.5-9B-Instruct
and MiniCPM-V-4_6 -> `res = "qwen35"`, Qwen3-Embedding/Qwen1.5 ->
`"qwen2"`), `src/llama-vocab.cpp` (LLAMA_VOCAB_PRE_TYPE_QWEN35
regex + `tokenizer_pre == "qwen35"` dispatch, clean_spaces=false),
`src/unicode.cpp` (`unicode_split_qwen35` vs `unicode_split_qwen2`),
`models/templates/Qwen-Qwen3-0.6B.jinja` vs
`models/templates/Qwen3.5-4B.jinja`, `common/parsers/qwen3-coder.cpp`
(Qwen3.5 tool-call format), and the vocab-only files
`models/ggml-vocab-qwen2.gguf` / `ggml-vocab-qwen35.gguf` already in
that checkout (metadata compared in check.py; no weights, no vocab
copied into this repo). Caveat: template/vocab files are the
llama.cpp copies for Qwen3-0.6B / Qwen3.5-4B, not observed in a real
Qwen3.5 GGUF — every id/string below is re-asserted against the real
file header when download is authorised.

## Hypotheses

Written and committed before running check.py [VM t1].
Gate: `python3 -I tokenizer-qwen35/check.py` (synthetic strings +
local vocab-file metadata only).

- H1 (pre-tokenizer is a new pattern, diff = combining marks only):
  `tokenizer.ggml.pre` for Qwen3.5 is `"qwen35"`, not `"qwen2"`.
  Regex vs qwen2: letter run `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`
  (was `\p{L}+`) and punctuation run ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
  (was `[^\s\p{L}\p{N}]+`); contractions, single-digit `\p{N}`,
  whitespace alternatives unchanged. Prediction: a synthetic scanner
  pair differing only in `\p{M}` handling partitions identically on
  text with no Mark-category codepoint (ASCII, Hebrew/Arabic/CJK
  base letters, digits, code, emoji, CRLF), and differs exactly
  where a mark follows a letter/prefix (e + U+0301, Hebrew niqqud,
  Arabic harakat, Devanagari vowel sign): qwen2 splits the mark
  into the punctuation run, qwen35 keeps it in the word. Why it
  matters: shipped scanner reused as-is would feed different
  pre-tokens (hence different ids) for pointed Hebrew/Arabic text.
- H2 (vocab/merges/specials unchanged): ggml-vocab-qwen35.gguf is
  exactly 1 byte larger than ggml-vocab-qwen2.gguf, matching
  `"qwen2"` -> `"qwen35"` (+1 char) and nothing else. Prediction:
  tokens, merges, token_type arrays hash-identical; model="gpt2",
  bos/eos/add_bos/padding ids identical; specials identical
  (im_start/im_end/endoftext/think ids as in tokenizer/real).
  If held: BPE tables, decoder, sampler mask and stop set
  {im_end, endoftext} carry over untouched; only the scanner
  class set and the pre-string fence change. If tokens/merges
  differ, the diff count/ids get reported instead.
- H3 (generation prompt forces think-open by default): Qwen3.5
  template appends `<think>\n` after `<|im_start|>assistant\n`
  unless `enable_thinking is false`, which appends the same
  `<think>\n\n</think>\n\n` empty block as Qwen3. Qwen3 appends
  nothing by default. Prediction: basic system+user render is
  byte-identical between templates except (a) that generation
  suffix and (b) Qwen3.5 `|trim`s message content (leading/
  trailing whitespace in system/user/assistant content is
  stripped; Qwen3 preserves it). Empty-think id assembly
  `[think, 271, /think, 271]` (tokenizer/real) therefore stays
  the non-thinking path; thinking path must insert think-open
  id + encode("\n") — a new assembly case shipped code lacks.
- H4 (tool calls change format, tool responses don't): Qwen3.5
  tool-call rendering is XML
  `<tool_call>\n<function=name>\n<parameter=k>\nvalue\n</parameter>\n</function>\n</tool_call>`
  (Qwen3-Coder style, cf. common/parsers/qwen3-coder.cpp), not
  Qwen3's `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>`
  JSON. Tools system block also changes wording/order: header
  `# Tools\n\nYou have access to the following functions:` then
  `<tools>...` then format instructions, with the caller's system
  content appended after (Qwen3: system content first, then
  `# Tools...You may call one or more functions...`). Tool-role
  messages still render as user `<tool_response>` blocks.
  Prediction: any shipped tool-call parser/prompt built for
  Qwen3 JSON silently mismatches Qwen3.5 both directions.
- H5 (template is stricter + multimodal): Qwen3.5 raises on
  no messages, no user query, system not first, system
  image/video, unexpected role/content type (Qwen3 renders
  several of these silently, e.g. later system messages inline);
  content may be a list of text/image/video items rendering
  `<|vision_start|><|image_pad|><|vision_end|>` /
  `<|video_pad|>` (optional `Picture N:`/`Video N:` prefix with
  add_vision_id). Prediction: text-only assembly needs none of
  this, but must not reuse Qwen3's "system anywhere" behaviour.
- H6 (assistant history think handling): for assistant turns
  after the last user query, Qwen3.5 always re-renders
  `<think>\n{reasoning|trim}\n</think>\n\n{content}` (even empty
  reasoning); Qwen3 omits the think block when reasoning is
  empty and it is not the last message. Before the last query
  both drop reasoning. Prediction: multi-turn KV/prefix reuse
  and history re-assembly differ from Qwen3 exactly there.
- H7 (two shipped fences are wrong for qwen35): (a) s106
  `loader-qwen35/qwen35_validate.py` requires
  `tokenizer.ggml.pre == "qwen2"` — a real Qwen3.5 GGUF
  (pre="qwen35" per H1) would be rejected; fix belongs to s106's
  owner, not edited here. (b) Shipped engine tokenizer dispatch
  keyed on pre="qwen2" must accept "qwen35" only with the
  mark-aware scanner, never by aliasing it to qwen2 (silent
  id divergence on mark-bearing text, H1). Also `qwen4` pre maps
  to the same QWEN35 pattern in llama-vocab.cpp but with
  ignore_merges=true — noted for s113-s115, out of scope here.

Pass line: check.py asserts each prediction on synthetic inputs /
local vocab metadata; any mismatch is reported as a failed
hypothesis with the observed value, not silently re-predicted.

## Hypotheses checked (s107, `check.py`/`results.txt`) [VM t1]

All checks pass after correcting two H2 assertions to the observed
stripped-file facts (first run failed exactly those two; hypothesis
text above unchanged).

- H1 HELD: 10/10 no-mark cases partition-identical; mark cases as
  predicted (שָׁלוֹם qwen2 [ש, ָׁ, לו, ֹם] -> qwen35 [שָׁלוֹם];
  بِسْم and कि likewise single word pre-tokens; `1`+U+0301 and
  ❤️+VS16 partition-unchanged). Seeded fuzz (mark-heavy alphabet,
  not representative text): 2,725/4,000 partitions differ, every
  differing input contains a `\p{M}` codepoint, 0 differ without
  one. Caveat: scanner here uses Python `unicodedata` category M;
  llama.cpp's `is_accent_mark` table and HF's regex `\p{M}` must be
  golden-checked on the real file (same Unicode-version risk class
  as tokenizer/DESIGN §8).
- H2 HELD for vocab/merges, FAILED for specials/ids: the two
  vocab-only GGUFs differ in exactly one metadata value,
  `tokenizer.ggml.pre` qwen2 -> qwen35 (+1 byte file size);
  tokens (151,936), merges (151,387) and token_type are
  hash-identical, so BPE/decoder tables carry over. But the
  vocab file is stripped: only `<|endoftext|>`/`<|im_start|>`/
  `<|im_end|>` (151643/4/5, control) are real, 151646..151935 are
  `[PAD…]` user_defined, arch is placeholder `qwen2`,
  bos=eos=padding=151643, no add_bos key, chat_template is a
  327-char generic placeholder. So think/vision/tool special ids,
  eos (=im_end in Qwen3), add_bos and padding for a real Qwen3.5
  GGUF are **unverified** — assert from the real header when
  authorised; do not copy 151667/151668 or eos=151645 on faith,
  even though the template strings imply those tokens exist.
- H3 HELD (template source + synthetic render): default/thinking
  generation prompt is `<|im_start|>assistant\n<think>\n`;
  `enable_thinking=false` gives the Qwen3 empty-think suffix.
  Content is `|trim`med (system/user/assistant/tool). New
  assembly cases for shipped code: think-open id + `encode("\n")`
  (thinking), trim before encode; empty-think assembly unchanged
  modulo H2's unverified think ids.
- H4 HELD: tool calls XML `<function=name><parameter=k>…`,
  tools header/order changed, caller system content after the
  tools block; `<tool_response>` wrapper unchanged. Qwen3 JSON
  tool parser/prompt must not be reused.
- H5 HELD: raise on no-messages/no-user-query/system-not-first/
  system-media/unexpected role or content; image/video content
  items render vision pads (text-only path can fence these out,
  but must reject rather than silently drop).
- H6 HELD: assistant history after last query always re-renders
  a think block (trimmed reasoning, possibly empty); Qwen3's
  omit-when-empty-and-not-last case is gone. Affects history
  re-assembly / prefix reuse.
- H7 CONFIRMED by source, not fixed here (disjoint): s106
  validator's `pre == "qwen2"` fence rejects a real qwen35 file;
  it must become `pre == "qwen35"` paired with the mark-aware
  scanner (never alias qwen35->qwen2). `pre == "qwen4"` maps to
  the same pattern + ignore_merges in llama.cpp — s113-s115 note.

Net diff for engine work, in order: (1) pre-string fence
qwen2->qwen35 in loader+tokenizer dispatch; (2) scanner letter/
punct classes gain `\p{M}` (one class-table change, golden vs
llama.cpp on mark-bearing corpus); (3) chat assembly: trim,
think-open default, XML tool format, strict role/system rules;
(4) re-assert specials/eos/add_bos/template from the first real
Qwen3.5 header. Vocab, merges, BPE, decoder: no change (H2).
