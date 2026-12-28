# s533 Tokenizer byte fallback audit [VM]

Scope (disjoint: this dir only; no engine/tokenizer/kanban edits, no
downloads, no promotion): what does "byte fallback" mean in the shipped
`engine-v19-kvauto` tokenizer, and where is it absent? Three distinct
mechanisms are often conflated: (a) GPT-2 byte-level BPE alphabet
(every byte of valid UTF-8 text has a symbol — Qwen2/Qwen3 style),
(b) SentencePiece/GGUF `token_type=6` byte tokens `<0xXX>` used as
fallback for bytes with no normal symbol, (c) raw invalid-UTF-8 prompt
bytes falling back to byte tokens. Inputs: shipped
`engine-v19-kvauto/engine.rt` tokenizer span, `tokenizer/encode|decode`
slices + `reference.py`, `tokenizer/DESIGN.md`, real
`Qwen3-0.6B-Q4_K_M.gguf` (sha asserted, read-only), prebuilt
`llama-tokenize` b13368 for the literal-`<0xXX>` comparison only.

## Hypotheses

Written before running `check.py` (CLAUDE rule 12):

- H1 (real vocab census [VM]): Qwen3-0.6B GGUF has **zero**
  `token_type=6` (byte) and zero `token_type=2` (unknown) tokens, no
  symbol of any kind spells `<0xXX>`, and all 256 byte-unicode symbols
  exist as distinct normal (type 1) ids. Why: Qwen byte-level BPE
  needs no byte/UNK fallback; specials are control/user_defined/unused
  only (s517 census of type 3/4).
- H2 (encode has NO byte-token fallback [VM]): a synthetic vocab
  missing one byte-unicode symbol but containing the corresponding
  `<0xXX>` type-6 token fails encoder construction (reference:
  `KeyError`; engine static: index admits only normal/unknown,
  `MissingByteSymbol` is a hard load error) — the byte token is never
  substituted, and no UNK is emitted. Literal text `<0x41>` on the
  real vocab encodes as ordinary bytes, id-identical to
  `llama-tokenize --no-parse-special`, producing no type-6 id.
- H3 (decode HAS byte-token support [VM static]): shipped
  `build_decoder` parses type-6 `<0xXX>` to exactly one raw byte,
  malformed byte symbols are `BadByteToken` load errors, and the
  parser is a lenient superset of canonical GGUF (accepts lowercase
  hex and `0X`). The `parse_byte_token`/`build_decoder` text in the
  shipped engine matches the `tokenizer/decode` slice (no drift).
- H4 (generated-id path [VM static]): a type-6 id emitted by the
  sampler is not decode-skipped (only control/user_defined/unused
  are); its raw byte enters the streaming holdback, so a lone
  continuation/invalid byte yields U+FFFD maximal-subpart replacement
  and an incomplete sequence is held (<=3 B) then flushed as one
  U+FFFD — byte fallback exists on output even though encode can
  never produce such an id on this vocab.
- H5 (no invalid-UTF-8 input fallback [VM static]): prompt bytes that
  are not valid UTF-8 are rejected (`InvalidUtf8` from
  `pretokenize`), never byte-encoded via fallback tokens; arbitrary
  raw bytes cannot be prompted. All bytes of *valid* UTF-8 text are
  encodable (H1 byte alphabet), incl. NUL/control codepoints:
  `chr(b)` for b in 0..255 roundtrips exact with normal-kind ids only.
- H6 (duplicate/ambiguity handling [VM static]): decoder performs no
  duplicate check — two type-6 `<0x41>` ids would both decode to
  `A`, and a normal symbol literally spelling `<0x41>` would decode
  as the 6 ASCII chars while the byte id decodes as `A` (kind, not
  spelling, decides). Encoder duplicate check covers only
  normal/unknown symbols. Expected verdict: benign on Qwen vocabs
  (H1: no byte tokens exist), a portability fence for any future
  SPM-style vocab (missing byte symbol = hard load failure, not
  fallback), not a shipped-engine defect.

## Findings [VM]

Run: `python3 check.py` (`results.txt`), exit 0, ALL PASS 9/9.

- Census: vocab 151,936 = normal 151,643 + control 20 +
  user_defined 6 + unused 267; **byte (6) = 0, unknown (2) = 0**, no
  symbol spells `<0xXX>`. The 256 byte-unicode symbols are exactly
  ids 0..255 (distinct, min 0, max 255), all normal-kind — the byte
  alphabet *is* the fallback, and it is complete by construction.
- Encode: no byte-token fallback anywhere. Synthetic vocab missing
  byte 0x00's symbol but carrying `<0x00>` type-6 fails construction
  (`KeyError 'Ā'` in reference; engine index admits only
  normal/unknown at `engine.rt:4992`, `MissingByteSymbol` hard load
  error, no UNK emission path). Literal `<0x41>` encodes ordinary:
  ours `[27,15,87,19,16,29]` == `llama-tokenize` b13368
  `--no-parse-special`, roundtrip exact.
- Decode: byte-token support is real but dead code on this vocab —
  `parse_byte_token` (`engine.rt:5352`) byte-identical to the
  `tokenizer/decode` slice, `build_decoder` identical modulo the
  `TokError`->`DecError` rename; accepts `0X`/lowercase hex (lenient
  superset of canonical GGUF), malformed symbol = `BadByteToken`
  load error. A sampler-emitted type-6 id would not be skipped
  (`is_skipped:5446` = control/user/unused only) and its raw byte
  would go through the streaming holdback (U+FFFD maximal-subpart,
  flush = one U+FFFD).
- Input side: invalid UTF-8 prompt bytes are rejected
  (`InvalidUtf8`, `engine.rt:4736`), never byte-encoded — arbitrary
  raw bytes cannot be prompted, unlike SPM byte-fallback models.
  Valid text is fully covered: `chr(b)` b=0..255 roundtrips 256/256
  exact, normal-kind ids only.
- Duplicates: `build_decoder` has no duplicate check (two `<0x41>`
  byte ids would both decode `A`; kind, not spelling, decides vs a
  normal `<0x41>` symbol decoding as 6 ASCII chars). Benign here
  (no byte tokens exist); a fence, not a defect.

Net verdict: shipped tokenizer = byte-level BPE with a complete byte
alphabet (fallback by construction for valid UTF-8), decode-side
`<0xXX>` support present-but-unreachable on Qwen3 vocab, and **no**
encode-side byte-token/UNK/invalid-UTF-8 fallback. Portability
fence for any future SPM-style or byte-token vocab (incl. unverified
Qwen3.5/4 tokenizers): a missing byte-unicode symbol is a hard load
failure today — adding encode fallback is a deliberate feature
(byte_id from type-6 when symbol absent + merge policy), not a
one-line fix, and needs its own golden vs llama.cpp before use.
No engine/tokenizer/kanban edit, no promotion.

## Hypotheses checked

| # | predicted | measured [VM] | verdict |
|---|---|---|---|
| H1 | byte=0, unknown=0, no `<0xXX>` symbols, 256 distinct normal byte ids | census {1:151643, 3:20, 4:6, 5:267}; 0 spelling; ids exactly 0..255 | held |
| H2 | synthetic missing-byte fails; literal `<0x41>` ordinary == llama | KeyError, byte token not substituted; `[27,15,87,19,16,29]` both sides | held |
| H3 | decode parses `<0xXX>`, lenient hex, no slice drift | parse byte-identical; build_decoder identical modulo TokError->DecError rename | held (rename noted) |
| H4 | type-6 id not skipped, raw byte via holdback/FFFD | `is_skipped` excludes KIND_BYTE; push/flush as predicted (static; unreachable on this vocab) | held |
| H5 | invalid UTF-8 rejected; chr(0..255) exact normal-only | `InvalidUtf8` reject; 256/256 exact | held |
| H6 | no decoder dup check; benign fence verdict | confirmed static; no byte tokens in real vocab | held |
