# s545 — Qwen4 tokenizer candidate (synthetic, NO download)

Jon go-ahead overnight 2026-12-28. Disjoint slice: this dir only;
no kanban/STATUS/shipped-engine edits, no Qwen4 download, no
promotion. Fills the gap s114 left open ("tokenizer encoding is
NOT implemented — fences only") and s107 flagged for s113–s115:
`tokenizer.ggml.pre="qwen4"`.

Contract source (read locally, nothing downloaded): llama.cpp
checkout `src/llama-vocab.cpp` (pre dispatch ~2916: `qwen4` ->
`LLAMA_VOCAB_PRE_TYPE_QWEN35` + `ignore_merges=true` +
`clean_spaces=false`; BPE loop ~1049 whole-word shortcut;
`token_to_id` built over ALL token kinds ~3209, duplicates
last-wins, empty renamed `[EMPTY_i]`), `src/unicode.cpp`
`unicode_split_qwen35` (~761), `conversion/qwen4exp.py`
(`qwen4` iff base pre hashes `qwen35` AND tokenizer.json
`model.ignore_merges`). Shipped baseline: `tokenizer/encode/
reference.py` (qwen2 scanner, merges BPE, normal/unknown only)
and shipped engine fence `pre != "qwen2"` rejects qwen4 today.

Deliverable: `qwen4_tokenizer.py` — strict synthetic candidate
encoder (qwen35-pattern scanner incl. `\p{M}`, byte-unicode
alphabet, ignore_merges whole-pretoken shortcut, merges-BPE
fallback, merges-absent mode) + `check.py` gate + `results.txt`.
A Rattle port follows the same contract; real-file golden vs
llama.cpp stays gated on an authorised Qwen4 GGUF.

## Hypotheses

Written and committed before building/running anything in this
dir (CLAUDE rule 12). All numbers [VM t1], CPython, synthetic
vocab (256 byte symbols + hand-built words/merges/specials).

- H1 (pre pattern = qwen35, marks only): candidate scanner
  partitions identically to shipped qwen2 scanner on mark-free
  text (ASCII, digits, code, emoji, CRLF, contractions) and
  differs exactly on `\p{M}`: `e+U+0301`, pointed Hebrew and
  Arabic harakat stay in the letter run; a mark after a digit
  (`1+U+0301`) is its own pre-token (digit alt first, then the
  letter alt matches a lone mark — llama.cpp scanner quirk,
  not regex-literal). Why: qwen4 dispatch reuses QWEN35 type.
- H2 (ignore_merges is whole-pretoken-or-merges, NOT tiktoken
  rank BPE): if the byte-encoded pre-token is in vocab it emits
  that single id even when merges would split it differently
  (adversarial merges); if it is NOT in vocab, merges BPE runs
  and a vocab subword with no merge path to it is never used
  (no longest-match / rank-by-id fallback). With merges absent
  (s114 accepts absent merges), a miss decomposes to byte ids.
  A naive tiktoken-style implementation fails the second case.
- H3 (kind fence diverges from llama.cpp on purpose): llama.cpp
  `text_to_token` searches all kinds, so a control/user_defined/
  unused/byte symbol spelling a whole pre-token would be emitted
  by encode. Candidate must NOT emit added/byte ids from text
  (shipped invariant, s532/s533): such a hit falls through to
  merges/byte decomposition. Duplicate symbols and empty symbols
  reject at construction (llama.cpp: last-wins / `[EMPTY_i]`
  rename — silent; strict loader must not). Missing byte symbol
  rejects (no byte-token fallback, s533 fence carries over).
- H4 (special literals still not parsed): `<|im_end|>` in text
  encodes as ordinary pre-tokens/bytes, never the control id,
  because the scanner splits it before the whole-word lookup —
  ignore_merges does not reopen s435/s517 added-token parsing.
  ChatML-style assembly stays caller-inserted ids (out of scope).
- H5 (roundtrip + determinism): decode(encode(text)) == text
  exact on a seeded fuzz corpus (mark-heavy, emoji, CRLF,
  contractions, digits, NUL/control codepoints) with merges
  present and absent; encode is deterministic across runs;
  every emitted id is normal/unknown kind. Empty text -> [].
- H6 (perf direction, synthetic [VM t1]): on a corpus whose
  pre-tokens mostly hit whole-word vocab, candidate encode is
  >=1.5x the merges-only path (same scanner/vocab, shortcut
  disabled) by median of paired rounds, because BPE pair search
  is skipped per hit; on a miss-heavy corpus candidate is
  within 0.9–1.1x (one dict lookup per pre-token). Python
  numbers only — direction/magnitude class for the Rattle port,
  not an engine speed claim. If H6 fails, report measured ratio
  and drop the perf argument; correctness contract stands.

Pass line: `python3 -I tokenizer-qwen4-s545/check.py` exit 0,
every case as predicted, rejects named; any silent added-id
emission, tiktoken-style subword use, or traceback fails.

## Hypotheses checked

`python3 -I tokenizer-qwen4-s545/check.py` exit 0, ALL PASS
38/38, twice [VM t1] (loadavg ~3–4.7, paired medians for H6).
`results.txt` holds the last full run.

| H | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H1 | qwen35 scanner = qwen2 on mark-free, differs on `\p{M}`; lone mark after digit | 11/11 mark-free identical; e+U+0301, pointed Hebrew/Arabic single pre-tokens; but `1+U+0301+x` -> [`1`, `◌́x`] (mark joins following letter run, llama scanner agrees), lone only before non-letter (`1+U+0301+!` -> [`1`,`◌́`,`!`]); `a!+U+0301+b` -> [`a`,`!◌́b`] | held except lone-mark sub-case **failed/refined** |
| H2 | whole-hit beats merges; miss = merges only, no tiktoken subword; merges-absent miss = bytes | `hello`->[256] vs merges-only [he,llo]; `abcd`->[a,b,cd], vocab `ab` unused (no merge path); absent-merges hit single, miss byte ids | held |
| H3 | added-kind whole-hit fenced; dup/empty/missing-byte reject | secret/Ġhalt/Ġpadword (user/control/unused) never emitted, kind_fenced=3, roundtrip exact; dup (incl. cross-kind), empty, missing byte, merge-into-added all reject named. Note: non-initial pre-tokens carry leading space, so an added symbol must spell `Ġhalt` to be whole-hit at all | held |
| H4 | `<\|im_end\|>` ordinary | byte ids [60,124,105,…], control id absent, roundtrip exact | held |
| H5 | fuzz roundtrip exact, deterministic, normal/unknown only | 500/500 seeded corpus x merges/no-merges/fenced vocabs; empty -> [] | held |
| H6 | hit >=1.5x, miss 0.9–1.1x merges-only [VM t1] | hit median 22.8–23.8x (40-char words, Python BPE O(n²) — magnitude inflated, direction only); miss first 0.835x (**failed**: byte-unicode word string built per pre-token), after bytes-keyed lookup 0.983–0.985x. Extra probe, common short words: 1.33x | held after fix; first miss failure recorded |

Net: candidate contract ready for a Rattle port behind
`pre="qwen4"` dispatch (scanner `\p{M}` classes + whole-pretoken
bytes-keyed lookup + kind fence + merges-absent mode), replacing
today's shipped `pre != "qwen2"` reject for qwen4 files only.
Still gated: real Qwen4 GGUF golden vs llama.cpp (vocab/specials/
eos/chat template unverified, s114/s107 caveats), engine wiring,
promotion — Jon's call. No download, no shipped-engine edit.
