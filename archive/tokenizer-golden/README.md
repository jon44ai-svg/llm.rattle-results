# tokenizer-golden — s435 golden vs llama.cpp

2026-12-28 [VM]. Gate: id-for-id on a fixed corpus vs the external
reference. Corpus = s275 prep exactly: 78 curated (ASCII, Hebrew/
Arabic/CJK, emoji ZWJ/flags, combining marks, code x5 langs, digits,
contractions, unicode spaces, CRLF/control/NUL, literal ChatML
specials, long runs) + 500 seeded fuzz (seed 207) = **578 rows**,
regenerated deterministically by `fuzz-tokenizer/golden_prep.py`
logic (`CURATED` + `fuzz_corpus(Random(207), 500)`).
Our side: `tokenizer/encode/reference.py` `ReferenceEncoder.encode`
(Rattle binary already proved == Python id-for-id on these 578, s207).
Reference: local prebuilt `llama-tokenize` b13368
(`~/workspace/tools/llama.cpp-prebuilt/llama-b13368/llama-tokenize`),
model `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`
(sha256 `ac2d9771…d524a`, asserted). No downloads.
Invocation per row, exact bytes on stdin:
`llama-tokenize -m MODEL --stdin --ids --no-bos --no-escape
[--no-parse-special]`. Metric: exact id-list equality per row.

Two modes, because the semantics differ by design:
- **A `--no-parse-special`** — apples-to-apples with our `encode()`,
  which never parses specials from text (DESIGN §5). This is the gate.
- **B default (parse-special)** — diagnostic: quantifies the known
  literal-special divergence. Plus one rendered ChatML prompt
  (system + capital-of-france + empty-think, `tokenizer/real`
  form) through mode B vs our `encode()` of the same string and vs
  the expected special-think id list in `tokenizer/real/README.md`.

## Hypotheses

- **H1 (gate, mode A): 578/578 exact, 0 mismatches.** Why: same
  GGUF merges/vocab, s207 roundtrip 7,199/7,199 and Rattle==Python
  578/578; remaining risk is pretokenizer class edges (`\s`
  definition, Unicode table version — DESIGN §8) on fuzz rows with
  exotic whitespace/control/astral codepoints. If H1 fails, expect
  failures concentrated there, not on ASCII/code/Hebrew curated rows.
- **H2 (mode B): mismatches on exactly the 5 curated rows containing
  literal special strings** (`<|im_start|>`, `<|im_end|>`,
  `<|endoftext|>`, `<think>hidden</think>`, the injection row), 0 fuzz
  rows (soup alphabet cannot spell `<think>`; `<|im_end|>` by chance
  is negligible). Why: llama.cpp parses added tokens, we encode them
  as ordinary bytes — documented by-design divergence, not a bug in
  either. Each such row's reference ids should contain the special id
  (151644/151645/151643/151667/151668).
- **H3 (ChatML, mode B): reference ids == the 40-id special-think
  list from `tokenizer/real`** (incl. `[151667, 271, 151668, 271]`),
  and != our `encode()` of the rendered string (known empty-think
  assembly gap). Why: added-token parsing is exactly what produces
  the special form.
- **H4: no BOS/EOS added in either mode; empty row -> `[]` both
  sides.** Why: `--no-bos`, model `add_bos_token=false`, and
  llama-tokenize adds no EOS.

## Results [VM]

Run: `python3 run_golden.py` (6m47s wall under load; 1,156
llama-tokenize invocations, 8-way parallel). Corpus identity
confirmed: `golden_prep.py --compare golden.jsonl` reproduces the
s275 corpus sha256 `cf3199aa…` and reports the same 577/578.
`golden.jsonl` = mode-A reference ids (578 rows, golden_prep format);
`results.json` = counts + every mismatch with both id lists.

- **Mode A (`--no-parse-special`): 577/578 exact.** Sole mismatch
  row 51 `'<think>hidden</think>'`: ours
  `[13708, 766, 29, 6263, 522, 26865, 29]`, reference
  `[151667, 6263, 151668]`.
- **Mode B (parse-special): 573/578 exact**, mismatches exactly
  rows 48–52 (the 5 literal-special curated rows); reference ids
  contain 151644/151645/151643/151667+151668 as expected.
- **ChatML mode B: reference == expected 40-id special-think list**
  exactly; our `encode()` of the rendered string differs (64 ids,
  all specials as ordinary bytes).
- All 500 fuzz rows and the other 77 curated rows exact in both
  modes: unicode spaces, NUL/control, astral, combining/ZWJ,
  Hebrew/Arabic/CJK, code, contractions, long runs — no
  pretokenizer (`\s`/Unicode-table) divergence on this corpus.

Root cause of row 51: `<think>`/`</think>` are **user_defined**
(type 4), and llama.cpp parses user_defined added tokens
unconditionally — `--no-parse-special` only suppresses control
tokens. Our `encode()` parses neither. So the BPE/pretokenizer
core is id-for-id identical to llama.cpp; the divergence is
added-token semantics, and it also covers the other user_defined
tokens (`<tool_call>`, `</tool_call>`, `<tool_response>`,
`</tool_response>`) in any user text, plus control specials under
HF/llama default parsing. Fix (outside this disjoint dir, not
done here): engine tokenizer should always parse user_defined
literals (and decide control-literal policy explicitly), matching
the known empty-think assembly gap in `tokenizer/real`.

## Hypotheses checked

- **H1 FAILED (narrowly)**: predicted 578/578 mode A, measured
  577/578. The failure is not the predicted pretokenizer-edge
  class — zero fuzz/whitespace/unicode mismatches — but
  user_defined added-token parsing (row 51). What changes: gate
  is not a clean pass; core BPE equivalence is established, and
  the remaining work is a semantics fix in the engine tokenizer,
  after which this corpus should go 578/578 mode A (mode B would
  still differ on control literals by design unless policy
  changes).
- **H2 HELD**: mode B mismatches exactly rows 48–52, 0 fuzz rows,
  special ids present in reference as predicted.
- **H3 HELD**: ChatML reference == expected special-think list;
  ours != reference.
- **H4 HELD**: empty row `[]` both sides/modes; no BOS/EOS added
  (any addition would have broken all 578 rows).
