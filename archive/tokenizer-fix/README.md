# tokenizer-fix — s456 user_defined added-token parse (row51)

Candidate only, parked for Jon: transform copy of shipped
`engine-v19-kvauto` (no shipped edit, no promotion). From s435
(`tokenizer-golden/`): mode A (`llama-tokenize --no-parse-special`
b13368, Qwen3-0.6B-Q4_K_M) 577/578, sole mismatch row 51
`'<think>hidden</think>'` ours `[13708, 766, 29, 6263, 522, 26865,
29]` vs reference `[151667, 6263, 151668]`. Root cause (s435):
`<think>`/`</think>` are user_defined (token_type 4) and llama.cpp
parses user_defined added tokens unconditionally;
`--no-parse-special` suppresses only control tokens (type 3).
Our `Encoder.encode()` parses neither. The 6 user_defined tokens
in this vocab: `<tool_call>` 151657, `</tool_call>` 151658,
`<tool_response>` 151665, `</tool_response>` 151666, `<think>`
151667, `</think>` 151668.

Fix semantics (candidate): `encode()` splits the input on literal
user_defined symbols (collected from GGUF `token_type == 4` at
encoder build, never hardcoded ids/literals), leftmost-longest
byte match, fragments between literals go through the unchanged
pretokenizer+BPE, literal emits its id. Control literals
(`<|im_end|>` etc.) still encode as ordinary bytes — injection
guard and mode-A semantics kept; mode-B (parse-special) divergence
on control literals remains by design, policy unchanged.
ChatML assembly unchanged: empty-think still `push_special`
(think ids) + `encode("\n\n")`, so no double-parsing; a literal
`<think>` inside system/question/raw text now parses, as in
llama.cpp mode A.

## Hypotheses

Written before any s456 build/run [VM]:

- **H1 (gate, mode A): 578/578 exact** on the s435 corpus
  (78 curated + 500 fuzz seed 207), adapted golden script:
  fixed Python mirror encoder vs the committed mode-A reference
  ids in `tokenizer-golden/golden.jsonl`, row 51 ==
  `[151667, 6263, 151668]`. Why: row 51 was the only mismatch
  and the only row containing a user_defined literal; the other
  577 rows contain none, so the split is a no-op there and BPE
  core was already id-for-id (s435). Mirror-vs-Rattle tie is H2
  (s435 relied on the same Python==Rattle argument, s207).
- **H2 (engine == mirror == llama.cpp mode A on edges):** built
  candidate `--raw` `prompt_ids` == Python mirror == live
  `llama-tokenize --no-parse-special` ids on: each of the 6
  user_defined literals alone, embedded (`a<think>b`), adjacent
  (`<think></think>`), repeated, space-adjacent
  (`x <think> y`, fragment `"x "`/`" y"` encoded independently),
  partial non-match (`<think`, `<thin>` ordinary bytes), and
  control literals (`<|im_end|>`, `<|im_start|>x`) staying
  ordinary bytes. Why: leftmost-longest literal split is the
  added-token semantics s435 measured; risk is a whitespace
  strip/attach rule around added tokens (HF added-token flags)
  showing up in the space-adjacent case — if H2 fails there,
  semantics get adjusted to match llama.cpp before any gate
  claim, and the failure is reported, not papered over.
- **H3 (normal-prompt identity [VM t1]):** pp128/gen128
  gen_sha `6f9867799d6f` (shipped f32 pin), default ChatML
  Paris prompt answers Paris with prompt_ids == the 40-id
  special-think list (`tokenizer-golden` CHATML_EXPECTED), and
  a normal raw prompt's ids unchanged vs the unfixed encoder.
  Why: none of those prompts contain a user_defined literal in
  encoded text (empty-think enters via `push_special`), and no
  numerics/kernel code changes.
- **H4 (build):** unproved `-O3` build succeeds with exactly
  the one known `simplify` note of the shipped engine
  (`attn_head_prefill_simd_f16`). No speed claim: added-token
  scan is O(prompt_bytes x 6 literals) at encode time only.

## Results [VM t1]

`./build.sh` (transform base `544fb7dfb174` -> `d219f1f32ec8`,
8,186 lines; binary `/tmp/s456/engine_tokfix`, 878,464 B) then
`python3 check.py` (`gates.txt`, loadavg 1.97 at start, ALL
PASS). Golden is the adapted s435 script: fixed mirror vs
committed mode-A reference ids, not a fresh 1,156-invocation
llama run; live llama-tokenize mode A is re-checked on the
20 H2 edges, and the built Rattle engine on the same edges
via `--raw` prompt_ids.

- **Mode A golden: 578/578 exact, 0 mismatches** (was 577/578);
  row 51 `[151667, 6263, 151668]`.
- Edges 20/20 engine == mirror == llama mode A: all 6
  user_defined literals alone, embedded `a<think>b` ->
  `[64, 151667, 65]`, adjacent, repeated, space-adjacent
  `x <think> y` -> `[87, 220, 151667, 379]` (no whitespace
  strip/attach), empty-think literal ->
  `[151667, 271, 151668, 271]`, tool_call JSON, partials
  (`<think`, `<thin>`, `<think >`) ordinary, control literals
  (`<|im_end|>`, `<|im_start|>x`, mixed
  `a<|endoftext|>b<think>c`) ordinary bytes.
- Identity: pp128/gen128 gen_sha `6f9867799d6f` (shipped f32
  pin), banner `v19-kvauto-tokfix ... kv=f32 kv_auto=off`;
  Paris prompt_ids == 40-id special-think list, answer
  `The capital of France is **Paris**.`; normal raw prompt
  ids unchanged vs unfixed encoder.

Candidate parked: promotion (and any control-literal /
mode-B policy change) is Jon's call. Shipped
`engine-v19-kvauto` untouched; no `.kanban`/`STATUS` edit
in this worktree.

## Hypotheses checked

| H | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H1 gate | 578/578 mode A, row51 `[151667, 6263, 151668]` | 578/578, 0 mismatches, row51 exact | held |
| H2 edges | engine == mirror == llama mode A on 20 edges, control ordinary | 20/20 exact incl. space-adjacent `[87, 220, 151667, 379]` | held; no whitespace strip/attach rule exists to mirror |
| H3 identity | gen_sha `6f9867799d6f`, Paris 40-id prompt + Paris answer, normal ids unchanged | all exact | held |
| H4 build | unproved -O3, one known simplify note | built 878,464 B, exactly one (`attn_head_prefill_simd_f16`) | held |

Net: s435's sole divergence is closed in this candidate;
core BPE + user_defined added-token semantics now match
llama.cpp mode A id-for-id on the 578 corpus and the edge
set. Remaining known divergence is mode B control-literal
parsing, by design (injection guard), unchanged.
