# s165 — greedy 128-token match vs llama.cpp: BLOCKED on binary

Status 2026-12-27: **blocked, same as s164.** No `llama-cli` /
`llama-completion` / `llama-perplexity` binary and no llama.cpp source
on this VM (`which` empty; pinned source `2d190d496` gone). No
downloads per task constraint, so the ggml side is **not measured**.
Our side is generated and committed (`ours.json`, `ours_p{0,1,2}.txt`)
so the match can be scored the moment the pinned source returns.

## Our side [VM t1]

Engine-v17 binary `~/workspace/llm.rattle-build/engine_v17`
(sha256 `c5e946c6…0ca`), model Qwen3-0.6B-Q4_K_M.gguf
(sha256 `ac2d9771…524a`, re-verified), `taskset -c 3`, `--raw
--temp 0 --gen 128`, prompts in `prompts.txt` (raw completion style,
no ChatML). `run_ours.py` regenerates everything; `gen_sha` there is
sha256 of comma-joined gen ids, first 12 hex — **compare id lists
directly**, sha is only a fingerprint. Note EOS (151645/151643) stops
generation early, so `gen_count` may be < 128; that is part of the
artifact, and llama.cpp must be allowed the same stop.

Results [VM t1] (full ids/text in `ours.json`; no EOS hit, all 128):

| prompt | prompt_ids | gen | gen_sha | text start |
|---|---|---|---|---|
| 0 | 5 | 128 | `8e28786c020d` |  Paris. The capital of France is also the capital of the … |
| 1 | 6 | 128 | `c766454f0178` |  oxygen. The number of moles of water is equal to the num… |
| 2 | 14 | 128 | `f708b9b5fc16` |  a cave. The cave was so deep that it was impossible to s… |

## Alignment traps (why naive runs mismatch)

1. **ChatML**: default engine mode wraps prompt in
   `<|im_start|>system…user…assistant` + empty think block (40 prompt
   tokens for the Paris question). llama-cli chat mode applies the
   GGUF chat template, which may differ (system text, think block).
   This bench uses `--raw` both sides; do not use llama-cli
   conversation mode. If a chat-mode match is wanted later, feed
   llama.cpp the exact `prompt_ids` (token-input mode) instead of text.
2. **BOS**: none either side for this GGUF (`bos=none`, eos=151645,
   endoftext=151643; s164 analysis). Verify llama log prompt token
   count equals `len(prompt_ids)` per prompt before comparing.
3. **Trailing space/newline**: prompts end without trailing space
   ("…France is"); shell quoting or `-f` file input adding `\n`
   (id 198) changes tokenization. Pass `-p` with the exact string.
4. **Special-token parsing**: raw text here contains no `<|…|>`
   strings; keep llama.cpp special parsing default and confirm counts.
5. **Sampler**: greedy = `--temp 0` ours; llama.cpp `-n 128
   --temp 0` (top-k/top-p/min-p inert at temp 0; set `--top-k 0`
   explicitly if the build defaults otherwise). Seed irrelevant.
6. **EOS stop**: ours stops on 151645/151643 and includes the stop
   token in `gen_ids`. llama.cpp stops on EOS by default but may not
   print/include it — compare prefix up to stop, and use
   `--ignore-eos` only for a forced-128 variant, labelled as such.
7. **Numerics**: same GGUF, different kernel accumulation order.
   Exact 128/128 match is plausible but not guaranteed; a late
   divergence at a near-tie is a numerics finding, not necessarily a
   bug. Score = longest common prefix + first-divergence position;
   then check top-2 logit gap there (s166) before calling it wrong.
8. **Threads**: id match is thread-count independent in exact math,
   but ggml reduction order can vary with `-t`; pin `-t 1` [VM t1]
   to match our side.

## Procedure once pinned source is back [VM t1]

```bash
git clone https://github.com/ggml-org/llama.cpp ~/workspace/llama.cpp
cd ~/workspace/llama.cpp && git checkout 2d190d496
cmake -S . -B build-perf -DCMAKE_BUILD_TYPE=Release
cmake --build build-perf --target llama-completion -j4   # or llama-cli at this rev
cd ~/workspace/llm.rattle/bench-llama-match
while IFS= read -r p; do
  taskset -c 3 ~/workspace/llama.cpp/build-perf/bin/llama-completion \
    -m ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf \
    -p "$p" -n 128 --temp 0 --top-k 0 -t 1 --no-display-prompt
done < prompts.txt
```

Gates before quoting a match: prompt token counts equal
`len(prompt_ids)` in `ours.json`; compare generated **ids** (use the
tool's token-id output/logprob dump if text detokenization differs in
whitespace); report per-prompt common-prefix length / 128 and first
divergence. Expected: exact or near-exact prefix; early divergence
(<10 tokens) indicates alignment error (BOS/template/space), not
numerics.
