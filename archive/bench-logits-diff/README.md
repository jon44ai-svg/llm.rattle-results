# s166 — first-step top-20 logits vs llama.cpp: BLOCKED on binary

Status 2026-12-27: **no llama.cpp binary/source on this VM**
(same blocker as s164, `../bench-perplexity/LLAMA-COMPARE.md`).
Our side is done and committed (`ours.txt` [VM t1]); the diff
itself is **not measured**. Procedure below runs it once the
pinned llama.cpp tree (`2d190d496`) is restored/authorised.

## Ours [VM t1]

Stock `--debug` prints only **masked** top-5 at 4 decimals, so
`transform_top20.py` anchor-patches engine-v17: top arrays
5→20, generatable mask dropped in the top scan (llama logits
are raw/unmasked), `top20 … {:.6}`. `--gen 1` only (greedy
return is now raw argmax). Build unproved -O3, zero `simplify`
notes. Cross-check: prompt 1 top-5 identical to stock v17
`--debug` (12095:17.2015 7407:14.1230 1112:14.0398
279:13.8181 304:13.7494) — mask removal changed nothing here.

Model Qwen3-0.6B-Q4_K_M.gguf sha256 `ac2d9771…524a`, raw
prompts (`prompts.txt`, no ChatML/system/BOS, `bos=none`),
`taskset -c 3` [VM t1]. First-step (pos = last prompt token):

| prompt | ids | top1 | logit | top2 logit | gap |
|---|---|---:|---:|---:|---:|
| The capital of France is | 785,6722,315,9625,374 | 12095 | 17.201487 | 14.123049 | 3.078 |
| Water is made of hydrogen and | 28253,374,1865,315,34684,323 | 23552 | 22.146816 | 16.329012 | 5.818 |
| def fibonacci(n): | 750,75698,1445,1648 | 198 | 21.176245 | 18.646919 | 2.529 |
| Four score … created | 32 ids (ours.txt) | 6144 | 18.790760 | 14.602985 | 4.188 |

Full top-20 id:logit + weighted checksum per prompt in
`ours.txt`. Reproduce: `bash run.sh` (~95 s under sibling
contention; absolutes are not a bench claim).

## Procedure once llama.cpp is back [VM t1]

```bash
git clone https://github.com/ggml-org/llama.cpp ~/workspace/llama.cpp
cd ~/workspace/llama.cpp && git checkout 2d190d496
cmake -S . -B build-perf -DCMAKE_BUILD_TYPE=Release
cmake --build build-perf --target llama-server -j4
taskset -c 3 build-perf/bin/llama-server \
  -m ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf -c 512 -t 1 &
# per prompt in prompts.txt (exact string, no trailing newline):
curl -s localhost:8080/completion -d '{
  "prompt": "The capital of France is", "n_predict": 1,
  "n_probs": 20, "temperature": 0, "cache_prompt": false}'
```

`completion_probabilities[0].top_logprobs` gives top-20
**logprobs**, not logits: compare in logprob space
(logit − logsumexp; shift-invariant, so pairwise gaps and
rank/set overlap compare directly), or build
`llama-eval-callback` for raw logits if present at the pinned
commit (verify with `--help`; flags unverified here).

Acceptance gates before quoting a diff: llama tokenizes each
prompt to exactly the `prompt_ids` in `ours.txt`; top-1 id
matches ours on all 4; then report top-20 set overlap,
max/mean |Δlogit| after mean-shift alignment, labelled
[VM t1] with the llama.cpp commit. Expect small deltas
(kernel accumulation order, ~1e-2 scale); a top-1 mismatch or
|Δ| ≫ 0.1 means misalignment, not numerics.

## Traps

1. **ChatML/BOS**: use raw prompt only; never llama-cli chat
   mode. This GGUF adds no BOS (`bos=none`, eos 151645) —
   verify via the id gate above.
2. **Trailing space/newline** changes ids (e.g. prompt 1 ends
   `is`, no trailing space; a space would merge into the next
   token). Send prompt strings byte-exact from `prompts.txt`;
   server `parse_special` must stay off/default for raw text.
3. **Mask**: stock engine top-5 is generatable-masked
   (specials/think excluded); ours.txt top-20 is raw to match
   llama. Don't diff masked vs raw.
4. **Logprob ≠ logit**: see above; don't subtract logprobs
   from logits.
5. **Precision**: ours printed {:.6} from f32; ggml f32
   accumulation order differs — exact equality is not the
   gate, small bounded delta + same ranking is.
