# s170 — MTP head support investigation (Qwen3.5+)

Status: **design only, unverified.** No Qwen3.5+ model was downloaded or
read (gated on Jon's authorisation, CLAUDE rule 10 / s105–s115). Sources:
kanban notes for s105 (Qwen3.5 arch diff) and s112 (Qwen4 arch diff) —
note `transformer/qwen35/DIFF.md` / `transformer/qwen4/DIFF.md` are not
present in this worktree, so only their kanban summaries were available —
plus public knowledge of MTP in DeepSeek-V3/R1, Qwen3-Next, and
llama.cpp's MTP support. Every tensor name / metadata key below is
**expected, not observed**, until a real GGUF header is dumped.

## What MTP is

Multi-Token Prediction: the checkpoint ships 1+ extra transformer
block(s) after the main trunk, trained to predict token t+2 (and beyond)
from the trunk's hidden state at t plus the embedding of token t+1.
At inference that is a built-in draft model for speculative decoding:
draft k tokens with the cheap MTP block, verify all k in one batched
trunk pass, accept the longest correct prefix (+1 bonus token).
DeepSeek reports ~85–90% second-token acceptance and ~1.8x decode TPS
for its MTP module; Qwen3-Next ships a single MTP layer. Whether
Qwen3.5/3.8/4 checkpoints ship MTP at all, and at what acceptance, is
**unverified** — s105's summary (hybrid gated-delta-net, 3 of 4 layers
linear attention, partial M-RoPE, sigmoid attn gate) does not mention
an MTP head, and s112 (MoE + hyper-connections + indexer + PLE)
doesn't either. First post-gate step is checking existence, not coding.

## Expected GGUF surface (llama.cpp convention, unverified for Qwen3.5+)

Metadata:
- `{arch}.nextn_predict_layers` = number of MTP blocks (expect 1).
- Trunk keys as in s105; MTP block dims should follow trunk n_embd.

Tensors, for MTP block index `N = n_layer` (llama.cpp DeepSeek naming):
- `blk.N.nextn.enorm.weight`, `blk.N.nextn.hnorm.weight` — RMSNorms on
  the token embedding and trunk hidden state before fusion.
- `blk.N.nextn.eh_proj.weight` — [2*n_embd -> n_embd] projection of
  concat(enorm(embed(t+1)), hnorm(hidden(t))).
- A normal block body under `blk.N.*`: attn q/k/v/output (+ q/k norms,
  and for Qwen3.5 possibly the sigmoid output gate / or a gated-delta-net
  body — unknown), `attn_norm`, `ffn_norm`, ffn gate/up/down
  (MoE router+experts if Qwen4-style — unknown).
- `blk.N.nextn.shared_head_norm.weight` — final norm before the shared
  `output.weight` head (embedding/head usually shared with trunk).
- Possibly `blk.N.nextn.embed_tokens` / `shared_head_head` if not shared.

Loader must therefore: tolerate `n_layer + nextn` blocks, not reject
`nextn.*` tensors as unknown, and keep MTP weights out of the trunk
layer loop. Quant: expect same Q4_K/Q6_K mix; eh_proj is 2x a square
matvec, head is the usual vocab-sized Q6_K matvec.

## Engine changes (on top of s106/s108 trunk support, which comes first)

1. **Hidden-state export**: trunk forward returns pre-final-norm hidden
   state per position (currently only logits survive).
2. **MTP forward**: embed(draft) + hidden -> enorm/hnorm -> eh_proj ->
   one block (own KV cache for its attention; position = t+1...) ->
   shared_head_norm -> shared output head -> draft logits. Iterate:
   MTP hidden feeds the next draft step. Cost per draft token ≈
   1 block + 1 head matvec; the head (151k vocab, Q6_K) may dominate
   at small trunk sizes — measure, don't assume (cf. perf-logits).
3. **Verify pass**: reuse s169's chunked prefill as the verifier
   (k+1 tokens, causal mask over draft positions, logits at each).
4. **State rollback — the hard part on Qwen3.5+.** Full-attention KV
   rolls back by truncating length. Gated-delta-net layers carry a
   recurrent state + short conv state that cannot be truncated:
   snapshot both before the verify chunk, restore on rejection, or
   re-run accepted prefix. Snapshot size = per linear layer
   (state matrix + conv window); copy cost per speculation round must
   be benched — it is charged every round, accepted or not.
   MTP block's own KV likewise truncates to accepted length.
5. **Acceptance**: greedy = draft token equals trunk argmax (exact,
   output-identical). Sampling = standard speculative rejection
   sampling against trunk distribution; do greedy first, it is the
   bench/QA path and needs no RNG contract.
6. **Fallback**: `--mtp 0` and missing-nextn checkpoints run today's
   path bit-identically; MTP is an accelerator, never a correctness
   dependency.

## Economics vs s169 (prompt-lookup / draft-model speculation)

Speedup per round = E[accepted + 1] / (k*d + v(k+1)), where d = draft
step cost / trunk decode step, v(n) = verify chunk of n / decode step
(s169 measures v on engine-v17; MTP numbers here are illustrative
until then). With per-token acceptance alpha, E[accepted+1] =
(1 - alpha^(k+1)) / (1 - alpha).

| alpha | k=1 | k=2 | k=3 | (d=0.2, v(n)=1+0.15(n-1), illustrative) |
|---|---|---|---|---|
| 0.60 | 1.19x | 1.15x | 1.06x | |
| 0.75 | 1.30x | 1.36x | 1.33x | |
| 0.85 | 1.37x | 1.51x | 1.55x | |

Vs s169 alternatives: prompt-lookup drafting is free (d≈0) but
acceptance is workload-dependent (copy-heavy text only); a separate
draft model costs extra weights + a second loader/tokenizer contract
and its acceptance is bounded by model mismatch. MTP's draft is
trained against this exact trunk, so alpha should be the highest of
the three and there is no second model to ship — but it only exists
if the checkpoint ships it, it adds the recurrent-state snapshot
cost above, and d includes a full vocab head matvec per draft token.
Break-even at k=1 needs alpha > d + v(2) - 1 (≈0.35 illustrative) —
a low bar; the real question is alpha and snapshot cost on hardware.

## Gate and first steps

Blocked on, in order: (1) Jon authorising a Qwen3.5+ GGUF download;
(2) s106 loader + s108 trunk correctness (MTP on a wrong trunk is
meaningless); (3) s169 verify-chunk cost numbers. Then:
dump GGUF header/tensor list, diff against the expected table above
(this doc gets corrected to observed names), synthetic-GGUF loader
test with fake nextn tensors (no download needed for that part),
greedy acceptance bench vs plain decode same machine/threads,
labelled [machine tN], ggml MTP comparison only same-session
interleaved if ggml supports the arch by then.
