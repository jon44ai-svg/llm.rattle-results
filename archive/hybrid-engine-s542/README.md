# s542 — Qwen3.5 hybrid layer engine candidate (synthetic, no download)

Scope (Jon overnight go-ahead): disjoint dir only — no kanban,
STATUS.md, or shipped-engine edits; no model/weight download.
Pure-stdlib Python candidate that composes the two existing
synthetic pieces into a full stack, which neither does alone:

- `loader-qwen35/` (s106): strict GGUF metadata/tensor-directory
  contract for arch `qwen35`; runs no inference.
- `hybrid-s436/` (s436): exact per-piece reference (causal conv +
  SiLU, gated delta rule, ssm_norm x SiLU(z), IMROPE partial
  rotary, Q/gate split + sigmoid gate); no full layer stack, no
  MLP/residual/embedding/KV-cache integration, no fused-tensor
  adapter.

This dir adds that integration layer: a tensor-name adapter
(GGUF names/shapes from the s106 contract, fused and separate
forms) feeding an 8-layer hybrid stack (gated-delta linear layers
via the s436 step function, full-attention layers with GQA KV
cache + partial IMROPE + sigmoid output gate, post_attention_norm
pre-FFN norm, SwiGLU MLP, residuals, final norm, tied/untied
output, greedy decode), with per-layer carried state (conv window
+ recurrent state beside KV), snapshot/restore, and reset. It is
the correctness oracle a Rattle port must match; it is not an
engine integration into the shipped binary and makes no speed
claim vs ggml (Python timing, if quoted, is a sanity bound only).

Assumptions isolated for the first real file (inherited open
checks from s436/s106, plus adapter split orders): fused
`attn_qkv_gate` rows are [qkv; gate], fused `ssm_beta_alpha`
rows are [beta; alpha], fused full-attn `attn_qkv` rows are
[q+gate; k; v]; `ssm_a` already -exp(A_log); GGUF v-head order
hk = h % nk; norm weights used as stored (no extra +1, incl.
ssm_norm). Each is one split/flag in `hybrid_engine.py`.

## Hypotheses

Written and committed before building/running anything in this
dir (CLAUDE rule 12). Gate: `python3 -I hybrid-engine-s542/check.py`
[VM t1], synthetic seeded weights, geometry h=32, L=8,
interval=4, ffn=64, nq=4, nkv=2, head_dim=16, rotary_dim=8,
sections (2,1,1,0), nk=2, nv=4, dk=dv=8, conv K=4, vocab=97,
prompt 12 tokens + greedy 8 unless stated. No download, no real
Qwen3.5 file; nothing here establishes real-file agreement.

- H1 (prefill == decode == greedy continuation): feeding the
  prompt through the sequence API, stepping it token-by-token,
  and greedy-generating then re-feeding prompt+generated ids to
  a fresh engine all give bitwise-identical logits at every
  position (max abs diff exactly 0.0) and identical generated
  ids [VM t1]. Why: all paths execute the same per-token step
  in the same order; any diff means carried state (conv window,
  recurrent S, KV, position) is incomplete or order-dependent —
  exactly the state design a chunked-prefill Rattle port needs.
- H2 (snapshot/restore completeness): snapshot after 7 tokens
  (conv windows + recurrent states + KV + position), restore
  into a fresh engine, continue: bitwise identical to the
  uninterrupted run [VM t1]. Negative controls diverge by
  > 1e-6 max logit diff: (a) restoring with conv windows zeroed
  (the s436 extra finding, now at full-stack level), (b)
  restoring with position reset to 0 (IMROPE positions wrong on
  full layers). Why: if either control also matched, the test
  could not detect an incomplete snapshot.
- H3 (fused == separate adapter): the same weights expressed as
  fused tensors (`attn_qkv_gate` + `ssm_beta_alpha` on linear
  layers, `attn_qkv` on full layers) vs separate tensors
  (`attn_qkv`+`attn_gate`, `ssm_beta`+`ssm_alpha`,
  `attn_q`/`attn_k`/`attn_v`) give bitwise-identical logits
  [VM t1]. Why: the adapter only splits row ranges; any diff is
  a split-order/range bug. (Split orders themselves remain an
  open check vs a real converter file — see assumptions.)
- H4 (causality + state actually carried): changing the prompt
  token at position t leaves logits at positions < t bitwise
  unchanged and changes logits at t by > 1e-6; changing token 0
  changes final-position logits by > 1e-6 [VM t1]. Why: causal
  conv/KV/delta state must not leak future tokens, and must
  actually influence later positions (a stateless or
  state-resetting bug would pass H1 but fail here).
- H5 (schedule + state budget exact): interval=4, L=8 gives
  layer kinds [L,L,L,F,L,L,L,F]; allocated carried-state element
  count after p tokens equals the formula
  n_linear*((K-1)*conv_dim + nv*dk*dv) + n_full*2*nkv*head_dim*p
  exactly, i.e. linear state O(1) in context, only full-layer
  KV grows [VM t1]. Why: this is the byte-budget formula a
  Rattle port allocates from; an off-by-one layer kind or a
  hidden per-token linear buffer breaks it.
- H6 (strict tensor adapter, no silent semantics): missing
  tensor, unexpected extra tensor, wrong shape, fused+separate
  coexisting on one layer (each of the three fused forms),
  linear tensor set on a full layer and vice versa, and a
  nonzero 4th rope section each reject with a named error, zero
  silent accepts, no traceback-as-verdict [VM t1]. Why: mirrors
  s106 loader strictness at the float-tensor level so a port
  cannot silently run a mis-shaped hybrid stack.
- H7 (reset + instance isolation): after reset, re-running the
  prompt is bitwise identical to a fresh engine; two engines
  stepped interleaved with different prompts each match their
  solo runs bitwise [VM t1]. Why: no global/shared state —
  session reuse and multi-sequence serving depend on it.
- H8 (finite, deterministic, sane cost): all logits finite,
  greedy ids in [0,vocab), repeat run bitwise identical, and
  median decode step < 50 ms at this geometry [VM t1] (sanity
  bound for a Python oracle only; no tok/s or ggml comparison
  is claimed or implied). Why: catches NaN blow-up from the
  delta-rule/gate composition at stack depth 8, which the
  single-layer s436 tests could not reach.

## Hypotheses checked

Run: `python3 -I hybrid-engine-s542/check.py`, exit 0, ALL PASS
in 3.87 s [VM t1] (`results.txt`). Hypotheses committed first
(556d388) before the engine/check existed; no hypothesis edited
after results.

| # | Predicted | Measured [VM t1] | Verdict | What it changes |
|---|---|---|---|---|
| H1 | prefill == decode == greedy re-feed, diff exactly 0.0 | diff 0.0 over 20 positions, gen ids identical | held | Carried state (conv+S+KV+pos) is complete for token-stepping; chunked prefill in a Rattle port must match this oracle |
| H2 | snapshot/restore bitwise; conv-zeroed and pos-reset controls diverge > 1e-6 | restore diff 0.0; conv-zeroed 1.089e+01, pos-reset 1.054e+00 | held | Snapshot contract = conv windows + recurrent S + KV + position, all four; prefix/session reuse must copy all of them |
| H3 | fused == separate adapter, diff exactly 0.0 | diff 0.0 | held | Row-split adapter is internally consistent; split orders vs a real converter file remain open checks |
| H4 | future-token change: pre-t bitwise, at-t and token0->last > 1e-6 | pre diff 0.0; at-t 8.925e+00; token0->last 4.639e+00 | held | Causality holds and state genuinely propagates across the 8-layer stack (not stateless) |
| H5 | kinds LLLFLLLF; allocated == formula | kinds LLLFLLLF; 4224 floats @12 tokens == formula at every step | held | State allocation formula ready to port; linear state O(1), only full KV grows |
| H6 | 9 malformed cases reject named, zero silent accepts | 9/9 named rejects (missing/extra/wrong-shape/3x fused+separate/kind-mismatch x2/rope 4th section) | held | Adapter strictness matches s106 loader at float level |
| H7 | reset and interleaved instances bitwise == solo/fresh | diff 0.0 both | held | No shared/global state; session reuse safe at oracle level |
| H8 | finite, deterministic, median step < 50 ms | finite (incl. untied), repeat diff 0.0, median 7.93 ms/step | held | No NaN blow-up at depth 8; timing is Python-oracle sanity only, no ggml comparison |

Caveats, plainly: greedy generation on seeded random weights is
degenerate (same id 63 repeated) — expected for untrained
weights, disclosed rather than tuned away; this validates
mechanics, not quality. Nothing here establishes agreement with
a real Qwen3.5/Qwen4 file: the s436/s106 open checks (ssm_a
convention, v-head order, q-scale placement, IMROPE
sections/order, norm +1 folding) plus this dir's three fused
split orders still gate per-layer agreement with llama.cpp, and
no download was made. Next step when Jon authorises a file:
feed loader-validated tensors through this adapter and diff
per-layer against llama.cpp; until then this is the synthetic
oracle for the Rattle port.
