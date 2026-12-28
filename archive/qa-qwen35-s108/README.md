# s108 — Qwen3.5 correctness + QA + bench (synthetic vs oracle, no download)

Disjoint slice: this dir only. No kanban/STATUS/shipped-engine edits,
no Qwen3.5 download (Jon: build/run overnight, NO download), no real
weights, no llama.cpp binary run. s108's real-file gate (correctness
vs llama.cpp + QA + bench on an authorised GGUF) stays gated; this
slice builds the harness that gate will reuse, and proves the harness
itself on a synthetic hybrid model whose every semantic is taken
from the local llama.cpp checkout (read, not downloaded):
`src/models/qwen35.cpp` (graph), `src/models/delta-net-base.cpp`,
`src/models/models.h` (`build_gdn_l2_norm`),
`ggml/src/ggml-cpu/ops.cpp` (`ggml_compute_forward_gated_delta_net`,
`ggml_compute_forward_ssm_conv`, IMRoPE cache), `src/llama-model.cpp`
(arch rope type = IMRoPE; Qwen3.5 V-head tiled broadcast
`[k0_v0, k1_v1, k0_v2, k1_v3]`), `conversion/qwen.py`
(norm weights stored +1 except `linear_attn.norm`, `ssm_a =
-exp(A_log)`, V heads reordered grouped->tiled by the converter, so
synthetic weights here are already in post-converter GGUF layout).
Tensor names/shapes follow the s106 contract (`loader-qwen35/`);
tokenizer/template facts are s107's and out of scope (prompts are
token-id sequences). Nothing here claims engine support.

## Design

Two math implementations sharing only config + seeded synthetic
weights (`synth.py`, GGUF-layout tensor dict, f64):

- `oracle.py` — naive reference: per-token, per-head loops, full
  attention recomputed over all past positions, explicit delta-rule
  state matrix `S[i,j]`. This is the stand-in for llama.cpp until a
  real file is authorised; when it is, oracle answers are replaced
  by llama.cpp logits/gen ids and the same scoring applies.
- `candidate.py` — engine-shaped: batched prefill, incremental
  1-token decode, KV cache on full layers, conv window + delta
  state on linear layers, chunked prefill, state snapshot/restore,
  fused (`attn_qkv_gate`, `ssm_beta_alpha`) and separate tensor
  forms. This is the shape a Rattle port must match.
- `check.py` — the QA/correctness gate + synthetic bench. 30 seeded
  QA prompts (token ids, lengths 1..40 incl. single-token, repeated
  token, vocab extremes); "answer" = 16 greedy tokens from the
  oracle; candidate passes a prompt iff gen ids are identical and
  per-step max |logit diff| <= 1e-9. Plus state/causality/layout/
  mutation probes below. Writes `results.txt`.

Synthetic config (labelled synthetic, not a real Qwen3.5 size):
h=32, 8 layers interval 4 (L L L F L L L F), nq=4 nkv=2 head_dim=16,
partial RoPE rope_dim=8 sections [2,1,1,0], theta=1e7, ffn=64,
vocab=97, ssm state=8 n_k=2 n_v=4 (ratio 2, so tiled-vs-grouped
V-head mapping is observable), conv_kernel=4, eps=1e-6.

Semantics pinned from source (each is a trap a port can get wrong):
attn_q rows are per-head interleaved [q|gate], gate applied as
sigmoid to the attention output per head; Q/K RMS-norm before RoPE;
IMRoPE is NEOX pairing (i, i+rope_dim/2) over the first rope_dim
dims only, sector rule from `ggml_mrope_cache_init`; linear qkvz =
[q|k|v|z], beta_alpha = [beta|alpha], beta=sigmoid, decay
g = ssm_a * softplus(alpha + ssm_dt.bias) with ssm_a negative;
depthwise conv w[0]=oldest..w[k-1]=current, then SiLU; q/k
L2-norm = x/sqrt(sum x^2+eps) (from rms_norm(x,eps/n)/sqrt(n));
delta rule per v-head hv using k-head hv % n_k (tiled): S *= exp(g),
delta = beta*(v - S^T k), S += k delta^T, out = S^T q / sqrt(state)
(read after the update); gated RMS norm with ssm_norm (not +1)
times SiLU(z); post_attention_norm is the pre-FFN norm, FFN residual
adds the pre-norm tensor; all other norm weights are used as stored
(already +1).

## Hypotheses

Written and committed before building/running anything [VM t1].
Gate: `python3 -I qa-qwen35-s108/check.py` (stdlib + numpy only,
seeded, no network, no model file).

- H1 (QA vs oracle): candidate passes 30/30 synthetic QA prompts —
  greedy gen ids identical to oracle on all 480 generated tokens,
  per-step max |logit diff| <= 1e-9 (expect ~1e-12: f64 both sides,
  only summation order differs). Min oracle top-1 margin over all
  steps is reported; if it is < 1e-6 the identical-ids claim is
  margin-luck and must be flagged, not celebrated.
- H2 (prefill = decode = chunked): whole-prompt prefill, 1-by-1
  decode, and chunked prefill (chunks 1/3/7) give logits and final
  hybrid state (KV + conv window + delta S) agreeing to <= 1e-12.
  Why it matters: recurrent state makes chunk boundaries a real
  correctness surface (conv window carry + delta state), unlike
  pure-attention models.
- H3 (snapshot/restore): snapshotting hybrid state mid-generation,
  generating a continuation, restoring, and generating a different
  continuation reproduces oracle logits for both branches to
  <= 1e-12, and the first branch is unaffected by the second
  (no aliasing of state arrays). This is the rollback primitive
  speculative/MTP work (s170) needs from recurrent layers.
- H4 (causality): replacing the last prompt token changes no earlier
  position's logits (<= 1e-12) in either implementation, and does
  change the last position's (> 1e-6) — guards against a harness
  that would pass a non-causal candidate.
- H5 (layout equivalence): splitting fused tensors into the separate
  forms the s106 loader also accepts (attn_qkv+attn_gate,
  ssm_beta+ssm_alpha, full-attn attn_qkv vs attn_q/k/v) changes
  candidate logits by <= 1e-12; tied vs untied output head both run
  and match oracle. A port must not depend on converter fusion.
- H6 (mutation sensitivity / negative controls): each deliberately
  wrong candidate variant is caught vs oracle with max |logit diff|
  > 1e-3 on the QA set: (a) grouped V-head mapping hv//ratio
  instead of tiled hv%n_k, (b) no sigmoid output gate on full
  layers, (c) conv kernel flipped, (d) +1 applied again to stored
  norms (incl. ssm_norm), (e) delta output read before the state
  update, (f) RoPE NORMAL (adjacent) pairing instead of NEOX,
  (g) beta/alpha swapped, (h) FFN residual added after
  post_attention_norm instead of before. If any mutation passes
  under 1e-3, the synthetic weights/config are too weak to guard
  that trap and the config must change, not the threshold.
- H7 (IMRoPE positions): with distinct (t,h,w,e) position tuples,
  candidate matches oracle to <= 1e-12; with text positions
  (t=h=w=e=p) IMRoPE reduces to partial NEOX RoPE at p (same
  logits), so the text-only path needs no section logic beyond
  pairing + partial dims.
- H8 (synthetic bench, labelled): candidate prefill+decode tok/s
  [VM t1, synthetic h=32] exceeds oracle by >= 3x (batched matmul
  vs per-head loops). This number is a harness sanity check only —
  never comparable to ggml/real-model numbers, and no speed claim
  for Qwen3.5 is made without a real file.

Pass line: check.py exits 0 only if H1-H7 hold and every H6 mutation
is caught; H8 is reported, not gated on the 3x (VM contention), but
a candidate slower than the oracle fails the sanity check.

## Hypotheses checked (s108, `check.py`/`results.txt`) [VM t1]

Gate PASS, exit 0, ~26 s wall (oracle greedy recompute dominates),
loadavg 0.65 at start. Synthetic seeded weights only; no download,
no real Qwen3.5 file, no llama.cpp binary run.

- H1 HELD: 30/30 QA prompts, greedy gen agreement 480/480 tokens,
  worst per-step max |logit diff| 4.454e-13 (gate 1e-9). Min oracle
  top-1 margin 2.424e-05 — above the 1e-6 flag line and ~8 orders
  above the logit diff, so identical ids are not margin-luck at f64.
  Honest caveat: greedy answers collapse to a repeated token on
  most prompts (random tied-head attractor); agreement is still a
  real state/logits test, but generation diversity is low and this
  says nothing about real-model QA quality.
- H2 HELD: prefill vs decode-1 vs chunk 1/3/7 worst logits+hybrid
  state diff 6.106e-15 (gate 1e-12) — conv-window carry and delta
  state survive chunk boundaries exactly at f64.
- H3 HELD: snapshot/restore branch diff vs oracle 1.255e-14, replay
  of branch A after branch B identical, no state aliasing.
- H4 HELD: earlier-position diff exactly 0.0 in both, last-position
  diff 7.340.
- H5 HELD: separate / full-fused / both-separate-and-fused layouts
  and untied head vs oracle, worst diff 5.218e-15.
- H6 HELD, all 8 mutations caught far above the 1e-3 gate:
  grouped_v 9.114, no_gate 5.452, conv_flip 9.104, norm_plus1
  20.53, delta_pre_read 8.021, rope_normal 3.936, beta_alpha_swap
  7.787, ffn_residual_post 6.841 (max |logit diff| vs oracle over
  all QA prompt positions). The synthetic config guards every
  listed trap; no threshold/config change needed.
- H7 HELD: distinct (t,h,w,e) positions candidate-vs-oracle diff
  2.620e-14; text positions identical to default (0.0); distinct
  positions move logits by 0.2125, so the section logic is live,
  not dead code. Note sections [2,1,1,0] never select the e
  position (same shape as real [11,11,10,0] over 32 sectors).
- H8 HELD as sanity only: candidate prefill 4026 tok/s vs oracle
  343 tok/s [VM t1, synthetic h=32, 128 tokens, best of 3], ratio
  11.75x >= 3x hypothesis. Not comparable to ggml or any real
  model; no Qwen3.5 speed claim.

What this does not prove: oracle and candidate are two readings of
the same llama.cpp source by the same author, so a shared
misreading (e.g. of qkvz split order or the delta state transpose)
would pass H1-H7 and only H6-style traps already thought of are
guarded. The real s108 gate remains: authorised Qwen3.5 GGUF,
llama.cpp logits/gen ids replacing oracle answers in this harness,
s106 loader fences re-asserted against the real header (incl.
s107's `pre="qwen35"` fix and real quant types for matvec/ssm
tensors), then QA pass-rate + same-machine ggml bench. Until then
this dir is the reusable harness + semantic checklist for the
Rattle port (s320 hybrid layers inherit the pinned semantics list
in the Design section).
