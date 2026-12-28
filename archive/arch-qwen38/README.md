# s109 — Qwen3.8 arch diff vs Qwen3.5 (synthetic, no download)

Disjoint slice: this dir only (`arch-qwen38/`). No kanban/STATUS/
shipped-engine edits, no model download (Qwen3.8 gated), no loader
(s110), no tokenizer/template work (s107), no inference. Deliverable:
`DIFF.md` (arch diff a loader/engine author can implement from) plus
`check.py`, a synthetic inventory diff that machine-checks every
load-bearing claim in DIFF.md against tensor/key inventories
transcribed from the local llama.cpp checkout
(`~/workspace/llama.cpp`, HEAD 2d190d496 at read time; read-only,
no fetch): `src/models/qwen35.cpp`, `src/models/qwen4exp.cpp`,
`src/llama-arch.cpp`, `conversion/qwen.py`, `conversion/qwen4exp.py`.
No real Qwen3.5/Qwen3.8 GGUF was read, so names/shapes are
converter/loader-derived, not observed in a file. Prior art: s105
(Qwen3.5 vs Qwen3) and s112 (Qwen4 diff) kanban notes; s106
`loader-qwen35/` is the Qwen3.5 strict-validator contract this diff
is written against.

## Hypotheses

Written and committed before building/running the checker [VM t1].
Gate: `python3 -I arch-qwen38/check.py` (synthetic inventories,
zero weights, no files read outside this dir).

- H1 (identity): there is no `qwen38` GGUF arch string. Qwen3.8
  (example model Qwen/Qwen3.8-Flash-Next) converts to arch
  `qwen4exp`, the same arch string as Qwen4 — so "Qwen3.8 support"
  and "Qwen4 support" are one loader/engine path, distinguished by
  metadata (layer count 48 = A3B type vs 40 = 35B-A3B, expert keys),
  not by arch. Why: conversion/qwen4exp.py registers Qwen4Exp*/
  Qwen4Moe*/Qwen4* HF classes with example Qwen3.8-Flash-Next;
  risk: a separate dense-only arch exists elsewhere in the tree.
- H2 (shared trunk): the hybrid trunk is inherited unchanged —
  gated-delta-net linear layers on 3 of 4 layers
  ((i+1)%full_attention_interval!=0, interval default 4,
  recurrent_layers override), interleaved partial M-RoPE
  (rope.dimension_sections required), sigmoid output gate on full
  attention (attn_q rows = 2*n_head*key_length), fused
  attn_qkv_gate / ssm_beta_alpha converter merges, ssm.* keys,
  nextn/MTP block after the trunk. The synthetic qwen35 and
  qwen4exp inventories will share exactly this tensor/key core.
- H3 (three additions): vs Qwen3.5 the diff is exactly the three
  things conversion/qwen4exp.py's docstring names —
  (a) hyper-connections replacing every layer norm: attn_norm +
  post_attention_norm + output_norm disappear; per layer two HC
  modules (hc_attn_*, hc_ffn_*: norm [n_embd,hc], up, down_inject
  merged or down+inject separate), hc_head_* replaces output_norm,
  residual becomes hc parallel streams [n_embd,hc,T];
  keys hyper_connection.count (>1, required) + .low_rank (required).
  (b) QSA sparse attention on full-attention layers only: indexer
  q/k proj+norm tensors per full layer, keys
  attention.indexer.{head_count,key_length,top_k} (required,
  nonzero) + attention.compress_ratios (per-layer array, 0 on
  linear layers, one shared ratio >1 dividing top_k).
  (c) PLE n-gram hash embeddings on exactly one linear layer:
  per_layer_token_embd.weight (+optional .scale) global table,
  blk.N.ple_{key,value,norm_key,norm_query,norm_conv,conv1d} on
  that layer, keys ple.{layers,ngram_size,heads_per_ngram,
  conv_kernel,eos_token_id,[image_token_id],layer_multipliers,
  head_offsets,head_vocab_sizes} + embedding_length_per_layer_input;
  absent ple.layers = no PLE at all (keys omitted, not zeroed).
- H4 (one numerical trunk change): the gated-delta-net output
  gate activation changes silu (Qwen3.5) -> sigmoid (Qwen3.8/
  qwen4exp); everything else in the linear-attn math is shared
  (same delta-net base). A loader cannot detect this from tensors —
  it is arch-string semantics, so s110/s111 must not reuse the
  Qwen3.5 gate. Why: qwen4exp.cpp build_norm_gated comment says
  "the one numerical difference from Qwen3.5's GDN".
- H5 (dense/MoE unification): qwen35 vs qwen35moe are two arch
  strings; qwen4exp is one arch covering both — n_expert==0 gives
  dense ffn_gate/up/down, n_expert>0 gives MoE
  (ffn_gate_inp, gate_up_exps/down_exps, shared expert
  ffn_*_shexp + ffn_gate_inp_shexp sigmoid gate) with optional
  expert_feed_forward_length / expert_shared_feed_forward_length
  keys. So the s109 diff vs dense Qwen3.5 must state FFN as
  metadata-selected, not fixed; Flash-Next's A3B type implies the
  MoE branch but that is a model fact, not an arch fact.
- H6 (MTP delta): nextn block keeps eh_proj/enorm but hnorm widens
  to hc*n_embd (one RMS over the whole HC residual), gains
  nextn.hc_head_{norm,down,up}, is a full-attention QSA layer
  (indexer tensors present), and drops nextn.embed_tokens /
  shared_head_* / d2t / cls_out (none loaded by qwen4exp).
  Converter folds fc_embedding+fc_hidden into eh_proj.
- H7 (strictness deltas for s110): qwen4exp loader rejects
  (throws, not asserts) hc count <=1, zero ssm/indexer/hc_low_rank,
  mixed QSA compress ratios, ratio 1 or not dividing top_k,
  >1 PLE layer, PLE layer out of range or not linear, PLE ngram
  size/head count out of bounds, hash-constant arrays too short,
  overlapping/out-of-int32 PLE head ranges, PLE table rows fewer
  than head ranges require, non-F32 per_layer_token_embd.scale.
  Qwen3.5's loader has none of these checks (bare get_key) — the
  strictness is new and s110 should mirror it, not s106's list.
- H8 (norm +1 set grows): converter stores norm gammas +1
  (zero-centred) for the inherited Qwen3.5 set plus ple.norm_* and
  indexer.{q,k}_layernorm and HC norm gammas; a from-scratch
  converter/validator must not double-add. (Loader-side this is
  invisible; it matters for s111 correctness vs llama.cpp.)

Pass line: check.py asserts H1-H3, H5, H6 as exact set differences
between synthetic qwen35/qwen4exp inventories (dense and MoE
variants, PLE on/off, MTP on/off) and H4/H7/H8 as transcribed
source facts with file:line anchors in DIFF.md; any inventory
difference not named in DIFF.md, or named difference absent from
the inventories, fails the gate.

## Hypotheses checked (s109, `check.py`/`results.txt`) [VM t1]

14/14 cases pass. Synthetic inventories (h=256, 8 trunk layers,
interval 4, dense/MoE, PLE on/off, MTP on/off); no download, no
real Qwen3.5/Qwen3.8 file read — contract remains
converter/loader-derived from llama.cpp HEAD 2d190d496.

- H1 held: no `qwen38` arch string exists; Qwen3.8-Flash-Next
  converts to `qwen4exp` (same arch as Qwen4, 48 layers = A3B
  type vs 40 = 35B-A3B). s109/s110/s112/s114 are one arch path.
- H2 held: shared core exact — 79 tensors (token_embd + all
  mixer + dense FFN) with identical shapes; shared keys exact
  modulo `qwen35.`/`qwen4exp.` prefix.
- H3 held: removed set is exactly the 17 norm tensors
  (output_norm + attn_norm/post_attention_norm × 8); added set
  is exactly 67 = 51 HC (2 modules/layer × 3 + head × 3) +
  8 indexer (full layers 3,7 only) + 8 PLE (layer 1 + global
  table/scale). PLE-off variant has zero ple keys/tensors.
  Correction to hypothesis wording: indexer keys are required
  even though the graph tolerates a missing indexer cache —
  load_arch_hparams get_key's them unconditionally, so a
  no-QSA qwen4exp file still carries the three indexer keys.
- H4 held as source fact (not inventory-checkable): GDN output
  gate silu (qwen35.cpp:308) → sigmoid (qwen4exp
  build_norm_gated, "the one numerical difference"). Arch-string
  semantics; s111 fence recorded in DIFF.md §3.
- H5 held: MoE variant differs from dense qwen4exp by exactly
  the FFN tensor swap + 4 expert keys; one arch string covers
  both (vs qwen35/qwen35moe split).
- H6 held: MTP delta exact both directions; hnorm [h]→[hc·h],
  eh_proj/enorm unchanged, embed_tokens/shared_head_* dropped.
- H7 held as source fact: strictness list transcribed from
  qwen4exp load_arch_hparams throws (DIFF.md §6); qwen35 loader
  has none of it. s110 should mirror qwen4exp's list.
- H8 held with refinement: +1 set = inherited `*norm.weight`
  rule (except linear_attn.norm) + explicit ple.norm_* /
  indexer layernorms; HC gammas folded (1+w) per graph comment.

Gate verdict: PASS for the synthetic arch-diff contract. Next:
s110 loader can implement DIFF.md §2/§4/§6 directly; s111 must
use sigmoid GDN gate + QSA/PLE/HC semantics. Still gated: any
real Qwen3.8 GGUF (download authorisation) — actual hc/indexer/
PLE values and per-tensor quant types remain unobserved.
