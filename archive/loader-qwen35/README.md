# s106 — Qwen3.5 GGUF loader/validate support (synthetic, no download)

Disjoint slice: this dir only. No kanban/STATUS/shipped-engine edits,
no Qwen3.5 download (gated), no inference. Deliverable is a strict
Python validator (`qwen35_validate.py`) over the existing reference
GGUF parser (`loader/gguf/gguf_ref.py`), plus a synthetic GGUF builder
and gate (`check.py`), so s108 (trunk correctness) and s320/s114
(hybrid layers / Qwen4 loader) inherit an exact, tested contract
instead of re-deriving names/shapes. A Rattle port follows the same
contract later; this slice does not claim engine support.

Contract source (read, not downloaded): local llama.cpp checkout
`src/models/qwen35.cpp` (load_arch_hparams/load_arch_tensors),
`src/llama-arch.cpp` (key/tensor name tables), `conversion/qwen.py`
(Qwen3Next/Qwen3_5 set_gguf_parameters/modify_tensors: ssm keys,
full_attention_interval default 4, partial RoPE dimension_count,
mrope sections default [11,11,10,0], norm weights stored +1 except
linear_attn.norm, attn_qkv+attn_gate merged to attn_qkv_gate and
ssm_beta+ssm_alpha merged to ssm_beta_alpha on linear layers),
plus s105 kanban summary. No real Qwen3.5 GGUF was read, so every
name/shape below is converter/loader-derived, not observed in a file.

## Hypotheses

Written and committed before building/running anything [VM t1].
Gate: `python3 -I loader-qwen35/check.py` (synthetic GGUFs built
in-memory, zero weights; validator verdict + named error asserted).

- H1 (coherent hybrid accepts): a synthetic qwen35 GGUF with
  block_count=8, full_attention_interval=4 (layers 3,7 full-attn,
  rest gated-delta-net), fused attn_qkv_gate + ssm_beta_alpha on
  linear layers, attn_q rows = 2*n_head*key_length (query+sigmoid
  gate) on full layers, post_attention_norm (pre-FFN) on every
  layer, tied embeddings, validates and returns a config echoing
  metadata exactly, layer_kinds [L,L,L,F,L,L,L,F], and derived
  key_dim/value_dim/conv_dim matching ssm.* arithmetic. Why: shapes
  copied from load_arch_tensors; risk is a transcription slip.
- H2 (separate forms accept, mixed forms reject): replacing fused
  attn_qkv_gate/ssm_beta_alpha with separate attn_qkv+attn_gate /
  ssm_beta+ssm_alpha also validates (llama.cpp fallback path);
  fused+separate coexisting on one layer rejects as ambiguous
  (llama.cpp silently ignores the separate tensors — strict loader
  must not, cf. arch-audit H6 silent-semantics class).
- H3 (layer-kind mismatches reject, never silent): full-attn tensor
  set on a linear layer (and vice versa), recurrent_layers array
  disagreeing in length with block_count, a recurrent nextn layer,
  and full_attention_interval=0/1-with-ssm-tensors each reject with
  a named error. recurrent_layers, when present and coherent,
  overrides the interval rule (converter writes it from layer_types).
- H4 (metadata strictness): arch != "qwen35" (incl. qwen35moe,
  qwen3), missing/wrong-type/zero required keys (context/embedding/
  block/feed_forward/head counts/key_length, eps, rope.freq_base,
  rope.dimension_count, rope.dimension_sections, ssm.conv_kernel/
  inner_size/state_size/time_step_rank/group_count), n_head not a
  multiple of n_head_kv, value_length != key_length, partial-RoPE
  dimension_count odd/zero/>key_length, dimension_sections not
  4 elems or sum != dimension_count/2, and
  ssm.inner_size != ssm.state_size*ssm.time_step_rank all reject
  named. Why: each is a loader/converter invariant; accepting any
  would mis-shape state/cache in s108.
- H5 (no silent semantics): unknown `qwen35.*` keys, rope.scaling.*,
  sliding-window/expert keys, unexpected tensors (biases other than
  ssm_dt.bias, ffn_norm instead of post_attention_norm, cls_out,
  d2t, expert tensors, extra blk.N), missing tensors, wrong dims,
  and unsupported ggml types (norms/ssm_a/ssm_dt.bias/ssm_conv1d not
  F32; matvec not Q4_K/Q6_K; quantized ne0 % 256 != 0 shape policy
  as in shipped engine) all reject named — zero accepts.
- H6 (nextn/MTP shape): nextn_predict_layers=1 with block_count=9
  (8 trunk + 1 MTP full-attn block carrying nextn.eh_proj/enorm/
  hnorm, optional embed_tokens/shared_head_*) validates with
  n_layer=8; nextn >= block_count, MTP block missing eh_proj, or
  nextn tensors on a trunk layer reject. MTP execution is out of
  scope (perf-mtp/s170); loader only fences the shape.
- H7 (untied + tokenizer fences): untied output.weight validates;
  tokenizer tokens longer than vocab, bos/eos >= vocab, wrong
  tokenizer model/pre reject (mirrors shipped qwen3 validator);
  absent tokenizer block still validates (s107 owns template diff).

Pass line: all cases in check.py behave as predicted, each reject
naming the offending key/tensor; any silent accept or crash
(traceback instead of Qwen35Error) fails the gate.

## Hypotheses checked (s106, `check.py`/`results.txt`) [VM t1]

11/11 cases pass, loadavg ~0.25. Synthetic zero-weight GGUFs built
in-memory (h=256, 8 trunk layers, interval 4); no download, no real
Qwen3.5 file read — contract remains converter/loader-derived.

- H1 held: fused hybrid accepts; recurrent=(1,1,1,0,1,1,1,0),
  key/value/conv dims 128/256/512, tied, sections (3,3,2,0).
  Transcription facts worth keeping: pre-FFN norm tensor is
  `blk.N.post_attention_norm.weight` (field attn_post_norm), full
  `attn_q` rows = 2*n_head*key_length (query+sigmoid gate), linear
  fused forms `attn_qkv_gate`/`ssm_beta_alpha` are the converter
  default (merged in conversion/qwen.py), `ssm_a` has no suffix,
  only bias in the trunk is `ssm_dt.bias`.
- H2 held, plus one extra accept beyond the hypothesis: separate
  linear forms accept, fused+separate on one layer rejects
  "ambiguous" (3 sub-cases); fused full-attn `attn_qkv` also
  accepts (llama.cpp create_tensor_qkv path), fused+separate full
  rejects. Biases beside fused qkv still reject as unexpected.
- H3 held: kind mismatches reject named (missing-tensor check fires
  before unexpected-tensor, so interval=1 on an ssm file names
  `missing tensor blk.0.attn_q`, not the extra ssm tensors — same
  verdict, different first name); interval=0 rejects in _u32;
  recurrent_layers overrides interval (all-linear 8-layer file
  accepts), wrong length rejects.
- H4 held: all 13 mutated + 4 deleted metadata cases reject named,
  incl. qwen35moe arch, sections sum != dimension_count/2, and
  ssm.inner_size != state_size*time_step_rank.
- H5 held with one correction: unknown qwen35.* keys (rope.scaling
  .type, sliding_window, expert_count, query_pre_attn_scalar),
  extras (ffn_norm, cls_out, blk.8), missing/wrong-dims, and
  Q8_0 norm/conv/matvec all reject named, zero silent accepts.
  Correction: the quantized-ne0-%256 shape-policy line is
  unreachable through gguf_ref, whose K-block format check rejects
  ne0%256!=0 first — kept as defence for a future Rattle parser,
  not a live gate. Type fence risk for the first real file:
  Q5_K/Q8_0/F16 matvec or F32 small projections (ssm_beta_alpha,
  attn_gate) in a real quant would reject here by design (kernel
  dispatch fence, like shipped qwen3); recheck against the real
  header before s108 rather than loosening blind.
- H6 held: nextn=1/block_count=9 accepts with n_layer=8; missing
  eh_proj, nextn>=block_count, nextn tensors on trunk, and a
  recurrent MTP layer all reject named.
- H7 held: untied output.weight accepts; tokens>vocab, eos>=vocab,
  wrong pre reject; absent tokenizer block accepts.

Gate verdict: PASS for the synthetic contract. Next steps this
unblocks: s108 trunk correctness can consume Qwen35Config +
layer_kinds; s320 hybrid layers get exact tensor names/shapes;
s114 Qwen4 loader can reuse the strictness pattern. Still gated:
any real Qwen3.5 GGUF (download authorisation), Rattle port of
this validator, and inference itself.
