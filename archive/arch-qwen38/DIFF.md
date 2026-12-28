# Qwen3.8 arch diff vs Qwen3.5 (s109)

Source: local llama.cpp checkout `~/workspace/llama.cpp` HEAD
`2d190d496`, read-only, no fetch, no model download. Files:
`src/models/qwen35.cpp`, `src/models/qwen4exp.cpp`,
`src/llama-arch.cpp`, `conversion/qwen.py`,
`conversion/qwen4exp.py`. No real Qwen3.5/Qwen3.8 GGUF read — all
names/shapes converter/loader-derived. Gate: `check.py` in this
dir (synthetic inventories, exact set differences).

## 0. Identity: Qwen3.8 is arch `qwen4exp`, same as Qwen4

There is no `qwen38` GGUF arch string (`llama-arch.cpp:46-52`:
`qwen35`, `qwen35moe`, …, `qwen4exp`). The converter class for
example model `Qwen/Qwen3.8-Flash-Next` is `Qwen4ExpTextModel`,
`model_arch = QWEN4EXP`, registered for HF `Qwen4Exp*`/`Qwen4Moe*`/
`Qwen4*` classes (`conversion/qwen4exp.py:27-41`). Consequences:

- s109 (Qwen3.8 diff), s110 (Qwen3.8 loader) and s112/s114 (Qwen4)
  are one arch path. A loader must accept `general.architecture =
  "qwen4exp"` and branch on metadata, never on a `qwen38` string.
- Model type is inferred from trunk layer count: 48 layers =
  `LLM_TYPE_A3B` (comment: Qwen3.8 Flash Next), 40 = 35B-A3B
  (`qwen4exp.cpp` load_arch_hparams tail; `llama-model.h:137-141`).
  Qwen3.5 dense types: 24/32/64 layers (0.8B/2B/4B/9B/27B).
- Tokenizer pre-tokenizer may differ (`qwen4` vs `qwen35` when
  tiktoken `ignore_merges`, `conversion/qwen4exp.py:17-25`) — s110
  fence, not arch diff proper.

## 1. Shared trunk (inherited unchanged from Qwen3.5)

Converter docstring: "Shares the Qwen3.5 gated delta net and
interleaved mrope, and adds three things" (§2). Both loaders:

- Hybrid layers: linear (gated-delta-net) everywhere except every
  `full_attention_interval`-th layer (default 4):
  `is_recr[i] = i < n_layer && (i+1) % interval != 0`;
  `attention.recurrent_layers` array overrides. MTP layers are
  never recurrent. Keys `<arch>.full_attention_interval`,
  `<arch>.attention.recurrent_layers`.
- Partial interleaved M-RoPE: `rope.dimension_sections` (4 elems)
  required in both; converter defaults `[11,11,10,0]`
  (`conversion/qwen.py:746-758`), `rope.dimension_count` =
  head_dim × partial_rotary_factor (default 0.25).
- `ssm.{conv_kernel,inner_size,state_size,time_step_rank,
  group_count}` required in both; same derived dims
  (key_dim = state×group, value_dim = state×rank,
  conv_dim = 2·key_dim + value_dim).
- Linear-layer tensors identical names/shapes: fused
  `attn_qkv_gate.weight` [h, 2·key+2·value] (or separate
  `attn_qkv`+`attn_gate`), `ssm_conv1d.weight`, `ssm_dt.bias`,
  `ssm_a` (no suffix), fused `ssm_beta_alpha.weight` (or separate
  `ssm_beta`/`ssm_alpha`), `ssm_norm.weight`, `ssm_out.weight`.
  Converter merges are the same `_SHARED_INPUT_MERGES` entries.
- Full-attention tensors identical: `attn_q` rows =
  2·n_head·key_length ([q|sigmoid-gate] interleaved per head),
  `attn_k`, `attn_v`, `attn_output`, `attn_q_norm`, `attn_k_norm`.
- `token_embd.weight`, optional untied `output.weight` (tied
  fallback), `attention.layer_norm_rms_epsilon`, common
  context/embedding/block/feed-forward/head keys (arch prefix
  changes `qwen35.` → `qwen4exp.`).
- Norm gammas stored +1 by converter (zero-centred), except
  `linear_attn.norm` (`conversion/qwen.py:483-484`); `ssm_a` stored
  as `-exp(A_log)`. See §5 for the grown +1 set.

Synthetic check: 79 shared tensors at h=256/8 layers, shapes
identical; only-norms-removed and nothing-else-added both exact.

## 2. The three additions

### 2a. Hyper-connections replace every layer norm

Removed: `blk.N.attn_norm`, `blk.N.post_attention_norm` (the
pre-FFN norm), `output_norm`. Added per layer, two HC modules
(before token mixer, before FFN), each:

| tensor | shape (ggml ne) |
|---|---|
| `blk.N.hc_{attn,ffn}_norm.weight` | [h, hc] |
| `blk.N.hc_{attn,ffn}_up.weight` | [hc_lowrank, hc·h] |
| `blk.N.hc_{attn,ffn}_down_inject.weight` | [hc·h, hc_lowrank+hc] merged, or separate `_down` [hc·h, hc_lowrank] + `_inject` [hc·h, hc] |

Plus head module replacing `output_norm`: `output_hc_norm.weight`
[h,hc], `output_hc_down.weight` [hc·h, hc_lowrank],
`output_hc_up.weight` [hc_lowrank, hc·h].

Keys: `qwen4exp.hyper_connection.count` (required, must be > 1)
and `.hyper_connection.low_rank` (required, nonzero; qwen4exp-
specific — DeepSeek-V4 HC leaves it absent/full-rank).

Semantics: residual is hc parallel streams [h, hc, T], initialised
as hc copies of the embedding. Per module: grouped RMSNorm over
each stream × [h,hc] gamma → flatten hc·h → down (÷hc) → silu →
up = per-stream sigmoid gate; mixed input = mean over streams of
gated normed streams; inject = separate (or merged-tail) projection
giving [hc,T] scatter weights; block output is added back as
`residual + 2·sigmoid(inject) · block_out` per stream. Engine
impact: residual state ×hc, two extra low-rank matvec pairs per
layer, no plain residual add anywhere (incl. final head mix).

### 2b. QSA sparse attention (indexer) on full-attention layers

Added per full-attention layer only (never linear layers):
`blk.N.indexer.q_proj.weight` [h, indexer_heads·indexer_dim],
`indexer.k_proj.weight` [h, indexer_dim],
`indexer.q_norm.weight` / `k_norm.weight` [indexer_dim].
Converter splits one HF `index_qk_proj` into q/k.

Keys (required, nonzero): `attention.indexer.head_count`,
`.key_length`, `.top_k`; plus `attention.compress_ratios`
per-layer array (0 on linear layers, ratio on full + MTP layers;
converter writes it from layer_types). Loader invariants: all
nonzero ratios equal (one kpool for the model), ratio > 1 and
divides top_k. Semantics: indexer keys pooled in blocks of
compress_ratio consecutive cells; a block scored by its pooled
(mean, normed, RoPE-to-first-member) key; attention runs over
top-(top_k/ratio) blocks plus the always-kept incomplete tail.
Needs a third cache (indexer KV, cell-for-cell with attention KV)
beside KV + recurrent state — `llama_memory_hybrid_idx`.

### 2c. PLE n-gram hash embeddings on exactly one linear layer

Optional as a group: no `ple.layers` key ⇒ no PLE keys/tensors at
all (converter omits rather than zeroing; MTP-only files carry
none). When present, exactly one layer (loader throws on >1; the
layer must be linear-attention, since PLE conv history lives in
the recurrent cache):

- Global: `per_layer_token_embd.weight` [ple_dim, n_rows] gather
  table (lazy-loaded; converter concatenates checkpoint shards,
  table can exceed 100 GB in HF form), optional
  `per_layer_token_embd.scale` [1] F32 when the table keeps FP8
  bytes.
- On the PLE layer: `ple_key.weight` [h, hc·h],
  `ple_value.weight` [h, h], `ple_norm_{key,query,conv}.weight`
  [h, hc], `ple_conv1d.weight` [ple_conv_kernel, 1, hc·h].
  Applied to the HC residual before that layer's attn HC mix.
- Keys: `ple.layers` (0-based in GGUF; HF config is 1-based),
  `ple.ngram_size`, `ple.heads_per_ngram`, `ple.conv_kernel`,
  `ple.eos_token_id` (hash window resets on EOS; primary = last
  if HF list), optional `ple.image_token_id` (placeholder for
  image positions in embeddings-only batches),
  `embedding_length_per_layer_input` (= ple_dim), and int64 hash
  constants as KV arrays (not tensors — 1-D tensors would force
  F32 and round 45-bit multipliers): `ple.layer_multipliers`
  (≥ ngram_size), `ple.head_offsets`, `ple.head_vocab_sizes`
  (≥ ple_n_heads = (ngram_size−1)·heads_per_ngram). Row for head
  = hash(ngram) % vocab_size + offset; hash is host-side
  (int64/xor). Loader validates ranges fit int32, don't overlap,
  and table rows ≥ max(offset+vocab).

## 3. One numerical trunk change (invisible to a loader)

Gated-delta-net output gate: Qwen3.5 `silu(gate)`, Qwen3.8/
qwen4exp `sigmoid(gate)` — "the one numerical difference from
Qwen3.5's GDN" (`qwen4exp.cpp` build_norm_gated vs
`qwen35.cpp:302-308`). Same tensors, same shapes: only the arch
string selects it. s111 must not reuse the Qwen3.5 gate; a
validator cannot detect a wrong-gate file.

## 4. Dense/MoE unification

Qwen3.5 splits `qwen35` (dense) / `qwen35moe`; `qwen4exp` is one
arch, FFN selected by `expert_count` metadata: 0 ⇒ dense
`ffn_gate/up/down`; >0 ⇒ MoE `ffn_gate_inp`, `ffn_gate_up_exps`
(or separate gate/up exps), `ffn_down_exps`, shared expert
`ffn_gate_shexp`/`ffn_up_shexp`/`ffn_down_shexp` gated by
`ffn_gate_inp_shexp` [h] sigmoid (softmax top-k routing,
renormalised). Optional keys `expert_feed_forward_length`
(scalar or per-layer array), `expert_shared_feed_forward_length`
(defaults: n_ff/n_expert_used, n_ff). Flash-Next's A3B type
implies the MoE branch, but that is a model fact — s110 must
accept both branches under `qwen4exp`.

## 5. MTP/nextn delta and converter deltas

- MTP block = one full-attention QSA layer (HC modules + indexer
  present, FFN branch as trunk) after the trunk; fed per HC
  stream by `nextn.eh_proj` [2h, h] (converter concatenates HF
  `fc_embedding`+`fc_hidden`), `nextn.enorm` [h] unchanged,
  `nextn.hnorm` widened [h] → [hc·h] (one RMS over whole HC
  residual), plus `nextn.hc_head_{norm,down,up}` mirroring the
  trunk head module.
- Dropped vs Qwen3.5: `nextn.embed_tokens`,
  `nextn.shared_head_head/norm`, `d2t` draft-vocab trim,
  `cls_out`/`cls_out_b` — none loaded by qwen4exp; a strict
  s110 validator should reject them as unexpected.
- +1 gamma set grows: inherited `*norm.weight` rule plus explicit
  `ple.norm_{key,query,conv}` and `indexer.{q,k}_layernorm`
  (`conversion/qwen4exp.py` modify_tensors), HC gammas folded
  (1+w) per graph comment. PLE conv squeezed; FP8 PLE shards keep
  bytes + scalar scale.

## 6. Loader strictness deltas (for s110)

Qwen3.5's loader is bare `get_key` (no validation); qwen4exp
throws `std::runtime_error` (catchable, not assert) on: hc count
≤1; zero ssm_*/indexer_*/hc_low_rank/full_attention_interval;
mixed QSA ratios; ratio 1 or ∤ top_k; >1 PLE layer; PLE layer
out of range or non-linear; ple ngram_size ∉ [2, max] or head
count 0/>max; hash-constant arrays too short; PLE head ranges
zero/overlapping/>int32; PLE table rows < head ranges require;
non-F32 `per_layer_token_embd.scale`. Mirror this list in s110,
not s106's Qwen3.5 list. Still unknown until a real file header
is authorised: actual hc/lowrank/indexer/PLE values, quant types
per tensor, whether Flash-Next ships PLE + MTP in the same file.
