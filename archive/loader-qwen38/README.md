# s110 — Qwen3.8 GGUF loader/validate support (synthetic, no download)

Disjoint slice: this dir only. No kanban/STATUS/shipped-engine edits,
no Qwen3.8 download (gated; Jon explicit NO download overnight), no
inference. Deliverable is a strict Python validator
(`qwen38_validate.py`) over the existing reference GGUF parser
(`loader/gguf/gguf_ref.py`), plus a synthetic GGUF builder and gate
(`check.py`), mirroring the s106 qwen35 slice so s111 (correctness)
inherits an exact, tested contract. A Rattle port follows the same
contract later; this slice does not claim engine support. s114 owns
the Qwen4 loader/tokenizer row — same GGUF arch (below), different
dir/row; nothing here edits its files.

Contract source (read locally, not downloaded): local llama.cpp
checkout `conversion/qwen4exp.py` (registered HF classes
Qwen4Exp*/Qwen4Moe*/Qwen4*, example `Qwen/Qwen3.8-Flash-Next` — so
Qwen3.8's GGUF arch string is **`qwen4exp`**, there is no `qwen38`
arch), `src/models/qwen4exp.cpp` (load_arch_hparams/load_arch_tensors),
`src/llama-arch.cpp` (key/tensor name tables), `conversion/qwen.py`
(inherited Qwen3.5 gated-delta-net + interleaved M-RoPE, default
sections [11,11,10,0]), plus s112 kanban summary. No real Qwen3.8
GGUF was read, so every name/shape below is converter/loader-derived,
not observed in a file.

What Qwen3.8 adds over Qwen3.5 (qwen4exp.py docstring): hyper-
connections (HC) in place of every layer norm, QSA sparse attention
(indexer) on the full-attention layers, and PLE n-gram hash
embeddings on a single layer. Loader branches: dense FFN when
expert_count is 0/absent, else MoE + shared expert; MTP block is one
full-attention QSA block after the trunk.

## Hypotheses

Written and committed before building/running anything [VM t1].
Gate: `python3 -I loader-qwen38/check.py` (synthetic GGUFs built
in-memory, zero weights; validator verdict + named error asserted).
Base geometry: h=256, 8 trunk layers, interval 4 (full = 3,7),
ffn=512, nq=4/nkv=2/d=64, rope_dim=16 sections [3,3,2,0],
ssm conv4/state64/n_k2/n_v4/inner256, hc=2 (hc_dim=512),
hc_low_rank=256, indexer 2 heads x 64, top_k=8, compress_ratios
0 on linear / 4 on full, MoE 4 experts used 2, ff_exp=ff_shexp=256,
PLE on layer 0, vocab=512.

- H1 (coherent MoE+PLE accepts): a synthetic qwen4exp GGUF with the
  base geometry, fused merges everywhere the converter writes them
  (hc_*_down_inject, attn_qkv_gate, ssm_beta_alpha, ffn_gate_up_exps),
  HC tensors instead of norms (no output_norm/attn_norm/
  post_attention_norm), indexer q/k proj+norms only on full layers,
  PLE tensors only on layer 0 + per_layer_token_embd table,
  tied embeddings, validates and returns a config echoing metadata
  exactly: recurrent [L,L,L,F,L,L,L,F], hc_dim=512, indexer_kpool=4,
  ple layer 0 with 4 hash heads, expert counts. Why: shapes copied
  from load_arch_tensors; risk is a transcription slip.
- H2 (separate forms accept, mixed forms reject): replacing every
  fused merge with its separate pair (hc down+inject, attn_qkv+
  attn_gate, ssm_beta+ssm_alpha, ffn_gate_exps+ffn_up_exps, full
  attn_qkv fused instead of q/k/v) also validates (llama.cpp
  fallback paths); fused+separate coexisting on one layer rejects
  as ambiguous for each merge family (llama.cpp silently ignores
  the separate tensors — strict loader must not).
- H3 (dense branch): expert_count absent/0 with dense ffn_gate/up/
  down validates with n_expert=0; expert tensors in a dense file,
  dense FFN tensors in a MoE file, expert_used_count > expert_count
  or =0 with experts present, and expert keys (used/ff) set while
  dense each reject named. expert_feed_forward_length as a
  per-layer array of length block_count also accepts (get_key_or_arr).
- H4 (HC/indexer metadata strictness): arch != "qwen4exp" (incl.
  "qwen38", "qwen35"), hyper_connection.count <= 1 (loader throws:
  nothing to mix), low_rank 0/missing, indexer head_count/key_length/
  top_k 0/missing, compress_ratios wrong length, nonzero on a linear
  layer, 0 on a full layer, two different nonzero ratios, ratio=1,
  and top_k % ratio != 0 each reject named; compress_ratios absent
  accepts with kpool=0 (llama.cpp optional; converter always writes
  it, so absent = hand-made/older file, still unambiguous).
- H5 (PLE fences): ple.layers with != 1 entry, PLE layer out of
  range, on a full-attention layer, or on the MTP block, partial PLE
  key group (layers present but ngram_size/heads_per_ngram/
  conv_kernel/eos/embedding_length_per_layer_input missing), PLE
  keys present with no ple.layers, ngram_size <2 or >8
  (LLAMA_MAX_PLE_NGRAM), (ngram-1)*heads_per_ngram =0 or >64
  (LLAMA_MAX_PLE_HEADS), hash-constant arrays shorter than
  ngram_size / n_heads, overlapping head row ranges, zero
  head_vocab_size, per_layer_token_embd rows fewer than
  max(offset+size) or wrong head_dim, PLE tensors on a non-PLE
  layer, and missing PLE tensors on the PLE layer each reject
  named. Optional per_layer_token_embd.scale (F32, 1 elem) accepts;
  non-F32 scale rejects (loader throws). Why: loader throws on
  each of these or would silently mis-gather hash rows.
- H6 (inherited hybrid strictness, as s106): missing/wrong-type/
  zero required keys (context/embedding/block/feed_forward/head
  counts/key_length, eps, rope.freq_base, rope.dimension_count,
  rope.dimension_sections, ssm.*), n_head not a multiple of
  n_head_kv, value_length != key_length, partial-RoPE
  dimension_count odd/zero/>key_length, sections not 4 elems or
  sum != dimension_count/2, ssm.inner_size != state_size*
  time_step_rank, full_attention_interval=0, recurrent_layers
  wrong length / recurrent MTP layer, and layer-kind tensor
  mismatches (indexer or attn_q set on a linear layer, ssm set on
  a full layer) each reject named; recurrent_layers present and
  coherent overrides the interval rule.
- H7 (no silent semantics / type fence): unknown `qwen4exp.*` keys
  (rope.scaling.*, sliding_window, hyper_connection.sinkhorn_* /
  epsilon / single_pass — DeepSeek-V4 HC keys this loader never
  reads), unexpected tensors (output_norm, attn_norm,
  post_attention_norm, ffn_norm, biases other than ssm_dt.bias,
  cls_out, extra blk.N), missing tensors, wrong dims, and
  unsupported ggml types reject named — zero accepts. Type fence:
  norms/HC-norms/ssm small tensors F32; big matvec Q4_K/Q6_K;
  small projections (hc down/inject/up, indexer proj, ssm_beta/
  alpha, attn_gate, ffn_gate_inp) F32 or Q4_K/Q6_K, since a real
  quant plausibly keeps hc_low_rank-sized tensors unquantized
  (ne0 need not be %256); Q8_0/F16 anywhere rejects by design
  (kernel dispatch fence, like s106) and is a recheck item against
  the first real header, not a silent loosening.
- H8 (nextn/MTP shape): nextn_predict_layers=1 with block_count=9
  validates with n_layer=8; MTP block is full-attention + indexer +
  HC + MoE/dense like a trunk full layer plus nextn.eh_proj
  (2h,h), enorm (h), hnorm (**hc_dim**, one RMS over the whole HC
  residual — differs from qwen35's h), nextn.hc_head_norm/down/up;
  nextn >= block_count, MTP missing eh_proj/hc_head_*, hnorm
  shaped (h) instead of (hc_dim), and nextn tensors on a trunk
  layer reject. MTP execution out of scope; loader fences shape.
- H9 (tokenizer fences): untied output.weight validates;
  tokenizer pre "qwen4" (tiktoken/ignore_merges) and "qwen35"
  (hash-only fallback) both accept per converter
  _get_qwen4_vocab_base_pre, pre "qwen2"/other rejects; tokens
  longer than vocab, bos/eos >= vocab, wrong tokenizer model
  reject; absent tokenizer block still validates.

Pass line: all cases in check.py behave as predicted, each reject
naming the offending key/tensor; any silent accept or crash
(traceback instead of Qwen38Error) fails the gate.

## Hypotheses checked (s110, `check.py`/`results.txt`) [VM t1]

11/11 cases pass, loadavg ~0.8. Synthetic zero-weight GGUFs built
in-memory (base geometry above); no download, no real Qwen3.8 file
read — contract remains converter/loader-derived.

- H1 held: fused MoE+PLE hybrid accepts; recurrent=(1,1,1,0,1,1,1,0),
  hc_dim=512, kpool=4, ple layer 0 / 4 hash heads / 400 table rows,
  tied. Transcription facts worth keeping: arch string is
  `qwen4exp` (no `qwen38` arch exists), there is no output_norm or
  per-layer norm at all (HC norm/down_inject/up per module, output
  HC head), indexer tensors are `blk.N.indexer.{q,k}_proj/q_norm/
  k_norm` on full layers only, PLE table is
  `per_layer_token_embd.weight` [ple_head_dim, rows].
- H2 held, plus ALLOW_RESHAPE forms: all five merge families accept
  separate and reject fused+separate as ambiguous; HC/PLE norms
  accept flat (hc_dim,) as well as (h,hc), ple_conv1d accepts
  (kernel,hc_dim) as well as (kernel,1,hc_dim).
- H3 held: dense accepts with n_expert=0; crossovers and incoherent
  expert keys reject named; expert_ff per-layer array accepts,
  wrong length rejects. Extra beyond hypothesis: absent
  expert_feed_forward_length / expert_shared_feed_forward_length
  accept with loader defaults (n_ff/n_expert_used, n_ff) echoed in
  config, matching load_arch_tensors rather than inventing strictness
  the loader does not have.
- H4 held: arch qwen38/qwen35, hc count <=1, low_rank/indexer
  zero-or-missing, and all six compress-ratio incoherences reject
  named; absent compress_ratios accepts with kpool=0.
- H5 held: all 11 metadata mutations + partial group + table
  rows/head_dim/scale-type + PLE tensors on wrong/missing layer
  reject named; optional F32 scale and ple.image_token_id accept;
  no-PLE file accepts with ple_layer=-1. Stricter than llama.cpp in
  one place, deliberately: hash-constant arrays must be exactly
  ngram_size/n_heads long (loader accepts longer and ignores the
  tail — silent semantics); 45-bit multipliers round-trip as exact
  u64 ints in the synthetic file.
- H6 held: inherited qwen35 strictness rejects named; indexer on a
  linear layer rejects unexpected, missing indexer norm on a full
  layer rejects missing; recurrent_layers overrides interval.
- H7 held: unknown qwen4exp.* keys (incl. DeepSeek-V4 HC keys),
  norm tensors from qwen35, extras, missing/wrong-dims, and Q8_0 in
  every type class reject named, zero silent accepts. Type-fence
  risk for the first real file (recheck, don't loosen blind):
  Q5_K/Q8_0/F16 matvec, F16 HC norms, or an FP8 PLE table
  (per_layer_token_embd.scale present implies FP8 bytes, whose ggml
  type id gguf_ref does not know — such a file rejects at the
  format layer today) would all reject here by design.
- H8 held: nextn=1/block_count=9 accepts with n_layer=8; missing
  eh_proj/hc_head_up, hnorm shaped (h) instead of (hc_dim),
  nextn>=block_count, nextn tensors on trunk, recurrent MTP all
  reject named.
- H9 held: untied accepts; pre qwen4 and qwen35 accept, qwen2
  rejects (differs from qwen35's qwen2 — converter
  _get_qwen4_vocab_base_pre); tokens/eos fences reject; absent
  tokenizer block accepts.

Gate verdict: PASS for the synthetic contract. Next steps this
unblocks: s111 correctness can consume Qwen38Config + layer kinds;
s109 arch diff gets exact names/shapes to diff against; s114 Qwen4
loader shares this arch, so its real-file header check should
reconcile the type-fence risks above (FP8 PLE table first). Still
gated: any real Qwen3.8 GGUF (download authorisation), Rattle port
of this validator, and inference itself.
