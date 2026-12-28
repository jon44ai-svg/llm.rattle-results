# s114 — Qwen4 (qwen4exp) GGUF loader/validate + tokenizer (synthetic, NO download)

Jon explicit overnight 2026-12-28: **no Qwen4 download tonight**
(supersedes the 2026-12-27 download OK for this shift; s442 owns any
later download). Disjoint slice: this dir only. No kanban/STATUS/
shipped-engine edits, no inference, no real Qwen4 file read.

Deliverable: strict Python validator (`qwen4_validate.py`) over the
existing reference parser (`loader/gguf/gguf_ref.py`) + synthetic
GGUF builder/gate (`check.py`), mirroring the s106 qwen35 pattern, so
s320/s436 (hybrid layers), s115 (correctness/bench) and s442 inherit
an exact tested contract. A Rattle port follows the same contract.

Contract source (read locally, not downloaded): llama.cpp checkout
`src/models/qwen4exp.cpp` (load_arch_hparams/load_arch_tensors),
`src/llama-arch.cpp` (KV/tensor name tables), `conversion/qwen4exp.py`
+ `conversion/qwen.py` (merged tensors, PLE keys, tokenizer pre),
`src/llama-vocab.cpp` (pre types). Qwen4 != qwen35 with MoE: it adds
hyper-connections (HC) in place of every layer norm (no attn_norm /
post_attention_norm / output_norm), QSA indexer tensors on full-attn
layers, optional PLE n-gram hash embeddings on one linear layer, and
MoE + shared expert. 40 trunk layers = 35B-A3B, 48 = A3B (loader
type switch; validator stays metadata-driven, no hardcoded count).

## Hypotheses

Written and committed before building/running anything [VM t1].
Gate: `python3 -I loader-qwen4/check.py` (synthetic zero-weight
GGUFs in memory; verdict + named error asserted). Base geometry:
h=256, hc=4 (hc_dim=1024), hc_low_rank=64, 8 trunk layers interval 4
(L L L F L L L F), nq=4 nkv=2 d=64, rope_dim=16 sections [3,3,2,0],
ssm conv4/state64/n_k2/n_v4, experts=8 used=2, ffn_exp=shexp=256,
indexer heads=2 dim=64 top_k=128 compress_ratio=4 on full layers,
vocab=512, tokenizer pre=qwen4.

- H1 (coherent MoE hybrid accepts): base file validates; config
  echoes metadata, recurrent=(1,1,1,0,1,1,1,0), hc_dim=1024,
  key/value/conv dims 128/256/512, indexer_kpool=4, tied embeddings,
  quant types present reported. Why: shapes copied from
  load_arch_tensors; risk is transcription slip (esp. HC norm
  {h,hc}, down {hc_dim,hc_lr} vs up {hc_lr,hc_dim} orientation).
- H2 (merged XOR separate, never both): converter-merged forms
  (hc_*_down_inject, attn_qkv_gate, ssm_beta_alpha, ffn_gate_up_exps,
  full-attn attn_qkv) and separate forms each validate; merged+
  separate coexisting on one layer rejects "ambiguous" (llama.cpp
  silently ignores the separate tensors — strict loader must not).
- H3 (HC/indexer fences): hyper_connection.count <=1 (llama.cpp
  throws; count=1 has nothing to mix), low_rank=0/missing, indexer
  head_count/key_length/top_k zero or missing, compress_ratios
  mixed nonzero values, ratio=1, top_k % ratio != 0, ratio on a
  linear layer or 0 on a full layer (converter writes exactly that
  pattern), each reject named. Absent compress_ratios accepts with
  kpool=0 (loader: optional, dense QSA).
- H4 (metadata strictness): arch != "qwen4exp" (incl. qwen35moe,
  qwen3), missing/wrong-type/zero required keys (context/embedding/
  block/feed_forward/head counts/key_length, eps, rope freq_base/
  dimension_count/sections, ssm.*, expert_count/used), n_head not
  multiple of n_head_kv, expert_used > expert_count or =0 with
  experts present, value_length != key_length, partial-RoPE
  dimension_count odd/zero/>key_length, sections sum != dim/2,
  ssm.inner_size != state*time_step_rank, unknown qwen4exp.* keys
  (rope.scaling.*, sliding_window, hyper_connection.sinkhorn_*
  DeepSeek-V4 keys) all reject named — zero silent accepts.
- H5 (tensor set exactness): unexpected tensors reject named —
  qwen35 leftovers (attn_norm, post_attention_norm, output_norm,
  ffn_norm), dense ffn_gate beside experts, expert tensors in a
  dense (expert_count absent/0) file, indexer tensors on a linear
  layer, ssm tensors on a full layer, biases, cls_out/d2t, extra
  blk.N; missing/wrong-dims reject; type fence: matvec only
  Q4_K/Q5_K/Q6_K/Q8_0 (Jon's 4 quants Q4_K_M/Q5_K_M/Q6_K/Q8_0;
  config flags which still lack kernels: Q5_K s321, Q8_0 s322),
  norms/ssm small/HC norm F32, router ffn_gate_inp F32-or-quant,
  F16/BF16 matvec rejects.
- H6 (PLE optional module): coherent PLE (one linear layer,
  ngram=3, heads_per_ngram=2 -> 4 heads, u64 multipliers incl.
  >2^32 exact, non-overlapping head ranges, per_layer_token_embd
  rows >= range end, ple_* tensors on that layer only) validates;
  rejects: >1 PLE layer, PLE on full/nextn layer, ngram <2,
  heads=0, short multiplier/offset/vocab arrays, overlapping or
  zero-size head ranges, table rows too few, ple tensors without
  PLE keys (and vice versa), partial PLE key group. Absent PLE
  validates (converter emits no PLE keys when ple_layer_ids empty).
- H7 (nextn/MTP shape): nextn=1/block_count=9 (8 trunk + 1 full
  QSA MTP block with hc modules, nextn.eh_proj {2h,h}, enorm {h},
  hnorm {hc_dim} — not {h} as in qwen35 — nextn.hc_head_*) validates
  n_layer=8; nextn>=block_count, recurrent MTP layer, missing
  eh_proj/hc_head, nextn tensors on trunk reject. No MTP execution.
- H8 (tokenizer): pre="qwen4" (tiktoken, ignore_merges; vocab type
  QWEN35) and pre="qwen35" both accept and are reported distinctly
  (converter picks qwen4 iff tokenizer.json ignore_merges); pre=
  qwen2/other, model != gpt2, tokens > vocab or empty, bos/eos/ple
  eos >= vocab, merges present-but-not-strings reject; absent
  tokenizer block and absent merges (ignore_merges) accept.
  Tokenizer *encoding* itself is not implemented here — loader
  fences only; BPE/tiktoken encode is s115-adjacent work.

Pass line: every check.py case behaves as predicted, each reject
naming the offender; any silent accept or traceback fails the gate.

## Hypotheses checked (s114, `check.py`/`results.txt`) [VM t1]

53/53 cases pass, loadavg ~0.7. Synthetic zero-weight GGUFs built
in memory; **no Qwen4 download, no real file read** — contract
remains loader/converter-derived. One validator bug found by the
gate and fixed (PLE key group is 9 keys, counted 8); no hypothesis
needed editing.

- H1 held: fused MoE hybrid accepts, recurrent=(1,1,1,0,1,1,1,0),
  hc_dim=1024, key/value/conv 128/256/512, kpool=4, tied,
  quant_types=(Q4_K,Q6_K). Transcription facts: HC norm {h,hc},
  down {hc_dim,hc_lr} / up {hc_lr,hc_dim} / inject {hc_dim,hc},
  no attn_norm/post_attention_norm/output_norm anywhere, indexer
  tensors only on full layers, shared expert always beside MoE.
- H2 held: separate forms accept; all 5 merged+separate collisions
  (hc down_inject, attn_qkv_gate, ssm_beta_alpha, full attn_qkv,
  ffn_gate_up_exps) reject "ambiguous".
- H3 held: hc<=1, low_rank=0, indexer missing/zero, mixed/ratio=1/
  non-dividing/linear-layer/full-layer-zero/wrong-len compress
  ratios reject named; absent ratios accept with kpool=0. Note the
  ratio-pattern fence (0 on linear, ratio on full) is stricter than
  llama.cpp, which only checks one shared nonzero ratio — it is the
  converter's exact pattern; recheck on first real header (s442).
- H4 held: arch/metadata/rope/ssm/expert fences + unknown
  qwen4exp.* keys (rope.scaling, sinkhorn, sliding_window) reject;
  recurrent_layers overrides interval (all-linear accepts).
- H5 held: qwen35 norm leftovers, dense-beside-experts, indexer-on-
  linear, ssm-on-full, extra blk, bias all reject "unexpected";
  dense fallback accepts; Q5_K/Q8_0 matvec accepts but is flagged
  kernel_missing=(Q5_K,Q8_0) (s321/s322), F16 matvec and quantized
  HC norm reject. Type risk for first real file: F16/BF16 HC or
  indexer projections, F32 router (accepted), FP8 PLE table
  (accepted as I8 + optional F32 scale) — recheck, don't loosen blind.
- H6 held: coherent PLE accepts (ple_layer=1, 4 heads, 400 rows,
  >2^32 u64 multipliers exact through gguf_ref); >1 layer, full-
  layer PLE, ngram<2, overlapping/empty ranges, short arrays,
  partial key group, short table, ple tensors without keys and
  keys without tensors all reject named.
- H7 held: nextn=1/block_count=9 accepts n_layer=8 (hnorm {hc_dim},
  nextn.hc_head_* required); nextn>=block_count, missing eh_proj,
  trunk nextn tensor, hnorm {h} reject.
- H8 held: pre=qwen4 and pre=qwen35 accept and report distinctly;
  qwen2/other pre, non-gpt2 model, tokens>vocab, eos>=vocab,
  non-string merges reject; absent tokenizer/merges accept.
  Encoding (tiktoken ignore_merges vs BPE) is NOT implemented —
  fences only, as hypothesised.

Gate verdict: PASS for the synthetic contract. Unblocks: s442
(download+validate when Jon re-authorises; run this validator on
the real header first), s115 correctness (exact tensor map), s320/
s436 hybrid layers (HC/QSA/PLE shapes beside the delta-net core).
Still gated: any real Qwen4 GGUF tonight, Rattle port, inference,
tokenizer encoding.
