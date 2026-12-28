# arch-audit (s449): metadata-driven arch params, shipped engine

Audit of `engine-v19-kvauto/engine.rt` (shipped, s428) hardcoded
dims vs GGUF metadata, per CLAUDE rule 10 (dims/layers/heads/
rope/norms from GGUF; Qwen 3.5/3.8/4 later). Gate (row s449):
synthetic non-0.6B header runs or clean-rejects. No downloads,
no shipped-engine edits, no promotion. Synthetic GGUFs via
`fuzz-gguf/metadata_probes.py:build` (zero weights, 262-token
byte vocab) with coherent config changes and metadata-only
mutations; engine built to /tmp, `taskset -c 3`, `--ids 97
--gen 2` unless noted [VM t1]. Real Qwen3-1.7B GGUF exists
locally but is 1.1 GB vs ~0.88 GB MemAvailable at audit start:
not run (OOM risk to parallel workers); synthetic shapes cover
the dispatch/validation paths, not 1.7B numerics.

## Hypotheses

Written and committed before building/running anything [VM t1]:

- H1 (coherent non-0.6B runs): synthetic GGUFs whose metadata
  AND tensor directory agree on non-0.6B shapes all run rc=0
  and echo the mutated dims in the `config H= L= NQ= NKV= D=
  I= V=` line: h=512/L=2/ffn=768, group=1 (nq=nkv=2), group=4
  (nq=8,nkv=2,d=64), group=8 (nq=8,nkv=1,d=32), d=64, d=96
  (nq=8), d=256 (nq=2), ffn=512, L=4, untied `output.weight`.
  Why: `validate_qwen3` derives every expected tensor shape
  from Config (engine.rt:672-782), compute loops take cfg
  dims, `d!=128` falls back scalar (qk_norm_rope_kv:2748,
  attn dispatch `d==128` else scalar), group!=2 skips the
  pair-fused path. Risk spots: d=96 (rope half=48, SIMD rope
  needs half%16==0), d=256, group=8.
- H2 (incoherent metadata clean-rejects): mutating ONLY
  metadata (tensors stay base h=256/L=1/ffn=256/nq=2/nkv=1/
  d=128) clean-rejects rc=1 with a named `error:` for each of
  embedding_length=512, block_count=2, feed_forward_length=
  512, head_count=4, head_count_kv=2, key_length=64, and
  general.architecture=qwen3moe. No signal (rc<0), no
  timeout, no rc=0 silent-wrong. Why: expect_tensor exact
  dims + no-extras + arch string check.
- H3 (shape policy rejects, not crashes): coherent shapes
  violating the s299 K-block policy clean-reject naming
  "shape policy": h=128 (quantized ne0=128), ffn=384
  (ffn_down ne0=384), d=64 with nq=2 (attn_output ne0=128).
  These are GGUF-expressible but unsupported; the audit
  question is reject-vs-crash, and whether real Qwen3 dense
  dims (all ne0 multiples of 256) ever hit it.
- H4 (odd-but-valid runs): vocab=1000 and vocab=262 (embd
  rows not multiple of 64/32/16) run rc=0 via repack
  fallback (`rows%64` Q4 / `rows%32` Q6 eligibility,
  repack_one) and argmax scalar tail (vocab%16); changed
  eps=1e-5 / theta=10000 run rc=0 (metadata values, range-
  checked only); cap>context_length (context=4, gen=8)
  clean-rejects naming context_length.
- H5 (no silent-wrong on accepted files, within zero-weight
  limits): every rc=0 case's config line matches the file's
  metadata exactly; every incoherent case is rc=1. Zero
  weights cannot prove theta/eps/attn_scale numerics (ids
  are weight-independent), so those are audited by code path
  (attn_scale=1/sqrt(d) :7454, rope table from cfg.theta,
  cfg.eps threaded to norms), not by output.
- H6 (known-gap probe): `qwen3.rope.scaling.type="yarn"`
  appended WITHOUT scaling.factor is ACCEPTED rc=0 (only
  `.factor`, sliding_window, add_eos_token are in
  reject_unimplemented :700-702) — a silent-semantics gap
  for future Qwen variants, predicted here so it is a
  finding, not a surprise. Same prediction for an unknown
  semantic-looking key `qwen3.attention.query_pre_attn_scalar`
  (attn_scale is hardcoded 1/sqrt(d), key ignored).

## Static audit: hardcoded vs metadata (engine-v19-kvauto/engine.rt)

| Param | Source | Where / constraint |
|---|---|---|
| architecture | metadata, exact `"qwen3"` | :673; qwen2/qwen3moe/qwen35 reject |
| context_length | metadata req_u32 | cap<=context enforced :7295 |
| embedding_length h | metadata | tensor dims derived; ne0%256 policy |
| block_count L | metadata | per-layer tensor set derived |
| feed_forward_length | metadata | gate/up/down derived; ne0%256 |
| head_count / head_count_kv | metadata | nkv<=nq, nq%nkv==0; GQA grouping assumed contiguous `kv=j/group` |
| key_length d | metadata | even; value_length==d, rope.dimension_count==d if present (no partial RoPE, no v!=k) |
| rms eps | metadata f32 | range (0,1) only |
| rope freq_base theta | metadata f32 | range (0,1e30) only |
| vocab | tensor dims (token_embd ne1), not metadata | tokens len<=vocab; bos/eos<vocab |
| tied embeddings | tensor presence (no output.weight) | untied supported |
| bos/eos/add_bos | metadata optional | wrong-type rejects (s276) |
| tokenizer model/pre | metadata if present | must be gpt2/qwen2 |
| specials im_start/im_end/think/endoftext | by NAME lookup in vocab | find_special fails if absent (ChatML assumed) |
| tensor name set | HARDCODED Qwen3 dense | q/k-norm required, no biases, extras reject: MoE experts/router, hybrid linear-attn, rope_freqs all reject as unexpected/missing |
| tensor types | HARDCODED F32 norms, Q4_K/Q6_K matvec | Q5_K/Q8_0/F16 reject by name |
| quantized ne0 | HARDCODED %256==0 (s299) | h, ffn, nq*d all gated; implies can_batch always true for accepted files (:7567) |
| attn scale | HARDCODED 1/sqrt(d) | query_pre_attn_scalar metadata ignored |
| rope scaling / sliding window / add_eos | reject if present | but scaling.type alone not rejected (H6) |
| SIMD fast paths | d==128 attn/rope-fused, group==2 pair | scalar/generic fallbacks for other d/group |
| repack eligibility | rows%64 (Q4) / rows%32 (Q6), cols%256 | else retained-orig fallback, not reject |
| K-block format | 256 elems, 144B Q4_K / 210B Q6_K | format constants, not arch |
| unknown metadata keys | ignored | incl. semantic-looking ones (H6) |

Qwen4-readiness read (static): dense Qwen3-family size variants
(1.7B/4B/8B-class dims, all ne0%256, d=128) need no code change
if H1/H4 hold; MoE/hybrid (qwen3moe/qwen35 arch strings, expert
tensors, linear-attn layers, partial RoPE, rope scaling) all
clean-reject today rather than silently misrun — except the H6
ignored-key class.

## Hypotheses checked (s449, `check.py`/`results.txt`) [VM t1]

Engine built to /tmp/s449 (870,416 B, same size as s314 build,
one known simplify note), taskset -c 3, loadavg ~2.7 start.
26/26 cases as predicted, no signal, no timeout.

- H1 held: all 10 coherent non-0.6B shapes rc=0, config line
  echoes mutated dims exactly (h512/L2/ffn768, group 1/4/8,
  d 32/64/96/128/256, L4, untied tied=false). d=96 and d=256
  scalar-fallback paths run; group!=2 skips pair path cleanly.
- H2 held: all 7 metadata-only incoherent mutations rc=1
  named error (dims mismatch / missing blk.1 / arch string),
  zero silent accepts.
- H3 held: h=128, ffn=384, q_out=128 coherent shapes rc=1
  "shape policy: quantized ne0=N not a multiple of 256".
  Real Qwen3 dense dims never hit this (h/ffn/nq*d all
  %256 in 0.6B-32B class); it is a clean fence, not a crash.
- H4 held: vocab=1000/262 rc=0 (repack/argmax fallbacks),
  eps=1e-5/theta=10000 rc=0, cap>context rc=1 naming
  context_length.
- H5 held within stated limits: accepted config lines match
  metadata; incoherent never rc=0. Theta/eps/scale numerics
  not output-verified (zero weights) — code-path audit only.
  Real 1.7B not run (1.1 GB file vs ~0.88 GB MemAvailable);
  that remains the one unrun non-0.6B real-model check.
- H6 held (gap confirmed): rope.scaling.type="yarn" without
  factor and query_pre_attn_scalar=64 both silently accepted
  rc=0 and ignored. Finding for a future loader row: extend
  reject_unimplemented to scaling.type / query_pre_attn_scalar
  (and audit other semantic qwen3.* keys) before Qwen4 files
  arrive; today no shipped-model file carries them.

Gate verdict: PASS — synthetic non-0.6B headers run (coherent)
or clean-reject (incoherent/policy), never crash/silent-wrong,
except the H6 ignored-semantic-key class. Dense Qwen3 size
variants need no arch code change; MoE/hybrid/partial-RoPE/
scaling variants clean-reject by arch string / tensor set /
shape policy. Row done-parked: no shipped edits made; H6 fix
belongs to a loader row, not this audit.
