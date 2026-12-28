# s115 — Qwen4 correctness + QA + bench on a synthetic model (NO download)

Row: "Qwen4 correctness vs llama.cpp + QA + bench tok/s", group
"Qwen4 support (priority)". Jon overnight 2026-12-28: go ahead,
**no Qwen4 download**. So the real-file half (logits vs llama.cpp,
knowledge QA, tok/s on 35B-A3B in Q4_K_M/Q5_K_M/Q6_K/Q8_0) stays
gated on a later authorised download; this slice builds the
synthetic half that must exist before that file arrives: a tiny
deterministic qwen4exp trunk model implementing the full forward
semantics, a QA/regression harness over it, and a bench + analytic
bytes/token model for the four quants. Disjoint dir
`qwen4-synth-s115/` only; no kanban/STATUS/shipped-engine edits.

Semantics source (read locally, nothing downloaded): llama.cpp
checkout `src/models/qwen4exp.cpp` + `delta-net-base.cpp` +
ggml-cpu gated-delta-net op, cross-checked against s112 DIFF,
s113 `kernels-moe/` (routing), s114 `loader-qwen4/` (tensor
contract), s436 `hybrid-s436/` (delta-net oracle). Where qwen4exp
differs from Qwen3.5, this model follows qwen4exp:

- Hyper-connections replace every layer norm: residual is
  [hc, hidden]; per sub-block, grouped RMSNorm over each stream
  (weight [hidden, hc]), low-rank down (scaled 1/hc) + SiLU + up
  gives a sigmoid gate per stream/element; mixed input =
  mean over streams of sigmoid(gate)*normed stream. Combine:
  residual += 2*sigmoid(inject) * block_out per stream (inject
  from the same normed residual, scaled 1/hc). Final head mixer
  is the output norm; there is no output_norm. Embedding is
  repeated into all hc streams at entry.
- Linear layers (interval 4: L L L F): gated delta net as s436,
  except the output gate is **sigmoid(z)**, not Qwen3.5's SiLU(z)
  (`build_norm_gated` in qwen4exp.cpp). v-head h reads k/q head
  h % nk (ggml op: `iq1 = iv1 % neq1`); q output scaled
  1/sqrt(d_state) after the delta update; ssm_a already
  -exp(A_log); beta = sigmoid; decay g = ssm_a*softplus(alpha+dt).
- Full layers: Q projection doubled per head (q | gate), Q/K
  RMSNorm, partial interleaved M-RoPE (text: t=h=w=pos), GQA,
  sigmoid(gate) on attention output, then wo. QSA indexer:
  raw indexer keys cached per token; a block of compress_ratio
  consecutive tokens is scored by one pooled key = RMSNorm(mean
  of raw keys) rotated (M-RoPE) to the block's first position;
  score = sum over indexer heads of relu(q_h . pooled) /
  sqrt(idx_dim), q RMSNormed + rotated; keep top
  indexer_top_k/compress_ratio blocks plus the incomplete tail;
  attention runs over kept cells only. No ratio = dense.
- PLE on one linear layer: n-gram hash rows
  (mixed_n = XOR_j ctx[j]*mult[j] in u64, row = mixed %
  vocab[h] + offset[h], EOS/missing predecessor resets the
  window), gather head_dim*n_heads, key/value projections,
  grouped norms, per-stream gate sigmoid(sign(s)*sqrt(|s|)) with
  s = key.query/sqrt(hidden), gated value broadcast over streams,
  grouped norm, depthwise causal conv dilated by ngram size +
  SiLU, residual += gated + conv_out. Applied before the layer's
  attn HC mix.
- FFN: MoE softmax top-k renormalised (s113 semantics) + shared
  expert scaled by sigmoid(shared gate logit), SwiGLU experts.
- Tied output head over the synthetic vocab. No MTP/nextn
  execution (s114 validated its shape only), no tokenizer
  encoding (token ids in/out; s114 fences), no quantised weight
  execution here (s113 proved dequant/dispatch; quant enters
  this slice only in the analytic bench model).

Geometry (synthetic, metadata-style config, nothing hardcoded to
35B): hidden=64, hc=4, hc_low_rank=16, layers=4 (L L L F, PLE on
layer 1), n_head=4, n_head_kv=2, head_dim=32, rope_dim=16
sections [3,3,2,0], ssm nk=2 nv=4 d_state=16 conv_k=4,
experts E=8 k=2 inter=64, shared inter=64, indexer heads=2
idx_dim=32 top_k=8 compress_ratio=2, PLE ngram=3 heads_per=2
head_dim=16 conv_k=3, vocab=128. Weights: seeded Gaussian,
fan-in scaled, generated in `model.py`; identical every run.

Deliverables: `model.py` (forward + state + greedy generate),
`check.py` (correctness gate), `qa.py` + `qa_fixture.json`
(synthetic QA/regression harness), `bench.py` (measured tiny-model
pp/tg + analytic quant bytes/token roofline), `results.txt`.

## Hypotheses

Written and committed before building/running anything in this
dir (CLAUDE rule 12). All measured numbers [VM t1], single-thread
CPython f64 unless stated. This is a correctness oracle + harness,
not a speed claim about any engine.

- H1 (chunked == single-shot, bitwise): feeding a 37-token prompt
  in chunks (1/7/29 split, snapshot+restore of the full state
  between chunks) gives bitwise-identical logits at every
  position and identical final state vs single-shot [VM t1],
  because carried state (per linear layer: conv window +
  recurrent S; per full layer: KV + raw indexer keys; PLE: token
  history + dilated-conv history; position) is complete. Any
  diff names a missing piece of state — the exact bug class
  prefix/session reuse would hit on the real model.
- H2 (causality): changing tokens after position p leaves logits
  at positions <= p bitwise unchanged, and changing token p
  changes logits at p (max abs diff > 1e-6) [VM t1]. QSA pooling
  is the risk: a block must only become visible at its last
  member, and the tail must not leak future cells.
- H3 (QSA sparse == dense when selection covers): with
  indexer_top_k >= context, sparse-path logits are bitwise equal
  to the dense path (same cells, same order) [VM t1]; with
  top_k=8, ratio=2 at ctx=37, kept cells per query <= 8+1 and
  logits differ from dense (max abs > 1e-9), i.e. selection
  actually drops cells. Indexer scores recomputed independently
  in check.py (pooled key, rectified head sum) match the model's
  selection set exactly.
- H4 (component oracles): HC mix/combine, MoE routing+shared
  gate, and PLE hash rows recomputed from the spec formulas in
  check.py (not via model internals) match the model to < 1e-12
  abs [VM t1]; PLE EOS reset: a prompt with EOS in the window
  hashes identically to the same prompt truncated at that EOS.
  Zero-inject HC combine reduces to plain residual add per
  stream (2*sigmoid(0)=1) exactly.
- H5 (synthetic QA harness): greedy generation (temp 0) from 6
  fixed token-id prompts, 16 tokens each, is deterministic across
  two runs (identical gen ids + gen_sha) and matches the committed
  `qa_fixture.json` regression fixture 6/6 [VM t1]. This is a
  regression/determinism QA, NOT knowledge QA — synthetic random
  weights know nothing; the harness (prompt -> greedy ids ->
  exact/substring score -> gen_sha) is what transfers to the real
  file. Substring scorer unit cases (case-insensitive any-of,
  regex) pass.
- H6 (bench, measured tiny model): decode tok/s and prefill tok/s
  at the geometry above are within 2x of each other [VM t1]
  (per-token work is identical; prefill here is sequential steps,
  no matmat), and routed MoE (k=2 of E=8) decode is >= 1.5x
  faster than dense-all-experts decode at the same geometry
  (expert matvecs are the largest per-token term; ratio bounded
  by non-expert work). Absolute tok/s is CPython-oracle speed,
  quoted only with that label.
- H7 (analytic quant bench model): active bytes/token for an
  A3B-class model (3.0e9 active params, labelled assumption from
  the name, not measured geometry) at Q4_K_M/Q5_K_M/Q6_K/Q8_0
  effective bpw (4.5/5.5/6.5/8.5 incl. block scales, labelled
  approximations) gives a bandwidth roofline tok/s =
  BW / bytes-per-token; the four quants order Q4>Q5>Q6>Q8 and
  Q8_0 roofline is 0.45-0.60x Q4_K_M at any BW [arithmetic, no
  machine]. KV+state bytes/token from the synthetic config
  formula match a direct count of allocated state elements.
  These are projections to sanity-check the first real bench,
  not predictions: real active params, expert residency and
  kernel efficiency move them.
- H8 (guards): malformed configs reject named, no silent run:
  hc<=1, expert_used>expert_count or 0, n_head % n_head_kv != 0,
  rope sections sum != rope_dim/2, indexer_top_k %
  compress_ratio != 0, PLE layer not linear, token id >= vocab
  [VM t1].

Pass line: every check.py/qa.py case behaves as predicted; any
silent accept, traceback, or bitwise diff where equality is
hypothesised fails the gate.

## Hypotheses checked

Run: `check.py` + `qa.py` + `bench.py`, raw output `results.txt`
[VM t1], loadavg ~1.4. 25/25 check cases PASS, QA 6/6 fixture,
scorer 6/6. **No Qwen4 download, no real file read** — semantics
are llama.cpp-source-derived; per-layer agreement with llama.cpp
on a real file remains the gated half of s115. One design change
during the run (not a hypothesis edit): synthetic weight scales
(small tied embd, 4x block-output projections) so greedy paths
are non-degenerate — at fan-in scales gen collapsed to a repeated
token and the QA fixture would have been insensitive.

| # | Predicted | Measured [VM t1] | Verdict | What it changes |
|---|---|---|---|---|
| H1 | chunked+snapshot == single-shot bitwise, state identical | maxdiff 0.0 over 37 positions, final state equal | held | Carried state is complete: conv window + recurrent S + KV + raw indexer keys + PLE token/conv history + pos. Prefix reuse on Qwen4 must snapshot all of it |
| H2 | future change: past logits bitwise; own logits move >1e-6 | past maxdiff 0.0; at p maxdiff 1.64 | held | QSA block visibility (last member) + tail do not leak future cells |
| H3 | covering top_k == dense bitwise; top_k=8 drops cells, differs; selection oracle exact | covering maxdiff 0.0; sparse maxdiff 0.379, kept 9 cells (blocks 4,9,10,17 + tail 36); independent score/selection recomputation exact | held | Sparse path is a pure cell subset of dense; indexer scoring formula (pooled RMSNorm+RoPE, rectified head sum /sqrt(idx_dim)) pinned |
| H4 | HC/MoE/PLE oracles <1e-12; EOS reset; zero-inject = residual | HC d=0, MoE d=0 (sel 7,6), PLE rows [30,106,288,413] exact, EOS/truncated equal, zero-inject exact, rope tail bitwise | held | Component formulas match spec recomputation; note oracles share the spec reading, so a misreading of qwen4exp.cpp would pass both — real-file logits are the only cure |
| H5 | greedy QA deterministic, fixture 6/6, scorer cases pass | deterministic across fresh seeded models, fixture 6/6, scorer 6/6, gen_sha e.g. 1962f0bfe2c6 | held | Harness ready for real file; synthetic QA is regression only, labelled as such everywhere |
| H6 | pp/tg within 2x; routed >=1.5x dense-all | pp 63.9 tok/s, tg 64.4 tok/s (ratio 0.99; an earlier contended run 43.3/70.4, ratio 1.63 — absolutes are load-sensitive CPython); routed 65.3 vs dense 39.4 tok/s = 1.66x | held | Expert matvec is the largest per-token term even at tiny geometry; routed-vs-dense gap is bounded by non-expert work, as predicted |
| H7 | quant roofline order Q4>Q5>Q6>Q8, Q8/Q4 in 0.45-0.60; state formula == allocated | 1.688/2.062/2.438/3.188 GB/token; at 50 GB/s 29.6/24.2/20.5/15.7 tok/s; ratio 0.529; state 11680 floats formula == allocated at ctx37 | held (arithmetic) | Sanity band for first real bench: decode far above roofline = active-params/bpw assumption wrong; far below = kernel/residency gap. Assumptions (3.0e9 active, bpw) must be replaced by real metadata |
| H8 | malformed configs reject named | 8/8 rejected (hc, expert_used x2, heads, rope sections, top_k%ratio, PLE-on-full, token>=vocab) | held | Guard list mirrors s114 loader fences at model level |

Gate verdict: PASS for the synthetic half of s115. What transfers
to the authorised-download half: this forward as per-layer/logit
oracle, qa.py harness + scorer + gen_sha method, bench.py
methodology + roofline sanity band, state-completeness list for
prefix reuse. Still gated: real Qwen4 GGUF (download), logits vs
llama.cpp, knowledge QA, real tok/s per quant, MTP execution,
tokenizer encoding, quantised-weight execution in this model
(s113 covers dequant/dispatch separately).
