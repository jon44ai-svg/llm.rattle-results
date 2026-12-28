# s436 — Qwen3.5 hybrid layers for Qwen4 (synthetic/design, no download)

Scope (Jon 2026-12-28 00:43/00:44/00:45 IST): build/run overnight,
hypotheses before + checked after. This dir is disjoint: no kanban,
STATUS.md, or shipped-engine edits. No model/weight download; all
inputs are synthetic. Pure-stdlib Python exact reference only — this
is the correctness oracle a later Rattle port must match, not an
engine integration and not a speed claim.

Row: s436 "Restore Qwen3.5 hybrid layers for Qwen4", gate in the
row note: per-layer match on a synthetic qwen4exp GGUF, no
Qwen3.5/3.8 weight download. The original s320 note (lost to a
last-line-wins overwrite) listed the pieces: causal conv1d step +
SiLU, gated delta-rule state update, ssm_norm x SiLU(z), per-layer
conv window + recurrent state beside KV, IMROPE partial rotary,
Q-proj split + sigmoid output gate, attn_post_norm mapping, no
extra +1 on norms. This dir implements each piece as a reference
function with an independent check.

## Hypotheses

Written before any run of `test_hybrid_ref.py` in this dir.
Machine label for every measured number: [VM t1] (single-threaded
CPython, correctness only; no tok/s claim is made or implied).

- H1 (prefill == decode): running the gated-delta layer as a
  sequence and running it token-by-token carrying (conv window,
  recurrent state) give bitwise-identical outputs and final state
  (max abs diff exactly 0.0) [VM t1], because both paths execute
  the same operations in the same order; any diff means the state
  cache design (what is carried) is wrong.
- H2 (exact arithmetic): the conv + delta-rule core, evaluated in
  exact rational arithmetic (`fractions.Fraction`) with decay and
  beta supplied as rationals, agrees with the float64 reference to
  rel err < 1e-12 [VM t1]; a larger gap means an algebra error,
  not rounding.
- H3 (delta-rule semantics): with beta = 1 and a unit key k, the
  state afterwards satisfies S^T k = v exactly (err < 1e-12), i.e.
  one write is perfectly retrievable; with decay factor 0 the
  prior state contributes exactly 0 to the next output [VM t1].
- H4 (IMROPE partial rotary): partial interleaved M-RoPE preserves
  the norm of the rotated prefix (rel err < 1e-12), leaves the
  non-rotary tail bitwise unchanged, and is the identity at
  position 0 on all three axes [VM t1].
- H5 (gates): the linear-layer output gate is SiLU(z) (unbounded
  above, min ~ -0.278 at z ~ -1.278) while the full-attention
  output gate is sigmoid(gate) in (0, 1); swapping them changes
  outputs by > 10% on synthetic inputs, so the test can tell them
  apart [VM t1].
- H6 (state size): per linear layer, carried state is
  conv (K-1)*conv_dim + recurrent nv*dk*dv floats, independent of
  context length; per full-attention layer KV grows linearly in
  context. The byte formula in `hybrid_ref.py` matches a direct
  element count of the allocated state [VM t1].
- H7 (validation): malformed configs are rejected, not silently
  run: nv not a multiple of nk, IMROPE sections not summing to
  rotary_dim/2, rotary_dim odd or > head_dim, full_attention_
  interval < 1, conv kernel < 1 [VM t1].

## Design

### Layer schedule
Metadata-driven (CLAUDE rule 10): `full_attention_interval`
(default 4) makes layers with `(i+1) % interval == 0` full
attention and the rest gated-delta linear; an explicit recurrent-
layer array in GGUF metadata overrides the interval rule (MTP /
nextn layers are dense attention and must be flagged
non-recurrent). Nothing here hardcodes a layer count.

### Linear (gated delta net) layer, per token
Dims from GGUF SSM keys: `ssm_d_conv` = K (typically 4),
`ssm_d_state` = dk = dv (typically 128), `ssm_n_group` = nk
(key heads), `ssm_dt_rank` = nv (value heads, a multiple of nk),
conv_dim = 2*nk*dk + nv*dv.

Tensors (GGUF names): `attn_qkv.weight` [hidden, conv_dim],
`attn_gate.weight` [hidden, nv*dv] (the z gate, separate),
`ssm_conv1d.weight` [K, conv_dim] depthwise, `ssm_alpha.weight`
and `ssm_beta.weight` [hidden, nv], `ssm_a` [nv],
`ssm_dt.bias` [nv], `ssm_norm.weight` [dv],
`ssm_out.weight` [nv*dv, hidden].

Order of operations (the contract the Rattle port must match):
1. x = RMSNorm(input, attn_norm) — GGUF stores norm weights
   already folded (1 + learned); do NOT add another +1. ssm_norm
   is the exception in the other direction: it is a gated norm
   weight used as stored, also with no +1.
2. qkv = x @ attn_qkv; z = x @ attn_gate;
   alpha = x @ ssm_alpha; beta_raw = x @ ssm_beta.
3. Causal depthwise conv over qkv with the carried window of the
   last K-1 qkv rows (oldest..newest, current row last), then
   SiLU. Split conv output as q [nk,dk], k [nk,dk], v [nv,dv].
4. q, k L2-normalised per head (eps inside sqrt); q scaled by
   dk^-0.5. (L2, not RMSNorm — a known porting trap.)
5. Per value head h: beta = sigmoid(beta_raw[h]);
   g = ssm_a[h] * softplus(alpha[h] + ssm_dt.bias[h]), where
   GGUF `ssm_a` is already -exp(A_log) (loader must not re-exp;
   verify against the first real file, see Open checks).
   Key head for value head h is hk = h % nk in GGUF layout
   (v-head order is permuted at conversion vs HF
   repeat_interleave's h // (nv/nk); verify, see Open checks).
6. Delta rule: S *= exp(g); kv_mem = S^T k;
   delta = beta * (v - kv_mem); S += outer(k, delta);
   o[h] = S^T q.
7. o = RMSNorm(o, ssm_norm) per head * SiLU(z) reshaped [nv,dv].
8. out = o_flat @ ssm_out; residual add; then
   post_attention_norm (attn_post_norm mapping) before the MLP,
   same placement as a full-attention layer.

Carried state per linear layer, beside (not inside) the KV cache:
conv window (K-1) x conv_dim f32 and recurrent S [nv,dk,dv] f32.
Reset on new sequence; snapshot/restore must copy both — copying
only S silently corrupts the next K-1 tokens.

### Full-attention layer differences vs Qwen3
- Q projection is doubled: attn_q output reshapes to
  [n_head, 2*head_dim] and splits per head into q and gate;
  attn output is multiplied by sigmoid(gate) before attn_output.
- Partial rotary: only the first rotary_dim of head_dim is
  rotated (partial_rotary_factor from metadata); the tail passes
  through bitwise.
- IMROPE: rotary pairs are assigned interleaved across the
  temporal/height/width position axes per `rope_dimension_
  sections` (sections sum to rotary_dim/2 pairs); text-only input
  sets all three positions equal, which must reduce to ordinary
  RoPE on the rotary prefix — that reduction is a test, not an
  assumption.
- Q/K norm as in Qwen3, weights as stored (no extra +1).

### State byte budget (formula, metadata-dependent example)
Linear layer state bytes (f32) =
4 * ((K-1)*conv_dim + nv*dk*dv). Example only, if a 40-layer
35B-A3B-class file has interval 4 (30 linear / 10 full), nk=16,
nv=32, dk=dv=128, K=4: conv_dim = 8192, per linear layer
4*(3*8192 + 32*128*128) = 2,195,456 B, x30 = 65,863,680 B
(~62.8 MiB) total recurrent+conv state, O(1) in context. Full
layers' KV is the only O(ctx) term. Recompute from real metadata
when a file is authorised; do not quote the example as measured.

## Open checks (need a real file or llama.cpp, not done here)
- ssm_a sign convention in GGUF (-exp(A_log) vs A_log).
- v-head permutation: hk = h % nk (GGUF) vs h // group (HF).
- q scale placement (dk^-0.5 on q after L2) vs llama.cpp order.
- IMROPE section values and pair-to-axis assignment order.
- attn_post_norm / norm +1 folding per tensor.
Each is isolated behind one function/flag in `hybrid_ref.py` so
flipping it is a one-line change when ground truth lands.

## Hypotheses checked

Run: `python3 -I test_hybrid_ref.py` in this dir, exit 0,
ALL PASS [VM t1]. Synthetic geometry hidden=16, nk=2, nv=4,
dk=dv=8, K=4, 37 tokens unless stated. One test-harness bug was
found and fixed before the green run (a conv channel whose exact
value is 0 divided by itself in the rel-err formula); no reference
code changed for it.

| # | Predicted | Measured [VM t1] | Verdict | What it changes |
|---|---|---|---|---|
| H1 | prefill == decode, max diff exactly 0.0 | out/state/window diff 0.0/0.0/0.0 over 37 tokens | held | Carried state = conv window + recurrent S is sufficient; chunked prefill must match this oracle |
| H2 | exact Fraction vs float64 rel err < 1e-12 | delta 3.734e-16, conv 1.527e-16 | held | Algebra of conv + delta core is right, not just self-consistent |
| H3 | beta=1 unit-k retrieval err < 1e-12; decay 0 erases exactly | retrieval err 0.0; decay-0 output max 0.0 | held | Delta semantics as designed; usable as unit gate for a Rattle port |
| H4 | IMROPE norm rel err < 1e-12, tail bitwise, pos0 identity | norm rel err 0.0, tail bitwise, pos0 identity, plus text-only (t=h=w) bitwise equal to plain RoPE | held | Partial-rotary tail and text reduction are safe; pair-to-axis order still an open check vs real metadata |
| H5 | SiLU(z) vs sigmoid(gate) swap changes output > 10% | swap rel diff 0.814; sigmoid in (0,1); SiLU min -0.2785 | held | Gate choice is testable, cannot silently swap in a port |
| H6 | state byte formula == allocated count; O(1) in ctx | allocated 448 floats == formula (1792 B at test geometry); 40-layer example 30 linear x 2,195,456 B = 65,863,680 B (62.8 MiB) | held | Budget formula ready for real metadata; example stays labelled metadata-dependent |
| H7 | malformed configs rejected | 7/7 rejected (nv%nk, sections sum, odd/oversized rotary, interval 0, K 0, recurrent-array length) | held | Loader validation list for s106/s114 |

Extra finding (not a hypothesis): snapshot/restore copying only
the recurrent state and zeroing the conv window diverges by
max abs diff 1.534 within 10 tokens, while copying both is
bitwise identical — prefix/session reuse (s418/s424 lineage) must
snapshot conv windows too on hybrid models.

Not established here: anything about a real Qwen4/Qwen3.5 file.
The five open checks above (ssm_a convention, v-head order, q
scale placement, IMROPE sections/order, norm +1 folding) still
gate per-layer agreement with llama.cpp; this dir is the oracle
they get checked against, on synthetic inputs only.
