# s543 — Qwen3.8 loader engine candidate (synthetic, no download)

Disjoint slice: this dir only (`loader-qwen38-s543/`). No kanban/STATUS/
shipped-engine edits, no Qwen3.8 download (Jon: go ahead overnight,
synthetic, no download), no inference, no promotion. s110
(`loader-qwen38/`) already delivers the strict validator; this slice is
the next loader step an engine actually needs: turn a validated
qwen4exp GGUF into a deterministic **engine binding plan** —
every tensor bound exactly once to a role + kernel dispatch, a
per-layer op schedule (HC / gated-delta-net / QSA indexer / PLE /
dense-or-MoE), exact weight-byte accounting (active vs dormant MTP),
and exact per-layer state-byte formulas (KV, indexer cache, GDN
state, conv state, HC residual) at a requested context. A Rattle port
consumes this plan shape later; this slice does not claim inference
support and reads no real Qwen3.8 file.

Deliverable: `qwen38_engine_plan.py` (`plan_engine(data, ctx, kv)`)
layered read-only over s110 `validate()` + `loader/gguf/gguf_ref.py`
parse, plus `check.py` gate reusing s110's synthetic GGUF builder
in-memory (zero weights). Engine fences are deliberately stricter
than the validator where the candidate has no kernel path yet; each
such fence rejects named instead of silently planning around it.

## Hypotheses

Written and committed before building/running anything [VM t1].
Gate: `python3 -I loader-qwen38-s543/check.py`. Base geometry is
s110's: h=256, 8 trunk layers interval 4 (L L L F L L L F), ffn=512,
nq=4/nkv=2/d=64, ssm conv4/state64/n_k2/n_v4/inner256, hc=2
(hc_dim=512), indexer 2x64 top_k=8 kpool=4, MoE 4 experts used 2,
PLE layer 0, vocab=512, context_length=4096.

- H1 (base plan binds + schedules): fused MoE+PLE base file plans
  with every tensor bound exactly once (binding names == tensor
  names, no dupes), kernel dispatch only from the candidate set
  {f32_param, f32_matvec, q4k_matvec, q6k_matvec, q4k_expert_matvec,
  q6k_expert_matvec, embedding_gather, logits_matvec, ple_gather},
  schedule = 8 trunk layers kinds L,L,L,F,L,L,L,F, PLE op only on
  layer 0, indexer op only on full layers (3,7), MoE op on all 8,
  GDN op only on linear layers, and active weight bytes == total
  weight bytes (no MTP). Why: validator already proved the tensor
  set; risk is role classification missing a suffix family.
- H2 (variant plan): separate merge forms + dense FFN + no PLE +
  nextn=1 + untied output plans with dense op on all layers, no PLE/
  MoE ops, MTP block bound but dormant (dormant bytes > 0, excluded
  from active, absent from schedule), and `output.weight` bound as
  logits_matvec distinct from token_embd embedding_gather. Why:
  engine must not schedule what it cannot run (MTP) nor drop it from
  accounting.
- H3 (determinism): rebuilding the same file with tensor-directory
  order reversed yields the identical manifest sha256 (canonical
  name/dims/type/role/kernel lines, offsets excluded), identical
  schedule and state bytes; planning the same bytes twice yields
  equal plans and does not mutate the input. Why: directory order is
  a converter accident, not semantics; a plan that depends on it
  breaks caching/repack keying.
- H4 (byte accounting exact): sum of binding byte_sizes equals the
  tensor-byte total recomputed independently in check.py from
  dims x ggml block table; per-layer + global + dormant partition
  sums to the same total; every 3D expert tensor has
  slice_bytes * n_expert == byte_size (per-expert matvec stride is
  exact, no padding invention). Why: load-time arena sizing and
  expert slicing must be exact or the engine over/under-allocates.
- H5 (state formulas exact): at ctx=1024, per-full-layer KV bytes
  = ctx*nkv*d*2(K,V)*elem (elem 4 kv=f32, 2 kv=f16, so f16 exactly
  halves KV and nothing else); indexer cache per full layer =
  ceil(ctx/kpool)*indexer_key_length*4; per-linear-layer GDN state
  = n_v*state_size^2*4 and conv state = (conv_kernel-1)*conv_dim*4;
  HC residual = hc_dim*4 per token. Totals recomputed by independent
  arithmetic in check.py from config dims. Why: these formulas size
  the KV/state arenas; an off-by-factor here is an OOM or a silent
  context cap on device.
- H6 (engine fences stricter than validator): files the s110
  validator accepts but the candidate cannot run reject named here:
  `per_layer_token_embd.scale` present (implies FP8 PLE table, no
  dequant kernel in candidate), `general.alignment` < 32 (candidate
  SIMD loads assume 32-aligned tensor offsets), requested ctx <= 0,
  ctx > context_length, and ctx < indexer_top_k. Asserted as
  validator-accepts + plan-rejects for the first two, so the fence
  is provably this layer's, not inherited.
- H7 (error surface + cost): an invalid file (arch `qwen38`)
  propagates Qwen38Error naming the offender, never a traceback or a
  partial plan; planning the base synthetic file [VM t1] is cheap
  (< 1 s wall for one plan, loadavg noted; expected milliseconds —
  it is directory classification, no weight reads).

Pass line: all cases in check.py behave as predicted; any unbound/
double-bound tensor, silent fence accept, byte/state mismatch, or
order-dependent manifest fails the gate.

## Hypotheses checked (s543, `check.py`/`results.txt`) [VM t1]

7/7 cases pass, loadavg ~3.2/5.3/5.2 (contended VM; only the H7
cost number is load-sensitive and it has 200x headroom). Synthetic
zero-weight GGUFs via the s110 builder; no download, no real
Qwen3.8 file read. s110 gate re-run unchanged: 11/11.

- H1 held: 177 bindings, each tensor exactly once; 8 kernels used
  (all of the candidate set except logits_matvec, tied base);
  schedule L,L,L,F,L,L,L,F with ple only layer 0, indexer only
  3/7, gdn only linear, moe all 8; total=active=9,475,776 B,
  dormant 0, manifest `2f1f5cf5ff7f…`. One real bug caught by the
  gate on first run: `ple_conv1d` is 3D F32, so "3D => expert
  stack" mis-dispatched — expert slicing now keys on `_exps`
  roles, conv binds f32_param. Hypothesis wording ("3D expert
  tensor") already said this; the code didn't.
- H2 held: separate+dense+noPLE+nextn=1+untied plans; dense_ffn
  all layers, no ple/moe ops, schedule stays 8 trunk layers,
  dormant MTP 1,020,928 B excluded from active 6,311,616 B of
  7,332,544 B total; output.weight=logits_matvec distinct from
  token_embd=embedding_gather.
- H3 held: reversed tensor-directory order -> identical manifest,
  schedule, state bytes; repeat plan equal; input bytes unmutated.
- H4 held: total 10,877,248 B (base+MTP) matches independent
  dims x block-table recomputation; layer+global (359,424 B)+
  dormant partition exact; all 18 `_exps` tensors slice exactly
  by n_expert=4.
- H5 held: ctx=1024 kv=f32 per full layer KV 1,048,576 B, indexer
  65,536 B; per linear layer GDN state 65,536 B, conv 6,144 B;
  HC residual 2,048 B/token; state total f32 2,658,304 B vs f16
  1,609,728 B, difference exactly half the KV bytes and nothing
  else.
- H6 held: ple scale and alignment=16 both validator-accept then
  plan-reject named (fence provably this layer's); ctx=0,
  ctx=4097>context_length, ctx=4<indexer_top_k=8 reject named.
- H7 held: arch `qwen38` propagates Qwen38Error naming it, no
  partial plan; plan cost median 4.93 ms over 21 [VM t1]
  contended, vs 1 s pass line.

Gate verdict: PASS for the synthetic engine-binding contract.
Next steps this unblocks: a Rattle port can consume Binding/
LayerPlan shape (roles, kernels, state formulas) without
re-deriving dispatch; repack/arena sizing can key on
manifest_sha256 + active/dormant bytes. Still gated: any real
Qwen3.8 GGUF (download authorisation — first real header must
recheck s110 type fence + the FP8-PLE and alignment fences here),
MTP execution (bound dormant by design), and inference itself.
No promotion; shipped engine untouched.
