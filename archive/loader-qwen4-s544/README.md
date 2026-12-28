# s544 — Qwen4 loader engine candidate (synthetic, no download)

Disjoint slice: this dir only (`loader-qwen4-s544/`). No kanban/STATUS/
shipped-engine edits, no Qwen4 download (Jon: go ahead overnight,
synthetic, no download), no inference, no promotion.

Prior slices: s114 (`loader-qwen4/`) = strict qwen4exp validator +
tokenizer fences; s115 = synthetic trunk/QA; s543 = Qwen3.8 engine
binding plan (roles/kernels/state formulas for that geometry).
This slice is the Qwen4-specific engine-candidate layer those do
not cover, layered read-only over s114 `validate()`:

1. **Four-quant dispatch** (Jon's Q4_K_M/Q5_K_M/Q6_K/Q8_0): every
   tensor bound once to a kernel; Q5_K/Q8_0 have no rattle kernel
   yet (s321/s322), so strict mode rejects them named and
   `allow_missing=True` plans but flags each such binding blocked —
   never silently dispatchable.
2. **Decode active-bytes/token** (the A3B question): MoE expert
   stacks count only `expert_used_count/expert_count` of their
   bytes, shared expert + all non-expert trunk count fully, tied
   embeddings count as full logits matvec (untied: output full,
   token_embd one row), PLE table counts only gathered rows
   (`ple_n_heads * ple_head_dim` elems), MTP/nextn counts zero.
3. **Parallel-load shard plan**: deterministic LPT partition of
   active tensors into N load shards (each tensor exactly once,
   dormant MTP in a separate unloaded list), repack eligibility
   per binding (quantized matvec/expert = repack, F32/I8 = mmap),
   order-independent.
4. **40-layer shape** (35B-A3B layer count, synthetic dims):
   plans with 30 linear / 10 full layers and the same active
   fraction identity.

A Rattle port consumes this plan shape later; no inference claim,
no real Qwen4 file read.

## Hypotheses

Written and committed before building/running anything [VM t1].
Gate: `python3 -I loader-qwen4-s544/check.py`, reusing s114's
synthetic builder in-memory (zero weights): h=256, hc=4, 8 trunk
layers interval 4 (L L L F L L L F), experts=8 used=2, vocab=512,
PLE optional on layer 1, nextn optional.

- H1 (base binds + dispatches): fused MoE base plans with every
  tensor bound exactly once, kernels only from {f32_param,
  f32_matvec, q4k_matvec, q6k_matvec, q4k_expert_matvec,
  q6k_expert_matvec, embedding_gather, logits_matvec}, no blocked
  bindings, repack bytes + mmap bytes == total bytes, repack set
  == exactly the Q4_K/Q6_K bindings. Why: validator proved the
  tensor set; risk is role classification missing a suffix family
  (HC inject/down/up are F32 projections, ple_conv1d is 3D F32
  and must not become an expert stack — the s543 bug class).
- H2 (four-quant fence): untied Q5_K+Q8_0 file (validator accepts,
  kernel_missing=(Q5_K,Q8_0)) rejects in strict mode naming both
  missing types; with allow_missing=True it plans, blocked
  bindings are exactly the Q5_K/Q8_0 tensors with kernels
  q5k_matvec/q8_0_matvec flagged, and no other binding is blocked.
  Why: Q5_K_M/Q8_0 are two of Jon's four authorised quants — the
  candidate must say "cannot run yet" per-tensor, not fail vague
  or plan silent.
- H3 (active bytes exact): decode_active_bytes recomputed
  independently in check.py from tensor dims/types (expert stacks
  x used/count, PLE gathered rows, tied logits full, MTP zero)
  matches for base, base+PLE+MTP, and untied variants; active <
  total for MoE, active == total - dormant for dense (no expert
  discount invented), and PLE+MTP variant's active exceeds base
  active by exactly the PLE trunk tensors + gathered rows (MTP
  adds 0). Why: A3B decode bandwidth is the whole point of the
  arch; an accounting slip here mis-sizes every speed claim.
- H4 (shard plan): for N in {1,2,4,8} shards partition active
  tensors exactly once, shard byte sums add to active weight
  bytes, max shard <= ceil(active/N) + largest tensor (LPT
  bound), N=1 shard == all active; reversed tensor-directory
  order yields identical shard assignment + manifest; MTP tensors
  appear only in dormant list, never in a shard. Invalid N
  (0, -1, 65, non-int) rejects named. Why: parallel load is the
  loader's speed lever (s531 class); imbalance or order
  dependence breaks load-time and repack-cache keying.
- H5 (40-layer shape): synthetic 40-trunk-layer file (interval 4)
  plans with kinds 30 linear / 10 full, expert-stack count ==
  40 x stacks-per-layer, and active/total identity from H3 holds
  at that scale (independent recomputation). Why: 35B-A3B is
  40 layers; nothing in the plan may hardcode 8.
- H6 (error surface + cost): invalid file (arch qwen3) propagates
  Qwen4Error naming the offender, no partial plan; planning the
  base file [VM t1] < 1 s wall (expected ms; directory
  classification only, loadavg noted).

## Hypotheses checked (s544, `check.py`/`results.txt`) [VM t1]

6/6 cases pass, loadavg ~3.0/4.0/4.7 (contended VM; only H6 cost
is load-sensitive, 200x headroom). Synthetic zero-weight GGUFs via
the s114 builder; no download, no real Qwen4 file read. s114 gate
re-run unchanged: 53/53.

- H1 held: 166 bindings, each tensor once; 7 kernels used (tied
  base, so logits_matvec not embedding_gather); total
  19,899,840 B, repack 10,528,512 B (exactly the Q4_K/Q6_K set,
  incl. tied token_embd as logits), mmap the F32 remainder,
  manifest `17f661cfae60…`. F32 HC up/down/inject bind f32_matvec,
  norms/ssm small f32_param, no 3D-F32 expert misdispatch.
- H2 held: validator accepts Q5_K+Q8_0 file, strict plan rejects
  naming "Q5_K (s321), Q8_0 (s322)"; allow_missing plans with
  exactly those 2 bindings blocked (q5k_matvec, logits_matvec),
  load_mode mmap pending kernels; untied token_embd flips to
  embedding_gather.
- H3 held: decode active base 13,780,416 B (69.2% of total;
  experts 2/8), PLE+MTP 13,994,432 B with MTP contributing
  exactly 0 over PLE-only (dormant accounted separately), untied
  13,780,626 B (= base + one 210 B Q6_K embedding row; output
  full), dense active == total == 12,686,784 B (no invented
  discount). All matched independent dims/type recomputation.
- H4 held: N=1/2/4/8 partition active tensors exactly once,
  sums == active_weight_bytes, within LPT bound; N=4 shards
  4,974,944/4,974,944/4,974,976/4,974,976 B (32 B spread);
  reversed directory order -> identical shards + manifest;
  27 MTP tensors dormant-only; shards 0/-1/65/"4"/2.5 reject.
- H5 held: 40 layers plan, 30 linear / 10 full, 80 expert stacks,
  814 bindings, total 96,955,584 B, active 66,358,464 B (68.4% —
  lower than 8-layer because global tied logits amortise),
  identity exact at scale.
- H6 held: arch qwen3 propagates Qwen4Error naming it; plan
  median 4.6 ms over 21 [VM t1] contended vs 1 s pass line.

Gate verdict: PASS for the synthetic engine-candidate contract.
Unblocks: Rattle port can consume Binding/Shard shape; s321/s322
(Q5_K/Q8_0 kernels) flip blocked bindings dispatchable without
plan-shape change; load-parallelism work can key on shards +
manifest; A3B decode-bandwidth estimates can use
decode_active_bytes instead of file size. Still gated: any real
Qwen4 GGUF (s442, Jon re-authorisation; first real header must
recheck F32-vs-quant HC/indexer types — if HC projections arrive
quantized, repack share rises and f32_matvec shrinks), MTP
execution (dormant by design), inference itself. No promotion;
shipped engine untouched.
