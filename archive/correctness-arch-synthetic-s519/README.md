# s519 — Correctness: arch synthetic expand [VM t1]

Scope (disjoint from s449 arch-audit 26 zero-weight cases, s515
ppl corpus, s516 greedy diff, s517 tokenizer golden, s518
sampler seeded, s528 loader strict fuzz, s529 metadata audit
v2): expand synthetic-arch coverage of shipped
`engine-v19-kvauto` along the axes s449 could not reach —
(1) wider/deeper/group/head-dim extremes with a multi-token
prompt (prefill+decode, s449 used `--ids 97 --gen 2`),
(2) **nonzero patterned weights** (s449 H5: zero weights
cannot prove theta/eps/group numerics are actually applied),
(3) per-tensor Q6_K placement (all-Q6, embd-only, ffn_down-
only, untied output-Q6; s449 was all-Q4_K type 12),
(4) the reject-unimplemented trio + partial-RoPE + zero dims
+ exact context boundary. Own builder in `check.py`
(deterministic patterned Q4_K/Q6_K blocks, F32 norms = 1.0,
metadata via `fuzz-gguf/metadata_probes` symbols); no shipped
edits, no downloads, no promotion. Engine
`/tmp/s519/engine_v19kvauto` (870,416 B, rebuilt from committed engine.rt, 1 simplify note),
`taskset -c 3`, prompt 8 ids + gen 4 unless noted [VM t1].

## Hypotheses

Written and committed before running `check.py` (CLAUDE rule
12). Known going in: s449 26/26 (coherent shapes run, config
echoes metadata, incoherent/policy clean-reject, scaling.type
+ query_pre_attn_scalar silently accepted); validate_qwen3
req_u32 rejects zero arch dims, reject_unimplemented covers
rope.scaling.factor / sliding_window / add_eos_token,
rope.dimension_count must equal d.

- H1 shape extremes run multi-token: coherent zero-weight
  shapes group3 (nq6/nkv2/d128), group16 (nq16/nkv1/d32),
  MHA (nq=nkv=8/d64), d16 (nq16), d512 (nq2), L8 tiny,
  h768/ffn1536/nq4, 0.6B-width L1 slice (h1024/nq16/nkv8/
  ffn3072), 1.7B-width L1 slice (h2048/nq16/nkv8/ffn6144,
  gen2), vocab65536 all rc=0, config line echoes dims,
  4 gen lines (2 for 1.7B-width), finite checksum. Why:
  compute loops take cfg dims, scalar fallbacks for d!=128 /
  group!=2 (s449); risk spots are d16/d512 rope halves
  (8/256), group3/16 GQA indexing, L8 KV offsets, wide
  repack row counts, vocab65536 argmax/repack eligibility.
- H2 nonzero weights actually flow through variant shapes:
  patterned-weight base (group2/d128), group4/d64,
  group3/d128, d96/nq8 each give finite nonzero checksum
  != same-shape zero-weight checksum, bit-identical gen ids
  + checksum on repeat, and checksum changes under
  theta 1e6->1e4 and under eps 1e-6->1e-3 (each alone).
  Why: if rope/eps/grouping were hardcoded to 0.6B values
  or a fallback silently zeroed a variant path, at least
  one sensitivity would be flat; d96 exercises the scalar
  rope path s449 could only config-echo.
- H3 Q6_K placement dispatch: nonzero all-Q6, embd-Q6-only,
  ffn_down-Q6-only, untied output-Q6 (rest Q4_K) all rc=0
  finite nonzero checksum, repeat-identical, and the
  `weights` line reports exact q4_tensors/q6_tensors counts
  (8 matvec tensors tied L1: all-Q6 0/8, embd-only 7/1,
  down-only 7/1; untied 9 tensors: 8/1). Why: per-tensor
  type dispatch at resolve time; a position-specific
  hardcode (e.g. embd assumed Q6, down assumed Q4) would
  reject or miscount exactly one placement.
- H4 semantic rejects + boundaries clean-reject rc=1 named
  error, no signal/timeout: rope.dimension_count=d/2
  (partial RoPE), rope.scaling.factor=2.0,
  attention.sliding_window=128, add_eos_token=true (the
  reject-unimplemented trio — contrast s449 H6 where
  scaling.type alone was accepted), head_count_kv=0,
  block_count=0, key_length=0; and context boundary exact:
  context=12 with 8 ids + gen4 runs rc=0, context=11
  rejects naming context_length. Why: req_u32 zero check
  fires before the nq%nkv division (nkv=0 must not trap);
  cap==context is allowed by `cap > context` only.
- H5 load-thread invariance on a variant shape: nonzero
  h768/ffn1536/nq4 with --load-threads 1 vs 4 gives
  identical gen ids + checksum [VM, engine threads vary
  only in load/repack]. Why: parallel repack splits
  disjoint group ranges; a range bug at non-0.6B row counts
  would corrupt weights thread-dependently while t1-only
  tests stay green.

## Results [VM t1] 2026-12-28 (`check.py`/`results.txt`)

49 engine runs, 40/40 checks PASS, failures=0. Engine rebuilt
from committed `engine-v19-kvauto/engine.rt` to
`/tmp/s519/engine_v19kvauto` (870,416 B, 1 simplify note, same
size as s449 build; /tmp/s449 no longer existed). Checksum is
the `--debug` weighted-logits checksum (without `--debug` it
prints 0.0 — accumulation is debug-gated; first harness run
also had a 202B Q6_K block bug, both harness-side, fixed
before the recorded run; hypotheses unchanged).

Shape extremes all run multi-token with exact config echo,
incl. 0.6B-width and 1.7B-width L1 slices and vocab65536.
One repack note: group16/d32 reports q4_tensors=6 fallback=2
(attn_k/v rows=32 < 64 repack eligibility, retained-orig
fallback — runs correctly, not a reject). Nonzero patterned
weights: finite nonzero checksums ~1.17-1.18e8 on all four
variant shapes, repeat bit-identical; theta/eps sensitivity
is real but small (relative checksum delta 2.5e-5..5.7e-5
theta, 3.1e-5..1.3e-4 eps; gen ids unchanged) — the residual
stream is dominated by the shared patterned embedding, so
this discriminates applied-vs-exactly-flat, it does not
oracle-verify variant numerics (gen pinned at one token per
shape; a Python-oracle diff at group3/d96 remains the
stronger future gate). Q6_K placement exact counts all four
ways, repeat-identical. Reject trio + partial-RoPE + zero
dims all rc=1 named; context cap==context runs, cap-1
rejects. Load-threads 1 vs 4 identical gen+checksum at h768.

## Hypotheses checked

| # | predicted | measured [VM t1] | verdict | what it changes |
|---|---|---|---|---|
| H1 | 10 shape extremes rc=0, config echo, gen lines, finite cksum | 10/10 PASS incl. w0.6B/w1.7B L1, vocab65536, d16/d512, group3/16, L8 | held | dense Qwen3 width/depth/group/d scaling needs no arch code change; group16 kv rows fall back from repack (fb=2), speed-only |
| H2 | patterned nonzero != zero, repeat identical, theta+eps sensitive on 4 shapes | 16/16 PASS; cksum 1.1747e8..1.1813e8, theta rel delta 2.5e-5..5.7e-5, eps 3.1e-5..1.3e-4 | held (weak magnitude) | theta/eps/group paths are applied, not hardcoded/flat, incl. scalar-rope d96; magnitude too small to oracle-verify — future oracle diff if variant numerics ever ship |
| H3 | Q6 placement counts (0,8)/(7,1)/(7,1)/(8,1), finite, repeat-identical | 4/4 PASS exact counts | held | per-tensor Q4/Q6 dispatch has no position hardcode; mixed-quant variants safe |
| H4 | partial-RoPE + trio + zero dims rc=1 named; context12 runs / 11 rejects | 9/9 PASS, exact error names | held | scaling.factor/sliding/add_eos reject (contrast s449 scaling.type gap); nkv=0 does not trap; cap boundary exact |
| H5 | h768 load-threads 1 == 4 gen+cksum | identical, cksum 370764324.2136154 both | held | parallel repack range split correct at non-0.6B row counts |
