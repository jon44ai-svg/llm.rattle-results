# engine-v19-shapepolicy (s299)

Candidate: `engine-v19-optstrict-kvguard` (s276+s277) + GGUF
shape policy. Anchor-asserted `transform.py`; banner
`v19-shapepolicy`. Not promoted; notebook rule-11 owed on
promotion.

## Policy (s236 audit P2, option b refined)

Metadata-driven dims (CLAUDE rule 10) and row/head-shape
fallbacks stay. The load-time invariant is quantized block
geometry: every Q4_K/Q6_K tensor's `ne0` (row length) must be
a multiple of the 256-element K block, enforced in
`expect_tensor` by name. Before this, consistent shape sets
with ne0=128/160/2/6 loaded and K blocks silently spanned
rows (engine parser checked total elems % 256 only; the
reference loader checks ne0 % block). That is a malformed
GGUF, not a supported fallback shape. Real Qwen3-0.6B ne0
values (1024/3072) satisfy the policy, so both `--kv` modes
must stay bit-exact. Deliberately not adopted: audit option
(a) fast-path envelope (H/ffn/q_out/kv_out % 256, d=128),
which narrows metadata-driven dims to benched shapes.

## Gates (`check.py`, `gates.txt`) [VM t1]
- Build unproved -O3 pinned compiler, 870,816 B, exactly one
  known simplify note (`attn_head_prefill_simd_f16`).
- s236 probes 106 + 5 extra: 21 gap cases flip to reject
  (6 s240 + 11 s276 + 4 s299 shape); all other verdicts
  unchanged, incl. base shape h=256/ffn=256/d=128 controls.
- pp128/gen128 load-threads 1/2/4 both modes exact:
  f32 `gen_sha 6f9867799d6f`, f16 `4a9dee8c4031`.
- `--score` byte-identical both modes (ppl 23.2243 / 21.9530,
  latter not an improvement claim); Paris ids identical.
- No speed claim (load-time check only; wall times in
  gates.txt are contention, not bench).
