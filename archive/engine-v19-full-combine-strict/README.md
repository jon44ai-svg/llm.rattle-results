# engine-v19-full-combine-strict (s255, 2026-12-27)

Final combined promotion candidate: s252
`engine-v19-full-combine/` (v19-topk stack + parload2
disjoint-slice load + P0 guards + runtime `--kv f32|f16`
+ s83 `--score`) with the s240 GGUF strict-directory
checks stacked on top — s251 had strict only on the
no-score form, s252 had score without strict; this dir
has both. Duplicate metadata keys, duplicate tensor
names, and overlapping tensor extents clean-reject in
`parse_header` (s236 audit P1); load-time O(n²) over
~32 KV / ~310 tensors, valid-file arithmetic untouched.
s252/s251 dirs untouched; this supersedes both.
Promotion is Jon's call, gated on quiet paired re-bench
both `--kv` modes; `kv16_load` inf/NaN and `--kv auto`
threshold unchanged.

`transform.py` applies s240's three substitutions,
anchor-asserted exactly once, to the committed s252
`engine.rt` (sha256-pinned `79fa7c0a…a6ba`), plus the
banner label; markers assert parload2/score/guards/topk
present, zero `extend_from_slice`. Result: `engine.rt`
8,011 lines, sha256 `a690accd…59dc`;
`tools/check_transforms.py` 27/27 incl. this dir.

## Gates (`gates.txt`, `test_guards.txt`, `build.log`)

Identity gates, contention-proof; no speed claim.
[VM t1/t2/t4 load]

- Build unproved -O3 pinned compiler 01736db1,
  867,200 B; exactly one `simplify` note,
  `attn_head_prefill_simd_f16` (known s149/s228/s234/
  s246/s252 note; strict adds none).
- Strict probes: full s236 suite, 106 cases — exactly
  the six duplicate/overlap `gap` cases flip to reject,
  all other verdicts unchanged; + s240's 5 extra cases
  as expected, against the final-stack binary.
- `--score` Gettysburg: f32 316/316 lines byte-identical
  v17 — `mean_nll=3.145201 ppl=23.2243 top1=129/315`;
  `--kv f16` 316/316 byte-identical s188 kvf16 —
  `mean_nll=3.088904 ppl=21.9530 top1=127/315` (not an
  improvement claim; s188/s204).
- pp128/gen128 `--load-threads` 1/2/4 both modes: f32
  gen_sha **`6f9867799d6f`** ×3 (bit-identical v17),
  f16 **`4a9dee8c4031`** ×3 (exact s149/s192 numerics);
  weights line identical modulo `load_threads`.
- Paris ids identical both modes; bad `--kv` rejected;
  guard tests 13/13 + CLI `--temp nan` rejects.
  ALL GATES PASS.

Remaining: quiet paired re-bench both modes (promotion
gate), `kv16_load` inf/NaN, `--kv auto` threshold,
notebook rule-11 entry on promotion; audit items 2–3
strictness still pinned accepted, separate candidates.

## Reproduce

```sh
bash build.sh     # transform + guard tests, bins to /tmp/s255
python3 check.py  # strict probes + score + gen gates
```

Model `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`,
compiler `~/workspace/openrattle-01736db1/rattle/build/rattle`.
