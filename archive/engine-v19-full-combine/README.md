# engine-v19-full-combine (s252, 2026-12-27)

Single promotion candidate combining s246 + s247:
`engine-v19-full-kvflag-parload2` (v19-topk stack + s229
parload2 disjoint-slice load, no fragment concat, t1 = v17
serial fill + P0 guards + runtime `--kv f32|f16`) with s83
`--score` teacher-forced NLL, which s247 had stacked only
on the s234 parload form. s246/s247 dirs untouched; this
supersedes both as the candidate. Promotion is Jon's call,
gated on quiet paired re-bench both `--kv` modes;
`kv16_load` inf/NaN and `--kv auto` threshold unchanged.

`transform.py` reimplements nothing: exec-imports s247's
score transform (ten s83 anchor substitutions, usage
anchors adapted for `[--kv f32|f16]`, fused argmax disabled
under `--score`) with input sha256-pinned to the committed
s246 `engine.rt`, then anchor-asserted label edits; markers
assert parload2-only code + zero `extend_from_slice` +
score path. `engine.rt` 7,970 lines, sha256 `79fa7c0a…a6ba`,
deterministic; `tools/check_transforms.py` 25/25.

## Gates (`gates.txt`, `test_guards.txt`, `build.log`)

Identity gates, contention-proof (loadavg ~1.8/4.1/4.8 at
start); no speed claim. [VM t1/t2/t4 load]

- Build unproved -O3 pinned compiler 01736db1, 866,720 B;
  exactly one `simplify` note, `attn_head_prefill_simd_f16`
  (known s149/s192/s228/s234/s246 note).
- `--score` Gettysburg: f32 316/316 lines byte-identical
  v17 — `mean_nll=3.145201 ppl=23.2243 top1=129/315`;
  `--kv f16` 316/316 byte-identical s188 kvf16 —
  `mean_nll=3.088904 ppl=21.9530 top1=127/315` (not an
  improvement claim; s188/s204).
- pp128/gen128 `--load-threads` 1/2/4 both modes: f32
  gen_sha **`6f9867799d6f`** ×3 (bit-identical v17), f16
  **`4a9dee8c4031`** ×3 (exact s149/s192 numerics).
- Paris both modes; bad `--kv` rejected; guard tests
  13/13 + CLI `--temp nan` rejects. ALL PASS.

## Reproduce

```sh
bash build.sh     # transform + guard tests, bins to /tmp/s252
python3 check.py  # score + gen gates, both modes
```

Model `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`, compiler
`~/workspace/openrattle-01736db1/rattle/build/rattle`.
Notebook rule-11 entry owed on promotion.
