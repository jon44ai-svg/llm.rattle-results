# engine-v19-full-kvflag-parload2 (s246, 2026-12-27)

The s234 promotion-shaped candidate (`engine-v19-full-kvflag/`:
v19-topk stack + parload + P0 guards + runtime `--kv f32|f16`)
re-stacked with s229 parload2 in place of s202 parload —
closing the adoption packet's "re-stack parload2 first?"
sub-choice (`docs/ADOPTION-2026-12-27.md`). Loader is now
disjoint-slice in-place fill: no fragment-concat copy at any
thread count, `--load-threads 1` runs the exact v17 serial
fill (s202's ~1.15× t1 concat penalty gone by construction).
s234's dir is untouched; this supersedes it as the candidate.
Promotion is Jon's call, gated on the quiet paired run
(bench-quiet) pricing guard finite loop + f16 short-ctx
neutrality in this one binary; `--kv auto` remains
unimplemented (threshold is Jon's policy call, s228).

`transform.py` reimplements nothing: it exec-imports sibling
transforms with inputs/outputs redirected, every anchor
assertion firing — (1) `engine-v19-full/transform.py` (s222)
with `STAGES[-1]` swapped `engine-v18-parload` →
`engine-v18-parload2` (parload2 CLI plumbing is byte-identical
to s202's, so downstream anchors fire unchanged), giving the
full-parload2 intermediate (7,138 lines, sha256 `d6de4359…`);
(2) `engine-v19-full-kvflag/transform.py` (s234) with its
input/sha-pin redirected to that intermediate; (3)
anchor-asserted label edits (header/banner/crate). Markers
assert parload2-only code (`fill_q4_serial`/`fill_q6_serial`,
`from_raw_parts_mut`) and zero `extend_from_slice` (no
fragment concat anywhere). Result: `engine.rt` 7,934 lines,
sha256 `eadcbd29…bc6b`, deterministic;
`tools/check_transforms.py` 22/22.

## Gates (`gates.txt`, `test_guards.txt`) [VM t1/t2/t4 load]

Identity gates are contention-proof (loadavg ~6.3 at start;
wall times are not speed claims).

- Build (`build.log`): unproved -O3, pinned compiler
  01736db1; exactly one `simplify` note,
  `attn_head_prefill_simd_f16` — same as s149/s192/s228/s234.
  Binary 867,192 B (s234 862,656 B).
- pp128/gen128 at `--load-threads` 1/2/4, both modes:
  `--kv f32` (lt1 = bare default) gen_sha **`6f9867799d6f`**
  ×3 — bit-identical v17/s234; `--kv f16` gen_sha
  **`4a9dee8c4031`** ×3 — exactly s149/s192/s234 f16
  numerics. Banners `kv=f32` 229,376 / `kv=f16` 114,688
  B/token.
- Weights line identical modulo `load_threads` in all six
  runs (repack, 168 Q4 + 29 Q6, fallback 0, orig
  390,491,136 B, repacked 457,668,608 B) — parload2 store
  byte-identical to serial in the full stack.
- Paris ids identical both modes (10/10); `--attn w`/`exact`
  under `--kv f16` complete with Paris; seeded
  (0.7/k20/s42) default == explicit f32, sha `be6313cde0d2`
  (= s234 seeded); `--kv q8` rejected, exit 1.
- Guard tests: 13/13 extracted cases + CLI `--temp nan`
  rejects. ALL PASS.

Component evidence carries over, not re-measured: top-k
paired temp decode 1.72–2.76× (s182/s193), parload2 paired
warm load t1 0.888 / t2 0.450 / t4 0.376 vs serial (s229,
contended), KV-f16 quality FLAG/no measurable degradation
(s188/s204), guard cost unmeasured (s217). Remaining gates:
quiet paired re-bench of this dir (both `--kv` modes) vs
v17; `kv16_load` inf/NaN non-preservation (assert or
document); notebook candidate list (rule 11) should gain
this dir when promoted.

## Reproduce

```sh
bash build.sh     # transform + guard tests, bins to /tmp/s246
python3 check.py  # both-mode x load-threads gates
```

Model `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`, compiler
`~/workspace/openrattle-01736db1/rattle/build/rattle`
(unproved -O3).
