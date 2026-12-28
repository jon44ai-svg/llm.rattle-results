# engine-v19-full-kvflag-parload2-strict (s251, 2026-12-27)

The s246 promotion-shaped candidate
(`engine-v19-full-kvflag-parload2/`: v19-topk stack +
parload2 + P0 guards + runtime `--kv f32|f16`) with the s240
GGUF strict-directory checks stacked on top — closing the
caveat that strict (`engine-v18-ggufstrict/`) was only
stacked on v17. Duplicate metadata keys, duplicate tensor
names, and overlapping tensor extents now clean-reject in
`parse_header` (reference-loader parity, s236 audit P1);
load-time O(n²) over ~32 KV / ~310 tensors, valid-file
arithmetic untouched. s246's dir is untouched; this
supersedes it as the promotion candidate. Promotion is
Jon's call, gated on the quiet paired run (bench-quiet)
both `--kv` modes; `--kv auto` remains unimplemented
(threshold is Jon's policy call, s228); `--score` is not in
this dir (s247 stacked it on s234 — re-stack at promotion
if wanted in the shipped binary).

`transform.py` applies s240's three substitutions,
anchor-asserted exactly once, to the committed s246
`engine.rt` (sha256-pinned `eadcbd29…bc6b`; drift breaks
loudly), plus the banner label. `parse_header` was indeed
untouched by the v19 stack, as s240 predicted. Result:
`engine.rt` 7,975 lines, sha256 `efd43ff8…edbe`;
`tools/check_transforms.py` 25/25 incl. this dir.

## Gates (`gates.txt`) [VM t1 gen, t1/t2/t4 load]

Identity gates are contention-proof (loadavg 2.1→7.9;
wall times are not speed claims).

- Build (`build.log`): unproved -O3, pinned compiler
  01736db1; exactly one `simplify` note,
  `attn_head_prefill_simd_f16` — same as s149/s228/s234/
  s246, strict checks add none. Binary 867,672 B
  (s246 867,192 B).
- Strict probes: full s236 suite, 106 cases — exactly the
  six duplicate/overlap `gap` cases flip to reject, all
  other verdicts unchanged; + s240's 5 extra cases
  (duplicate unknown key, duplicate identical tensor,
  partial/tail overlap, adjacent control) as expected.
  Same assertion as `engine-v18-ggufstrict/check.py`, now
  against the full-stack binary.
- pp128/gen128 at `--load-threads` 1/2/4, both modes:
  `--kv f32` (lt1 = bare default) gen_sha **`6f9867799d6f`**
  ×3 — bit-identical v17/s246; `--kv f16` gen_sha
  **`4a9dee8c4031`** ×3 — exactly s149/s192/s246 f16
  numerics. Banners `kv=f32` 229,376 / `kv=f16` 114,688
  B/token.
- Weights line identical modulo `load_threads` in all six
  runs (repack, 168 Q4 + 29 Q6, fallback 0, orig
  390,491,136 B, repacked 457,668,608 B).
- Paris ids identical both modes (10/10); `--kv q8`
  rejected, exit 1. ALL GATES PASS.

Component evidence carries over, not re-measured: top-k
paired temp decode 1.72–2.76× (s182/s193), parload2 paired
warm load (s229), KV-f16 quality FLAG/no measurable
degradation (s188/s204), guard cost unmeasured (s217),
strict fuzz corpus identical counts on v17 base (s240).
Remaining gates: quiet paired re-bench of this dir (both
`--kv` modes) vs v17; `kv16_load` inf/NaN
non-preservation (assert or document); notebook candidate
list (rule 11) should gain this dir when promoted; audit
items 2–3 strictness (opt_* wrong-type, unimplemented
keys, shape policy, bos/eos, BOOL/UTF-8) still pinned
accepted, separate candidates.

## Reproduce

```sh
bash build.sh     # transform + binary to /tmp/s251
python3 check.py  # strict probes + both-mode x load-threads gates
```

Model `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`, compiler
`~/workspace/openrattle-01736db1/rattle/build/rattle`
(unproved -O3).
