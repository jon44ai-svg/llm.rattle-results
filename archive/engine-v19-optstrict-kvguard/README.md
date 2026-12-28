# engine-v19-optstrict-kvguard (s276+s277)

Candidate: `engine-v19-full-combine-strict` (s255) + two exact
hardening transforms. Anchor-asserted `transform.py`; banner
`v19-optstrict-kvguard`. Not promoted; notebook rule-11 owed on
promotion.

## s276 opt_* strict
Present-but-wrong-type known optional keys now reject instead of
silently reading as absent (s236 audit P1): `general.alignment`
(parse reject), `qwen3.attention.value_length`,
`qwen3.rope.dimension_count`, `tokenizer.ggml.model`/`.pre`/
`.tokens`/`.merges`/`bos_token_id`/`eos_token_id`/
`add_bos_token` (named fail). Known-but-unimplemented semantic
keys reject by name: `qwen3.rope.scaling.factor`,
`qwen3.attention.sliding_window`, `tokenizer.ggml.add_eos_token`.
Missing optional keys still accept (pinned policy).

## s277 kv16 inf/NaN guard
`kv16_load` finite trick mapped inf/NaN f16 lanes to finite
~65536–98304. Exponent-all-ones lanes now blend true inf/NaN
bits (sign+payload preserved); finite lanes unchanged. Python
model of the formula exhaustive over all 65,536 f16 patterns:
0 mismatches vs IEEE f16→f32 (incl. signed zero).

## Gates (`check.py`, `gates.txt`) [VM t1]
- Build unproved -O3 pinned compiler, 871,216 B, exactly one
  known simplify note (`attn_head_prefill_simd_f16`).
- s236 probes 106 + 5 extra: 17 gap cases flip to reject
  (6 s240 duplicate/overlap + 8 opt wrong-type + 3 unimplemented);
  all other verdicts unchanged.
- pp128/gen128 load-threads 1/2/4 both modes exact:
  f32 `gen_sha 6f9867799d6f`, f16 `4a9dee8c4031`.
- `--score` byte-identical both modes (ppl 23.2243 / 21.9530,
  latter not an improvement claim); Paris ids identical.
- No speed claim (contended; kv16 guard adds mask+select per
  16-lane load in f16 attention — price in quiet bench).
