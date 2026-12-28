# engine-v19-full-kvflag (s234, 2026-12-27)

The promotion-shaped candidate in one dir: engine-v19-full
(s222 — v19-topk stack + s202 parload + s208 P0 guards) with
s228's runtime `--kv f32|f16` flag stacked on top. Adoption
Decision 2 (`docs/ADOPTION-2026-12-27.md`: KV-f16 behind a
flag, default off) no longer needs a separate kvf16 dir or a
v17-base prototype; `--kv auto` remains deliberately
unimplemented (threshold is Jon's policy call, s228 README).
Promotion is Jon's call, gated on the quiet paired run
(bench-quiet s185/s214) pricing guard finite loop + parload
t1 concat + f16 short-ctx neutrality in this one binary.

`transform.py` takes the committed
`engine-v19-full/engine.rt` as input, sha256-pinned
(`b47d25ec…68fb`; drift there breaks this loudly), and applies
anchor-asserted edits. Flag mechanics are s228's, reused:
HELPERS (`f32_to_f16`/`kv16_load`) and `f16_attn_block` (five
attention fns s149-converted to `_f16` copies, 64 `kv16_load`
sites) are exec-imported from `engine-v18-kvflag/transform.py`.
Adaptations forced by stages s228 didn't have:

- **fusedrope (s146)**: KV writer is `qk_norm_rope_kv`, not
  inline writers. It gains `kcache16/vcache16/kv_f16` params;
  d==128 branches once per (token, head, c) — f32 keeps the
  direct SIMD `copy_to_slice` stores, f16 goes via
  `to_array()` + scalar `f32_to_f16` per lane (s192's
  adaptation, so quantised values are exactly fusedrope's
  f32 values RNE'd); d!=128 fallback branches per element.
- **guards (s208)**: `guard_denom` sites inside the attention
  fns ride into the generated `_f16` copies (generated from
  full-stack text); exact-mode reads keep their guards and
  gain s228's per-element cache branch.
- **parload (s202)**: `--kv` joins the value-flag list/parse
  chain beside `--load-threads`; no interaction.

Storage/dispatch as s228: dual `kcache32/vcache32` +
`kcache16/vcache16`, only the selected pair allocated
(229,376 vs 114,688 B/token, banner-printed), one predictable
`if kv_f16` per layer/phase at the attention call sites, no
per-element branch in SIMD paths, fixed per run, bad value
rejected loudly. Result: `engine.rt` 7,766 lines, sha256
`1cc90e00…54ead`, deterministic across reruns.

## Gates (`gates.txt`, `test_guards.txt`) [VM t1]

Identity gates are contention-proof (loadavg ~6–8 during the
run; wall times in gates.txt are not speed claims).

- Build (`build.log`): unproved -O3, pinned compiler
  01736db1; exactly one `simplify` note,
  `attn_head_prefill_simd_f16` — the same note s149/s192/s228
  carry; f32 originals clean. Binary 862,656 B (v19-full
  808,376 B, +6.7% for carrying both attention paths).
- Default pp128/gen128: gen_sha **`6f9867799d6f`**, banner
  `kv=f32 kv_bytes_token=229376` — bit-identical v17/full.
- `--kv f16` pp128/gen128: gen_sha **`4a9dee8c4031`**, banner
  `kv=f16 kv_bytes_token=114688` — exactly s149/s192
  kvf16 numerics in the full stack, not a drifted copy.
- Explicit `--kv f32` ids == default prefix; seeded
  (0.7/k20/s42) default == explicit f32 (sha `be6313cde0d2`,
  same as v19-full's seeded gate).
- Paris ids identical both modes (10/10); `--attn w` and
  `--attn exact` under `--kv f16` complete with Paris;
  `--kv q8` rejected, exit 1, named error.
- Guard tests: 13/13 extracted cases + CLI `--temp nan`
  rejects. ALL PASS.

Component evidence carries over, not re-measured: top-k
paired temp decode 1.72–2.76× (s182/s193), parload paired
warm load 0.60–0.69× in-stack (s218), KV-f16 quality gate
FLAG/no measurable degradation (s188/s204: 2,605-token
corpus), guard cost unmeasured (s217). Remaining gates:
quiet paired re-bench of this dir (both `--kv` modes) vs
v17/v19-topk; `kv16_load` inf/NaN non-preservation
(assert or document); notebook candidate list (rule 11)
should gain this dir when promoted.

## Reproduce

```sh
bash build.sh     # transform + guard tests, bins to /tmp/s234
python3 check.py  # both-mode identity gates [VM t1]
```

Model `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`, compiler
`~/workspace/openrattle-01736db1/rattle/build/rattle`
(unproved -O3).
