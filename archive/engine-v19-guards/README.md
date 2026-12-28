# engine-v19-guards (s217)

v19-topk stack (s189: i16fix + fusedrope + argmax + simdquant
+ topk) with the s208 P0 extreme guards
(`docs/PRODUCER-OBLIGATIONS.md` P0 #1–#5) stacked on top.
Candidate only — promotion is Jon's call, gated on the same
quiet paired run as v19-topk (bench-quiet, s185/s214), which
must also price the guard cost.

`transform.py` runs the five sibling anchor transforms exactly
as `engine-v19-topk/transform.py` does, then applies the
guards with anchors adapted to the stacked source (the s208
transform anchors on v17 text simdquant/topk replace):

| P0 | Site in stack | Guard |
|---|---|---|
| #1 quantizer H | SIMD `quantize_block` (live choke point) + dead scalar reference | scalar per-element finite loop at entry (a NaN never wins `simd_max`); amax == 0 or ≥ 2^-121 after SIMD reduction |
| #2 softmax denom | 6 attention sites + sampler | `denom > 0` finite (anchors unchanged from s208) |
| #3 RMSNorm ss | `rmsnorm_into`, `head_norm_fast`, `rmsnorm_quant_fused` + fusedrope's `qk_norm_rope_kv` q/k loops | `ss` finite — 5 sites, 2 more than s208 could see |
| #4 stale acts | `quantize_input` `cols%256!=0` fallback | poison `acts[].d = NaN` |
| #5 NaN temp | `sample_token` entry (topk version) | reject NaN temp |

Cost shape: 256 finite branches per quantize block (scalar
loop ahead of the SIMD quantizer — the one place the stack
makes guards more expensive than on v17), one branch per
head/norm elsewhere. No normal-path arithmetic changed.
Result: `engine.rt` 6831 lines, sha256
`cace72fe3fb7f85eb1204e1a1761c4ba4a3bf67515db07ed17281bf47ae80e7b`,
transform deterministic across runs.

## Gates [VM t1]

- Build (`build.log`): unproved -O3, pinned compiler
  01736db1, zero `simplify` notes; binary 751,856 B
  (v17 ref 747,656 B as built here).
- Guard tests (`test_guards.txt`): extracts the actual SIMD
  `quantize_block` + guard code from generated `engine.rt`,
  13 process cases — normal/zero/amax exactly 2^-121/denom/ss
  pass; quantize NaN/inf/tiny, denom 0/NaN/inf, ss inf/NaN
  reject with `error: guard: …`; CLI `--temp nan` rejects
  loudly. ALL PASS.
- Identity vs fresh-built v17 (`gates.txt`, `check.py`):
  Paris greedy correct; pp128/gen128 greedy gen_sha
  **`6f9867799d6f`**; seeded temp/top-k ids identical
  (3 prompts × 3 configs gen24, edges k=1/k=300/k=0,
  `--debug` k=3 top5+gen). ALL GATES PASS under sibling
  contention (see gates.txt loadavg) — identity gates are
  contention-proof; no speed claim made here.

## Reproduce

```sh
bash build.sh     # transform + guard tests, bins to /tmp/s217
python3 check.py  # identity gates vs v17 ref [VM t1]
```

Model `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`, compiler
`~/workspace/openrattle-01736db1/rattle/build/rattle`
(unproved -O3). Notebook candidate list (rule 11) should gain
this dir when promoted; quiet bench must include it to price
the scalar finite loop vs plain v19-topk.
