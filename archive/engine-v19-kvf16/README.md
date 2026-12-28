# engine-v19-kvf16 (s192)

**Numerics change — NOT bit-identical to v17/v19.** K/V are
stored f16 (RNE on write, dequantised in attention, s149).
Quality gate s188 verdict: FLAG (ship behind a flag; no
measurable degradation on 315-token ppl + QA 7/8 both).
Runtime flag-gating is not feasible without duplicating every
attention signature/body (cache element type is static), so
this is a separate candidate dir; promotion is Jon's call
after the quiet paired bench (s185 harness / s190).

Stack (`transform.py`, each sibling anchor-asserted, labels
normalised between stages): i16fix (s181) → fusedrope (s146)
→ argmax (s153) → simdquant (s183) → topk (s182) → kvf16
(s149). engine-v19-topk (s189) was not in main at claim time;
stages 1–5 reproduce it.

Conflict resolved in the stack: fusedrope moved KV writers
into `qk_norm_rope_kv` (SIMD f32 stores direct to cache), so
kvf16's writer anchors are gone. `adapt_qk_norm_rope_kv`
rewrites that fn first (sig `&mut [u16]`; SIMD results via
`to_array()` + scalar `f32_to_f16` per lane; fallback stores
quantised), then kvf16's transform runs with only its two
writer substitutions skipped — all other anchors and its
no-raw-cache-element assertions still fire. The f32 values
quantised are exactly fusedrope's, so numerics equal
kvf16-alone.

## Gates [VM t1] (`gates.py`/`gates.txt`, vs kvf16-alone)

- Paris correct, ids identical to kvf16-alone.
- pp128/gen128 greedy gen_sha `4a9dee8c4031` (= s149 kvf16;
  v17 is `6f9867799d6f`, divergence is the f16 rounding).
- Seeded temp/top-k ids identical to kvf16-alone (incl.
  pp128 gen64 t0.7 k40); `--debug` top5 identical.
- PPL spot check (s188 `--score` stack on this engine.rt):
  Gettysburg ppl 21.9530, matching s188 kvf16 exactly
  (v17 baseline 23.2243).
- Build: unproved -O3 pinned compiler, binary 780,720 B,
  one `simplify` note in `attn_head_prefill_simd` — same
  note as s149 kvf16-alone, not introduced by the stack.
- KV bytes/token 114,688 (half of f32 229,376).

Stack interaction found by the ppl gate: fused argmax (s153)
skips logits, silently breaking s83 `--score` when stacked;
`gates.py` disables fused argmax under `--score` (like
`--debug`) in its test stack. Anyone merging `--score` into
a v19-class engine must do the same.

No speed claim: absolutes under sibling contention are
unquotable; quiet paired bench vs v19-topk/v17 is the
adoption gate, plus s149's open items (kv16_load inf/NaN
non-preservation, simplify note).

Reproduce: `bash build.sh` (binaries to /tmp/s192; also
build engine-v18-kvf16/engine.rt as /tmp/s192/engine_kvf16),
then `python3 gates.py`.
