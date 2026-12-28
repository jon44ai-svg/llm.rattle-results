# engine-v18-guards — s208: P0 extreme guards candidate

Implements `docs/PRODUCER-OBLIGATIONS.md` P0 #1–#5 as loud
`fail()` asserts (anchor transform from `../engine-v17/engine.rt`,
banner only otherwise). Guards fire only on inputs that silently
produced wrong answers in v17; normal-path arithmetic is
untouched. Candidate only — adoption is Jon's call (P0 was
"engine change, Jon's call").

## Guards

| P0 | Site | Guard |
|---|---|---|
| #1 quantizer H | `quantize_block` (choke point: row/repack/fused all route here) | every activation finite (`x*0==0` iff finite; per-element because a NaN never wins amax), and amax == 0 or ≥ 2^-121 (else `iscale` overflows, s174) |
| #2 softmax denom | 6 attention sites (decode/prefill × pair/simd/scalar) + sampler | `denom > 0` and finite after each exp loop (all-−inf/+inf/NaN/sentinel-underflow NaN'd all outputs, s176) |
| #3 RMSNorm ss | `rmsnorm_into`, `head_norm_fast`, `rmsnorm_quant_fused` | `ss` finite before `inv` (ss overflow silently zeroed the norm, s175) |
| #4 stale acts | `quantize_input` `cols%256!=0` fallback | poison `acts[].d = NaN` so mistaken consumption propagates NaN loudly |
| #5 NaN temp | `sample_token` entry | reject NaN temp (tiny→one-hot, inf→uniform stay defined; CLI f32 parse already rejects `nan`/`inf`, this is defense for non-CLI callers) |

Cost shape: one branch per quantize element (in the existing amax
loop), per head (denom), per norm (ss). No other arithmetic
changed.

## Gates

- `test_guards.py` (`test_guards.txt`): extracts the actual
  guard/quantize code from the generated `engine.rt`, compiles
  it, runs 13 cases as separate processes — normal/zero/amax
  exactly 2^-121/denom/ss pass; quantize NaN, inf, tiny amax
  (1e-38), denom 0/NaN/inf, ss inf/NaN all reject with
  `error: guard: …`. CLI `--temp nan` rejects loudly
  (`bad --temp`, parser-level). ALL PASS.
- Build (`build.log`): unproved -O3, pinned compiler 01736db1,
  zero `simplify` notes; binary 747,904 B (v17 747,392 B).
- Paris: "The capital of France is **Paris**" [VM t1].
- Bench/gen_sha (`bench.txt`): pp128 gen128, both modes,
  taskset -c 3 [VM t1], **gen_sha `6f9867799d6f` all 4 runs** —
  bit-identical normal inputs. One round only under severe
  sibling contention (loadavg 5.4–8.4, absolutes ~7x depressed);
  paired ratios rep pp 1.029 / dec 0.962, orig pp 1.038 /
  dec 1.143 [VM t1] are noise — no cost claim; quiet paired
  re-bench (bench-quiet) before quoting guard cost.

## Reproduce

```bash
cd engine-v18-guards
bash build.sh            # transform + guard tests + bins to /tmp/s208
ROUNDS=1 python3 bench.py 2>&1 | tee bench.txt
```

Files: `transform.py`, `engine.rt` (generated), `build.sh`,
`build.log`, `test_guards.py/.rt/.txt`, `bench.py`, `bench.txt`.
Binaries in /tmp/s208, not committed.
