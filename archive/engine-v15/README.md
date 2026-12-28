# engine-v15 — v14 + repack prefill slices (Q6 n8 + Q4 vec epilogue) (2026-12-27)

Machine/threads: **VM (AMD EPYC 9D64, 4 vCPU), single thread
`taskset -c 1/2/3` [VM t1]**, unproved Rattle build
(`--unproved -O3`, ~4 s), real `Qwen3-0.6B-Q4_K_M.gguf`.
Derived from `../engine-v14/engine.rt` by anchor-asserted
`transform.py` (run by `build.sh`; 6,253 vs 6,085 lines).
Nothing published, no Colab, nothing edited outside this dir.

Run: `bash build.sh && taskset -c 2 ./engine_v15
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf --prompt "What is
the capital of France?" --gen 32` (repack default, both
slices); bench: `CPU=2 ROUNDS=5 GEN=128 python3 bench.py`
(main), probes `CPU=3 ROUNDS=7 GEN=8 LOGTAG=_probe`,
`CPU=1 ROUNDS=7 GEN=8 LOGTAG=_probe2`; bit-identical +
simplify gate: `python3 check.py` (8 `run_*.txt` logs vs
same-named v14 logs: Q1 chatml gen32 {repack, orig-drop} x
{simd, `--attn w --debug`}, pp128 `--ids` gen128
`--attn w --debug` {`--chunk 128`, orig-drop}, tail13
first-13-ids gen16 `--attn w --debug` both modes).

## What changed vs v14 (repack prefill only; orig = control)

1. **Repack Q6 n8 tile**: `rep_q6_n8v` copied verbatim from
   `../perf-repack-q6n8/variants.rt` (transform extracts it
   anchor-asserted, renamed `matmat_rep_q6_n8`, 161 lines;
   prototype paired 1.78x vs `matmat_rep_q6` [VM t1],
   bit-exact). Dispatch in `matmat_any` rep_kind==2 branch
   per recipe: `rep.r == 32 && rep.rows % 32 == 0 &&
   t_count % 32 == 0` -> n8, else `matmat_rep_q6` fallback.
   Same transpose/integer order/epilogue association
   (`ov + dv*splat(d)*t_acc.cast` = scalar `at.d*d*t_arr`).
2. **Repack Q4 vector epilogue**: `matmat_rep_q4` anchor/
   shape matched v14's orig fix exactly (accumulators
   `s_acc_i`/`m_acc_i`), so applied, not skipped: scalar
   `to_array()` lane loops -> `ov + dv*(splat(ds[i])*
   s_acc_i.cast::<f32>() - splat(dmins[i])*m_acc_i.cast)`,
   same per-lane ops/association as scalar
   `out += at.d*(ds*s - dmins*m)`, bit-identical.

Orig-drop path, decode, layouts, attention/norms/etc
untouched. Banner/usage/`v15 attn=` labelling. Binary
739,200 vs 706,384 B.

## Gate: simplify refusal absent — PASS (both slices)

`build.log` contains **zero simplify notes at all**:
`engine.rt written: 6253 lines (v14 6085, n8 fn 161 lines)`
/ `note: this build checks no proof...` / `build rc=0`.
`check.py` fails on a note naming `matmat_rep_q6_n8` or
`matmat_rep_q4`.

## Correctness / ids (bit-identical to v14)

`python3 check.py` -> **CHECK PASS** (`check.txt`; simplify
gate + 8/8 log pairs, volatile lines stripped):

- Q1 Paris both modes x {simd, w-debug}: gen_sha
  `1b5d1aac0789`, w-debug checksum
  `-18227157389004.9257812500` — identical to v14.
- pp128 gen128 `--attn w --debug` both modes: checksum
  `-1477719662488382.5`, gen_sha `dec864eb86fb` identical.
- Tail13 both modes: checksum `-8442352725495.5458984375`,
  gen_sha `3a362b0f6531` identical.
- Bench gen128 gen_sha single value **`6f9867799d6f`**
  across all contenders/rounds (probe gen8 `e1fb5bee642d`).

## Timings [VM t1] pp128, paired vs v14 same mode

Sibling contention throughout (loadavg ~1.1–1.8; steal
phases hit individual runs, e.g. main-bench v14rep pp
35.6–38.3 in 3/5 rounds vs 50.6–51.3 clean).
**Paired same-round ratio is the claim; absolutes are
phase-dependent.** Repack = beneficiary, orig = control.

| run | rep pp v14 -> v15 (medians) | paired rep | paired orig (control) |
|---|---|---:|---:|
| main gen128 x5 cpu2 (steal) | 38.32 -> 56.51 | 1.357 [1.116–1.509] | 0.899 [0.729–1.393] |
| probe gen8 x7 cpu3 | 52.21 -> 59.97 | **1.145** [0.795–1.608] | 0.943 [0.860–1.006] |
| probe2 gen8 x7 cpu1 (clean) | 52.58 -> 60.01 | **1.143** [1.098–1.173] | 1.015 [0.888–1.277] |
| **pooled probes n=14** | — | **1.144** | 0.990 |

Probe2 is the cleanest: v14rep absolutes tight
51.39–53.15, v15rep 57.72–61.43, all 7 paired > 1.09.
Probe rounds 3–7 (excl. steal-hit r1/r2) 1.114–1.175.
Decode untouched, paired medians 0.977–0.992 (control).
RSS unchanged: repack ~495,936–513,844 KiB, orig
~872,660–872,848 KiB both versions.

Attribution: combined gain +14.4% pooled exceeds the
Q6-only projection (+~6.2% pp from 1.78x kernel), implying
the Q4 vector epilogue contributes roughly the other
~+8% in repack mode (vs +4.3% for the same epilogue in
orig mode in v14 — repack scalar epilogue evidently cost
more). Per-slice ablation builds were not run; attribution
is inference from the prototype projection, not isolated
measurement. Repack pp ~60.0 now vs orig ~65–68 [VM t1]:
gap narrowed, not closed.

## Verdict: SHIP v15 (both slices)

- Slice 1 (Q6 n8): SHIP — simplify PASS, bit-identical,
  dispatch+fallback per recipe.
- Slice 2 (Q4 vec epilogue): SHIP — anchor matched,
  simplify PASS, bit-identical.
- **Repack pp128 paired +14.4% pooled probes (n=14,
  ~52.2–52.6 -> ~60.0 tok/s [VM t1])**, orig control
  pooled 0.990, gen_sha `6f9867799d6f` unchanged.
- Caveats: absolutes steal-phase dependent — rerun quiet
  to pin pp; per-slice split inferred, not ablated;
  retest on 3450U AVX2 / NEON before trusting transfer
  (portable SIMD only, no zmm/vpdpbusd per prototype).
