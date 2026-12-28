# engine-v16 — v15 + Q4 decode slice-meta16-u8 (2026-12-27)

Machine/threads: **VM (AMD EPYC 9D64, 4 vCPU), single thread
`taskset -c 1/2/3` [VM t1]**, unproved Rattle build
(`--unproved -O3`, ~4.5 s), real `Qwen3-0.6B-Q4_K_M.gguf`.
Derived from `../engine-v15/engine.rt` by anchor-asserted
`transform.py` (run by `build.sh`; 6,314 vs 6,253 lines).
Nothing published, no Colab, nothing edited outside this dir.

Run: `bash build.sh && taskset -c 2 ./engine_v16
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf --prompt "What is
the capital of France?" --gen 32`; bench:
`CPU=2 ROUNDS=7 GEN=128 python3 bench.py` (main),
`CPU=3 ... LOGTAG=_probe`, `CPU=1 ... LOGTAG=_probe2`,
`ONLY=rep CPU=2 ROUNDS=10 LOGTAG=_repab` (repack-only
AB/BA); bit-identical + simplify gate: `python3 check.py`
(8 `run_*.txt` logs vs same-named v15 logs).

## What changed vs v15 (decode Q4 only)

Per `../perf-decode-next/README.md` recipe (stream paired
1.026 [VM t1], projected decode +1.4%):

1. `RepQ4Nib64` gains `scales16`/`mins16: Vec<i16>` (same
   [rg][blk][j][e|o] order, cast from same `scale_min`
   values); u8 `scales`/`mins` kept for prefill
   `matmat_rep_q4`/`embed_any`. Emitted by **both**
   constructors — `convert_q4_nib64` (orig-drop) and
   `repack_stream` (streaming repack; recipe named only
   the former). `repq4nib64_bytes` includes them.
2. `q4_sm_nib64` body = `q4_sm_slice_meta16_u8` extracted
   verbatim from `../perf-decode-next/body.rt`, renamed,
   `meta.scales/mins` -> `rep.scales16/mins16`, meta param
   dropped; wrapper unchanged. Slice-hoisted addressing,
   k-unroll x8/half, i16 meta epilogue; same integer
   ops/order, bit-identical S/M.

**Size correction:** keeping u8 AND adding i16 copies is
+32 B/Q4 row-block, **+47,710,208 B (+45.5 MiB)**, not
+23.9 MB. The perf README's +23.9 MB = i16 *replacing* u8
(152->168 B/block); its "keep u8 ... same total bytes" is
an arithmetic error. Measured: repacked_bytes
457,668,608 -> 505,378,816 both modes; RSS end repack
~513,900 -> ~560,456 KiB (+46,556 KiB), orig maxrss
872,824 -> 919,388 KiB. Dropping u8 (switch the two scalar
readers `matmat_rep_q4`, `embed_any` to scales16/mins16)
would halve this to +23.9 MB; decode traffic unchanged
either way. Binary unchanged 739,200 B.

## Gate: simplify refusal absent — PASS

`build.log`: zero simplify notes at all. `check.py` fails
on a note naming `q4_sm_nib64`; none present.

## Correctness / ids (bit-identical to v15)

`python3 check.py` -> **CHECK PASS** (`check.txt`; 8/8 log
pairs, volatile + repacked/resident bytes normalized):

- Q1 Paris both modes x {simd, w-debug}: gen_sha
  `1b5d1aac0789` identical.
- pp128 gen128 `--attn w --debug` both modes: checksum
  `-1477719662488382.5`, gen_sha `dec864eb86fb` identical.
- Tail13 both modes: gen_sha `3a362b0f6531` identical.
- Bench gen128 gen_sha single value **`6f9867799d6f`**
  across all 4 benches, both modes, all rounds.

## Timings [VM t1] pp128 gen128, paired v16/v15 same mode

Steal phases throughout (loadavg start 2.12 main, 0.70
probe, 0.33 probe2, ~0.4-1.0 repab; absolutes swing
decode 17-32 tok/s in main). **Paired same-round median
is the claim.** Decode = beneficiary both modes (same
kernel/weights; mode only changes prefill path/layout),
prefill = control.

| bench | rep dec | orig dec | rep pp (ctl) | orig pp (ctl) |
|---|---:|---:|---:|---:|
| main x7 cpu2 (steal) | 0.989 | 1.063 | 1.008 | 1.016 |
| probe x7 cpu3 | 1.011 | 0.988 | 0.998 | 1.009 |
| probe2 x7 cpu1 | 1.037 | 0.961 | 1.001 | 0.956 |
| repab x10 cpu2 AB/BA | 0.991 | — | 1.001 | — |
| **pooled** | **1.004 (n=31, geo 1.005, 17/31 wins)** | **0.988 (n=21, geo 0.996)** | **1.000 (n=31)** | **0.991 (n=21)** |

All-mode pooled decode median **0.996** (n=52, geomean
1.001, 25/52 wins). Prefill control clean in repack
(1.000, as designed — u8 path untouched); orig pp/dec
both ~0.99, and v15 orig decode absolutes ran ~5% above
v15 rep in probes while v16 orig ~= v16 rep — a
layout/phase effect larger than the kernel slice, which
is why orig and rep disagree. Clean absolutes: rep dec
v15 ~29.0-29.9 -> v16 ~29.5-29.7 tok/s medians [VM t1].

So the projected +1.4% decode does **not** resolve at
engine level here: repack (default mode) pooled +0.4%
median, inside paired noise (per-round ratios 0.92-1.12
even in repab). This does not refute the prototype
stream kernel ratio 1.026 (isolated, 25 rounds/shape);
it says engine integration + layout + steal noise eat
or mask it on this VM tonight.

## Verdict: HOLD — do not ship v16 as-is

- Correctness/simplify: PASS, bit-identical, gen_sha
  `6f9867799d6f` both modes. Integration is sound and
  ready if coordinator wants it.
- But **+45.5 MiB RSS for pooled decode 0.996-1.004
  [VM t1]** is a bad trade as measured. Options in order:
  1. Drop u8 scales/mins (+23.9 MB instead) and re-bench
     quiet — layout change may also move the orig/rep
     anomaly; only ship if paired rep dec >~1.01.
  2. Fallback `slice-u8` (perf-decode-next: stream 1.014,
     projected +0.75%, zero layout/RSS change) — kernel-
     only swap, no converter change; better risk trade
     if a decode slice must ship tonight.
  3. Re-bench this exact build on a quiet machine /
     3450U before deciding (NEON: meta16 traffic may not
     pay at LPDDR4X; slice-u8 is the ARM-safe form).
