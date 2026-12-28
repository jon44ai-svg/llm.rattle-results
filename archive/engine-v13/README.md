# engine-v13 — v12 + Q6_K prefill matmat n8 tile (2026-12-27)

Machine/threads: **VM (AMD EPYC 9D64, AVX-512, 4 vCPU), single
thread `taskset -c 2` [VM t1]** for bench/check runs (cpu2
quietest, 9% busy, when sibling agents held cpu1/cpu3 at 66%;
cpu1 was quietest-tied at session start, 6%), unproved Rattle
build (`--unproved -O3`, ~10 s), real
`Qwen3-0.6B-Q4_K_M.gguf` (H=1024 L=28 NQ=16 NKV=8 D=128).
Derived from `../engine-v12/engine.rt` by anchor-asserted
`transform.py` (run by `build.sh`; 6,080 vs 5,880 lines, diff
vs v12 is 208 +/- lines of which the kernel is 176). Nothing
published, no Colab, nothing edited outside this dir.

Run: `bash build.sh && taskset -c 2 ./engine_v13
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf --prompt "What is the
capital of France?" --gen 32 --prefill orig-drop`; bench:
`CPU=2 python3 bench.py` (pp128 gen128, v12/v13 x orig/rep,
5 rounds rotating; probes `CPU=2 ROUNDS=3 GEN=32
LOGTAG=_probe python3 bench.py`); bit-identical + simplify
gate: `python3 check.py`.

## What changed vs v12 (prefill Q6 matmat, orig layout only)

perf-next proved `q6_n8v4` paired 1.70–1.87x vs tlane on
ffn_down [VM t1], bit-exact, projecting pp128 ~58 -> ~61.3
(+5.8%). v13 integrates it per that README's recipe, nothing
else:

1. **`matmat_n8_q6`**: `q6_n8v4` copied verbatim from
   `../perf-next/variants.rt` by `transform.py` (asserted:
   single definition, no `to_array`, `wc [[i16;256];8]`;
   verified byte-identical modulo the rename). R=8 row tile,
   named i16 `acc_a`/`acc_b` per row (8+8 split, widen per
   16-group, same integer order as tlane), activation
   load+cast shared across 8 rows, vector i16-domain unpack
   (ql nibble | qh 2-bit field <<4, -32, row i-loop into
   `wc`), vector f32 epilogue
   `ov + dv*splat(ds)*t_acc.cast::<f32>()` — same per-element
   ops/association as tlane's scalar
   `out += at.d*d*t_arr`, bit-identical by construction.
2. **Dispatch** in `matmat_q`: Q6_K && rows%8==0 -> n8, else
   `matmat_tlane_q6` fallback (all Qwen3-0.6B Q6 matmat
   shapes are rows=1024: attn_v, ffn_down). Q4 dispatch
   unchanged.
3. Banner/usage/`v13 attn=` labelling.

Scope note: `matmat_q` is the orig-layout prefill path
(orig-drop arena + retained-original fallback shapes).
Repack-mode Q6 prefill goes through `matmat_rep_q6`, which is
deliberately untouched (no layout/repack/size change), so
repack pp is a control below, not a beneficiary — a repack
n8 analogue is the follow-up if repack pp matters. Decode,
Q4 paths, attention, norms, RoPE, SiLU, quantize, sampler,
load/repack layouts untouched. Binary 694,096 vs 673,560 B.

## Gate: simplify refusal absent — PASS

perf-next cliff diagnosis: scalar-epilogue Q6 tile variants
carried `simplify: the check of SSA form refused a step` and
cliffed 0.13–0.34x; recipe gate is do-not-ship if the
integrated fn shows it. `build.sh` tees the full compiler
output to `build.log`; it contains **zero simplify notes at
all** (not just none for `matmat_n8_q6`):
`engine.rt written: 6080 lines (v12 5880)` /
`note: this build checks no proof...` / `build rc=0`.
`check.py` greps this and fails on an n8 note.

## Correctness / ids (bit-identical to v12)

`python3 check.py` -> **CHECK PASS** (`check.txt`; simplify
gate + 8 log pairs, volatile timing/rss/chunk/step/quant/
banner lines stripped, rest diffed vs same-named v12 logs in
`../engine-v12/`):

- **Q1 Paris** default (repack chunk128) and orig-drop
  (chunk64, n8 exercised): "The capital of France is
  **Paris**.", gen ids
  `785,6722,315,9625,374,3070,59604,334,13,151645`, gen_sha
  `1b5d1aac0789` — identical to v12.
- Q1 `--attn w --debug` both modes: top5/checksum identical,
  checksum `-18227157389004.9257812500`.
- pp128 gen128 `--attn w --debug` both modes: gen ids +
  checksum `-1477719662488382.5` identical to v12, gen_sha
  `dec864eb86fb`.
- **Tail13** (first 13 pp128 ids, gen16 `--attn w --debug`,
  both modes): checksum `-8442352725495.5458984375`, gen_sha
  `3a362b0f6531`, identical to v12. Rows%8 fallback is unhit
  by this model (all Q6 rows=1024) — tlane code path,
  unchanged from v12.
- Bench gen_sha single value **`6f9867799d6f`** across all
  contenders/rounds in the gen128 run (probe gen32:
  `ff4a1374eb22`, also single-valued).

## Timings [VM t1, cpu2] pp128, paired vs v12 same mode

Contention, flagged: sibling agents (qa-thinkfix gen1024,
a v12 fair bench) ran through the session. Check-log runs
were ~3x depressed (pp ~19, decode ~9 tok/s). Bench run1
(gen128, 5 rounds, `bench.txt`=`bench_run1.txt`) ran under
loadavg 1.13 -> 2.53 with absolutes ~60% of quiet and wild
decode-control ratios (0.81–1.91). Two probes (gen32,
3 rounds each, `bench_probe.txt`/`bench_probe2.txt`) ran
near-quiet as load fell (loadavg 2.46 -> 1.30, lagging;
absolutes back at v12-session levels). **Paired same-round
ratio is the claim**; absolutes quoted from probes only.

| run | orig pp v12 -> v13 (medians) | paired orig | paired rep (control) |
|---|---|---:|---:|
| run1 gen128 x5 (contended) | 33.74 -> 36.85 | **1.092** [1.065–1.122] | 1.001 [0.965–1.333] |
| probe gen32 x3 | 57.29 -> 59.12 | **1.046** [1.025–1.077] | 1.026 [0.982–1.028] |
| probe2 gen32 x3 | 58.72 -> **61.43** | **1.073** [1.017–1.077] | 1.002 [0.956–1.016] |
| **pooled n=11 rounds** | — | **1.073** [1.017–1.122], 11/11 > 1 | 1.002 [0.956–1.333] |

Repack absolutes (probe/probe2 medians): v12 50.25/51.16 ->
v13 50.95/51.61, i.e. control behaviour as designed.
Decode untouched, behaves as noise control (paired medians
0.88–1.03 across runs, no consistent direction). Peak RSS
unchanged: orig ~872,780 KiB, repack ~513,840 KiB (gen128);
probe gen32 orig 872,648 / repack 495,968 KiB both versions.

## Verdict: SHIP (orig-drop prefill)

- Simplify gate PASS (zero notes), bit-identical ids/checksums
  in both modes, gen_sha `6f9867799d6f` unchanged.
- **Orig-drop pp128 paired +7.3% pooled median (n=11, every
  round > 1)**, vs perf-next projection +5.8% (~61.3 tok/s;
  probe2 median 61.43 [VM t1] vs v12 58.72). Repack control
  pooled 1.002 confirms the gain is the kernel, not phase.
- Caveats: absolutes are steal/contention-phase dependent —
  rerun in a quiet window to pin pp; repack-mode pp gains
  nothing until `matmat_rep_q6` gets its own n8 analogue;
  rows%8!=0 Q6 shapes fall back to tlane (correct, slower);
  retest on 3450U AVX2 / NEON before trusting transfer
  (tile/chain wins are scheduler-specific; perf-next found
  no zmm/vpdpbusd, portable SIMD only).
- Follow-up unlocked (perf-next): vector epilogue for Q4
  `matmat_n4_q4` (scalar lane epilogue today, ~11.7 ms/tok —
  even +10% there is the same order as this slice) and R8 Q4.
