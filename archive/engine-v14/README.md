# engine-v14 — v13 + Q4 prefill matmat vector epilogue (2026-12-27)

Machine/threads: **VM (AMD EPYC 9D64, AVX-512, 4 vCPU), single
thread `taskset -c 1`/`-c 2` [VM t1]**, unproved Rattle build
(`--unproved -O3`, ~4 s), real `Qwen3-0.6B-Q4_K_M.gguf`
(H=1024 L=28 NQ=16 NKV=8 D=128). Derived from
`../engine-v13/engine.rt` by anchor-asserted `transform.py`
(run by `build.sh`; 6,085 vs 6,080 lines, diff 79 +/- lines).
Nothing published, no Colab, nothing edited outside this dir.
R8 Q4 tile follow-up is a separate candidate in `r8/`
(no-ship, see below).

Run: `bash build.sh && taskset -c 2 ./engine_v14
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf --prompt "What is the
capital of France?" --gen 32 --prefill orig-drop`; bench:
`CPU=1 python3 bench.py` (pp128 gen128, v13/v14 x orig/rep,
5 rounds rotating; probes `CPU=2 ROUNDS=7 GEN=8
LOGTAG=_probe python3 bench.py`, `CPU=2 ROUNDS=5 GEN=32
LOGTAG=_probe2 python3 bench.py`); bit-identical + simplify
gate: `python3 check.py` (diffs the 8 `run_*.txt` check logs
against same-named v13 logs; log commands mirror v13's:
Q1 chatml gen32 {repack, orig-drop} x {simd, `--attn w
--debug`}, pp128 `--ids` gen128 `--attn w --debug`
{`--chunk 128`, orig-drop}, tail13 first-13-ids gen16
`--attn w --debug` both modes).

## What changed vs v13 (orig-layout Q4 prefill only)

perf-next follow-up: Q4 `matmat_n4_q4` (~11.7 ms/tok prefill)
still had a scalar lane epilogue; +10% there ≈ the Q6 slice
gain. v14 replaces, per row i=0..3, the scalar epilogue

    s_lane/m_lane = s_acc_i_0/m_acc_i_0.to_array(); 32-lane loop:
    out[(r+i)*T+t] += at.d[b*T+t] * (ds[i]*s_lane[lane] as f32
                                     - dmins[i]*m_lane[lane] as f32)

with the vector f32 form (q6_n8v4 pattern, dv/ov reloaded
per row):

    (ov + dv * (Simd::splat(ds[i]) * s_acc_i_0.cast::<f32>()
        - Simd::splat(dmins[i]) * m_acc_i_0.cast::<f32>()))
        .copy_to_slice(&mut out[(r+i)*T+c*32 .. +32])

Same per-lane ops/association (`out + at.d*((ds*s)-(dmin*m))`),
i32->f32 cast = `as f32`: bit-identical by construction.
Dispatch, integer kernel, unpack unchanged. Scope:
`matmat_q` orig-layout path only; repack `matmat_rep_q4`,
tlane fallback, Q6, decode, attention/norms/RoPE/SiLU/
quantize/sampler/load layouts untouched — repack pp is the
bench control. Banner/usage/`v14 attn=` labelling.
Binary 706,384 vs 694,096 B; `matmat_n4_q4` 19,136 vs
8,640 B / 4,298 vs 1,962 insns (compiler unrolls more once
the scalar loop is gone; v13 epilogue was truly scalar:
vaddss/vmulss/vsubss, v14: vaddps/vmulps/vsubps).

## Gate: simplify refusal absent — PASS

perf-next cliff: scalar-epilogue tiles carried
`simplify: the check of SSA form refused a step` and cliffed.
`build.log` contains **zero simplify notes at all** (not just
none for `matmat_n4_q4`): `engine.rt written: 6085 lines
(v13 6080)` / `note: this build checks no proof...` /
`build rc=0`. `check.py` greps this and fails on an n4 note.

## Correctness / ids (bit-identical to v13)

`python3 check.py` -> **CHECK PASS** (`check.txt`; simplify
gate + 8 log pairs, volatile timing/rss/chunk/step/quant/
banner lines stripped, rest diffed vs `../engine-v13/`):

- **Q1 Paris** default (repack chunk128) and orig-drop
  (chunk64, vector epilogue exercised): gen ids
  `785,6722,315,9625,374,3070,59604,334,13,151645`, gen_sha
  `1b5d1aac0789` — identical to v13.
- Q1 `--attn w --debug` both modes: checksum
  `-18227157389004.9257812500` identical.
- pp128 gen128 `--attn w --debug` both modes: checksum
  `-1477719662488382.5`, gen_sha `dec864eb86fb` identical.
- **Tail13** both modes: checksum `-8442352725495.5458984375`,
  gen_sha `3a362b0f6531` identical.
- Bench gen128 gen_sha single value **`6f9867799d6f`** across
  all contenders/rounds (probe gen8 `e1fb5bee642d`, probe2
  gen32 `ff4a1374eb22`, also single-valued).

## Timings [VM t1] pp128, paired vs v13 same mode

Contention, flagged: host steal phases throughout (loadavg
1.2–2.9, absolutes swinging 26–68 tok/s in run1; no sibling
process visible, other cpus 5–7% busy in a /proc/stat sample).
**Paired same-round ratio is the claim.** Run1 (gen128 x5,
cpu1, loadavg 1.90->2.87->1.76) rounds 1–2 were steal-hit
(repack control round2 paired 1.419 proves phase, not code);
probes (cpu2, loadavg ~1.2–1.6) were near-quiet with tight
absolutes.

| run | orig pp v13 -> v14 (medians) | paired orig | paired rep (control) |
|---|---|---:|---:|
| run1 gen128 x5 (steal) | 64.59 -> 59.15 | 0.916 [0.697–1.028] | 1.003 [0.978–1.419] |
| probe gen8 x7 | 64.27 -> 66.17 | **1.043** [0.913–1.076] | 1.012 [0.950–1.043] |
| probe2 gen32 x5 | 64.14 -> 66.54 | **1.043** [0.950–1.073] | 0.991 [0.969–1.002] |
| **pooled probes n=12** | — | **1.043**, 10/12 > 1 | 0.999 |
| pooled all n=17 | — | 1.028 [0.697–1.076] | 1.002 |

Decode untouched, noise control (paired medians 0.977–1.026).
Peak RSS unchanged: orig ~872,660–872,792 KiB, repack
~495,924–513,808 KiB both versions.

## R8 Q4 tile follow-up (`r8/`, separate candidate): NO-SHIP

`matmat_n8_q4` (R=8, named s/m acc, shared act load+cast,
vector unpack+epilogue, rows%8 dispatch, n4 fallback) on top
of v14: simplify gate PASS (zero notes), CHECK PASS
bit-identical vs v14 (same checksums/gen_shas), but paired
orig pp vs v14 [VM t1, cpu2] gen32 x5 median 1.016
[0.941–1.050], gen8 x7 median 0.959 [0.934–1.093],
**pooled n=12 median 0.961** (repack control 1.001).
Fn is 34,336 B — register pressure (16 i32 s/m acc) +
unroll/icache eats the act-sharing win, unlike Q6 n8
(8 acc). Do not integrate; kept in `r8/` with own
transform/build/check/bench/logs.

## Verdict: SHIP v14 (orig-drop prefill); R8 no-ship

- Simplify gate PASS (zero notes), bit-identical
  ids/checksums both modes, gen_sha `6f9867799d6f` unchanged.
- **Orig-drop pp128 paired +4.3% pooled probes (n=12,
  10/12 rounds > 1; absolutes ~64.2 -> ~66.2–66.5 tok/s
  [VM t1])**, repack control pooled 0.999 confirms the gain
  is the kernel. Below perf-next's hoped +6–7% (scalar
  epilogue evidently overlapped well / unroll bloat offsets
  part), but consistent across two independent probes.
- Caveats: absolutes steal-phase dependent — rerun quiet to
  pin pp; repack pp gains nothing until `matmat_rep_q4`
  gets the same epilogue (obvious next slice, same recipe);
  retest on 3450U AVX2 / NEON before trusting transfer
  (unroll/scheduler-specific; portable SIMD only).
