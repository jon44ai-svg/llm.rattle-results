# engine-v10 — v8 + Q6 decode 2acci + prefill n4 i16 wu (2026-12-27)

Machine/threads: **VM (AMD EPYC 9D64, AVX-512, 4 vCPU), single
thread `taskset -c 1` [VM t1]** (cpu3 saturated by sibling agents:
240k user ticks vs 24–40k on cpu0–2, /proc/stat delta cpu3 243/300
user vs cpu1 16/300; v8 control rerun fresh on cpu1, so paired
ratios are apples-to-apples), unproved Rattle build, real
`Qwen3-0.6B-Q4_K_M.gguf` (H=1024 L=28 NQ=16 NKV=8 D=128).
Derived from `../engine-v8/engine.rt` by anchor-asserted
`transform.py` (run by `build.sh`, ~6.5 s; 5,764 vs 5,759 lines,
diff vs v8 is 67 +/- lines). No Colab, nothing published, nothing
edited outside this dir.

Run: `bash build.sh && taskset -c 1 ./engine_v10
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf --prompt "What is the
capital of France?" --gen 32 --prefill orig-drop` (fastest
prefill; default repack chunk128 uses less RSS); bench:
`python3 bench.py` (pp128 gen128, v8/v10 × orig/rep, 5 rounds
rotating); bit-identical check: `python3 check.py`.

## What changed vs v8 (two kernels + labelling)

1. **Q6 decode `r32-i8-2acci`** (perf-decode-q6): `q6_t_r32`
   replaced verbatim by `q6_t_r32_2acci` from
   `../perf-decode-q6/body.rt`, renamed only. Even cols → `acc_a`,
   odd → `acc_b`, interleaved `k += 2` (v8: cols 0–7 then 8–15,
   two sequential dependent `vpaddw` chains). Same 276 B/block
   layout/converter/dispatch. Each acc still sums 8 products
   (|acc| ≤ 8·32·127 = 32512 < 32767), integer add exact.
   Kernel prior: token_embd paired 1.019–1.034× vs r32-i8.
2. **Prefill Q4 `n4vx16i16`** (perf-prefill3): in `matmat_n4_q4`
   only — `wu [[u8;256];4]` → `[[i16;256];4]`, scalar
   `byte & 0x0f` / `byte >> 4` unpack → vector
   `Simd<u8,32>.cast::<i16>()` extract (`v & 0x0f`, `v >> 4`)
   stored to i16 wu (lines asserted verbatim vs
   `../perf-prefill3/variants.rt` `q4_n4vx16i16`), 8 inner splats
   drop `as i16` so splat is `vpbroadcastw` mem direct instead of
   `movzbl`+`vmovq`+`vpbroadcastw` (shuffle-port bound). Same
   values/order/epilogue. Kernel prior: +14–15% attn T=128,
   +18% T=64. Static `vmovq` in binary 658 → 634; no
   zmm/`vpmadd*`/`vpdpbusd`.
   Scope: orig-layout n4 path only (orig-drop prefill).
   Repack-native `matmat_rep_q4` `wu_all`, tlane fallback `wu`,
   Q6 tlane `wc` stay u8/i8 — perf-prefill3 follow-ups, not
   this merge; repack prefill below is therefore the control.
3. Banner/usage/`v10 attn=` labelling. Chunk plumbing, attention,
   norms, RoPE, sampler, load/repack, Q4 decode untouched.

## Correctness / ids (bit-identical to v8)

`python3 check.py` → **CHECK PASS** (6 pairs, volatile
timing/rss/chunk/step/quant/banner lines stripped, rest diffed
vs v8 logs; orig w-debug v8 sides generated fresh into this dir):

- **Q1 Paris** default (repack chunk128) and orig-drop
  (chunk64, exercises n4 i16 wu): "The capital of France is
  **Paris**.", gen ids `785,6722,315,9625,374,3070,59604,334,13,
  151645`, gen_sha `1b5d1aac0789` — identical to v8.
- Q1 `--attn w --debug` both modes: top5/checksum identical,
  checksum `-18227157389004.9257812500`.
- pp128 gen128 `--attn w --debug` both modes (chunk128 repack,
  orig-drop): gen ids + checksum `-1477719662488382.5` identical
  to v8, gen_sha `dec864eb86fb`.
- Bench gen_sha single value `6f9867799d6f` across all
  contenders/rounds/runs — ids do not move.

## Timings [VM t1, cpu1] pp128 gen128, paired vs v8 same mode

Two bench runs (`bench_run1.txt`, `bench_run2.txt`; `bench.txt`
= run1), 5 rounds each, order rotating; pooled paired ratios
below (n=10 per cell). VM steal phases swing absolutes (decode
13.8–30.5 tok/s across the hour), so **paired per-round ratios
are the claim**; absolutes are run medians.

| | pp tok/s v8 → v10 (run1 / run2 medians) | paired pp pooled | paired decode pooled |
|---|---|---:|---:|
| orig-drop chunk64 | 47.05→**54.29** / 48.07→**53.39** | **1.139** [1.046–1.185], 10/10 > 1 | 1.063 [0.913–1.188], 7/10 > 1 |
| repack chunk128 (pp control) | 43.01→42.59 / 42.74→43.49 | 1.012 [0.973–1.155] | 1.020 [0.899–1.108], 7/10 > 1 |

Decode absolutes: v10 medians 29.0–30.2 vs v8 27.8–28.8 tok/s;
pooled all-mode paired decode median **1.031** (n=20, 14/20 > 1,
range 0.899–1.188). Peak RSS unchanged: orig 872,824 KiB,
repack 513,828 KiB (v8: 872,820 / 513,828).

## Verdicts

- **Prefill orig-drop: +13.9% paired pooled, every round
  positive** — v10orig pp128 ≈ **53–54 tok/s** vs v8 chunk64
  47–48 (v8's own cpu3 number was 49.7 in a quieter phase).
  Beats perf-prefill3's +8% engine extrapolation: that assumed
  T=128 kernel gain (+14%); at chunk64 the matmat T=64 gain is
  +18% and Q4 dominates orig prefill. Repack control +1.2%
  median is the noise floor, so ~+12–13% is attributable to
  i16 wu. Orig/repack pp gap widens (53.9 vs 43.5 median):
  repack `wu_all` → i16 (perf-prefill3 follow-up 2) and Q6
  tlane `wc` → i16 (follow-up 1) are now the obvious next
  prefill merges; orig-drop still costs 873 vs 514 MiB RSS.
- **Decode 2acci: direction positive, magnitude not pinned
  in-engine.** Pooled paired +3.1% median but scatter
  0.90–1.19 (steal bursts inside a 4.3 s decode); repack-only
  +2.0% is closest to the kernel prior (Q6 stream +2–4%,
  Q6 ≈ 45% of decode weight bytes ⇒ ~+1–2% whole-decode
  expected). No regression signal in any cell; keep 2acci
  (kernel-only, same layout, bit-identical), don't quote the
  orig +6.3% — it's noise-inflated.
- Combined best config unchanged in shape: orig-drop chunk64
  for pp (~54), repack chunk128 for RSS (~43.5 pp, same
  decode). Next: repack-native i16 `wu_all` probe, then Q6
  tlane i16 `wc`; retest both kernels on 3450U/NEON before
  trusting transfer (scheduling/shuffle-port wins are
  compiler/microarch-specific).
