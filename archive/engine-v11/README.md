# engine-v11 — v10 + i16 wc / wu_all (+ wc_all) prefill (2026-12-27)

Machine/threads: **VM (AMD EPYC 9D64, AVX-512, 4 vCPU), single
thread `taskset -c 1` [VM t1]** (cpu1 quietest in /proc/stat
delta sample at start: user+sys 11 ticks/3 s vs 14–31 on
cpu0/2/3; v10 control rerun fresh interleaved, paired ratios
are the claim), unproved Rattle build, real
`Qwen3-0.6B-Q4_K_M.gguf` (H=1024 L=28 NQ=16 NKV=8 D=128).
Derived from `../engine-v10/engine.rt` by anchor-asserted
`transform.py` (run by `build.sh`, ~4 s; 5,771 vs 5,764 lines,
diff vs v10 is 55 +/- lines). No Colab, nothing published,
nothing edited outside this dir.

Run: `bash build.sh && taskset -c 1 ./engine_v11
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf --prompt "What is the
capital of France?" --gen 32 --prefill orig-drop` (fastest
prefill; default repack chunk128 uses less RSS and is now much
closer); bench: `python3 bench.py` (pp128 gen128, v10/v11 ×
orig/rep, 5 rounds rotating); bit-identical check:
`python3 check.py`.

## What changed vs v10 (prefill scratch width only)

perf-prefill3 verdict: the win is scratch width, not the
extract — u8/i8 scratch splat is `movzbl`/`movsx` + `vmovq` +
`vpbroadcastw` (shuffle-port bound), i16 scratch splat is
`vpbroadcastw` mem direct. v10 applied this to orig-layout Q4
n4 `wu`; v11 converts the remaining prefill matmat splat sites:

1. **Q6 tlane `wc [i8;256]` → `[i16;256]`** (perf-prefill3
   follow-up 1): `q6k_block_t_tlane` signature + centered store
   `((low|(high<<4)) as i32 - 32) as i16`, 2 inner splats drop
   `as i16`; `matmat_tlane_q6` decl. Orig-drop prefill Q6 path.
2. **Repack Q4 `wu_all [[u8;64];256]` → `[[i16;64];256]`**
   (follow-up 2): `matmat_rep_q4` transpose stores
   `(byte & 0x0f) as i16` / `(byte >> 4) as i16` (scalar
   transpose kept — byte pairs are adjacent rows, vector
   extract would be a strided store, and perf-prefill3 showed
   the unpack itself is hidden), 8 inner splats drop `as i16`.
   Scratch 16 → 32 KiB.
3. **Repack Q6 `wc_all [[i8;32];256]` → `[[i16;32];256]`**:
   `matmat_rep_q6` transpose store `rep.c[...] as i16`, 2 inner
   splats drop `as i16`. Scratch 8 → 16 KiB. **Not named in
   perf-prefill3's follow-up list** (its audit named the tlane
   `wc`); included as the exact repack-mode counterpart of (1)
   — without it repack Q6 prefill keeps the `vmovq` splat while
   orig-drop Q6 loses it. Its gain is not ablated separately
   from (2); the combined repack result below is the evidence.
4. Banner/usage/`v11 attn=` labelling.

Deliberately untouched: tlane-fallback Q4 `wu [u8;256]`
(follow-up 3; no Qwen3-0.6B shape hits rows%4≠0), embed
`extract_q4_wu`/`extract_q6_wc` (scalar f32 dequant, no splat),
all decode kernels, chunk plumbing, attention, norms, RoPE,
sampler, load/repack layouts. Static `vmovq` in binary
634 → 508; no zmm.

## Correctness / ids (bit-identical to v10)

`python3 check.py` → **CHECK PASS** (6 pairs, volatile
timing/rss/chunk/step/quant/banner lines stripped, rest diffed
vs same-named v10 logs in `../engine-v10/`):

- **Q1 Paris** default (repack chunk128, exercises i16
  `wu_all`/`wc_all`) and orig-drop (chunk64, exercises i16
  `wc`): "The capital of France is **Paris**.", gen ids
  `785,6722,315,9625,374,3070,59604,334,13,151645`, gen_sha
  `1b5d1aac0789` — identical to v10.
- Q1 `--attn w --debug` both modes: top5/checksum identical,
  checksum `-18227157389004.9257812500`.
- pp128 gen128 `--attn w --debug` both modes (chunk128 repack,
  orig-drop): gen ids + checksum `-1477719662488382.5`
  identical to v10, gen_sha `dec864eb86fb`.
- Bench gen_sha single value `6f9867799d6f` across all
  contenders/rounds/runs — ids do not move.

## Timings [VM t1, cpu1] pp128 gen128, paired vs v10 same mode

Two bench runs (`bench_run1.txt`, `bench_run2.txt`; `bench.txt`
= run1; per-round logs on disk are run2's, bench.py overwrites),
5 rounds each, order rotating; pooled paired ratios below
(n=10 per cell). Absolutes are run medians; VM steal phases
swing them, paired ratios are the claim.

| | pp tok/s v10 → v11 (run1 / run2 medians) | paired pp pooled | paired decode pooled |
|---|---|---:|---:|
| orig-drop chunk64 (+ i16 `wc`) | 55.36→55.28 / 54.84→**56.21** | **1.013** [0.953–1.060], 6/10 > 1 | 1.050 [0.896–1.183] (control, noise) |
| repack chunk128 (+ i16 `wu_all`/`wc_all`) | 44.29→**48.99** / 44.52→**48.22** | **1.095** [1.067–1.144], **10/10 > 1** | 0.987 [0.940–1.077] (control) |

Decode absolutes: v11 medians 28.8–30.9 vs v10 29.0–31.2
tok/s; pooled all-mode paired decode median **1.008** (n=20,
10/20 > 1) — decode is untouched and behaves as the noise
control. Peak RSS unchanged: orig 872,816–872,820 KiB,
repack 513,840 KiB (v10: 872,824 / 513,824–513,828).

## Verdicts

- **Repack prefill: +9.5% paired pooled, every round
  positive** — v11rep pp128 ≈ **48–49 tok/s** vs v10rep
  44.3–44.5, at the same 514 MiB RSS. The orig/repack pp gap
  narrows from ~54 vs 43.5 (v10 session) to ~55–56 vs 48–49:
  repack is now within ~13% of orig-drop prefill while keeping
  the 359 MiB RSS advantage. Attribution between `wu_all` (Q4,
  majority of elem) and `wc_all` (Q6) is not ablated; combined
  form is what shipped. Consistent with perf-prefill3's
  mechanism (splat shuffle-port), at smaller % than the n4
  kernel gain because transpose stores also widen.
- **Orig-drop prefill (i16 `wc` only): +1.3% pooled median,
  direction positive but magnitude not pinned** (run1 paired
  median 0.999, run2 1.040; 6/10 rounds > 1). Q6 is the
  minority share of orig prefill and tlane act load+cast is
  unshared across rows, so a small effect is expected; no
  regression signal beyond the decode-control noise scale.
  Keep (bit-identical, `vmovq` static count down), don't quote
  more than ~+1%.
- Combined best config unchanged in shape but repack is now
  the better default tradeoff: orig-drop chunk64 for max pp
  (~55–56, 873 MiB), repack chunk128 for RSS (~48–49 pp,
  514 MiB, same decode ~29–31). Remaining prefill splat site
  is only the tlane-fallback Q4 `wu` (unhit by this model);
  next prefill lever is structural (Q6 row-tile / act-cast
  sharing), not scratch width. Retest on 3450U/NEON before
  trusting transfer (shuffle-port wins are
  compiler/microarch-specific; i16 scratch doubles transpose
  write traffic, which NEON may price differently).
