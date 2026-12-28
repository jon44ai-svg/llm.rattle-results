# engine-v7 — v6 + r64-nib-x16-u4 Q4 decode kernel (2026-12-27)

Machine/threads: **VM (AMD EPYC 9D64, AVX-512, 4 vCPU), single
thread `taskset -c 3` [VM t1]**, unproved Rattle build, real
`Qwen3-0.6B-Q4_K_M.gguf` (H=1024 L=28 NQ=16 NKV=8 D=128).
Derived from `../engine-v6/engine.rt` by anchor-asserted
`transform.py` (run by `build.sh`, ~4.8 s). No Colab, nothing
published, nothing edited outside this dir.

Run: `bash build.sh && taskset -c 3 ./engine_v7
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf --prompt "What is the
capital of France?" --gen 32`; bench: `python3 bench.py`
(pp128 gen128, 4 contenders × 4 rotating rounds; `bench.txt` =
run2, `bench_run1.txt` = run1, run logs are run2's);
bit-identical check: `python3 check.py`.

## What changed vs v6 (Q4 decode kernel only)

`q4_sm_nib64` (r64-nib repacked Q4_K decode, 168 tensors,
fallback=0) is replaced by perf-decode2's `q4_sm_nib64_x16_u4`,
extracted verbatim from `../perf-decode2/body.rt` by
`transform.py`, renaming only the fn (so `matvec_nib64_q4`
dispatch is untouched) and the layout type (`RepNib64` →
`RepQ4Nib64`, identical fields). Same 152 B/block layout, same
`convert_q4_nib64` converter, same repacked bytes
(457,668,608) and RSS. The change: nibble extract in the i16
domain — `v = bytes.cast::<i16>(); even = v & 0x0f; odd = v >> 4`
instead of `(bytes & 0x0f).cast::<i16>()` /
`(bytes >> 4).cast::<i16>()` (AVX2 has no byte shift; the
portable `Simd<u8> >> 4` lowering is deleted) — plus manual
k-unroll ×4. Integer accumulation order is unchanged, so S/M
and all downstream f32 are bit-identical by construction.
Diff vs v6 `engine.rt`: 68 lines (kernel 49→83 lines, header/
usage/`v7 attn=` labels). Prefill (n4/tlane/repack-native),
Q6 r32-i8 decode, int-simd fallback (`q4k_block_sm_simd`, the
only remaining byte-domain extract; fallback=0 on this model),
attention, norms, RoPE, sampler untouched. **NEON caveat**
(from perf-decode2): AArch64 has native byte shift, x16 may
not win on the phone — retest there before locking the ARM path.

## Correctness / ids (bit-identical to v6)

`python3 check.py` → **CHECK PASS** (volatile timing/rss lines
stripped, rest diffed vs stored v6 logs):

- **Q1 Paris** (`run_q1_text.txt`, default): "The capital of
  France is **Paris**.", gen ids `785,6722,315,9625,374,3070,
  59604,334,13,151645` — identical to v6.
- Q1 `--attn w --debug` and `--attn exact --debug`: prompt_ids/
  top5/gen/checksum diff-identical to v6 (checksum
  `-18227157389004.9257812500`).
- pp128 gen128 `--attn w --debug`
  (`run_pp128gen128_v7wdebug.txt`): gen ids + checksum
  `-1477719662488382.5` identical to v6w (= v5w/v4),
  gen_sha `dec864eb86fb`.
- pp128 gen128 default: gen_sha **`6f9867799d6f`** in all 32
  bench runs (v6 and v7, both layouts) — ids do not move,
  unlike the v5→v6 SIMD-attention change. No `--attn w`
  needed for exact ids on this step.

## Timings [VM t1] pp128 gen128 (127 decode steps, pos 128–254)

Two interleaved bench runs, 8 runs/contender total, loadavg
~0.9–2.3 (other work on the VM; v6 here measures pp ~46 /
decode ~26 vs its README 48.5/27.0 — **paired ratios are the
claim**). Combined median [range]:

| | pp128 prefill | decode128 | decode ms/tok | peak RSS |
|---|---:|---:|---:|---:|
| v6 orig-drop | 46.0 [41.3–48.1] | 26.0 [24.8–27.3] | 38.5 | 870k KiB |
| **v7 orig-drop** | 45.9 [44.5–47.3] | **27.8** [25.1–29.5] | **35.9** | 870k KiB |
| v6 repack | 37.0 [36.5–38.7] | 25.3 [24.3–26.9] | 39.6 | 514k KiB |
| **v7 repack** | 37.4 [36.1–38.6] | **27.6** [27.2–28.8] | **36.2** | 514k KiB |

- **Decode: +7.2% orig-drop, +9.4% repack** (median tok/s;
  −2.6/−3.4 ms/tok). Paired per-round v7/v6 decode ratios,
  median of 4: orig-drop 1.041 (run1, one contention-spike
  round at 0.987) / 1.104 (run2); repack 1.094 / 1.090.
  Best single runs: v7 orig-drop 29.51, v7 repack 28.76
  tok/s. Consistent with perf-decode2's Q4 stream +13.7–15.6%
  diluted by unchanged Q6 decode + norms/attention/quantize
  (Q4 is ~55% of matvec bytes).
- **Prefill unchanged** (control, code untouched): medians
  46.0→45.9 orig-drop, 37.0→37.4 repack, paired ratios
  scattered around 1.0. Orig-drop remains fastest prefill at
  870k KiB; repack default 514k KiB. RSS identical v6/v7.
- Q1 short-context decode (9 steps, pos 40–48): 31.46 tok/s
  single run (v6 stored run: 29.91) — indicative only.

Next candidates (not done): x16 extract audit for prefill
unpack paths (scalar `byte >> 4` in n4/tlane weight unpack —
different shape, needs its own perf probe), Q6 decode kernel,
scalar softmax exp, threading.

## Files

- `engine.rt` (generated, 5,730 lines), `transform.py`,
  `build.sh`, `engine_v7`, `bench.py`, `bench.txt`,
  `bench_run1.txt`, `check.py`
- `ids_q1.txt`, `ids_q3.txt`, `ids_pp128.txt`, `decode.py`
  (copied from engine-v6)
- `run_q1_{text,wdebug,exactdebug}.txt`,
  `run_pp128gen128_v7wdebug.txt`
- `run_pp128gen128_{v6origdrop,v7origdrop,v6repack,
  v7repack}_{1,2,3,4}.txt` (run2 logs)
