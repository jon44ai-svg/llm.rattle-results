# perf-repack-q6n8 — repack-mode Q6 prefill n8 tile prototype (2026-12-27)

Machine/threads: **VM (AMD EPYC 9D64, 4 vCPU), single thread
`taskset -c 1` (run1–3) / `-c 2` (run4) [VM t1]**, unproved Rattle
build (`--unproved -O3`), real `Qwen3-0.6B-Q4_K_M.gguf`. Sibling
agents contended throughout: loadavg 1.16→1.91 (run1), 1.82→3.18
(run2), 3.18→2.87 (run3), 2.87→~2.5 (run4, cpu2 absolutes ~1.8×
cpu1's — cpu1 was the contended core). **Paired same-round ratio vs
control is the claim; absolutes are phase-dependent.** Nothing
published, no Colab, nothing edited outside this dir, engine-v13
untouched.

Choice: **microbench harness** (perf-next pattern), not an engine
copy — cleaner paired kernel ratio, and the control is provably the
engine kernel: `transform.py` extracts `RepQ6` + `convert_q6` +
`matmat_rep_q6` **verbatim from `../engine-v13/engine.rt`**
(anchor-asserted) on top of the perf-intdot head + perf-prefill
kernels (ActsT, `matmat_rep` oracle). `gen.py` generates
`variants.rt`; `harness.rt` checks + benches; `build.sh` tees
`build.log`; `check.py` gates correctness + simplify notes.

Run: `bash build.sh && taskset -c 2 ./perf_repack_q6n8
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf > runN.txt &&
python3 check.py runN.txt` (~20 s/run).

## Context / slice

engine-v13 integrated perf-next `q6_n8v4` into orig-layout prefill
only (`matmat_q`); repack-mode Q6 prefill still runs
`matmat_rep_q6`: R=1 tlane per row over the r32-i8 layout, per
(rg,b) transpose into `wc_all[pos][lane]` (i16 256×32), scalar
epilogue via `t_arr`. Repack pp128 ~49.6–51.6 vs orig ~57–61
[VM t1]. This is the repack n8 analogue. Repack engine chunk is
T=128, so T=128 is primary; T=64 kept for perf-next comparability.
Shapes: ffn_down 1024×3072 (3/4 of Q6 prefill elems), token_embd
16384×1024 slice (cols=1024 = attn_v Q6 shape, streaming).

## Variants (all named accumulators, vector f32 epilogue, no to_array)

Same integer order as control (acc_a k0–8 / acc_b k8–16, widen per
16-group, `t_acc += dvec*scale`, j ascending) and epilogue
`(dv * splat(d)) * t_acc.cast::<f32>()` = scalar `at.d * d * t_arr`
association, b ascending ⇒ bit-identical by construction.

| variant | design |
|---|---|
| `rep_tlane` | control: engine-v13 `matmat_rep_q6` verbatim |
| `n4v` / **`n8v`** / `n16v` | R=4/8/16 row tile inside the 32-lane group, control `wc_all` transpose kept, act load+cast shared across tile |
| `n8direct` | R=8, no transpose: splat `rep.c` strided directly |
| `n8vc` | R=8, transpose kept, c-chunk loop outside tile loop (act streamed once per (rg,b), meta hoisted) |
| `n1t` / `n8t` | lane-major transpose `wc_lane[lane][pos]` (contiguous per row, like orig `wc[256]`), R=1 / R=8 |

## Result: `n8v` paired median 1.69–1.79× ffn_down, bit-exact — adopt

Paired median ratio vs `rep_tlane`, same round [VM t1], median over
runs (run1 = 5-variant subset, runs 2–4 full; per-run values in logs):

| variant | ffn_down T64 | ffn_down T128 | token_embd T64 | token_embd T128 | best Gelem/s ffn T128 (max run) |
|---|---:|---:|---:|---:|---:|
| rep_tlane (control) | 1.00 | 1.00 | 1.00 | 1.00 | 19.1 |
| n4v | 1.34 | 1.38 | 1.38 | 1.41 | 27.1 |
| **n8v (adopt)** | **1.69** | **1.78** | **1.56** | **1.79** | **34.8** |
| n8direct | 1.53 | 1.46 | 1.57 | 1.52 | 28.9 |
| n8vc | 1.59 | 1.75 | 1.56 | 1.75 | 33.8 |
| n16v | 1.39 | 1.51 | 1.37 | 1.63 | 29.4 |
| n1t | 1.20 | 1.14 | 1.20 | 1.23 | 22.1 |
| n8t | 1.63 | 1.75 | 1.57 | 1.74 | 32.7 |

n8v per-run paired: ffn T64 1.72/1.76/1.58/1.66, ffn T128
1.77/1.72/1.91/1.78, token T64 1.58/1.66/1.55/1.33 (run4 median
depressed by a contention phase; best-ms ratio that run 2.3×),
token T128 1.69/1.66/1.88/1.95. Top-or-tied in every run; no
collapse. Decomposition: lane-major+vec-epi alone (n1t) ≈1.15–1.2×,
tiling R4 ≈1.35–1.4×, R8 ≈1.7–1.8×, R16 regresses (register
pressure, as in perf-next). The transpose pays for itself
(n8direct < n8v: strided `rep.c` splats cost more than the
8192-element transpose); c-outer (n8vc) and lane-major (n8t) tie
n8v within noise — no reason to take the extra complexity; n8v is
the minimal diff from control (same transpose, same `wc_all`
16 KiB stack, drops the `t_arr` heap alloc).

Why the control is slow (~19 Gelem/s quiet vs orig tlane 21.1–21.6,
orig n8v4 37.6–39.7): `wc_all[pos][lane]` splats stride 64 B per
element (a cache line per weight), act load+cast redone per row
(32× per (rg,b)), scalar epilogue. The n8 tile shares the act
vector across 8 rows and the 8 adjacent lanes share cache lines —
same act-sharing term as perf-next, plus line sharing.

## Simplify-refusal gate: PASS

`build.log` contains **zero simplify notes at all** (not just none
for `rep_q6_*`): `variants.rt: 1110 lines` / `perf_repack_q6n8.rt:
2752 lines` / `note: this build checks no proof...` / `build rc=0`.
`check.py` fails if a note names `rep_q6_*`/`matmat_rep_q6`
(no-ship rule from perf-next). Vector epilogue + named accumulators
avoid the cliff here as in orig layout. Disassembly: no zmm, no
`vpdpbusd`/`vpmaddubsw` — portable SIMD only; retest on 3450U
AVX2 / NEON before trusting transfer.

## Correctness (CHECK PASS run2–4; run1_5var checks also all zero)

Bit-identical f32 vs **both** the per-row `matmat_rep` oracle (orig
layout) and the control `matmat_rep_q6` output: ffn_down
1024×3072 T=64/128, token_embd 8192×1024 T=64/128 — bad_bits=0,
bad_vs_control=0, max_abs=0.0 for every variant (32 checks/run,
~3.4M outputs/run; bench checksums identical across variants per
shape/T).

## Repack pp128 projection

Profile2 shares (given): Q6 matmat 17.6% of matmat, prefill matmat
79.89% ⇒ Q6 ≈ 14.06% of prefill time. At a conservative 1.7×
kernel ratio (ffn T128 median 1.78, token T128 1.79, ffn is 3/4 of
Q6 elems): saves 14.06% × (1 − 1/1.7) = 5.79% of prefill time ⇒
pp128 ×1.062, i.e. **repack pp128 ~49.6–51.6 → ~52.6–54.8 tok/s
[VM t1]**; at 1.78× → ×1.066 → ~52.9–55.0. Caveats: shares are
from the orig-layout profile (repack Q6 kernel is relatively
slower, so its repack share is likely a bit higher — projection is
conservative in that direction); chunk128 vs profile chunk may
shift shares; this is a projection — engine integration pp128
paired is the measurement. Even so, repack pp stays below orig
~57–61: the remaining gap is elsewhere (Q4 repack path / chunk /
non-matmat), not Q6.

## Integration recipe (coordinator)

Copy `rep_q6_n8v` from `variants.rt` into the engine (rename e.g.
`matmat_rep_q6_n8`, same signature as `matmat_rep_q6`); dispatch in
`matmat_any` rep_kind==2 branch: `rep.r == 32 && rep.rows % 32 == 0
&& t_count % 32 == 0` → n8v, else keep current `matmat_rep_q6` as
fallback (control already assumes rows%32; all Qwen3-0.6B Q6
shapes qualify: rows=1024). No layout/repack/size change, no
numerics change (gen_sha must stay `6f9867799d6f`). Verify: no
simplify note for the fn in build log (else no-ship), repack pp128
paired vs v13 (expect ~+6%), orig pp + decode as noise controls,
ids/checksums bit-identical in both modes.
