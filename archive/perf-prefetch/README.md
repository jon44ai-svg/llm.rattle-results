# perf-prefetch — software prefetch distance sweep (s130, 2026-12-27)

Machine: **VM, AMD EPYC 9D25, 4 vCPU, ~1.5-CPU shared quota**,
L1d 48 KiB / L2 1 MiB per vCPU pair / L3 32 MiB (`perf-roofline/`).
Every number is **[VM t1]**, pinned `taskset -c 3`.

**Contention disclosure (severe):** 10 sibling benches ran during
measurement (loadavg 1m 3.0–9.2 [VM t1]). Absolutes are
quota-crushed and bimodal (d0 stream 3.9 vs 6.1 GB/s Q4, 7.9 vs
26 GB/s Q6 across phases [VM t1]) — do not quote them. Headline is
the **segment-interleaved paired ratio vs d0** (disjoint 256 KiB
segments alternate d0/variant, assignment swaps per round, median
of 15). Even that only stabilised for the L3 shapes and one Q6
stream run; Q4 stream ratios swung 0.5–1.5× between runs and are
reported as **unmeasurable under this contention**, not as data.
Sequential quiet re-run required before quoting any stream number.

## What was built

`prefetch_bench.c` — decode-stream kernels over the repacked
layouts (both stream 4096 B per row-group × 256-col block):
Q4_K **r64-nib** `u[rg][blk][j8][k16][pair32]` (nibble unpack +
widen + `vpmullw`, i16 acc — mimics Rattle codegen per
`perf-repack/` disasm) and Q6_K **r32-i8**
`c[rg][blk][j16][k8][lane32]`. Scales/epilogue excluded.
Prefetch (`prefetcht0`, plus `prefetchnta` probes) issued once per
64 B line at distance d ∈ {0=none,1,2,3,4,6,8,12,16} lines ahead
(d16 = 1 KiB = ¼ block; a full block ahead would be d64).
Shapes: stream 128 MiB/pass (> L3) and L3 16 MiB/pass.
Checksum identical across every variant/shape/run
(`ALL MATCH` in run1–2.txt).

Run: `bash build.sh && taskset -c 3 ./prefetch_bench`

## Results [VM t1], paired ratio vs d0 (median of 15)

L3-resident, reproducible across run1/run2 [VM t1]:

| variant | Q4 r64-nib L3 | Q6 r32-i8 L3 |
|---|---:|---:|
| d1–d6 | 0.98–1.05 | 0.95–1.05 |
| d8 | 0.92–0.93 | 0.94–0.95 |
| d12–d16 | 0.93–1.03 | 0.94–0.97 |
| d4-nta / d8-nta | 0.98–0.99 / 0.97–0.99 | 0.96–1.04 / 0.92–0.95 |

Stream: only run1 Q6 was phase-stable [VM t1]: d1–d6
0.99–1.01, d8–d16 0.94–0.97, NTA ≤0.71 (one phase-flip cell,
direction consistent with L3). Q4 stream: unmeasurable (above).

## Reading [VM t1]

- **No distance wins anywhere measurable.** Small distances are
  ~1.00× (the hardware prefetcher already tracks the purely
  sequential repacked stream, as `transformer/DESIGN.md`
  predicted); d8+ and NTA are a consistent few-% loss — extra
  prefetch uops / L1 pollution with nothing to hide, since these
  kernels are compute-shaped at L3 rates (Q4 ~13.7, Q6 ~27 GB/s
  d0 [VM t1]) and bandwidth-shaped only at DRAM rates the
  hardware prefetcher already saturates sequentially.
- This matches s139 (loop order irrelevant for decode) and s157
  (madvise null): decode locality levers are exhausted; gains
  stay in kernel arithmetic (s133 dispatch, s121/s122 asm ask).

## Rattle intrinsic availability (pinned Open Rattle 01736db1)

- **No public surface:** `library/core/src/hint.rt` exposes only
  `black_box`/`spin_loop` (+ no-op `cold_path`); no
  `core::hint::prefetch`, no `intrinsics::prefetch` declaration
  in `library/`. `perf-prefill2` already noted this and used
  early loads ("touch") instead.
- **Plumbing half-exists upstream:** MIR has `Intrinsic::Prefetch`
  (`compiler/mir/src/operator.rt`), optimizing lowering emits
  `UnOp::Prefetch` (`lowering/src/intrinsic/pointer.rt`), but
  baseline codegen emits **nothing** for it
  (`codegen/baseline/src/intrinsic.rt`: `Intrinsic::Prefetch => {}`).
  So even if exposed, proved/baseline builds would silently no-op
  today; the optimizing path is the only one that could emit
  `prefetcht0`.
- Upstream ask (low priority, given the null above): expose
  `core::hint::prefetch_read(ptr)` wired to the existing MIR
  intrinsic, with baseline emitting `prefetcht0` or documenting
  the no-op. Only worth pursuing if a future non-sequential
  access pattern appears (MoE expert gather s113, speculative
  verify s169) — sequential decode does not need it.

## Recommendation

**Do not add software prefetch to the Q4/Q6 decode kernels.**
Expected gain ~0% [VM t1], downside at d8+/NTA. If the upstream
intrinsic lands anyway, retest **d4 T0 only** on a quiet machine
before adopting; do not ship NTA. Quiet-VM stream re-run of this
bench is the gate for revisiting the Q4 stream cell.
