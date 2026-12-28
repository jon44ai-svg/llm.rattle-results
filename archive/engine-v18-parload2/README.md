# engine-v18-parload2 — disjoint-slice parload, t1 concat fix (s229, 2026-12-27)

engine-v17 + s202 parallel load with the fragment-concat copy
removed. Anchor transform (`transform.py`) replaces
`repack_stream`; everything else v17. Supersedes the load path
of `engine-v18-parload/` (s202) as a candidate; v19 stacks still
use s202 until re-stacked on this transform.

## Design

- `--load-threads N` (0..8, default 0 = `min(available_parallelism, 4)`;
  auto resolved to 4 on this VM). Weights line prints `load_threads=`.
- Per tensor, the full repacked layout is preallocated once
  (zeroed `vec!`, as v17). Row-groups (64 Q4 rows / 32 Q6 rows)
  split into contiguous ranges balanced to ±1 group
  (`group_range`, s202).
- `threads > 1`: scoped threads each open their own File, pread
  their groups, and fill their **disjoint slice** of the
  preallocated rep in place via raw-pointer slices
  (`from_raw_parts_mut` on field bases offset by `rg0` groups).
  Ranges partition `[0, groups)`, so concurrent fills never
  alias; main thread takes range 0 and joins. No fragments, no
  `extend_from_slice` concat — the extra 458 MB copy s202 paid
  (~+10% load at t1 [VM t1], serial Amdahl tail at t2/t4) is gone.
- `threads == 1`: exact v17 serial fill
  (`fill_q4_serial`/`fill_q6_serial`, Vec-field indexing) on the
  preallocated rep — no spawn, no copy, serial cost by
  construction. A first cut ran the raw-slice fill at t1 too;
  paired load ratios vs serial were 1.17/0.86/1.25 over 3
  contended rounds [VM t1] (aborted bench), i.e. raw-slice
  aliasing appears to cost the Vec-field codegen, so the slice
  fill is only used where threads actually split the work.
- `--prefill orig-drop` unchanged (serial arena + repack).
  Fallback tensors (non-Q4/Q6 shapes) unchanged serial.

Unsafe surface: the disjoint-slice fills only. Invariant is
local and checkable: `group_range` partitions, per-group element
counts (`u_pg`/`sm_pg`/`d_pg`, `c_pg`/`scales_pg`/`d_pg`) match
the fill indexing, f32 fields offset ×4 bytes. gen_sha gate at
t1/t2/t4 pins byte-identity of the resulting store.

## Gates [VM t1] (`gates.txt`, `build.log`)

- Build unproved -O3 pinned compiler, zero `simplify` notes,
  binary 804,144 B.
- pp128/gen128 greedy gen_sha **`6f9867799d6f`** at
  `--load-threads` 1, 2 and 4; weights line identical
  (168 Q4 + 29 Q6, fallback 0, orig 390,491,136 B,
  repacked 457,668,608 B).
- Paris correct at auto threads (4).
- `tools/check_transforms.py`: 17/17 transforms ok (this dir
  included; transform regenerates committed `engine.rt`).

## Paired load bench [VM t1/t2/t4] (`bench.txt`)

Interleaved rotated rounds ×5, gen1, warm cache, CPUs t1=3,
t2=3,1, t4=3,1,2,0. **Severe sibling contention** (loadavg
3.1/5.1/4.8 at start, absolutes ~15–30× the quiet
load_s≈1.21 [VM t1] from perf-loadtime — unquotable). Paired
same-round ratio vs v17-serial is the claim:

| variant | load_s med | paired load | paired repack |
|---|---:|---:|---:|
| v17-serial [VM t1] | 23.747 | 1.000 | 1.000 |
| parload2-t1 [VM t1] | 21.987 | **0.888** [0.711..1.405] | 0.988 [0.756..1.487] |
| parload2-t2 [VM t2] | 9.317 | **0.450** [0.270..0.647] | 0.467 |
| parload2-t4 [VM t4] | 8.999 | **0.376** [0.223..0.487] | 0.366 |

Batch-2 gate: t1 paired load ≤1.00 vs serial — met on median
(0.888 load / 0.988 repack), range wide under contention, so
read as "no t1 penalty", not a t1 speedup (t1 is v17's fill).
t2/t4 gain retained (0.45/0.38 paired; s202 measured
0.398/0.444 in a different contention window — not directly
comparable, direction consistent). Quiet-VM paired re-bench
(bench-quiet) still owed for quotable absolutes and to price
the removed concat at t2/t4; cold load still unproven
(s158: cold flat on this VM's IO throttle).

## Verdict

Concat copy removed at every thread count, t1 penalty removed
by construction, store bit-identical. Adoption: re-stack v19
parload on this transform instead of s202, gated on the same
quiet paired run as the rest of the v19 packet; promotion is
Jon's call. Startup/short-run UX only; does not move
decode/prefill tok/s.

Reproduce: `bash build.sh && python3 bench.py`
(`ROUNDS=`, `SKIP_GATES=1` env knobs).
