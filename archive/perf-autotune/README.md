# perf-autotune — measured dispatch autotune prototype (s199, 2026-12-27)

Implements policy input (2) from `perf-dispatch/DESIGN.md`: a startup
microbench that picks the dot kernel per regime on the actual
machine, instead of widest-first. All numbers **[VM t1]**
(`taskset -c 3`, loadavg ~3–4 from sibling workers — contention is
the point of several design choices below; never compare to another
machine).

Run: `bash build.sh && taskset -c 3 ./autotune`
Override: `RATTLE_DISPATCH=avx2|avx-vnni-256|avx512-vnni-512|static|auto`
Budget: `RATTLE_AUTOTUNE_BUDGET_MS` (default 60)

## Design

Policy order per DESIGN.md: (1) `RATTLE_DISPATCH` override
(unsupported/unknown values fall back with a warning), (2) autotune,
(3) static table (vnni-256 if present, else 512-vnni, else avx2,
else scalar — never widest-first on faith). Kernels and data
contract (`u` 0..15, `q` −127..127, 1024 cols) copied from
`perf-dispatch/dispatch_bench.c`; feature detection via
`__builtin_cpu_supports` (CPUID+XCR0; a Rattle port must do the
explicit checks in DESIGN.md).

Two regimes, picked independently:

| regime | probe | hysteresis |
|---|---|---|
| decode/stream | 8 MiB chunks rotating through a 34 MiB buffer (> L3), 4 rounds | wider must win by >10% |
| prefill/cache | 1 MiB × 3 passes, 5 rounds | wider must win by >5% |

Robustness choices, each forced by a measured failure under this
VM's quota throttling (sibling load, ~1.5-CPU quota):

- **Min, not median.** Contention only adds time; median-of-3
  flipped the decode pick to avx2 when a throttle burst covered
  vnni-256's samples. Rounds are interleaved with rotating start
  order.
- **Trust gate.** Clean dot-path ratios are ≤~1.5× (s133). A
  >2.5× spread between paths means a burst covered someone's
  samples (observed spreads up to ~1000×), so that regime distrusts
  the probe and takes the static pick. Early exit stops burning
  startup time once a regime is already implausible.
- **Hard budget + chunked stream probe.** No new timed run starts
  past the deadline once every path has a sample; stream samples
  are 8 MiB rotating chunks, not full-buffer passes, so mandatory
  first samples stay cheap.
- **Checksum chain.** Every timed run is verified exact: scalar
  oracle on a 2048-row subset validates avx2, buffer tiling
  (64-row period) makes chunk expectations exact from one 64-row
  dot. A mismatch or OOM falls back to static — autotune can cost
  speed, never correctness or startup.

## Results [VM t1]

10 consecutive runs (`run.txt`), loadavg ~4:

- **Choice: decode=avx-vnni-256, prefill=avx512-vnni-512, 10/10** —
  matches the s133 measured policy for this VM (256 streaming,
  512 cache). Earlier iterations without min/trust-gate flipped
  decode to avx2 in ~2/5 runs.
- **Overhead: 210–539 ms wall, but only ~35 ms CPU**
  (user 17 ms + sys 18 ms vs 288 ms real in the timed run) — the
  wall time is quota wait under sibling load, not probe work.
  Clean-machine overhead is unmeasured here; CPU time bounds it at
  roughly ≤40 ms, dominated by filling/touching the 34 MiB stream
  buffer. Against ~1.21 s warm model load (s158) that is ~3% once,
  at startup; `RATTLE_DISPATCH=static` skips it entirely.
- Checksums OK every run; override and static paths verified
  (0 ms overhead, correct picks).

## Caveats / integration notes

- Probe rates are dot-only ceilings (no unpack/scales/epilogue),
  same caveat as s133; ratios will compress in real kernels.
- The trust gate's 2.5× threshold assumes clean ratios ≤~1.5×;
  re-derive if a future kernel family has genuinely larger spreads.
- On a quiet machine the budget/early-exit machinery should mostly
  not fire; verify overhead + pick stability there before wiring
  into engine init (s185 quiet harness conditions).
- Rattle side still needs CPUID/XCR0 detection and a `vpdpbusd`
  body (DESIGN.md unknowns); this prototype is the policy shape
  and its measured failure modes, in C.

## s279 stability rerun (2026-12-27)

10 consecutive runs **[VM t1]** (`taskset -c 3`, loadavg ~4.0/3.6/2.9,
`run-stability.txt`): decode=avx-vnni-256 **10/10**; prefill=
avx512-vnni-512 **8/10**, other 2 trust-gate distrust (spread
2.5–2.6×) → static avx-vnni-256 (safe side, never a wrong-wide or
avx2 pick). Checksum OK 10/10, overhead 29.0–36.6 ms. The s230
library's drop-implausible-path refinement targets exactly these
2/10 prefill distrusts; quiet-machine stability still owed.
