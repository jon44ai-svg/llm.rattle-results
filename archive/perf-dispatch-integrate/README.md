# perf-dispatch-integrate — measured dispatch library (s230, 2026-12-27)

Integration candidate for QUEUE-BATCH2 #4: s199 autotune policy
(`perf-autotune/`) + s133 design (`perf-dispatch/DESIGN.md`) as a
library engine startup can call: `dispatch_init()` detects ISA,
applies policy, returns per-regime kernel fn pointers (branch once
per tensor, never per block). All numbers **[VM t1]**
(`taskset -c 3`, loadavg ~4–11 from sibling workers; never compare
to another machine).

Run: `bash build.sh && taskset -c 3 ./test_dispatch`
Override: `RATTLE_DISPATCH=scalar|avx2|avx-vnni-256|avx512-vnni-512|static|auto`

## What changed vs the s199 prototype

- **Explicit CPUID+XCR0 detection** (`dispatch_decode_cpuid`, pure
  and unit-tested on synthetic machines) instead of
  `__builtin_cpu_supports` — the form a Rattle port needs. Ladder
  tests: full VM ladder, Zen+ avx2-only, AVX-VNNI without 512
  (Alder-Lake class), XCR0 zmm masked → no 512, XCR0 ymm missing /
  no OSXSAVE / max_leaf<7 → scalar, 512 without BW+VL rejected.
- **Static-incumbent pick**: autotune overrides the static prior
  (vnni-256 here) only when a challenger beats it by the regime
  margin (decode 10%, prefill 5%). Narrow-to-wide incumbent let a
  throttled vnni256 lose decode to avx2 within margin (observed
  1/5 at loadavg ~11 before the fix).
- **Trust-gate refinement**: an implausibly-slow (>2.5× spread)
  non-static path is dropped and the remaining comparison trusted;
  if the static pick itself is implausibly low, whole regime
  distrusts → static. Before: one throttled avx2 sample discarded
  a clean vnni256-vs-512 prefill comparison.
- **≥2 samples/path** before the budget deadline can skip a path
  (1 throttled sample is otherwise the min by default).
- Kernels, checksum gate, min-of-rounds, rotating order, hard
  budget, static table: unchanged from s199.

## Gates (`run.txt`) [VM t1]

- Ladder + pick policy unit tests PASS (incl. drop/incumbent cases).
- Exactness: avx2 / avx-vnni-256 / avx512-vnni-512 all exact vs
  scalar oracle, 257 rows random + u=15/q=±127 corners.
- Override: every supported rung forces both regimes, 0 overhead.
- Final run: **5/5 auto inits pick decode=avx-vnni-256,
  prefill=avx512-vnni-512**, checksum OK every run. Probe rates
  typical: decode avx2 ~28, vnni256 ~35, vnni512 ~17.5 Gelem/s;
  prefill ~35 / ~55 / ~67 — 512 streaming loses ~2×, wins cache,
  as s133. Earlier same-session runs at loadavg ~10 mis-picked
  occasionally (safe-side vnni256 prefill, once avx2 decode when
  vnni256 measured 16 vs clean ~35 — indistinguishable from a
  machine where avx2 really is faster; bounded ~23% dot-rate loss
  until restart, correctness unaffected).
- **Overhead**: static/override init ~0.02 ms. Auto init CPU
  ~29–37 ms (best-of-5), wall 290–700 ms under sibling contention
  (quota wait, not probe work; clean-machine wall unmeasured,
  CPU bounds it). vs ~1.21 s warm model load (s158): ~3% once at
  startup; `RATTLE_DISPATCH=static` skips it.
- **Per-call**: fn-pointer indirection overhead ~0 ns/call
  (rows=0: direct 3.12 vs indirect 3.11 ns, best-of-5; rows=8
  difference inside contention noise). Dispatch cost is nil at
  per-tensor granularity.

## Engine wiring — blocked upstream, candidate ready

`engine-v17`/`engine-v19-topk` cannot call this today: Rattle has
no CPUID surface, no `vpdpbusd` body, and asm bodies do not execute
in the unproved engine (s121/s122, `vpmaddubsw` count 0). Wiring
needs one of: (a) upstream dispatch surface (CPUID intrinsic +
multi-body `asm fn`, DESIGN.md unknowns, upstream draft 03), or
(b) Jon's foreign-C trust decision (labelled unproved bodies behind
the proved contract). When either lands: call `dispatch_init` once
at engine init, select `decode_fn`/`prefill_fn` per tensor in
`matvec_q`/`matmat_any`, force each rung in CI via
`RATTLE_DISPATCH`, re-measure end-to-end (dot-only ratios compress
once unpack/scales/epilogue are included). No engine/promotion
change here, so notebook rule 11 is not triggered.

Caveats: probe is dot-only ceiling (no unpack/epilogue); trust
gate 2.5× assumes clean ratios ≤~1.5×; quiet-machine overhead and
pick stability still owed (bench-quiet conditions).

## s278 CI forced rungs

`tools/check_dispatch.py` (CI python job) builds this library and
runs `test_dispatch` once: every host-supported rung is forced via
`RATTLE_DISPATCH` (both regimes, override, 0 overhead), exactness vs
scalar oracle, ladder/pick tests, static + auto×5 checksum-gated.
Unsupported rungs SKIP, so any x86-64 runner passes; locally
**[VM t1]** all 3 SIMD rungs exact, auto 5/5 decode=avx-vnni-256 /
prefill=avx512-vnni-512, RESULT PASS.
