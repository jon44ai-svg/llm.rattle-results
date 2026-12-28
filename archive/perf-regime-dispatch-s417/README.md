# perf-regime-dispatch-s417 — portable regime-split dispatch (s417 retry)

Jon go-ahead 2026-12-28 (overnight): build/run, hypotheses
before/checked, **NO VNNI**. This is the LEFT portable-fallback
half of s417 ("Wire measured regime-split dispatch into engine";
gate: portable fallback exact, --vnni off identical). Disjoint:
new dir only, no engine/shipped dirs touched, no promotion.

## Problem

s133/s230 measured the ISA ladder (decode streaming wants
256-bit, prefill cache-resident wants 512-blocked) but wiring it
needs a CPUID surface / foreign-C VNNI trust decision. The part
that needs neither: **regime dispatch on shape alone** — decode
(T=1, weights streamed read-once) vs prefill (T>=32 in engine
`matmat_any`, weight row reused across tokens) want different
loop orders even in fully portable code. Engine today picks by
call site (`matvec_q` vs `matmat_any`), with no single selector,
no small-T (speculative-verify) regime, and no exactness gate
tying the paths together.

## Design

Plain C11, zero intrinsics, `-march=x86-64` (generic baseline):
nothing ISA-specific exists to dispatch *to*, so the dispatch is
purely regime/loop-order and runs anywhere. Contract mirrors
`perf-dispatch/`: `u` = unpacked Q4 values 0..15 (rows x cols),
`q` = int8 activations per token (T x cols), `out` int32
(T x rows). Integer arithmetic, bounded (|sum| <= cols*15*127;
cols<=8192 => <2^24), so every kernel is **exact**, order-free.

Kernels:
- `oracle` — scalar 1-accumulator reference.
- `decode` — T=1 streaming matvec, 4 partial accumulators over
  column quarters (ILP without ISA assumptions).
- `repeat` — prefill baseline: `decode` loop re-run per token
  (weight matrix re-streamed T times).
- `blocked` — prefill: row outer, column inner, one weight
  element shared across all T token accumulators (weight read
  once; q columns strided by cols).

Selector `regime_select(T, rows, cols)` (pure, unit-tested):
T==0 -> none; T==1 -> decode; T>=8 -> blocked; 2<=T<8 ->
blocked iff rows*cols >= 1 MiB (weight re-stream would leave
L2) else repeat. Override `RATTLE_REGIME=oracle|decode|repeat|
blocked|auto` for CI exactness forcing (the `--vnni off`
analogue: forcing any path must be bit-identical).

Shapes [VM t1]: decode rows=3072 cols=1024 (3 MiB u, Qwen3-0.6B
FFN-ish) and rows=1024 cols=3072; prefill same shapes T=4,32,128.
Paired interleaved rounds, order rotated, round 0 warmup
discarded, `taskset -c 3`, loadavg recorded. Exactness: random +
corners (u=15, q=+/-127, odd rows/cols/T incl. T=2,3,7,31).

## Hypotheses

Committed before any build/run of this harness.

- H1 (exactness): every kernel + every forced override
  bit-identical to oracle on all shapes incl. corners/odd
  [VM t1]. Why: bounded integer sums, no float, no ISA path.
  Pass/fail: any mismatch fails the row regardless of speed.
- H2 (no VNNI): `objdump -d` of the binary contains zero
  `vpdpbusd` and zero zmm registers; source contains zero
  intrinsic headers. Why: generic `-march=x86-64`, plain C.
- H3 (decode ILP): `decode` >= 1.15x oracle Gelem/s at
  rows=3072 cols=1024 [VM t1]. Why: 1-acc scalar is
  latency-bound on the add chain; 4 partials break it, and
  3 MiB streaming still leaves headroom vs DRAM. Range
  1.15-2.5x; if <1.15 the compiler already reassociated the
  oracle (integer, legal) and decode is redundant.
- H4 (prefill regime): `blocked` >= 1.5x `repeat` at T=32 and
  >= 2x at T=128, rows=3072 cols=1024 [VM t1]. Why: repeat
  re-streams 3 MiB x T from L3/DRAM; blocked reads it once and
  pays strided-q + T accumulators instead. At T=4 expect
  0.8-1.4x (crossover region the selector threshold guesses at).
- H5 (selector): auto pick equals the measured best kernel at
  T=1,4,32,128 on both shapes [VM t1]; T=4 is the at-risk pick.
  A miss at T=4 only = retune threshold, not a design failure.
- H6 (noise): A/A paired median (decode vs decode) within
  0.95-1.05 [VM t1]. If H6 fails, ratios are inconclusive;
  increase rounds before claiming H3/H4.
- H7 (dispatch overhead): selector+indirection < 5 ns/call
  (rows=0-style empty call, best-of-5) [VM t1] — nil at
  per-tensor granularity, as s230 found for ISA dispatch.

## Results [VM t1]

Runs run1-run6 (`taskset -c 3`, loadavg 0.6-2.1, gcc 13.3
`-O3 -march=x86-64`). Min-of-rounds is the primary stat (median
steal-inflated at large T, aa med up to 1.29; aa min 0.93-1.03
except one 0.76/1.20 burst pair at T=128).

- Exactness PASS every run: all kernels + auto + blocked_t
  bit-identical to oracle, T in {1,2,3,4,7,8,31,32,128}, odd
  257x1023, corners u=15/q=+/-127. Selector unit tests PASS.
- No VNNI: vpdpbusd=0, zmm=0, intrinsic headers=0 (build.sh).
- Ceilings: repeat/decode/oracle ~8.8-9.1 Gelem/s min;
  blocked (strided q) 1.5-1.8; blocked_t 6.8-7.0 at T=32,
  8.3-8.4 at T=128.
- blocked_t/repeat min-ratio: T=4 0.14, T=32 0.77-0.84
  (both shapes), T=128 0.94-1.18 (noise-spread), T=32 at
  32 MiB 0.97-1.00. Portable weight reuse never clearly pays:
  generic-SSE2 dot is compute-bound, re-streaming weights from
  L3/DRAM is not the binding term at ~9 Gelem/s.
- Selector retuned to measured truth: T=1 decode, T>=2 repeat;
  blocked/blocked_t override-only (`RATTLE_REGIME=blocked`
  verified exact) as the seam for a future ISA body.
- regime_run tiny-call 15.9 ns incl. 16-elem kernel after
  caching the env override (was 56.7 ns getenv-per-call).

Verdict: portable regime dispatch is buildable, exact, and
free — but it is a no-op selector until an ISA dot body exists.
The measured regime split (s133: 256-streaming vs 512-blocked)
only becomes binding at VNNI-class rates (35-55 Gelem/s),
where bandwidth binds. Wiring this selector into the engine
today changes nothing; wiring it *with* the s230 ISA ladder is
the s417 completion, still gated on CPUID surface / Jon trust.
No engine change, no promotion, notebook rule 11 not triggered.

## Hypotheses checked

| # | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H1 | all paths exact | fails=0, 6 runs, corners+odd | held |
| H2 | zero vpdpbusd/zmm/intrinsics | 0/0/0 every build | held |
| H3 | decode >=1.15x oracle | repeat/oracle min 0.95-1.05 | FAILED: compiler vectorizes oracle too; 4-acc redundant |
| H4 | blocked >=1.5x/2x repeat T=32/128 | 0.21 / 0.25 | FAILED: strided q unvectorizable |
| H5 | auto = measured best | initial selector wrong at T>=2; retuned selector matches | FAILED then fixed by retune |
| H6 | aa median 0.95-1.05 | med up to 1.29, min 0.93-1.03 | FAILED for median; min-of-rounds adopted |
| H7 | overhead <5 ns/call | 56.7 ns (getenv/call), 15.9 cached incl kernel | FAILED as stated; indirection itself nil, env lookup was the cost |
| H8 | blocked_t >=1.3x T=32, >=1.5x T=128 | 0.77-0.84 / 0.94-1.18 min | FAILED: compute-bound, reuse doesn't pay |
| H9 | caching -> <20 ns | 15.9 ns | held |
| H10 | blocked_t >=1.3x at 32 MiB T=32 | 0.97-1.00 min | FAILED: even DRAM re-stream not binding at portable rates |

Belief dropped: "regime loop-order alone wins prefill."
Next: s417 completes only with ISA body behind this selector
(s230 ladder); portable fallback = repeat/decode, exact.

## Hypotheses (amendment, before blocked_t run)

Run1 (run1.txt) falsified the loop-order-only premise: strided-q
`blocked` is ~0.13-0.28x `repeat` at every T [VM t1] — generic
SSE2 auto-vectorizes the contiguous oracle/repeat inner loop but
cannot vectorize `q[t*cols+c]`, and acc[] spills to memory.
Engine already solves the layout half (`ActsT` transposed
activations in `matmat_any`). Amendment, stated before building
or running the variant:

- H8 (transposed blocked): `blocked_t` (q pre-transposed to
  qt[c*T+t], contiguous in t; transpose cost excluded, as engine
  amortizes ActsT across 28 layers) >= 1.3x `repeat` at T=32 and
  >= 1.5x at T=128, rows=3072 cols=1024 [VM t1]. Why: weight
  read once + contiguous vectorizable inner loop over t.
  At T=4 expect 0.7-1.2x (inner loop too short to vectorize
  well); selector small-T threshold then stays repeat-leaning.
- H9 (override caching): caching `RATTLE_REGIME` lookup once
  (static) drops tiny-call from 56.7 ns to < 20 ns/call [VM t1];
  getenv-per-call was the overhead, not indirection.

## Hypotheses (probe, before large-shape run)

- H10 (DRAM regime): at rows=32768 cols=1024 (32 MiB u > L3),
  T=32, `blocked_t`/`repeat` min-ratio >= 1.3 [VM t1]. Why:
  repeat re-streams 32 MiB x 32 from DRAM; blocked_t reads once.
  If H10 also fails, portable regime dispatch is repeat-always
  and the regime split only pays with ISA kernels (s133).
