# kernels-q8 — Restore Q8_0 dequant, matvec and dispatch (s438)

Row: "Restore Q8_0 matvec and engine dispatch" (lost s322
last-line-wins overwrite; Q8_0 files need it). Gate: dequant
bit-identical to gguf-py (exact oracle), matvec error logged,
kernel bench [VM t1], hypotheses first. No downloads tonight:
synthetic Q8_0 blocks only, so the "real tensor" half of the row
gate stays open until a Q8_0 file is authorised/present.
Disjoint dir `kernels-q8/` only; no shipped-engine edit/promotion,
no VNNI, no .kanban/STATUS edits from this worker. "Engine
dispatch" here is therefore the dispatch surface the engine would
call (type-id -> kernel, reject-by-name for everything else,
mirroring `type_block` in engine-v19-kvauto which already parses
type 8 as (32, 34) but rejects it at validate); wiring it into the
shipped engine is a follow-up row, not done here.

## Format (from local llama.cpp headers, read before writing code)

`~/workspace/llama.cpp/ggml/src/ggml-common.h` `block_q8_0`, 34 B /
32 elements (8.5 bpw, 1.0625 B/elem), type id 8
(`GGML_TYPE_Q8_0 = 8` in ggml.h):

| offset | field |
|---|---|
| 0 | `d` f16 block scale |
| 2 | `qs[32]` int8 quants, -128..127 |

Dequant (gguf-py `Q8_0.dequantize_blocks`: `x.astype(f32) * d`):
`y_i = d * qs_i`. No mins, no sub-block scales — the simplest
quant in the set, which is exactly why its kernel should be
dot/reduce-bound rather than unpack-bound.

Existing patterns mirrored: `kernels-q5k/` (s437: exact oracle,
scalar + AVX2 integer path behind runtime dispatch, type dispatch
rejecting non-matching ids, interleaved paired bench, `taskset -c 0`,
median, [VM t1] label). Integer path mirrors ggml
`vec_dot_q8_0_q8_0` shape: activations quantised per 32 to int8
q in [-127,127] with scale d_x, exact integer
`S = sum_i qs_i * q_i` per block (|S| <= 32*128*127 = 520192, fits
i32 with huge headroom), epilogue `acc += (d_w * d_x) * S`.
AVX2 dot without VNNI uses the ggml sign trick:
`maddubs(sign(w,w), sign(q,w))` — first operand becomes |w| as
unsigned (|-128| = 128 fits u8), second carries the sign, pair sums
|2*128*127| = 32512 < 32767 so `vpmaddubsw` cannot saturate;
then `vpmaddwd` with ones + horizontal reduce, same as s437.

## Plan

- `oracle.py` — pure-Python dequant + f64 matvec oracle,
  deterministic synthetic blocks (same LCG family as s437),
  cross-check vs gguf-py from the local llama.cpp checkout if
  importable (not vendored, no download). Exact-integer S identity
  checked in Python.
- `q8.h` / `q8.c` — C probe:
  - `q8_dequant_row` scalar f32, `-ffp-contract=off`.
  - `q8_matvec_f32` scalar dequant-on-the-fly matvec.
  - `q8_quantize_act` per-32 activation quantisation.
  - `q8_matvec_q8` integer path: scalar and AVX2 (sign trick +
    `vpmaddubsw`/`vpmaddwd`, no VNNI) behind runtime dispatch
    (`__builtin_cpu_supports("avx2")`), force-scalar override for
    the paired bench. Same per-block epilogue order in both paths,
    so outputs should be bitwise identical, not just close.
  - Type dispatch: ggml type id 8 -> Q8_0 kernels, anything else
    rejected with an error code (no silent fallback); bad shape
    (cols not a positive multiple of 32) rejected separately.
  - Crafted edge blocks in the check: qs all -128 with q all 127
    (S = -520192 exactly, the sign-trick corner), qs all 127 with
    q all -127, alternating extremes.
- `bench_q8.c` — correctness gates + interleaved paired bench
  (f32 scalar, q8 scalar, q8 dispatch), cache-resident and
  streaming shapes, load average before/after, median of rounds.
- `check.py` — runs oracle + C probe, compares dequant bits vs
  gguf-py and matvec vs f64 oracle, prints the gate verdict.

## Hypotheses

Written and committed before any experiment ran (CLAUDE rule 12).
All speed numbers [VM t1], single thread pinned `taskset -c 0`.

1. Dequant exactness: C `q8_dequant_row` is bit-identical to
   gguf-py `Q8_0.dequantize_blocks` on 100% of elements over
   >= 8192 synthetic blocks, because both compute one f32
   multiply `d * (f32)qs_i` (operand order is exact-commutative in
   IEEE) and the C build uses `-ffp-contract=off`. Any mismatch
   would point at the f16 decode or int8 sign handling, not
   rounding.
2. f32 matvec error: max abs error vs the Python f64 oracle
   < 0.01 and max relative error < 1e-4 at 64x1024 with synthetic
   `d` in [0.0005, 0.002], qs uniform int8, activations in
   [-1, 1] — f32 accumulation over 1024 terms, |y| ~ O(1), should
   err ~1e-6 relative (same gate as s437, which landed ~200x
   inside it).
3. q8 integer path exactness: scalar and AVX2 produce bitwise
   identical matvec outputs (exact integer S per block, identical
   epilogue order), including the crafted qs=-128 corner blocks;
   and the q8 matvec's RMS relative error vs the f32 matvec is
   < 0.5% at 64x1024 (per-32 activation quantisation to
   [-127,127] is the only error source — finer than s437's
   per-256, which measured 0.19% RMS; weights are exact).
4. Speed, cache-resident (2048x1024, ~2.1 MiB packed) [VM t1]:
   scalar f32 matvec 0.4-1.5 Gelem/s; scalar q8 0.4-1.5 Gelem/s
   (s437 lesson: scalar integer buys ~nothing over scalar f32);
   AVX2 q8 6-12 Gelem/s (= 6.4-12.8 GB/s packed at
   1.0625 B/elem). Reasoning: per 32 elements the AVX2 path is
   2 sign ops + maddubs + madd + one horizontal reduce + scalar
   epilogue — no nibble/qh unpack (cheaper than Q5_K per elem)
   but 8x more epilogues per element than Q5_K's per-256, and
   Q5_K AVX2 measured 9.7-10.1 Gelem/s cache-resident; Q8_0
   should land in the same band, bounded by reduce+epilogue
   per 32, not by the dot.
5. Speed, streaming (65536x1024, ~68 MiB packed) [VM t1]: AVX2 q8
   drops vs cache-resident but by < 2x. At 6-12 Gelem/s it reads
   6.4-12.8 GB/s packed, which may approach this shared VM's
   single-core streaming bandwidth, so a visible drop (unlike
   Q5_K's ~6%) is plausible; > 2x would mean DRAM-bound well
   below the compute rate.
6. Dispatch: type-id dispatch rejects non-8 types with an error
   (tested, incl. type 13 Q5_K and type 14 Q6_K), bad shape
   cols=1000 rejected separately, CPU dispatch picks AVX2 on this
   VM (avx2 flag present in /proc/cpuinfo), and the force-scalar
   override reproduces scalar results exactly.

## Results

Run: `bash build.sh && python3 oracle.py && python3 check.py &&
taskset -c 0 ./q8_probe bench` (gcc, AMD EPYC VM, loadavg ~0.6-0.8;
variants interleaved per round, median reported). Raw output:
`check.txt`, `bench-run1.txt` .. `bench-run4.txt`. Disassembly:
`vpsignb` x2, `vpmaddubsw`, `vpmaddwd` present, `vpdpbusd` count 0
(no VNNI). Activation q8 quantisation is once per token and not
timed in the q8 matvec numbers.

Correctness (`check.txt`):

- Dequant bit-identical to gguf-py: 262,144/262,144 elements
  (8192 synthetic blocks).
- f32 matvec vs Python f64 oracle (64x1024): max abs err 3.154e-06,
  max rel err 9.389e-06.
- q8 matvec vs f32 matvec: RMS rel err 0.00434 (64x1024);
  0.00397 cache shape, 0.00387 stream shape in bench.
- q8 scalar vs AVX2 dispatch: bitwise identical outputs in check
  and both bench shapes, all four runs (exact integer S).
- Crafted corners exact: qs=-128/q=127 S=-520192, qs=127/q=-127
  S=-516128, qs=-128/q=-127 S=520192, qs=127/q=127 S=516128,
  scalar and dispatch bitwise equal on each.
- Dispatch: type 8 rc=0 (f32 and q8), type 13 (Q5_K) rc=-1,
  type 14 (Q6_K) rc=-1, cols=1000 rc=-2; `cpu_path avx2`.

Speed [VM t1], median Gelem/s. The shared VM was steal-halved for
parts of runs 2-4 (every variant, incl. scalar, drops ~2x together
while per-round maxes stay at run-1 level; loadavg stayed ~0.6-0.8,
so this is host steal, not local load). Uncontended numbers are
run 1 (both shapes) and runs 2/4 cache; contended medians are
reported, not hidden:

| shape | f32-scalar | q8-scalar | q8-AVX2 dispatch |
|---|---|---|---|
| cache 2048x1024 (2.1 MiB) | 0.93 / 0.94 / 0.46* / 0.92 | 1.21 / 1.22 / 0.59* / 1.17 | 6.98 / 6.87 / 3.43* / 6.78 (7.42/7.29/-/7.21 GB/s packed) |
| stream 65536x1024 (68 MiB) | 0.94 / 0.47* / 0.43* / 0.52* | 1.21 / 0.59* / 0.56* / 0.61* | 6.92 / 3.59* / 3.50* / 4.28* (7.36 GB/s packed run 1) |

(* steal-contended median; per-round max in those runs still
reaches ~6.8-7.0 Gelem/s AVX2, ~0.93-0.96 f32-scalar.)

Uncontended AVX2 q8 is ~7.5x f32-scalar and ~5.7x q8-scalar at
~7.3-7.4 GB/s packed-equiv — below Q5_K's 6.7-7.0 GB/s packed in
absolute GB/s terms only slightly above, and well below its
9.7-10.1 Gelem/s because Q8_0 carries 1.0625 B/elem vs Q5_K's
0.6875 and pays a horizontal reduce + scalar epilogue every
32 elements instead of every 256. Stream vs cache in the one fully
uncontended run: 6.92 vs 6.98 Gelem/s (~1% drop) — compute/
reduce-bound at ~7.4 GB/s packed, not DRAM-bound. Closing toward
ggml's vec_dot bar needs the per-32 reduce amortised (multi-block
vector accumulators with per-block scales, repack, or FMA epilogue
batching), same class as Q4_K/Q5_K/Q6_K; that changes summation
order, so it needs its own gate (tolerance, not bitwise).
Next step if promoted (Jon's call, not done here): wire type-8
dispatch into the shipped engine's validate/matvec (engine already
parses (32, 34) in `type_block`) and gate on a real Q8_0 tensor
when a download is authorised — synthetic-only tonight leaves that
half of the row gate open.

## Hypotheses checked

| # | predicted | measured [VM t1] | verdict |
|---|---|---|---|
| 1 | dequant bit-identical 100% vs gguf-py | 262,144/262,144 elem | held |
| 2 | f32 matvec max abs < 0.01, max rel < 1e-4 | 3.154e-06 abs, 9.389e-06 rel | held, ~10-3000x inside gate |
| 3 | q8 scalar == AVX2 bitwise incl. qs=-128 corners; RMS rel err < 0.5% | bitwise identical everywhere, corners exact; RMS rel 0.0039-0.0043 | held, but barely on RMS and for the wrong reason: per-32 vs per-256 barely changes amax for uniform activations (amax saturates near 1 either way), so RMS is ~2x s437's, not finer. Outlier-heavy real activations are where per-32 should win; untested synthetic-only |
| 4 | cache: f32 0.4-1.5, q8-scalar 0.4-1.5, AVX2 6-12 Gelem/s | uncontended f32 0.92-0.94, q8-scalar 1.17-1.22, AVX2 6.78-6.98 | held (all three; scalar q8 ~1.3x f32-scalar here, unlike Q5_K where they tied — no unpack index math to eat the gain). AVX2 at the low end of range: reduce+epilogue per 32 is the bound, as predicted |
| 5 | stream AVX2 drop < 2x vs cache | run 1 uncontended 6.92 vs 6.98 (~1%); contended runs drop uniformly across variants | held; compute/reduce-bound at ~7.4 GB/s packed, not DRAM-bound. Contended medians are steal, not bandwidth (scalar halves too) |
| 6 | dispatch rejects non-8, bad shape separate, picks AVX2, force-scalar exact | rc -1 (13, 14) / -2 (cols=1000), cpu_path avx2, scalar bitwise equal | held |

Belief updates: (a) Q8_0 restore is exact and dispatchable today;
its kernel is reduce/epilogue-bound per 32 elements, so the
optimisation that matters is amortising the horizontal reduce
across blocks (accepting a tolerance gate), not a better dot;
(b) activation-quant RMS on uniform synthetic data does not
improve with finer blocks — don't quote per-32 as an accuracy win
without outlier-shaped activations; (c) VM steal can halve every
variant mid-bench at loadavg < 1 — paired interleaving + per-round
maxes are what make the ratio claims survive it.
