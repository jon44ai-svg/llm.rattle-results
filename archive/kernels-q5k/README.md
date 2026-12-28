# kernels-q5k — Restore Q5_K dequant, matvec and dispatch (s437)

Row: "Restore Q5_K dequant matvec and dispatch" (lost s321
last-line-wins overwrite; Q5_K_M files need it). Gate: dequant
bit-identical to gguf-py, matvec error logged, hypotheses first.
No Qwen/model download tonight: synthetic Q5_K blocks only.
Disjoint dir `kernels-q5k/` only; no shipped-engine promotion, no VNNI.

## Format (from local llama.cpp headers, read before writing code)

`~/workspace/llama.cpp/ggml/src/ggml-common.h` `block_q5_K`, 176 B /
256 elements (5.5 bpw), type id 13 (also `loader/gguf/gguf_ref.py`):

| offset | field |
|---|---|
| 0 | `d` f16 super-block scale for scales |
| 2 | `dmin` f16 super-block scale for mins |
| 4 | `scales[12]` 6-bit scale/min pairs, 8 sub-blocks of 32 (`get_scale_min_k4`, same packing as Q4_K) |
| 16 | `qh[32]` high bit (bit 4) of each quant |
| 48 | `qs[128]` low 4 bits, low nibble = first 32 of each 64, high nibble = second 32 |

Dequant (ggml `dequantize_row_q5_K`, gguf-py `Q5_K.dequantize_blocks`):
for sub-block j, `y = (d*sc_j) * u - (dmin*mn_j)`, `u` in 0..31,
qh bit for element i is bit `(i/32)` of `qh[i%32]`.

Existing patterns mirrored: `kernels/q4k-block/oracle.py` (exact
integer S/M oracle, same scale/min unpack, same LCG),
`kernels/q6k/q6k_ref.py` (oracle vs gguf-py cross-check),
`perf-dispatch/` (runtime CPU dispatch, interleaved rounds,
`taskset -c 0`, median, [VM t1] label). Engine currently rejects
Q5_K by name (`arch-audit/README.md`); this dir is the restore
probe, not an engine integration.

## Plan

- `oracle.py` — pure-Python dequant + f64 matvec oracle, deterministic
  synthetic blocks (LCG), cross-check vs gguf-py from the local
  llama.cpp checkout if importable (not vendored, no download).
- `q5k.h` / `q5k.c` — C probe:
  - `q5k_dequant_row` scalar f32, `-ffp-contract=off`, same op order
    as gguf-py (`d*sc`, `dmin*mn`, `d1*u - m1`).
  - `q5k_matvec_f32` scalar dequant-on-the-fly matvec.
  - `q5k_matvec_q8` integer path mirroring ggml vec_dot shape:
    per-block exact integers `S = sum_j sc_j * sum u*q`,
    `M = sum_j mn_j * sum q`, epilogue `d_q8 * (d*S - dmin*M)`;
    scalar and AVX2 (`vpmaddubsw`+`vpmaddwd`, no VNNI) kernels
    behind runtime dispatch (`__builtin_cpu_supports("avx2")`),
    with a force-scalar override for the paired bench.
  - Type dispatch: ggml type id 13 -> Q5_K kernels, anything else
    rejected with an error code (no silent fallback).
- `bench_q5k.c` — correctness gates + interleaved paired bench
  (scalar vs AVX2 q8, f32 scalar), cache-resident and streaming
  shapes, load average recorded before/after, median of rounds.
- `check.py` — runs oracle + C probe, compares dequant bits vs
  gguf-py and matvec vs f64 oracle, prints the gate verdict.

## Hypotheses

Written and committed before any experiment ran (CLAUDE rule 12).
All speed numbers [VM t1], single thread pinned `taskset -c 0`.

1. Dequant exactness: C `q5k_dequant_row` is bit-identical to
   gguf-py `Q5_K.dequantize_blocks` on 100% of elements over
   >= 4096 synthetic blocks, because both compute
   `(d*sc)*u - (dmin*mn)` in f32 with the same rounding and the C
   build uses `-ffp-contract=off` (no FMA contraction). Any mismatch
   would point at qh bit ordering or scale/min unpack, not rounding.
2. f32 matvec error: max abs error vs the Python f64 oracle
   < 0.01 and max relative error < 1e-4 at 1024 cols with synthetic
   `d` in [0.0005, 0.002], activations in [-1, 1] — f32 accumulation
   over 1024 terms of magnitude ~<2 should err ~1e-5 relative.
3. q8 integer path: scalar and AVX2 produce identical S/M integers
   (exact, every block), and the q8 matvec's RMS relative error vs
   the f32 matvec is < 1% (per-256 activation quantisation to
   [-127,127] is the only error source; weights are exact).
4. Speed, cache-resident (2048x1024, ~1.4 MiB packed) [VM t1]:
   scalar f32 matvec 0.3-0.9 Gelem/s; scalar q8 0.5-1.2 Gelem/s;
   AVX2 q8 2-5 Gelem/s. AVX2 unpack of nibbles+qh, not the dot,
   should bound it (dot-only ceiling was 26.5-30 Gelem/s in
   `perf-dispatch/`), so this stays far below the ggml
   ~11.4 GB/s packed bar (= ~16.6 Gelem/s at 0.6875 B/elem).
5. Speed, streaming (65536x1024, ~44 MiB packed) [VM t1]: AVX2 q8
   drops vs cache-resident but by < 2x, since at <=5 Gelem/s it
   reads <=3.4 GB/s packed, below this VM's streaming bandwidth;
   i.e. still compute/unpack-bound, not DRAM-bound.
6. Dispatch: type-id dispatch rejects non-13 types with an error
   (tested), and CPU dispatch picks AVX2 on this VM (avx2 flag
   present in /proc/cpuinfo) while the force-scalar override
   reproduces scalar results exactly.

## Results

Run: `bash build.sh && python3 oracle.py && python3 check.py &&
taskset -c 0 ./q5k_probe bench` (gcc 13.3, AMD EPYC 9D64 VM,
loadavg ~1.2-1.4 during both bench runs — parallel workers on the
shared VM; variants interleaved per round, median reported).
Raw output: `check.txt`, `bench-run1.txt`, `bench-run2.txt`.
Disassembly: `vpmaddubsw`/`vpmaddwd` present, `vpdpbusd` count 0
(no VNNI). Activation q8 quantisation is once per token and not
timed in the q8 matvec numbers.

Correctness (`check.txt`):

- Dequant bit-identical to gguf-py: 2,097,152/2,097,152 elements
  (8192 synthetic blocks).
- f32 matvec vs Python f64 oracle (64x1024): max abs err 4.859e-05,
  max rel err 1.392e-06.
- q8 matvec vs f32 matvec: RMS rel err 0.00188 (64x1024);
  0.00228 cache shape, 0.00443 stream shape in bench.
- q8 scalar vs AVX2 dispatch: bitwise identical outputs in check
  and both bench shapes (exact integer S/M).
- Dispatch: type 13 rc=0, type 14 (Q6_K) rc=-1, cols=1000 rc=-2;
  `cpu_path avx2` on this VM.

Speed [VM t1], median Gelem/s, two paired runs (packed-equiv GB/s
at 0.6875 B/elem in parentheses for the AVX2 path):

| shape | f32-scalar | q8-scalar | q8-AVX2 dispatch |
|---|---|---|---|
| cache 2048x1024 (1.4 MiB) | 0.42 / 0.32 | 0.40 / 0.31 | 9.73 / 10.13 (6.69 / 6.97 GB/s) |
| stream 65536x1024 (44 MiB) | 0.44 / 0.27 | 0.40 / 0.26 | 9.11 / 9.47 (6.26 / 6.51 GB/s) |

Scalar medians move ~30% between runs under shared-VM load; AVX2
medians are stable within ~5% (individual rounds dip to ~2-4
Gelem/s when preempted). AVX2 q8 is ~24-36x the scalar paths and
~55-60% of the ggml ~11.4 GB/s packed bar quoted in CLAUDE.md —
a restore probe, not yet a ggml-beating kernel; the remaining gap
is unpack + horizontal-reduce per sub-block (8 reduces/block) and
no repack. Next step if promoted (Jon's call, not done here):
wire type-13 dispatch into the shipped engine's loader/matvec and
gate on a real Q5_K_M file when a download is authorised.

## Hypotheses checked

| # | predicted | measured [VM t1] | verdict |
|---|---|---|---|
| 1 | dequant bit-identical 100% vs gguf-py | 2,097,152/2,097,152 elem | held |
| 2 | f32 matvec max abs < 0.01, max rel < 1e-4 | 4.859e-05 abs, 1.392e-06 rel | held, ~200x inside gate |
| 3 | q8 scalar == AVX2 exact; RMS rel err < 1% | bitwise identical everywhere; RMS rel 0.0019-0.0044 | held |
| 4 | cache: f32 0.3-0.9, q8-scalar 0.5-1.2, AVX2 2-5 Gelem/s | f32 0.32-0.42, q8-scalar 0.31-0.40, AVX2 9.73-10.13 | f32 held; q8-scalar FAILED low (per-element `u_at` index math, no faster than f32 dequant path); AVX2 FAILED high (~2x top of range — nibble+qh unpack is cheaper than assumed, compiler unrolls the 8 sub-blocks; still below ggml bar as predicted in direction) |
| 5 | stream AVX2 drop < 2x vs cache | 9.11-9.47 vs 9.73-10.13 (~6% drop) | held; compute/unpack-bound at ~6.5 GB/s packed |
| 6 | dispatch rejects non-13, picks AVX2, force-scalar exact | rc -1/-2 as designed, cpu_path avx2, scalar bitwise equal | held |

Belief updates: (a) scalar integer path buys nothing over scalar
f32 dequant — only the SIMD integer path matters; (b) AVX2
maddubs Q5_K unpack+dot already reaches ~6.5-7.0 GB/s packed-equiv
without repack/VNNI, so the Q5_K restore is not the bottleneck
risk it looked like; closing to ggml's bar is a repack/reduce
problem, same class as Q4_K/Q6_K.
