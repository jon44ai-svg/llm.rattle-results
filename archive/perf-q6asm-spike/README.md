# s122 spike — proved Q6_K maddubs asm in engine matvec: same blocker, worse shape

Blocker analysis, upstream ask, and alternatives are in
`../perf-q4asm-spike/README.md` (s121) and apply unchanged. This
file only records what is Q6-specific. No engine change; nothing
weakened.

## Blocker confirmed for q6k-block

`src/main.rt` = `crates/q6k-block/src/main.rt` verbatim through
`block_sm` (incl. `maddubs_dot_u6` asm fn, `specs/` verbatim),
plus a contract-free caller and SIMD twin. Built unproved exactly
like the engine (`build.sh`, pinned compiler 01736db1):

- `note: this build checks no proof, so no theorem covers it`
- **`vpmaddubsw` count in binary: 0** (`build-unproved.log`)
- Correctness: asm path == SIMD twin == 128016 at full range
  (u=63, q=127, 16 lanes); block S identical (483273); bench
  checksums identical both paths.

## Q6-specific numbers [VM t1], paired interleaved rounds

Heavy parallel load (loadavg ~6); absolutes inflated, paired
ratios + mins are the claim. 4096×4 blocks, 15 rounds ×2 runs
(`bench.txt`, `bench2.txt`), `taskset -c 3`:

| path | min | median range |
|---|---:|---:|
| asm-fn/reference, per 16-wt subblock dot | 99–154 ns/dot | 134–236 ns/dot |
| portable-SIMD twin, per subblock dot | 3.14–3.15 ns/dot | 3.19–4.09 ns/dot |
| full block S, asm path (16 padded calls + scalar unpack) | 9.5–15.5 µs/block | 11.7–19.3 µs/block |
| full block S, SIMD twin (same scalar unpack) | 7.2–11.6 µs/block | 8.5–14.8 µs/block |

Paired per-round ratios: subblock asm/SIMD ~37–74× slower;
block asm/SIMD ~1.40–1.44× slower (scalar `u_at` unpack
dominates both block paths). Unlike s121's Q4 reference body
(6.66 ns/dot [VM t1], apparently vectorized), the u6 reference
body does not vectorize here — integrating today is far worse
than the s121 ~1.85× slowdown. The SIMD twin widens i16→i32
before `reduce_sum`, so it is exact at full Q8 range
(|sum| ≤ 128016); no s121-style i16 wrap.

## Why Q6 gains less even if the blocker lifts

- **Shape waste**: a Q6 subblock is 16 weights with its own
  scale; `maddubs_dot_u6` consumes multiples of 32, so each call
  is half zero-padding, 16 calls + 16 horizontal sums per block
  (crate doc: "correctness stepping stone, not the fused speed
  path"). Q4's 32-wide subblock fits the asm exactly; Q6 does
  not. A usable proved Q6 kernel needs a new shape — 16-wide
  maddubs, or two subblocks per call with the scale epilogue
  inside the asm/proof (s32 territory) — on top of s121's
  mixed-verdict ask. That is the only upstream-ask delta.
- **Less headroom**: profile2 [VM t1] decode: mv_logits (Q6
  tied emb) 22.66% of step, all-Q6 31.7% at 21.9 GB/s
  effective — already near stream bandwidth, vs Q4's 12.6 GB/s.
  Logits are the biggest single bucket but bandwidth-shaped;
  profile2's lever there is slimming the repack (276→~216
  B/block, ~1.75 ms/step), not a faster dot. Prefill
  final_logits is 1.27% — asm there is noise.

## Foreign-C route sizing (delta vs s121)

Same trust decision as s121 (unproved body behind proved
contract, Jon's call). Q6-specific sizing:

- Orig-layout C maddubs kernel (ggml `vec_dot_q6_K` shape:
  ql/qh shuffle-unpack + `vpmaddubsw`/`vpmaddwd` per 32):
  ~80–120 lines AVX2 intrinsics + link/dispatch plumbing.
  Expected ~ggml's 13.8 GB/s orig (perf-decode-q6 denominator
  [VM t1]) — **below** current r32-i8-2acci token stream
  14.5–17.0 GB/s orig and logits' 22.2 GB/s repacked-effective
  [VM t1]. No expected win; do not build.
- Only variant with upside: foreign VNNI kernel over the
  repacked r32 layout replacing r32-i8-2acci — a new kernel
  (~200+ lines, lanes-are-rows, dispatch per s133), not an
  asm-integration. Separate decision, not s122.

## Verdict

s122 cannot land as engine integration today, for s121's reason
plus Q6's padded-16 shape. If upstream mixed-verdict lands,
Q4 (s121) reuses its proved kernel as-is; Q6 additionally needs
the s32-shaped proved kernel first. Until then the engine's
r32-i8-2acci Q6 path stands.

## Files

- `src/main.rt` — q6k-block verbatim + caller/twin/bench.
- `specs/` — verbatim from `crates/q6k-block`.
- `build.sh`, `build-unproved.log`, `bench.txt`, `bench2.txt`.
  Jewel to re-run sequentially before quoting absolutes.
