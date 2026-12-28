# s121 spike — proved Q4_K maddubs asm in the engine matvec: NOT feasible today

Question: can `crates/q4k-asm`'s proved `maddubs_dot` (AVX2
`vpmaddubsw` body, `specs/Maddubs.antt`) be called from engine-v17's
matvec so the machine code runs?

Answer: **no, not in the engine's build.** The asm body only runs in
a *verdict* (proved whole-program) build. Engine-v17 is built
`--unproved` (6451-line single crate, no contracts), and an unproved
build silently runs the asm fn's scalar reference body instead.
Integrating it would make the block dot slower, not faster, and no
`vpmaddubsw` would execute. No engine-v18 was created; nothing was
weakened.

## Evidence [VM t1], pinned compiler 01736db1

1. Upstream docs (openrattle checkout):
   - `rattle/logic/assembly/README.md`: "A verdict covers the code…
     **An unproved build runs the reference**, as the interpreter does."
   - `rattle/bazel/proofs.bzl` (`processor` attr): "An unproved build
     ignores this."
   - `rattle/docs/REFERENCE.md`: `unproved` modules — "A program that
     needs the rest at run time gets no verdict." So marking the
     engine unproved and the kernel proved does not compose.
   - `crates/q4k-asm/src/main.rt` itself: "an unproved build runs the
     reference body below, so bench numbers only mean anything from
     a proved (verdict) build."

2. This spike crate (`src/main.rt`): `maddubs_dot` + `specs/` copied
   verbatim from `crates/q4k-asm`, called from a plain contract-free
   fn shaped like engine-v17's block dot (unpack 32 nibbles, dot vs
   Q8_K qs), plus a portable-SIMD twin of
   `q4k_block_sm_simd`'s inner shape. Built exactly like the engine
   (`build.sh`, `--unproved -O3`):
   - `note: this build checks no proof, so no theorem covers it`
   - **`vpmaddubsw` count in binary: 0** (`build-unproved.log`).
     Same for the stock `crates/q4k-asm` unproved build: 0.
   - Correctness ok (asm-fn path == SIMD twin == 15360 on the known
     vector; bench checksums identical, -5030454).
   - Bench, 4096 rows × 8 blocks = 32768 block dots, 27 rounds,
     medians, other benches in parallel (spikes in `bench2.txt`):
     asm-fn/reference path **13.05 ns/dot [VM t1]** vs portable-SIMD
     twin **5.79 ns/dot [VM t1]** — integrating today is a ~2.3×
     *slowdown* of the block dot vs the shape engine-v17 already
     has (and decode's hot path is the lanes-are-rows nib64 kernel,
     which has no horizontal sum at all).
   - Stock q4k-asm unproved, 16.7M elements: `asm` best 911,980 ns
     vs `scalar` 843,067 ns [VM t1] — same reference body, as
     documented.

3. Exact compiler errors for the proved routes (verbatim):
   - Build without `--unproved`:
     `error: this step's executable has no verdict, so it needs '--unproved'`
   - `rattle theorem` on the spike crate:
     `error: this step needs '--logic-hashes'`
     (the supported proved path is Bazel inside the Open Rattle
     tree — CI's `proved` job stages `crates/*` into
     `examples/`; no bazel on this VM, and a verdict still requires
     proving the *whole program*, engine included.)

## What is missing upstream (the ask)

One of, in preference order:

1. **Mixed verdict / proved-library linking**: a verdict (or
   `archive`) for a proved kernel crate whose asm bodies are emitted
   as machine code, linkable into an unproved program, with the
   contract's `requires` either runtime-checked at the boundary or
   explicitly trusted-and-labelled. Today `archive`/`link`/`build`
   all require `--unproved` and emit the reference body; `object`
   is "machine code that no theorem covers".
2. **`--unproved` + asm**: an explicit opt-in flag to emit asm bodies
   in unproved builds (labelled unproved, since callers' `requires`
   are unchecked — a violating caller could make the asm read out of
   bounds; that is presumably why it does not exist).
3. Proving the engine crate itself: contracts + proofs for 6451
   lines incl. IO/tokenizer/sampler. Not a kernel task; nobody
   should start it to get one dot product.

## Alternatives that exist today (not done here)

- **Foreign code**: `extern "C"` maddubs object linked via
  `--image` (contract as `--axiom` only matters under a verdict).
  Feasible but it is an *unproved* body behind the proved contract —
  s133 DESIGN.md fallback (b) — a new trust decision for Jon, and it
  must be labelled wherever "proved" is claimed. It also buys the
  row-wise shape (unpack + hsum per 32) vs nib64's lanes-are-rows;
  s133 measured VNNI-256 ~1.5× AVX2 cache / ~1.3× streaming
  [VM t1] for the raw dot, before unpack/epilogue.
- **Portable SIMD**: already the engine's path; the twin above is
  the current shape and it beats the reference body [VM t1].

## Side finding

The SIMD twin's i16 `reduce_sum` wraps at the contract's edge:
u=15×32, q=127×32 gives -4576, not 60960 (bench qs here are bounded
|qs|≤32 to keep it exact). Engine-v17's `q4k_block_sm_simd` has the
same `Simd<i16,32>` reduce shape — worth a separate check of what
bound real Q8_K activations + nibbles actually reach (s121 did not
change engine numerics; gen_sha untouched).

## Files

- `src/main.rt` — spike crate (asm fn verbatim from q4k-asm).
- `specs/Lib.antt`, `specs/Maddubs.antt` — verbatim copies.
- `build.sh` — unproved build + vpmaddubsw count; output to /tmp.
- `build-unproved.log`, `bench2.txt` — raw evidence [VM t1].
  Jewel to re-run sequentially before quoting absolutes.

Jewel sequential-ish re-run 2026-12-27 (bench-seq.txt): asm/reference median 6.66 ns/dot vs SIMD twin 3.60 ns/dot [VM t1] (~1.85x slower; other wave benches still running). vpmaddubsw count re-verified 0.
