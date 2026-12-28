# engine-v18-parload — parallel load candidate (s202, 2026-12-27)

engine-v17 + parallel `repack_stream` per perf-loadtime (s158).
Anchor transform (`transform.py`) replaces the streaming convert
with row-group-partitioned scoped threads; everything else v17.

## Design

- `--load-threads N` (0..8, default 0 = `min(available_parallelism, 4)`;
  auto resolved to 4 on this VM). Weights line prints `load_threads=`.
- Per tensor, row-groups (64 Q4 rows / 32 Q6 rows) split into
  contiguous ranges balanced to ±1 group — byte-balanced since
  group bytes are uniform within a tensor, and the ~128 MB
  embedding splits too (tensor-granular would cap/imbalance).
- Each worker opens its **own File** (sidesteps the unverified
  `&File: Sync` question from s158), preads its groups, builds its
  own RepStore fragment with fragment-local group indices. Fill
  logic is v17's verbatim per group.
- Main thread takes range 0, joins workers in range order,
  concatenates fragments (`extend_from_slice`) — deterministic,
  byte-identical store, same `rep_idx` order. Cost: one extra
  458 MB concat copy; visible at t1 below.
- `threads == 1`: no spawn, one fragment (still concat copy).
  `--prefill orig-drop` unchanged (serial arena + repack).

Rattle threading did **not** block: `thread::scope` + join
(Result<T, Infallible>, unwrap) + `available_parallelism` all work
unproved; zero `simplify` notes.

## Gates [VM t1] (`gates.txt`)

- pp128/gen128 greedy gen_sha **`6f9867799d6f`** at
  `--load-threads` 1, 2 and 4; weights line identical
  (168 Q4 + 29 Q6, fallback 0, orig 390,491,136 B,
  repacked 457,668,608 B).
- Paris correct at auto threads (4).

## Paired load bench [VM t1/t2/t4] (`bench.txt`)

Interleaved rotated rounds ×3, gen1, warm cache, CPUs t1=3,
t2=3,1, t4=3,1,2,0. **Severe sibling contention** (loadavg
~7.0/5.0/4.6; absolutes ~6× the quiet load_s≈1.21 [VM t1] from
perf-loadtime — unquotable). Paired same-round ratio vs
v17-serial is the claim:

| variant | load_s med | paired load | paired repack |
|---|---:|---:|---:|
| v17-serial [VM t1] | 7.256 | 1.000 | 1.000 |
| parload-t1 [VM t1] | 8.243 | 1.099 [0.87..1.20] | 1.158 |
| parload-t2 [VM t2] | 3.413 | **0.398** [0.40..0.47] | 0.432 |
| parload-t4 [VM t4] | 3.198 | **0.444** [0.34..0.70] | 0.495 |

t2/t4 cut load to ~0.40–0.44× serial paired (≈2.3–2.5×) under
contention, consistent with s158's C-bench direction (warm t2
×1.3–1.5, t4 ×2.7–3.2 on load phase). t4 ≈ t2 here: ~1.5-CPU
quota + neighbours, not a scaling law. t1 pays ~10% for the
fragment concat copy — if adopted, serial path should skip
fragments (fill in place) or accept it as the price of one code
path; disjoint-slice fill would remove the copy at all t.

Cold load unmeasured here; s158 found cold flat ~7.2 s at every
thread count on this VM's IO throttle — parallel buys ~0 cold
here, real-disk cold still unproven.

## Verdict

Candidate works, bit-identical, ~2.3–2.5× paired load cut at
t2/t4 under contention. Adoption gates: quiet-VM paired re-bench
(bench-quiet harness), decide t1 concat cost / disjoint-slice
fill, cold on real disk. Startup/short-run UX only; does not
move decode/prefill tok/s.

Reproduce: `bash build.sh && python3 bench.py`
(`ROUNDS=`, `SKIP_GATES=1` env knobs).
