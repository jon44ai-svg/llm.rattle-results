# engine-v19-kvauto-ropehoist-s574 — rope freq hoist candidate (s574, 2026-12-28)

Candidate only; shipped `engine-v19-kvauto` untouched, no
promotion (Jon's call). Disjoint dir on `quill/s574`.
No downloads, no VNNI, no Qwen 3.5/3.8/4. Implements the
s475 verdict "Do (exact, trivial): freqhoist build" as an
engine candidate so it can be gated/paired in-engine;
s475 itself was a foreign-C probe (`perf-rope-table-s475/`).

## Change (anchor-asserted `transform.py` on shipped engine.rt)

Shipped table build (`engine-v19-kvauto/engine.rt:7459`)
recomputes `freq = theta.powf(-2i/d)` inside the
`(pos, i)` double loop: `cap*half` powf calls (cap256:
16,384; cap4096: 262,144) for `half` distinct values.
Candidate precomputes `rope_freq[half]` once with the
identical powf expression/inputs, then
`ang = (rp as f32) * rope_freq[ri]`, same `ang.cos()` /
`ang.sin()` calls, same table layout/values by
construction. Banner intentionally unchanged
(`v19-kvauto ...`) so parsers and gen_sha gates compare
directly. No consumer, KV, kernel, or numerics change.
Onfly row cache (s475 "do next") is NOT in this row.

## Hypotheses

Written before any s574 build/bench run [VM t1],
`taskset -c 3`, wave contention expected (loadavg ~10 at
write time): exactness gates are contention-proof,
wall ratios paired interleaved only, absolutes
steal-affected.

- H1 (exactness): real Qwen3-0.6B pp128/gen128
  gen_sha == shipped pins: `--kv f32` (default)
  `6f9867799d6f`, `--kv f16` `4a9dee8c4031`; Paris
  prompt answer contains "Paris". Why: identical powf
  inputs => identical freq bits, identical `pos*freq`
  f32 mul, identical cos/sin calls (s475 memcmp-proved
  in C/libm; this gate proves the Rattle lowering too).
  Any sha mismatch fails the candidate outright.
- H2 (build): unproved -O3 build succeeds with exactly
  the one known simplify note
  (`attn_head_prefill_simd_f16`, as shipped/decode2);
  binary size within 1% of shipped-ref built same
  recipe. Why: one small loop hoisted, no new fns.
- H3 (paired wall, long cap, tiny model) [VM t1]:
  tiny probe GGUF `--ids 97 --gen 4095` (cap4096,
  table 2 MiB) candidate/shipped median paired wall
  ratio 0.96-0.995. Why: s475 paired table-build
  saving at cap4096 was ~33 ms contended (53-62 ->
  20-26 ms) against ~1.2 s quiet tiny total wall
  (s314 gates); decode of the tiny model is unchanged,
  so only the build slice moves. If A/A-style spread
  (round ratios) swamps it, verdict is inconclusive
  in-engine and s475's isolated ratio stands alone.
- H4 (paired wall, real cap256) [VM t1]: pp128/gen32
  candidate/shipped median paired ratio 0.99-1.01,
  i.e. no measurable decode/prefill change. Why:
  cap256 build saving is ~1.2-1.7 ms (s475) against a
  multi-second run; per-token path is byte-identical
  code. This row claims startup/long-cap only, never
  decode speed.

Method: `build.sh` (candidate to /tmp/s574; shipped-ref
built read-only from `../engine-v19-kvauto/engine.rt`
to /tmp/s574-ref by `bench.py` recipe, no shipped file
written), `check.py` exact gates, `bench.py`
interleaved ABBA paired rounds (tiny cap4096 x5 pairs,
real pp128/gen32 x3 pairs), load recorded.

## Results [VM t1, taskset -c 3]

Build: candidate 870,856 B, shipped-ref 870,736 B
(+120 B, +0.014%), both exactly one simplify note
(`attn_head_prefill_simd_f16`); transform base
`544fb7dfb174` -> out `b855e93f906b` (`build.log`).

Exact gates (`check.py` -> `gates.txt`, loadavg
14.5 -> 4.3): ALL PASS. pp128/gen128 `--kv f32`
gen_sha `6f9867799d6f`, `--kv f16` `4a9dee8c4031`,
Paris contains "Paris".

Paired wall (`bench.py` -> `bench.txt`): wave load
ramped 2.6 -> 16.2 (1m) during the tiny pairs and
stayed 8-16 through the real pairs; absolutes are
steal-inflated ~10-30x vs quiet (tiny cap4096
11-20 s vs 1.2 s quiet s314; real pp128/gen32
74-142 s). Tiny median paired ratio cand/ref
1.1713 (ratios 0.99-1.41); real median 0.8742
(0.66-0.94). The two workloads disagree in sign by
far more than the predicted ms-scale effect: this
is contention noise, not a measurement of the hoist.

## Hypotheses checked

- H1 held: both gen_sha pins exact, Paris pass.
  The Rattle lowering preserves the s475 C/libm
  bit-identity prediction in-engine.
- H2 held: one known simplify note, +120 B.
- H3 inconclusive: predicted 0.96-0.995, measured
  median 1.1713 [VM t1] but load ramped 2.6->16.2
  across the pairs and pair ratios span 0.99-1.41,
  swamping the ~33 ms (s475, cap4096) build slice
  inside 11-20 s contended walls. No in-engine
  startup number is claimed; s475's isolated paired
  2.31-2.78x table-build ratio remains the evidence.
- H4 inconclusive as a measurement, held as a bound:
  predicted 0.99-1.01, measured median 0.8742
  [VM t1] under loadavg 8-16 — a 12.6% "gain" from
  a 1.2-1.7 ms startup slice is impossible, which
  itself proves the bench was noise-dominated.
  Per-token code is unchanged, so no decode/prefill
  claim either way; quiet re-bench only if bundled
  into a promotion candidate bench anyway.

## Verdict

Candidate is exact and ready to bundle: hoist is
bit-identical in-engine (H1), build-clean (H2),
startup saving priced by s475 (table build
2.3-2.8x faster paired; ~1.2-1.7 ms at cap256,
~33 ms at cap4096, ~320-370 ms at cap40960,
contended absolutes). Not worth a standalone
promotion or quiet bench on its own; fold into the
next engine candidate (e.g. with onfly row cache,
s475) and let that candidate's quiet paired bench
carry it. No promotion made (Jon's call); shipped
engine untouched.
