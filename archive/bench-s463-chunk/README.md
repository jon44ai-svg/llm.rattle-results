# bench-s463-chunk — prefill chunk 32/64/128/256 sweep (s463)

Shipped engine `engine-v19-kvauto` (default `--kv f32`), Qwen3-0.6B
Q4_K_M, `--prefill orig-drop` (shipped headline mode, auto chunk 64),
pp128 (`engine-v19-kvauto/ids_pp128.txt`) + gen32, [VM t1]
`taskset -c 3`, 5 rounds, 5 arms rotation-interleaved same session.

Arms:
- `ship32` / `ship64` / `ship128`: shipped source built unmodified,
  `--chunk 32|64|128`.
- `var128` / `var256`: parser-only variant (`transform.py`,
  anchor-asserted: shipped parser rejects `--chunk 256` with
  `(32|64|128)`), `--chunk 128|256`. var128 is the binary-difference
  control for var256; no kernel/buffer/stride code changes.

Key structural fact: chunk is a *max*. At pp128, chunk128 and
chunk256 both run one chunk `n=128 t_count=128`, and all buffer
strides index by `t_count`, not `chunk_t` — so 256 differs from 128
only in larger zeroed buffer allocations (outside the prefill
timer) and page footprint. A real 256-vs-128 kernel question needs
pp>128 (owed follow-up, not this row's pp128 spec).

## Hypotheses

Written before any s463 build/run (Jon rule 12):

- H1 identity [VM t1]: single gen_sha across all 25 runs (pp128
  gen32; value not pre-pinned, equality is the gate), and chunk
  lines 4×`n=32` / 2×`n=64` / 1×`n=128` / 1×`n=128` / 1×`n=128`
  for ship32/64/128/var128/var256. Why: chunking changes only
  matmat batching; arithmetic/order per token unchanged (v8
  bit-identical at every chunk).
- H2 level [VM t1]: ship64 pp128 median 58–74 tok/s. Why:
  bench-fair6 shipped orig-drop chunk64 pp128 65.75 tok/s [VM t1]
  (gen128; prefill identical), VM steal moves absolutes.
- H3 ordering [VM t1]: ship64 best or tied within 1%; paired pp
  vs ship64: ship32 0.93–0.99, ship128 0.92–0.99. Why: engine-v8
  orig-drop paired vs chunk32: 64 = 1.035, 128 = 0.991 (unpack
  amortization eaten by ActsT/out stride cache cost at T=128);
  kernels unchanged in class since.
- H4 variant control [VM t1]: var128/ship128 paired pp 0.98–1.02.
  Why: parser-only diff, same kernels/code path at chunk128.
- H5 256 degeneracy [VM t1]: var256/var128 paired pp 0.98–1.02,
  but var256 peak RSS exceeds var128 by 3–20 MB. Why: identical
  timed work/layout at pp128 (see above); buffers sized chunk_t
  roughly double (gate/act/out/qkv scratch).
- H6 decode [VM t1]: every arm's paired decode (gen32) vs ship64
  within 0.97–1.03. Why: decode code untouched by chunk; gen32 is
  short so contention noise is the risk to this band.
- H7 load [VM t1]: if loadavg 1m ≥ 2.0 during rounds, absolutes
  are steal-affected and only paired ratios are quoted (wave14
  agents run in parallel on this VM).

## Hypotheses checked

Run 03:16–03:25 IST 2026-12-28 [VM t1], 25/25 rc=0. Wave14 agents
saturated the 4-vCPU VM mid-run: loadavg 1m 0.94 at start, 3.68–8.11
across rounds. Absolutes are ~4x steal-depressed (ship64 pp median
16.73 vs fair6 65.75 tok/s [VM t1]); paired medians are the only
quotable speed numbers, and even they carry ±8% per-round spread —
speed ordering below is **inconclusive**, identity/degeneracy are not.
Medians [VM t1] pp/tg tok/s: ship32 15.78/7.62, ship64 16.73/7.78,
ship128 16.23/7.66, var128 16.02/7.42, var256 16.04/7.78.
Paired pp medians: ship32/ship64 0.9384, ship128/ship64 0.9525,
var128/ship128 0.9784, var256/var128 0.9842, var256/ship64 0.9576.

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 | single gen_sha, chunk shapes as listed | gen_sha `ff4a1374eb22` all 25, gen_n=32, chunks exactly 4×32/2×64/1×128/1×128/1×128 | held | chunk 32–256 bit-identical ids at pp128 gen32; shipped binary rejects 256 rc=1 (`run_ship_chunk256_reject.txt`) |
| H2 | ship64 pp 58–74 | 16.73 median | failed | contention, see H7; absolutes not quotable |
| H3 | 64 best/tied; 32: 0.93–0.99, 128: 0.92–0.99 paired vs 64 | 0.9384 / 0.9525 paired medians, per-round spread 0.48–1.08 / 0.73–1.07 | inconclusive | medians inside band + 64 nominally best, but spread swamps the ~4% effect; no default change on this evidence |
| H4 | var128/ship128 0.98–1.02 | 0.9784 paired median (rounds 0.90–1.05) | inconclusive | just below band, within contention spread; parser-only diff has no plausible 2% mechanism |
| H5 | var256/var128 pp 0.98–1.02; RSS +3–20 MB | pp 0.9842; peak RSS median identical 877,424 KiB both | pp held, RSS failed | degeneracy confirmed (same n=t=128 timed work); peak HWM is set by load arena+repack, chunk buffers reuse pages after orig-drop, so 256 costs no peak RSS at pp128 |
| H6 | decode paired vs ship64 0.97–1.03 all arms | ship32 0.9794, ship128 1.0076, var128 0.9537, var256 0.9811 | failed (var128) | gen32 decode under saturation is noise-dominated; no decode code differs |
| H7 | load ≥2.0 ⇒ paired only | loadavg 1m 3.68–8.11 in rounds | held | quote paired medians only, absolutes steal-affected |

Post-hoc sensitivity (not a gate): rounds 2–5 only (round 1 was the
load ramp) paired pp medians ship32/ship64 0.9815, ship128/ship64
0.9950, var128/ship128 1.0105, var256/var128 0.9971 — all closer to
1.0, reinforcing "no measurable chunk effect at pp128 under this
contention" rather than a 64-wins claim.

Verdict: keep shipped orig-drop auto chunk64 (no evidence to move);
chunk256 at pp128 is degenerate with 128 and free in peak RSS, but
that says nothing about pp>128. Owed quiet follow-up: pp512 gen32
chunk 64/128/256 (var) interleaved [VM t1] at loadavg <1.5, where
256 actually batches 256 tokens. Evidence: `results.json`,
`summary.txt`, `run_*.txt`, `build.log` (one known simplify note per
binary) in this dir; variant diff is 2 added parser lines + error
string vs shipped `engine.rt`.
