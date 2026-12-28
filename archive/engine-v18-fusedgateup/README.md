# engine-v18-fusedgateup — s144 fused gate+up decode matvec

Machine/threads for all numbers below: **VM, `taskset -c 3` [VM t1]**,
unproved Rattle build (pinned compiler `01736db1`), real
`Qwen3-0.6B-Q4_K_M.gguf` (H=1024 L=28 I=3072). Derived from
`../engine-v17/engine.rt` by anchor-asserted `transform.py`
(2 replacements); no numerics change.

## What v17 already shared (ceiling analysis)

Decode FFN (engine.rt ~6328): `rmsnorm_quant_fused` quantizes hn
**once** into `acts` (4 Q8K blocks), then `matvec_q_rep(wgate)` and
`matvec_q_rep(wup)` stream their repacked nib64 Q4 weights over the
same acts. So fusion cannot save quantization (already shared,
profile2 `norm_quant_ffn` = 0.27% of decode) nor weight bytes
(gate+up = 2 × 48 groups × 4 blocks × 9728 B ≈ 3.74 MB/layer
repacked, both must stream). The only redundant traffic is
re-reading acts: ~1.2 KiB/layer, **0.03% of the gate+up weight
stream**, L1-resident. Remaining upside is only ILP/prefetch from
interleaving two independent weight streams. profile2 (v11 shares,
same kernel family): mv_gate 12.23% + mv_up 12.49% of decode — a
hypothetical 4% kernel gain would be ~1% decode; the traffic
ceiling is far below that.

## Change

`matvec_nib64_q4_pair`: per (64-row group, block), `q4_sm_nib64` +
the identical f32 epilogue for gate, then up, sharing `acts[b]`;
outputs stored interleaved per group. Per-output arithmetic order
is byte-for-byte v17's, so bit-identical by construction.
`matvec_q_rep_pair` dispatches to the pair only when both gate/up
are repacked Q4 (`rep_kind==1`) of identical shape; otherwise the
exact two v17 calls (Q6/fallback models unchanged). Prefill
matmat gate/up untouched (s144 is the matvec; ActsT is already
shared there — a fused prefill pair is a separate experiment).

## Correctness

- Build: `bash build.sh` builds v18 + a v17 baseline from the same
  recipe/flags; **zero `simplify` notes** in `build.log`.
  Binaries: v17_base 747,392 B (= v17 README size), v18fg 764,016 B.
- Paris QA (`run_paris.txt`): "The capital of France is **Paris**."
- pp128 gen128: **gen_sha `6f9867799d6f`** in every bench run
  (both contenders, all rounds) = v17 trajectory, bit-identical.

## Bench [VM t1] — no demonstrated gain

`CPU=3 ROUNDS=5 MODES=rep python3 bench.py` (`bench.txt`):
pp128 gen128, repack `--chunk 128`, order rotating, paired
same-round ratios v18/v17. **Severe parallel contention** during
the run (loadavg 2.3–3.3 on the ~1.5-CPU-quota VM; decode
7.2–11.3 tok/s vs ~28 quiet, prefill 16.4–24.1 vs ~60 quiet):

| | median tok/s [range] | paired ratio median [ratios] |
|---|---|---|
| v17 pp (control) | 23.71 [16.49–24.14] | 1.000 |
| v18 pp (control) | 22.77 [16.40–24.01] | 0.957 [0.875–1.013] |
| v17 dec | 11.13 [7.17–11.33] | 1.000 |
| v18 dec | 9.51 [7.27–10.93] | 0.972 [0.642–1.146] |

Prefill is the unchanged-path control and still shows 0.957
paired — that is the noise floor of this window, and decode
0.972 sits inside it. **Verdict: fusion is correct and
bit-identical but shows no measurable win; consistent with the
0.03%-traffic ceiling.** Do not merge as a perf change on this
evidence. If revisited, re-bench on a quiet VM (paired, ≥7
rounds, both modes) — expected effect ≤1% decode either way;
two-stream prefetch could also plausibly lose on some hosts.
RSS unchanged (~513.9 MB both).

Files: `transform.py`, `build.sh`/`build.log`, `engine.rt`,
`bench.py`, `bench.txt`, `run_paris.txt`, `run_pp128gen128_*.txt`;
binaries `engine_v18fg`/`engine_v17_base` local only (gitignored).
