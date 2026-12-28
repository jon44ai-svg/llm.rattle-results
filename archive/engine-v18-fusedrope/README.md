# engine-v18-fusedrope — v17 + fused RoPE+QK-norm+KV append (s146, 2026-12-27)

Machine/threads: **VM, single thread `taskset -c 3` [VM t1]**,
unproved Rattle build (`--unproved -O3`, zero `simplify` notes
in `build.log`; this build checks no proof), real
`~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`. Derived from
`../engine-v17/engine.rt` (6,451 lines, sha256 `5a2c35ff…3307`)
by anchor-asserted `transform.py` (6,518 lines, sha256
`5cb9d3c2…aaa8`; binary 735,288 B vs v17-ref 747,392 B built
same recipe). Build: `bash build.sh` (also builds
`engine_v17_ref` for paired bench; binaries not committed).

## What changed vs v17

One new fn `qk_norm_rope_kv`, called from both the prefill
chunk loop and the decode loop, replacing per layer/token:
`head_norm_fast(q)`, `head_norm_fast(k)`,
`rope_table_inplace(q)`, `rope_table_inplace(k)`, and the KV
append copy (SIMD in prefill, scalar in decode).

d==128 path: per head, scalar ss in the same order and same
`inv` as `head_norm_fast`; then one SIMD pass computing
`an = a*w_a*inv`, `bn = b*w_b*inv` (same mul association as
scalar `v*w[i]*inv`, per-lane f32) and storing the RoPE pair
`an*cv-bn*sv` / `bn*cv+an*sv`. Q stores in place. K RoPE
output stores **directly into kcache** (the k buffer is never
read after append in either path — attention reads kcache),
and v is SIMD-copied to vcache in the same chunk loop.
d!=128 falls back to the exact v17 sequence. No FMA
(`mul_add` asserted absent), no layout/allocation change.

Passes removed: q norm write + RoPE re-read; k norm write,
RoPE re-read, RoPE write, KV-append re-read; decode scalar KV
copy loop. Arithmetic and compulsory KV writes remain.

## Ceiling (profile2 [VM t1])

qk_norm_rope_kv = 1.62% of prefill; head_norm+rope 0.33% +
kv_write 0.68% = 1.01% of decode. Fusion removes only the
extra L1 passes over q/k (12 KB/token/layer) and loop
overhead, so the expected gain is a fraction of those
ceilings — sub-1%, likely ~0.3–0.6%.

## Gates — all PASS

- **Simplify: PASS** (zero notes, `build.log`).
- **Paris QA both modes: PASS** — "The capital of France is
  **Paris**.", gen_sha `1b5d1aac0789`, identical to v17-ref
  (`check_engine_v18_fusedrope_paris*.txt` vs
  `check_engine_v17_ref_paris*.txt`).
- **pp128 gen128 SIMD gen_sha `6f9867799d6f`: PASS** both
  modes (`check_v18_pp128_simd_rep.txt`,
  `check_v18_pp128_simd_orig.txt`).
- **pp128 gen128 `--attn w --debug`: PASS** both modes,
  checksum `-1477719662488382.5000000000`, gen_sha
  `dec864eb86fb` — identical to v17-ref and v17 README.
- Bench gen_sha single-valued `ff4a1374eb22` (gen32) across
  all contenders/rounds.

## Timings [VM t1] paired interleaved vs v17-ref

**Heavy parallel contention throughout** (loadavg ~5–8 on
4 vCPU; absolutes ~5–6× below quiet-VM rates and meaningless
alone). Paired same-round ratios/medians are the only claim,
and even those are noisy at this load for a sub-1% effect.
pp128 gen32, both modes, order rotates (`bench.txt`, per-run
`run_pp128gen32_*.txt`). Stopped after 2 complete rounds:
round-2 paired ratios are steal noise, and more rounds at
this load cannot resolve a sub-1% effect.

| contender | pp tok/s r1/r2 [VM t1] | paired pp | dec tok/s r1/r2 [VM t1] | paired dec |
|---|---|---:|---|---:|
| v17rep | 10.94 / 7.49 | 1.000 | 5.59 / 4.20 | 1.000 |
| v18rep | 11.97 / 10.62 | 1.094 / 1.418 | 5.58 / 5.05 | 0.998 / 1.202 |
| v17orig | 11.51 / 10.35 | 1.000 | 5.53 / 5.47 | 1.000 |
| v18orig | 11.76 / 5.51 | 1.022 / 0.532 | 5.48 / 3.36 | 0.991 / 0.614 |

Round 1 (least contended) is consistent with the predicted
small gain on prefill (paired pp 1.094 rep / 1.022 orig) and
~neutral decode (0.998 / 0.991), but n=1 clean round proves
nothing. **Speed claim: unproven.** Re-bench on a quiet VM:
`GEN=128 ROUNDS=7 MODES=both python3 bench.py`.

## Verdict

Keep as candidate: bit-identical on every gate, strictly
fewer passes over q/k, decode KV copy SIMD-ized, binary
12 KB smaller, no numerics/layout change. Expected gain is
bounded by profile2 ceilings (≤1.62% prefill, ≤1.01% decode,
realistically a fraction of that). Do not quote a speedup
until a quiet paired bench resolves it.
