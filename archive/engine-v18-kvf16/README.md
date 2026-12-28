# engine-v18-kvf16 — v17 + f16 KV cache storage (s149, 2026-12-27)

Machine/threads: **VM, single thread `taskset -c 3` [VM t1]**,
unproved Rattle build (`--unproved -O3`; this build checks no
proof, no theorem covers it), real
`~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`
(H=1024 L=28 NQ=16 NKV=8 D=128). Derived from
`../engine-v17/engine.rt` (sha256 `5a2c35ff…3307`) by
anchor-asserted `transform.py` (engine.rt 6,498 lines, sha256
`c2e465c7…9e30`; binary 759,984 B vs v17 747,392 B).
**Numerics change by design — NOT bit-identical to v17.**
Nothing published; v17 untouched.

## What changed vs v17

- `kcache`/`vcache`: `Vec<f32>` -> `Vec<u16>`, same
  `[L][NKV][cap][D]` layout. **KV bytes/token 229,376 ->
  114,688** (L*NKV*D*2 caches*4B -> *2B; banner prints
  `kv=f16 kv_bytes_token=114688`). At cap 2064 that is
  473 MB -> 237 MB allocated.
- Writers (prefill chunk + decode) quantize f32 -> f16
  round-to-nearest-even (`f32_to_f16` incl. subnormals, from
  perf-logits; prefill SIMD f32 copy becomes a scalar
  quantize loop). Overflow -> inf only for |x| >= 65520.
- Attention readers dequantize in place: scalar paths
  (`--attn w` dots, `--attn exact`) via existing exact
  `f16_to_f32`; SIMD paths (decode/prefill pair + per-head
  fallbacks, 64 load sites) via `kv16_load`: u16x16 -> u32x16
  shift/mask, bitcast, one multiply by 2^112. Exact for every
  finite f16 incl. subnormals (verified exhaustively in
  Python over all 65,536 patterns; barring FTZ flushing the
  subnormal intermediate for |x| < 6.1e-5 — nothing here sets
  FTZ). inf/NaN f16 are **not** preserved by `kv16_load`
  (they dequantize to large finite); K is RMSNorm+RoPE output
  and V a matvec output, so stored values are finite/bounded
  in practice — flagged, not asserted.
- No layout/order/FMA change otherwise; softmax, dot order,
  GQA pair sharing identical to v17. The only error source is
  K/V rounding to f16 (~2^-11 relative per element).

## Gates

- **Simplify: 1 note.** `build.log` has one
  `attn_head_prefill_simd is simplified only in part` note
  (group!=2 prefill fallback, not exercised by this model's
  group=2; v17 had zero). Unproved build regardless; flagged
  for whoever promotes this.
- **QA Paris: PASS.** `--prompt "What is the capital of
  France?" --gen 32 --debug`: both v17/v18 text
  "The capital of France is **Paris**.", gen ids identical
  10/10, top1 10/10, |dlogit| median 0.277 max 1.022
  (`run_q1_*.txt`, `agree.py`).
- **pp128 gen128 agreement (`bench_agree.txt`, --debug):**
  v17 gen_sha `6f9867799d6f` (known value), v18
  `4a9dee8c4031` — trajectories diverge at gen idx 17
  (expected: greedy amplifies small logit deltas). Pre-
  divergence top1 17/18, |dlogit| median 0.266 max 0.561.
  v18 text sane/coherent (JS vs TS answer, same opening,
  different wording after idx 17). **Quality risk:** logit
  deltas ~0.27 median are larger than naive f16 intuition
  (28-layer compounding); no perplexity/QA-suite measurement
  here — do not ship on this evidence alone. (llama.cpp
  defaults to f16 KV, which is reassuring but not a proof
  for this engine/model.)

## Timings [VM t1] paired interleaved vs v17, order rotates

**Heavy sibling contention throughout** (loadavg 5-8.7 on
4 vCPU; absolutes ~10x below quiet-VM values, e.g. decode
3.5-5.7 tok/s here vs ~28-30 quiet). **Paired same-round
ratio is the only claim, and even that is noisy** (ratios
spread +-10%); rerun quiet before trusting magnitudes.

ctx128 (pp128 gen64, 5 rounds, `bench_ctx128.txt`):

| contender | dec tok/s median [range] [VM t1] | paired dec | paired pp | rss max KiB |
|---|---|---:|---:|---:|
| v17 | 4.26 [3.69-5.74] | 1.000 | 1.000 | 499,536 |
| v18 | 3.86 [3.47-5.43] | **0.946** [0.880-1.016] | 0.929 [0.847-1.180] | 481,716 |

At ctx~160 KV read is ~9 MB/token vs ~390 MB weights, so
~neutral expected; 0.946 median is within contention noise
(spread includes 1.016) — no ctx128 win claimed, possible
small dequant/quantize cost. RSS -17.8 MB at cap 192
(KV saving there 22 MB; allocator/RSS granularity).

ctx2048 (pp2048 gen16, 3 rounds, `bench_ctx2048.txt`):
| contender | dec tok/s median [range] [VM t1] | paired dec | paired pp | rss max KiB |
|---|---|---:|---:|---:|
| v17 | 3.74 [3.62-4.73] | 1.000 | 1.000 | 927,196 |
| v18 | 3.88 [2.94-11.98] | **1.072** [0.786-2.533] | 1.674 [1.068-2.183] | 697,832 |

gen_sha identical both contenders all rounds (`617d918ce155`,
gen16). RSS -229 MB = KV saving at cap 2064 (237 MB) within
allocator granularity. Prefill paired >1 in all 3 rounds
(long-ctx prefill attention is KV-traffic-dominated, halved
bytes help despite dequant) but magnitude is
**contention-untrusted**: loadavg swung 3.1-8.5 between
rounds, round1 decode 11.98 tok/s [VM t1] is a load-drop
artifact, and the 15-step decode sample is spike-dominated.
Direction (pp win at ctx2048, decode not slower) is the
claim; numbers need a quiet rerun.

## Verdict

Ship-candidate pending quiet rerun + quality gate: long-ctx
prefill direction positive in all paired rounds, decode
paired median 1.072 [VM t1] (untrusted magnitude), short-ctx
~neutral. Memory halving is exact and unconditional
(114,688 B/token); speed at short ctx is neutral-to-slightly-
negative under contention noise. Numerics/quality risk above
stands: needs a perplexity or QA-suite gate + quiet rerun
before promotion to mainline engine.

## Reproduce

```bash
cd engine-v18-kvf16
bash build.sh   # transform.py + unproved -O3 -> build.log
# baseline v17 binary (bench.py V17_BIN, default /tmp/engine_v17_s149):
#   build ../engine-v17/engine.rt with the same rattle flags,
#   --crate-name engine_v17 --output /tmp/engine_v17_s149
taskset -c 3 ./engine_v18 ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf \
  --prompt "What is the capital of France?" --gen 32 --debug
PP=128 GEN=128 ROUNDS=1 DEBUG=1 LOGTAG=_agree python3 bench.py
python3 agree.py run_pp128gen128_agree_v17_1.txt \
                 run_pp128gen128_agree_v18_1.txt
PP=128 GEN=64 ROUNDS=5 python3 bench.py
PP=2048 GEN=16 ROUNDS=3 python3 bench.py
```

Files: `transform.py`, `build.sh`/`build.log`, `engine.rt`,
`engine_v18` (ELF, only here), `bench.py`, `agree.py`,
`bench_*.txt`, raw `run_*.txt` logs.
