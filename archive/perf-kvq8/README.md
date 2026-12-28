# perf-kvq8 — KV cache Q8 quantization prototype (s150, 2026-12-27)

C microbench, decode attention only, Qwen3-0.6B shape (28L, nq16, nkv8,
d128, GQA pair-share), `taskset -c 3` **[VM t1]**, EPYC 9D25. Sibling
contention heavy throughout (loadavg ~6.6 at start, `results.txt`);
**paired same-round ratio vs f32 is the claim**, absolutes are not.
ctx1024 = full 28 layers; ctx4096 = 7 layers × 4 passes (identical
traffic, RAM cap; streaming >> L3 either way). Raw: `results.txt`,
rerun `./run.sh` (~1 min contended).

## Variants

| variant | storage | K dot | V |
|---|---|---|---|
| f32 | engine today | FMA | FMA |
| f16 | s149 lane baseline (own impl here; s149 not landed) | cvtph+FMA | cvtph+FMA |
| q8f | int8, scale per (layer,kvhead,token) row | float dequant+FMA | float dequant, scale folded into weight |
| q8i-vnni | q8f + K rowsum i16 | q quantized u8-offset, `vpdpbusd` | as q8f |
| q8m-maddubs | as q8i | AVX2 `maddubs`+`madd`, q range halved (±63) to avoid epi16 saturation | as q8f |
| q8g-headscale | int8, one scale per head over all ctx | float dequant | float dequant |

q8g is **not streamable** (a future token can exceed the scale) —
quality reference only. Per-row scale is the deployable form: quantize
on write, no recalibration. Qwen3 QK-norm bounds K row RMS, which is
exactly the conditioning per-row symmetric quant wants.

## Bytes/token (28L × 8kv × K+V × d128)

f32 229,376 (224 KiB, matches s163) · f16 114,688 · q8+scalef32
59,136 · q8+scalef16 58,240 · q8i (+rowsum) 59,584. So q8 ≈ **3.85×**
smaller than f32, 1.93× smaller than f16. KV at ctx32768: f32 7.02 GiB
(s163: infeasible on this VM) → f16 3.51 GiB → **q8 1.82 GiB** (fits).

## Speed [VM t1 contended, paired median ratio vs f32]

| variant | ctx1024 (15 rounds) | ctx4096 (9 rounds) | min-ratio ctx1k/4k |
|---|---:|---:|---:|
| f16 | 1.144 | 1.435 | 1.147 / 1.427 |
| q8f | 1.118 | 1.319 | 1.115 / 1.319 |
| q8i-vnni | **1.458** | **1.795** | 1.485 / 1.770 |
| q8m-maddubs | **1.487** | **1.751** | 1.536 / 1.751 |
| q8g-headscale | ~1.10 | 1.362 | — / 1.362 |

- Float-dequant q8 barely beats f16 despite half the bytes: the
  int8→f32 converts, not bandwidth, are the cost. **Integer K dot is
  the win** (+~30% over q8f). V stays float-dequant in all q8 variants
  and is now the residual cost.
- maddubs ≈ vpdpbusd here — good news for AVX2-only targets (3450U);
  price is q half-range (quality below).
- Quantize-on-write: q8 0.55 ms/token vs f16 0.063 ms/token
  [VM t1 contended, scalar q8 loop] — ~2% of a ~30 ms decode step
  worst case, vectorizable; not a blocker.
- Modeled end-to-end (s163 step model 31 + 0.0112·ctx ms [VM t1
  modeled]): q8i attention ratio → decode ~**1.09× at ctx1k, ~1.35×
  at ctx4k** [VM t1 modeled]. Short ctx: not worth it. Long ctx: yes.

## Quality vs f32 (synthetic; cos over heads, relL2, KL of softmax)

Three distributions: gauss q/k~N(0,1) v~N(0,.5); outlier-chan (4 K
channels ×8, V chan ×6, q chan ×2); heavy-tail+sink (1% tokens K,V ×6,
q aligned to random K rows). Full table in `results.txt`; ranges over
ctx1024/4096:

| variant | gauss relL2 / cos_min | outlier relL2 / cos_min | heavy relL2 / cos_min | KL_max worst |
|---|---|---|---|---|
| f16 | 3.0e-4 / 1.00000 | 1.0e-3 / 1.00000 | 4e-4 / 1.00000 | 5e-6 |
| q8f | 9.2e-3 / .99991 | 3.4–3.8e-2 / .992–.995 | 1.2–1.4e-2 / .998 | 3.2e-3 |
| q8i-vnni | 1.1e-2 / .99984 | 3.5–3.9e-2 / .993 | 1.6–1.9e-2 / .995–.996 | 3.4e-3 |
| q8m-maddubs | 1.6e-2 / .99956 | 3.9–4.4e-2 / .991–.993 | 2.4–2.9e-2 / .995–.997 | 6.6e-3 |
| q8g-headscale | 1.5–1.6e-2 / .99980 | 6.6–6.8e-2 / .987–.988 | 1.5–1.8e-2 / .997 | 1.1e-2 |

- f16 is ~30× lower error than any q8. If s149 lands, it is the
  safe default; q8 is a long-ctx/memory play, not a quality play.
- Per-row scale beats per-head scale clearly under outliers
  (relL2 3.4e-2 vs 6.6e-2) — and per-head isn't streamable anyway.
- Integer-q adds modest error over q8f (relL2 +0.2–0.5pp vnni,
  +0.7–1.5pp maddubs half-range). Score error stays ≤0.09 gauss /
  ≤0.77 heavy-tail worst-head; KL_max ≤6.6e-3 — softmax is robust;
  output error is mostly V quantization.
- Unmeasured follow-up: **K-q8i + V-f16 hybrid** (87,360 B/tok,
  2.63× vs f32) should keep most of the speed (integer K dot) with
  V error at f16 level. Measure before choosing pure q8.

Caveat: synthetic distributions, no real KV dump. Real K/V after
QK-norm+RoPE may be kinder (bounded rows) or nastier (true outlier
channels) than these. Quality numbers gate a prototype, not a ship.

## Recommendation / integration gate

Do **not** integrate into engine yet. Sequence: s149 f16 first
(near-exact, 1.14–1.44× attention [VM t1 contended], half bytes).
Then q8 behind a flag, only if long-ctx (≥4k) is a target, gated on
real-model evidence:

1. Real KV: dump K/V from engine-v17 on ≥2 prompts, replay this
   bench's metrics; require cos_min ≥0.99, KL_max ≤1e-2 at ctx4k.
2. End-to-end: greedy gen_sha unchanged or QA-bench equal at
   ctx128/1k/4k; any flip = investigate, not ship.
3. Speed: paired attention ≥1.3× vs f16-KV at ctx4k on a quiet
   machine [machine+threads labelled], decode end-to-end ≥1.1×.
4. Hybrid K-q8i/V-f16 measured alongside pure q8i; pick on
   quality-per-byte, not bytes alone.
5. Rattle asm: vpdpbusd/maddubs availability is the s121/s122 spike
   question; maddubs path needs no VNNI and measured equal here.
