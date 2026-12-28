# perf-logits — token_embd Q6_K → Q4_K r64-nib requant eval (2026-12-27)

Machine/threads: **VM (AMD EPYC 9D64, 4 vCPU), single thread
[VM t1]** (`taskset -c 1` for `run.py`, cpu2 for smoke + 2 bench
repeats; quietest cpu by /proc/stat delta at each start),
unproved Rattle build, real `Qwen3-0.6B-Q4_K_M.gguf`
(vocab 151936 × H 1024, tied, token_embd Q6_K). Baseline decode
logits = profile2 mv_logits 22.66% / 7.553 ms normed (raw
8.04 orig-drop / 8.97 repack), kernel r32-i8-2acci in both
modes. No Colab, nothing published, nothing edited outside
this dir.

Run: `bash build.sh && CPU=1 python3 run.py > summary.txt &&
python3 check.py` (CHECK PASS; `results.json`, `run_*.txt`).

## Method

`transform.py` copies `../engine-v12/engine.rt` and adds only
`--logits-eval [--logits-quant qkx2|qkx1|minmax]`
(`logits_body.rt`): at load, stream-requantize token_embd
64 rows at a time (dequant Q6_K → quantize Q4_K → convert
r64-nib 152 B/block; no whole-tensor copy resident), capture
the final-norm hidden state at every logits site during normal
Q6 generation (embedding + trajectory stay Q6/v12 — gen ids
bit-identical, `arg6_eq_gen = caps` every run), then offline:
Q4 r64-nib-x16-u4 vs Q6 r32-i8-2acci logits on the same Q8_K
acts, plus interleaved paired matvec bench (12 rounds × 32
states, AB/BA order). Quantizers: **qkx2** = ggml
`quantize_row_q4_K_ref` transcribed (`make_qkx2_quants`,
weights av_x+|x|, 21-step search); **qkx1** = ggml's
commented-out alternative (`make_qkx1_quants`, ntry=9);
**minmax** = plain subblock min/max. Source values are the
dequantized Q6 weights, so this is Q6→Q4 requant error, not
bf16→Q4 (a requantized-from-source Q4_K_M output tensor may
differ). Prompts: engine-v12's Q1 Paris gen32 (10 states,
EOS) + pp128 gen128 (128 states) = **138 primary**; 4
supplementary factual prompts gen24 = 59 states. Agreement is
on the Q6 greedy trajectory (offline; first pp128 divergence
at cap 24, after which a real Q4 engine would be on its own
trajectory).

## Timing: ~1.08–1.13× quiet, more under bandwidth contention

Sibling load rose through the session (loadavg 0.68→2.02) and
it hits the two kernels asymmetrically: Q6 r32 streams
276 B/block at ~22 GB/s repacked (bandwidth-bound), Q4 r64-nib
152 B/block at ~13 GB/s (compute-bound), so contended rounds
inflate the paired ratio. Per-run ratio medians (5 primary
runs) 1.08–1.41, median-of-medians 1.29 — **do not headline
that**; it is a contention artifact, though it is also the
ratio a decode step actually sees while siblings stream.

Quiet evidence (q6_ms ≈ profile2's 7.553 normed):
smoke Q1 (loadavg 0.65) q6 7.61 / q4 6.92 ms median, ratio
**1.11**; pp128_qkx2_1's quiet rounds q6 7.34–7.55, q4
6.79–7.04, ratio **1.07–1.08**; best rounds overall q6 7.337
vs q4 6.491 (different runs), ratio 1.13. Contended medians:
q6 9.37 / q4 7.13 ms. Two extra pp128 bench repeats on cpu2
(`run_pp128_qkx1_2/3.txt`, loadavg ~1.9) stayed contended
(ratio medians 1.20/1.30) and only confirm the asymmetry.

Decode projection at quiet ratio 1.10: logits 7.553→6.87 ms,
saving 0.69 ms of the 33.33 ms normed step ⇒ **decode
+~2% tok/s** (1.08 ⇒ +1.7%). The 45% traffic cut
(276→152 B/block) does not translate: r64-nib is compute-bound
well below stream bandwidth, same lesson as perf-decode-q6
lohi. Memory: repacked logits 167.7→92.4 MB (**−75.4 MB**,
−16% of the 457.7 MB repacked store) *only if embedding also
moves to Q4*; keeping Q6 embedding + Q4 logits is +92.4 MB.

## Agreement (qkx2): argmax 124/138 primary, 57/59 supp

| set | caps | argmax | top5 overlap | rank of Q6 top1 | KL(p6‖p4) mean | NLL diff mean | logit RMS diff |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 10 | 10/10 | 4.70 | 1.00 (max 1) | 0.00168 | +0.0084 | 0.291 |
| pp128 | 128 | 114/128 | 4.69 | 1.11 (max 2) | 0.01541 | +0.0235 | 0.291 |
| **primary** | **138** | **124 (89.9%)** | **4.69** | **1.10 (max 2)** | **0.01441** | **+0.0224** | **0.291** |
| supp 4 prompts | 59 | 57 (96.6%) | 4.69 | 1.03 (max 2) | 0.00431 | +0.0129 | 0.295 |

Perplexity-ish: NLL of the actually-generated (greedy Q6)
token rises +0.022 primary / +0.013 supp ⇒ greedy-trajectory
PPL ratio exp(Δ) ≈ **1.023 / 1.013** (biased-low absolute
NLL, 0.435/0.108 — this is not corpus perplexity). Median KL
is far below mean (pp128 0.0082, Q1 0.00004, supp prompts
0.00002–0.0014): damage concentrates in low-margin states.
pp128's continuation margins are tiny (mean top1−top2 2.78 vs
Q1 6.74, supp 3.9–6.7); all 14 pp128 disagreements had
margin6 ≤ 0.72 and the Q6 winner was Q4's #2 every time
(rank max 2 in 197/197 states, Q6 top1 always in Q4 top5).
So greedy text *will* diverge on long low-margin
continuations (first at pp128 cap 24) but into near-tie
alternatives, not garbage. Max |logit diff| 1.96 primary.

## Requantizer choice: qkx2's 16.7 s buys nothing here

| mode | load requant | weight rel RMS | pp128 argmax | KL mean | NLL diff |
|---|---:|---:|---:|---:|---:|
| qkx2 (ggml ref) | **16.7 s** | 0.0713 | 114/128 | 0.01541 | +0.0235 |
| qkx1 | 3.8 s | 0.0750 | 119/128 | 0.01430 | +0.0057 |
| minmax | 2.2 s | 0.0783 | 118/128 | 0.01661 | −0.0030 |

(Read 0.19 s + convert 0.21–0.28 s included; quantize is the
rest. Engine total load is otherwise ~2.2 s.) qkx2 has the
best weight RMS but not the best logit metrics on this set —
128 low-margin states can't rank quantizers generally, but
they do show the 21-step search premium is not obviously
paying. Even minmax doubles load time in scalar Rattle;
at-load requant needs a faster quantizer (SIMD/threads), a
disk cache, or shipping the Q4 tensor in the GGUF
(offline requant) — the last also sidesteps Q6-source error.

## Correctness

`python3 check.py` → **CHECK PASS** (11 runs): gen ids =
engine-v12 (Q1 exact ids, pp128 gen_sha `6f9867799d6f`),
`arg6_eq_gen = caps` (capture alignment), r64-nib sampled
rows bit-exact vs scalar S/M recompute from the repacked
layout (max_abs_diff 0.0), bench ratio > 1 every primary run.
RSS HWM 547–592 MB (eval holds both Q6 rep + Q4 rep).

## Verdict

- **Speed/memory**: Q4 r64-nib logits is a real but small
  decode win (~+2% tok/s quiet, more under bandwidth
  contention) and a large memory win (−75 MB) *if* embedding
  also goes Q4. As a logits-only swap keeping Q6 embedding
  it costs +92 MB for +2% — not worth it.
- **Quality**: near-tie divergence on low-margin greedy
  continuations, KL/NLL damage small (+2.3% greedy PPL
  primary, +1.3% supp). Acceptable if the memory/speed is
  needed; not free.
- **Blockers before adoption**: (1) embedding-from-Q4 path
  (`embed_any` r64-nib row extract) + trajectory eval, since
  hidden states then shift too — unmeasured here by design;
  (2) requant cost — prefer offline/cached, else qkx1
  (3.8 s) pending broader-prompt quality check; (3) retest
  ratio on 3450U/NEON (r64-nib x16 extract is AVX2-motivated,
  NEON byte-shift caveat from perf-decode2; Q6/Q4 balance
  will differ).
- Prefill final logits would also switch to the r64-nib
  matvec, saving ~0.7 ms once per prompt — negligible.
