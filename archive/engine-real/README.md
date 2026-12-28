# engine-real — Qwen3-0.6B answers in Rattle (2026-12-26)

Real-engine integration: `engine-synth/engine.rt` copied and extended
with Q6_K dispatch so the real `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`
(396,705,472 B, sha256 `ac2d9771…d524a`) runs end-to-end, greedy,
unproved local build. No Colab, nothing published, nothing outside
this dir edited.

## Result (Q1, capital of France, ChatML empty-think special-think ids)

Prompt: 40 ids from `../tokenizer-real/ids_q1.txt`
(system "You are Qwen…" + user question + `<|im_start|>assistant\n
<think>\n\n</think>\n\n` as `[151667,271,151668,271]`).

Generated ids: `[785, 6722, 315, 9625, 374, 3070, 59604, 334, 13, 151645]`

Decoded (`decode.py`, tokenizer-real `vocab.txt` + byte-unicode map):

> **The capital of France is \*\*Paris\*\*.**`<|im_end|>`

Stopped at eos 151645 (from `tokenizer.ggml.eos_token_id` metadata).
Top-1 logit margins were large every step (first step 785:29.19 vs
runner-up 22.39; eos step 29.28 vs 22.23) — no near-tie ambiguity.
Full log: `run_q1.txt`, decode: `decode_q1.txt`.

Second sanity prompt (POTUS, 46 ids, gen 32, `run_q2.txt`): coherent
"The President of the United States is **George W. Bush**. He served
as the 43rd President of the United States from 200…" (stale 0.6B
knowledge, not an engine fault; no eos within 32 tokens).

## Timings (VM, single thread, scalar dequant)

| run | prefill | decode | total (engine / wall) |
|---|---|---|---|
| Q1 | 40 tok, 21.17 s, **1.89 tok/s** | 9 steps, 6.47 s, **1.39 tok/s** | 27.64 s / 30.25 s |
| Q2 | 46 tok, 24.11 s, **1.91 tok/s** | 31 steps, 23.01 s, **1.35 tok/s** | 47.13 s / 50.23 s |

Per-step: prefill positions without logits ~508–566 ms; any position
computing logits (last prefill + every decode) ~713–733 ms. Decode
≈0.72 s/token matches dequant-real's 0.71 s/token matvec estimate.
Wall−engine ≈2.6–3.1 s = header parse/validate + 391 MB arena pread.
Prefill here is prefill-as-decode (no matmat); logits are computed
only at the last prompt position (skipping them at the other 39
positions saves ~0.20 s × 39 ≈ 7.9 s vs the synth engine's behavior).

## What changed vs engine-synth (diff is only in this dir's copy)

- `Weight` carries `type_id`; `resolve` captures it per tensor.
- Validation: norms must be F32; matvec weights Q4_K **or** Q6_K
  (real file: Q4_K×168, Q6_K×29 — token_embd + 14× attn_v + 14×
  ffn_down — F32×113; tied, no `output.weight`, bos=none, eos=151645,
  add_bos=false; config read from metadata: H1024 L28 NQ16 NKV8 D128
  I3072 V151936, rope θ=1e6, eps=1e-6 — no hard-coded dims).
- `matvec` dispatches on `type_id`: row-aligned Q4_K/Q6_K row-dot
  kernels copied from `dequant-real` (bit-identical vs Python f32seq
  on real tensors) when cols % 256 == 0 (real: 1024/2048/3072);
  flat-index fallback (synth shapes) via existing `BlockCache` (Q4_K)
  and new `q6k_at` (Q6_K).
- `embed_row` dispatches on type (real token_embd is Q6_K) via
  `q6k_at`; tied logits go through `matvec` on the same tensor.
- Logits only at last-prompt/decode positions; per-step
  `step pos= tok= phase= ms= next=` lines, `top5` per generated
  token, final `timing prefill_tok_s=… decode_tok_s=…` summary.
  The synth engine's per-step full-logits dump (151,936 lines/step
  at real vocab) is removed; checksum kept.
- Missing eos metadata is now a named error (stop depends on it).

## Verification

- Build: `bash build.sh` (unproved, -O3, ~2.7 s; mapped crate).
- Synthetic regression: `synthetic.gguf` prompt `2,10,20,30` gen 20
  reproduces engine-synth's exact greedy sequence
  `105 105 105 33 33 97 97 97 97 97 20 20 20 28 28 28 45 28 28 28`.
- Real Q1/Q2 above. No numpy oracle forward was needed: coherent
  text + multi-logit top-1 margins + bit-exact dequant kernels +
  exact synthetic forward leave no plausible silent-corruption mode
  that produces this output. (numpy 1.26.4 is available if a
  first-step-logits cross-check is wanted later.)

## Bugs found / fixed

None in the inherited pieces — first real run was coherent. The only
changes needed were the planned gaps (Q6_K dispatch, embedding
dispatch, logits-dump removal, timing). Note the engine still stops
only on metadata eos (151645), not also on `<|endoftext|>` 151643,
and argmax is over the full 151,936 rows incl. 267 unused PAD rows
(none won; top-5 were all normal/eos ids).

## Files

- `engine.rt` (1,271 lines), `build.sh`, `engine_real` (binary)
- `decode.py` — ids → text via tokenizer-real vocab
- `run_q1.txt` / `decode_q1.txt`, `run_q2.txt`

Run: `bash build.sh && ./engine_real ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf "$(tr ' ' ',' < ../tokenizer-real/ids_q1.txt)" 32`
