# s111 — Qwen3.8 correctness vs llama.cpp + QA + bench (synthetic, no download)

Disjoint slice: this dir only. No kanban/STATUS/shipped-engine edits,
no Qwen3.8 download (Jon explicit NO download overnight), no real
model, no inference claim. s109 owns arch diff, s110 loader/validate
(done, `loader-qwen38/`), s108 the Qwen3.5 analogue, s113/s114/s115
Qwen4. This slice is the correctness oracle + comparison/QA/bench
gate logic the eventual real run plugs into, for exactly the
qwen4exp deltas over Qwen3.5: hyper-connections (HC), QSA indexer
selection, PLE n-gram hash embedding, MoE + shared-expert gate.
Gated-delta-net / M-RoPE / GQA correctness is inherited Qwen3.5
territory (s108) and deliberately not duplicated here.

Math source (read locally as text, nothing downloaded or run):
local llama.cpp `src/models/qwen4exp.cpp` (`build_hc_mix`,
`build_hc_combine`, `build_qsa_sel/_mask`, `build_layer_ffn`,
PLE `set_input` + `build_ple`), `ggml/src/ggml-cpu/ops.cpp`
lightning indexer (ReLU head scores), s110 README contract
(arch string `qwen4exp`, HC instead of norms, indexer on full
layers only, PLE on one layer). Indexer RoPE (applied to pooled
key at its first member's position, after norm) and attention
itself are external inputs here — selection/scoring order is what
this slice pins. Reference is pure-stdlib f64 Python
(`qwen38_ref.py`); a Rattle port must match it, then the real
llama.cpp diff (below) arbitrates.

## Hypotheses

Written before building/running anything [VM t1].
Gate: `python3 -I correctness-qwen38/check.py` (seeded synthetic
vectors, hand-computed cases; no model file).

- H1 (HC mix): grouped RMSNorm reduces per stream (not over
  hc_dim) then applies [hc,h] gamma; `lo = silu((down·xn)/hc)`,
  `gate = up·lo`, `mixed = mean_s xn_s·sigmoid(gate_s)`,
  `inject = (inject_w·xn)/hc`. Zero down/up/inject gives
  mixed = 0.5·mean(xn), inject = 0. Fused `down_inject`
  (down rows then inject rows, 1/hc before split) is bit-equal
  to separate down+inject on seeded random weights. Why: direct
  transcription of build_hc_mix; risk is the 1/hc placements and
  norm grouping, both silent if wrong.
- H2 (HC combine): `residual_s += 2·sigmoid(inject_s)·block_out`
  per stream — factor exactly 1 at inject=0, →2 / →0 at
  inject=±large, streams independent. The 2× is the trap: a
  plain sigmoid scatter halves every block output.
- H3 (QSA pooling order): pooled key = RMSNorm(mean of raw
  member keys) with k_norm gamma — mean first, norm second
  (raw keys get neither norm nor RoPE in cache). Norm-then-mean
  gives a measurably different vector on the hand case, so the
  gate can tell them apart.
- H4 (QSA score + selection): score(pool) =
  `Σ_h relu(q_h·pooled)/sqrt(idx_dim)` (negative head dots
  contribute 0, not negative); a pool is visible only from its
  last member on (causal), invisible pools score -inf and are
  never live-selected however large their keys; live selection =
  cells of top `min(n_pool, top_k/kpool)` visible pools plus the
  incomplete tail cells up to t, all ≤ t. Short selections
  (fewer visible pools than top_k/kpool) select what exists —
  llama.cpp pads with invisible pools that must not leak cells.
- H5 (PLE hash): for n=2..ngram, `mixed = XOR_j ctx[j]·mult[j]`
  (u64 wrap), head rows `mixed % vocab[h] + offset[h]`, heads
  ordered by (n-2)·heads_per_ngram+g. Missing predecessors and
  anything at/before an EOS in the window read as EOS; the
  current token being EOS does not cut its own context.
  Hand-computed rows for a 4-token sequence incl. EOS reset.
- H6 (PLE gate + conv): per-stream `s = (key·query)/sqrt(h)`,
  `gate = sigmoid(sign(s)·sqrt(max(|s|,1e-6)))` — s=±4 →
  sigmoid(±2), s=0 → 0.5 exactly. Depthwise conv is causal and
  dilated by ngram: `out[c,t] = silu(Σ_k w[k,c]·x[c,t-(K-1-k)·dil])`,
  zero history; chunked (history-carried) equals single-shot.
- H7 (MoE + shared): router = softmax over all experts, top-k
  (ties → lower index), selected weights renormalised to sum to
  expert_weights_scale; shared expert output scaled by
  sigmoid(gate_inp_shexp·x), added to MoE output. Dense branch
  (n_expert=0) is s110's fence, not re-tested here.
- H8 (logits-diff gate logic): identical logits → max_abs 0,
  cosine 1, KL 0, top1/top5 agree; constant-shifted logits →
  KL 0 and top-k agree but max_abs = shift (so max_abs alone
  must never gate — KL/top1 are the semantic metrics, max_abs
  is a numerics smoke alarm); a crafted top1 flip is caught
  even at tiny RMSE. Future real gate (pre-registered here):
  greedy 32-token match vs llama.cpp on fixed prompts, plus
  per-step KL < 1e-3 and top1 agreement 100% at f32 before any
  quantised-kernel tolerance is discussed.
- H9 (QA + bench gate logic, synthetic stubs only): QA scorer
  semantics match bench-qa (expect_any case-insensitive
  substring, expect_regex case-sensitive — "au" must not pass
  `\bAu\b`); gen-id agreement counts exact token matches.
  Bench verdict refuses cross-machine comparison (label
  mismatch → error, no ratio), computes pp/tg ratios only
  same-label, and flags A/A spread >2% as inconclusive.
  No tok/s number is claimed for Qwen3.8 anywhere in this
  slice — bench stays gated on the real GGUF + engine support.

Pass line: every case in check.py behaves as predicted; any
silent divergence between hand case and reference fails the gate.

## Hypotheses checked (s111, `check.py`/`results.txt`) [VM t1]

29/29 checks pass, exit 0. Synthetic seeded/hand cases only; no
download, no real Qwen3.8 GGUF, no llama.cpp run, no tok/s claim.
Reference is f64 Python transcribed from local llama.cpp source
read as text — it pins semantics for a Rattle port, it does not
prove llama.cpp itself computes these values on a real file.

- H1 held: grouped (per-stream) norm hand case exact and
  distinguishable from flat hc_dim norm; zero-weight mix =
  0.5·mean(xn), inject 0; fused down_inject bitwise-equal to
  separate; inject 1/hc placement exact.
- H2 held: combine factor exactly 1 at inject=0, →2/→0 at ±40,
  streams independent. The 2·sigmoid is the silent-halving trap.
- H3 held: pooled = RMSNorm(mean(raw)); norm-then-mean differs
  ([0.849,1.131] vs [0.707,0.707] on hand case), gate tells apart.
- H4 held: ReLU head score exact; invisible (future) pools score
  -inf and never leak cells; tail cell kept; short selection
  returns only existing pools; a just-completed block is a pool,
  not tail. Interpretation pinned here, recheck on real run:
  tail = open-block members only.
- H5 held: hand hash rows exact for missing-prefix (=EOS),
  full window, EOS reset of older context, and current-EOS
  keeping its own context; head order (n-2)·per_gram+g.
- H6 held: signed-sqrt gate exact (s=0 → 0.5); dilated causal
  conv hand case exact; chunked-with-history == single-shot.
- H7 held: softmax→top-k→renormalise (2/3,1/3 hand case), tie
  to lower index, weights sum to scale; shared sigmoid gate.
  Unverified: real expert_weights_scale value (metadata-driven,
  parameter here, default 1.0 not asserted against a real file).
- H8 held: identical → KL 0/cos 1/top agree; constant shift →
  KL 0 but max_abs = shift (max_abs must not gate alone);
  top1 flip caught at rmse 0.57. Pre-registered real gate stands:
  greedy 32-token match + per-step KL < 1e-3 + top1 100% at f32.
- H9 held: QA scorer ci-substring / cs-regex semantics ("au"
  fails `\bAu\b`), gen-id agreement, bench verdict refuses
  cross-machine labels, same-label ratios exact, A/A >2%
  inconclusive. No Qwen3.8 bench number exists or is claimed.

Gate verdict: PASS for the synthetic correctness contract.
Still gated, in order: (1) Jon authorises a real Qwen3.8 GGUF
download — recheck s110 type fence + expert_weights_scale +
compress_ratios on its header; (2) engine support for HC/QSA/
PLE/MoE (s113 kernels overlap MoE); (3) real diff vs llama.cpp
under H8 gate, then bench-qa 30 prompts, then same-label pp/tg
bench vs ggml. Indexer RoPE position/section handling and PLE
table gather/scale remain external to this slice and need their
own hand cases when the engine path exists.

## Hypotheses (retry, QA harness proper)

Written before building `qa_harness.py`/`check_qa.py` [VM t1].
The H9 scorer stub is not a harness: the real Qwen3.8 run needs
the bench-qa 30 questions loaded/validated, answers scored, and
a future engine binary driven with the same CLI/output contract
as `bench-qa/run_qa.py`, all provable today with synthetic stubs
and NO download / NO model.

- H10 (question contract): `../bench-qa/questions.json` loads as
  exactly 30 questions, unique ids, every question has a prompt,
  category, and >=1 expect_any/expect_regex, all regexes compile.
  A corrupted copy (dup id / no expect / bad regex) is refused
  with exit 2, not scored.
- H11 (synthetic scoring): `--stub perfect` (answer = first
  expect_any, else the regex with `\b` stripped, e.g. `Au`)
  scores 30/30; `--stub empty` scores 0/30; an answers-JSON with
  one flipped answer scores 29/30 and names the failing id;
  missing ids in answers-JSON count as fails, not crashes.
  Exit 0 on a completed run (pass rate is data, as bench-qa);
  `--min-pass N` turns a shortfall into exit 1.
- H12 (engine contract, stub binary): `--engine label=PATH
  --model PATH` drives PATH with bench-qa's exact argv
  (`MODEL --prompt Q --gen 48 --temp 0 --seed 42 --top-k 40`,
  taskset optional/off for stub) and parses `gen ...` ids +
  `text_begin..text_end`; a synthetic stub engine answering
  perfectly scores 30/30 with gen_sha per prompt. Missing
  model or non-executable engine exits 2 before any run and
  never downloads anything; unparseable engine output exits 2.
  Two engines report gen-id agreement vs the first.

## Hypotheses checked (retry, `check_qa.py`/`results-qa.txt`) [VM t1]

13/13 checks pass, exit 0; original gate re-run 29/29
(`results.txt`). Synthetic stubs only — no download, no real
Qwen3.8 GGUF/engine, no tok/s or QA-quality claim for Qwen3.8.

- H10 held: bench-qa questions load as 30 unique validated
  prompts; dup-id / no-expect / bad-regex copies exit 2 named.
- H11 held: stub perfect 30/30 (geo 6/6, sci 10/10, math 7/7,
  history-lit 5/5, code 2/2), empty 0/30, `--min-pass`
  shortfall exit 1; answers-JSON flip (cap-france) + one
  missing id = 28/30 with both ids named; malformed exit 2.
- H12 held: stub engine driven with bench-qa argv
  (`--gen 48 --temp 0 --seed 42 --top-k 40`) scores 30/30,
  gen_sha for all 30, second identical engine agreement
  60/60 gen ids, 30/30 exact; missing model/engine and
  unparseable output exit 2, nothing downloaded.

Real-run plug-in, when Jon authorises the GGUF + engine exists:
`python3 -I correctness-qwen38/qa_harness.py --engine
qwen38=BIN --model MODEL.gguf --cpu 3 --min-pass 26` (parity
band vs a same-session reference, not an absolute quality bar),
after the H8 logits/greedy diff gate passes.
