# perf-session-s424 — s424 chat-session prefix reuse API

Rank 21. Keep KV across turns when the token prefix matches.
Gate: identical continuation ids, second-turn prefill skip
measured [VM t1]. Candidate only, disjoint dir; shipped
`engine-v19-kvauto` untouched, no promotion.

Prior art in-repo: s418 (perf-lean52, PR #235) modelled exact
prefix KV reuse across requests at 14.8-16.2x wall (copy+hash
measured, recompute modelled) and explicitly left "identical
ids by determinism on identical KV, to verify in-engine" plus
the suffix-only prefill path as the earned next step. s424 is
the in-process session form of that: no KV copy at all, the
cache simply stays alive between turns.

## Engine/KV lifecycle today (explored before design)

- One-shot CLI: load+repack weights, assemble prompt ids
  (ChatML/raw/`--ids`), allocate KV `[L][NKV][cap][D]`
  f32 or f16 (`cap = prompt_len + gen_count`, stride = cap),
  chunked batched prefill (chunk 128 repack / 64 orig-drop,
  32-lane padding) writes KV per position via
  `qk_norm_rope_kv`, decode feeds each sampled token back,
  process exits, KV dies. No session object, no reuse.
- Fed-token invariant: after a turn, KV positions
  `0..pos` hold exactly prompt + generated tokens that were
  fed back; the final sampled token is NOT fed (gen-count or
  stop reached first). Any reuse accounting must use fed
  tokens, not prompt+all generated.
- Attention is causal by construction (`s <= pos_t`), so
  stale KV beyond the reuse point is never read; divergence
  needs no clearing, suffix prefill overwrites from the
  divergence point on.

## Design (prototype harness for the session API)

API shape this prototypes: `session = new(model, kv_mode)`;
`turn(ids, gen) -> gen_ids`, repeatable; KV, weights, RNG
state persist; kv mode/model fixed per session (changing
either invalidates); reuse computed internally, reported.

CLI harness in candidate copy (`transform.py`, anchor-asserted
from `engine-v19-kvauto/engine.rt`): `--turn2-ids CSV
[--turn2-gen N]` runs turn 1 (`--ids/--gen`) then turn 2 in
the same process with the same KV buffers:

- `session_tokens` = fed tokens of turn 1 (prompt +
  generated[..pos-prompt_len]).
- `lcp` = longest common prefix(session_tokens, turn2 ids);
  `reuse = min(lcp, turn2_len - 1)` — at least one suffix
  token is always prefilled so continuation logits come from
  a real forward of the last prompt token (no cached-logits
  path in prototype).
- Chunked prefill starts at `chunk_start = reuse`; decode
  fallback starts `pos = reuse`. Suffix attention reads the
  kept KV causally. Per-turn line prints
  `turn N reuse= suffix= prefill_ms= decode_ms= gen_ids=`;
  switch line prints `session fed= lcp= reuse_next=`.
- `cap` pre-sized to max(turn1, turn2) prompt+gen so KV
  stride/rope tables are identical across turns (stride is
  baked into KV layout). Real API growth past cap needs
  realloc + per-layer/head copy (stride change) or block KV;
  not in prototype. `--kv auto` resolves on that max cap.
- RNG continues across turns (session semantics; greedy
  gate unaffected). `--score` + turn2 rejected. orig-drop
  arena is dropped after turn 1 as today, so turn 2 prefill
  uses the repack path in that mode (bench uses repack).

## Hypotheses (written before any build/run, rule 12)

Bench: Qwen3-0.6B Q4_K_M, greedy, f32 KV, repack,
`taskset -c 3 --load-threads 1` [VM t1], loadavg recorded
per run, paired alternating rounds. Turn 1: pp128 ids
(`engine-v19-kvauto/ids_pp128.txt`), gen 32. Turn 2:
pp128 + turn1 gen32 + 16 suffix ids = 176 tokens, gen 32.
Control: single turn, full 176-token prompt, gen 32.

- H1 identical continuation: session turn-2 gen32 ids ==
  control full-prefill gen32 ids, and session turn-1 gen32
  == single-turn turn-1 gen32. Why: reused KV bytes are the
  exact writes a full prefill would make at those positions,
  and per-token arithmetic is claimed chunk-invariant (v8).
  Risk that falsifies: suffix chunk lane count (t_count)
  changes matmat accumulation order vs full-prefill chunking.
- H2 reuse accounting: fed = 159 (128 prompt + 31 fed of 32
  generated), lcp = 159, reuse = 159, suffix prefilled = 17
  of 176. Divergence probe (token 100 changed, gen 16):
  reuse = 100 and ids identical to its full-prefill control.
- H3 prefill skip measured [VM t1]: paired median
  control-prefill_ms / session-turn2-prefill_ms >= 3
  (row gate: skip measured; pass line >= 2). Why not ~10x
  (17/176 tokens): 32-lane chunk padding, attention over
  full 176 ctx, fixed per-chunk overhead. Expected 3-8x.
  Sibling contention on this VM inflates absolutes; paired
  alternating rounds + ratios only.
- H4 guards: `--score`+turn2, malformed `--turn2-ids`,
  `--turn2-gen 0` all reject rc != 0. No shipped-equivalence
  claim: candidate single-turn path is only checked against
  itself (H1 turn-1 invariance), not the v19 gen_sha pin.

## Hypotheses checked (`gates.txt`, `check.py` exit 0) [VM t1]

Loadavg 2.88-3.98 across runs (sibling-contended; absolutes
~13 prefill tok/s vs ~60 quiet — ratios only, as predicted).
Build: unproved -O3, 874,312 B, exactly the one known
simplify note (`attn_head_prefill_simd_f16`).

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| H1 | turn2 gen32 == control, turn1 == probe, divergence gen16 == control | identical in all 3 paired rounds + divergence probe | **held**: suffix chunking (17-token, 32-lane) is numerically identical to full 176-token prefill here; chunk-invariance claim survives this shape |
| H2 | fed/lcp/reuse 159, suffix 17; divergence reuse 100 | exactly 159/159/159, suffix 17 every round; divergence lcp/reuse 100 | **held** |
| H3 | paired median prefill ratio >= 3 (gate >= 2), expected 3-8x | ratios 9.10 / 4.97 / 4.94, median **4.97x**; session turn2 prefill 1520/2647/2724 ms vs control 13834/13167/13461 ms [VM t1] | **held**: median inside expected band, r0 above it (least-contended round, loadavg ~3.0 vs ~3.6 later — suffix chunk is short so contention hits it proportionally harder). Second-turn prefill skip is real and measured in-engine, not modelled (cf s418) |
| H4 | score+turn2, bad ids, turn2-gen 0 reject | all rc=1 with named errors | **held** |

What it changes: s424 gate met in candidate form — identical
continuation ids + measured second-turn prefill skip
(median 4.97x paired [VM t1], contended). Integration into
shipped engine is a promotion decision (Jon's), not done
here. Remaining for a real session API: >2 turns (loop
already generalizes, harness only exposes turn2), cap growth
realloc+copy or block KV, ChatML turn assembly feeding ids,
cached-logits path to allow reuse == turn2_len, f16-KV and
orig-drop turn-2 identity checks (bench was f32/repack).
