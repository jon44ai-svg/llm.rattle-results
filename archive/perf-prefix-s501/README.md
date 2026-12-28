# perf-prefix-s501 — KV prefix reuse engine candidate (s501, 2026-12-28)

Disjoint dir on `quill/s501`; shipped `engine-v19-kvauto`
untouched, no promotion (Jon's call), no downloads, no
foreign-C VNNI, no Qwen 3.5/3.8/4.

## Why / delta vs s424

s424 (`perf-session-s424`, done) proved 2-turn in-process
prefix reuse, f32/repack only: identical continuation ids,
turn-2 prefill 4.97x paired median [VM t1] contended. Its
README lists the earned next steps this row takes as an
*engine candidate* (not a probe): (a) >2 turns — a real
session is a queue of turns, fed-token accounting must
compound correctly turn over turn; (b) f16-KV identity —
`--kv auto` ships f16 at cap>=4096, so reuse must be exact
in the f16 layout too, not just f32; (c) exact-prefix edge
(next prompt == fed tokens exactly, reuse capped at len-1,
suffix=1). Cap-growth realloc+copy and cached-logits
(reuse==len) stay out: cap is pre-sized to the max turn,
as in s424, and that limitation is stated, not hidden.

## Design

Candidate copy of shipped `engine-v19-kvauto/engine.rt`
via anchor-asserted `transform.py` (s424 form, generalized):

- `--session-ids "ids;ids;..."` — prompts for turns 2..N,
  semicolon-separated CSV token ids; `--session-gens
  "g,g,..."` — per-turn gen counts (default: inherit
  `--gen` for every session turn; if given, count must
  match the number of session turns exactly).
- Turn loop: KV buffers, weights, RNG persist across turns.
  After each turn, fed tokens = prompt + generated[..pos-
  prompt_len] (final sampled token not fed, s424 invariant);
  `reuse = min(lcp(fed, next_prompt), next_len-1)`; chunked
  prefill starts at `chunk_start=reuse`, decode fallback at
  `pos=reuse`. Causal attention means stale KV past the
  divergence point is never read.
- `cap` pre-sized to max(prompt_len+gen) over all turns so
  KV stride/rope tables are identical across turns; `--kv
  auto` resolves on that max cap. Growth past cap in a real
  API still needs realloc+copy or block KV (not here).
- Per-turn line: `turn N reuse= suffix= prompt_len=
  prefill_ms= decode_ms= gen_ids=`; switch line:
  `session fed= lcp= reuse_next=`. `--score`+session
  rejected. kv mode/model fixed per session by construction
  (one process, one load).

## Hypotheses

Written and committed before any s501 build/run (Jon rule 12).

Bench: Qwen3-0.6B Q4_K_M, greedy, repack, `taskset -c 3
--load-threads 1` [VM t1], loadavg recorded per run, paired
alternating rounds for the perf ratio, ratios only under
sibling contention. Shapes (gen 8/turn, suffix 8/turn):
T1 = pp128 ids, gen 8 -> fed 135 (128 + 7 fed of 8).
T2 = pp128 + gen1(8) + pp128[64:72] = 144, gen 8 -> fed 151.
T3 = T2 prompt + gen2(8) + pp128[80:88] = 160, gen 8.
Controls: single-turn full prefill of T2 / T3 prompts.
Prompts are built from probe gen ids of the same kv mode,
so f32 and f16 arms each construct their own T2/T3.

- H1 f32 3-turn identity [VM t1]: session T1 gen8 ==
  s424-pinned turn-1 prefix `198,32313,11,279,1196,374,
  10161,911`; session T2 gen8 == full-prefill T2 control;
  session T3 gen8 == full-prefill T3 control, in all 3
  paired rounds. Why: reused KV bytes are the exact writes
  full prefill makes at those positions; risk is suffix
  chunk lane count (9-token suffix in a 32-lane chunk vs
  128/32/… chunking of the control) changing matmat
  accumulation order — s424 held at suffix 17, this tests
  suffix 9 and compounding over two reuses.
- H2 accounting [VM t1]: switch lines exactly fed/lcp/
  reuse_next = 135/135/135 then 151/151/151; turn lines
  reuse/suffix = 0/128, 135/9, 151/9. Assumes no early
  stop in gen 8 (checked: every turn returns 8 ids; an
  early stop fails H2 loudly, not silently).
- H3 prefill skip [VM t1]: paired median control-T3
  prefill_ms / session-T3 prefill_ms >= 3 (gate >= 2),
  expected 3-7x. Why not ~18x (9/160 tokens): 32-lane
  chunk padding (9 tokens still one full chunk), attention
  over full 160 ctx, fixed per-chunk overhead; s424 got
  4.97x median at suffix 17/176 under loadavg ~3-4, and
  contention is at least as high tonight, which hits the
  short suffix chunk proportionally harder.
- H4 f16 identity [VM t1]: same 3-turn session with
  `--kv f16` (prompts built from f16 probe ids): T2/T3
  gen8 == f16 full-prefill controls, accounting identical
  to H2. f16 gen ids may differ from f32 (not a failure);
  identity is within-mode. Why it should hold: reuse only
  skips rewriting identical f16 KV bytes; risk is an
  f16-specific path (kv16 write/read) assuming prefill
  starts at 0.
- H5 exact-prefix edge [VM t1]: T2 prompt == fed tokens
  exactly (135 ids), gen 4: lcp=135, reuse capped to 134,
  suffix=1, gen4 == full-prefill control of the same
  135-id prompt. Why: the len-1 cap forces one real
  forward for continuation logits (no cached-logits path).
- H6 guards: `--score`+session, `--session-gens` count
  mismatch, a zero gen in `--session-gens`, and malformed
  session ids all reject rc != 0 before/without generation.

Gate: candidate is promotion-ready evidence only if H1, H2,
H4, H5, H6 all hold and H3 median >= 2; promotion itself
is Jon's call regardless. Any identity failure parks the
candidate with the failing shape named.

## Hypotheses amendment (before rerun, after v1 probe)

v1 run killed after the f32 probe (`gates-v1-earlystop.txt`):
H6 guards all passed, T1 gen8 == s424 pin, switch fed/lcp/
reuse_next = 135/135/135 exactly, but T2 generation hit EOS
(151645) at token 4: gen2 = `323,87457,30,151645`, len 4.
H2's stated no-early-stop assumption is therefore **failed**
(shape assumption, not candidate accounting — fed=135 was
exact). Original Hypotheses above are unedited.

Amended before any rerun: keep the same shapes; accounting
is stop-aware and derived from probe gen lengths, which is
the stronger test (a stop-token turn must compound: the EOS
token is sampled, not fed, so it is not in the fed prefix
even though the next prompt contains it):

- H2' accounting [VM t1]: fed_i = prompt_len_i +
  len(gen_i) - 1; lcp_i = reuse_next_i = fed_i; suffix_{i+1}
  = 9 always (8 suffix ids + the unfed final token). f32
  concretely: switches 135/135/135 then 147/147/147
  (144+4-1), T3 prompt_len 156, reuse/suffix 147/9. f16:
  same formulas with f16 probe gen2 length. Session gen
  lengths must equal probe/control lengths every round.
- H1'/H3'/H4'/H5/H6 unchanged in substance: identity vs
  full-prefill controls (whatever length generation stops
  at), T3 paired median ratio >= 3 (gate >= 2, suffix 9 vs
  control 156 f32), f16 within-mode identity, exact-prefix
  edge, guards (already passed in v1, rerun for one log).

## Hypotheses checked (`gates.txt`, `check.py` exit 0, 25 PASS) [VM t1]

Loadavg 1m 1.40-8.74 across runs (heavily sibling-contended;
absolutes ~6-9 prefill tok/s vs ~60 quiet — ratios only, as
predicted). Build: unproved -O3, 874,488 B, exactly the one
known simplify note (`attn_head_prefill_simd_f16`); transform
base `544fb7dfb174` -> candidate `e06118c4e77e`, 8238 lines.

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| H1 | f32 3-turn T1==s424 pin, T2/T3 == full-prefill controls, 3 rounds | identical every round; T2 gen `323,87457,30,151645` (EOS len 4), T3 gen8 `525,1207,16948,11,3465,553,54364,14817` | **held**: suffix-9 chunking and two compounding reuses are numerically identical to full prefill here |
| H2 | fed/lcp/reuse 135 then 151, suffix 9, no early stop | EOS at T2 token 4; fed2 = 147 not 151 | **failed as stated** (shape assumption; see amendment). H2' stop-aware: switches exactly 135/135/135 then 147/147/147, reuse/suffix 0/128, 135/9, 147/9, every round — **held**. The unfed EOS token in the next prompt is correctly re-prefilled as part of the 9-token suffix |
| H3 | paired median T3 prefill ratio >= 3 (gate >= 2), expected 3-7x | ratios 6.20 / 3.96 / 5.18, median **5.18x**; session T3 prefill 3319/4417/6493 ms vs control 20583/17485/33627 ms [VM t1] | **held**: inside expected band under worse contention than s424 (loadavg up to 8.7); 3rd-turn skip is as large as 2nd-turn (s424 4.97x) |
| H4 | f16 3-turn identity vs f16 controls, same accounting | identical T1/T2/T3 (f16 ids happened to equal f32 ids at every turn), switches 135/147 exact; single-pair T3 ratio 4.81x informational | **held**: no f16 path assumes prefill starts at 0; reuse is exact in the `--kv auto` long-ctx layout too |
| H5 | exact-prefix lcp=135, reuse capped 134, suffix=1, gen4 == control | exactly that; gen4 `911,279,6672,1948` both arms | **held** |
| H6 | score+session, gens mismatch, gens zero, bad ids reject | all rc=1 with named errors | **held** |

What it changes: s501 gate met in candidate form — multi-turn
(3) prefix reuse is exact in f32 and f16, stop-token turns
compound correctly, exact-prefix edge capped correctly, and
the turn-3 prefill skip measures 5.18x paired median [VM t1]
contended. This is promotion-ready evidence; integrating
`--session-ids` (or a real session API over the same loop)
into shipped `engine-v19-kvauto` is Jon's call, not done here.
Remaining for a real API, unchanged from s424: cap growth
past the pre-sized max (realloc+copy or block KV),
cached-logits path to allow reuse == prompt_len, ChatML turn
assembly feeding ids, orig-drop turn-2+ identity (bench was
repack; orig arena drops after turn 1 as today).
