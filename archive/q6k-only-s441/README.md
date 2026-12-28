# q6k-only-s441 — Q6_K-only GGUF engine path (s441)

Candidate probe only: no shipped-engine, kanban, or STATUS
change, no promotion. Question (kanban s441, rank 38): one of
the four authorised quants is Q6_K; does the shipped engine
(`engine-v19-kvauto`, promoted s428) already run a GGUF whose
every matvec tensor is Q6_K (F32 norms), i.e. a real
`Q6_K`-quantised file, not the Q4_K_M mix?

No download: requantise the local
`~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf` in Python —
dequantise its 168 Q4_K tensors exactly, re-encode as Q6_K,
copy its 29 Q6_K tensors (incl. tied `token_embd`) and 113
F32 norms byte-for-byte, rewrite the tensor directory
(type 12 -> 14, new offsets). Result is a Q6_K-only file with
real Qwen3-0.6B shapes (h=1024, ffn=3072, 28 layers,
vocab=151936). Plus tiny synthetic GGUFs for clean-reject
cases. All runs [VM t1], `taskset -c 3`; wall times are
labelled observations under overnight contention, not speed
claims.

## Code reading before the run (shipped engine)

- `expect_tensor` accepts matvec type Q4_K(12) **or** Q6_K(14)
  per tensor, norms F32(0) only, and rejects anything else
  naming tensor + type; s299 shape policy: quantized ne0
  multiple of 256.
- Dispatch is per-tensor everywhere: scalar `matvec_q`,
  int-simd `matvec_q_int`, prefill `matmat_q` (Q6_K rows%8==0
  -> n8 tile, else tlane), embedding row dequant, repack
  (Q6_K rows%32==0 -> r32-i8, else original-bytes fallback).
  Every real Qwen3-0.6B matvec shape has rows%32==0
  (1024/2048/3072/151936), so a Q6_K-only file should take
  r32 repack decode + n8 prefill + fused tied-embedding
  argmax for every weight, with zero Q4_K code exercised.
- Census of the local Q4_K_M file (parsed, not assumed):
  310 tensors = 113 F32 + 168 Q4_K + 29 Q6_K.

## Hypotheses

Written before any s441 run [VM t1]:

- H1 (accept + greedy, real shapes): the requantised
  Q6_K-only file (census exactly 113 F32 + 197 Q6_K + 0 Q4_K)
  loads in the shipped engine and greedy-generates
  pp128/gen32 (`--chunk 128`, ids from
  `engine-v17/ids_pp128.txt`) with rc=0, and two runs give
  identical gen ids (deterministic). Why: per-tensor dispatch
  above; no code path requires at least one Q4_K tensor.
- H2 (requant fidelity, exact bound): Q6_K re-encode error
  per element <= half the chosen sub-block step
  (`0.5 * d * scale_j`) by construction; measured max
  |err| / (0.5*step) <= 1.0 over all 168 converted tensors,
  and RMS error small vs weight RMS (ratio < 0.02), because
  Q6_K has ~4x the levels of Q4_K per sub-block. Consequence
  predicted: greedy gen32 ids agree with the original
  Q4_K_M file on >= 28/32 positions (near-lossless requant;
  disagreement only via argmax flips on close logits).
- H3 (clean reject): tiny synthetic Q6_K-only file accepts
  (rc=0, gen runs); flipping one matvec tensor to Q5_K(13),
  Q8_0(8), or F16(1), or a norm to Q6_K(14), each clean-
  rejects rc=1 (no signal) naming the tensor and type.
  Why: `expect_tensor` type check; note `type_block` knows
  Q8_0/F16 sizes so those reach the type check, Q5_K(13) is
  unknown to `type_block` and may reject earlier in header
  parse — either is a clean reject, message recorded.
- H4 (no hidden Q4 assumption in fallbacks): tiny Q6_K-only
  files with vocab=528 (embd rows%32=16) and vocab=521
  (rows%8=1) still load + generate rc=0 via fallback-bytes
  decode/logits for the embedding. (ffn/q_out/h routes to
  odd rows are closed by the s299 ne0%256 policy: ffn is
  ffn_down ne0, q_out is attn_output ne0, h is token_embd
  ne0, so prefill matmat rows are %256 except exotic-GQA
  kv rows; vocab is the reachable odd-rows case.) Why:
  fallbacks are shape-gated, not type-gated.
- H5 (size): output file ~= 0.6B params at 210/256 B/elem
  for matvec + F32 norms + tokenizer metadata, i.e.
  480-530 MB, larger than the 397 MB Q4_K_M source.
  No speed hypothesis: decode bytes/token rise ~46% vs
  Q4_K_M, so Q6_K-only decode should be slower; any wall
  time here is contention-labelled only.

## Method

- `requantize.py`: GGUF parse, census, Q4_K dequant
  (numpy, exact f32 arithmetic per ggml layout), Q6_K encode
  (per-16 sub-block int8 scales, f16 super-scale `d` chosen
  by small search minimising block MSE), error stats,
  write Q6_K-only GGUF to `out/` (gitignored, ~500 MB).
- `check.py`: builds shipped engine binary into `out/`
  (rattle build of `engine-v19-kvauto/engine.rt` as-is, no
  transform, nothing written outside this dir), runs H1-H4
  gates, prints PASS/FAIL + labelled walls, writes
  `gates.txt`.
- Tiny synthetics: own builder variant of
  `fuzz-gguf/metadata_probes.build` with correct Q6_K byte
  sizes (that builder sizes every non-F32 tensor as Q4_K
  144 B/block, so it cannot emit valid Q6_K tensors).

## Hypotheses checked

`check.py` / `gates.txt`, all [VM t1] `taskset -c 3`,
loadavg ~1-2.4 (overnight contention; walls not speed claims).
Build: shipped `engine.rt` as-is, rc=0, 1 simplify note (known).

- H1 held: requantised file census exactly
  {F32: 113, Q6_K: 197, Q4_K: 0}; pp128/gen32 `--chunk 128`
  rc=0 twice, identical gen_sha `a9400605ca46` (deterministic).
  Walls 8.6/7.7 s vs original Q4_K_M 7.5 s same session —
  direction as H5 expected, magnitude not claimed.
- H2 split: exact bound held — max |err|/(0.5*step) = 1.000000
  over 381,681,664 converted elements, max_err 0.0186675,
  RMS err / weight RMS = 0.01946 (< 0.02 as predicted).
  Agreement sub-prediction **failed as written**: 17/32
  position-wise, not >=28/32. But first_diff=17: the first
  17 greedy ids are exact, then one argmax flip cascades
  (position-wise agreement after a flip compares different
  contexts — flawed metric, corrected gate is exact prefix).
  Quality: Gettysburg `--score` ppl 23.2243 (Q4_K_M) ->
  24.7610 (Q6 requant), top1 129/315 -> 125/315. This is
  requant-on-top-of-Q4 noise with a no-clip encoder
  (step ~= sub-block amax/31; finer d-search gave zero MSE
  gain on a sample tensor, measured); a genuine Q6_K file
  quantised from F32 by llama.cpp would not carry this
  penalty. Belief updated: Q6-from-Q4 is not near-lossless
  at greedy-argmax level; prefix-17 + ppl +6.6% is the
  honest fidelity statement.
- H3 held: tiny Q6-only accepts (ids 0,0,0,0 zero-weight,
  deterministic); Q8_0(8)/F16(1) matvec and Q6_K norm each
  rc=1 naming tensor + type + dispatch set; Q5_K(13) rc=1
  earlier, generic `GGUF header parse failed (corrupt or
  unsupported)` (type unknown to `type_block`) — clean but
  uninformative; that message is s438/s439 territory, not
  fixed here. Mixed Q4+Q6 control accepts.
- H4 held: vocab=528 (rows%32=16) and vocab=521 (rows%8=1)
  Q6-only tiny files rc=0 via fallback decode/logits.
  Untied `output.weight` Q6_K also rc=0 (added case).
- H5 held: 495,107,776 B dst vs 396,705,472 B src (+24.8%).

## Verdict

No engine change needed for Q6_K-only: shipped
`engine-v19-kvauto` already loads + greedy-generates a
real-shape Q6_K-only GGUF (tied and untied, odd-vocab
fallbacks included), deterministically, and clean-rejects
non-Q4/Q6 matvec types. s441 gate (load+greedy on a Q6_K
file or synthetic mixed reject/accept) is met by the
requantised real file + tiny reject set. Remaining caveat:
fidelity numbers above are for Q4->Q6 requant, not a
llama.cpp Q6_K quantise from F32 (no download tonight);
when a genuine Q6_K file is authorised, re-run `check.py`
pointed at it — expect census {F32 norms, Q6_K matvec} and
ppl at-or-below Q4_K_M. Parked candidate: nothing shipped,
no kanban/STATUS edit.
