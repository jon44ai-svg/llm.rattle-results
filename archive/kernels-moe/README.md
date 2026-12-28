# kernels-moe — Qwen4 MoE expert matvec + top-k routing kernels (s113)

Row: "Qwen4 MoE expert matvec + top-k routing kernels", group
"Qwen4 support (priority)". Jon 2026-12-27 20:58 IST: support the
four major quants, so expert tensors must cover Q4_K (type 12),
Q5_K (13), Q6_K (14) and Q8_0 (8). Synthetic only, NO download:
no real Qwen4 GGUF is read or fetched; every weight below is a
deterministic synthetic block generated in this directory. The
real-file half of the gate stays open until a Qwen4 file is
authorised/present and the hybrid layers it depends on (s320)
land. Disjoint dir `kernels-moe/` only; no kanban/STATUS edits,
no shipped-engine edit/promotion, no VNNI from this worker.

Routing semantics follow the s112 arch diff recorded on the
board: softmax over router logits, top-k selection,
renormalised selected weights, plus a shared expert scaled by
sigmoid(shared gate logit). Expert FFN is SwiGLU:
`down(silu(gate(x)) * up(x))`, output
`sum_i w_i * expert_i(x) + sigmoid(g) * shared(x)`.

## Plan

- `moe.h` / `moe.c` — C probe, scalar f32, `-ffp-contract=off`:
  - `moe_route`: stable softmax, deterministic top-k (ties to the
    lower expert id), renormalise selected weights to sum 1,
    shared-expert sigmoid gate. Rejects k<1, k>E, E<1.
  - `moe_dequant_block` / `moe_matvec`: per-tensor dispatch on
    ggml type id {8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K}, dequant
    on the fly, op order matching gguf-py so dequant is
    bit-identical. Unknown type and bad shape (cols not a
    positive multiple of the type's block size) rejected with
    distinct error codes, no silent fallback.
  - `moe_expert` (gate/up/down SwiGLU for one expert, each tensor
    dispatched on its own type id, so mixed-type experts work)
    and `moe_forward` (route + weighted sum + shared expert),
    plus a dense-all-experts variant that computes every expert
    and weights unselected ones by 0 — the paired-bench baseline
    and an output-equality cross-check.
- `oracle.py` — deterministic synthetic case generator + f64
  oracle: E=8, k=3, hidden=256, inter=256, expert types cycling
  through all four quants, shared expert Q6_K, controlled block
  scales so outputs are O(1). Also emits per-type dequant blocks.
  Cross-checks dequant against gguf-py from the local llama.cpp
  checkout if importable (not vendored, no download).
- `bench_moe.c` — correctness dump for `check.py`, plus bench:
  per-type expert matvec (512x1024), routing-only (E=256, k=8),
  and interleaved paired MoE token bench (E=64, k=8, hidden=1024,
  inter=512, Q4_K experts): routed vs routed+shared vs dense-all.
- `check.py` — gate: dequant bits vs gguf-py for all four types,
  routing ids/weights vs f64 oracle (incl. crafted tie logits),
  MoE output vs f64 oracle, dispatch/shape/k rejection codes.

This is the correctness + dispatch surface an engine would call;
the scalar f32 matvec is deliberately not the optimised path
(the per-quant AVX2 integer kernels from s437/s438 and the
shipped engine's repacked Q4_K/Q6_K kernels are what a promoted
integration would dispatch to). What this slice must prove is
routing semantics, four-quant expert dispatch, exact dequant,
and that routed execution actually skips unselected experts.

## Hypotheses

Written and committed before any experiment ran (CLAUDE rule 12).
All speed numbers [VM t1], single thread pinned `taskset -c 0`.

1. Dequant exactness: C dequant is bit-identical to gguf-py for
   all four expert types (Q8_0, Q4_K, Q5_K, Q6_K) on 100% of
   elements over >= 2048 synthetic blocks per type, because each
   type uses gguf-py's op order (`(d*sc)*u - (dmin*mn)` for
   Q4_K/Q5_K, `(d*sc)*(u-32)` for Q6_K, `d*qs` for Q8_0) and the
   build uses `-ffp-contract=off`. Any mismatch would point at
   unpack layout (nibble/qh/scale packing), not rounding.
2. Routing: selected ids match the f64 oracle exactly on the
   synthetic logits and on crafted tie logits (ties resolve to
   the lower expert id); renormalised weights sum to 1 within
   1e-6 and match f64 within 1e-6 abs; shared gate equals
   sigmoid(g) within 1e-6. Softmax in f32 over E=8..256 logits
   should err ~1e-7, so 1e-6 is a loose but falsifiable line.
3. MoE output: vs the Python f64 oracle at E=8, k=3,
   hidden=inter=256 with all four quants present, max abs error
   < 0.01 and RMS relative error < 1e-3. f32 accumulation over
   256-term dots with O(1) outputs should err ~1e-6 relative;
   the gate leaves room for silu/sigmoid f32-vs-f64 differences
   but would catch a routing, weighting or unpack bug, which
   would move outputs by O(0.1-1).
4. Dispatch/guards: unknown type id (e.g. 2, Q4_0) rejected rc=-1;
   bad shape (cols=1000 for a 256-block type, cols=100 for Q8_0)
   rc=-2; k=0 and k>E rejected rc=-3; a mixed-type expert
   (gate Q4_K, up Q5_K, down Q8_0) computes and matches the
   oracle path. No silent fallback anywhere.
5. Routed vs dense speed [VM t1]: at E=64, k=8, hidden=1024,
   inter=512, Q4_K experts (12.6M expert elements/token routed,
   100.7M dense), routed is 6.5-8.5x faster per token than
   dense-all-experts. The element ratio is exactly E/k=8; router
   + weighted-sum overhead is O(E + k*hidden), negligible next
   to 12.6M elements, so the ratio should sit just under 8
   unless cache effects (dense streams 8x the packed bytes,
   ~57 MiB vs ~7 MiB) push it over. Routed and dense outputs
   have max abs diff exactly 0 (same accumulation order,
   unselected terms are exact zeros).
6. Shared expert cost [VM t1]: routed+shared is 5-20% slower per
   token than routed alone — one extra expert on top of k=8 is
   +12.5% expert elements, same shape and type.
7. Routing overhead [VM t1]: routing-only at E=256, k=8 costs
   < 2 us/token (softmax + partial selection over 256 f32), i.e.
   < 0.1% of a routed MoE token at the bench shape; routing is
   not where MoE decode time goes at these dims.
8. Per-type scalar expert matvec [VM t1], 512x1024 cache-resident:
   Q8_0 fastest at 0.7-1.3 Gelem/s (s438 measured 0.93 f32-scalar
   at 2048x1024), Q4_K/Q6_K 0.3-0.9, Q5_K slowest or tied-slowest
   at 0.3-0.6 (s437 measured 0.42-0.44 f32-scalar). Ordering
   follows unpack work per element; all are far below the AVX2
   integer kernels, which is expected and not the gate here.

## Results

Run: `bash build.sh && python3 oracle.py && python3 check.py &&
taskset -c 0 ./moe_probe bench` (gcc, AMD EPYC VM, loadavg
~0.3-0.6; variants interleaved per round, median reported). Raw
output: `check.txt`, `bench-run1.txt` .. `bench-run3.txt`.
Disassembly: `vpdpbusd` count 0 (no VNNI). Bench-run1 is the
first routing implementation (softmax over all E logits);
run2/run3 are after the routing fix described below. Everything
else is identical across runs (checksums match).

Correctness (`check.txt`, ALL GATES PASS):

- Dequant bit-identical to gguf-py, 2048 synthetic blocks/type:
  Q8_0 65,536/65,536 elem, Q4_K/Q5_K/Q6_K 524,288/524,288 each.
- Routing on the synthetic case (E=8, k=3): ids {1,4,7} match
  the f64 oracle, weight max err 3.2e-08, weights sum
  1.000000029, shared sigmoid gate err 1.3e-09. Crafted ties
  (three equal top logits, k=2) select ids 0,1 at 0.5/0.5.
- MoE output vs f64 oracle (all four quants among the experts,
  shared Q6_K): max abs err 1.707e-06, RMS rel err 1.68e-07.
  Outputs are larger than the planned O(1) (max|y| 5.55; the
  Q4_K/Q5_K min terms bias gate/up positive), which makes the
  error gate stricter in relative terms, not weaker.
- Mixed-type expert (gate Q4_K, up Q5_K, down Q8_0): max abs
  err 9.8e-07 vs f64 oracle — per-tensor dispatch works.
- Guards: unknown type 2 rc=-1, cols=1000 Q4_K rc=-2, cols=100
  Q8_0 rc=-2, k=0 rc=-3, k=E+1 rc=-3, down-rows mismatch rc=-4.
- Routed vs dense-all outputs: max abs diff exactly 0, in the
  check case and at bench shape.

Speed [VM t1], medians. Per-type scalar expert matvec 512x1024
(Gelem/s, runs 1/2/3): Q4_K 0.410/0.405/0.401, Q5_K
0.477/0.468/0.474, Q6_K 0.259/0.259/0.258, Q8_0
0.787/0.788/0.787. MoE token E=64, k=8, hidden=1024, inter=512,
Q4_K (12.6M expert elem/token routed): routed 31.6/31.0/31.0 ms
(= 0.40 Gelem/s, exactly the Q4_K matvec rate — the token is
pure expert matvec), routed+shared 35.3/36.3/35.1 ms, dense-all
249.6/247.5/250.0 ms. Dense/routed 7.89x/7.98x/8.06x, shared
overhead 11.6%/17.0%/13.0%.

Routing was the one real finding. First implementation softmaxed
all E=256 logits before selecting: 11.698 us/token [VM t1],
expf-bound. But softmax is monotonic and renormalised top-k
weights satisfy p_i/sum_sel(p) = exp(l_i)/sum_sel(exp(l_j)), so
selection can run on raw logits with expf only on the k selected.
Rewritten that way (single-pass insertion top-k, ties to lower
id): 0.431/0.428 us/token, 27x faster, weights still match the
f64 oracle to 3.2e-08. At 31 ms/token routed, routing is ~0.001%
of token time; even the naive version was 0.04%. Routing cost
only matters once expert matvec reaches the AVX2 integer kernels
(~10 Gelem/s would put this token near 1.3 ms, where naive
softmax-all-E routing would be ~1% and logit-select ~0.03%).

What this does not prove: anything about a real Qwen4 file
(tensor names/shapes, actual E/k/hidden/inter, whether experts
are single-type per file, hyper-connections/indexer/PLE from
s112), and no optimised kernel — scalar f32 at 0.26-0.79 Gelem/s
is 10-40x below the per-quant AVX2 integer paths. Next step if
promoted (Jon's call, not done here): after s320 hybrid layers
and an authorised Qwen4 GGUF, wire `moe_forward`'s dispatch to
the repacked/AVX2 per-quant matvecs and gate on real tensors;
expert residency for 35B-A3B-class pools is s443's design.

## Hypotheses checked

| # | predicted | measured [VM t1] | verdict |
|---|---|---|---|
| 1 | dequant bit-identical 100% vs gguf-py, all 4 types, >=2048 blocks/type | Q8_0 65,536/65,536; Q4_K/Q5_K/Q6_K 524,288/524,288 each | held |
| 2 | route ids exact incl. ties; weights sum 1 and match f64 within 1e-6; shared gate within 1e-6 | ids {1,4,7} exact, ties 0,1 @0.5; weight err 3.2e-08, sum 1.000000029; gate err 1.3e-09 | held, ~30x inside gate |
| 3 | MoE output max abs < 0.01, RMS rel < 1e-3 vs f64 | 1.707e-06 abs, 1.68e-07 RMS rel (max\|y\| 5.55) | held, ~6000x inside gate; synthetic outputs bigger than planned O(1), noted above |
| 4 | unknown type rc=-1, bad shape rc=-2, k guards rc=-3, mixed-type expert matches oracle | rc -1/-2/-2/-3/-3, bad-dim rc=-4; mixed max abs err 9.8e-07 | held |
| 5 | routed 6.5-8.5x faster than dense; outputs max diff exactly 0 | 7.89x/7.98x/8.06x over 3 runs; diff 0 at both shapes | held; ratio sits on E/k=8, cache streaming of dense's 8x bytes does not push it past 8.5 at scalar rates |
| 6 | shared expert adds 5-20% token time | 11.6%/17.0%/13.0% | held (13-17% post-fix; 17% run is median noise on a 31 ms token, element ratio is exactly 9/8) |
| 7 | routing-only E=256 k=8 < 2 us/token, <0.1% of routed token | first impl 11.698 us (softmax-all-E, expf-bound); logit-select rewrite 0.431/0.428 us | FAILED as first implemented, held after fix. Belief update: never exponentiate unselected logits — select on logits, exp only top-k; exact same renormalised weights in real arithmetic, 3.2e-08 in f32 |
| 8 | scalar matvec: Q8_0 0.7-1.3, Q4_K/Q6_K 0.3-0.9, Q5_K 0.3-0.6 slowest/tied | Q8_0 0.787, Q4_K 0.401-0.410, Q5_K 0.468-0.477, Q6_K 0.258-0.259 Gelem/s | partially failed: ranges held except Q6_K below its 0.3 floor, and ordering wrong — Q6_K is slowest scalar (per-element quadrant/scale index math), Q5_K beats Q4_K. Scalar ordering does not predict AVX2 ordering; do not quote it as quant ranking |

Belief updates: (a) MoE routing semantics + four-quant expert
dispatch are exact and cheap today on synthetic data; the token
is entirely expert-matvec-bound, so MoE decode speed = per-quant
matvec speed x k/E sparsity, nothing else at these dims;
(b) logit-select routing is a free 27x on the router and should
be the default shape in any integration; (c) scalar Q6_K unpack
is the slowest of the four — if a scalar fallback ever ships,
Q6_K experts are its worst case.
