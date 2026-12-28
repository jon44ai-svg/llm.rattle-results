# perf-q5-integrate-s582 — Q5_K matvec engine integrate probe (s582)

Row s582: "Q5 matvec engine integrate probe". Bounded, disjoint:
only this dir added; `../kernels-q5k/q5k.c` (s437) and
`../perf-q5-matvec-s481/cand.c` (s481 r1 candidate) linked
read-only. No shipped-engine edit/promotion (Jon's call), no
download, no VNNI, synthetic blocks only.

## Gap this probes

Shipped `engine-v19-kvauto/engine.rt` rejects Q5_K in two places:
`type_block` has no 13 => (256,176) entry (loader size validation
fails), and `expect_tensor` allows only Q4_K(12)/Q6_K(14) for
matvec tensors. s481 proved the r1 kernel in isolation
(bit-identical to s437, 1.41-1.48x paired [VM t1]). Unprobed:
the integration layer itself — resolve-time type dispatch,
per-call overhead at engine shapes, activation-q8 reuse across
fan-out tensors sharing one input (q/k/v, gate/up), and reject
behaviour for bad type/shape/null at resolve vs call time.

Probe design (C harness mirroring engine structure, not engine
code): a `Weight`-like resolved table {type_id, rows, cols, w,
fn-pointer resolved once}; `resolve()` validates type/shape/byte
size once (mirrors expect_tensor + type_block); `matvec()` calls
through the resolved pointer with no per-call type switch.
Comparisons, interleaved paired rounds, taskset -c 0 [VM t1]:
(a) direct r1 call, (b) resolved-table dispatch, (c) per-call
switch dispatch; on gateup 3072x1024 and a small 256x1024 shape.
Layer-sequence sim: 7 matvecs (q/k/v/o 1024x1024 stand-ins,
gate/up 3072x1024, down 1024x3072; all-Q5 worst case for Q5_K_M
where only some tensors are Q5) with activation quantize either
once per distinct input (3 quantizes: attn-in, mlp-in, down-in)
or naive per-tensor (7 quantizes). Exactness: memcmp vs direct
r1 on every shape incl. odd rows; reject table tested.

## Hypotheses

Written and committed before any experiment ran (CLAUDE rule 12).
All speed numbers [VM t1], taskset -c 0, paired same-round ratios.

1. Exactness: resolved-table and per-call-switch dispatch are
   bit-identical (memcmp) to direct s481 r1 on all shapes incl.
   odd rows (37x512, 1x256), and layer-sim outputs identical
   between quantize-once and per-tensor modes — dispatch adds no
   numerics, quantize is deterministic on same input.
2. Dispatch overhead, gateup 3072x1024 [VM t1]: resolved-table
   paired ratio vs direct within 0.99-1.01 (one indirect call
   amortised over ~3.1M elems / ~200us); per-call switch also
   within 0.99-1.01 (predictable branch). I.e. integration cost
   is not in dispatch at engine shapes.
3. Dispatch overhead, small 256x1024 [VM t1]: resolved/direct
   paired >= 0.97 (call ~17us, overhead ns-scale); if it fails,
   small-tensor (k/v) dispatch needs inlining in real engine.
4. Quantize-once fan-out saving, layer sim [VM t1]: quantize-
   once paired ratio vs per-tensor 1.005-1.03. Why: quantize is
   O(cols) scalar-ish vs matvec O(rows*cols); 4 saved quantizes
   of 1024 elems vs ~12.6M matvec elems — saving real but small
   unless quantize is very slow per elem. Absolute layer time
   expected 0.7-1.1ms at s481 ~14 Gelem/s.
5. Reject behaviour: resolve() rejects type 12/14/99 in this
   Q5-only probe table slot, cols%256!=0, rows<=0, byte_size
   mismatch, NULL w — each with distinct rc, no partial table
   entry written; valid type-13 entry resolves rc=0. (Real
   engine would accept 12/13/14; probe isolates the Q5 arm.)
6. No VNNI: vpdpbusd count 0 in disassembly; vpmaddubsw present.

## Results

Run: `bash build.sh && taskset -c 0 ./bench_q5_integrate`
(run5 `taskset -c 2`), gcc 13.3 [VM t1]. Raw `run1.txt`-`run6.txt`.
VM was heavily contended all runs (loadavg 1m 1.6-12.0, 5m ~7-8.7;
wave39 siblings + shipped-engine benches on a 4-core/1.5-CPU-quota
VM): absolutes collapsed to 0.7-2.2 Gelem/s in most rounds vs
s481's ~14, and paired ratios were contaminated asymmetrically
(s481 belief (c) again) — e.g. run4 switch/direct 4.13x on
256x1024, run6 layer once/per-tensor 0.545x. Those ratios are
discarded, not claimed. Disclosed iterations: run1 per-tensor
mode had one extra quantize (8 not 7, fixed run2+); runs1-3
coarse per-round interleave, runs4-6 fine per-rep rotation.
H4 count correction: distinct inputs = 4 (attn, o, mlp, down),
saved quantizes = 3 (k, v, up), not 3/4 as written in H4.

Solid (contention-independent), all 6 runs:
- Exactness: resolved-table and switch memcmp-identical to direct
  r1 on 37x512, 1x256, 3072x1024, 1024x3072, 256x1024; layer-sim
  quantize-once vs per-tensor identical on all 7 tensors.
- Rejects: type 12/14/99 rc=-1, cols1000/rows0/cols0 rc=-2,
  byte_size 175/352 rc=-3, NULL rc=-4, no partial write; valid
  type-13 resolves to r1 fn-pointer.
- No VNNI: vpdpbusd 0, vpmaddubsw 64.

Sane-absolute subsets only (all variants >=9 Gelem/s):
run1 256x1024 paired resolved/direct 1.0123, switch/direct
0.9800; run2 256x1024 0.9982 / 0.9992; run6 256x1024
0.9877 / 0.9833 (absolutes 9.82/10.01/9.95). No run had all
three gateup variants sane simultaneously, so H2 is unmeasured
cleanly; small-shape evidence says dispatch overhead <=~2%,
consistent with ns-scale call vs ~26us small matvec.

Quantize attribution (not a paired claim): `q5k_quantize_act`
1024 elems = 10.3-10.5 us in runs3/5/6 (scalar lrintf loop,
~10 ns/elem). Quantize-once saves 3/layer = ~31 us/layer;
against s481-rate layer time 13.63 Melem / ~14 Gelem/s ~=
0.97 ms, that is ~3.2% of decode layer time — at/above H4's top.
Vectorising quantize (or fusing norm+quantize) is a bigger
lever than dispatch shape; per-tensor requantize in a real
Q5_K_M integration would silently cost that ~3%.

Integration recipe for shipped engine (Jon promotion, not done):
`type_block` add `13 => (256,176)`; `expect_tensor` matvec arm
allow 13; `Weight` gets Q5 rep_kind/fn resolved once (this
probe's table); activation q8 quantized once per distinct input
and shared across q/k/v and gate/up; gate on real Q5_K_M file
when download authorised. Prefill matmat is s439, separate.

## Hypotheses checked

| # | predicted | measured [VM t1] | verdict |
|---|---|---|---|
| 1 | dispatch + quantize-once bit-identical | memcmp identical, 5 shapes + 7 layer tensors, 6/6 runs | held |
| 2 | gateup dispatch paired 0.99-1.01 | no clean run (absolutes collapsed 1.3-2.2 vs ~14 expected; ratios 0.45-1.49) | inconclusive — contention; rerun quiet |
| 3 | small 256x1024 resolved/direct >=0.97 | sane runs 1.0123/0.9982/0.9877 | held on sane-absolute runs |
| 4 | quantize-once paired 1.005-1.03, layer 0.7-1.1ms | paired contaminated (0.545-1.297); attribution 3x10.3us saved vs ~0.97ms predicted layer = ~3.2% | inconclusive paired; attribution suggests top-of/above range — scalar lrintf quantize is expensive |
| 5 | distinct reject rcs, no partial write | all 9 rejects + no-partial-write ok, 6/6 runs | held |
| 6 | vpdpbusd 0 | 0 (vpmaddubsw 64) | held |

Belief updates: (a) Q5 integration layer is exact and
reject-safe as designed; dispatch overhead is not the risk
(<=~2% at small shape, ns vs us). (b) Activation quantize
reuse is worth ~3%/layer and quantize itself (scalar lrintf,
10us/1024) is a decode lever in its own right for any
q8-activation kernel, Q4/Q6 included. (c) Speed rows on this
VM during parallel waves cannot settle 1%-class effects even
with fine interleaving — quiet-window rerun needed for H2/H4
paired numbers; exactness/reject gates are unaffected.
