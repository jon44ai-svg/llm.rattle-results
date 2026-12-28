# bench-s495-gateup-decode — fusion gate-up decode candidate (s495)

Shipped engine `engine-v19-kvauto` (default `--kv f32`, default
`--prefill repack --chunk 128`), Qwen3-0.6B Q4_K_M
(H=1024 L=28 I=3072), pp128 ids, [VM t1] `taskset -c 3`,
7 rounds rotation-interleaved, gen48 bench + gen128 exactness
per arm. Disjoint from s465 (prefill gate+up matmat), s496
(swiglu/quant epilogue — the silu loop here is untouched), and
s413/s414 decode2 kernel candidate (not stacked; base is shipped
kvauto only, so any verdict applies to the shipped engine).

Context: s144 (`engine-v18-fusedgateup`, on v17) fused decode
gate+up per (64-row group, block), bit-identical, paired decode
0.972 [0.642-1.146] under severe contention (prefill control
0.957) — no demonstrated gain, verdict "revisit on a quiet VM,
paired, >=7 rounds; expected effect <=1% decode either way".
Ceiling analysis there still holds on kvauto: `rmsnorm_quant_fused`
quantizes hn once into `acts` (4 Q8K blocks), gate/up each stream
~1.87 MB/layer repacked Q4 (48 groups x 4 blocks x 9728 B);
redundant traffic is only re-reading acts (~1.2 KiB/layer, 0.03%
of the gate+up stream, L1-resident). Fusion cannot save quantize,
weight bytes, or the swiglu pass. Only levers: two weight streams
in flight (prefetch/ILP) and shared act splat/bsums loads, paid
for with accumulator/register pressure. mv_gate+mv_up were
12.23%+12.49% of decode (profile2, v11 shares, same kernel
family), so even a 4% kernel gain is ~1% decode.

Arms (`transform.py`, anchor-asserted, from shipped source):
- `ship`: unmodified shipped source.
- `pair`: s144 granularity ported to kvauto. Per (rg, b):
  `q4_sm_nib64` + identical f32 epilogue for gate, then up,
  sharing `acts[b]`; 4 f32 output accumulator vectors live.
- `pairj`: new finer granularity, untested by s144. One fused
  kernel interleaves gate/up *inside* the sub-block loop: per
  (rg, b, j) both reps' i16 accumulators (8 sets: ae/be/ao/bo x
  gate/up) advance over the same k steps sharing each
  `act.qs[...]` splat and the bsums splat; per-j scale/min
  epilogue per rep in shipped order. Integer sums and f32
  epilogue association per output are unchanged.
- Both dispatch only when gate/up are both repacked Q4
  (`rep_kind==1`) of identical shape; otherwise the exact two
  shipped `matvec_q_rep` calls (Q6/fallback models unchanged;
  that fallback is not exercised by Q4_K_M gate/up here).

## Hypotheses

Written before any s495 build/run (Jon rule 12), 2026-12-28
~04:19 IST, loadavg 1m 5.48 (wave21 siblings running, so this
window is contended like s144's; H4/H6 are the guards):

- H1 exact [VM t1]: pp128/gen128 gen_sha `6f9867799d6f`
  (shipped pin) for ship/pair/pairj, and one identical gen48
  sha across all 21 bench runs. Why: per-output integer S/M
  sums, b-ascending f32 epilogue association, quantize and
  swiglu are unchanged; only which rows share an act load and
  the interleave order of two independent streams change.
- H2 pair speed [VM t1]: paired decode pair/ship median
  0.99-1.01. Why: s144's 0.03%-traffic ceiling; two-stream
  prefetch upside and stream-switching downside are both
  second-order at 1.87 MB/stream/layer, and s144 measured
  inside its own control noise.
- H3 pairj speed [VM t1]: paired decode pairj/ship median
  0.96-1.00, i.e. neutral-to-loss, and <= pair. Why: sharing
  act splats saves only broadcast loads (already L1/register
  cheap), while 8 live i16 accumulator sets + 8 f32/i32 epilogue
  vectors invite spills — the same accumulator-pressure class
  that made s459 n8 (0.9025 paired pp) and s465 inner lose.
- H4 prefill control [VM t1]: paired pp medians for pair/ship
  and pairj/ship within 0.97-1.03. Why: prefill code untouched;
  outside this band the window indicts itself and decode
  medians are inconclusive (s144/s465 precedent).
- H5 build [VM t1]: each binary builds unproved -O3 with
  exactly the one known `attn_head_prefill_simd_f16` simplify
  note, no new note for either pair kernel. Why: pair mirrors
  shipped epilogue; pairj mirrors q4_sm_nib64 body. (A new
  simplify note on pairj would itself explain a larger H3 loss.)
- H6 load [VM t1]: if loadavg 1m >= 2.0 during rounds,
  absolutes are steal-affected and only paired same-round
  ratios are quoted; if paired ranges span the H2/H3 bands,
  speed verdicts are inconclusive and a quiet rerun is owed
  before any integration (promotion is Jon's call regardless).

## Hypotheses checked

Run 04:20-04:36 IST 2026-12-28 [VM t1], 24/24 rc=0 (3 exact +
21 bench). Wave21 siblings saturated the VM: loadavg 1m
0.78-9.15 before bench runs, absolutes ~6-7x steal-depressed
(ship pp median 8.35 vs ~65.75 quiet-era [VM t1], decode 4.70
vs ~30). Medians [VM t1 contended] pp/tg tok/s: ship 8.35/4.70,
pair 8.17/3.57, pairj 8.05/4.19. Peak HWM median KiB: ship
495,584, pair 495,600, pairj 495,604 (no scratch, as designed).
Builds 16/18/19 s, 870,016 / 890,640 / 894,768 B.

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 | gen128 `6f9867799d6f` all arms; one gen48 sha | exactly that: 3/3 gen128 pin, 21/21 bench `bb4b1ca1e452` | held | both granularities bit-identical on shipped kvauto; exactness gate reusable for a quiet rerun |
| H2 | pair/ship decode paired median 0.99-1.01 | 0.7723, paired [0.503-0.858] | inconclusive | prefill control failed (H4) by more than the effect size; no speed claim either way |
| H3 | pairj/ship decode 0.96-1.00 and <= pair | 0.8605, paired [0.799-1.157]; pairj > pair in 6/7 rounds | inconclusive, direction vs prediction | finer granularity did not lose to pair here, but control noise (H4) swamps the band; accumulator-pressure prediction neither confirmed nor refuted |
| H4 | pp paired medians 0.97-1.03 | pair 0.7448 [0.654-0.999], pairj 0.8462 [0.796-1.364] | failed | window indicts itself exactly as pre-registered; decode medians unquotable as effects |
| H5 | one known simplify note per binary | exactly `attn_head_prefill_simd_f16` in ship/pair/pairj (`build.log`) | held | no simplify cliff in either pair kernel |
| H6 | load >=2.0 => paired only, quiet rerun owed if ranges span bands | loadavg 1m to 9.15; ranges span H2/H3 bands and control | held | quote paired medians/ranges only; speed verdict deferred |

Exploratory only (not pre-registered, no claim): per-round
decode/control ratio-of-ratios medians pair 0.8358, pairj
0.9299 — no hidden win behind the control failure.

Verdict: do not integrate either variant on this evidence.
Exactness is settled for both granularities on the shipped
engine (pair = s144 port, pairj = new j-level interleave);
speed is not, third contended window in a row for this lever
(s144, s465, s495). Owed quiet follow-up: rerun `bench.py 7`
unchanged at loadavg 1m <1.5 [VM t1] and judge pair/pairj
decode against H2/H3 with H4 as gate; if both land <=1.00
there, gate+up decode fusion is closed at both granularities
and the remaining FFN lever is the swiglu epilogue (s496),
not matvec pairing. Promotion/integration is Jon's call
regardless. Evidence: `results.json`, `summary.txt`, `run.log`,
`build.log` in this dir; binaries in `/tmp/s495` (local only).
