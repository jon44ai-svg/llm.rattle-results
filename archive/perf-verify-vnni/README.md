# perf-verify-vnni — s232 VNNI batched verify kernel spike (2026-12-27)

Machine: **VM, AMD EPYC 9D25, single thread `taskset -c 3` [VM t1]**.
**Severe sibling contention throughout** (loadavg starts 0.9–15.1
across runs on a ~1.5-CPU quota; absolutes 6–17× below quiet,
unquotable). Headline is the **same-round paired ratio
c = T_variant / T_rowlane1**, variants interleaved back-to-back
per aggregate shard, order rotated, median of rounds, 5 runs
(`run1.txt`–`run5.txt`; run4/5 are `focus` = 256-bit variants
skipped after runs1–3 settled them).

## Verdict: gate borderline — nibble-packed AVX512-VNNI pooled c(k=4) ≈ 2.17 vs gate ≤ 2.2, not robustly cleared

Gate from s169 DESIGN §4: c(k=4) ≤ 2.2 decode steps, bit-identical
logits vs 5 decode steps. c_step_est = 0.857·c_matvec + 0.143·5
(matvec 85.7% of decode step, profile2; attention/norm/quantize
excluded, as s200), so the gate needs **c_matvec ≤ 1.733** vs the
s200 row-lane decode kernel at N=1 (decode today). Pooled over all
rounds [VM t1 contended]:

| variant | N | rounds | c_matvec pooled median | range | c_step_est | gate |
|---|---:|---:|---:|---|---:|---|
| rowlane1 (s200 decode) | 1 | — | 1.000 | — | 1.000 | baseline |
| vnni256 | 5 | 15 | 3.806 | 2.962–4.430 | 3.977 | FAIL decisive |
| vnni512 (u8 weights) | 5 | 33 | 1.824 | 0.641–2.831 | 2.278 | FAIL |
| **vnni512nib (Q4 nibble)** | 5 | 23 | **1.697** | 0.602–2.153 | **2.169** | **PASS, margin 1.4%** |
| vnni256 | 1 | 15 | 0.871 | 0.584–1.017 | 0.889 | info |
| vnni512 | 1 | 33 | 0.607 | 0.233–0.912 | 0.663 | info |

Per-run nibble medians straddle the gate (run3 c_step 2.192 PASS,
run4 2.224 FAIL, run5 2.090 PASS), so this is **not a robust
clear**: a quiet-VM paired re-bench (bench-quiet discipline) is
the decisive owed measurement before any integration claim.
Note: run4's printed gate line is invalid (focus-mode bug picked
a skipped variant; fixed in run5) — its round medians are valid
and are what the pooled table uses.

Vs s200 row-lane batching c_matvec(N=5) ≈ 4.12 / c_step ≈ 4.2:
the dot-product form roughly halves verify cost, as s200
predicted it must. But see "the denominator moves" below.

## What was built

`verify_vnni.c` — one decode step's full matvec aggregate
(596.0M elem, s200 shapes/counts: 28× q/k/wo/gate/up Q4,
v/down ½Q4+½Q6, Q6 logits 151936×1024), synthetic weights in
valid ranges, deterministic per-mat seeds.

Kernel: **lane = row**. Verify repack `W[g16][block][gc][lane16][4k]`
(gc = k-chunk of 4); one weight vector load is dotted via
`vpdpbusd` against N=5 token activation vectors (q 4B broadcast
across lanes, precomputed). Accumulator lanes are 16 rows, so the
scale/min epilogue is vectorized across rows with no horizontal
fold: integer `S = Σ_j scale_j·acc_j`, `M = Σ_j min_j·bsum_j`
(Q4), then per 256-block `out += ad·(d·S − dmin·M)` (Q4) /
`ad·(d·T)` (Q6) — engine-v17/s200 arithmetic order exactly.
Q6 stored `u=c+32`, correction `−32·bsum16` folded into the
integer epilogue. Variants:

- **vnni512nib**: Q4 weights nibble-packed in the lane layout
  (byte = `u[k] | u[k+4]<<4`), expanded lo/hi on the fly, shared
  across 5 tokens. Total layout **457.7 MB — byte-identical in
  size to the row-lane decode repack** (Q6 stays u8).
- vnni512: unpacked u8 weights, 648.5 MB layout.
- vnni256: 8-row ymm form, 3+2 token split (16-ymm register
  file). Fails decisively: epilogue cost per row doubles vs
  16-row lanes and weight loads repeat per token split. The
  512 form wins here despite s133's streaming-dot result
  (AVX512-VNNI 0.47× of 256) because this kernel is
  epilogue/register-file bound, not pure-dot bound — dispatch
  really is per-kernel measured, per s133's own conclusion.

Exactness (every run): scalar-oracle bitwise match on Q4
128×512 + Q6 64×512, all 5 tokens, all variants (`bad=0`);
aggregate bitwise match vs 5 row-lane decode steps, all mats,
all tokens, u8 and nibble forms. Arithmetic form is verify-safe
(gen_sha identity preservable in principle).

Excluded costs, stated: repack/build (one-time at load, as decode
repack is; but keeping both decode + verify layouts costs
+457.7 MB unless one layout serves both), activation broadcast
prep (est. <1%: ~0.36M vector stores vs ~200M+ instr), attention
per verify position (in the 0.143·N term of c_step_est).

Bench protocol note: VM RAM was shared with sibling workers, so
the aggregate is sharded in halves (counts halved, logits rows
halved) to hold both layouts per shard (~553–648 MB) and
interleave variants back-to-back; times summed over shards.
Same repeat-count structure as s200 (small mats repeat, logits
streams).

## The denominator moves (read before speculating)

The gate denominator is decode **today**. The same kernel at
N=1 is a faster decode: vnni512 c_matvec 0.607 pooled,
c_step_est 0.663 vs current decode. Against that decode, verify
costs 2.169/0.663 ≈ **3.3 new decode steps**, not 2.17. Any
speculation math must use same-generation decode on both sides;
adopting VNNI decode raises the speculation bar even as it
lowers absolute verify time. And s169's acceptance gate still
fails independently: prompt-lookup yield ≈1.20 tok/round pooled
needs yield > c ≈ 2.17 even vs old decode — speculation stays
NO-GO for prompt-lookup; only a real draft model (yield
unmeasured, download-gated) could reopen it.

## Recommendation

1. **Do not integrate yet.** Gate is borderline under severe
   contention; first owed step is a quiet paired re-bench of
   vnni512nib vs rowlane1 (and vs vnni512 N=1) with bench-quiet.
2. If quiet c_step ≤ 2.2 confirms, integration still needs:
   AVX512-VNNI reachable from the engine (Rattle intrinsic =
   upstream ask, cf. docs/upstream/03-mixed-verdict-linking.md;
   or foreign-C trust decision — Jon's call, not done here),
   runtime dispatch (512 path is x86-server-specific; 256 and
   ARM/phone forms do not pass), repack memory decision, and
   end-to-end gen_sha identity.
3. The N=1 result (0.607 c_matvec pooled, contended) is itself a
   decode-kernel candidate worth a quiet bench on its own merits,
   independent of speculation.

## Reproduce

```bash
bash build.sh && taskset -c 3 ./verify_vnni 5        # all variants
bash build.sh && taskset -c 3 ./verify_vnni 9 focus  # 512 variants only
```

Files: `verify_vnni.c`, `build.sh`, `run1.txt`–`run5.txt`.

## s302 quiet rerun (2026-12-27 evening) [VM t1]

Two `9 focus` runs (`run6.txt`, `run7.txt`), loadavg_start
1.77/1.61 falling to 1.61/1.40, MemAvailable ~730 MB; absolutes
stable (rowlane1 med 32.1/32.4 ms vs 6–17× throttled in s232),
oracle + aggregate bitwise bad=0 both runs.

| variant | run6 c_matvec | run7 c_matvec | c_step_est |
|---|---:|---:|---:|
| vnni512nib N=5 | 1.703 [1.494–2.302] | 1.706 [1.688–1.820] | **2.174 / 2.177 PASS** |
| vnni512 N=5 | 1.881 | 1.901 | 2.327 / 2.344 FAIL |
| vnni512 N=1 | 0.606 | 0.614 | 0.662 / 0.669 |

Gate ≤2.2 now **reproducibly cleared, margin ~1.1%** — thin but
consistent across quiet runs (s232 pooled 2.169 agrees). This
closes the owed quiet measurement; it does not make speculation
pay: prompt-lookup yield ~1.20 < c 2.17 (s303 re-price), and
vnni512 N=1 at c_matvec ~0.61 is the bigger prize — a decode
kernel ~1.64× the row-lane matvec, gated on Rattle AVX512-VNNI
reachability / foreign-C trust (Jon) + dispatch. If N=1 lands,
verify c vs new decode ≈ 2.17/0.66 ≈ 3.3 and speculation
re-gates against that denominator.
