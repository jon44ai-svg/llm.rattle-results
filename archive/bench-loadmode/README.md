# bench-loadmode — s452 load-time orig-drop vs repack (no mmap mode) RSS + speed [VM t1]

Row s452 (Rank 49): "Load-time orig-drop vs mmap RSS and speed.
orig-drop is fastest prefill at ~873 MiB. Gate: labelled RSS and
pp128, gen_sha unchanged [VM t1], hypotheses first."

## Mode inventory (source, before any run)

Shipped `engine-v19-kvauto/engine.rt` has exactly two load/prefill
modes, `--prefill repack|orig-drop` (usage line 126; bad value
rejects naming `(repack|orig-drop)`). **There is no mmap flag and
no file mmap anywhere in the engine** (grep mmap: no hits;
`use mapped::Mapped` is the anonymous page allocator):

- `repack` (default): streams each tensor from the GGUF with
  `read_exact_at` in row-groups, repacks into anonymous Vecs,
  drops each original after conversion. No resident arena
  (`arena_bytes=0`, repacked store 457,668,608 B).
- `orig-drop`: preads the whole 390,753,280 B data section into a
  page-aligned anonymous `Vec<u8, Mapped>` arena, repacks from it,
  keeps it through the first (batched, orig-layout) prefill, then
  drops it before decode. Peak therefore stacks arena + repack;
  post-prefill RSS should fall back to repack-mode levels, but
  VmHWM retains the peak.
- Auto chunk: orig-drop 64, repack 128 (v8 tuning comment).

So "vs mmap" is answered by inventory: the low-RSS arm that exists
is streamed `repack`, not mmap. A true file-mmap arm would be a
new engine mode (not built here; perf-madvise already measured
cold mmap load x0.95-0.98 vs pread [VM t1], no load win).

## Method (planned)

One binary built from this worktree's `engine-v19-kvauto/engine.rt`
(unproved -O3, same crate list as its build.sh, output /tmp/s452;
transform.py not re-run, engine.rt is the committed source).
Model Qwen3-0.6B Q4_K_M `~/workspace/models/`, pp128 ids from
`engine-v19-kvauto/ids_pp128.txt`, gen128, default `--kv f32`,
`taskset -c 3` [VM t1] (load_threads=1 under affinity), 5 rounds
interleaved, order rotating A/B/C, B/C/A, C/A/B, ...:

- A = `--prefill orig-drop --chunk 64` (fastest shipped config)
- B = `--prefill repack --chunk 128` (default mode, auto chunk)
- C = `--prefill repack --chunk 64` (chunk-confound control:
  separates load-mode effect from chunk effect in A vs B)

Plus one gen32 pair (B then A) for gen identity + RSS at cap160.
Per run: loadavg before/after, wall, `weights` line (load_s,
repack_s, arena/resident bytes), `rss` stages after_load /
after_prefill / end (rss_kb + hwm_kb = VmHWM), timing pp/decode,
gen_sha (sha256 of gen ids, first 12). Headline = paired
per-round ratios, median; absolutes labelled [VM t1].

## Hypotheses

Written and committed before any s452 build/run [VM t1]:

- H1 identity [VM t1]: every gen128 run (A/B/C, 15 runs)
  gen_sha `6f9867799d6f`, fallback=0, rc=0; gen32 A sha == B sha.
  Why: modes differ only in where originals live during
  load/prefill; arithmetic paths are pinned bit-identical
  (fair5 v17 both modes, kvauto README f32 pin).
- H2 peak RSS [VM t1]: VmHWM A 855-890k KiB, B and C 500-535k
  KiB; paired A-B diff 340-375k KiB, ratio A/B 1.63-1.76.
  Why: fair5 v17 medians 872,888 vs 513,912 KiB [VM t1]; kvauto
  adds no resident structure at cap256 (KV f32 same), arena is
  381,596 KiB but repack streaming peak already holds a streamed
  tensor buffer, so diff < arena size.
- H3 pp128 [VM t1]: A 56-72 tok/s, B 48-64 tok/s, paired A/B
  1.07-1.17. Why: fair5 orig/repack 1.124x (64.39 vs 57.29);
  fair6 kvauto orig 65.75 [VM t1]; orig-layout n4 matmat beats
  repack-native prefill, load mode itself is not in pp timing.
- H4 chunk control [VM t1]: paired C/B pp128 0.92-1.02 (chunk128
  at least as good for repack, per v8 comment), so most of the
  A/B pp gap is layout, not chunk. If C/B > 1.02 the chunk
  choice, not the mode, needs revisiting.
- H5 decode [VM t1]: paired A/B and C/B decode ratios both
  0.97-1.03. Why: after arena drop all arms decode from the
  identical repacked store (fair5 orig/repack decode 1.008x).
- H6 load + post-prefill RSS [VM t1]: paired load_s A/B
  0.85-1.15 (whole-arena pread + RAM repack vs streamed preads;
  fair5 load_s 1.36-1.76 s both modes); A after_prefill rss_kb
  within 0.95-1.05x of B end rss_kb (arena actually freed;
  only HWM remembers it). Gen32 HWM within 30k KiB below the
  same mode's gen128 HWM (KV cap160 vs 256 = 96 fewer tokens).
- H7 contention [VM t1]: loadavg 1m may exceed 2.0 with parallel
  workers; if so absolutes are steal-affected and only paired
  ratios + RSS (load-invariant) are quoted as conclusions.

## Hypotheses checked

Run 2026-12-28 01:16-01:22 IST, binary sha256 `a66051f8...`
(870,416 B, one known simplify note), model sha256
`ac2d9771...d524a`, git `9abd063` (hypotheses commit).
**Severe contention**: loadavg 1m 0.77 at first run, 2.33 by
second, 2.9-4.0 thereafter (parallel overnight workers).
Absolutes are ~1/3 of fair6 values and are NOT quotable;
paired per-round medians + RSS are the conclusions [VM t1].

Medians [VM t1] (absolutes steal-affected): A pp128 23.53 /
decode 10.18 tok/s, peak HWM 872,936 KiB; B pp128 20.22 /
decode 11.19, HWM 513,424 KiB; C pp128 17.94 / decode 9.30,
HWM 513,608 KiB. Paired medians [VM t1]: A/B pp128 **1.1229**
(rounds 0.589/1.276/1.179/1.100/1.123; round 1 B ran first
before contention ramped), A/B decode 1.0289, C/B pp128
0.9293, C/B decode 1.0055, A/C pp128 1.269. Peak HWM A-B
paired diff **359,516 KiB** (359,492-359,612), ratio 1.7002.

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 | gen_sha 6f9867799d6f all, gen32 A==B | single sha 15/15 gen128, fallback=0; gen32 both ff4a1374eb22 | held | identity gate passes both modes |
| H2 | HWM A 855-890k, B/C 500-535k KiB, diff 340-375k, ratio 1.63-1.76 | A 872,936, B 513,424, C 513,608 KiB; diff 359,516 KiB, ratio 1.7002 | held | RSS cost of orig-drop is exactly ~351 MiB peak |
| H3 | A 56-72, B 48-64 tok/s; paired A/B pp 1.07-1.17 | absolutes 23.53/20.22 (contention); paired 1.1229 | absolutes failed (H7), paired held | +12.3% pp for orig-drop replicates fair5 1.124x |
| H4 | C/B pp paired 0.92-1.02 | 0.9293, spread 0.449-1.288 | held on median, weak | chunk128 repack default stands; spread too wide to size chunk effect |
| H5 | decode paired 0.97-1.03 both | A/B 1.0289, C/B 1.0055, wide spreads | held on median, weak | no decode cost/benefit by mode, as mechanistically expected |
| H6 | load_s A/B 0.85-1.15; A after_prefill rss 0.95-1.05x B end; gen32 HWM <=30k below gen128 | load_s paired 1.854 (A>C 5/5 rounds, 1.488); A after_prefill 487,020 vs B end 513,424 KiB = 0.949x, but A end rss ~513.9k = B end; gen32 HWM B 495,452 (-17,972), A 872,864 (-72) | load failed/inconclusive under contention+swap pressure; rss narrowly failed as stated, mechanism confirmed at end; gen32 held | orig-drop load may genuinely cost more (391 MB arena zero+pread under memory pressure) — needs a quiet-VM load_s retest before quoting; arena drop itself is real (end RSS equal) |
| H7 | if loadavg >=2 quote paired+RSS only | 1m 2.33-3.98 for 14/15 runs | held | absolutes in summary.txt are not quotable |

## Gate + recommendation

Gate PASS [VM t1]: labelled RSS (HWM A 872,936 vs B 513,424
KiB, diff 359,516 KiB) + pp128 paired ratio 1.1229, gen_sha
unchanged `6f9867799d6f` in all modes.

Tradeoff is clean: orig-drop buys +12.3% prefill [VM t1 paired]
for +351 MiB peak RSS (+70%), decode unchanged, and RSS after
the arena drop is identical to repack — the cost is peak-only,
during load+first prefill. Keep `repack` as the
memory-constrained default; use `orig-drop` where RAM headroom
exists (it is already the fair-bench config). There is no mmap
mode to compare; a file-mmap orig-layout arm could in principle
get orig prefill speed with evictable file-backed pages instead
of anonymous arena, but perf-madvise found cold mmap load
x0.95-0.98 vs pread [VM t1] and the repack store (458 MB anon)
dominates resident memory either way — parked as a possible
future row, not justified by this data alone. Open item: quiet
load_s A/B (H6) — do not quote the 1.85x contended figure.

Files: run.py, run.log, summary.txt, results.json,
run_t1_*.txt (raw, command first line).
