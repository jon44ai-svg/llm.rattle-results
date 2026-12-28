# loader-mmap-s530 — loader mmap design + price (s530)

Row s530: "Loader mmap design price". Disjoint dir, no engine edit,
no promotion, no downloads. Question: what would a file-mmap load
mode buy llm.rattle, what does it cost to build (incl. proof/trusted
base), and is it worth it vs the two shipped modes?

## Where mmap could even plug in (source inventory)

Shipped `engine-v19-kvauto/engine.rt`, Qwen3-0.6B Q4_K_M
(file 396,705,472 B, data section 390,753,280 B at
`data_start=5,952,192`, `data_start%4096=704`, `%32=0`):

- `--prefill repack` (default): streams tensors via `read_exact_at`
  row-groups, repacks into anonymous store (457,668,608 B), drops
  each original. Peak HWM 513,424 KiB, pp128 baseline (s452 [VM t1]).
- `--prefill orig-drop`: `Vec<u8,Mapped>` anon arena, `resize(0)`
  zero-fill, one `read_exact_at` of the whole data section, repack
  from arena, keep arena through first prefill (orig-layout matmat,
  paired pp128 x1.1229 vs repack), drop before decode. Peak HWM
  872,936 KiB = +359,516 KiB paired (s452 [VM t1]). Decode never
  touches originals in either mode — it streams the repacked store.
- No file mmap exists: engine grep = only anonymous `mapped::Mapped`;
  Open Rattle std/core has no fd-backed mapping (loader/gguf/DESIGN.md
  §2-3, loader/gguf-arena/DESIGN.md §1, perf-madvise integration sketch
  rechecked 2026-12-27: `map_pages/unmap_pages` intrinsics are
  anonymous-only, no madvise surface either).

So mmap has exactly two candidate roles, priced separately:
(R1) replace the orig-drop arena (map file, repack+prefill from the
mapping, munmap before decode); (R2) skip repack and decode from the
mapping (llama.cpp shape) — but that abandons the repacked layout
decode speed rests on, so R2 is priced as a design rejection unless
the micro says otherwise. R1 is the live candidate.

Prior price points: perf-madvise (s157) cold load mmap+touch
x0.949/x0.949 vs plain pread, MAP_POPULATE x0.966/x0.964, warm
file-mmap stream advice ratios x1.00±0.03 [VM t1, contended];
s452 orig-drop load_s paired 1.854x repack under contention
(inconclusive, arena zero+pread under memory pressure suspected).

## Method (planned)

`micro.c`, one fresh process per sample (clean RSS/HWM/faults),
`taskset -c 3` [VM t1], warm page cache only (no fadvise eviction —
siblings are using this VM/model; cold is already priced by s157),
5 rounds, arm order rotated per round, paired per-round ratios:

- `pread_zero` = shipped orig-drop load shape: anon mmap RW,
  memset 0 (the `resize(data_len,0)`), pread data section.
- `pread_nozero` = same minus memset (isolates zero-fill price;
  not expressible safely in Rattle today — Vec resize zeroes).
- `mmap_touch` = `mmap(PROT_READ, MAP_PRIVATE)` whole file, stream
  checksum over data section (repack/prefill would touch ~all of it).
- `mmap_populate` = same + `MAP_POPULATE`, then stream.
- `mmap_lazy` = map only, touch first header page, no data stream
  (the R2/lazy-start floor; checksum over header page only).

Per sample: t_map/alloc, t_load (memset+pread / stream / populate),
t_stream2 (second full stream, decode-like re-read), checksum,
VmRSS/VmHWM, minor faults (getrusage), smaps_rollup Pss/Private/
Shared after load, RSS after munmap/drop. Checksum must match across
full-data arms (same bytes).

## Hypotheses

Written and committed before any s530 build/run [VM t1]:

- H1 identity [VM t1]: checksum identical across pread_zero,
  pread_nozero, mmap_touch, mmap_populate (same data-section bytes);
  mmap_lazy checksum differs (header page only) by construction.
- H2 warm load time [VM t1]: paired t_load mmap_touch/pread_zero
  median 0.35-0.90. Why: pread_zero writes 391 MB twice (memset +
  copy-in) and faults anon pages RW; mmap_touch faults ~95k
  file pages read-only from page cache, no copy. Fault-in cost is
  the floor that keeps it from being ~0. If ratio >= 1.0, mmap
  buys no load time warm and R1 rests on RSS/reclaim only.
- H3 zero-fill price [VM t1]: paired t_load pread_nozero/pread_zero
  median 0.55-0.90 — memset+extra fault pass is a real slice of
  orig-drop load, removable without mmap if Rattle gains an
  uninitialised-fill API. If ~1.0, zero-fill is free (kernel zero
  pages + pread overwrite coalesce) and s452's load_s gap is
  contention/swap, not mechanism.
- H4 RSS shape [VM t1]: after load, VmRSS mmap_touch within
  0.85-1.10x pread_zero (both ~391 MB resident — mmap does NOT
  lower VmHWM once touched), but Private (anon) mmap_touch
  < 20,000 KiB vs pread_zero > 350,000 KiB, Shared/file-backed
  the mirror. Pss similar while sole mapper. The win is
  reclaimability/shared page cache under memory pressure (phone,
  multi-process), not the HWM number. mmap_lazy RSS < 30,000 KiB
  (lazy floor; only reachable in R2/no-repack designs).
- H5 re-stream [VM t1]: paired t_stream2 mmap_touch/pread_zero
  median 0.92-1.08. Why: both fully resident, same DRAM stream;
  s157 warm file-mmap vs anon advice ratios were x1.00±0.03.
  If mmap re-stream is >8% slower, orig-layout prefill from a
  mapping would give back part of its +12% pp edge — R1 gate.
- H6 drop [VM t1]: RSS after munmap within 15,000 KiB of process
  baseline for every arm (arena drop already proven in s452 end
  RSS; mmap must match), t_drop mmap <= pread_zero (no anon page
  teardown accounting beyond VMA removal — weak prediction,
  either order acceptable if both < 50 ms).
- H7 alignment [VM t1]: mapping base page-aligned, data section
  at +5,952,192 (%4096=704, %32=0) so tensor/block pointers are
  32-aligned exactly as in the arena (arena base page + 32-aligned
  offsets) — no kernel alignment regression, but also no
  page-aligned tensor starts; a design must not assume
  `data_start % 4096 == 0` (it is 704 on the shipped model).
- H8 contention [VM t1]: loadavg 1m was 16.67 at writing (wave28
  siblings); absolutes steal-affected, only paired ratios +
  RSS/fault counts quoted. Fault counts are load-invariant and
  are the mechanistic check on H2/H3.

## Hypotheses checked

Run 2026-12-28 ~05:10 IST, hypotheses commit `0caac37`, 5 rounds x
5 arms rotated, `taskset -c 3` [VM t1], warm cache, loadavg 1m
13.6-16.1 throughout (wave28 siblings; absolutes steal-affected,
paired ratios + RSS/faults are the conclusions). `run.log`,
`results.json`. Medians [VM t1]: t_load pread_zero 6.19 s /
pread_nozero 0.487 / mmap_touch 0.649 / mmap_populate 0.199
(+t_map 0.099) / mmap_lazy ~0; RSS all full arms ~383,300 KiB
(populate 389,056 = header pages too, whole-file populate);
minflt pread arms 95,53x, mmap arms ~6,09x (fault-around/readahead
maps ~16 pages per fault), lazy 134.

| # | predicted | measured [VM t1] | verdict | changes |
|---|---|---|---|---|
| H1 | one checksum full arms | `daee9768eea90532` 20/20, lazy differs | held | same bytes all paths |
| H2 | mmap_touch/pread_zero t_load 0.35-0.90 | paired **0.1126** (0.063-0.197) | held, stronger, confounded | most of the gap is H3 zero-fill thrash, not mmap magic: mmap_touch/pread_nozero paired **1.2507** (mmap touch SLOWER than no-zero pread warm); mmap_populate total (map+load)/pread_nozero **0.586**, /mmap_touch 0.4686 — populate is the only mmap arm that beats best pread |
| H3 | pread_nozero/pread_zero 0.55-0.90 | paired **0.0893** (0.050-0.517), minflt identical 95,53x both | held, much stronger | `resize(data_len,0)` zero-fill is the orig-drop load tax under memory pressure: same fault count, cost is anon allocation/reclaim + 391 MB memset writes before pread overwrites. Contention amplifies (loadavg ~15, RAM-thrashing siblings) but direction/mechanism is real and matches s452 load_s 1.854x anomaly. Cheapest fix in this whole design space — see Price |
| H4 | RSS mmap ~pread, Private mmap <20k KiB vs pread >350k, lazy <30k | RSS paired 0.9999 (~383,300 KiB both, HWM identical); Private mmap_touch median 58,564 KiB (rounds 1-2) rising to 205,640 (rounds 4-5, sole-mapper Private_Clean accounting) vs pread 381,712; Pss 207,312 vs 381,788; lazy RSS 1,724 KiB | RSS/lazy held; Private bound failed | mmap does NOT lower VmHWM once touched — quote that plainly. Win is private-anon 382 MB -> file-backed reclaimable pages (evictable without swap, shared page cache across processes); Pss roughly halves while siblings share the file. Matters on phone / bigger models / multi-process, invisible in HWM |
| H5 | stream2 mmap/pread 0.92-1.08 | paired **1.3128** (0.699-2.210, 4/5 rounds >=1.28) | failed as measured, mechanism inconclusive | contradicts s157 warm-stream null (x1.00±0.03); candidates: file pages evicted/re-faulted under sibling RAM pressure (anon private pages are stickier), TLB (no file THP here), order aliasing. If real at even half size, orig-layout prefill from a mapping returns ~half its +12% pp edge. Quiet-VM micro rerun is a hard gate before any R1 build |
| H6 | rss_after baseline all arms; drop mmap <= pread | rss_after 1,584-1,748 KiB all; t_drop medians mmap 0.100 / pread_zero 0.107 s | held (drop <50 ms sub-prediction failed under contention, both arms) | munmap drop == arena drop; no RSS leak shape |
| H7 | 32-aligned tensors, data_start%4096=704 | base%32=0 all arms; data_start 5,952,192 %32=0 %4096=704 | held | map whole file (or page-align offset down); never assume page-aligned data_start |
| H8 | loadavg >2, paired only | 13.6-16.1 all 25 samples | held | absolutes not quotable; fault/RSS numbers are load-invariant and carry H3/H4 |

## Design (if built) — R1 orig-mmap, R2 rejected

R2 (decode from mapping, skip repack): **rejected**. Decode speed
rests on the repacked layout; lazy RSS 1.7 MB is only reachable by
abandoning it, and H5 says file-backed re-stream may be slower, not
faster. llama.cpp's shape is not our shape.

R1 (replace orig-drop arena with mapping, munmap after prefill):

- Upstream (the real cost): Open Rattle has no fd-backed mapping.
  Needs a new core intrinsic beside `map_pages/unmap_pages`
  (`library/core/src/operations.rt`) or an `os::linux` mmap wrapper
  + logic signature + spec — trusted-base-adjacent. Soundness
  story is the hard part, not the syscall: a `&[u8]` over
  MAP_PRIVATE file pages is **not a stable snapshot** (another
  writer's changes are visible until COW, and we never write),
  and truncation turns a later fault into SIGBUS, not `Err`.
  A proved parser contract ("spans within file_len") does not
  survive either fact without extra assumptions (file immutable
  + untruncated for the mapping's life) stated in the spec.
  Containment: mmap lives only in the unproved engine IO shell
  (same partial boundary as `File::open` today); proved crates
  keep taking owned `&[u8]`. Header parse + repack copy out of
  the mapping (snapshot at copy time); only orig-layout prefill
  reads the mapping directly, and gen identity there is an
  engine gate (gen_sha), not a proof.
- API shape: `MappedFile { ptr, len, fd }`, `open(path) ->
  io::Result<MappedFile>` (fstat size, mmap PROT_READ
  MAP_PRIVATE whole file), `Deref<Target=[u8]>`, no `&mut`,
  Drop = munmap + close. Populate only the data range
  (`MADV_POPULATE_READ` on `[data_start, file_len)` page-rounded,
  or MAP_POPULATE whole-file at +5.8 MB header RSS measured) —
  populate is the arm that actually won load (H2). No
  SEQUENTIAL/WILLNEED (s157 null). Keep fd open for mapping life.
- Engine: `--prefill orig-drop` internals swap arena
  `Vec<u8,Mapped>` for `&mapping[data_start..]`; `arena_slice`
  and repack/prefill kernels unchanged (32-alignment holds, H7);
  drop point unchanged (before decode). ~30-60 engine lines once
  the std type exists. Failure-mode change to document: file
  truncated mid-run = SIGBUS crash vs today's clean read error;
  acceptable only with the immutable-model assumption explicit.
- Android/Termux: mmap is native there; phone is where the
  reclaimable-pages win (H4) is worth most. Windows: no mmap —
  engine is Linux-shaped already, but a port would need the
  pread path kept as fallback, so orig-drop code never deletes.

## Price

| option | build cost | measured buy [VM t1] | risk |
|---|---|---|---|
| A. Kill zero-fill only (uninit-fill / read-into-spare-capacity API in Rattle, engine resize swap) | small: one std API + ~5 engine lines; no trusted-base/soundness change (bytes still owned snapshot) | t_load paired x0.089 vs shipped shape under pressure (H3); even discounting contention heavily, removes 391 MB memset + anon pre-touch from every orig-drop load; RSS/HWM unchanged | uninit memory API needs its own spec care (never expose uninitialised bytes as `&[u8]` before fill) — standard, bounded |
| B. R1 orig-mmap (upstream intrinsic+spec, MappedFile, engine swap) | large: compiler/std intrinsic, logic signature, spec + soundness review, engine + gates; the only option that expands trusted base | load: populate total x0.586 vs best pread (H2), cold x0.95 vs pread (s157, i.e. cold LOSES); HWM unchanged, private anon 382 MB -> reclaimable file pages, Pss ~x0.54 shared (H4); prefill stream risk x1.31 measured/inconclusive (H5) | SIGBUS/mutation semantics, H5 if real eats prefill edge, proof-story dilution if containment slips |
| C. Do nothing | 0 | orig-drop keeps +12% pp at +359 MiB peak (s452), load tax stays | load_s anomaly (s452) unexplained to users; phone/big-model RAM pressure unaddressed |

## Recommendation

**NO-GO on upstream file-mmap now; GO on A (zero-fill kill) as its
own row.** A captures the dominant measured load cost (H3) at
small, soundness-neutral cost. B's unique buys — reclaimable
pages (H4) and populate load (H2) — are real but second-order at
0.6B on this VM, cold load actually loses (s157), and H5 is an
unresolved threat to the very prefill edge orig-drop exists for.
Revisit B when any trigger fires: (1) a >=1.7B-class model or
phone run where orig-drop peak private RAM is the measured
blocker, (2) quiet-VM load_s shows load is the bottleneck after A,
(3) upstream Rattle adds file mmap for other reasons (then engine
swap is the ~30-60 lines above). Gates before any B build: quiet
rerun of this micro (H5 stream2 + H2/H3 absolutes), then engine
A/B orig-drop vs orig-mmap paired pp128/load_s/HWM/Pss [VM t1]
with gen_sha `6f9867799d6f` identity — promotion still Jon's call.
