# audit-false-sharing-s491 — thread false-sharing audit, pool (s491, 2026-12-28)

Audit only; shipped `engine-v19-kvauto` and candidate
`engine-v19-kvauto-threaded` untouched, nothing integrated, no
promotion (Jon's call). Disjoint dir on `quill/s491`. No
downloads, no VNNI, no Qwen 3.5/3.8/4, no bench (VM quota makes
t2/t4 timing unusable for sub-us line effects; exact static
arithmetic only, 64 B lines).

Scope: delta re-audit vs s140 `docs/FALSE-SHARING-AUDIT.md`
(which audited `engine-threaded2` + v19-strict buffers). The
pool that would actually ship is now in
`archive/engine-v19-kvauto-threaded/engine.rt` (kinds 0-9, incl. rep
prefill 7/8 and argmax 9, neither in s140's pool). Question:
which FS-1..FS-10 findings carry over, which were fixed, and
what new sharing did kinds 7-9 / the kvauto base introduce?

## Hypotheses (written before runs, rule 12)

- H1 (Pool layout carries over): candidate `Pool` is still
  `repr(Rust)` with no `align(64)`/`CachePadded`, same field
  order/pads as threaded2 up to `chunk`, so FS-1 (layout not
  a contract), FS-2 (parked/main_parked/descriptor line
  grouping) and FS-3 (`done` contended RMW, ~0.1 us/worker/
  dispatch) all still hold verbatim; source-order
  `done - generation = 64` B. Why: header/Pool read pre-run.
- H2 (new: argmax slots false-share): `argmax_slots:
  [AtomicU64; 8]` (kind 9, absent in s140) puts every
  worker's result slot in one 64 B span at source offset
  264..328, i.e. sharing a line with descriptor `chunk`
  (256..264) for slots 0-6 and with the Mutex region for
  slot 7 at base%64=0. Each of n threads stores its slot
  once per decode token: n exclusive-line handoffs/token,
  bounded ~0.4 us at t4 vs ~33 ms normed step [VM t1]
  (<0.01%) — real false sharing, negligible cost, fix is
  padding/moving, not urgent. Why: slots are 8 B apart by
  construction; kind 9 runs once/token, not per matvec.
- H3 (unit boundaries): every kind except kind 2 has unit
  byte size a multiple of 64 B (k0 64 rows=256 B, k1/k8/k9
  32 rows=128 B out/slot-group, k3 n4 >=512 B, k4/k6 tlane
  row >=128 B at t_count%32==0, k5 n8, k7 64 rows), so
  boundaries are line-aligned from base; kind 2 (orig rows,
  unit=4 B) still has no `chunk % 16 == 0` guarantee in
  code — Qwen3-0.6B shapes (1024/2048/3072/151936) at t2/t4
  happen to give chunk%16==0, arbitrary metadata shapes
  need not. Output/KV bases are still plain `vec!` (no 64 B
  alignment helper), so FS-4/FS-5/FS-8 base caveat stands.
- H4 (fixed / clean areas): FS-6 tlane `vec!` scratch is
  fixed in the kvauto base (stack `[i32; 128]`), per-worker
  scratch stays stack-private, read-only inputs stay clean
  (FS-7), `--load-threads` group fill unchanged (FS-9,
  group bytes multiples of 64 B, Q4 parity pairs in one
  thread), KV still serial (FS-8 today-case).
- H5 (gate is stale): `tools/check_threadpool_audit.py`
  pins `engine-threaded2` + `engine-v19-full-combine-strict`
  only, so it passes while saying nothing about the
  candidate pool (argmax_slots, kinds 7-9 unpinned) — drift
  risk, not a speed finding.
- H6 (no other new sharing): inventory of atomic writes in
  pool fns shows the only per-worker-written shared locations
  are `done`, `parked`, and `argmax_slots[idx]`; descriptor
  is main-write/worker-read (true sharing, one line group
  per dispatch), stats are main-only `fetch_add` after the
  barrier. Why: pool fns read pre-run; scan will confirm.

## Delta table vs s140 (candidate engine-v19-kvauto-threaded)

| s140 | status in candidate | evidence |
|---|---|---|
| FS-1 repr(Rust), no align | **unchanged** | no `#[repr]`, no CachePadded; offsets 0..328 source order |
| FS-2 parked/descriptor lines | **unchanged** | shutdown/parked/main_parked 152..176, descriptor 176..264 |
| FS-3 done RMW | **unchanged** | 1 SeqCst fetch_add/worker/dispatch, main spins |
| FS-4 decode out boundary | **unchanged** | k0 256 B / k1 128 B units; k2 rows unit 4 B, no chunk%16 guard; plain `vec!` bases |
| FS-5 prefill out_c | **unchanged, kinds 7/8 clean** | k7 8192 B / k8 4096 B min unit (t=32); base still unaligned |
| FS-6 scratch / tlane vec! | **fixed** | `s_arr`/`m_arr`/`t_arr` stack `[i32; 128]`, no `vec![0i32; t_count]` |
| FS-7 read-only inputs | **unchanged clean** | incl. kind9 bias read-only |
| FS-8 KV base | **unchanged** | pool never touches kcache/vcache; serial writes |
| FS-9 load-threads fill | **unchanged** | thread::scope + group_range, group bytes 64 B multiples |
| FS-10 mutex/stats line | **unchanged + worse neighbour** | argmax_slots now sits between descriptor and Mutexes |
| **FS-11 (new) argmax_slots** | **new false sharing** | slots 264..328; base%64=0/16: lines 4-5, slots 0-6 share line 4 with `chunk`; n stores/token |

## Hypotheses checked

- H1: **held.** Field order/offsets exactly as predicted
  (generation 24, done 88, delta 64, different lines at any
  base); FS-1/2/3 carry over verbatim. Fix unchanged:
  `#[repr(C, align(64))]` + one line per hot group, when the
  pool is integrated (not done here, disjoint audit).
- H2: **held.** `argmax_slots` is the one genuinely new
  false-sharing site since s140: 8 slots in 64 B at
  264..328, sharing the `chunk` descriptor line (slots 0-6
  at base%64=0 and 16). Cost bound as predicted: n slot
  stores once per token (1 kind-9 dispatch/token, units=
  rows/32) => <=~0.4 us/token at t4, <0.01% of step —
  negligible today, but it also invalidates the descriptor
  line workers just read `chunk` from, and slot 7 neighbours
  the Mutex region. Cheap fix at integration: pad each slot
  to 64 B (`[[AtomicU64; 8]; 8]`-style or CachePadded) or
  move slots after stats with padding; do not ship the
  packed array into a t8 pool where 8 stores/token still
  cost little but the pattern invites copy-paste per-matvec.
  Adjacent non-FS observation: empty-chunk workers return
  before storing their slot and main reduces over all n
  slots — only reachable with `--min-bytes` lowered + tiny
  vocab (default 1.5 MB gate + units=rows/32 makes it
  unreachable for real shapes); flag for integration review,
  not an FS finding.
- H3: **held.** All kinds except k2 have 64 B-multiple unit
  bytes (table in run.txt); k2 chunk%16 holds for all
  Qwen3-0.6B row counts at t2/t4 (512/256, 1024/512,
  1536/768, 75968/37984) but is not guarded — rows=1000 t4
  gives chunk=250, boundary byte 1000 (%64=40), one split
  line per boundary. Bases still plain `vec!`, no align
  helper anywhere. Recommendation unchanged from s140:
  64 B-align outputs/KV + kind-2 units of 16 rows, as an
  integration prerequisite, not a measured speed claim.
- H4: **held.** FS-6 tlane heap scratch is gone (stack
  arrays); pool code contains no kcache/vcache reference;
  load fill structure unchanged.
- H5: **held.** `tools/check_threadpool_audit.py` passes
  (ALL PASS, rerun here) but pins only threaded2 + strict;
  `kvauto-threaded` and `argmax_slots` appear nowhere in
  it. At integration, repoint/extend the gate to the shipped
  pool or FS-11-class drift stays invisible.
- H6: **held.** Worker-fn atomic writes = {done, parked}
  only; pool_exec's only indexed slot write is
  argmax_slots; descriptor writes are main-only, stats are
  16 main-only fetch_adds after the done barrier (4 per
  dispatch). No other per-worker shared write exists.

Verdict: **no false-sharing blocker for the threaded
candidate.** s140's findings carry over unchanged except
FS-6 (fixed) and one new negligible site FS-11
(argmax_slots, <0.01%/token bound). The integration-time
fix list is s140's (repr/align Pool, align output/KV bases,
kind-2 16-row units) plus pad argmax slots and repoint the
audit gate at the candidate. `audit.py` rerunnable:
`python3 audit.py` (exit 0, 71 PASS, `run.txt`).
