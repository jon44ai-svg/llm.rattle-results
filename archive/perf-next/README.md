# perf-next — Q6_K prefill matmat: n8 tile + vector epilogue (2026-12-27)

Machine/threads: **VM (AMD EPYC 9D64, 4 vCPU), single thread
`taskset -c 1` [VM t1]**, unproved Rattle build (`--unproved -O3`),
real `Qwen3-0.6B-Q4_K_M.gguf`. A fair bench ran in parallel:
loadavg 3.5→1.2 across the session, absolutes in run1–3 depressed
~2×, run4–5 near-quiet (tlane best 21.1–21.6 Gelem/s ≈ profile2's
23.4 solve). **Paired same-round ratio vs tlane is the claim.**
Nothing published, no Colab, nothing edited outside this dir,
engine-v12 untouched.

Run: `bash build.sh && taskset -c 1 ./perf_next
~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf > runN.txt &&
python3 check.py runN.txt` (default = control + vector-epilogue
family, ~15 s; arg2 `all` adds the cliffed scalar-epilogue family,
~70 s). Files: `gen.py` (variant generator), `variants.rt`
(generated), `harness.rt`, `transform.py` (perf-intdot head +
perf-prefill kernels incl. control `matmat_tlane_q6` + variants +
harness, perf-prefill3 recipe), `build.sh`, `check.py`,
`run1–5.txt`, `build*.log`.

## Slice choice

Prefill matmat is 79.89% (profile2); inside it Q4 already has the
named-accumulator n4 tile + vector unpack (engine-v12
`matmat_n4_q4`, ~32.7 GMAC/s) but **Q6 still runs R=1 tlane with
scalar unpack** (~23.4 GMAC/s implied) because perf-prefill's
array-accumulator tlane4/tlane2 Q6 cliffed at 2.5–4.2 Gelem/s and
the named-accumulator follow-up was never done. Q6 = 58.7M of
440.4M MAC/tok (attn_v + ffn_down, 14 layers each) at 23.4 vs
32.7 ⇒ 2.51 ms of 17.86 ms/tok normed = **14.0% of prefill,
17.6% of matmat** — the largest untouched kernel block. Decode Q4
(54% of step) already got its x16-u4 slice in perf-decode2 and is
integrated; prefill Q6 was the bigger remaining lever.

Gate (pre-registered in-session): paired ≥1.25× vs tlane on
ffn_down T=64 (engine chunk) with bit-exact output ⇒ adopt;
expected pp128 58 → ~60–61 (+4–6%).

## Result: `q6_n8v4` paired 1.70–1.87×, bit-exact — gate passed

R=8 row tile, named i16 acc_a/acc_b per row (8+8 split, widen per
16-group, same integer order as tlane), activation load+cast
shared across 8 rows, vector i16-domain unpack (ql nibble | qh
2-bit field <<4, −32, into `wc [[i16;256];8]`, unpack loop over
`i` like Q4 n4), and a **vector f32 epilogue**
`out_vec += (at.d_vec * splat(d)) * t_acc.cast::<f32>()` — same
per-element ops/association as the scalar lane loop, so
bit-identical by construction.

Paired median ratio vs tlane, same round [VM t1]:

| variant | ffn_down T64 r4/r5 | ffn_down T128 r4/r5 | token_embd 16k T64 r4/r5 | best Gelem/s ffn T64 r4/r5 |
|---|---:|---:|---:|---:|
| tlane (control) | 1.00 | 1.00 | 1.00 | 21.1 / 21.3 |
| **n8v4 (adopt)** | **1.87 / 1.76** | **1.83 / 1.70** | 1.48 / 1.43 | **39.7 / 37.6** |
| n8v3 (literal unpack blocks) | 1.61 / 1.77 | 1.60 / 1.68 | 1.31 / 1.76 | 34.0 / 38.2 |
| n4vi3 (R4 + chain interleave) | 1.68 / 1.77 | 1.57 / 1.63 | 1.36 / 2.21 | 36.1 / 37.6 |
| n4v3 | 1.32 / 1.42 | 1.33 / 1.44 | 1.07 / 1.87 | 28.1 / 31.3 |
| n2v3 | — (r3: 1.15) | — (r3: 1.22) | — (r3: 1.18) | 15.9 (r3, contended) |
| tlanev3 (R1, vec unpack+epi) | — (r3: 1.08) | — (r3: 1.09) | — (r3: 1.13) | 13.9 (r3, contended) |
| n16v3 | 1.08 / 1.59 | 1.07 / 1.21 | 1.00 / 2.07 | 23.1 / 34.8 |
| n8vi3 | 1.55 / 1.13 | 1.58 / 1.14 | 1.41 / 1.05 | 33.1 / 23.8 |

Contended runs agree on ordering: run2 n4v3 paired 1.37/1.37/1.24,
run3 n8v3 1.52/1.58/1.50, n4vi3 1.56/1.62/1.47. n16v3/n8vi3 are
run-unstable (same binary, best_ms swings 1.4× run-to-run — steal/
alignment sensitivity at large tile); n8v4 was top-or-tied in both
quiet runs and never collapsed. Decomposition: R1 vec-unpack+
vecepi ≈1.1×, tiling to R4 ≈1.35×, R8 ≈1.7× — act load+cast
sharing is the main term, as with Q4 n4.

**Engine projection:** Q6 matmat 2.51 ms/tok → /1.6 (conservative
vs measured 1.70–1.87 ffn / 1.43–1.48 token-shape) saves
0.94 ms/tok; pp128 58 (17.24 ms) → **~61.3 tok/s (+5.8%)**;
at 1.75× → 61.9 (+6.7%). Vs ggml pp117: ~50% → ~52–53%.
Decode unchanged. This is a projection — engine integration
(chunk64, both Q6 shapes rows=1024, cols 1024/3072) is the
measurement that counts.

## The cliff, diagnosed (why perf-prefill tlane4-Q6 died)

Named accumulators alone do **not** fix it: n4s/n4v/n2v/n8v/n4vi/
n4v2/tlanev (scalar lane epilogue via `t_acc.to_array()` + 32-lane
loop) all paired **0.13–0.34×** (run1–2) — worse than the array
version. Every one carries the compiler note
`simplified only in part (simplify: the check of SSA form refused
a step)` (build*.log) and codegen explodes: q6_n4v = 80 KB /
13,343 insns, 8.4 KB stack frame, j×k fully unrolled with
bounds-check branches, vs tlane 14.7 KB / 2,982 insns. Removing
the scalar epilogue (vector epilogue) removes the simplify
refusal for **every** variant and restores rolled loops
(q6_n8v4 = 21 KB / 3,428 insns). Q4 n4 escapes because its
epilogue is split across s/m arrays in a shape simplify accepts —
fragile. **Integration check: if the build log shows the simplify
note for the integrated Q6 fn, do not ship it** (cliff risk);
absence of the note + gen_sha equality is the gate.

Follow-up this unlocks (not done here): apply vector epilogue to
Q4 `matmat_n4_q4` (381.7M elem/tok, ~11.7 ms/tok — even +10%
there ≈ +1.1 ms/tok, same order as this slice) and try R8 Q4.

## Correctness (CHECK PASS run2–5)

Bit-identical f32 vs per-row `matmat_rep` oracle
(`q6k_row_int` per token): ffn_down 1024×3072 T=64 and T=128,
token_embd 8192×1024 T=64 — bad_bits=0, max_abs=0.0 for every
variant incl. cliffed ones (720k outputs/run fast mode, checksums
identical across variants per tensor/T). Disassembly: no zmm, no
`vpdpbusd`/`vpmaddubsw` — portable SIMD only, transfers in
principle to 3450U AVX2 / NEON, but retest there (chain/tile wins
are scheduler-specific; NEON i16 lane count differs).

## Integration recipe (coordinator)

Copy `q6_n8v4` from `variants.rt` into engine as
`matmat_n8_q6`; dispatch in `matmat_q`: Q6_K && rows%8==0 →
n8, else tlane fallback (all Qwen3-0.6B Q6 matmat shapes are
rows=1024). No layout/repack/size change, no numerics change
(gen_sha must stay `6f9867799d6f`). Verify: no simplify note for
the fn in build log, pp128 paired vs v12, decode untouched.
Risks: rows%8 shapes in other models fall back (correct, slower);
wc scratch 8×512 B stack; run-unstable neighbors (n16/n8vi)
suggest re-checking paired ratio after integration, not just
absolute pp.
