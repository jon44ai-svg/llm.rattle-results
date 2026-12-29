# s706 embedding Q6_K row dequant micro — priced-null gate (s155)

Claimed 2026-12-29 ~02:45 IST, branch quill/s705-s706-unblock.
s155 (jewel, blocked) not edited. Shipped decode embed path is
vnni_embed_row (engine-v20-residue/vnni_decode.c, TU layout,
scalar gather, exact portable expression d*sc*(u-32)); fallback
embed_row/q6k_at per-element. s699 profile: embed = 0.01% of
decode [VM t1 contended, shares only].

## Hypotheses

- H1 (priced null): even a 4x faster embed row saves <=0.01% of
  decode (Amdahl: share 0.0001, infinite speedup ceiling 0.01%),
  below any promotion gate; verdict KILL/park embed optimization
  regardless of micro ratio, unless micro shows shipped row cost
  inconsistent with s699 share by >10x (then share re-measure is
  the finding, not an optimization).
- H2: Shipped vnni_embed_row scalar gather at h=1024 (4 Q6 blocks)
  costs 0.2-2.0 us/row [VM t1 contended] hot-cache; a vectorized
  variant (AVX2/512 widening of the same layout) is 1.5-4x faster
  bitwise-identical. Why: 1024 scalar byte gathers + 2 mul each vs
  64-128 vector ops; gather stride lane*4+k defeats contiguity.
- H3: Portable q6k_at per-element form is >=2x slower than shipped
  TU gather (bit unpack per element), confirming shipped path is
  already the fast fallback ordering; identity: all three arms
  bitwise equal on synthetic Q6 blocks (bad=0).
- Gate: paired interleaved micro via bench/harness manifest
  (rule 14), A/A arm; kill line pre-registered: Amdahl ceiling
  <0.05% decode => close s706 done-kill, s155 closable by jewel
  against this evidence, no engine change.

## Hypotheses checked

Run: bench/harness manifest.json, 7 rounds interleaved + warmup,
[VM t1 contended], identity checksum equal all arms + `micro check`
bad=0 (bitwise, 222 rows x 1024). Result: result.json.

| arm | median rows/s | ns/row | paired vs shipped |
|---|---:|---:|---:|
| shipped vnni_embed_row | 477,800 | 2,093 | 1.0000 |
| portable q6k_at replica | 185,600 | 5,388 | 0.3908 |
| contig AVX512 cache (RSS-invalid) | 8,016,000 | 125 | 16.7109 |
| shipped A/A | 480,200 | — | 1.0021 (in gate) |

- H1 held (priced null): max saving = 2,093-125 = 1,968 ns/token;
  at s699 embed share 0.01% of decode (implied step ~21 ms,
  consistent), infinite-speedup ceiling 0.01%, contig ceiling
  ~0.0094% — two orders below the 1.03 promotion gate and below
  A/A noise. No share contradiction (>10x) found.
- H2 failed favourably: shipped 2.09 us/row just above the
  0.2-2.0 us range [VM t1 contended]; contig variant 16.7x, not
  1.5-4x — but that arm is a different layout (contiguous cache
  duplicating ~155 MB vocab u8 at 151936x1024, exactly the copy
  s416 removed for RSS), so it is an upper bound, not a candidate.
  A same-TU-layout vectorization would land between, still capped
  by H1's ceiling.
- H3 held: portable 2.56x slower than shipped (0.3908x), identity
  bad=0 all arms.

## Verdict: KILL (priced null), no engine change

Embed Q6 dequant optimization is dead at h=1024 decode share
0.01%: even the RSS-invalid 16.7x form buys ~0.009% decode.
Reopen only if embed share re-measures >=1% (e.g. much smaller
model / larger h with tied-head removed from TU, or prefill
embed at pp512+ where rows/token amortizes differently — not
measured here). s155 closable by jewel against this evidence.
Dir archived per CLAUDE rule 13 on row close.
