# fuzz-gguf-s528 — GGUF strict fuzz expansion (s528)

Target: shipped `engine-v19-kvauto` (strict duplicate/overlap
s240 + optstrict s276 + shape policy s299 in lineage), built
unproved -O3 pinned compiler to `/tmp/s528/engine` (870,416 B,
one known simplify note). Method: tiny synthetic GGUFs from
`fuzz-gguf/metadata_probes.py:build` (1 layer, H=256, zero
weights) mutated per case, run `--ids 97 --gen 1` [VM t1],
15 s timeout + `RLIMIT_AS` 2 GB. Clean reject = exit > 0, no
signal; crash = signal; hang = timeout. Sibling contention:
wall times not quotable, verdicts are.

Prior coverage not repeated: s206 real-header single-field
(125), s236 metadata probes (106), s237 consistent shapes /
late tensors (50), s240/s255/s276/s299 flip-sets. This round
expands into: systematic truncation of the tiny file, raw
count/string-length fields, full metadata-type and tensor-type
id sweeps, ndims/dim edges, duplicate/overlap geometry beyond
the flip-set, alignment values with real layout, tokenizer
string edges, corrupt tensor *data* numerics (s206/s237 gap:
data was zeroed), huge-context at gen>1 (s206 gap), shape-policy
boundary shapes, and seeded multi-byte header mutations.

## Hypotheses

Written before any s528 run [VM t1]:

- H1: 0 crashes, 0 hangs across all cases (~220). Every
  malformed file clean-rejects or clean-accepts; the strict
  checks added since s206 are load-time directory checks and
  should not introduce signal paths. Pass line: crash+hang = 0.
- H2: truncations at every sampled offset < file_len-32 all
  clean-reject (extents validated upfront, prefix-grow never
  reads past EOF); only truncating final alignment padding
  (last <32 B) may accept.
- H3: raw header fields: tensor/kv count 0/huge/swapped and
  first key/arch string lengths huge all clean-reject, no
  giant allocation (2 GB cap never the reject mechanism —
  rejects should be fast header-parse errors).
- H4: metadata type sweep on an unknown key: valid GGUF type
  ids 0-12 accept (forward compat), 13+ reject. Array elem
  type ids likewise bounded. Tensor type sweep on last tensor
  (trailing bytes so extents fit): only Q4_K (12) and Q6_K
  (14) accept for a matvec, only F32 (0) for a norm; all
  other ids 1-20 clean-reject.
- H5: duplicate/overlap geometry: identical duplicate KV,
  duplicate KV with different type, triplicate KV, tail
  overlap by 32 B, and fully-contained extent all reject
  (strict checks are value-blind); exact-adjacent extents and
  gaps accept.
- H6: alignment 2/8/16/64/128/512/2048 with layout actually
  built at that alignment all accept (only 1/4096 were
  probed before); alignment is honoured, not assumed 32.
- H7: tokenizer edges: empty token string, empty merge,
  merge without space / with extra fields, token_type values
  outside the known set, and bos/eos == token count (262,
  < vocab rows 512) — predict reject for malformed merges and
  bad token_type; bos/eos==262 and empty token are the
  uncertain ones (audit P2 says bos/eos checked vs vocab rows
  only, so 262 likely still accepts = known gap, pinned).
- H8: corrupt data numerics (NaN/Inf F32 norm weights, NaN/Inf
  Q4_K d/dmin scales, all-0xFF data): no crash/hang; predict
  accept-and-generate-garbage (no finite check on weights),
  gen 8 to exercise decode. Any clean reject is also a pass
  for H1 but falsifies the accept prediction.
- H9: huge context_length (2^32-1) at gen 32 accepts and
  finishes under the 2 GB cap (KV prompt-sized, s206 claim
  extended past gen 1); context_length=2 with prompt+gen=5
  either clean-rejects or clamps — predict reject or
  truncated gen, not crash/overrun.
- H10: shape-policy boundaries: H=512 and nq=4/d=64
  (q_out=256) accept; H=384, ffn=384, d=64/nq=2 (attn_output
  ne0=128) reject by name (quantized ne0 % 256). vocab rows
  768 accept.
- H11: 120 seeded multi-byte mutations (1-8 flips in first
  8 KB of header): 0 crash/hang; majority clean-reject,
  accepts only where flips land in string values / inert
  fields (s206 single-flip rate was 5/16 accepted in bytes
  24-800; multi-flip should accept less, predict <25%).

## Hypotheses checked

Run 2026-12-28 [VM t1], loadavg 4.7→1.5, `run.txt`/`results.json`:
**317 cases, 64 accepted, 253 clean reject, 0 crash, 0 hang,
0 failures** after pinning one found gap (below). Max child
RSS 102 MiB. (Case count grew past the ~220 estimate: full
type sweeps are 42 cases alone.)

- H1 held: crash+hang = 0/317, incl. corrupt-data and
  mutation cases.
- H2 held, stronger: every truncation rejects, including
  file_len-1 (final padding is extent-checked too).
- H3 held: counts/string-lengths 0/huge/swapped all fast
  header-parse rejects; RSS cap never engaged.
- H4 mostly held, one gap found: metadata types 0-12 and
  array elem types 0-12 accept, 13/99 reject — **except an
  empty array (count 0) with elem type 13/99 accepts**: the
  elem type is never validated when there are no elements
  (count 1 rejects). Pinned as `meta-arr-elem-{13,99}-empty`
  accept; harmless for unknown keys, but a known key read as
  an array would presumably fail its own type check — fix is
  one elem-type range check in `parse_header`, candidate row
  for whoever owns the next strict stack. Tensor sweeps exact:
  matvec accepts only 12/14, norm only 0, ids 0-20.
- H5 held: identical/diff-type/triplicate duplicate KV,
  duplicate unknown tensor, tail-overlap-32, contained, and
  exact-alias extents all reject; gap-32 accepts.
- H6 held: alignment 2-2048 with real layout all accept.
- H7 held with specifics: empty token, all malformed merges
  (empty/no-space/3-field/lead/trail/self/special), and
  token_type 0/255 reject by name; token_type 5/6 reject
  indirectly (byte symbol no longer normal); token_type 2
  (byte) accepts. bos/eos 261/262/511 all accept — audit P2
  gap persists in shipped engine (checked vs vocab rows 512,
  not token count 262), as predicted. add_bos=1 with bos
  missing accepts. symbols-100 rejects (special missing).
- H8 prediction half-failed, in the good direction: corrupt
  data mostly clean-rejects via named finite guards
  (`quantize_block activation not finite`,
  `rmsnorm_into ss not finite`) — NaN/Inf norms, all-0xFF,
  all-random, Q6_K d=NaN all reject at gen 8. Accepted:
  norm=1e38 (finite, garbage) and Q4_K d=NaN/dmin=Inf in
  token_embd block 0 (not on the exercised path / argmax
  survives). No crash either way.
- H9 held: context 2^32-1 gen 32 accepts under cap;
  prompt+gen > context clean-rejects by name
  (`prompt+gen 5 exceeds context_length 2`), no clamp.
- H10 held exactly: h512, nq4/d64, vocab768, layers3 accept;
  h384, ffn384, nq2/d64, layers0 reject.
- H11 held: 120 seeded mutations 112 reject / 8 accept
  (6.7% < 25% predicted), 0 crash/hang.

Remaining gaps: empty-array elem-type check (above, pinned);
bos/eos vs token count (known audit P2, still open in
shipped); corrupt-weight acceptance where guards don't fire
(finite-huge, off-path NaN scales) is garbage-in behaviour,
not a safety issue. No engine change in s528 (fuzz only);
valid-path identity not re-measured (binary size 870,416 B
matches s314 gate exactly).

Reproduce: build `engine-v19-kvauto` (its `build.sh`, OUT
anywhere), then `ENGINE=<path> python3 fuzz-gguf-s528/fuzz3.py
[substring-filter]` (~30 s contended).
