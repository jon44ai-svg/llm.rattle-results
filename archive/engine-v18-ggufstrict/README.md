# engine-v18-ggufstrict (s240)

Candidate: engine-v17 + the three P1 duplicate/overlap checks
from the reference loader (`loader/gguf-rattle/gguf_parse.rt`)
ported into `parse_header`, closing the drift found by the s236
audit (`docs/GGUF-METADATA-AUDIT.md`). Anchor-asserted
`transform.py` from `engine-v17/engine.rt`; banner
`v18-ggufstrict`. Load-time only, O(n²) over ~32 KV / ~310
tensors; valid-file arithmetic untouched.

## What rejects now (accepted in v17)

- **Duplicate metadata key** — any key, known or unknown
  (`gguf_parse.rt:401`). v17 `find_kv` first-match made validity
  order-dependent (valid eps first + 0.0 second loaded).
- **Duplicate tensor name** — including a second copy of an
  expected name with valid dims (`:424`); v17's no-extras check
  could not see it.
- **Overlapping tensor extents** — pairwise on relative offsets,
  adjacent extents fine (`:483`). v17 accepted all-offsets-0 /
  aliased weights silently.

Rejects surface as the existing clean
`GGUF header parse failed (corrupt or unsupported)` exit 1 —
same path as every other corrupt header, no new error surface.
Prefix-grow interaction: dup spans are compared only after
`string_span` succeeds inside the prefix, overlap uses offsets
only, so a short prefix still just grows.

## Gates (`check.py`, `gates.txt`) [VM t1]

- Build unproved -O3 pinned compiler, zero `simplify` notes,
  748,112 B (v17 747,392 B).
- Full s236 `metadata_probes.py` suite, 106 cases: exactly the
  six duplicate/overlap `gap` cases flip to reject
  (duplicate-kv/arch/alignment-bad-second,
  duplicate-tensor-bad-second, tensor-offsets-all-zero,
  tensor-offset-alias-embd); all other verdicts unchanged —
  control/decide still accept, remaining gaps still pinned
  accepted (not silently fixed here).
- 5 extra cases: duplicate unknown key, duplicate tensor with
  identical valid dims, partial overlap (offset strictly inside
  `token_embd`), tail overlap, adjacent-exact-end control —
  all as expected.
- Real model pp128/gen128 `gen_sha 6f9867799d6f` —
  bit-identical valid path; Paris correct.
- `tools/check_transforms.py` 22/22 incl. this dir.
- s206 fuzz corpus rerun against the candidate: see
  `fuzz-rerun.txt` (checks only add rejects; no new accepts
  possible).

## Not in scope (audit items 2–3, separate candidates)

`opt_*` present-but-wrong-type rejection, known-but-
unimplemented semantic keys (rope scaling, sliding window,
add_eos), shape-envelope policy (a)/(b), bos/eos < tokens,
BOOL ∈ {0,1}, UTF-8 keys/names. Those probe `gap` cases remain
accepted here by design, pinned in `check.py` output via the
unchanged-verdict assertion.

## Adoption

Stackable transform on any v17-derived candidate (anchors are
in `parse_header`, untouched by the v19 stack stages); re-stack
at promotion. Notebook rule 11 entry owed on promotion, as for
the other candidates. No speed claim — load-time directory
checks only.
