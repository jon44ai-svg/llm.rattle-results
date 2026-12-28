# s529 Loader metadata arch audit v2 [VM t1]

Scope (disjoint): re-audit shipped `engine-v19-kvauto` metadata ->
arch-config validation against the s236 audit
(`docs/GGUF-METADATA-AUDIT.md`, engine-v17), the s375 loader audit
debt, and s528's pinned gaps. Which s236 gap/decide items are now
discharged (s240 strict dup/overlap, s276 optstrict, s299 shape
policy in lineage per s528), which remain, and any metadata key the
engine reads/defaults/ignores that no audit has inventoried.
Audit + probes only: no engine change, no downloads, no VNNI, no
promotion, no other row's files. Method: static inventory of every
metadata key string + getter call site in shipped `engine.rt`
loader region, cross-checked against `loader/gguf-rattle/
gguf_parse.rt` and `loader/gguf/gguf_ref.py`; executable probes on
tiny synthetic GGUFs (`fuzz-gguf/metadata_probes.py:build`, 1
layer H=256) run `--ids 97 --gen 1` [VM t1] against a /tmp build
of the shipped engine, 15 s timeout, RLIMIT_AS 2 GB. Clean reject
= exit > 0 no signal; crash = signal; hang = timeout.

## Hypotheses

Written before any s529 static grep or probe run (CLAUDE rule 12).
Basis: s236 gap/decide lists, s512 divergence table, s528 results.

- H1: s236 P1 duplicates/overlap now reject in shipped engine
  (s240): duplicate KV (eps/arch/alignment), duplicate tensor
  name, aliased/overlapping extents all clean-reject; exact-
  adjacent extents accept. Pass: 0 of the dup/overlap set accepts.
- H2: s236 P1 optional-wrong-type now rejects (s276 optstrict)
  for every known optional key: value_length, rope.dimension_
  count, tokenizer.ggml.model/.pre, bos/eos_token_id,
  add_bos_token, general.alignment present-but-wrong-typed all
  clean-reject, while missing-optional still accepts (decide
  item unchanged). Pass: wrong-type accepts = 0, missing accepts.
- H3: Known-but-unimplemented semantic keys still silently
  accept (no row since s236 claims them): qwen3.rope.scaling.
  factor, qwen3.attention.sliding_window, tokenizer.ggml.
  add_eos_token load and generate. If any now rejects by name,
  H3 fails in the good direction and the fixing row is cited.
- H4: s236 P2 shape policy is now load-time (s299): H=128,
  ffn=160, d=2, d=6 consistent shape sets clean-reject by name
  instead of running via fallbacks; standard H=256/d=64 control
  accepts. (s528 H10 already showed h384/ffn384 reject; the
  s236 fallback shapes specifically are untested since.)
- H5: Remaining s236 P2/decide pins unchanged in shipped:
  bos/eos checked vs vocab rows not token count (bos=400 with
  262 tokens/512 rows accepts; s528 re-pinned 261/262/511),
  padding_token_id unchecked/huge accepts, general.file_type/
  name/chat_template wrong-typed accepts, GGUF v2 accepts,
  huge context_length accepts. Pass: all accept as pinned.
- H6: BOOL byte != 0/1 and invalid-UTF-8 unknown key still
  accept in shipped engine (s512: get_bool `!= 0`, byte-compare
  keys, no eager UTF-8), diverging from both reference loaders.
  Empty-array elem-type 13/99 accept (s528 pin) reproduces.
- H7: Static inventory completeness: every metadata key the
  shipped loader reads is in the s236/s375 inventory; expect
  0 uninventoried read keys, but >=1 key read with a silent
  default whose default is not stated in any audit (candidate:
  rope.freq_base / eps defaults if missing-optional path exists,
  or tokenizer pre/model defaults). Count read-keys, required
  vs optional-with-default vs optional-None.
- H8: 0 crashes, 0 hangs across all s529 probes (~40 cases)
  [VM t1]; every case clean-accepts or clean-rejects. Any
  signal/timeout is a P0 finding regardless of verdict match.
- H9: Reference-loader divergence count shrank since s236 but
  is nonzero: shipped vs gguf_parse.rt still differ on >=3 of
  {BOOL validation, UTF-8 keys/names, bos/eos bound, empty-array
  elem type, ggml type table 5 vs 20, count caps flat vs
  remaining-based} (s512 table, re-verified at current HEAD).

## Findings [VM t1, 2026-12-28]

Engine built to /tmp/s529/engine (870,416 B, same size as s528
build; one known simplify note). Probes: `probes.py`, 56 cases,
0 mismatches vs pinned verdicts, crash+hang=0 (`run.txt`,
`results.json`). Loadavg ~15 (sibling contention): verdicts
quotable, wall times are not.

### s236 gaps: discharged since v17
- P1 duplicates/overlap (s240/s255): dup eps/arch/alignment,
  dup tensor name, aliased attn_q extent all clean-reject at
  parse_header; gap extents accept. Order-dependence gone.
- P1 optional wrong-type (s276): all 11 known optional keys
  present-but-wrong-typed reject by name (value_length,
  rope.dimension_count, model, pre, bos, eos, add_bos,
  alignment, tokens, merges, token_type); all 8 missing-
  optional still accept. token_type is not in the
  reject_wrong_type list (:691-699) but is required+typed in
  build_tokenizer (:6654, i32_array), as are tokens/merges
  (validate_qwen3 checks them only `if let Some` :799-810;
  missing still rejects in build_tokenizer). Net: no hole,
  two enforcement sites to keep in sync.
- Known-but-unimplemented (s276): rope.scaling.factor,
  attention.sliding_window, add_eos_token reject by name
  (`reject_unimplemented` :568, called :700-702).
- P2 shape policy (s299): s236 fallback shapes H=128, ffn=160,
  d=2, d=6 now reject at load by name (quantized ne0 % 256 in
  expect_tensor). No silent fallback envelope remains for
  these; metadata-driven dims are bounded to ne0%256==0.

### Still open (pinned, unchanged)
- bos/eos bound vs vocab rows, not token count: bos=400 /
  eos=511 with 262 tokens / 512 rows accept (:811-820).
  add_bos with bos>=tokens would insert a non-token id.
- BOOL byte 2 accepts as true (get_bool `!= 0` :533; reference
  loader rejects >1, gguf_parse.rt:263).
- Invalid-UTF-8 unknown metadata key accepts (byte-compare
  keys; reference validates UTF-8 :174).
- Empty array with elem type 13/99 accepts (s528 pin
  reproduced; count>=1 rejects). One range check in
  skip_value (:328-341) fixes it.
- Decide pins unchanged: huge context_length (2^32-1),
  GGUF v2, padding_token_id huge, file_type/name wrong-typed
  all accept.

### New: semantic keys outside the s276 list silently accept
Exploratory probes, all accept-and-generate: qwen3.rope.
scaling.type="yarn", rope.scaling.original_context_length,
tokenizer.ggml.padding_token_id (huge and wrong-typed),
unknown_token_id=999999, tokenizer.chat_template (string and
wrong-typed), tokenizer.ggml.add_space_prefix=true. The s276
reject list is exactly 3 keys; a file declaring YaRN scaling
via type+original_context_length (without factor) or a
different chat template / space-prefix loads with different
semantics than declared — same class s276 closed for factor.
Caution before extending the list: real Qwen GGUFs carry
chat_template (and possibly padding_token_id), so those must
stay accept (wrong-type reject is safe); scaling.type /
original_context_length / add_space_prefix need a real-file
metadata dump check first, then reject-by-name if absent in
shipped-model files. general.file_type wrong-typed also
diverges from reference (opt_u32 gguf_parse.rt:827 rejects).

### Key inventory (static, shipped engine.rt)
24 distinct metadata keys read/rejected: 13 required
(general.architecture; context/embedding/block/ffn/head_count/
head_count_kv/key_length; eps; theta; tokens/token_type/
merges via tokenizer), 8 optional (alignment default 32,
value_length/rope.dimension_count assumed = key_length,
model/pre value-checked if present, bos/eos None,
add_bos default false), 3 reject-unimplemented. 0 keys outside
the s236/s375 inventory; eps/theta have no silent default
(required, range-checked). Arch-prefix discipline holds:
llama.context_length does not satisfy qwen3.context_length.

### Reference divergence (H9 set, re-verified at HEAD)
Shipped vs gguf_parse.rt still differ on all 6: BOOL
validation, UTF-8 keys, bos/eos bound (ref also checks token
string non-empty :1144-1164), empty-array elem type, ggml
type table (5 vs 20 ids), count caps (flat 100k/10M vs
remaining-based /13, /24, /min_elem). Plus file_type typing
(above). s512's divergence table stands.

## Hypotheses checked

| # | predicted | measured | verdict |
|---|---|---|---|
| H1 | dup/overlap reject (s240) | 5/5 reject, gap accept | held |
| H2 | optional wrong-type reject, missing accept | 11/11 reject, 8/8 missing accept | held |
| H3 | unimplemented keys still accept | all 3 reject by name (s276) | FAILED, good direction |
| H4 | s236 fallback shapes reject (s299) | H128/ffn160/d2/d6 reject by name | held |
| H5 | decide pins accept | bos400/eos511/ctx-huge/v2/padding accept | held |
| H6 | BOOL2/UTF8-key/empty-arr-elem accept | all accept; nonempty elem13 rejects | held |
| H7 | 0 uninventoried keys; >=1 silent default | 24 keys, 0 new; defaults alignment32/add_bos false/value+rope=d, all s236-implicit; eps/theta required | held (defaults documented, not hidden) |
| H8 | 0 crash/hang ~40 cases | 0/56 crash+hang | held |
| H9 | >=3 of 6 divergences remain | 6/6 remain + file_type | held, stronger |

Changes: none to engine/CI/board. Follow-up candidate row:
extend reject_unimplemented to rope.scaling.type +
original_context_length (+ add_space_prefix after real-file
check), reject_wrong_type for file_type/name/chat_template/
padding/unknown ids, BOOL 0/1 + empty-array elem range +
bos/eos<tokens in same strict stack; gen_sha-gated, Jon's
strict-vs-compatible call. Reproduce: build engine-v19-kvauto
to /tmp, `ENGINE=<path> python3 audit-loader-metadata-s529/
probes.py` (~4 s contended).
