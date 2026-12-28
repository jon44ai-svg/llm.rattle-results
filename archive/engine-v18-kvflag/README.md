# engine-v18-kvflag — runtime `--kv f32|f16` flag (s228, 2026-12-27)

Prototype for adoption Decision 2 (`docs/ADOPTION-2026-12-27.md`:
ship KV-f16 behind a flag, default off; default-on long-ctx
defensible; not unconditional default). s149 (`engine-v18-kvf16/`)
proved f16 storage as a separate dir; the packet noted "flag
mechanics don't exist yet". This dir is the mechanics, on the v17
base so the flag is isolated from the v19 stack — stacking onto
v19-topk is the same transform with v19 anchors (the s192 stack
already proved kvf16 composes; fused argmax/`--score` caveat
there is unrelated to the flag).

Machine/threads for all runs: **VM, single thread `taskset -c 3`
[VM t1]**, unproved Rattle build (`--unproved -O3`; no proof
checked, none weakened), real
`~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`. Derived from
`../engine-v17/engine.rt` (sha256 `5a2c35ff…3307`) by
anchor-asserted `transform.py` (engine.rt 7,213 lines, sha256
`0ed54457…8951`, deterministic across reruns).

## Design: dual storage, dispatch at call sites

- **CLI** `--kv f32|f16`, default `f32`. Parsed with the other
  flags, before weights load; fixed for the run. No mid-run
  conversion: a cache written f32 cannot be read f16, and
  converting would need both allocations live at once — the
  memory f16 exists to save. Bad value fails loudly
  (`bad --kv "q8" (f32|f16)`, exit 1).
- **Storage**: `kcache32/vcache32: Vec<f32>` and
  `kcache16/vcache16: Vec<u16>`, same `[L][NKV][cap][D]` layout.
  Only the selected pair is allocated; the other is length 0.
  So f16 mode really is **114,688 B/token** vs f32 **229,376**
  (banner prints `kv=<mode> kv_bytes_token=<n>`), not f32+f16.
- **Attention**: the five v17 attention fns are byte-identical
  and serve f32; generated `_f16` copies (s149 conversion: u16
  sigs, 64 `kv16_load` SIMD dequant sites, scalar
  `f16_to_f32`) sit beside them. Dispatch is one predictable
  `if kv_f16` per layer per phase at the two call sites
  (prefill chunk, decode step). No per-element branch in any
  SIMD path; arithmetic/order inside each copy is v17's.
- **Writers** branch once per (token, kv-head): f32 keeps the
  v17 SIMD copy, f16 scalar-quantizes (`f32_to_f16` RNE, s149).
- **Exact mode** (`--attn exact`) scalar reads branch per
  element between the two caches. Exact is the correctness
  reference, not a hot path; values/order unchanged.
- **Cost of carrying both paths**: binary 788,816 B vs v17
  747,392 B (+41,424 B, +5.5%) and vs f16-only 759,984 B
  (s149). The unselected attention copies are dead code per
  run; whether the linker drops them is already answered by
  that size — it doesn't, fully. No runtime cost is claimed
  or measured here: dispatch branches are per-layer, and any
  speed delta vs the standalone dirs is below contention
  noise; the quiet paired run (s214) remains the speed gate,
  now runnable as one binary with/without `--kv f16`.

Alternatives rejected: unified `Vec<u32>` storage with a
per-load branch (f16 mode wouldn't halve memory — the point);
always-f16 with f32 "emulated" by roundtrip (breaks f32
bit-identity); two binaries / re-exec (not a runtime flag,
and the caller already has that today via separate dirs).

## `--kv auto` — designed, deliberately not implemented

Default-on for long context needs a threshold: resolve
`kv_f16 = cap >= T` after `cap = prompt.len() + gen_count` is
known and before allocation — three lines at the banner/alloc
site. Not implemented because T is a policy call (memory-bound
target? ctx where f16 prefill direction turned positive in
s149 was 2048, magnitude untrusted) and an unmeasured constant
in code reads as a recommendation. If Jon picks T, gate is:
auto below T gen_sha = f32 value, auto at/above T = f16 value
for the same prompt.

## Gates (`check.py`, `gates.txt`) [VM t1]

Identity gates are contention-proof; wall times in `gates.txt`
are not speed claims (sibling contention).

- Build: 1 `simplify` note, `attn_head_prefill_simd_f16` —
  the same group≠2 prefill fallback note s149's f16-only build
  has; the f32 originals are clean (v17 had zero). Unproved
  build regardless; flagged for promotion as in s149/s192.
- Default (no flag) pp128/gen128: gen_sha `6f9867799d6f`,
  banner `kv=f32 kv_bytes_token=229376` — bit-identical v17.
- `--kv f16` pp128/gen128: gen_sha `4a9dee8c4031`, banner
  `kv=f16 kv_bytes_token=114688` — exactly s149 standalone
  kvf16 numerics, so the flag path is the same computation,
  not a reimplementation that drifted.
- Explicit `--kv f32` ids == default prefix (gen32) and
  seeded (temp 0.7, k20, seed 42) ids == default.
- Paris both modes, ids identical; `--attn w` and
  `--attn exact` under `--kv f16` complete with Paris.
- `--kv q8` rejected, exit 1, named error.

## What this does not settle

Adoption Decision 2's other gates stand unchanged: quiet-VM
short-ctx speed neutrality, `kv16_load` inf/NaN
non-preservation (assert or document), larger-corpus quality
(s204 since landed: no measurable degradation at 2,605
tokens). This dir only removes "flag mechanics don't exist"
from the list. Promotion target is presumably v19-topk +
this flag (default off), not v17 + flag.

## Reproduce

```bash
cd engine-v18-kvflag
bash build.sh          # transform.py + unproved -O3 -> build.log
python3 check.py       # gates [VM t1], ~minutes under contention
taskset -c 3 ./engine_v18 ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf \
  --prompt "What is the capital of France?" --gen 32 --kv f16
```

Files: `transform.py`, `build.sh`/`build.log`, `engine.rt`,
`check.py`, `gates.txt`, `engine_v18` (ELF, gitignored).
