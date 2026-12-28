#!/usr/bin/env python3
"""engine-v19-full-combine = parload2 candidate + --score (s252).

Combines the two s246/s247 forms of the promotion candidate:
engine-v19-full-kvflag-parload2 (v19-topk stack + s229
parload2 disjoint-slice load + P0 guards + runtime
--kv f32|f16) with s83 `--score` teacher-forced NLL, which
s247 stacked only on the s234 parload form. This is the
single candidate carrying score + parload2 + kvflag; s246
(generation) and s247 (score on parload) dirs untouched.

No stage reimplemented: exec-imports
engine-v19-full-kvflag-score/transform.py (s247: ten s83
anchor substitutions, usage anchors adapted for
[--kv f32|f16], fused argmax disabled under --score) with
SRC/SRC_SHA redirected to the committed, sha256-pinned
engine-v19-full-kvflag-parload2/engine.rt, then
anchor-asserted label edits (header/banner/crate).
Markers assert parload2-only code, zero fragment concat,
and the score path.

Expected exactness (check.py): --score Gettysburg f32
byte-identical v17 (ppl 23.2243), f16 byte-identical s188
kvf16 (ppl 21.9530, not an improvement claim); pp128/gen128
gen_sha 6f9867799d6f (f32) / 4a9dee8c4031 (f16) at
--load-threads 1/2/4. Promotion is Jon's call, gated on
quiet paired re-bench both modes; kv16_load inf/NaN and
--kv auto threshold unchanged.
"""
import hashlib
import os
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
SRC = os.path.join(ROOT, "engine-v19-full-kvflag-parload2",
                   "engine.rt")
SRC_SHA = ("eadcbd290e33780bafb8812393660d3ff87cc55fb47048a8"
           "ce8d6c49f184bc6b")
OUT = os.path.join(HERE, "engine.rt")


def sub_n(src, old, new, what, n=1):
    assert src.count(old) == n, (what, src.count(old), n)
    return src.replace(old, new)


def main():
    path = os.path.join(ROOT, "engine-v19-full-kvflag-score",
                        "transform.py")
    mod = types.ModuleType("s247_score")
    mod.__file__ = path
    exec(compile(open(path).read(), path, "exec"), mod.__dict__)
    mod.HERE = HERE
    mod.ROOT = ROOT
    mod.SRC = SRC
    mod.SRC_SHA = SRC_SHA
    mod.OUT = OUT
    assert mod.main() in (None, 0)

    src = open(OUT).read()
    src = sub_n(src,
                "// Engine-v19-full-kvflag-parload2: s234 full-kvflag\n"
                "// re-stacked on s229 parload2 (s246; disjoint-slice\n"
                "// fill, no fragment concat, t1 = v17 serial fill;\n"
                "// --kv f32 default bit-identical, f16 = s149/s192\n"
                "// numerics).\n",
                "// Engine-v19-full-combine: s246 full-kvflag-parload2\n"
                "// + s83 --score (s252; disjoint-slice fill, no\n"
                "// fragment concat, t1 = v17 serial fill; --kv f32\n"
                "// default bit-identical, f16 = s149/s192 numerics).\n",
                "header")
    src = sub_n(src, 'println!("v19-full-kvflag-parload2 attn={}',
                'println!("v19-full-combine attn={}', "banner")
    src = sub_n(src, "engine_v19fullkvflagparload2 <file.gguf>",
                "engine_v19fullcombine <file.gguf>", "usage", n=2)
    assert "engine_v19fullkvflagparload2" not in src
    for marker in ("fill_q4_serial", "fill_q6_serial",
                   "from_raw_parts_mut", "--load-threads", "--kv",
                   "--score", "score_nll", "let fused = temp <= 0.0"
                   " && !debug && !score", "guard_finite",
                   "guard_denom", "select_topk_masked",
                   "attn_prefill_simd_f16"):
        assert marker in src, marker
    assert "extend_from_slice" not in src  # no fragment concat
    open(OUT, "w").write(src)
    print(f"engine-v19-full-combine: {len(src.splitlines())} "
          f"lines sha256={hashlib.sha256(src.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
