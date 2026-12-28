#!/usr/bin/env python3
"""engine-v19-full-kvflag-parload2 = full-kvflag on parload2 (s246).

The s234 promotion-shaped candidate (engine-v19-full-kvflag:
v19-topk stack + parload + P0 guards + runtime --kv f32|f16)
re-stacked with s229 parload2 in place of s202 parload, closing
the adoption packet's "re-stack parload2 first?" sub-choice
(docs/ADOPTION-2026-12-27.md): disjoint-slice in-place fill,
no fragment-concat copy at any thread count, --load-threads 1
runs the exact v17 serial fill (no t1 concat penalty). s234's
dir is untouched; this supersedes it as the candidate.

No stage is reimplemented; sibling transforms are exec-imported
with inputs/outputs redirected, every anchor assertion fires:
1. engine-v19-full/transform.py (s222) with STAGES[-1] swapped
   engine-v18-parload -> engine-v18-parload2. Output is the
   full-parload2 intermediate, still labelled v19-full /
   engine_v19full so step 2's anchors fire unchanged (parload2
   CLI plumbing -- --load-threads flag/parse/weights line -- is
   byte-identical to s202's, verified by the anchors firing).
2. engine-v19-full-kvflag/transform.py (s234) with FULL /
   FULL_SHA / OUT redirected to the intermediate; its sha pin
   becomes the intermediate's sha, so drift in any stage input
   still breaks loudly.
3. Anchor-asserted label edits only: header, banner, crate
   name, and the s202-parload mentions become s246/parload2.

Gates (check.py): pp128/gen128 gen_sha 6f9867799d6f (--kv f32)
and 4a9dee8c4031 (--kv f16, s149/s192 numerics) at
--load-threads 1/2/4, weights line identical modulo
load_threads, Paris both modes, seeded default == explicit
f32, bad --kv rejected. Guard cases: test_guards.py.
Promotion is Jon's call, gated on the quiet paired run
(bench-quiet) pricing guards + f16 short-ctx neutrality;
parload2 load evidence is s229's paired bench.
"""
import hashlib
import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "engine.rt")


def load_transform(stage):
    path = os.path.join(ROOT, stage, "transform.py")
    mod = types.ModuleType(stage.replace("-", "_"))
    mod.__file__ = path
    exec(compile(open(path).read(), path, "exec"), mod.__dict__)
    # Stage temp files must land in this dir (writable even when
    # sibling dirs are symlinks, e.g. tools/check_transforms.py).
    mod.HERE = HERE
    mod.ROOT = ROOT
    return mod


def sub_n(src, old, new, what, n=1):
    assert src.count(old) == n, (what, src.count(old), n)
    return src.replace(old, new)


def main():
    fd, inter = tempfile.mkstemp(prefix=".full-parload2-", dir=HERE)
    os.close(fd)
    try:
        # 1. Full stack with parload2 as stage 6.
        full = load_transform("engine-v19-full")
        assert full.STAGES[-1] == "archive/engine-v18-parload", full.STAGES
        full.STAGES = full.STAGES[:-1] + ["archive/engine-v18-parload2"]
        full.V17 = os.path.join(ROOT, "engine-v17", "engine.rt")
        full.OUT = inter
        assert full.main() in (None, 0)
        src = open(inter).read()
        for marker in ("fill_q4_groups", "fill_q6_groups",
                       "fill_q4_serial", "fill_q6_serial",
                       "from_raw_parts_mut", "guard_finite"):
            assert marker in src, marker
        assert "extend_from_slice" not in src  # no fragment concat
        sha = hashlib.sha256(src.encode()).hexdigest()
        print(f"full-parload2 intermediate {len(src.splitlines())} "
              f"lines sha256 {sha}")

        # 2. s234 --kv flag on top, sha-pinned to the intermediate.
        kv = load_transform("engine-v19-full-kvflag")
        kv.FULL = inter
        kv.FULL_SHA = sha
        kv.OUT = OUT
        assert kv.main() in (None, 0)
    finally:
        if os.path.exists(inter):
            os.remove(inter)

    # 3. Labels: this dir, s246, parload2.
    src = open(OUT).read()
    src = sub_n(src,
                "// Engine-v19-full-kvflag: engine-v19-full +\n"
                "// runtime --kv f32|f16 (s234; default f32\n"
                "// bit-identical, f16 = s149/s192 numerics).\n",
                "// Engine-v19-full-kvflag-parload2: s234 full-kvflag\n"
                "// re-stacked on s229 parload2 (s246; disjoint-slice\n"
                "// fill, no fragment concat, t1 = v17 serial fill;\n"
                "// --kv f32 default bit-identical, f16 = s149/s192\n"
                "// numerics).\n",
                "header")
    src = sub_n(src, "// simdquant + s182 topk) + s202 parload + s208\n",
                "// simdquant + s182 topk) + s229 parload2 + s208\n",
                "header parload2")
    src = sub_n(src, 'println!("v19-full-kvflag attn={}',
                'println!("v19-full-kvflag-parload2 attn={}', "banner")
    assert "engine_v19fullkvflag" in src
    src = src.replace("engine_v19fullkvflag",
                      "engine_v19fullkvflagparload2")
    for marker in ("fill_q4_serial", "fill_q6_serial",
                   "from_raw_parts_mut", "--load-threads", "--kv",
                   "attn_prefill_simd_f16", "attn_decode_simd_f16",
                   "guard_finite", "guard_denom",
                   "select_topk_masked"):
        assert marker in src, marker
    assert "extend_from_slice" not in src
    open(OUT, "w").write(src)
    print(f"engine.rt {len(src.splitlines())} lines sha256 "
          f"{hashlib.sha256(src.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
