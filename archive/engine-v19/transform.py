#!/usr/bin/env python3
"""engine-v19 = engine-v17 + four merged v18 transforms stacked (s184):

  1. engine-v18-i16fix    (s181) split-16 i16 reduce, exact
  2. engine-v18-fusedrope  (s146) qk_norm_rope_kv fusion
  3. engine-v18-argmax     (s153) fused greedy argmax_r32_q6
  4. engine-v18-simdquant  (s183) Simd<f32,8> quantize_block

Each sibling transform.py is anchor-asserted against pristine v17
and imported here with its input/output paths redirected to a
chain of intermediates (stageN.rt, not committed). Functional
anchors do not overlap (disjoint functions/call sites), so order
among them is not load-bearing; the order above is the merge
order. The only conflicts are labelling anchors, resolved by
normalising them back to v17 form between stages:
  - banner println!("v18... attn={} -> v17 (all four rewrite it)
  - header comment block (fusedrope + argmax both prepend theirs
    above the v17 header line; collapsed back to the v17 line)
  - usage string engine_v18_fusedrope / engine_v18argmax ->
    engine_v17 (argmax asserts exactly 2 engine_v17 occurrences)
Final stage output is relabelled v19 once.

Excluded: s182 top-k threshold-select (not merged yet at s184
claim time); sampling path therefore still full-sorts.

Gates: gen_sha 6f9867799d6f pp128 gen128 both modes, Paris,
--debug identical vs fresh v17, zero simplify notes.
"""
import hashlib
import importlib.util
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
# s721: dir lives in archive/ since s667; ROOT is the repo root
# (two levels up) so engine-v17/ and archive/engine-v18-* resolve.
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
V17 = os.path.join(ROOT, "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")
STAGES = ["archive/engine-v18-i16fix", "archive/engine-v18-fusedrope",
          "archive/engine-v18-argmax", "archive/engine-v18-simdquant"]


def normalize_labels(src):
    """Undo a stage's labelling edits so the next stage's v17
    labelling anchors match again. Functional text untouched."""
    src, n = re.subn(r'println!\("v[0-9][^"\s]* attn=\{\}',
                     'println!("v17 attn={}', src)
    assert n == 1, ("banner normalize", n)
    src = re.sub(r"// Engine-v18[^\n]*\n(?://[^\n]*\n)*?"
                 r"// (?:Base: (?:\n// )?)?Engine-v17:",
                 "// Engine-v17:", src, count=1)
    src = src.replace("engine_v18_fusedrope", "engine_v17")
    src = src.replace("engine_v18argmax", "engine_v17")
    return src


def run_stage(name, src_path, out_path):
    path = os.path.join(ROOT, name, "transform.py")
    spec = importlib.util.spec_from_file_location(
        name.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, "V17"):
        mod.V17 = src_path
    if hasattr(mod, "SRC"):
        mod.SRC = src_path
    mod.OUT = out_path
    print(f"== stage {name}")
    mod.main()


def main():
    src = open(V17).read()
    print(f"v17 sha256={hashlib.sha256(src.encode()).hexdigest()}")
    with tempfile.TemporaryDirectory(prefix="v19-") as td:
        cur = V17
        for i, name in enumerate(STAGES):
            nxt = os.path.join(td, f"stage{i}.rt")
            run_stage(name, cur, nxt)
            src = open(nxt).read()
            if i + 1 < len(STAGES):
                src = normalize_labels(src)
                cur = os.path.join(td, f"stage{i}-norm.rt")
                open(cur, "w").write(src)
    # Final relabel (banner currently v18simdquant from last stage).
    src, n = re.subn(r'println!\("v[0-9][^"\s]* attn=\{\}',
                     'println!("v19 attn={}', src)
    assert n == 1
    src = src.replace(
        "// Engine-v17: engine-v15 + decode attention GQA",
        "// Engine-v19: engine-v17 + i16fix (s181) + fusedrope\n"
        "// (s146) + fused greedy argmax (s153) + SIMD quantize\n"
        "// (s183), stacked by engine-v19/transform.py (s184).\n"
        "// Base: Engine-v17: engine-v15 + decode attention GQA", 1)
    # Presence gates: every transform landed exactly once.
    assert src.count("fn qk_norm_rope_kv(") == 1
    assert src.count("qk_norm_rope_kv(") == 3
    assert src.count("argmax_r32_q6") == 3
    assert src.count("fn quantize_block(x:") == 1
    assert src.count("fn quantize_block_scalar(x:") == 1
    assert "(q4 * q8).reduce_sum()" not in src  # i16fix split
    assert "q4_a" in src and "q4_b" in src
    assert "mul_add" not in src
    open(OUT, "w").write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines")
    print(f"v19 sha256={hashlib.sha256(src.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
