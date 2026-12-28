#!/usr/bin/env python3
"""Stack engine-v18-ppl `--score` onto engine-v18-kvf16 (s188).

Source is the committed ../engine-v18-kvf16/engine.rt (itself
the anchor-asserted s149 transform of engine-v17). The ten
anchor substitutions are extracted, as literals, from
../engine-v18-ppl/transform.py's sub1(...) calls and applied
here with the same count==1 assertion, so this file cannot
drift from the s83 patch: if either side changes an anchor,
generation fails loudly instead of silently mis-stacking.

Result: f16 KV storage + teacher-forced NLL (`--score`), for
the s149 quality gate. Generation arithmetic is exactly
engine-v18-kvf16's when --score is absent.
"""
import ast
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
KV = os.path.join(HERE, "..", "engine-v18-kvf16", "engine.rt")
PPL_TRANSFORM = os.path.join(HERE, "..", "engine-v18-ppl",
                             "transform.py")
OUT = os.path.join(HERE, "engine.rt")


def substitutions():
    tree = ast.parse(open(PPL_TRANSFORM).read())
    subs = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and getattr(node.func, "id", None) == "sub1"):
            # sub1(src, old, new, what); all three must be
            # string literals or stacking is not well-defined.
            old, new, what = (ast.literal_eval(a)
                              for a in node.args[1:4])
            subs.append((old, new, what))
    assert len(subs) == 10, len(subs)
    return subs


src = open(KV).read()
assert "kv=f16" in src and "kcache: &[u16]" in src, \
    "not kvf16 source"
for old, new, what in substitutions():
    assert src.count(old) == 1, (what, src.count(old))
    src = src.replace(old, new)
assert "--score" in src and "kv=f16" in src

open(OUT, "w").write(src)
print(f"engine.rt {len(src.splitlines())} lines "
      f"sha256={hashlib.sha256(src.encode()).hexdigest()}")
