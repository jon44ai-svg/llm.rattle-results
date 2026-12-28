#!/usr/bin/env python3
"""engine-v19-ppl = engine-v19-topk + s83 `--score` (s224).

Stacks the ten anchor substitutions extracted from
engine-v18-ppl/transform.py (extraction inlined here, as in
perf-kvf16-gate, so this transform depends only on engine-*
siblings) onto the committed engine-v19-topk/engine.rt, plus the s192
interaction fix: fused argmax (s153) skips the logits store
--score needs, so disable it under --score like --debug.

All five v19-topk stages are bit-identical vs v17, so scoring
must reproduce v17 exactly: Gettysburg mean_nll 3.145201,
ppl 23.2243, top1 129/315, per-token score lines identical to
bench-perplexity/result.txt. Generation without --score must
keep gen_sha 6f9867799d6f.
"""
import ast
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
SRC = os.path.join(ROOT, "engine-v19-topk", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")


def substitutions():
    # Extract sub1(src, old, new, what) literals from the s83
    # transform; if either side changes an anchor, generation
    # fails loudly instead of silently mis-stacking.
    path = os.path.join(ROOT, "archive/engine-v18-ppl", "transform.py")
    subs = []
    for node in ast.walk(ast.parse(open(path).read())):
        if (isinstance(node, ast.Call)
                and getattr(node.func, "id", None) == "sub1"):
            old, new, what = (ast.literal_eval(a)
                              for a in node.args[1:4])
            subs.append((old, new, what))
    assert len(subs) == 10, len(subs)
    return subs


def main():
    src = open(SRC).read()
    for old, new, what in substitutions():
        assert src.count(old) == 1, (what, src.count(old))
        src = src.replace(old, new)
    old = "let fused = temp <= 0.0 && !debug"
    assert src.count(old) == 2, src.count(old)
    src = src.replace(old, old + " && !score")
    open(OUT, "w").write(src)
    print(f"engine-v19-ppl: {len(src.splitlines())} lines "
          f"sha256={hashlib.sha256(src.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
