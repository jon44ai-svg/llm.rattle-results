#!/usr/bin/env python3
"""engine-v19-full-kvflag-score = full-kvflag + s83 `--score` (s247).

Stacks the ten anchor substitutions extracted from
engine-v18-ppl/transform.py (extraction inlined as in s224, so
this depends only on engine-* siblings) onto the committed,
sha256-pinned engine-v19-full-kvflag/engine.rt, plus the s192
interaction fix: fused argmax (s153) skips the logits store
--score needs, so disable it under --score like --debug.
Two usage anchors are adapted for the [--kv f32|f16] text s234
inserted; every other anchor must match exactly once.

Expected exactness: default --kv f32 scoring reproduces v17
(Gettysburg mean_nll 3.145201, ppl 23.2243, top1 129/315,
per-token lines = bench-perplexity/result.txt); --kv f16
reproduces s188 kvf16 (3.088904 / 21.9530 / 127/315, lines =
perf-kvf16-gate/ppl_kvf16.txt). Generation without --score
keeps gen_sha 6f9867799d6f (f32) / 4a9dee8c4031 (f16).
"""
import ast
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
SRC = os.path.join(ROOT, "engine-v19-full-kvflag", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")
SRC_SHA = ("1cc90e0076d59655df0a58aca71f81afbd8f22f41bd37661a24"
           "c3037a3454ead")


def substitutions():
    path = os.path.join(ROOT, "archive/engine-v18-ppl", "transform.py")
    subs = []
    for node in ast.walk(ast.parse(open(path).read())):
        if (isinstance(node, ast.Call)
                and getattr(node.func, "id", None) == "sub1"):
            old, new, what = (ast.literal_eval(a)
                              for a in node.args[1:4])
            # s234 usage carries [--kv f32|f16] before [--debug].
            old = old.replace("[--debug]", "[--kv f32|f16] [--debug]")
            new = new.replace("[--debug]", "[--kv f32|f16] [--debug]")
            subs.append((old, new, what))
    assert len(subs) == 10, len(subs)
    return subs


def main():
    src = open(SRC).read()
    assert hashlib.sha256(src.encode()).hexdigest() == SRC_SHA
    for old, new, what in substitutions():
        assert src.count(old) == 1, (what, src.count(old))
        src = src.replace(old, new)
    old = "let fused = temp <= 0.0 && !debug"
    assert src.count(old) == 2, src.count(old)
    src = src.replace(old, old + " && !score")
    open(OUT, "w").write(src)
    print(f"engine-v19-full-kvflag-score: {len(src.splitlines())} "
          f"lines sha256={hashlib.sha256(src.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
