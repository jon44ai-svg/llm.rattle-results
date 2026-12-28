#!/usr/bin/env python3
"""engine-v19-full = v19-topk + guards + parload (s222).

Full candidate stack: five v19-topk stages (s189: i16fix,
fusedrope, argmax, simdquant, topk) + s202 parload as stage 6
(as engine-v19-parload, s218), then s208 P0 guards applied via
engine-v19-guards/transform.py's apply_guards (s217, anchors
already adapted to simdquant/topk/fusedrope; parload touches
only repack_stream/CLI/weights line, no guard site).

All components bit-identical/seeded-identical vs v17; gates:
pp128/gen128 gen_sha 6f9867799d6f at --load-threads 1/2/4,
seeded ids identical to v17, guard cases, zero simplify.
Not stacked: kvf16 (numerics change, engine-v19-kvf16).
Promotion is Jon's call, gated on quiet paired run pricing
guard finite loop + parload t1 concat (bench-quiet s185/s214).
"""
import hashlib
import os
import re
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
V17 = os.path.join(ROOT, "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")
STAGES = ["archive/engine-v18-i16fix", "archive/engine-v18-fusedrope",
          "archive/engine-v18-argmax", "archive/engine-v18-simdquant",
          "archive/engine-v18-topk", "archive/engine-v18-parload"]
MARKERS = ["s181 i16fix", "qk_norm_rope_kv(", "argmax_r32_q6",
           "quantize_block_scalar", "select_topk_masked",
           "fill_q4_groups", "fill_q6_groups", "--load-threads",
           "thread::scope", "guard_finite", "guard_denom"]


def normalize_labels(src):
    src = re.sub(r'println!\("v[^" ]* attn=', 'println!("v17 attn=', src)
    src = re.sub(r"engine_v18\w*", "engine_v17", src)
    src = src.replace("// Base: Engine-v17:", "// Engine-v17:")
    src = src.replace("// Base:\n// Engine-v17:", "// Engine-v17:")
    return src


def run_stage(stage, src):
    path = os.path.join(ROOT, stage, "transform.py")
    mod = types.ModuleType(stage.replace("-", "_"))
    mod.__file__ = path
    exec(compile(open(path).read(), path, "exec"), mod.__dict__)
    in_path = os.path.join(HERE, ".stage_in.rt")
    out_path = os.path.join(HERE, ".stage_out.rt")
    open(in_path, "w").write(normalize_labels(src))
    for attr in ("V17", "SRC"):
        if hasattr(mod, attr):
            setattr(mod, attr, in_path)
    mod.OUT = out_path
    rc = mod.main()
    assert rc in (None, 0), (stage, rc)
    out = open(out_path).read()
    os.remove(in_path)
    os.remove(out_path)
    print(f"stage {stage}: {len(out.splitlines())} lines")
    return out



def apply_guards(src):
    path = os.path.join(ROOT, "engine-v19-guards", "transform.py")
    mod = types.ModuleType("engine_v19_guards_transform")
    mod.__file__ = path
    exec(compile(open(path).read(), path, "exec"), mod.__dict__)
    return mod.apply_guards(src)


def main():
    src = open(V17).read()
    print(f"v17 sha256={hashlib.sha256(src.encode()).hexdigest()}")
    for stage in STAGES:
        src = run_stage(stage, src)
    src = normalize_labels(src)
    src = apply_guards(src)
    for marker in MARKERS:
        assert marker in src, marker
    src = normalize_labels(src)
    assert src.count('println!("v17 attn={}') == 1
    src = src.replace('println!("v17 attn={}',
                      'println!("v19-full attn={}', 1)
    src = src.replace("engine_v17", "engine_v19full")
    anchor = "// Engine-v17: engine-v15 + decode attention GQA"
    assert src.count(anchor) == 1
    src = src.replace(anchor,
                      "// Engine-v19-full: v19-topk stack (s181 i16fix\n"
                      "// + s146 fusedrope + s153 argmax + s183\n"
                      "// simdquant + s182 topk) + s202 parload + s208\n"
                      "// P0 guards (stacked anchor transforms, s222).\n"
                      + anchor, 1)
    open(OUT, "w").write(src)
    print(f"engine.rt {len(src.splitlines())} lines sha256 "
          f"{hashlib.sha256(src.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
