#!/usr/bin/env python3
"""engine-v19-parload = engine-v19-topk stack + s202 parload (s218).

Six stacked v18 anchor transforms on engine-v17, in order:
  s181 engine-v18-i16fix    (i16 reduce wrap fix, exact)
  s146 engine-v18-fusedrope  (fused QK-norm+RoPE+KV append)
  s153 engine-v18-argmax     (fused greedy argmax, Q6 repack)
  s183 engine-v18-simdquant  (SIMD quantize_block, bit-identical)
  s182 engine-v18-topk       (threshold-select top-k sampler)
  s202 engine-v18-parload    (parallel repack_stream load,
                              --load-threads, byte-identical store)

Stages 1-5 reproduce engine-v19-topk (s189); stage 6 adds the
parallel loader. Parload's anchors (repack_stream body, CLI arg
plumbing, weights line) are untouched by stages 1-5, so no
adaptation is needed: each stage is the sibling dir's own
anchor-asserted transform.py executed with input/output
redirected to a stage file, every anchor assertion still fires.
Between stages only labelling is normalized back to the v17 form
(banner string, engine_v18* names) because each stage asserts
the v17 label. Final labelling: v19-parload / engine_v19parload.

All six are bit-identical/seeded-identical vs v17 individually;
gate here: greedy pp128/gen128 gen_sha 6f9867799d6f at
--load-threads 1/2/4, seeded temp/top-k ids identical to v17,
Paris, zero simplify notes.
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
           "thread::scope"]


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


def main():
    src = open(V17).read()
    print(f"v17 sha256={hashlib.sha256(src.encode()).hexdigest()}")
    for stage in STAGES:
        src = run_stage(stage, src)
    for marker in MARKERS:
        assert marker in src, marker
    src = normalize_labels(src)
    assert src.count('println!("v17 attn={}') == 1
    src = src.replace('println!("v17 attn={}',
                      'println!("v19-parload attn={}', 1)
    src = src.replace("engine_v17", "engine_v19parload")
    anchor = "// Engine-v17: engine-v15 + decode attention GQA"
    assert src.count(anchor) == 1
    src = src.replace(anchor,
                      "// Engine-v19-parload: v19-topk stack (s181\n"
                      "// i16fix + s146 fusedrope + s153 argmax +\n"
                      "// s183 simdquant + s182 topk) + s202 parload\n"
                      "// (stacked anchor transforms, s218).\n"
                      + anchor, 1)
    open(OUT, "w").write(src)
    print(f"engine.rt {len(src.splitlines())} lines sha256 "
          f"{hashlib.sha256(src.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
