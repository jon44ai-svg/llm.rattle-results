#!/usr/bin/env python3
"""engine-v19-guards = engine-v19-topk stack + s208 P0 guards (s217).

Stacks the same five v18 transforms as engine-v19-topk (s189:
i16fix, fusedrope, argmax, simdquant, topk), then applies the
s208 extreme guards (docs/PRODUCER-OBLIGATIONS.md P0 #1-#5)
with anchors adapted to the stacked source, because the s208
transform anchors on v17 text that simdquant/topk replace:

- P0 #1 quantizer H: simdquant's SIMD quantize_block is the
  choke point now. A NaN never wins simd_max, so finiteness is
  a scalar per-element guard loop at entry (honest cost: 256
  branches/block, quiet re-bench owed); tiny-amax check after
  the SIMD amax reduction. The dead scalar reference
  quantize_block_scalar gets the same guards in its own loop.
- P0 #3 ss finite: the 3 v17 norm sites plus the 2 ss sites
  fusedrope's qk_norm_rope_kv introduced (q and k loops),
  which s208 could not see.
- P0 #2 denom (6 attn + sampler), #4 stale-acts poison,
  #5 NaN temp: anchors survive the stack unchanged.

Guards only fail() on inputs that silently produced wrong
answers; normal-path arithmetic untouched, so gen_sha must
stay 6f9867799d6f and seeded ids identical to v17.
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
          "archive/engine-v18-topk"]
MARKERS = ["s181 i16fix", "qk_norm_rope_kv(", "argmax_r32_q6",
           "quantize_block_scalar", "select_topk_masked",
           "guard_finite", "guard_denom"]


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


def sub(src, old, new, what, count=1):
    assert src.count(old) == count, (what, src.count(old), count)
    return src.replace(old, new)


def apply_guards(src):
    # Helpers + P0 #1 on the scalar reference quantizer.
    src = sub(src, """fn quantize_block_scalar(x: &[f32], out: &mut Q8K) {
    // x.len() == 256. Signed max by amax, first wins ties (ggml `>`).
    let mut max: f32 = 0.0;
    let mut amax: f32 = 0.0;
    let mut j = 0;
    while j < 256 {
        let ax = if x[j] < 0.0 { -x[j] } else { x[j] };
        if ax > amax {
            amax = ax;
            max = x[j];
        }
        j += 1;
    }""", """/// s208 P0 guards (docs/PRODUCER-OBLIGATIONS.md), stacked on
/// v19-topk (s217): fail loudly on extremes that silently
/// produced wrong answers. x*0==0 iff x finite (inf/NaN give
/// NaN); no is_finite needed.
fn guard_finite(x: f32, what: &str) {
    if x * 0.0 != 0.0 {
        fail(format!("guard: {} not finite", what));
    }
}

/// Softmax denom must be > 0 and finite: all--inf/+inf/NaN scores
/// or sentinel underflow made denom 0/NaN and NaN'd every output.
fn guard_denom(denom: f32) {
    if !(denom > 0.0) || denom * 0.0 != 0.0 {
        fail(format!("guard: softmax denom not positive finite"));
    }
}

fn quantize_block_scalar(x: &[f32], out: &mut Q8K) {
    // x.len() == 256. Signed max by amax, first wins ties (ggml `>`).
    let mut max: f32 = 0.0;
    let mut amax: f32 = 0.0;
    let mut j = 0;
    while j < 256 {
        // P0 #1 hypothesis H: every activation finite, checked
        // per element (a NaN never wins amax).
        guard_finite(x[j], "quantize_block activation");
        let ax = if x[j] < 0.0 { -x[j] } else { x[j] };
        if ax > amax {
            amax = ax;
            max = x[j];
        }
        j += 1;
    }
    // H, second half: amax == 0 or >= 2^-121, else iscale =
    // -127/max overflows to inf and d/qs collapse (s174).
    if amax != 0.0 && amax < 3.7615819e-37 {
        fail(format!("guard: quantize_block amax tiny nonzero"));
    }""", "guard helpers + scalar quantizer H")

    # P0 #1 on the live SIMD quantize_block (simdquant): scalar
    # finite loop at entry (NaN never wins simd_max), tiny-amax
    # after the amax reduction, before the amax==0 return.
    src = sub(src, """fn quantize_block(x: &[f32], out: &mut Q8K) {
    assert!(x.len() == 256);""",
              """fn quantize_block(x: &[f32], out: &mut Q8K) {
    assert!(x.len() == 256);
    // P0 #1 H, finite half: per element, since a NaN never
    // wins the SIMD amax below and would void AllQ8 silently.
    let mut gj = 0;
    while gj < 256 {
        guard_finite(x[gj], "quantize_block activation");
        gj += 1;
    }""", "SIMD quantizer finite guard")
    src = sub(src, """    let avx = Simd::<f32, 8>::splat(amax);""",
              """    // P0 #1 H, tiny half: amax == 0 or >= 2^-121 (s174).
    if amax != 0.0 && amax < 3.7615819e-37 {
        fail(format!("guard: quantize_block amax tiny nonzero"));
    }
    let avx = Simd::<f32, 8>::splat(amax);""",
              "SIMD quantizer tiny-amax guard")

    # P0 #4: poison stale acts on the cols%256 fallback.
    src = sub(src, """    if cols % 256 != 0 {
        return;
    }""", """    if cols % 256 != 0 {
        // P0 #4: poison acts so stale Q8K blocks consumed by
        // mistake propagate NaN loudly instead of stale values.
        let mut b = 0;
        while b < acts.len() {
            acts[b].d = f32::from_bits(0x7fc0_0000);
            b += 1;
        }
        return;
    }""", "stale acts poison")

    # P0 #3: RMSNorm ss finite, 3 v17 sites + fusedrope's 2.
    src = sub(src, """    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    i = 0;
    while i < n {
        y[i] = x[i] * w[i] * inv;
        i += 1;
    }
}""", """    guard_finite(ss, "rmsnorm_into ss");
    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    i = 0;
    while i < n {
        y[i] = x[i] * w[i] * inv;
        i += 1;
    }
}""", "rmsnorm_into ss guard")
    src = sub(src, """        let inv = 1.0 / (ss / (d as f32) + eps).sqrt();""",
              """        guard_finite(ss, "head_norm_fast ss");
        let inv = 1.0 / (ss / (d as f32) + eps).sqrt();""",
              "head_norm_fast ss guard")
    src = sub(src, """    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    if n % 256 != 0 {""",
              """    guard_finite(ss, "rmsnorm_quant_fused ss");
    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    if n % 256 != 0 {""", "rmsnorm_quant_fused ss guard")
    src = sub(src, """        let inv = Simd::<f32, 16>::splat(
            1.0 / (ss / (d as f32) + eps).sqrt());""",
              """        guard_finite(ss, "qk_norm_rope_kv ss");
        let inv = Simd::<f32, 16>::splat(
            1.0 / (ss / (d as f32) + eps).sqrt());""",
              "qk_norm_rope_kv ss guards", count=2)

    # P0 #2: denom guard after every attention softmax loop.
    paired8 = """        s = 0;
        while s <= pos {
            probs[s] = (scores[s] - mx).exp();
            denom += probs[s];
            probs_b[s] = (scores_b[s] - mx_b).exp();
            denom_b += probs_b[s];
            s += 1;
        }
"""
    src = sub(src, paired8, paired8 +
              "        guard_denom(denom);\n        guard_denom(denom_b);\n",
              "attn_decode_pair denom")
    paired12 = """            s = 0;
            while s <= pos {
                probs[s] = (scores[s] - mx).exp();
                denom += probs[s];
                probs_b[s] = (scores_b[s] - mx_b).exp();
                denom_b += probs_b[s];
                s += 1;
            }
"""
    src = sub(src, paired12, paired12 +
              "            guard_denom(denom);\n"
              "            guard_denom(denom_b);\n",
              "attn_prefill_pair denom")
    for indent, bound, what in ((8, "pos", "attn_decode_simd"),
                                (4, "pos", "attn_head_prefill_simd"),
                                (24, "pos_t", "prefill scalar attn"),
                                (16, "pos", "decode scalar attn")):
        pad = " " * indent
        loop = (f"{pad}s = 0;\n"
                f"{pad}while s <= {bound} {{\n"
                f"{pad}    probs[s] = (scores[s] - mx).exp();\n"
                f"{pad}    denom += probs[s];\n"
                f"{pad}    s += 1;\n"
                f"{pad}}}\n")
        src = sub(src, loop, loop + f"{pad}guard_denom(denom);\n", what)

    # P0 #5 + sampler denom.
    src = sub(src, """    -> usize {
    assert!(want_top5 || temp > 0.0);""",
              """    -> usize {
    if temp != temp {
        fail(format!("guard: sampler temp is NaN"));
    }
    assert!(want_top5 || temp > 0.0);""", "NaN temp guard")
    src = sub(src, """    let r = ((rng_next(rng) >> 40) as f32) / 16777216.0;""",
              """    guard_denom(denom);
    let r = ((rng_next(rng) >> 40) as f32) / 16777216.0;""",
              "sampler denom guard")

    assert src.count("guard_denom(denom)") == 7  # 6 attn + sampler
    assert src.count("guard_denom(denom_b)") == 2
    assert src.count("guard_finite(ss") == 5  # 3 v17 + 2 fusedrope
    assert src.count('guard_finite(x[j]') == 1  # scalar reference
    assert src.count('guard_finite(x[gj]') == 1  # live SIMD path
    assert "mul_add" not in src
    return src


def main():
    src = open(V17).read()
    print(f"v17 sha256={hashlib.sha256(src.encode()).hexdigest()}")
    for stage in STAGES:
        src = run_stage(stage, src)
    src = normalize_labels(src)
    src = apply_guards(src)
    for marker in MARKERS:
        assert marker in src, marker
    assert src.count('println!("v17 attn={}') == 1
    src = src.replace('println!("v17 attn={}',
                      'println!("v19-guards attn={}', 1)
    src = src.replace("engine_v17", "engine_v19guards")
    anchor = "// Engine-v17: engine-v15 + decode attention GQA"
    assert src.count(anchor) == 1
    src = src.replace(anchor,
                      "// Engine-v19-guards: v19-topk stack (s189) +\n"
                      "// s208 P0 extreme guards, anchors adapted to\n"
                      "// simdquant/topk/fusedrope (s217).\n"
                      + anchor, 1)
    open(OUT, "w").write(src)
    print(f"engine.rt {len(src.splitlines())} lines sha256 "
          f"{hashlib.sha256(src.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
