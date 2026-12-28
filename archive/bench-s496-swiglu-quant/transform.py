#!/usr/bin/env python3
"""s496: shipped engine-v19-kvauto + decode block-staged SwiGLU
fuse quantize. Two variants (dfact: act block slice staging,
act stays filled; dftmp: [f32;256] staging, act unwritten on
ffn%256==0 path). Anchor-asserted; quantize_block shipped code,
silu expression/order unchanged per element. Prefill untouched."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
src = open(SRC).read()
assert "swiglu_quant_decode_fused" not in src

FN_ANCHOR = """/// Fused RMSNorm + Q8_K quantize (decode):"""
assert src.count(FN_ANCHOR) == 1

CALL_OLD = """            i = 0;
            while i < ffn {
                act[i] = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
                i += 1;
            }
            matvec_rep(&store, &fb, lw.wdown, &act, &mut proj, &mut acts, &mut qstats);"""
assert src.count(CALL_OLD) == 1, f"call anchor {src.count(CALL_OLD)}"
CALL_NEW = """            swiglu_quant_decode_fused(&gate, &up, ffn, &mut act,
                                      &mut acts, &mut qstats);
            matvec_q_rep(&store, &fb, lw.wdown, &act, &acts, &mut proj);"""

def make_fn(silu_body, stage_decl):
    return f"""/// s496 block-staged fused SwiGLU+quantize (decode): per
/// 256-block silu into a contiguous staging block (same f32
/// expression/order), unchanged quantize_block into acts[b].
/// ffn%256!=0: shipped silu loop fills act, acts poisoned as
/// quantize_input does (rep_kind!=0 impossible there: repack
/// requires cols%256==0 and wdown.cols=ffn, so scalar fallback
/// reads act). Stats calls/blocks as quantize_input; ns
/// excludes this quantize (no per-block clock, s466 shape).
fn swiglu_quant_decode_fused(gate: &[f32], up: &[f32], ffn: usize,
                             act: &mut [f32], acts: &mut [Q8K],
                             stats: &mut QuantStats) {{
    if ffn % 256 != 0 {{
        let mut i = 0;
        while i < ffn {{
            act[i] = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
            i += 1;
        }}
        let mut b = 0;
        while b < acts.len() {{
            acts[b].d = f32::from_bits(0x7fc0_0000);
            b += 1;
        }}
        return;
    }}
    assert!(acts.len() >= ffn / 256);
{stage_decl}    let mut b = 0;
    while b < ffn / 256 {{
{silu_body}        b += 1;
    }}
    stats.calls += 1;
    stats.blocks += ffn / 256;
}}

"""

DFACT_SILU = """        let mut i = 0;
        while i < 256 {
            let g = gate[b * 256 + i];
            act[b * 256 + i] = (g / (1.0 + (-g).exp()))
                * up[b * 256 + i];
            i += 1;
        }
        quantize_block(&act[b * 256..(b + 1) * 256], &mut acts[b]);
"""
DFTMP_SILU = """        let mut i = 0;
        while i < 256 {
            let g = gate[b * 256 + i];
            stage[i] = (g / (1.0 + (-g).exp())) * up[b * 256 + i];
            i += 1;
        }
        quantize_block(&stage[0..256], &mut acts[b]);
"""

for name, silu, decl in [
    ("dfact", DFACT_SILU, ""),
    ("dftmp", DFTMP_SILU, "    let mut stage = [0.0f32; 256];\n"),
]:
    out = src.replace(FN_ANCHOR, make_fn(silu, decl) + FN_ANCHOR)
    out = out.replace(CALL_OLD, CALL_NEW)
    assert out != src and out.count("swiglu_quant_decode_fused") == 2
    # prefill silu untouched: its exact block still present once
    assert out.count("gate_c[t * ffn + i]") == 1
    path = os.path.join(HERE, f"engine_{name}.rt")
    open(path, "w").write(out)
    print(f"engine_{name}.rt {len(out.splitlines())} lines "
          f"(src {len(src.splitlines())})")
