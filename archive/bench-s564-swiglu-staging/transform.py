#!/usr/bin/env python3
"""s564: shipped engine-v19-kvauto + block-staged prefill SwiGLU fuse
quantize. Two variants (ftmp: [f32;256] staging, act_c unwritten;
fact: act_c block slice staging). Anchor-asserted; quantize_block
and the ActsT scatter are the shipped code, silu expression/order
unchanged per element."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
src = open(SRC).read()

FN_ANCHOR = """/// One 8x8 tile: out[(r0+i)*t_count + t0 .. +8] for i in 0..8"""
assert src.count(FN_ANCHOR) == 1

CALL_OLD = """                t = 0;
                while t < n {
                    i = 0;
                    while i < ffn {
                        let g = gate_c[t * ffn + i];
                        act_c[t * ffn + i] =
                            (g / (1.0 + (-g).exp())) * act_c[t * ffn + i];
                        i += 1;
                    }
                    t += 1;
                }
                quantize_repack(&act_c, n, t_count, ffn, &mut at, &mut qstats);"""
assert src.count(CALL_OLD) == 1, f"call anchor {src.count(CALL_OLD)}"
CALL_NEW = """                swiglu_quant_repack_fused(&gate_c, &mut act_c, n,
                                          t_count, ffn, &mut at,
                                          &mut qstats);"""

SCATTER = """            at.d[b * t_count + t] = tmpq.d;
            let mut j = 0;
            while j < 16 {
                at.bsums[(b * 16 + j) * t_count + t] = tmpq.bsums[j];
                j += 1;
            }
            let mut i = 0;
            while i < 256 {
                at.qs[(b * 256 + i) * t_count + t] = tmpq.qs[i];
                i += 1;
            }"""

def make_fn(silu_body, stage_decl):
    return f"""/// s564 block-staged fused SwiGLU+quantize (prefill): per
/// (token, 256-block) silu into a contiguous staging block (same
/// f32 expression/order), unchanged quantize_block, scatter to
/// ActsT exactly as quantize_repack; tail lanes zeroed. Stats
/// calls/blocks as quantize_repack; ns excludes this quantize.
fn swiglu_quant_repack_fused(gate: &[f32], up: &mut [f32], n: usize,
                             t_count: usize, ffn: usize,
                             at: &mut ActsT, stats: &mut QuantStats) {{
    assert!(ffn % 256 == 0);
    let blocks = ffn / 256;
    let mut tmpq = q8k_zero();
{stage_decl}    let mut t = 0;
    while t < t_count {{
        let mut b = 0;
        while b < blocks {{
            if t < n {{
{silu_body}            }} else {{
                tmpq = q8k_zero();
            }}
{SCATTER}
            b += 1;
        }}
        t += 1;
    }}
    stats.calls += n;
    stats.blocks += n * blocks;
}}

"""

FTMP_SILU = """                let mut i = 0;
                while i < 256 {
                    let g = gate[t * ffn + b * 256 + i];
                    stage[i] = (g / (1.0 + (-g).exp()))
                        * up[t * ffn + b * 256 + i];
                    i += 1;
                }
                quantize_block(&stage[0..256], &mut tmpq);
"""
FACT_SILU = """                let mut i = 0;
                while i < 256 {
                    let g = gate[t * ffn + b * 256 + i];
                    up[t * ffn + b * 256 + i] =
                        (g / (1.0 + (-g).exp()))
                        * up[t * ffn + b * 256 + i];
                    i += 1;
                }
                quantize_block(
                    &up[t * ffn + b * 256..t * ffn + (b + 1) * 256],
                    &mut tmpq);
"""

for name, silu, decl in [
    ("ftmp", FTMP_SILU, "    let mut stage = [0.0f32; 256];\n"),
    ("fact", FACT_SILU, ""),
]:
    out = src.replace(FN_ANCHOR, make_fn(silu, decl) + FN_ANCHOR)
    out = out.replace(CALL_OLD, CALL_NEW)
    assert out != src and "swiglu_quant_repack_fused" in out
    path = os.path.join(HERE, f"engine_{name}.rt")
    open(path, "w").write(out)
    print(f"engine_{name}.rt {len(out.splitlines())} lines "
          f"(src {len(src.splitlines())})")
