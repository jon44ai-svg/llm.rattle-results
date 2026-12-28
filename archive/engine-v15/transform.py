#!/usr/bin/env python3
"""engine-v15 = engine-v14 + repack prefill slices.

Two slices, both repack-mode prefill only (orig-drop untouched,
bench control):

1. Repack Q6 n8 tile: `rep_q6_n8v` copied VERBATIM from
   ../perf-repack-q6n8/variants.rt (anchor-extracted, renamed
   matmat_rep_q6_n8; prototype paired 1.78x vs matmat_rep_q6
   ffn_down T128 [VM t1], bit-exact vs oracle+control).
   Dispatch in matmat_any rep_kind==2 branch per recipe:
   rep.r == 32 && rep.rows % 32 == 0 && t_count % 32 == 0
   -> n8, else current matmat_rep_q6 fallback.
2. Repack Q4 vector epilogue: in matmat_rep_q4 replace each
   row's scalar lane epilogue (same shape v14 fixed in orig
   matmat_n4_q4, accumulators s_acc_i/m_acc_i) with
       ov + dv * (splat(ds[i]) * s_acc_i.cast::<f32>()
                  - splat(dmins[i]) * m_acc_i.cast::<f32>())
   Scalar: out += at.d * (ds[i]*s - dmins[i]*m); same per-lane
   ops/association, i32->f32 cast == `as f32`: bit-identical.

Gate: build.log must show zero simplify-refusal notes for
matmat_rep_q6_n8 / matmat_rep_q4 (check.py greps; else NO-SHIP
that slice). gen_sha must stay 6f9867799d6f (pp128 gen128).
Labelling only otherwise: banner, usage, `v14 attn=` -> v15.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V14 = os.path.join(HERE, "..", "engine-v14", "engine.rt")
VARIANTS = os.path.join(HERE, "..", "perf-repack-q6n8", "variants.rt")
OUT = os.path.join(HERE, "engine.rt")


def sub1(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new, 1)


def old_epilogue(i):
    return f"""                    let s_lane = s_acc_{i}.to_array();
                    let m_lane = m_acc_{i}.to_array();
                    let mut lane = 0;
                    while lane < 32 {{
                        let t = c * 32 + lane;
                        out[(r + {i}) * t_count + t] += at.d[b * t_count + t]
                            * (ds[{i}] * s_lane[lane] as f32
                                - dmins[{i}] * m_lane[lane] as f32);
                        lane += 1;
                    }}
"""


def new_epilogue(i):
    return f"""                    let dv = Simd::<f32, 32>::from_slice(
                        &at.d[b * t_count + c * 32..b * t_count + c * 32 + 32]);
                    let ov = Simd::<f32, 32>::from_slice(
                        &out[(r + {i}) * t_count + c * 32..(r + {i}) * t_count + c * 32 + 32]);
                    (ov + dv * (Simd::splat(ds[{i}]) * s_acc_{i}.cast::<f32>()
                        - Simd::splat(dmins[{i}]) * m_acc_{i}.cast::<f32>()))
                        .copy_to_slice(&mut out[(r + {i}) * t_count + c * 32..(r + {i}) * t_count + c * 32 + 32]);
"""


def main():
    src = open(V14).read()
    v14_lines = len(src.splitlines())

    # ---- slice 2: repack Q4 vector epilogue, asserted per row ----
    for i in range(4):
        src = sub1(src, old_epilogue(i), new_epilogue(i),
                   f"matmat_rep_q4 epilogue row {i}")
    rq4_start = src.index("fn matmat_rep_q4(")
    rq4_end = src.index("/// Batched prefill matmat reading r32-i8", rq4_start)
    rq4 = src[rq4_start:rq4_end]
    assert "to_array" not in rq4
    assert rq4.count("cast::<f32>()") == 8, rq4.count("cast::<f32>()")
    assert rq4.count(".copy_to_slice(&mut out[") == 4

    # ---- slice 1: rep_q6_n8v verbatim, renamed ----
    var = open(VARIANTS).read()
    n8_start = var.index("fn rep_q6_n8v(")
    n8_end = var.index("\n}\n", n8_start) + 3
    n8 = var[n8_start:n8_end]
    assert n8.count("fn rep_q6_n8v(") == 1 and "to_array" not in n8
    n8 = n8.replace("fn rep_q6_n8v(", "fn matmat_rep_q6_n8(", 1)
    header = (
        "/// Repack Q6 prefill R=8 row tile (perf-repack-q6n8\n"
        "/// rep_q6_n8v verbatim, renamed): same wc_all transpose,\n"
        "/// integer order and epilogue association\n"
        "/// (ov + dv*splat(d)*t_acc.cast) as matmat_rep_q6 scalar\n"
        "/// at.d*d*t_arr => bit-identical. Act load+cast shared\n"
        "/// across 8 rows. Requires r==32, rows%32, t_count%32\n"
        "/// (dispatch in matmat_any; fallback matmat_rep_q6).\n")
    anchor = ("/// Prefill matmat dispatch: arena (orig-drop mode, before drop)\n")
    src = sub1(src, anchor, header + n8 + "\n" + anchor, "insert n8 fn")
    assert src.count("fn matmat_rep_q6_n8(") == 1

    # ---- dispatch ----
    src = sub1(
        src,
        """    } else if w.rep_kind == 2 {
        matmat_rep_q6(&store.q6[w.rep_idx], at, t_count,
                      &mut out[..w.rows * t_count]);
""",
        """    } else if w.rep_kind == 2 {
        let rep = &store.q6[w.rep_idx];
        if rep.r == 32 && rep.rows % 32 == 0 && t_count % 32 == 0 {
            matmat_rep_q6_n8(rep, at, t_count,
                             &mut out[..w.rows * t_count]);
        } else {
            matmat_rep_q6(rep, at, t_count,
                          &mut out[..w.rows * t_count]);
        }
""",
        "matmat_any rep_kind==2 dispatch")
    assert src.count("matmat_rep_q6_n8(rep, at, t_count,") == 1
    assert src.count("matmat_rep_q6(rep, at, t_count,") == 1

    # ---- labelling ----
    subs = [
        ("// Engine-v14: engine-v13 + Q4_K prefill matmat_n4_q4 vector\n",
         "// Engine-v15: engine-v14 + repack prefill slices (Q6\n"
         "// matmat_rep_q6_n8 tile, perf-repack-q6n8 rep_q6_n8v;\n"
         "// Q4 matmat_rep_q4 vector f32 epilogue). Same ops/\n"
         "// association, bit-identical ids; orig-drop untouched.\n"
         "// Base:\n"
         "// Engine-v14: engine-v13 + Q4_K prefill matmat_n4_q4 vector\n"),
        ("// Usage: engine_v14 <file.gguf>", "// Usage: engine_v15 <file.gguf>"),
        ('eprintln!("usage: engine_v14 <file.gguf>',
         'eprintln!("usage: engine_v15 <file.gguf>'),
        ('println!("v14 attn={} debug={} chunk={} rope_table_bytes={}"',
         'println!("v15 attn={} debug={} chunk={} rope_table_bytes={}"'),
    ]
    for a, b in subs:
        src = sub1(src, a, b, a)

    open(OUT, "w").write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines "
          f"(v14 {v14_lines}, n8 fn {len(n8.splitlines())} lines)")


if __name__ == "__main__":
    sys.exit(main())
