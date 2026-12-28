#!/usr/bin/env python3
"""engine-v14 = engine-v13 + Q4 prefill matmat vector epilogue.

Only change: in matmat_n4_q4 (orig-layout Q4_K prefill, rows%4
dispatch in matmat_q), replace each row's scalar lane epilogue

    s_lane = s_acc_i_0.to_array(); m_lane = m_acc_i_0.to_array();
    for lane: out[(r+i)*T+t] += at.d[b*T+t]
        * (ds[i] * s_lane[lane] as f32 - dmins[i] * m_lane[lane] as f32)

with the vector f32 form (perf-next q6_n8v4 pattern, reload
dv/ov per row):

    dv = Simd::<f32,32>::from_slice(&at.d[b*T+c*32 .. +32])
    ov = Simd::<f32,32>::from_slice(&out[(r+i)*T+c*32 .. +32])
    (ov + dv * (Simd::splat(ds[i]) * s_acc_i_0.cast::<f32>()
        - Simd::splat(dmins[i]) * m_acc_i_0.cast::<f32>()))
        .copy_to_slice(&mut out[(r+i)*T+c*32 .. +32])

Same per-element ops and association: scalar is
out + at.d * ((ds*s) - (dmins*m)); vector is
ov + dv * ((splat(ds)*s) - (splat(dmins)*m)), lane-wise.
i32->f32 cast is the same conversion as `as f32`. Bit-identical
by construction (gen_sha must stay 6f9867799d6f on pp128 gen128).

Rationale (perf-next/README.md): scalar to_array() epilogue in
tiled matmat caused `simplify: the check of SSA form refused a
step` + codegen cliff for Q6 tiles; vector epilogue removed it.
Q4 n4 escaped via s/m split shape, fragile; perf-next follow-up:
Q4 matmat ~11.7 ms/tok prefill, +10% there ~= Q6 slice gain.
Gate: if build.log shows a simplify-refusal note for
matmat_n4_q4, DO NOT SHIP (check.py greps it).

Scope: matmat_rep_q4 (repack prefill), matmat_tlane_q4
fallback, Q6 n8/tlane, decode, attention, norms, RoPE, SiLU,
quantize, sampler, load/repack layouts untouched. Repack pp is
therefore the bench control; orig-drop pp is the claim.
Also labelling only: header banner, usage, `v13 attn=` -> v14.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V13 = os.path.join(HERE, "..", "engine-v13", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")


def sub1(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new, 1)


def old_epilogue(i):
    return f"""                let s_lane = s_acc_{i}_0.to_array();
                let m_lane = m_acc_{i}_0.to_array();
                let mut lane = 0;
                while lane < 32 {{
                    let t = c * 32 + 0 + lane;
                    out[(r + {i}) * t_count + t] += at.d[b * t_count + t] * (ds[{i}] * s_lane[lane] as f32 - dmins[{i}] * m_lane[lane] as f32);
                    lane += 1;
                }}
"""


def new_epilogue(i):
    return f"""                let dv = Simd::<f32, 32>::from_slice(
                    &at.d[b * t_count + c * 32..b * t_count + c * 32 + 32]);
                let ov = Simd::<f32, 32>::from_slice(
                    &out[(r + {i}) * t_count + c * 32..(r + {i}) * t_count + c * 32 + 32]);
                (ov + dv * (Simd::splat(ds[{i}]) * s_acc_{i}_0.cast::<f32>()
                    - Simd::splat(dmins[{i}]) * m_acc_{i}_0.cast::<f32>()))
                    .copy_to_slice(&mut out[(r + {i}) * t_count + c * 32..(r + {i}) * t_count + c * 32 + 32]);
"""


def main():
    src = open(V13).read()
    v13_lines = len(src.splitlines())

    # ---- Q4 n4 vector epilogue, one asserted block per row ----
    for i in range(4):
        src = sub1(src, old_epilogue(i), new_epilogue(i),
                   f"matmat_n4_q4 epilogue row {i}")

    # scope guards: n4 fn has no scalar lane extraction left,
    # exactly 4 vector epilogues; repack/tlane Q4 untouched
    # (their s_lane blocks remain, counted below from v13).
    n4_start = src.index("fn matmat_n4_q4(")
    n4_end = src.index("// ---- n8 Q6:", n4_start)
    n4 = src[n4_start:n4_end]
    assert "to_array" not in n4
    assert n4.count("cast::<f32>()") == 8, n4.count("cast::<f32>()")
    assert n4.count(".copy_to_slice(&mut out[") == 4
    assert src.count("fn matmat_n4_q4(") == 1
    assert src.count("matmat_n4_q4(data, w.rows, w.cols, at, t_count, out);") == 1

    # comment above n4: note the v14 epilogue
    src = sub1(
        src,
        "// epilogue per token-chunk from the S/M vectors, same integer\n"
        "// sums and f32 order as tlane4 => bit-identical. Rows must be\n",
        "// epilogue per token-chunk from the S/M vectors, same integer\n"
        "// sums and f32 order as tlane4 => bit-identical. v14: vector\n"
        "// f32 epilogue ov + dv*(splat(ds)*s.cast - splat(dmin)*m.cast)\n"
        "// replaces scalar to_array() lane loop (perf-next cliff class:\n"
        "// scalar epilogue -> simplify SSA refusal; build log must show\n"
        "// no such note for this fn). Same ops/association per lane.\n"
        "// Rows must be\n",
        "n4 header comment")

    # ---- labelling ----
    subs = [
        ("// Engine-v13: engine-v12 + Q6_K prefill matmat n8 tile\n",
         "// Engine-v14: engine-v13 + Q4_K prefill matmat_n4_q4 vector\n"
         "// f32 epilogue (scalar to_array() lane loop removed; same\n"
         "// per-lane ops/association, bit-identical ids; repack\n"
         "// matmat_rep_q4 untouched). Base:\n"
         "// Engine-v13: engine-v12 + Q6_K prefill matmat n8 tile\n"),
        ("// Usage: engine_v13 <file.gguf>", "// Usage: engine_v14 <file.gguf>"),
        ('eprintln!("usage: engine_v13 <file.gguf>',
         'eprintln!("usage: engine_v14 <file.gguf>'),
        ('println!("v13 attn={} debug={} chunk={} rope_table_bytes={}"',
         'println!("v14 attn={} debug={} chunk={} rope_table_bytes={}"'),
    ]
    for a, b in subs:
        src = sub1(src, a, b, a)

    open(OUT, "w").write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines "
          f"(v13 {v13_lines})")


if __name__ == "__main__":
    sys.exit(main())
