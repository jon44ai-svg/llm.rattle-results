#!/usr/bin/env python3
"""engine-v16 = engine-v15 + Q4 decode slice-meta16-u8.

Recipe from ../perf-decode-next/README.md (stream paired 1.026
[VM t1], projected decode +1.4%, bit-exact, simplify clean):
1. RepQ4Nib64 gains scales16/mins16 Vec<i16> (same
   [rg][blk][j][e|o] order as u8 scales/mins, cast from the
   same scale_min values). u8 arrays kept for prefill
   matmat_rep_q4 / embed_any (zero prefill risk).
   BOTH constructors emit them: convert_q4_nib64 (orig-drop
   repack_one path) and repack_stream (streaming repack path;
   recipe named only the former, struct init forces both).
   repq4nib64_bytes += (scales16+mins16) bytes.
   NOTE size: keeping u8 AND adding i16 copies is +32 B per
   Q4 row-block (+47.7 MB whole model), NOT the +23.9 MB in
   the perf README (that figure = i16 replacing u8, 152->168
   B/block; its "keep u8 ... same total bytes" is arithmetic
   error). Decode traffic is identical either way (kernel
   reads only i16 meta); dropping u8 later needs only the
   two scalar readers (matmat_rep_q4, embed_any) switched
   to scales16/mins16. Reported honestly in README.
2. q4_sm_nib64 body replaced by q4_sm_slice_meta16_u8
   extracted verbatim from ../perf-decode-next/body.rt,
   renamed to q4_sm_nib64, meta.scales->rep.scales16,
   meta.mins->rep.mins16, meta param dropped (matvec
   wrapper unchanged). Slice-hoisted u/scales/mins,
   k-unroll x8 per 16-col half, i16 meta epilogue.
   Same integer ops/order => bit-identical S/M.
Gate: zero simplify notes for q4_sm_nib64 (check.py);
gen_sha 6f9867799d6f pp128 gen128 both modes.
Labelling only otherwise: banner, usage, v15 attn= -> v16.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V15 = os.path.join(HERE, "..", "engine-v15", "engine.rt")
BODY = os.path.join(HERE, "..", "perf-decode-next", "body.rt")
OUT = os.path.join(HERE, "engine.rt")


def sub1(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new, 1)


def main():
    src = open(V15).read()
    v15_lines = len(src.splitlines())

    # ---- struct + bytes ----
    src = sub1(src, """struct RepQ4Nib64 {
    rows: usize,
    cols: usize,
    blocks: usize,
    u: Vec<u8>,
    scales: Vec<u8>,
    mins: Vec<u8>,
    d: Vec<f32>,
    dmin: Vec<f32>,
}""", """struct RepQ4Nib64 {
    rows: usize,
    cols: usize,
    blocks: usize,
    u: Vec<u8>,
    scales: Vec<u8>,
    mins: Vec<u8>,
    scales16: Vec<i16>,
    mins16: Vec<i16>,
    d: Vec<f32>,
    dmin: Vec<f32>,
}""", "RepQ4Nib64 struct")
    src = sub1(src, """fn repq4nib64_bytes(rep: &RepQ4Nib64) -> usize {
    rep.u.len() + rep.scales.len() + rep.mins.len()
        + (rep.d.len() + rep.dmin.len()) * 4
}""", """fn repq4nib64_bytes(rep: &RepQ4Nib64) -> usize {
    rep.u.len() + rep.scales.len() + rep.mins.len()
        + (rep.scales16.len() + rep.mins16.len()) * 2
        + (rep.d.len() + rep.dmin.len()) * 4
}""", "repq4nib64_bytes")

    # ---- convert_q4_nib64: init + emit ----
    src = sub1(src, """        u: vec![0u8; groups * blocks * 256 * 32],
        scales: vec![0u8; groups * blocks * 8 * 64],
        mins: vec![0u8; groups * blocks * 8 * 64],
        d: vec![0.0f32; groups * blocks * 64],
        dmin: vec![0.0f32; groups * blocks * 64],
    };
    let mut row = 0;""", """        u: vec![0u8; groups * blocks * 256 * 32],
        scales: vec![0u8; groups * blocks * 8 * 64],
        mins: vec![0u8; groups * blocks * 8 * 64],
        scales16: vec![0i16; groups * blocks * 8 * 64],
        mins16: vec![0i16; groups * blocks * 8 * 64],
        d: vec![0.0f32; groups * blocks * 64],
        dmin: vec![0.0f32; groups * blocks * 64],
    };
    let mut row = 0;""", "convert_q4_nib64 init")
    src = sub1(src, """                rep.scales[((rg * blocks + b) * 8 + j) * 64 + meta_lane] = scale as u8;
                rep.mins[((rg * blocks + b) * 8 + j) * 64 + meta_lane] = mn as u8;""",
               """                rep.scales[((rg * blocks + b) * 8 + j) * 64 + meta_lane] = scale as u8;
                rep.mins[((rg * blocks + b) * 8 + j) * 64 + meta_lane] = mn as u8;
                rep.scales16[((rg * blocks + b) * 8 + j) * 64 + meta_lane] = scale as i16;
                rep.mins16[((rg * blocks + b) * 8 + j) * 64 + meta_lane] = mn as i16;""",
               "convert_q4_nib64 emit")

    # ---- repack_stream Q4 branch: init + emit ----
    src = sub1(src, """            u: vec![0u8; groups * blocks * 256 * 32],
            scales: vec![0u8; groups * blocks * 8 * 64],
            mins: vec![0u8; groups * blocks * 8 * 64],
            d: vec![0.0f32; groups * blocks * 64],
            dmin: vec![0.0f32; groups * blocks * 64],
        };""", """            u: vec![0u8; groups * blocks * 256 * 32],
            scales: vec![0u8; groups * blocks * 8 * 64],
            mins: vec![0u8; groups * blocks * 8 * 64],
            scales16: vec![0i16; groups * blocks * 8 * 64],
            mins16: vec![0i16; groups * blocks * 8 * 64],
            d: vec![0.0f32; groups * blocks * 64],
            dmin: vec![0.0f32; groups * blocks * 64],
        };""", "repack_stream init")
    src = sub1(src, """                        rep.scales[((rg * blocks + b) * 8 + j) * 64
                            + meta_lane] = scale as u8;
                        rep.mins[((rg * blocks + b) * 8 + j) * 64
                            + meta_lane] = mn as u8;""",
               """                        rep.scales[((rg * blocks + b) * 8 + j) * 64
                            + meta_lane] = scale as u8;
                        rep.mins[((rg * blocks + b) * 8 + j) * 64
                            + meta_lane] = mn as u8;
                        rep.scales16[((rg * blocks + b) * 8 + j) * 64
                            + meta_lane] = scale as i16;
                        rep.mins16[((rg * blocks + b) * 8 + j) * 64
                            + meta_lane] = mn as i16;""",
               "repack_stream emit")
    assert src.count("scales16: vec![0i16;") == 2
    assert src.count("rep.scales16[") == 2 and src.count("rep.mins16[") == 2

    # ---- decode kernel swap: body.rt slice-meta16-u8 verbatim ----
    body = open(BODY).read()
    k_start = body.index("fn q4_sm_slice_meta16_u8(")
    k_end = body.index("\n}\n", k_start) + 3
    kern = body[k_start:k_end]
    assert kern.count("fn q4_sm_slice_meta16_u8(") == 1
    kern = kern.replace(
        "fn q4_sm_slice_meta16_u8(rep: &RepQ4Nib64, rg: usize, b: usize, act: &Q8K, meta: &Meta16)",
        "fn q4_sm_nib64(rep: &RepQ4Nib64, rg: usize, b: usize, act: &Q8K)", 1)
    assert kern.count("meta.scales") == 1 and kern.count("meta.mins") == 1
    kern = kern.replace("meta.scales", "rep.scales16").replace(
        "meta.mins", "rep.mins16")
    assert "meta" not in kern.replace("scales16", "").replace("mins16", "") \
        or "Meta16" not in kern
    assert "Meta16" not in kern and "meta." not in kern

    old_start = src.index("/// r64-nib-x16-u4 (perf-decode2):")
    old_end = src.index("\nfn matvec_nib64_q4(", old_start)
    header = ("/// r64-nib slice-meta16-u8 (perf-decode-next\n"
              "/// q4_sm_slice_meta16_u8 verbatim, renamed; meta\n"
              "/// slices read rep.scales16/mins16): slice-hoisted\n"
              "/// u/scales16/mins16, k-unroll x8 per half, i16 meta\n"
              "/// epilogue. Same layout order/integer ops as v15\n"
              "/// x16-u4, bit-identical S/M. u8 scales/mins kept\n"
              "/// for prefill matmat_rep_q4/embed_any.\n")
    src = src[:old_start] + header + kern + src[old_end:]
    assert src.count("fn q4_sm_nib64(") == 1
    assert src.count("q4_sm_nib64(rep, rg, b, &acts[b])") == 1

    # ---- labelling ----
    subs = [
        ("// Engine-v15: engine-v14 + repack prefill slices (Q6\n",
         "// Engine-v16: engine-v15 + Q4 decode slice-meta16-u8\n"
         "// (perf-decode-next q4_sm_slice_meta16_u8; scales16/\n"
         "// mins16 i16 meta, u8 kept for prefill). Bit-identical.\n"
         "// Base:\n"
         "// Engine-v15: engine-v14 + repack prefill slices (Q6\n"),
        ("// Usage: engine_v15 <file.gguf>", "// Usage: engine_v16 <file.gguf>"),
        ('eprintln!("usage: engine_v15 <file.gguf>',
         'eprintln!("usage: engine_v16 <file.gguf>'),
        ('println!("v15 attn={} debug={} chunk={} rope_table_bytes={}"',
         'println!("v16 attn={} debug={} chunk={} rope_table_bytes={}"'),
    ]
    for a, b in subs:
        src = sub1(src, a, b, a)

    open(OUT, "w").write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines "
          f"(v15 {v15_lines}, kernel {len(kern.splitlines())} lines)")


if __name__ == "__main__":
    sys.exit(main())
