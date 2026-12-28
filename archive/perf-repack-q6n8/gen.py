#!/usr/bin/env python3
"""Generate repack-Q6 (r32-i8) prefill matmat tile variants -> variants.rt.

All variants: same integer order as engine-v13 matmat_rep_q6
(acc_a k=0..8, acc_b k=8..16, widen per 16-group, t_acc += dvec*scale,
j ascending), vector f32 epilogue (dv * splat(d)) * t_acc.cast::<f32>()
== scalar at.d * d * t_arr association, b ascending into out.
=> bit-identical to matmat_rep_q6 by construction (harness verifies).

  rep_q6_n4v     R=4 tile, wc_all transpose kept (control's transpose)
  rep_q6_n8v     R=8 tile, wc_all transpose kept  (the analogue)
  rep_q6_n8direct R=8 tile, no transpose: splat rep.c strided directly
  rep_q6_n8vc    R=8 tile, transpose kept, c-chunk loop outside tile loop
                 (act read once per (rg,b); ds/scales hoisted for 32 lanes)
Named accumulators throughout (perf-next cliff lesson); no to_array,
no scalar epilogue.
"""
import pathlib

here = pathlib.Path(__file__).parent


def tile_body(R, weight_expr, indent):
    """c-chunk body assuming lane0, r, ds[..], scales[..][..], b, c in scope.
    weight_expr(i) -> scalar i16 expr for row lane0+i at (j,k)."""
    p = " " * indent
    L = []
    for i in range(R):
        L.append(f"{p}let mut t_acc_{i} = Simd::<i32, 32>::splat(0);")
    L.append(f"{p}let mut j = 0;")
    L.append(f"{p}while j < 16 {{")
    for i in range(R):
        L.append(f"{p}    let mut acc_a_{i} = Simd::<i16, 32>::splat(0);")
        L.append(f"{p}    let mut acc_b_{i} = Simd::<i16, 32>::splat(0);")
    for acc, klo, khi in (("acc_a", 0, 8), ("acc_b", 8, 16)):
        L.append(f"{p}    let mut k = {klo};")
        L.append(f"{p}    while k < {khi} {{")
        L.append(f"{p}        let col = b * 256 + j * 16 + k;")
        L.append(f"{p}        let act = Simd::<i8, 32>::from_slice(")
        L.append(f"{p}            &at.qs[col * t_count + c * 32")
        L.append(f"{p}                ..col * t_count + c * 32 + 32]).cast::<i16>();")
        for i in range(R):
            L.append(f"{p}        {acc}_{i} += act * Simd::splat({weight_expr(i)});")
        L.append(f"{p}        k += 1;")
        L.append(f"{p}    }}")
    for i in range(R):
        L.append(f"{p}    let dvec_{i} = acc_a_{i}.cast::<i32>() + acc_b_{i}.cast::<i32>();")
        L.append(f"{p}    t_acc_{i} += dvec_{i} * Simd::splat(scales[{i}][j]);")
    L.append(f"{p}    j += 1;")
    L.append(f"{p}}}")
    L.append(f"{p}let dv = Simd::<f32, 32>::from_slice(")
    L.append(f"{p}    &at.d[b * t_count + c * 32..b * t_count + c * 32 + 32]);")
    for i in range(R):
        L.append(f"{p}let ov = Simd::<f32, 32>::from_slice(")
        L.append(f"{p}    &out[(r + {i}) * t_count + c * 32..(r + {i}) * t_count + c * 32 + 32]);")
        L.append(f"{p}(ov + dv * Simd::splat(ds[{i}]) * t_acc_{i}.cast::<f32>())")
        L.append(f"{p}    .copy_to_slice(&mut out[(r + {i}) * t_count + c * 32..(r + {i}) * t_count + c * 32 + 32]);")
    return L


def meta_load(R, indent, ds_name="ds", sc_name="scales", lane_expr="lane0 + i"):
    p = " " * indent
    return [
        f"{p}let mut {ds_name} = [0.0f32; {R}];",
        f"{p}let mut {sc_name} = [[0i32; 16]; {R}];",
        f"{p}let mut i = 0;",
        f"{p}while i < {R} {{",
        f"{p}    {ds_name}[i] = rep.d[(rg * blocks + b) * 32 + {lane_expr}];",
        f"{p}    let mut j = 0;",
        f"{p}    while j < 16 {{",
        f"{p}        {sc_name}[i][j] = rep.scales",
        f"{p}            [((rg * blocks + b) * 16 + j) * 32 + {lane_expr}] as i32;",
        f"{p}        j += 1;",
        f"{p}    }}",
        f"{p}    i += 1;",
        f"{p}}}",
    ]


TRANSPOSE = [
    "            let c_base = (rg * blocks + b) * 256 * 32;",
    "            let mut pos = 0;",
    "            while pos < 256 {",
    "                let mut lane = 0;",
    "                while lane < 32 {",
    "                    wc_all[pos][lane] =",
    "                        rep.c[c_base + pos * 32 + lane] as i16;",
    "                    lane += 1;",
    "                }",
    "                pos += 1;",
    "            }",
]


def header(name, doc):
    return [
        f"/// {doc}",
        f"fn {name}(rep: &RepQ6, at: &ActsT, t_count: usize,",
        "                 out: &mut [f32]) {",
        "    assert!(rep.r == 32 && rep.rows % 32 == 0 && t_count % 32 == 0);",
        "    let blocks = rep.blocks;",
        "    let groups = rep.rows / 32;",
        "    let mut i = 0;",
        "    while i < out.len() { out[i] = 0.0; i += 1; }",
    ]


def variant_tile_outer(name, R, direct):
    doc = (f"R={R} row tile over r32-i8, "
           + ("direct rep.c splats, no wc_all transpose."
              if direct else "control wc_all transpose kept.")
           + " Act load+cast shared across tile; vector epilogue.")
    L = header(name, doc)
    if not direct:
        L.append("    let mut wc_all = [[0i16; 32]; 256];")
    L += [
        "    let mut rg = 0;",
        "    while rg < groups {",
        "        let mut b = 0;",
        "        while b < blocks {",
    ]
    if direct:
        L.append("            let c_base = (rg * blocks + b) * 256 * 32;")
    else:
        L += TRANSPOSE
    L += [
        "            let mut tile = 0;",
        f"            while tile < {32 // R} {{",
        f"                let lane0 = tile * {R};",
        "                let r = rg * 32 + lane0;",
    ]
    L += meta_load(R, 16)
    L += [
        "                let mut c = 0;",
        "                while c < t_count / 32 {",
    ]
    if direct:
        wexpr = lambda i: f"rep.c[c_base + (j * 16 + k) * 32 + lane0 + {i}] as i16"
    else:
        wexpr = lambda i: f"wc_all[j * 16 + k][lane0 + {i}]"
    L += tile_body(R, wexpr, 20)
    L += [
        "                    c += 1;",
        "                }",
        "                tile += 1;",
        "            }",
        "            b += 1;",
        "        }",
        "        rg += 1;",
        "    }",
        "}",
        "",
    ]
    return L


def variant_c_outer(name, R=8):
    L = header(name, f"R={R} tile, transpose kept, c loop outside tile loop "
                     "(act streamed once per (rg,b); meta hoisted 32 lanes).")
    L.append("    let mut wc_all = [[0i16; 32]; 256];")
    L += [
        "    let mut rg = 0;",
        "    while rg < groups {",
        "        let mut b = 0;",
        "        while b < blocks {",
    ]
    L += TRANSPOSE
    L += meta_load(32, 12, ds_name="ds_all", sc_name="scales_all",
                   lane_expr="i")
    L += [
        "            let mut c = 0;",
        "            while c < t_count / 32 {",
        "                let mut tile = 0;",
        f"                while tile < {32 // R} {{",
        f"                    let lane0 = tile * {R};",
        "                    let r = rg * 32 + lane0;",
        f"                    let mut ds = [0.0f32; {R}];",
        f"                    let mut scales = [[0i32; 16]; {R}];",
        "                    let mut i = 0;",
        f"                    while i < {R} {{",
        "                        ds[i] = ds_all[lane0 + i];",
        "                        let mut j = 0;",
        "                        while j < 16 {",
        "                            scales[i][j] = scales_all[lane0 + i][j];",
        "                            j += 1;",
        "                        }",
        "                        i += 1;",
        "                    }",
    ]
    L += tile_body(R, lambda i: f"wc_all[j * 16 + k][lane0 + {i}]", 20)
    L += [
        "                    tile += 1;",
        "                }",
        "                c += 1;",
        "            }",
        "            b += 1;",
        "        }",
        "        rg += 1;",
        "    }",
        "}",
        "",
    ]
    return L


def variant_lane_major(name, R):
    """Transpose into wc_lane[lane][pos] (contiguous per row, like orig
    wc[256]) instead of control wc_all[pos][lane] (64B-stride splats)."""
    L = header(name, f"R={R} tile, lane-major wc_lane[lane][pos] transpose.")
    L.append("    let mut wc_lane = [[0i16; 256]; 32];")
    L += [
        "    let mut rg = 0;",
        "    while rg < groups {",
        "        let mut b = 0;",
        "        while b < blocks {",
        "            let c_base = (rg * blocks + b) * 256 * 32;",
        "            let mut lane = 0;",
        "            while lane < 32 {",
        "                let mut pos = 0;",
        "                while pos < 256 {",
        "                    wc_lane[lane][pos] =",
        "                        rep.c[c_base + pos * 32 + lane] as i16;",
        "                    pos += 1;",
        "                }",
        "                lane += 1;",
        "            }",
        "            let mut tile = 0;",
        f"            while tile < {32 // R} {{",
        f"                let lane0 = tile * {R};",
        "                let r = rg * 32 + lane0;",
    ]
    L += meta_load(R, 16)
    L += [
        "                let mut c = 0;",
        "                while c < t_count / 32 {",
    ]
    L += tile_body(R, lambda i: f"wc_lane[lane0 + {i}][j * 16 + k]", 20)
    L += [
        "                    c += 1;",
        "                }",
        "                tile += 1;",
        "            }",
        "            b += 1;",
        "        }",
        "        rg += 1;",
        "    }",
        "}",
        "",
    ]
    return L


out = ["// ---- generated by gen.py: repack-Q6 n-tile variants ----", ""]
out += variant_tile_outer("rep_q6_n4v", 4, direct=False)
out += variant_tile_outer("rep_q6_n8v", 8, direct=False)
out += variant_tile_outer("rep_q6_n8direct", 8, direct=True)
out += variant_c_outer("rep_q6_n8vc", 8)
out += variant_tile_outer("rep_q6_n16v", 16, direct=False)
out += variant_lane_major("rep_q6_n1t", 1)
out += variant_lane_major("rep_q6_n8t", 8)
text = "\n".join(out)
(here / "variants.rt").write_text(text)
print(f"variants.rt: {len(text.splitlines())} lines")
