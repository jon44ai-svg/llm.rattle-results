#!/usr/bin/env python3
"""Generate probe.rt: Q4 decode (57344x1024, blocks=4, r64-nib
152 B/block) slice-hoist variants A/A2/B/C/D/G, exactness +
interleaved paired bench. Generator asserts A == shipped
q4_sm_nib64 verbatim and C == decode2 q4_sm_nib64 verbatim
(modulo fn name); B/D/G are the same generator at other
(hoist, unroll) settings. Wrapper = shipped matvec_nib64_q4."""
import re
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def extract(path, fn):
    s = (ROOT / path).read_text()
    i = s.index(f"fn {fn}")
    j = s.index("\nfn ", i + 10)
    return s[i:j].rstrip() + "\n"


def kernel(name, hoist, unroll, dec2_style=False):
    L = [f"fn q4_{name}(rep: &RepQ4Nib64, rg: usize, b: usize, act: &Q8K)",
         "    -> (Simd<i32, 32>, Simd<i32, 32>, Simd<i32, 32>, Simd<i32, 32>) {",
         "    let u_base = (rg * rep.blocks + b) * 256 * 32;"]
    if hoist:
        L.append("    let u = &rep.u[u_base..u_base + 256 * 32];")
    L.append("    let meta_base = (rg * rep.blocks + b) * 8 * 64;")
    if hoist:
        L.append("    let scales = &rep.scales[meta_base..meta_base + 8 * 64];")
        L.append("    let mins = &rep.mins[meta_base..meta_base + 8 * 64];")
    for acc in ("s_e", "m_e", "s_o", "m_o"):
        L.append(f"    let mut {acc} = Simd::<i32, 32>::splat(0);")
    L += ["    let mut j = 0;", "    while j < 8 {"]
    for acc in ("acc_ae", "acc_be", "acc_ao", "acc_bo"):
        L.append(f"        let mut {acc} = Simd::<i16, 32>::splat(0);")
    L.append("        let mut k = 0;")
    for half, (lo, hi, ae, ao) in enumerate(
            [(0, 16, "acc_ae", "acc_ao"), (16, 32, "acc_be", "acc_bo")]):
        if half:
            L.append("        let mut k = 16;" if dec2_style else "")
        L.append(f"        while k < {hi} {{")
        for t in range(unroll):
            if hoist:
                L.append(f"            let v{t} = Simd::<u8, 32>::from_slice("
                         f"&u[(j * 32 + k + {t}) * 32..(j * 32 + k + {t}) * 32 + 32])"
                         f".cast::<i16>();")
            else:
                L.append(f"            let off{t} = u_base + (j * 32 + k + {t}) * 32;")
                L.append(f"            let v{t} = Simd::<u8, 32>::from_slice("
                         f"&rep.u[off{t}..off{t} + 32]).cast::<i16>();")
            L.append(f"            let q{t} = Simd::splat(act.qs[j * 32 + k + {t}] as i16);")
            L.append(f"            {ae} += (v{t} & Simd::splat(0x0f)) * q{t};")
            L.append(f"            {ao} += (v{t} >> Simd::splat(4)) * q{t};")
        L.append(f"            k += {unroll};")
        L.append("        }")
    sc, mn = ("scales", "mins") if hoist else ("rep.scales", "rep.mins")
    L.append("        let moff = j * 64;" if hoist
             else "        let moff = meta_base + j * 64;")
    for var, src, off in [("scale_e", sc, ""), ("scale_o", sc, " + 32"),
                          ("mn_e", mn, ""), ("mn_o", mn, " + 32")]:
        end = " + 64" if off else " + 32"
        if dec2_style:
            L.append(f"        let {var} = Simd::<u8, 32>::from_slice("
                     f"&{src}[moff{off}..moff{end}]).cast::<i16>().cast::<i32>();")
        else:
            L.append(f"        let {var} = Simd::<u8, 32>::from_slice("
                     f"&{src}[moff{off}..moff{end}])")
            L.append("            .cast::<i16>().cast::<i32>();")
    L += ["        let bs = Simd::splat(act.bsums[2 * j] as i32 + act.bsums[2 * j + 1] as i32);",
          "        s_e += (acc_ae.cast::<i32>() + acc_be.cast::<i32>()) * scale_e;",
          "        s_o += (acc_ao.cast::<i32>() + acc_bo.cast::<i32>()) * scale_o;",
          "        m_e += mn_e * bs;",
          "        m_o += mn_o * bs;",
          "        j += 1;",
          "    }",
          "    (s_e, m_e, s_o, m_o)",
          "}"]
    return "\n".join(L) + "\n"


def wrapper(name):
    src = extract("engine-v19-kvauto/engine.rt", "matvec_nib64_q4")
    src = src[:src.index("\n}\n") + 3]  # drop trailing comment/struct
    return (src.replace("fn matvec_nib64_q4", f"fn mv_{name}")
               .replace("q4_sm_nib64(", f"q4_{name}("))


# Verbatim gates: generated A/C must equal shipped/decode2 kernels.
ship = extract("engine-v19-kvauto/engine.rt", "q4_sm_nib64")
dec2 = extract("engine-v19-kvauto-decode2/engine.rt", "q4_sm_nib64")
assert kernel("x", False, 4) == ship.replace("fn q4_sm_nib64", "fn q4_x"), "A != shipped"
assert kernel("x", True, 8, dec2_style=True) == dec2.replace("fn q4_sm_nib64", "fn q4_x"), "C != decode2"
print("verbatim gates PASS: A=shipped q4_sm_nib64, C=decode2 q4_sm_nib64")

# B = s470 hoist transform of shipped (k continues, meta 2-line);
# C/D = decode2 style (let mut k = 16 redeclare, meta 1-line).
VARIANTS = [(0, "a", False, 4, False), (1, "a2", False, 4, False),
            (2, "b", True, 4, False), (3, "c", True, 8, True),
            (4, "d", True, 16, True), (5, "g", False, 8, False)]

head = """#![dialect(Rust)]
// s571 Q4 slice-hoist variants probe (generated by gen_probe.py).
use std::simd::prelude::*;
use std::time::Instant;

struct Q8K { d: f32, qs: [i8; 256], bsums: [i16; 16] }
struct RepQ4Nib64 {
    rows: usize, cols: usize, blocks: usize,
    u: Vec<u8>, scales: Vec<u8>, mins: Vec<u8>,
    d: Vec<f32>, dmin: Vec<f32>,
}

fn run_variant(id: usize, rep: &RepQ4Nib64, acts: &[Q8K], out: &mut [f32]) {
    match id {
"""

main = """
fn main() {
    let rows: usize = 57344;
    let cols: usize = 1024;
    let blocks: usize = 4;
    let groups = rows / 64;
    // Deterministic LCG fill, real ranges.
    let mut state: u64 = 0x9e3779b97f4a7c15;
    let mut u = vec![0u8; groups * blocks * 256 * 32];
    let mut i = 0;
    while i < u.len() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        u[i] = (state >> 33) as u8;
        i += 1;
    }
    let mut scales = vec![0u8; groups * blocks * 8 * 64];
    let mut mins = vec![0u8; groups * blocks * 8 * 64];
    i = 0;
    while i < scales.len() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        scales[i] = ((state >> 33) % 64) as u8;
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        mins[i] = ((state >> 33) % 64) as u8;
        i += 1;
    }
    let mut d = vec![0.0f32; groups * blocks * 64];
    let mut dmin = vec![0.0f32; groups * blocks * 64];
    i = 0;
    while i < d.len() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        d[i] = 0.001 + ((state >> 33) % 1000) as f32 * 1.0e-6;
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        dmin[i] = 0.0005 + ((state >> 33) % 1000) as f32 * 1.0e-6;
        i += 1;
    }
    let rep = RepQ4Nib64 { rows, cols, blocks, u, scales, mins, d, dmin };
    let mut acts: Vec<Q8K> = Vec::new();
    let mut b = 0;
    while b < blocks {
        let mut qs = [0i8; 256];
        let mut bsums = [0i16; 16];
        let mut k = 0;
        while k < 256 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            qs[k] = (((state >> 33) % 255) as i32 - 127) as i8;
            bsums[k / 16] += qs[k] as i16;
            k += 1;
        }
        acts.push(Q8K { d: 0.01 + b as f32 * 0.001, qs, bsums });
        b += 1;
    }
    println!("shape rows={} cols={} blocks={} rep_bytes={}",
        rows, cols, blocks,
        rep.u.len() + rep.scales.len() + rep.mins.len()
            + (rep.d.len() + rep.dmin.len()) * 4);
    let names = ["A_base", "A2_ctrl", "B_hoist_u4", "C_hoist_u8",
                 "D_hoist_u16", "G_u8_nohoist"];
    // Exactness vs A.
    let mut out_a = vec![0.0f32; rows];
    run_variant(0, &rep, &acts, &mut out_a);
    let mut out = vec![0.0f32; rows];
    let mut v = 0;
    while v < 6 {
        run_variant(v, &rep, &acts, &mut out);
        let mut bad: usize = 0;
        i = 0;
        while i < rows {
            if out[i].to_bits() != out_a[i].to_bits() { bad += 1; }
            i += 1;
        }
        println!("exact {} bad_bits={} chk={:.6e}", names[v], bad, out[12345] as f64);
        v += 1;
    }
    // Interleaved rotated paired bench. Round 0 = warmup, dropped.
    let rounds: usize = 61;
    let mut round = 0;
    while round <= rounds {
        let mut s = 0;
        while s < 6 {
            let id = (s + round) % 6;
            let start = Instant::now();
            run_variant(id, &rep, &acts, &mut out);
            let ns = start.elapsed().as_nanos();
            if round > 0 {
                println!("round {} {} ns={} chk={:.6e}",
                    round, names[id], ns, out[12345] as f64);
            }
            s += 1;
        }
        round += 1;
    }
}
"""

parts = [head]
for vid, name, _, _, _ in VARIANTS:
    parts.append(f"        {vid} => mv_{name}(rep, acts, out),")
parts += ["        _ => mv_a(rep, acts, out),", "    }", "}"]
for _, name, hoist, unroll, style in VARIANTS:
    parts.append(kernel(name, hoist, unroll, dec2_style=style))
    parts.append(wrapper(name))
parts.append(main)
(HERE / "probe.rt").write_text("\n".join(parts) + "\n")
print("wrote probe.rt", sum(p.count("\n") for p in parts), "lines")
