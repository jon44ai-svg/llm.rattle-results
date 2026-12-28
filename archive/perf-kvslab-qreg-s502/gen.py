#!/usr/bin/env python3
"""s502 micro: A = exact shipped attn_prefill_pair body extracted
from engine-v19-kvauto; B/C = q-register slab v2 (2 tokens x 1 GQA
head, 16 q zmm = shipped register budget), B kv-outer (slab
resident), C token-pair-outer. B/C share one generated inner body;
only the loop nest differs. Hypotheses in README.md (committed
before bench)."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FN = "fn attn_prefill_pair(q_c: &[f32], kcache: &[f32], vcache: &[f32],"
NEXT = "/// Chunk prefill attention dispatch, d==128"


def extract_a():
    path = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
    src = open(path).read()
    assert src.count(FN) == 1, path
    i = src.index(FN)
    j = src.index(NEXT, i)
    body = src[i:j].rstrip() + "\n"
    return body.replace("fn attn_prefill_pair(", "fn attn_a(", 1)


def extract_d():
    """s464 kvouter head-share body, exact, as residency control."""
    path = os.path.join(HERE, "..", "perf-attn-slab-s464",
                        "engine_kvouter.rt")
    src = open(path).read()
    assert src.count(FN) == 1, path
    i = src.index(FN)
    j = src.index(NEXT, i)
    body = src[i:j].rstrip() + "\n"
    return body.replace("fn attn_prefill_pair(", "fn attn_d(", 1)


def chunks(prefix, base):
    return "\n".join(
        f"            let {prefix}{c} = Simd::<f32, 16>::from_slice"
        f"(&q_c[{base} + {c * 16}..{base} + {c * 16 + 16}]);"
        if c else
        f"            let {prefix}0 = Simd::<f32, 16>::from_slice"
        f"(&q_c[{base}..{base} + 16]);"
        for c in range(8))


def dot_block(kb_expr, indent="                "):
    """Shipped 4-acc dot pattern for both q rows; k chunks shared."""
    lines = []
    for acc in "ab":
        for c in range(4):
            lines.append(
                f"{indent}let mut {acc}{c} = "
                f"Simd::<f32, 16>::splat(0.0);")
    qrow = {"a": "q", "b": "r"}
    for c in range(8):
        off = f" + {c * 16}" if c else ""
        lines.append(
            f"{indent}let k{c} = Simd::<f32, 16>::from_slice"
            f"(&kcache[{kb_expr}{off}..{kb_expr} + {c * 16 + 16}]);")
        lines.append(f"{indent}a{c // 2} += k{c} * q{c};")
        lines.append(f"{indent}b{c // 2} += k{c} * r{c};")
    _ = qrow
    return "\n".join(lines)


# Inner body: token pair (t, t+1), kv head, parity p. Identical
# text in B and C. Per-head op order = shipped; causal tail
# s = pos+1 (token t+1 only) appended in ascending s order.
BODY = """            let pos = chunk_start + t;
            let h = 2 * kv + p;
            let kbase = (li * nkv + kv) * cap * d;
            let qb = t * nq * d + h * d;
            let rb = (t + 1) * nq * d + h * d;
@@QCHUNKS@@
@@RCHUNKS@@
            let mut mx = -1000000.0f32;
            let mut mx_b = -1000000.0f32;
            let mut s = 0;
            while s <= pos {
                let kb = kbase + s * d;
                if scalar_dot {
                    let mut dot = 0.0f32;
                    let mut dot_b = 0.0f32;
                    let mut i = 0;
                    while i < d {
                        let kval = kcache[kb + i];
                        dot += q_c[qb + i] * kval;
                        dot_b += q_c[rb + i] * kval;
                        i += 1;
                    }
                    scores[s] = dot * scale;
                    scores_b[s] = dot_b * scale;
                    if scores[s] > mx { mx = scores[s]; }
                    if scores_b[s] > mx_b { mx_b = scores_b[s]; }
                    s += 1;
                    continue;
                }
@@DOT@@
                scores[s] = ((a0 + a1) + (a2 + a3)).reduce_sum() * scale;
                scores_b[s] = ((b0 + b1) + (b2 + b3)).reduce_sum() * scale;
                if scores[s] > mx { mx = scores[s]; }
                if scores_b[s] > mx_b { mx_b = scores_b[s]; }
                s += 1;
            }
            // Causal tail: s = pos + 1 exists only for token t + 1.
            {
                let kb = kbase + (pos + 1) * d;
                if scalar_dot {
                    let mut dot_b = 0.0f32;
                    let mut i = 0;
                    while i < d {
                        dot_b += q_c[rb + i] * kcache[kb + i];
                        i += 1;
                    }
                    scores_b[pos + 1] = dot_b * scale;
                } else {
                    let mut b0 = Simd::<f32, 16>::splat(0.0);
                    let mut b1 = Simd::<f32, 16>::splat(0.0);
                    let mut b2 = Simd::<f32, 16>::splat(0.0);
                    let mut b3 = Simd::<f32, 16>::splat(0.0);
@@DOTTAIL@@
                    scores_b[pos + 1] =
                        ((b0 + b1) + (b2 + b3)).reduce_sum() * scale;
                }
                if scores_b[pos + 1] > mx_b { mx_b = scores_b[pos + 1]; }
            }
            let mut denom = 0.0f32;
            let mut denom_b = 0.0f32;
            s = 0;
            while s <= pos {
                probs[s] = (scores[s] - mx).exp();
                denom += probs[s];
                probs_b[s] = (scores_b[s] - mx_b).exp();
                denom_b += probs_b[s];
                s += 1;
            }
            probs_b[pos + 1] = (scores_b[pos + 1] - mx_b).exp();
            denom_b += probs_b[pos + 1];
            guard_denom(denom);
            guard_denom(denom_b);
            s = 0;
            while s <= pos {
                probs[s] = probs[s] / denom;
                probs_b[s] = probs_b[s] / denom_b;
                s += 1;
            }
            probs_b[pos + 1] = probs_b[pos + 1] / denom_b;
@@ACC@@
            s = 0;
            while s <= pos {
                let vb = kbase + s * d;
                let pa = Simd::<f32, 16>::splat(probs[s]);
                let pb = Simd::<f32, 16>::splat(probs_b[s]);
@@VLOOP@@
                s += 1;
            }
            {
                let vb = kbase + (pos + 1) * d;
                let pb = Simd::<f32, 16>::splat(probs_b[pos + 1]);
@@VTAIL@@
            }
@@STORE@@
"""


def dot_tail():
    lines = []
    for c in range(8):
        off = f" + {c * 16}" if c else ""
        lines.append(
            f"                    let k{c} = Simd::<f32, 16>::from_slice"
            f"(&kcache[kb{off}..kb + {c * 16 + 16}]);")
        lines.append(f"                    b{c // 2} += k{c} * r{c};")
    return "\n".join(lines)


def acc_block():
    lines = []
    for acc in "ow":
        for c in range(8):
            lines.append(
                f"            let mut {acc}{c} = "
                f"Simd::<f32, 16>::splat(0.0);")
    return "\n".join(lines)


def vloop():
    lines = []
    for c in range(8):
        off = f" + {c * 16}" if c else ""
        lines.append(
            f"                let v{c} = Simd::<f32, 16>::from_slice"
            f"(&vcache[vb{off}..vb + {c * 16 + 16}]);")
        lines.append(f"                o{c} += v{c} * pa;")
        lines.append(f"                w{c} += v{c} * pb;")
    return "\n".join(lines)


def vtail():
    lines = []
    for c in range(8):
        off = f" + {c * 16}" if c else ""
        lines.append(
            f"                let v{c} = Simd::<f32, 16>::from_slice"
            f"(&vcache[vb{off}..vb + {c * 16 + 16}]);")
        lines.append(f"                w{c} += v{c} * pb;")
    return "\n".join(lines)


def store():
    lines = []
    for acc, base in (("o", "qb"), ("w", "rb")):
        for c in range(8):
            lo = f"{base} + {c * 16}" if c else base
            lines.append(
                f"            {acc}{c}.copy_to_slice"
                f"(&mut attn_c[{lo}..{base} + {c * 16 + 16}]);")
    return "\n".join(lines)


def body():
    return (BODY
            .replace("@@QCHUNKS@@", chunks("q", "qb"))
            .replace("@@RCHUNKS@@", chunks("r", "rb"))
            .replace("@@DOT@@", dot_block("kb"))
            .replace("@@DOTTAIL@@", dot_tail())
            .replace("@@ACC@@", acc_block())
            .replace("@@VLOOP@@", vloop())
            .replace("@@VTAIL@@", vtail())
            .replace("@@STORE@@", store()))


SIG = """(q_c: &[f32], kcache: &[f32], vcache: &[f32],
                     attn_c: &mut [f32], li: usize, nq: usize,
                     nkv: usize, cap: usize, chunk_start: usize,
                     n: usize, scale: f32, scores: &mut [f32],
                     probs: &mut [f32], scores_b: &mut [f32],
                     probs_b: &mut [f32], scalar_dot: bool)"""


def variant(name, loops):
    """loops: list of (var, init, cond, step) outer->inner."""
    out = [f"fn {name}{SIG} {{", "    let d = 128usize;"]
    for depth, (var, init, cond, _step) in enumerate(loops):
        ind = "    " * (depth + 1)
        out.append(f"{ind}let mut {var} = {init};")
        out.append(f"{ind}while {cond} {{")
    out.append(body())
    for depth in range(len(loops) - 1, -1, -1):
        var, _init, _cond, step = loops[depth]
        ind = "    " * (depth + 1)
        out.append(f"{ind}    {step};")
        out.append(f"{ind}}}")
    out.append("}")
    return "\n".join(out) + "\n"


# B: kv outer, parity, token pairs (slab resident across pairs).
# C: token pairs outer, kv, parity (slab cycled). n even required.
B = variant("attn_b", [("kv", "0", "kv < nkv", "kv += 1"),
                       ("p", "0", "p < 2", "p += 1"),
                       ("t", "0", "t < n", "t += 2")])
C = variant("attn_c", [("t", "0", "t < n", "t += 2"),
                       ("kv", "0", "kv < nkv", "kv += 1"),
                       ("p", "0", "p < 2", "p += 1")])

HARNESS = r'''
fn run(v: usize, q: &[f32], k: &[f32], vc: &[f32], out: &mut [f32],
       cap: usize, chunk_start: usize, n: usize, scale: f32,
       sc: &mut [f32], pr: &mut [f32], scb: &mut [f32],
       prb: &mut [f32]) {
    if v == 1 {
        attn_b(q, k, vc, out, 0, 16, 8, cap, chunk_start, n, scale,
               sc, pr, scb, prb, false);
    } else if v == 2 {
        attn_c(q, k, vc, out, 0, 16, 8, cap, chunk_start, n, scale,
               sc, pr, scb, prb, false);
    } else if v == 4 {
        attn_d(q, k, vc, out, 0, 16, 8, cap, chunk_start, n, scale,
               sc, pr, scb, prb, false);
    } else {
        attn_a(q, k, vc, out, 0, 16, 8, cap, chunk_start, n, scale,
               sc, pr, scb, prb, false);
    }
}
fn name_of(v: usize) -> &'static str {
    if v == 1 { "B_qreg2_kvouter" } else if v == 2 { "C_qreg2_touter" }
    else if v == 3 { "A2_ctrl" } else if v == 4 { "D_kvouter_s464" }
    else { "A_ship" }
}
fn median(xs: &[f64]) -> f64 {
    let mut v: Vec<f64> = Vec::new();
    let mut i = 0;
    while i < xs.len() { v.push(xs[i]); i += 1; }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}
fn run_config(tag: &str, chunk_start: usize, n: usize, cap: usize,
              nl: usize, rounds: usize, seed: u64) {
    let scale = 1.0f32 / (128.0f32).sqrt();
    let mut st: u64 = seed;
    let mut qs: Vec<Vec<f32>> = Vec::new();
    let mut ks: Vec<Vec<f32>> = Vec::new();
    let mut vs: Vec<Vec<f32>> = Vec::new();
    let mut li = 0;
    while li < nl {
        let mut q = vec![0.0f32; n * 16 * 128];
        let mut k = vec![0.0f32; 8 * cap * 128];
        let mut vc = vec![0.0f32; 8 * cap * 128];
        let mut bufs = 0;
        while bufs < 3 {
            let amp = if bufs == 2 { 0.5f32 } else { 1.5f32 };
            let len = if bufs == 0 { q.len() } else { k.len() };
            let mut i = 0;
            while i < len {
                st = st.wrapping_add(0x9E3779B97F4A7C15);
                let mut z = st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
                z = z ^ (z >> 31);
                let u = ((z >> 40) as f32) / 16777216.0f32;
                let val = (u * 2.0 - 1.0) * amp;
                if bufs == 0 { q[i] = val; }
                else if bufs == 1 { k[i] = val; }
                else { vc[i] = val; }
                i += 1;
            }
            bufs += 1;
        }
        qs.push(q); ks.push(k); vs.push(vc);
        li += 1;
    }
    let mut sc = vec![0.0f32; cap];
    let mut pr = vec![0.0f32; cap];
    let mut scb = vec![0.0f32; cap];
    let mut prb = vec![0.0f32; cap];
    println!("config {} chunk_start={} n={} cap={} nl={} rounds={}",
             tag, chunk_start, n, cap, nl, rounds);
    let mut v = 0;
    while v < 5 {
        let mut bad: usize = 0;
        let mut tot: usize = 0;
        li = 0;
        while li < nl {
            let mut reference = vec![0.0f32; n * 16 * 128];
            let mut out = vec![0.0f32; n * 16 * 128];
            run(0, &qs[li], &ks[li], &vs[li], &mut reference, cap,
                chunk_start, n, scale, &mut sc, &mut pr, &mut scb,
                &mut prb);
            run(v, &qs[li], &ks[li], &vs[li], &mut out, cap,
                chunk_start, n, scale, &mut sc, &mut pr, &mut scb,
                &mut prb);
            let mut i = 0;
            while i < out.len() {
                if out[i].to_bits() != reference[i].to_bits() {
                    bad += 1;
                }
                i += 1;
            }
            tot += out.len();
            li += 1;
        }
        println!("check {} variant={} bad_bits={}/{}",
                 tag, name_of(v), bad, tot);
        v += 1;
    }
    // Fine grain (v2): arms rotated per layer; paired per
    // (round, layer) vs A on the same layer. Round 0 warmup.
    let paired = (rounds - 1) * nl;
    let mut out = vec![0.0f32; n * 16 * 128];
    let mut times: Vec<Vec<f64>> = Vec::new();
    v = 0;
    while v < 5 { times.push(vec![0.0f64; paired]); v += 1; }
    let mut round = 0;
    while round < rounds {
        let mut layer = 0;
        while layer < nl {
            let mut vi = 0;
            while vi < 5 {
                let vv = (vi + round + layer) % 5;
                let start = Instant::now();
                run(vv, &qs[layer], &ks[layer], &vs[layer],
                    &mut out, cap, chunk_start, n, scale,
                    &mut sc, &mut pr, &mut scb, &mut prb);
                let ms = start.elapsed().as_nanos() as f64 / 1.0e6;
                if round > 0 {
                    times[vv][(round - 1) * nl + layer] = ms;
                }
                vi += 1;
            }
            layer += 1;
        }
        round += 1;
    }
    let mut checksum: f64 = 0.0;
    let mut i = 0;
    while i < out.len() { checksum += out[i] as f64; i += 1; }
    v = 0;
    while v < 5 {
        let mut ratios: Vec<f64> = Vec::new();
        let mut r = 0;
        while r < paired {
            ratios.push(times[0][r] / times[v][r]);
            r += 1;
        }
        let min_v = times[v].iter()
            .fold(1.0e18f64, |a, &b| if b < a { b } else { a });
        let min_a = times[0].iter()
            .fold(1.0e18f64, |a, &b| if b < a { b } else { a });
        println!("bench {} variant={} med_ms={:.4} min_ms={:.4} paired_speedup_median={:.4} paired_min={:.4} paired_max={:.4} min_ratio={:.4} checksum={:.9e}",
                 tag, name_of(v), median(&times[v]), min_v,
                 median(&ratios),
                 ratios.iter().fold(1.0e18f64, |a, &b| if b < a { b } else { a }),
                 ratios.iter().fold(0.0f64, |a, &b| if b > a { b } else { a }),
                 min_a / min_v, checksum);
        print!("raw {} variant={} times_ms=", tag, name_of(v));
        r = 0;
        while r < paired { print!("{:.4},", times[v][r]); r += 1; }
        println!("");
        v += 1;
    }
}
fn main() {
    run_config("ctx480", 448, 64, 512, 8, 7, 0x12345678abcdef01);
    run_config("ctx1984", 1920, 128, 2048, 4, 5, 0x0fedcba987654321);
}
'''

parts = ["""#![dialect(Rust)]
// perf-kvslab-qreg-s502 micro: A exact shipped body, B/C q-register
// slab v2. Generated by gen.py; hypotheses in README.md.
use std::simd::prelude::*;
use std::time::Instant;

fn guard_denom(denom: f32) {
    if !(denom > 0.0) || denom * 0.0 != 0.0 {
        println!("guard: bad denom");
    }
}
""", extract_a(), B, C, extract_d(), HARNESS]

out = "\n".join(parts)
open(os.path.join(HERE, "attn_qreg.rt"), "w").write(out)
print(f"attn_qreg.rt {len(out.splitlines())} lines")
