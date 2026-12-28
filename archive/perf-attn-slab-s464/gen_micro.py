#!/usr/bin/env python3
"""s464 micro: extract exact attn_prefill_pair bodies from the
three engine sources (A ship, B kvouter, C bq2), rename, and
wrap in an interleaved harness (chunk64, chunk_start 448,
cap 512, NL=8). Hypotheses v2 in README.md."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FN = "fn attn_prefill_pair(q_c: &[f32], kcache: &[f32], vcache: &[f32],"
NEXT = "/// Chunk prefill attention dispatch, d==128"


def extract(path, name):
    src = open(path).read()
    assert src.count(FN) == 1, path
    i = src.index(FN)
    j = src.index(NEXT, i)
    body = src[i:j].rstrip() + "\n"
    return body.replace("fn attn_prefill_pair(", f"fn {name}(", 1)


parts = ["""#![dialect(Rust)]
// perf-attn-slab-s464 micro: exact engine attn bodies. Generated.
use std::simd::prelude::*;
use std::time::Instant;

fn guard_denom(denom: f32) {
    if !(denom > 0.0) || denom * 0.0 != 0.0 {
        println!("guard: bad denom");
    }
}
"""]
parts.append(extract(os.path.join(
    HERE, "..", "engine-v19-kvauto", "engine.rt"), "attn_a"))
parts.append(extract(os.path.join(HERE, "engine_kvouter.rt"), "attn_b"))
parts.append(extract(os.path.join(HERE, "engine_bq2.rt"), "attn_c"))

parts.append(r'''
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
    } else {
        attn_a(q, k, vc, out, 0, 16, 8, cap, chunk_start, n, scale,
               sc, pr, scb, prb, false);
    }
}
fn name_of(v: usize) -> &'static str {
    if v == 1 { "B_kvouter" } else if v == 2 { "C_bq2" }
    else if v == 3 { "A2_ctrl" } else { "A_ship" }
}
fn median(xs: &[f64]) -> f64 {
    let mut v: Vec<f64> = Vec::new();
    let mut i = 0;
    while i < xs.len() { v.push(xs[i]); i += 1; }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}
fn main() {
    let scale = 1.0f32 / (128.0f32).sqrt();
    let chunk_start = 448usize;
    let n = 64usize;
    let cap = 512usize;
    let nl = 8usize;
    let rounds = 13usize;
    let mut st: u64 = 0x12345678abcdef01;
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
    let mut v = 0;
    while v < 4 {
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
        println!("check variant={} bad_bits={}/{}", name_of(v), bad, tot);
        v += 1;
    }
    let mut out = vec![0.0f32; n * 16 * 128];
    let mut times = [[0.0f64; 12]; 4];
    let mut round = 0;
    while round < rounds {
        let mut vi = 0;
        while vi < 4 {
            let vv = (vi + round) % 4;
            let start = Instant::now();
            let mut r = 0;
            while r < nl {
                run(vv, &qs[r], &ks[r], &vs[r], &mut out, cap,
                    chunk_start, n, scale, &mut sc, &mut pr,
                    &mut scb, &mut prb);
                r += 1;
            }
            let ms = start.elapsed().as_nanos() as f64 / 1.0e6
                / nl as f64;
            if round > 0 { times[vv][round - 1] = ms; }
            vi += 1;
        }
        round += 1;
    }
    let mut checksum: f64 = 0.0;
    let mut i = 0;
    while i < out.len() { checksum += out[i] as f64; i += 1; }
    v = 0;
    while v < 4 {
        let mut ratios: Vec<f64> = Vec::new();
        let mut r = 0;
        while r < 12 { ratios.push(times[0][r] / times[v][r]); r += 1; }
        println!("bench variant={} med_ms={:.4} min_ms={:.4} paired_speedup_median={:.4} paired_min={:.4} paired_max={:.4} checksum={:.9e}",
                 name_of(v), median(&times[v]),
                 times[v].iter().fold(1.0e18f64, |a, &b| if b < a { b } else { a }),
                 median(&ratios),
                 ratios.iter().fold(1.0e18f64, |a, &b| if b < a { b } else { a }),
                 ratios.iter().fold(0.0f64, |a, &b| if b > a { b } else { a }),
                 checksum);
        print!("raw variant={} times_ms=", name_of(v));
        r = 0;
        while r < 12 { print!("{:.4},", times[v][r]); r += 1; }
        println!("");
        v += 1;
    }
}
''')

out = "\n".join(parts)
open(os.path.join(HERE, "attn_micro.rt"), "w").write(out)
print(f"attn_micro.rt {len(out.splitlines())} lines")
