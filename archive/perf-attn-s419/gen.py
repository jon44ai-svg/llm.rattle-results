import pathlib
HERE = pathlib.Path(__file__).parent

def load(pref, src, base, ind="            "):
    return "\n".join(f"{ind}let {pref}{i} = Simd::<f32, 16>::from_slice(&{src}[{base} + {i*16}..{base} + {i*16+16}]);" for i in range(8))

def cur_fn():
    # verbatim arithmetic/loop order of engine-v19-kvauto attn_prefill_pair, li=0
    return f'''
fn attn_cur(q_c: &[f32], kcache: &[f32], vcache: &[f32], attn_c: &mut [f32],
            cap: usize, chunk_start: usize, n: usize, scale: f32,
            scores: &mut [f32], probs: &mut [f32],
            scores_b: &mut [f32], probs_b: &mut [f32]) {{
    let d = 128usize; let nq = 16usize; let nkv = 8usize;
    let mut t = 0;
    while t < n {{
        let pos = chunk_start + t;
        let mut kv = 0;
        while kv < nkv {{
            let kbase = kv * cap * d;
            let qb = t * nq * d + (2 * kv) * d;
            let rb = qb + d;
{load("q","q_c","qb","            ")}
{load("r","q_c","rb","            ")}
            let mut mx = -1000000.0f32; let mut mx_b = -1000000.0f32;
            let mut s = 0;
            while s <= pos {{
                let kb = kbase + s * d;
                let mut a0 = Simd::<f32,16>::splat(0.0); let mut a1 = Simd::<f32,16>::splat(0.0);
                let mut a2 = Simd::<f32,16>::splat(0.0); let mut a3 = Simd::<f32,16>::splat(0.0);
                let mut b0 = Simd::<f32,16>::splat(0.0); let mut b1 = Simd::<f32,16>::splat(0.0);
                let mut b2 = Simd::<f32,16>::splat(0.0); let mut b3 = Simd::<f32,16>::splat(0.0);
{chr(10).join(f"                let k{i} = Simd::<f32,16>::from_slice(&kcache[kb+{i*16}..kb+{i*16+16}]); a{i//2} += k{i} * q{i}; b{i//2} += k{i} * r{i};" for i in range(8))}
                scores[s] = ((a0+a1)+(a2+a3)).reduce_sum() * scale;
                scores_b[s] = ((b0+b1)+(b2+b3)).reduce_sum() * scale;
                if scores[s] > mx {{ mx = scores[s]; }}
                if scores_b[s] > mx_b {{ mx_b = scores_b[s]; }}
                s += 1;
            }}
            let mut denom = 0.0f32; let mut denom_b = 0.0f32; s = 0;
            while s <= pos {{
                probs[s] = (scores[s]-mx).exp(); denom += probs[s];
                probs_b[s] = (scores_b[s]-mx_b).exp(); denom_b += probs_b[s];
                s += 1;
            }}
            s = 0;
            while s <= pos {{ probs[s] = probs[s]/denom; probs_b[s] = probs_b[s]/denom_b; s += 1; }}
{chr(10).join(f"            let mut o{i} = Simd::<f32,16>::splat(0.0); let mut w{i} = Simd::<f32,16>::splat(0.0);" for i in range(8))}
            s = 0;
            while s <= pos {{
                let vb = kbase + s * d;
                let pa = Simd::<f32,16>::splat(probs[s]);
                let pb = Simd::<f32,16>::splat(probs_b[s]);
{chr(10).join(f"                let v{i} = Simd::<f32,16>::from_slice(&vcache[vb+{i*16}..vb+{i*16+16}]); o{i} += v{i} * pa; w{i} += v{i} * pb;" for i in range(8))}
                s += 1;
            }}
{chr(10).join(f"            o{i}.copy_to_slice(&mut attn_c[qb+{i*16}..qb+{i*16+16}]); w{i}.copy_to_slice(&mut attn_c[rb+{i*16}..rb+{i*16+16}]);" for i in range(8))}
            kv += 1;
        }}
        t += 1;
    }}
}}
'''

def dot_head(h, kb_expr, ind):
    # a{h}_0..3 pattern identical to cur; q chunks reloaded from q_c at qb{h}
    lines = [f"{ind}let mut a{h}_0 = Simd::<f32,16>::splat(0.0); let mut a{h}_1 = Simd::<f32,16>::splat(0.0);",
             f"{ind}let mut a{h}_2 = Simd::<f32,16>::splat(0.0); let mut a{h}_3 = Simd::<f32,16>::splat(0.0);"]
    for i in range(8):
        lines.append(f"{ind}a{h}_{i//2} += k{i} * Simd::<f32,16>::from_slice(&q_c[qb{h}+{i*16}..qb{h}+{i*16+16}]);")
    lines.append(f"{ind}scores[{h}*cap+s] = ((a{h}_0+a{h}_1)+(a{h}_2+a{h}_3)).reduce_sum() * scale;")
    lines.append(f"{ind}if scores[{h}*cap+s] > mx{h} {{ mx{h} = scores[{h}*cap+s]; }}")
    return "\n".join(lines)

def slab_fn(bq):
    H = 2*bq
    qb_defs = "\n".join(
        f"            let qb{h} = (t0+{h//2}) * 16 * 128 + (2*kv+{h%2}) * 128;" for h in range(H))
    mx_defs = "\n".join(f"            let mut mx{h} = -1000000.0f32;" for h in range(H))
    phase1_main = "\n".join(dot_head(h, "kb", "                ") for h in range(H))
    tails1 = []
    for h in range(H):
        if h//2 == 0: continue
        tails1.append(f"""            {{ let mut s = pos_min + 1;
              while s <= pos_min + {h//2} {{
                let kb = kbase + s * 128;
{load("k","kcache","kb","                ")}
{dot_head(h,"kb","                ")}
                s += 1;
              }} }}""")
    phase2 = "\n".join(f"""            {{ let mut denom = 0.0f32; let mut s = 0;
              while s <= pos_min + {h//2} {{ probs[{h}*cap+s] = (scores[{h}*cap+s]-mx{h}).exp(); denom += probs[{h}*cap+s]; s += 1; }}
              s = 0;
              while s <= pos_min + {h//2} {{ probs[{h}*cap+s] = probs[{h}*cap+s]/denom; s += 1; }} }}""" for h in range(H))
    acc_defs = "\n".join(f"            let mut o{h}_{i} = Simd::<f32,16>::splat(0.0);" for h in range(H) for i in range(8))
    phase3_main = "\n".join(
        f"                let pa{h} = Simd::<f32,16>::splat(probs[{h}*cap+s]);" for h in range(H)) + "\n" + "\n".join(
        f"                o{h}_{i} += v{i} * pa{h};" for i in range(8) for h in range(H))
    tails3 = []
    for h in range(H):
        if h//2 == 0: continue
        body = "\n".join(f"                o{h}_{i} += v{i} * pa;" for i in range(8))
        tails3.append(f"""            {{ let mut s = pos_min + 1;
              while s <= pos_min + {h//2} {{
                let vb = kbase + s * 128;
                let pa = Simd::<f32,16>::splat(probs[{h}*cap+s]);
{load("v","vcache","vb","                ")}
{body}
                s += 1;
              }} }}""")
    stores = "\n".join(f"            o{h}_{i}.copy_to_slice(&mut attn_c[qb{h}+{i*16}..qb{h}+{i*16+16}]);"
                       for h in range(H) for i in range(8))
    return f'''
fn attn_slab{bq}(q_c: &[f32], kcache: &[f32], vcache: &[f32], attn_c: &mut [f32],
            cap: usize, chunk_start: usize, n: usize, scale: f32,
            scores: &mut [f32], probs: &mut [f32]) {{
    let mut kv = 0;
    while kv < 8 {{
        let kbase = kv * cap * 128;
        let mut t0 = 0;
        while t0 < n {{
            let pos_min = chunk_start + t0;
{qb_defs}
{mx_defs}
            let mut s = 0;
            while s <= pos_min {{
                let kb = kbase + s * 128;
{load("k","kcache","kb","                ")}
{phase1_main}
                s += 1;
            }}
{chr(10).join(tails1)}
{phase2}
{acc_defs}
            s = 0;
            while s <= pos_min {{
                let vb = kbase + s * 128;
{load("v","vcache","vb","                ")}
{phase3_main}
                s += 1;
            }}
{chr(10).join(tails3)}
{stores}
            t0 += {bq};
        }}
        kv += 1;
    }}
}}
'''

def slab_r_fn(bq):
    H = 2*bq
    qb_defs = "\n".join(f"            let qb{h} = (t0+{h//2}) * 16 * 128 + (2*kv+{h%2}) * 128;" for h in range(H))
    q_defs = "\n".join(f"            let q{h}_{i} = Simd::<f32,16>::from_slice(&q_c[qb{h}+{i*16}..qb{h}+{i*16+16}]);"
                       for h in range(H) for i in range(8))
    mx_defs = "\n".join(f"            let mut mx{h} = -1000000.0f32;" for h in range(H))
    def dot_r(h, ind):
        lines = [f"{ind}let mut a{h}_0 = Simd::<f32,16>::splat(0.0); let mut a{h}_1 = Simd::<f32,16>::splat(0.0);",
                 f"{ind}let mut a{h}_2 = Simd::<f32,16>::splat(0.0); let mut a{h}_3 = Simd::<f32,16>::splat(0.0);"]
        for i in range(8):
            lines.append(f"{ind}a{h}_{i//2} += k{i} * q{h}_{i};")
        lines.append(f"{ind}scores[{h}*cap+s] = ((a{h}_0+a{h}_1)+(a{h}_2+a{h}_3)).reduce_sum() * scale;")
        lines.append(f"{ind}if scores[{h}*cap+s] > mx{h} {{ mx{h} = scores[{h}*cap+s]; }}")
        return "\n".join(lines)
    phase1_main = "\n".join(dot_r(h, "                ") for h in range(H))
    tails1 = []
    for h in range(H):
        if h//2 == 0: continue
        tails1.append(f"""            {{ let mut s = pos_min + 1;
              while s <= pos_min + {h//2} {{
                let kb = kbase + s * 128;
{load("k","kcache","kb","                ")}
{dot_r(h,"                ")}
                s += 1;
              }} }}""")
    phase2 = "\n".join(f"""            {{ let mut denom = 0.0f32; let mut s = 0;
              while s <= pos_min + {h//2} {{ probs[{h}*cap+s] = (scores[{h}*cap+s]-mx{h}).exp(); denom += probs[{h}*cap+s]; s += 1; }}
              s = 0;
              while s <= pos_min + {h//2} {{ probs[{h}*cap+s] = probs[{h}*cap+s]/denom; s += 1; }} }}""" for h in range(H))
    halves = []
    for half in range(2):
        idx = list(range(half*4, half*4+4))
        acc = "\n".join(f"            let mut o{h}_{i} = Simd::<f32,16>::splat(0.0);" for h in range(H) for i in idx)
        main3 = "\n".join(f"                let pa{h} = Simd::<f32,16>::splat(probs[{h}*cap+s]);" for h in range(H)) + "\n" + "\n".join(
            f"                o{h}_{i} += v{i} * pa{h};" for i in idx for h in range(H))
        vload = "\n".join(f"                let v{i} = Simd::<f32,16>::from_slice(&vcache[vb+{i*16}..vb+{i*16+16}]);" for i in idx)
        tails3 = []
        for h in range(H):
            if h//2 == 0: continue
            body = "\n".join(f"                o{h}_{i} += v{i} * pa;" for i in idx)
            vt = "\n".join(f"                let v{i} = Simd::<f32,16>::from_slice(&vcache[vb+{i*16}..vb+{i*16+16}]);" for i in idx)
            tails3.append(f"""            {{ let mut s = pos_min + 1;
              while s <= pos_min + {h//2} {{
                let vb = kbase + s * 128;
                let pa = Simd::<f32,16>::splat(probs[{h}*cap+s]);
{vt}
{body}
                s += 1;
              }} }}""")
        stores = "\n".join(f"            o{h}_{i}.copy_to_slice(&mut attn_c[qb{h}+{i*16}..qb{h}+{i*16+16}]);"
                           for h in range(H) for i in idx)
        halves.append(f"""{acc}
            s = 0;
            while s <= pos_min {{
                let vb = kbase + s * 128;
{vload}
{main3}
                s += 1;
            }}
{chr(10).join(tails3)}
{stores}""")
    return f"""
fn attn_slab{bq}r(q_c: &[f32], kcache: &[f32], vcache: &[f32], attn_c: &mut [f32],
            cap: usize, chunk_start: usize, n: usize, scale: f32,
            scores: &mut [f32], probs: &mut [f32]) {{
    let mut kv = 0;
    while kv < 8 {{
        let kbase = kv * cap * 128;
        let mut t0 = 0;
        while t0 < n {{
            let pos_min = chunk_start + t0;
{qb_defs}
{q_defs}
{mx_defs}
            let mut s = 0;
            while s <= pos_min {{
                let kb = kbase + s * 128;
{load("k","kcache","kb","                ")}
{phase1_main}
                s += 1;
            }}
{chr(10).join(tails1)}
{phase2}
{chr(10).join(halves)}
            t0 += {bq};
        }}
        kv += 1;
    }}
}}
"""

main = r'''
fn median(v: &[f64]) -> f64 {
    let mut a: Vec<f64> = Vec::new();
    let mut i = 0; while i < v.len() { a.push(v[i]); i += 1; }
    a.sort_by(|x, y| x.partial_cmp(y).unwrap());
    a[a.len()/2]
}
fn name_of(v: usize) -> &'static str {
    if v == 0 { "cur" } else if v == 1 { "slab2" } else if v == 2 { "slab2r" }
    else if v == 3 { "slab4r" } else { "cur_aa" }
}
fn run(v: usize, q: &[f32], k: &[f32], vc: &[f32], out: &mut [f32],
       cap: usize, chunk_start: usize, n: usize, scale: f32,
       sc: &mut [f32], pr: &mut [f32], scb: &mut [f32], prb: &mut [f32],
       sc16: &mut [f32], pr16: &mut [f32]) {
    if v == 1 { attn_slab2(q, k, vc, out, cap, chunk_start, n, scale, sc16, pr16); }
    else if v == 2 { attn_slab2r(q, k, vc, out, cap, chunk_start, n, scale, sc16, pr16); }
    else if v == 3 { attn_slab4r(q, k, vc, out, cap, chunk_start, n, scale, sc16, pr16); }
    else { attn_cur(q, k, vc, out, cap, chunk_start, n, scale, sc, pr, scb, prb); }
}
fn main() {
    let scale = 1.0f32 / (128.0f32).sqrt();
    let starts = [512usize, 1920usize];
    let repss = [8usize, 4usize];
    let rounds = 9usize;
    let nl = 4usize; let n = 128usize;
    let mut ci = 0;
    while ci < 2 {
        let chunk_start = starts[ci]; let reps = repss[ci];
        let cap = chunk_start + n;
        let mut st: u64 = 0x12345678abcdef01 ^ (chunk_start as u64);
        let mut fill = |buf: &mut [f32], amp: f32, st: &mut u64| {
            let mut i = 0;
            while i < buf.len() {
                *st = st.wrapping_add(0x9E3779B97F4A7C15);
                let mut z = *st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
                z = z ^ (z >> 31);
                let u = ((z >> 40) as f32) / 16777216.0f32;
                buf[i] = (u * 2.0 - 1.0) * amp;
                i += 1;
            }
        };
        let mut qs: Vec<Vec<f32>> = Vec::new();
        let mut ks: Vec<Vec<f32>> = Vec::new();
        let mut vs: Vec<Vec<f32>> = Vec::new();
        let mut li = 0;
        while li < nl {
            let mut q = vec![0.0f32; n*16*128];
            let mut k = vec![0.0f32; 8*cap*128];
            let mut vc = vec![0.0f32; 8*cap*128];
            fill(&mut q, 1.5, &mut st); fill(&mut k, 1.5, &mut st); fill(&mut vc, 0.5, &mut st);
            qs.push(q); ks.push(k); vs.push(vc);
            li += 1;
        }
        let mut sc = vec![0.0f32; cap]; let mut pr = vec![0.0f32; cap];
        let mut scb = vec![0.0f32; cap]; let mut prb = vec![0.0f32; cap];
        let mut sc16 = vec![0.0f32; 16*cap]; let mut pr16 = vec![0.0f32; 16*cap];
        // correctness vs cur, every layer
        let mut v = 0;
        while v < 5 {
            let mut bad: usize = 0; let mut tot: usize = 0;
            li = 0;
            while li < nl {
                let mut reference = vec![0.0f32; n*16*128];
                let mut out = vec![0.0f32; n*16*128];
                run(0, &qs[li], &ks[li], &vs[li], &mut reference, cap, chunk_start, n, scale,
                    &mut sc, &mut pr, &mut scb, &mut prb, &mut sc16, &mut pr16);
                run(v, &qs[li], &ks[li], &vs[li], &mut out, cap, chunk_start, n, scale,
                    &mut sc, &mut pr, &mut scb, &mut prb, &mut sc16, &mut pr16);
                let mut i = 0;
                while i < out.len() {
                    if out[i].to_bits() != reference[i].to_bits() { bad += 1; }
                    i += 1;
                }
                tot += out.len();
                li += 1;
            }
            println!("check chunk_start={} variant={} bad_bits={}/{}", chunk_start, name_of(v), bad, tot);
            v += 1;
        }
        let mut out = vec![0.0f32; n*16*128];
        let mut times = [[0.0f64; 8]; 5];
        let mut round = 0;
        while round < rounds {
            let mut vi = 0;
            while vi < 5 {
                let v = (vi + round) % 5;
                let start = Instant::now();
                let mut r = 0;
                while r < reps {
                    let li2 = r % nl;
                    run(v, &qs[li2], &ks[li2], &vs[li2], &mut out, cap, chunk_start, n, scale,
                        &mut sc, &mut pr, &mut scb, &mut prb, &mut sc16, &mut pr16);
                    r += 1;
                }
                let ms = start.elapsed().as_nanos() as f64 / 1.0e6 / reps as f64;
                if round > 0 { times[v][round-1] = ms; }
                vi += 1;
            }
            round += 1;
        }
        let mut checksum: f64 = 0.0;
        let mut i = 0; while i < out.len() { checksum += out[i] as f64; i += 1; }
        v = 0;
        while v < 5 {
            let mut ratios: Vec<f64> = Vec::new();
            let mut r = 0;
            while r < 8 { ratios.push(times[0][r] / times[v][r]); r += 1; }
            println!("bench chunk_start={} avg_ctx={} variant={} reps={} med_ms={:.4} min_ms={:.4} paired_vs_cur_median={:.4} paired_min={:.4} paired_max={:.4} checksum={:.9e}",
                     chunk_start, chunk_start + n/2, name_of(v), reps, median(&times[v]),
                     times[v].iter().fold(1.0e18f64, |a, &b| if b < a { b } else { a }),
                     median(&ratios),
                     ratios.iter().fold(1.0e18f64, |a, &b| if b < a { b } else { a }),
                     ratios.iter().fold(0.0f64, |a, &b| if b > a { b } else { a }),
                     checksum);
            print!("raw chunk_start={} variant={} times_ms=", chunk_start, name_of(v));
            r = 0;
            while r < 8 { print!("{:.4},", times[v][r]); r += 1; }
            println!("");
            v += 1;
        }
        ci += 1;
    }
}
'''

src = """#![dialect(Rust)]
// perf-attn-s419: multi-query prefill KV-slab reuse. Generated by gen.py.
use std::simd::prelude::*;
use std::time::Instant;
""" + cur_fn() + slab_fn(2) + slab_r_fn(2) + slab_r_fn(4) + main
(HERE / "attn_s419.rt").write_text(src)
print("wrote", len(src.splitlines()), "lines")
