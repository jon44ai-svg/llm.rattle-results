import pathlib
H=pathlib.Path.home()/"workspace/llm-rattle-tier0/perf-attention-next"
def chunks(prefix,src,base,n=8):
    return "\n".join(f"        let {prefix}{i} = Simd::<f32, 16>::from_slice(&{src}[{base} + {i*16}..{base} + {i*16+16}]);" for i in range(n))
def zeros(prefix,n=8,ind="        "):
    return "\n".join(f"{ind}let mut {prefix}{i} = Simd::<f32, 16>::splat(0.0);" for i in range(n))
def store(prefix,dst,base,n=8,ind="        "):
    return "\n".join(f"{ind}{prefix}{i}.copy_to_slice(&mut {dst}[{base} + {i*16}..{base} + {i*16+16}]);" for i in range(n))
# dot body for pair: k chunks loaded once, a/b acc (4 each)
def pair_dot(fma):
    lines=[]
    for i in range(8):
        lines.append(f"            let k{i} = Simd::<f32, 16>::from_slice(&kcache[kb + {i*16}..kb + {i*16+16}]);")
        a=f"a{i//2}"; b=f"b{i//2}"
        if fma:
            lines.append(f"            {a} = k{i}.mul_add(q{i}, {a});")
            lines.append(f"            {b} = k{i}.mul_add(r{i}, {b});")
        else:
            lines.append(f"            {a} += k{i} * q{i};")
            lines.append(f"            {b} += k{i} * r{i};")
    return "\n".join(lines)
def pair_v(fma,pa="pa",pb="pb"):
    lines=[]
    for i in range(8):
        lines.append(f"            let v{i} = Simd::<f32, 16>::from_slice(&vcache[vb + {i*16}..vb + {i*16+16}]);")
        if fma:
            lines.append(f"            o{i} = v{i}.mul_add({pa}, o{i});")
            lines.append(f"            w{i} = v{i}.mul_add({pb}, w{i});")
        else:
            lines.append(f"            o{i} += v{i} * {pa};")
            lines.append(f"            w{i} += v{i} * {pb};")
    return "\n".join(lines)

def pair_fn(name,fused,vexp,fma,online=False):
    if online:
        body=f"""
        let mut mx = -1000000.0f32; let mut mx_b = -1000000.0f32;
        let mut l = 0.0f32; let mut l_b = 0.0f32;
{zeros('o')} 
{zeros('w')}
        let mut s = 0;
        while s < ctx {{
            let kb = kbase + s * d;
{zeros('a',4,'            ')}
{zeros('b',4,'            ')}
{pair_dot(fma)}
            let sc = ((a0 + a1) + (a2 + a3)).reduce_sum() * scale;
            let sc_b = ((b0 + b1) + (b2 + b3)).reduce_sum() * scale;
            if sc > mx {{
                let a1 = (mx - sc).exp();
                let al = Simd::<f32, 16>::splat(a1);
                l *= a1; mx = sc;
                {"; ".join(f"o{i} *= al" for i in range(8))};
            }}
            if sc_b > mx_b {{
                let a1 = (mx_b - sc_b).exp();
                let al = Simd::<f32, 16>::splat(a1);
                l_b *= a1; mx_b = sc_b;
                {"; ".join(f"w{i} *= al" for i in range(8))};
            }}
            let wa = (sc - mx).exp(); let wb = (sc_b - mx_b).exp();
            let pa = Simd::<f32, 16>::splat(wa);
            let pb = Simd::<f32, 16>::splat(wb);
            l += wa; l_b += wb;
            let vb = kb;
{pair_v(fma)}
            s += 1;
        }}
        let il = Simd::<f32, 16>::splat(l); let ilb = Simd::<f32, 16>::splat(l_b);
        {"; ".join(f"o{i} = o{i} / il" for i in range(8))};
        {"; ".join(f"w{i} = w{i} / ilb" for i in range(8))};
"""
    else:
        if vexp == 2:
            expbody="""
            let mut s = 0;
            while s + 16 <= ctx {
                vexp_poly(Simd::<f32, 16>::from_slice(&scores[s..s + 16]) - Simd::<f32, 16>::splat(mx)).copy_to_slice(&mut probs[s..s + 16]);
                vexp_poly(Simd::<f32, 16>::from_slice(&scores_b[s..s + 16]) - Simd::<f32, 16>::splat(mx_b)).copy_to_slice(&mut probs_b[s..s + 16]);
                s += 16;
            }
            while s < ctx {
                probs[s] = (scores[s] - mx).exp();
                probs_b[s] = (scores_b[s] - mx_b).exp();
                s += 1;
            }
            let mut denom = 0.0f32; let mut denom_b = 0.0f32;
            s = 0;
            while s < ctx { denom += probs[s]; denom_b += probs_b[s]; s += 1; }"""
        elif vexp:
            expbody="""
            let mut s = 0;
            while s + 16 <= ctx {
                (Simd::<f32, 16>::from_slice(&scores[s..s + 16]) - Simd::<f32, 16>::splat(mx)).exp().copy_to_slice(&mut probs[s..s + 16]);
                (Simd::<f32, 16>::from_slice(&scores_b[s..s + 16]) - Simd::<f32, 16>::splat(mx_b)).exp().copy_to_slice(&mut probs_b[s..s + 16]);
                s += 16;
            }
            while s < ctx {
                probs[s] = (scores[s] - mx).exp();
                probs_b[s] = (scores_b[s] - mx_b).exp();
                s += 1;
            }
            let mut denom = 0.0f32; let mut denom_b = 0.0f32;
            s = 0;
            while s < ctx { denom += probs[s]; denom_b += probs_b[s]; s += 1; }"""
        else:
            expbody="""
            let mut denom = 0.0f32; let mut denom_b = 0.0f32;
            let mut s = 0;
            while s < ctx {
                probs[s] = (scores[s] - mx).exp(); denom += probs[s];
                probs_b[s] = (scores_b[s] - mx_b).exp(); denom_b += probs_b[s];
                s += 1;
            }"""
        divpass="" if fused else """
            s = 0;
            while s < ctx { probs[s] = probs[s] / denom; probs_b[s] = probs_b[s] / denom_b; s += 1; }"""
        pa="Simd::<f32, 16>::splat(probs[s] / denom)" if fused else "Simd::<f32, 16>::splat(probs[s])"
        pb="Simd::<f32, 16>::splat(probs_b[s] / denom_b)" if fused else "Simd::<f32, 16>::splat(probs_b[s])"
        body=f"""
        let mut mx = -1000000.0f32; let mut mx_b = -1000000.0f32;
        let mut s = 0;
        while s < ctx {{
            let kb = kbase + s * d;
{zeros('a',4,'            ')}
{zeros('b',4,'            ')}
{pair_dot(fma)}
            scores[s] = ((a0 + a1) + (a2 + a3)).reduce_sum() * scale;
            scores_b[s] = ((b0 + b1) + (b2 + b3)).reduce_sum() * scale;
            if scores[s] > mx {{ mx = scores[s]; }}
            if scores_b[s] > mx_b {{ mx_b = scores_b[s]; }}
            s += 1;
        }}
{expbody}{divpass}
{zeros('o')}
{zeros('w')}
        s = 0;
        while s < ctx {{
            let vb = kbase + s * d;
            let pa = {pa};
            let pb = {pb};
{pair_v(fma)}
            s += 1;
        }}
"""
    return f"""
fn {name}(q: &[f32], kcache: &[f32], vcache: &[f32], out: &mut [f32],
          ctx: usize, scale: f32, scores: &mut [f32], probs: &mut [f32],
          scores_b: &mut [f32], probs_b: &mut [f32]) {{
    let d = 128usize;
    let mut li = 0;
    while li < 28 {{
        let mut kv = 0;
        while kv < 8 {{
            let kbase = (li * 8 + kv) * ctx * d;
            let qb = (li * 16 + 2 * kv) * d;
            let rb = qb + d;
{chunks('q','q','qb')}
{chunks('r','q','rb')}
{body}
{store('o','out','qb')}
{store('w','out','rb')}
            kv += 1;
        }}
        li += 1;
    }}
}}
"""

cur=f"""
// Variant 0: verbatim engine-v15 attn_decode_simd arithmetic/order,
// looped over 28 layers (cap=ctx, pos=ctx-1).
fn attn_cur(q: &[f32], kcache: &[f32], vcache: &[f32], out: &mut [f32],
            ctx: usize, scale: f32, scores: &mut [f32], probs: &mut [f32]) {{
    let d = 128usize;
    let mut li = 0;
    while li < 28 {{
        let mut j = 0;
        while j < 16 {{
            let kv = j / 2;
            let kbase = (li * 8 + kv) * ctx * d;
            let qb = (li * 16 + j) * d;
{chunks('q','q','qb')}
            let mut mx = -1000000.0f32;
            let mut s = 0;
            while s < ctx {{
                let kb = kbase + s * d;
{zeros('a',4,'                ')}
""" + "\n".join(
    f"                a{i//2} += Simd::<f32, 16>::from_slice(&kcache[kb + {i*16}..kb + {i*16+16}]) * q{i};" for i in range(8)) + f"""
                scores[s] = ((a0 + a1) + (a2 + a3)).reduce_sum() * scale;
                if scores[s] > mx {{ mx = scores[s]; }}
                s += 1;
            }}
            let mut denom = 0.0f32;
            s = 0;
            while s < ctx {{ probs[s] = (scores[s] - mx).exp(); denom += probs[s]; s += 1; }}
            s = 0;
            while s < ctx {{ probs[s] = probs[s] / denom; s += 1; }}
{zeros('o',8,'            ')}
            s = 0;
            while s < ctx {{
                let vb = kbase + s * d;
                let p = Simd::<f32, 16>::splat(probs[s]);
""" + "\n".join(
    f"                o{i} += Simd::<f32, 16>::from_slice(&vcache[vb + {i*16}..vb + {i*16+16}]) * p;" for i in range(8)) + f"""
                s += 1;
            }}
{store('o','out','qb',8,'            ')}
            j += 1;
        }}
        li += 1;
    }}
}}
"""

main=r'''
fn name_of(v: usize) -> &'static str {
    match v { 0 => "cur", 1 => "pair", 2 => "pair_fused", 3 => "pair_online",
              4 => "pair_vexp", 5 => "pair_fma", 6 => "pair_fma_vexp",
              7 => "pair_polyexp", _ => "pair_fma_polyexp" }
}
fn run(v: usize, q: &[f32], k: &[f32], vc: &[f32], out: &mut [f32], ctx: usize,
       scale: f32, sc: &mut [f32], pr: &mut [f32], scb: &mut [f32], prb: &mut [f32]) {
    match v {
        0 => attn_cur(q, k, vc, out, ctx, scale, sc, pr),
        1 => attn_pair(q, k, vc, out, ctx, scale, sc, pr, scb, prb),
        2 => attn_pair_fused(q, k, vc, out, ctx, scale, sc, pr, scb, prb),
        3 => attn_pair_online(q, k, vc, out, ctx, scale, sc, pr, scb, prb),
        4 => attn_pair_vexp(q, k, vc, out, ctx, scale, sc, pr, scb, prb),
        5 => attn_pair_fma(q, k, vc, out, ctx, scale, sc, pr, scb, prb),
        6 => attn_pair_fma_vexp(q, k, vc, out, ctx, scale, sc, pr, scb, prb),
        7 => attn_pair_polyexp(q, k, vc, out, ctx, scale, sc, pr, scb, prb),
        _ => attn_pair_fma_polyexp(q, k, vc, out, ctx, scale, sc, pr, scb, prb),
    }
}
fn median(xs: &[f64]) -> f64 {
    let mut s: Vec<f64> = Vec::new();
    let mut i = 0; while i < xs.len() { s.push(xs[i]); i += 1; }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[s.len() / 2]
}
fn main() {
    let scale = 1.0f32 / (128.0f32).sqrt();
    let ctxs = [128usize, 512, 2048];
    let repss = [20usize, 6, 2];
    let rounds = 7usize; // round 0 warmup discarded -> 6 paired
    let mut ci = 0;
    while ci < 3 {
        let ctx = ctxs[ci]; let reps = repss[ci];
        // deterministic splitmix inputs: q,k ~ U[-1.5,1.5], v ~ U[-0.5,0.5]
        let mut st: u64 = 0x12345678abcdef01;
        let mut fill = |buf: &mut [f32], amp: f32, st: &mut u64| {
            let mut i = 0;
            while i < buf.len() {
                *st = st.wrapping_add(0x9E3779B97F4A7C15);
                let mut z = *st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
                z = z ^ (z >> 31);
                let u = ((z >> 40) as f32) / 16777216.0f32; // [0,1)
                buf[i] = (u * 2.0 - 1.0) * amp;
                i += 1;
            }
        };
        let mut q = vec![0.0f32; 28 * 16 * 128];
        let mut k = vec![0.0f32; 28 * 8 * ctx * 128];
        let mut vc = vec![0.0f32; 28 * 8 * ctx * 128];
        fill(&mut q, 1.5, &mut st); fill(&mut k, 1.5, &mut st); fill(&mut vc, 0.5, &mut st);
        let mut sc = vec![0.0f32; ctx]; let mut pr = vec![0.0f32; ctx];
        let mut scb = vec![0.0f32; ctx]; let mut prb = vec![0.0f32; ctx];
        let mut reference = vec![0.0f32; 28 * 16 * 128];
        run(0, &q, &k, &vc, &mut reference, ctx, scale, &mut sc, &mut pr, &mut scb, &mut prb);
        let mut v = 0;
        while v < 9 {
            let mut out = vec![0.0f32; 28 * 16 * 128];
            run(v, &q, &k, &vc, &mut out, ctx, scale, &mut sc, &mut pr, &mut scb, &mut prb);
            let mut bad: usize = 0; let mut max_abs: f64 = 0.0;
            let mut num: f64 = 0.0; let mut den: f64 = 0.0;
            let mut i = 0;
            while i < out.len() {
                if out[i].to_bits() != reference[i].to_bits() { bad += 1; }
                let df = (out[i] as f64) - (reference[i] as f64);
                if df.abs() > max_abs { max_abs = df.abs(); }
                num += df * df; den += (reference[i] as f64) * (reference[i] as f64);
                i += 1;
            }
            println!("check ctx={} variant={} bad_bits={}/{} max_abs={:.3e} rel_l2={:.3e}",
                     ctx, name_of(v), bad, out.len(), max_abs, (num / den).sqrt());
            v += 1;
        }
        let mut out = vec![0.0f32; 28 * 16 * 128];
        let mut times = [[0.0f64; 6]; 9];
        let mut round = 0;
        while round < rounds {
            let mut vi = 0;
            while vi < 9 {
                let v = (vi + round) % 9;
                let start = Instant::now();
                let mut r = 0;
                while r < reps {
                    run(v, &q, &k, &vc, &mut out, ctx, scale, &mut sc, &mut pr, &mut scb, &mut prb);
                    r += 1;
                }
                let ms = start.elapsed().as_nanos() as f64 / 1.0e6 / reps as f64;
                if round > 0 { times[v][round - 1] = ms; }
                vi += 1;
            }
            round += 1;
        }
        let mut checksum: f64 = 0.0;
        let mut i = 0; while i < out.len() { checksum += out[i] as f64; i += 1; }
        v = 0;
        while v < 9 {
            let mut ratios: Vec<f64> = Vec::new();
            let mut r = 0;
            while r < 6 { ratios.push(times[0][r] / times[v][r]); r += 1; }
            let kv_mib = (28 * 8 * ctx * 128 * 4 * 2) as f64 / 1048576.0;
            let med = median(&times[v]);
            println!("bench ctx={} variant={} reps={} med_ms={:.4} min_ms={:.4} paired_vs_cur_median={:.4} paired_min={:.4} paired_max={:.4} kv_mib_shared={:.1} gib_s_at_shared_traffic={:.2} checksum={:.9e}",
                     ctx, name_of(v), reps, med,
                     times[v].iter().fold(1.0e18f64, |a, &b| if b < a { b } else { a }),
                     median(&ratios),
                     ratios.iter().fold(1.0e18f64, |a, &b| if b < a { b } else { a }),
                     ratios.iter().fold(0.0f64, |a, &b| if b > a { b } else { a }),
                     kv_mib, kv_mib / 1024.0 / (med / 1000.0), checksum);
            print!("raw ctx={} variant={} times_ms=", ctx, name_of(v));
            r = 0;
            while r < 6 { print!("{:.4},", times[v][r]); r += 1; }
            println!("");
            v += 1;
        }
        ci += 1;
    }
}
'''
src = "#![dialect(Rust)]\n// perf-attention-next microbench: decode attention, Qwen3-0.6B shape\n// nq16 nkv8 d128, 28 layers, one decode token. Generated by gen.py.\nuse std::simd::prelude::*;\nuse core::simd::StdFloat;\nuse std::time::Instant;\n"
src += cur
src += r"""
/// exp(x) for x<=0 (softmax shifted): clamp -40, y=x/128,
/// Taylor deg7, square 7x. Numerics-changing; see README.
fn vexp_poly(x: Simd<f32, 16>) -> Simd<f32, 16> {
    let xc = x.simd_max(Simd::<f32, 16>::splat(-40.0));
    let y = xc * Simd::<f32, 16>::splat(0.0078125);
    let mut p = Simd::<f32, 16>::splat(0.0001984127);
    p = p * y + Simd::<f32, 16>::splat(0.0013888889);
    p = p * y + Simd::<f32, 16>::splat(0.0083333333);
    p = p * y + Simd::<f32, 16>::splat(0.041666667);
    p = p * y + Simd::<f32, 16>::splat(0.16666667);
    p = p * y + Simd::<f32, 16>::splat(0.5);
    p = p * y + Simd::<f32, 16>::splat(1.0);
    p = p * y + Simd::<f32, 16>::splat(1.0);
    p = p * p; p = p * p; p = p * p; p = p * p;
    p = p * p; p = p * p; p = p * p;
    p
}
"""
src += pair_fn("attn_pair",False,False,False)
src += pair_fn("attn_pair_fused",True,False,False)
src += pair_fn("attn_pair_online",True,False,False,online=True)
src += pair_fn("attn_pair_vexp",True,True,False)
src += pair_fn("attn_pair_fma",True,False,True)
src += pair_fn("attn_pair_fma_vexp",True,True,True)
src += pair_fn("attn_pair_polyexp",True,2,False)
src += pair_fn("attn_pair_fma_polyexp",True,2,True)
src += main
(H/"attn_next.rt").write_text(src)
print("lines",src.count("\n"))
