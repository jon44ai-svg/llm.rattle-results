#!/usr/bin/env python3
"""s671: engine-v20-vnni -> verify candidate (disjoint dir only).
(1) t_count=n for n<=16 (TU pad rungs handle tails), else stock
    ceil32. (2) matmat_any small-T must take VNNI TU route or
    fail loudly. (3) last chunk n<=16: head matmat ALL positions
    + per-position argmax print, replacing last-only head.
(4) chunk ms 3 decimals. Anchor-asserted; shipped untouched."""
import pathlib
HERE = pathlib.Path(__file__).parent
s = (HERE.parent / "engine-v20-vnni/engine.rt").read_text()

def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:70])
    s = s.replace(old, new)

rep("            let t_count = ((n + 31) / 32) * 32; // lanes this chunk",
    "            let t_count = if n <= 16 { n } else { ((n + 31) / 32) * 32 }; // s671 verify lanes")
rep("    assert!(w.cols % 256 == 0 && t_count % 32 == 0);\n    assert!(out.len() >= w.rows * t_count);\n    if w.vnni != 0 && w.vnni_pre != 0\n        && t_count >= unsafe { vnni_prefill_min_t() } as usize {",
    "    assert!(w.cols % 256 == 0);\n    assert!(out.len() >= w.rows * t_count);\n    if w.vnni != 0 && w.vnni_pre != 0 && t_count >= 1 { // s671: TU pad rungs, min_t bypassed in candidate")
rep("""        if rc == 0 {
            return;
        }
    }
    if arena.is_some() {""",
    """        if rc == 0 {
            return;
        }
    }
    if t_count % 32 != 0 {
        fail("s671 verify: small-T matmat missed VNNI TU route".to_string());
    }
    if arena.is_some() {""")

start = "            if last_chunk {\n                let mut i = 0;\n                while i < h {\n                    x[i] = xc[(n - 1) * h + i];"
end = "            let chunk_ns = t_chunk.elapsed().as_nanos();"
assert s.count(start) == 1 and s.count(end) == 1
i0, i1 = s.index(start), s.index(end)
orig = s[i0:i1]  # if last_chunk { ... }\n
assert orig.rstrip().endswith("}")
inner = orig[len("            if last_chunk {\n"):]
inner = inner[:inner.rfind("            }")]
verify = """            if last_chunk {
                if n <= 16 {
                    // s671 verify round: head matmat all positions.
                    let mut vt = 0;
                    while vt < n {
                        rmsnorm_into(&xc[vt * h..(vt + 1) * h],
                                     &output_norm,
                                     &mut hn_c[vt * h..(vt + 1) * h],
                                     h, cfg.eps);
                        vt += 1;
                    }
                    quantize_repack(&hn_c, n, t_count, h, &mut at,
                                    &mut qstats);
                    let mut logits_c = vec![0.0f32; vocab * t_count];
                    matmat_any(arena_opt, &store, &fb, wout, &at,
                               t_count, &mut logits_c);
                    vt = 0;
                    while vt < n {
                        let mut vb = 0usize;
                        let mut vv = -1.0e30f32;
                        let mut r = 0;
                        while r < vocab {
                            let val = logits_c[r * t_count + vt]
                                + mask_bias[r];
                            if val > vv { vv = val; vb = r; }
                            r += 1;
                        }
                        println!("verify pos={} best={} logit={:.6}",
                                 chunk_start + vt, vb, vv);
                        if vt == n - 1 { best = vb; }
                        vt += 1;
                    }
                } else {
"""
# indent original inner by 4 spaces
inner_ind = "\n".join(("    " + ln) if ln.strip() else ln
                      for ln in inner.splitlines())
new_block = verify + inner_ind + "\n                }\n            }\n"
s = s[:i0] + new_block + s[i1:]
rep('chunk pos={} n={} t={} phase=prefill ms={:.1}',
    'chunk pos={} n={} t={} phase=prefill ms={:.3}')
(HERE / "engine_verify.rt").write_text(s)
print("wrote engine_verify.rt", len(s.splitlines()), "lines")
