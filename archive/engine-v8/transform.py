#!/usr/bin/env python3
"""engine-v8 = engine-v7 + --chunk 32|64|128 prefill option.

Reads ../engine-v7/engine.rt, applies anchor-asserted subs only:

- `--chunk N` (32|64|128; default auto: 64 orig-drop / 128
  repack, the bench winners; 32 = v7 behaviour) sets the max
  prefill chunk. Buffers are allocated at that max; each chunk
  then runs at t_count = ceil(n/32)*32 lanes (n = actual tokens),
  so the tail chunk shrinks instead of padding to the full chunk:
  pad lanes never exceed v7's chunk-32 padding, while full chunks
  amortize per-(row-tile,block) weight unpack (orig-drop n4/tlane)
  and repack-layout transpose (repack n4-Q4/tlane-Q6) over 64/128
  tokens instead of 32. All matmat kernels already loop
  c < t_count/32 over 32-token SIMD subchunks with the unpack/
  transpose outside that loop, and prefill attention already takes
  n (causal over KV cache), so no kernel/attention arithmetic
  changes: integer S/M/T per token and f32 epilogue order are
  unchanged => bit-identical ids at every chunk size.
- Prefill RMSNorm loops shrink chunk_t -> n (pad lanes were
  computed then discarded: quantize_repack zeroes t>=n without
  reading hn_c), and xc zeroing shrinks to t_count*h.
- Labelling: v8 banner/usage, `v8 attn=... chunk=N` line,
  chunk log gains t=<t_count lanes>.

Nothing else changes: decode (r64-nib-x16-u4 Q4, r32-i8 Q6),
attention kernels, norms, RoPE, sampler, load/repack untouched.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V7 = os.path.join(HERE, "..", "engine-v7", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")

# (old, new, expected_count)
SUBS = [
    # --- labelling ---
    ("// Engine-v7: engine-v6 + perf-decode2 r64-nib-x16-u4 Q4_K\n",
     "// Engine-v8: engine-v7 + --chunk 32|64|128 prefill option\n"
     "// (max chunk; tail chunk shrinks to ceil(n/32)*32 lanes, so\n"
     "// pad lanes never exceed v7; matmat weight unpack/transpose\n"
     "// amortizes over the chunk, attention takes larger n;\n"
     "// arithmetic unchanged, bit-identical ids; default auto\n"
     "// 64 orig-drop / 128 repack). Base:\n"
     "// Engine-v7: engine-v6 + perf-decode2 r64-nib-x16-u4 Q4_K\n", 1),
    ("// Usage: engine_v7 <file.gguf>", "// Usage: engine_v8 <file.gguf>", 1),
    ("//   [--prefill repack|orig-drop] [--attn simd|w|exact] [--debug]\n",
     "//   [--prefill repack|orig-drop] [--chunk 32|64|128]\n"
     "//   [--attn simd|w|exact] [--debug]\n", 1),
    ('eprintln!("usage: engine_v7 <file.gguf>',
     'eprintln!("usage: engine_v8 <file.gguf>', 1),
    ("                   [--prefill repack|orig-drop] \\\n"
     "                   [--attn simd|w|exact] [--debug] [prompt_csv] [gen]\");",
     "                   [--prefill repack|orig-drop] \\\n"
     "                   [--chunk 32|64|128] \\\n"
     "                   [--attn simd|w|exact] [--debug] [prompt_csv] [gen]\");", 1),
    # --- arg parsing ---
    ("    let mut attn_mode: usize = 0; // 0 simd, 1 w (exact dot), 2 exact; prefill+decode\n",
     "    let mut attn_mode: usize = 0; // 0 simd, 1 w (exact dot), 2 exact; prefill+decode\n"
     "    let mut chunk_t: usize = 0; // v8: max prefill chunk, 0=auto\n", 1),
    ('            || arg == "--prefill" || arg == "--attn"\n',
     '            || arg == "--prefill" || arg == "--attn" || arg == "--chunk"\n', 1),
    ('            } else if arg == "--attn" {\n',
     '            } else if arg == "--chunk" {\n'
     '                if val == "32" {\n'
     '                    chunk_t = 32;\n'
     '                } else if val == "64" {\n'
     '                    chunk_t = 64;\n'
     '                } else if val == "128" {\n'
     '                    chunk_t = 128;\n'
     '                } else {\n'
     '                    fail(format!("bad --chunk \\"{}\\" (32|64|128)",\n'
     '                                 val));\n'
     '                }\n'
     '            } else if arg == "--attn" {\n', 1),
    # --- resolve auto chunk default by prefill mode ---
    ("    if has_date {\n",
     "    if chunk_t == 0 {\n"
     "        // v8 auto: orig-drop n4 unpack amortizes by 64, then\n"
     "        // ActsT/out stride cache cost eats 128; repack layout\n"
     "        // transpose dominates, 128 wins (bench_orig/rep.txt).\n"
     "        chunk_t = if orig_drop { 64 } else { 128 };\n"
     "    }\n"
     "    if has_date {\n", 1),
    # --- v8 banner line carries chunk ---
    ('    println!("v7 attn={} debug={} rope_table_bytes={}",\n'
     '             if attn_mode == 0 { "simd" }\n'
     '             else if attn_mode == 1 { "w" } else { "exact" },\n'
     '             debug, cap * half * 8);',
     '    println!("v8 attn={} debug={} chunk={} rope_table_bytes={}",\n'
     '             if attn_mode == 0 { "simd" }\n'
     '             else if attn_mode == 1 { "w" } else { "exact" },\n'
     '             debug, chunk_t, cap * half * 8);', 1),
    # --- prefill chunk plumbing ---
    ("    // ---- Chunked batched prefill (chunk 32) ----\n"
     "    // Same chunking/arithmetic as engine-repack; matmats read the\n"
     "    // arena in orig-drop mode, the repacked layouts otherwise.\n"
     "    let chunk_t: usize = 32;\n",
     "    // ---- Chunked batched prefill (chunk --chunk, v8) ----\n"
     "    // chunk_t is the max chunk; buffers are sized to it, each\n"
     "    // chunk runs t_count=ceil(n/32)*32 lanes (tail shrinks, pad\n"
     "    // lanes <= v7 chunk-32). Matmat kernels loop c<t_count/32\n"
     "    // with weight unpack/transpose outside; attention takes n.\n"
     "    // Arithmetic per token unchanged => bit-identical ids.\n", 1),
    ("            if n > chunk_t { n = chunk_t; }\n",
     "            if n > chunk_t { n = chunk_t; }\n"
     "            let t_count = ((n + 31) / 32) * 32; // lanes this chunk\n", 1),
    ("            while t < chunk_t * h { xc[t] = 0.0; t += 1; }\n",
     "            while t < t_count * h { xc[t] = 0.0; t += 1; }\n", 1),
    # RMSNorm pad lanes were discarded by quantize_repack; skip them.
    ("                while t < chunk_t {\n"
     "                    rmsnorm_into(&xc[t * h..(t + 1) * h], &lw.attn_norm,",
     "                while t < n {\n"
     "                    rmsnorm_into(&xc[t * h..(t + 1) * h], &lw.attn_norm,", 1),
    ("                while t < chunk_t {\n"
     "                    rmsnorm_into(&xc[t * h..(t + 1) * h], &lw.ffn_norm,",
     "                while t < n {\n"
     "                    rmsnorm_into(&xc[t * h..(t + 1) * h], &lw.ffn_norm,", 1),
    # matmat / quantize / transpose / residual lane count
    ("quantize_repack(&hn_c, n, chunk_t, h,", "quantize_repack(&hn_c, n, t_count, h,", 2),
    ("quantize_repack(&attn_c, n, chunk_t, nq * d,", "quantize_repack(&attn_c, n, t_count, nq * d,", 1),
    ("quantize_repack(&act_c, n, chunk_t, ffn,", "quantize_repack(&act_c, n, t_count, ffn,", 1),
    (", &at, chunk_t, &mut out_c);", ", &at, t_count, &mut out_c);", 7),
    (", chunk_t, n);", ", t_count, n);", 5),
    ("out_c[i * chunk_t + t]", "out_c[i * t_count + t]", 2),
    # chunk log: show lanes actually run
    ('            println!("chunk pos={} n={} phase=prefill ms={:.1} next={}",\n'
     '                     chunk_start, n, chunk_ns as f64 / 1.0e6,',
     '            println!("chunk pos={} n={} t={} phase=prefill ms={:.1} next={}",\n'
     '                     chunk_start, n, t_count, chunk_ns as f64 / 1.0e6,', 1),
]


def main():
    src = open(V7).read()
    for old, new, count in SUBS:
        assert src.count(old) == count, (src.count(old), count, old[:80])
        src = src.replace(old, new)
    # Remaining chunk_t uses: arg decl/parse, banner, buffer allocs,
    # n clamp. No kernel call may still pass the max chunk.
    assert "&at, chunk_t" not in src and "chunk_t + t" not in src
    assert "n, chunk_t," not in src
    assert src.count("chunk_t") == 22, src.count("chunk_t")
    open(OUT, "w").write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines "
          f"(v7 {len(open(V7).read().splitlines())})")


if __name__ == "__main__":
    sys.exit(main())
