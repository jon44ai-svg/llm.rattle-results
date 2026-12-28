#!/usr/bin/env python3
"""engine-v18-parload = engine-v17 + s202 parallel load candidate.

Per perf-loadtime (s158) recommendation: repack_stream's row-groups
are partitioned into contiguous, group-balanced ranges across
--load-threads scoped threads (default min(available_parallelism,4),
1 = serial). Each worker opens its own File (sidesteps &File Sync),
preads its groups and builds its own RepStore fragment; the main
thread concatenates fragments in deterministic range order, so the
repacked store is byte-identical to serial (same rep_idx order,
same gen_sha gate). Partition is by row-group, not tensor, so the
~128 MB embedding splits too. orig-drop mode unchanged (serial).

Gate: zero simplify notes, Paris, pp128/gen128 gen_sha
6f9867799d6f at load-threads 1/2/4, load_s paired [VM t1/t2].
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")

NEW_REPACK = r'''/// s202: fill Q4 row-groups [rg0, rg1) into a fragment whose
/// group indices are fragment-local. Fill logic is v17
/// repack_stream's, verbatim per group.
fn fill_q4_groups(path: &str, data_start: usize, w: Weight,
                  rg0: usize, rg1: usize) -> RepQ4Nib64 {
    let blocks = w.cols / 256;
    let groups = rg1 - rg0;
    let mut rep = RepQ4Nib64 {
        rows: groups * 64,
        cols: w.cols,
        blocks,
        u: vec![0u8; groups * blocks * 256 * 32],
        scales: vec![0u8; groups * blocks * 8 * 64],
        mins: vec![0u8; groups * blocks * 8 * 64],
        d: vec![0.0f32; groups * blocks * 64],
        dmin: vec![0.0f32; groups * blocks * 64],
    };
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) => fail(format!("open {}: {}", path, e)),
    };
    let group_bytes = 64 * blocks * 144;
    let mut data = vec![0u8; group_bytes];
    let mut rg = rg0;
    while rg < rg1 {
        if let Err(e) = file.read_exact_at(
            &mut data[..],
            (data_start + w.off + rg * group_bytes) as u64)
        {
            fail(format!("read tensor group at {}: {}", w.off, e));
        }
        let lrg = rg - rg0;
        let mut local = 0;
        while local < 64 {
            let pair = local / 2;
            let parity = local % 2;
            let meta_lane = parity * 32 + pair;
            let mut b = 0;
            while b < blocks {
                let blk = &data[(local * blocks + b) * 144
                    ..(local * blocks + b + 1) * 144];
                rep.d[(lrg * blocks + b) * 64 + meta_lane] =
                    f16_to_f32(u16_at(blk, 0));
                rep.dmin[(lrg * blocks + b) * 64 + meta_lane] =
                    f16_to_f32(u16_at(blk, 2));
                let u_base = (lrg * blocks + b) * 256 * 32 + pair;
                let mut j = 0;
                while j < 8 {
                    let (scale, mn) = scale_min(&blk[4..16], j);
                    rep.scales[((lrg * blocks + b) * 8 + j) * 64
                        + meta_lane] = scale as u8;
                    rep.mins[((lrg * blocks + b) * 8 + j) * 64
                        + meta_lane] = mn as u8;
                    let qs_base = 16 + 32 * (j / 2);
                    let high = j % 2 == 1;
                    let mut k = 0;
                    while k < 32 {
                        let byte = blk[qs_base + k];
                        let u = if high { byte >> 4 } else { byte & 0x0f };
                        let idx = u_base + (j * 32 + k) * 32;
                        if parity == 0 {
                            rep.u[idx] = u;
                        } else {
                            rep.u[idx] |= u << 4;
                        }
                        k += 1;
                    }
                    j += 1;
                }
                b += 1;
            }
            local += 1;
        }
        rg += 1;
    }
    rep
}

/// s202: fill Q6 row-groups [rg0, rg1), fragment-local indices.
fn fill_q6_groups(path: &str, data_start: usize, w: Weight,
                  rg0: usize, rg1: usize) -> RepQ6 {
    let blocks = w.cols / 256;
    let groups = rg1 - rg0;
    let mut rep = RepQ6 {
        rows: groups * 32,
        cols: w.cols,
        blocks,
        r: 32,
        c: vec![0i8; groups * blocks * 256 * 32],
        scales: vec![0i8; groups * blocks * 16 * 32],
        d: vec![0.0f32; groups * blocks * 32],
    };
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) => fail(format!("open {}: {}", path, e)),
    };
    let group_bytes = 32 * blocks * 210;
    let mut data = vec![0u8; group_bytes];
    let mut rg = rg0;
    while rg < rg1 {
        if let Err(e) = file.read_exact_at(
            &mut data[..],
            (data_start + w.off + rg * group_bytes) as u64)
        {
            fail(format!("read tensor group at {}: {}", w.off, e));
        }
        let lrg = rg - rg0;
        let mut lane = 0;
        while lane < 32 {
            let mut b = 0;
            while b < blocks {
                let blk = &data[(lane * blocks + b) * 210
                    ..(lane * blocks + b + 1) * 210];
                rep.d[(lrg * blocks + b) * 32 + lane] =
                    f16_to_f32(u16_at(blk, 208));
                let mut j = 0;
                while j < 16 {
                    rep.scales[((lrg * blocks + b) * 16 + j) * 32
                        + lane] = blk[192 + j] as i8;
                    j += 1;
                }
                let c_base = (lrg * blocks + b) * 256 * 32 + lane;
                let mut half = 0;
                while half < 2 {
                    let mut quad = 0;
                    while quad < 4 {
                        let (ql_off, low_shift, qh_shift) = match quad {
                            0 => (64 * half, 0u32, 0u32),
                            1 => (64 * half + 32, 0u32, 2u32),
                            2 => (64 * half, 4u32, 4u32),
                            _ => (64 * half + 32, 4u32, 6u32),
                        };
                        let mut k = 0;
                        while k < 32 {
                            let low = (blk[ql_off + k] >> low_shift) & 0x0f;
                            let high = (blk[128 + 32 * half + k]
                                >> qh_shift) & 3;
                            let pos = 128 * half + 32 * quad + k;
                            rep.c[c_base + pos * 32] =
                                ((low | (high << 4)) as i32 - 32) as i8;
                            k += 1;
                        }
                        quad += 1;
                    }
                    half += 1;
                }
                b += 1;
            }
            lane += 1;
        }
        rg += 1;
    }
    rep
}

/// s202: contiguous group ranges, balanced to +-1 group (group
/// bytes are uniform within a tensor, so this is byte-balanced).
fn group_range(groups: usize, threads: usize, i: usize)
    -> (usize, usize) {
    let base = groups / threads;
    let rem = groups % threads;
    let start = i * base + if i < rem { i } else { rem };
    let len = base + if i < rem { 1 } else { 0 };
    (start, start + len)
}

/// Chunked streaming convert, parallel by row-group (s202):
/// scoped threads each build a fragment for a contiguous group
/// range; fragments concatenate in range order, byte-identical
/// to the serial store. threads == 1 is the serial path (one
/// fragment, no spawn, still one concat copy).
fn repack_stream(path: &str, data_start: usize, w: &mut Weight,
                 store: &mut RepStore, fb: &mut Vec<Vec<u8>>,
                 st: &mut RepStats, threads: usize) {
    let blocks = w.cols / 256;
    if w.type_id == GGML_Q4_K && w.cols % 256 == 0 && w.rows % 64 == 0 {
        let groups = w.rows / 64;
        let t = threads.min(groups).max(1);
        let wv = *w;
        let frags: Vec<RepQ4Nib64> = if t == 1 {
            let mut v: Vec<RepQ4Nib64> = Vec::new();
            v.push(fill_q4_groups(path, data_start, wv, 0, groups));
            v
        } else {
            thread::scope(|scope| {
                let mut handles = Vec::new();
                let mut i = 1;
                while i < t {
                    let (a, b) = group_range(groups, t, i);
                    handles.push(scope.spawn(move || {
                        fill_q4_groups(path, data_start, wv, a, b)
                    }));
                    i += 1;
                }
                let (a, b) = group_range(groups, t, 0);
                let mut v: Vec<RepQ4Nib64> = Vec::new();
                v.push(fill_q4_groups(path, data_start, wv, a, b));
                for h in handles {
                    v.push(h.join().unwrap());
                }
                v
            })
        };
        let mut rep = RepQ4Nib64 {
            rows: w.rows,
            cols: w.cols,
            blocks,
            u: Vec::new(),
            scales: Vec::new(),
            mins: Vec::new(),
            d: Vec::new(),
            dmin: Vec::new(),
        };
        for frag in frags.iter() {
            rep.u.extend_from_slice(&frag.u[..]);
            rep.scales.extend_from_slice(&frag.scales[..]);
            rep.mins.extend_from_slice(&frag.mins[..]);
            rep.d.extend_from_slice(&frag.d[..]);
            rep.dmin.extend_from_slice(&frag.dmin[..]);
        }
        st.rep_bytes += repq4nib64_bytes(&rep);
        st.orig_bytes += w.rows * blocks * 144;
        st.q4_tensors += 1;
        w.rep_kind = 1;
        w.rep_idx = store.q4.len();
        store.q4.push(rep);
    } else if w.type_id == GGML_Q6_K && w.cols % 256 == 0
        && w.rows % 32 == 0
    {
        let groups = w.rows / 32;
        let t = threads.min(groups).max(1);
        let wv = *w;
        let frags: Vec<RepQ6> = if t == 1 {
            let mut v: Vec<RepQ6> = Vec::new();
            v.push(fill_q6_groups(path, data_start, wv, 0, groups));
            v
        } else {
            thread::scope(|scope| {
                let mut handles = Vec::new();
                let mut i = 1;
                while i < t {
                    let (a, b) = group_range(groups, t, i);
                    handles.push(scope.spawn(move || {
                        fill_q6_groups(path, data_start, wv, a, b)
                    }));
                    i += 1;
                }
                let (a, b) = group_range(groups, t, 0);
                let mut v: Vec<RepQ6> = Vec::new();
                v.push(fill_q6_groups(path, data_start, wv, a, b));
                for h in handles {
                    v.push(h.join().unwrap());
                }
                v
            })
        };
        let mut rep = RepQ6 {
            rows: w.rows,
            cols: w.cols,
            blocks,
            r: 32,
            c: Vec::new(),
            scales: Vec::new(),
            d: Vec::new(),
        };
        for frag in frags.iter() {
            rep.c.extend_from_slice(&frag.c[..]);
            rep.scales.extend_from_slice(&frag.scales[..]);
            rep.d.extend_from_slice(&frag.d[..]);
        }
        st.rep_bytes += repq6_bytes(&rep);
        st.orig_bytes += w.rows * blocks * 210;
        st.q6_tensors += 1;
        w.rep_kind = 2;
        w.rep_idx = store.q6.len();
        store.q6.push(rep);
    } else {
        let file = match File::open(path) {
            Ok(f) => f,
            Err(e) => fail(format!("open {}: {}", path, e)),
        };
        let data = read_tensor_bytes(&file, data_start, *w);
        repack_one(&data, w, store, fb, st);
    }
}

'''


def sub(src, old, new, count=1):
    assert src.count(old) == count, (old[:70], src.count(old))
    return src.replace(old, new)


def main():
    src = open(SRC).read()
    print(f"v17 sha256={hashlib.sha256(src.encode()).hexdigest()}")
    src = sub(src, "use std::time::Instant;",
              "use std::thread;\nuse std::time::Instant;")
    # Replace repack_stream whole-fn between its doc comment and
    # the tokenizer section header.
    start = src.index("/// Chunked streaming convert:")
    end = src.index("// ---------- engine-v2: tokenizer")
    assert "fn repack_stream" in src[start:end]
    src = src[:start] + NEW_REPACK + src[end:]
    # CLI: --load-threads N (0 = auto).
    src = sub(src, "    let mut debug = false; // top5 + checksum in the timed loop",
              "    let mut debug = false; // top5 + checksum in the timed loop\n"
              "    let mut load_threads: usize = 0; // s202: 0=auto min(avail,4)")
    src = sub(src, '|| arg == "--prefill" || arg == "--attn" || arg == "--chunk"',
              '|| arg == "--prefill" || arg == "--attn" || arg == "--chunk"\n'
              '            || arg == "--load-threads"')
    src = sub(src, """            } else if val == "repack" {""",
              """            } else if arg == "--load-threads" {
                load_threads = match parse_usize(&val) {
                    Some(n) if n <= 8 => n,
                    _ => fail(format!("bad --load-threads \\"{}\\" (0..8)",
                                     val)),
                };
            } else if val == "repack" {""")
    src = sub(src, """    if chunk_t == 0 {""",
              """    if load_threads == 0 {
        load_threads = match thread::available_parallelism() {
            Ok(v) => v.get().min(4),
            Err(_) => 1,
        };
    }
    if chunk_t == 0 {""")
    # Call sites: &file -> &path, append load_threads.
    src = sub(src, "repack_stream(&file, data_start,",
              "repack_stream(&path, data_start,", count=9)
    lines = src.split("\n")
    n = 0
    for i, ln in enumerate(lines):
        if "repack_stream(&path, data_start," in ln:
            assert "&mut store, &mut fb, &mut rst);" in lines[i + 1]
            lines[i + 1] = lines[i + 1].replace(
                "&mut rst);", "&mut rst, load_threads);")
            n += 1
    assert n == 9, n
    src = "\n".join(lines)
    # Weights line reports thread count.
    src = sub(src, '"weights mode={} q4_tensors={}',
              '"weights mode={} load_threads={} q4_tensors={}')
    src = sub(src, """             if orig_drop { "orig-drop" } else { "repack" },
             rst.q4_tensors,""",
              """             if orig_drop { "orig-drop" } else { "repack" },
             load_threads, rst.q4_tensors,""")
    src = sub(src, 'println!("v17 attn={}', 'println!("v18-parload attn={}')
    src = src.replace("engine_v17", "engine_v18parload")
    for marker in ["fill_q4_groups", "fill_q6_groups", "group_range",
                   "--load-threads", "thread::scope"]:
        assert marker in src, marker
    open(OUT, "w").write(src)
    print(f"engine.rt {len(src.splitlines())} lines "
          f"sha256={hashlib.sha256(src.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
