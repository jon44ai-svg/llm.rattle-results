#!/usr/bin/env python3
"""engine-v18-parload2 = engine-v17 + s229 disjoint-slice parload.

s202 (engine-v18-parload) partitioned repack_stream row-groups
across --load-threads scoped threads but each worker built its own
RepStore fragment and the main thread concatenated them: one extra
458 MB copy, ~+10% load at t1 [VM t1] and a serial Amdahl tail at
t2/t4. s229 preallocates the full repacked tensor once and each
worker fills its disjoint group range in place (raw-pointer slices,
ranges partition [0, groups) so no two workers alias), removing
the fragment copy at every thread count; t1 runs the exact v17
serial fill on the preallocated rep (no spawn, no copy). Store byte-identical to serial (same rep_idx order, same
gen_sha gate). Partition is by row-group, not tensor, so the
~128 MB embedding splits too. orig-drop mode unchanged (serial).

Gate: zero simplify notes, Paris, pp128/gen128 gen_sha
6f9867799d6f at load-threads 1/2/4, load_s paired [VM t1/t2].
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")

NEW_REPACK = r'''/// s229: fill Q4 row-groups [rg0, rg1) in place into the disjoint
/// slice of the preallocated rep starting at group rg0. Pointers
/// are the rep field bases already offset by rg0 groups (caller);
/// group ranges partition [0, groups), so concurrent fills never
/// alias. Fill logic is v17 repack_stream's, verbatim per group,
/// with fragment-local indices (lrg = rg - rg0).
fn fill_q4_groups(path: &str, data_start: usize, w: Weight,
                  rg0: usize, rg1: usize,
                  u_ptr: usize, scales_ptr: usize, mins_ptr: usize,
                  d_ptr: usize, dmin_ptr: usize) {
    let blocks = w.cols / 256;
    let groups = rg1 - rg0;
    let u_out = unsafe {
        core::slice::from_raw_parts_mut(
            u_ptr as *mut u8, groups * blocks * 256 * 32)
    };
    let scales_out = unsafe {
        core::slice::from_raw_parts_mut(
            scales_ptr as *mut u8, groups * blocks * 8 * 64)
    };
    let mins_out = unsafe {
        core::slice::from_raw_parts_mut(
            mins_ptr as *mut u8, groups * blocks * 8 * 64)
    };
    let d_out = unsafe {
        core::slice::from_raw_parts_mut(
            d_ptr as *mut f32, groups * blocks * 64)
    };
    let dmin_out = unsafe {
        core::slice::from_raw_parts_mut(
            dmin_ptr as *mut f32, groups * blocks * 64)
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
                d_out[(lrg * blocks + b) * 64 + meta_lane] =
                    f16_to_f32(u16_at(blk, 0));
                dmin_out[(lrg * blocks + b) * 64 + meta_lane] =
                    f16_to_f32(u16_at(blk, 2));
                let u_base = (lrg * blocks + b) * 256 * 32 + pair;
                let mut j = 0;
                while j < 8 {
                    let (scale, mn) = scale_min(&blk[4..16], j);
                    scales_out[((lrg * blocks + b) * 8 + j) * 64
                        + meta_lane] = scale as u8;
                    mins_out[((lrg * blocks + b) * 8 + j) * 64
                        + meta_lane] = mn as u8;
                    let qs_base = 16 + 32 * (j / 2);
                    let high = j % 2 == 1;
                    let mut k = 0;
                    while k < 32 {
                        let byte = blk[qs_base + k];
                        let u = if high { byte >> 4 } else { byte & 0x0f };
                        let idx = u_base + (j * 32 + k) * 32;
                        if parity == 0 {
                            u_out[idx] = u;
                        } else {
                            u_out[idx] |= u << 4;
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
}

/// s229: fill Q6 row-groups [rg0, rg1) in place, disjoint slice
/// of the preallocated rep (see fill_q4_groups).
fn fill_q6_groups(path: &str, data_start: usize, w: Weight,
                  rg0: usize, rg1: usize,
                  c_ptr: usize, scales_ptr: usize, d_ptr: usize) {
    let blocks = w.cols / 256;
    let groups = rg1 - rg0;
    let c_out = unsafe {
        core::slice::from_raw_parts_mut(
            c_ptr as *mut i8, groups * blocks * 256 * 32)
    };
    let scales_out = unsafe {
        core::slice::from_raw_parts_mut(
            scales_ptr as *mut i8, groups * blocks * 16 * 32)
    };
    let d_out = unsafe {
        core::slice::from_raw_parts_mut(
            d_ptr as *mut f32, groups * blocks * 32)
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
                d_out[(lrg * blocks + b) * 32 + lane] =
                    f16_to_f32(u16_at(blk, 208));
                let mut j = 0;
                while j < 16 {
                    scales_out[((lrg * blocks + b) * 16 + j) * 32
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
                            c_out[c_base + pos * 32] =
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
}


/// s229 t1: exact v17 serial fill on the preallocated rep
/// (Vec-field indexing, no raw slices, no spawn, no copy), so
/// --load-threads 1 costs what v17 serial costs by construction.
/// The raw-slice fill above measured slower single-threaded
/// (aliasing defeats the Vec-field codegen); it is only used
/// where threads actually split the work.
fn fill_q4_serial(path: &str, data_start: usize, w: Weight,
                  rep: &mut RepQ4Nib64) {
    let blocks = w.cols / 256;
    let groups = w.rows / 64;
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) => fail(format!("open {}: {}", path, e)),
    };
    let group_bytes = 64 * blocks * 144;
    let mut data = vec![0u8; group_bytes];
    let mut rg = 0;
    while rg < groups {
        if let Err(e) = file.read_exact_at(
            &mut data[..],
            (data_start + w.off + rg * group_bytes) as u64)
        {
            fail(format!("read tensor group at {}: {}", w.off, e));
        }
        let mut local = 0;
        while local < 64 {
            let pair = local / 2;
            let parity = local % 2;
            let meta_lane = parity * 32 + pair;
            let mut b = 0;
            while b < blocks {
                let blk = &data[(local * blocks + b) * 144
                    ..(local * blocks + b + 1) * 144];
                rep.d[(rg * blocks + b) * 64 + meta_lane] =
                    f16_to_f32(u16_at(blk, 0));
                rep.dmin[(rg * blocks + b) * 64 + meta_lane] =
                    f16_to_f32(u16_at(blk, 2));
                let u_base = (rg * blocks + b) * 256 * 32 + pair;
                let mut j = 0;
                while j < 8 {
                    let (scale, mn) = scale_min(&blk[4..16], j);
                    rep.scales[((rg * blocks + b) * 8 + j) * 64
                        + meta_lane] = scale as u8;
                    rep.mins[((rg * blocks + b) * 8 + j) * 64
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

}

/// s229 t1: exact v17 serial Q6 fill (see fill_q4_serial).
fn fill_q6_serial(path: &str, data_start: usize, w: Weight,
                  rep: &mut RepQ6) {
    let blocks = w.cols / 256;
    let groups = w.rows / 32;
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) => fail(format!("open {}: {}", path, e)),
    };
    let group_bytes = 32 * blocks * 210;
    let mut data = vec![0u8; group_bytes];
    let mut rg = 0;
    while rg < groups {
        if let Err(e) = file.read_exact_at(
            &mut data[..],
            (data_start + w.off + rg * group_bytes) as u64)
        {
            fail(format!("read tensor group at {}: {}", w.off, e));
        }
        let mut lane = 0;
        while lane < 32 {
            let mut b = 0;
            while b < blocks {
                let blk = &data[(lane * blocks + b) * 210
                    ..(lane * blocks + b + 1) * 210];
                rep.d[(rg * blocks + b) * 32 + lane] =
                    f16_to_f32(u16_at(blk, 208));
                let mut j = 0;
                while j < 16 {
                    rep.scales[((rg * blocks + b) * 16 + j) * 32
                        + lane] = blk[192 + j] as i8;
                    j += 1;
                }
                let c_base = (rg * blocks + b) * 256 * 32 + lane;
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

/// Chunked streaming convert, parallel by row-group (s229):
/// the full repacked tensor is preallocated once and scoped
/// threads fill disjoint group ranges in place -- no fragment
/// concat copy at any thread count. threads == 1 runs the
/// exact v17 serial fill (fill_q4_serial/fill_q6_serial), so
/// t1 pays neither copy nor raw-slice codegen. Byte-identical
/// to the serial store.
fn repack_stream(path: &str, data_start: usize, w: &mut Weight,
                 store: &mut RepStore, fb: &mut Vec<Vec<u8>>,
                 st: &mut RepStats, threads: usize) {
    let blocks = w.cols / 256;
    if w.type_id == GGML_Q4_K && w.cols % 256 == 0 && w.rows % 64 == 0 {
        let groups = w.rows / 64;
        let t = threads.min(groups).max(1);
        let wv = *w;
        let mut rep = RepQ4Nib64 {
            rows: w.rows,
            cols: w.cols,
            blocks,
            u: vec![0u8; groups * blocks * 256 * 32],
            scales: vec![0u8; groups * blocks * 8 * 64],
            mins: vec![0u8; groups * blocks * 8 * 64],
            d: vec![0.0f32; groups * blocks * 64],
            dmin: vec![0.0f32; groups * blocks * 64],
        };
        let u_base = rep.u.as_mut_ptr() as usize;
        let scales_base = rep.scales.as_mut_ptr() as usize;
        let mins_base = rep.mins.as_mut_ptr() as usize;
        let d_base = rep.d.as_mut_ptr() as usize;
        let dmin_base = rep.dmin.as_mut_ptr() as usize;
        // Per-group element counts; byte offsets scale by elem size.
        let u_pg = blocks * 256 * 32;
        let sm_pg = blocks * 8 * 64;
        let d_pg = blocks * 64;
        if t == 1 {
            fill_q4_serial(path, data_start, wv, &mut rep);
        } else {
            thread::scope(|scope| {
                let mut handles = Vec::new();
                let mut i = 1;
                while i < t {
                    let (a, b) = group_range(groups, t, i);
                    handles.push(scope.spawn(move || {
                        fill_q4_groups(
                            path, data_start, wv, a, b,
                            u_base + a * u_pg,
                            scales_base + a * sm_pg,
                            mins_base + a * sm_pg,
                            d_base + a * d_pg * 4,
                            dmin_base + a * d_pg * 4)
                    }));
                    i += 1;
                }
                let (a, b) = group_range(groups, t, 0);
                fill_q4_groups(path, data_start, wv, a, b,
                               u_base, scales_base, mins_base,
                               d_base, dmin_base);
                for h in handles {
                    h.join().unwrap();
                }
            });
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
        let mut rep = RepQ6 {
            rows: w.rows,
            cols: w.cols,
            blocks,
            r: 32,
            c: vec![0i8; groups * blocks * 256 * 32],
            scales: vec![0i8; groups * blocks * 16 * 32],
            d: vec![0.0f32; groups * blocks * 32],
        };
        let c_base = rep.c.as_mut_ptr() as usize;
        let scales_base = rep.scales.as_mut_ptr() as usize;
        let d_base = rep.d.as_mut_ptr() as usize;
        let c_pg = blocks * 256 * 32;
        let scales_pg = blocks * 16 * 32;
        let d_pg = blocks * 32;
        if t == 1 {
            fill_q6_serial(path, data_start, wv, &mut rep);
        } else {
            thread::scope(|scope| {
                let mut handles = Vec::new();
                let mut i = 1;
                while i < t {
                    let (a, b) = group_range(groups, t, i);
                    handles.push(scope.spawn(move || {
                        fill_q6_groups(
                            path, data_start, wv, a, b,
                            c_base + a * c_pg,
                            scales_base + a * scales_pg,
                            d_base + a * d_pg * 4)
                    }));
                    i += 1;
                }
                let (a, b) = group_range(groups, t, 0);
                fill_q6_groups(path, data_start, wv, a, b,
                               c_base, scales_base, d_base);
                for h in handles {
                    h.join().unwrap();
                }
            });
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
    src = sub(src, 'println!("v17 attn={}', 'println!("v18-parload2 attn={}')
    src = src.replace("engine_v17", "engine_v18parload2")
    for marker in ["fill_q4_groups", "fill_q6_groups", "group_range",
                   "--load-threads", "thread::scope",
                   "from_raw_parts_mut"]:
        assert marker in src, marker
    open(OUT, "w").write(src)
    print(f"engine.rt {len(src.splitlines())} lines "
          f"sha256={hashlib.sha256(src.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
