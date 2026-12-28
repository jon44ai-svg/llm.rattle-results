#!/usr/bin/env python3
"""Derive engine-threaded2/engine.rt from ../engine-v12/engine.rt.

Persistent worker pool (spin on atomic generation, then park; SeqCst
Dekker pairs, as engine-threaded) partitioning by row-group / row-tile
units, generic over job kind:
  decode  kind0 nib64 Q4 (64-row groups), kind1 r32 Q6 (32-row
          groups), kind2 orig-layout matvec rows (fallback + orig
          prefill logits)
  prefill kind3 n4 Q4 (4-row tiles), kind4/5 tlane Q4/Q6 (rows),
          kind6 rep Q4 (64-row groups), kind7 rep Q6 (32-row groups)
Each kernel body becomes *_range(u0,u1) verbatim except loop bounds
and (prefill) zeroing only its own out slice; per-row accumulation
order unchanged => bit-identical at any thread count. Main computes
chunk 0. Anchor-asserted: every replacement matches expected count.
"""
import pathlib

HERE = pathlib.Path(__file__).parent
src = (HERE.parent / "engine-v12" / "engine.rt").read_text()


def sub(old, new, count=1):
    global src
    assert src.count(old) == count, \
        f"anchor count {src.count(old)} != {count}: {old[:90]!r}"
    src = src.replace(old, new)


# --- header / imports / usage ---
sub("// Engine-v12: engine-v11 + SIMD 8x8 blocked transpose /",
    "// Engine-threaded2: engine-v12 + persistent worker pool over\n"
    "// decode row-groups (nib64/r32) and prefill row tiles\n"
    "// (n4/tlane/rep), --threads N. Per-row math unchanged,\n"
    "// bit-identical ids at any thread count. Base:\n"
    "// Engine-v12: engine-v11 + SIMD 8x8 blocked transpose /")
sub("use std::time::Instant;",
    "use std::time::Instant;\n"
    "use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};\n"
    "use std::sync::{Arc, Mutex};")
sub("//   [--attn simd|w|exact] [--debug]",
    "//   [--attn simd|w|exact] [--debug] [--threads N=1]\n"
    "//   [--spin N=1000] [--min-bytes N=1500000]")

POOL = r'''
// ---------- persistent worker pool over row-group/tile units ----------
// Main writes the job descriptor (raw pointers as usize in atomics),
// bumps generation (SeqCst), unparks workers only if any parked,
// computes chunk 0 itself, then spins / parks until done == workers
// (last worker unparks main). Workers spin `spin` iters on generation
// (covers back-to-back Q->K->V / gate->up), then park() so attention/
// argmax gaps burn no CPU quota. SeqCst on both sides of both Dekker
// pairs (dispatch/park, done/main-park): Release/Acquire alone allows
// the store-load reordering that misses an unpark and deadlocks
// (engine-threaded, seen live). Static equal unit chunks: every unit
// costs the same, per-row accumulation order unchanged, chunks write
// disjoint out rows => bit-identical at any thread count. Pointers
// stay valid because main waits for all workers before returning.
// Kinds: 0 nib64 dec, 1 r32 dec, 2 orig matvec rows, 3 n4 pre,
// 4 tlane Q4 pre, 5 tlane Q6 pre, 6 rep Q4 pre, 7 rep Q6 pre.
// work_bytes (prefill: weight bytes x t_count) gates parallel vs
// serial via min_bytes; stats split decode (kind<=2) / prefill.

struct Pool {
    n: usize,          // total threads incl. main; 1 = no workers
    min_bytes: usize,
    spin: usize,
    generation: AtomicU64,
    _pad1: [u64; 7],
    done: AtomicU64,
    _pad2: [u64; 7],
    shutdown: AtomicU64,
    parked: AtomicU64, // workers in/about to park; main unparks only if >0
    main_parked: AtomicU64,
    // job descriptor, written by main before each generation bump
    kind: AtomicUsize,
    w_ptr: AtomicUsize,    // RepQ4Nib64 / RepQ6 / orig data bytes
    w_len: AtomicUsize,    // orig data slice len (kinds 2,3,4,5)
    acts_ptr: AtomicUsize, // [Q8K] (dec) or ActsT (pre)
    out_ptr: AtomicUsize,
    rows: AtomicUsize,
    cols: AtomicUsize,
    t_count: AtomicUsize,
    type_id: AtomicUsize,
    units: AtomicUsize,
    chunk: AtomicUsize,
    threads: Mutex<Vec<std::thread::Thread>>,
    main_thread: Mutex<Vec<std::thread::Thread>>, // 0/1 entries
    // stats, main-written atomics; d = decode kind<=2, p = prefill
    d_par_calls: AtomicU64, d_par_bytes: AtomicU64,
    d_par_wall_ns: AtomicU64, d_dispatch_ns: AtomicU64,
    d_wait_ns: AtomicU64, d_ser_calls: AtomicU64,
    d_ser_bytes: AtomicU64, d_ser_wall_ns: AtomicU64,
    p_par_calls: AtomicU64, p_par_bytes: AtomicU64,
    p_par_wall_ns: AtomicU64, p_dispatch_ns: AtomicU64,
    p_wait_ns: AtomicU64, p_ser_calls: AtomicU64,
    p_ser_bytes: AtomicU64, p_ser_wall_ns: AtomicU64,
}

fn pool_new(n: usize, min_bytes: usize, spin: usize) -> Pool {
    Pool {
        n, min_bytes, spin,
        generation: AtomicU64::new(0), _pad1: [0; 7],
        done: AtomicU64::new(0), _pad2: [0; 7],
        shutdown: AtomicU64::new(0), parked: AtomicU64::new(0),
        main_parked: AtomicU64::new(0),
        kind: AtomicUsize::new(0), w_ptr: AtomicUsize::new(0),
        w_len: AtomicUsize::new(0), acts_ptr: AtomicUsize::new(0),
        out_ptr: AtomicUsize::new(0), rows: AtomicUsize::new(0),
        cols: AtomicUsize::new(0), t_count: AtomicUsize::new(0),
        type_id: AtomicUsize::new(0), units: AtomicUsize::new(0),
        chunk: AtomicUsize::new(0),
        threads: Mutex::new(Vec::new()),
        main_thread: Mutex::new(Vec::new()),
        d_par_calls: AtomicU64::new(0), d_par_bytes: AtomicU64::new(0),
        d_par_wall_ns: AtomicU64::new(0),
        d_dispatch_ns: AtomicU64::new(0), d_wait_ns: AtomicU64::new(0),
        d_ser_calls: AtomicU64::new(0), d_ser_bytes: AtomicU64::new(0),
        d_ser_wall_ns: AtomicU64::new(0),
        p_par_calls: AtomicU64::new(0), p_par_bytes: AtomicU64::new(0),
        p_par_wall_ns: AtomicU64::new(0),
        p_dispatch_ns: AtomicU64::new(0), p_wait_ns: AtomicU64::new(0),
        p_ser_calls: AtomicU64::new(0), p_ser_bytes: AtomicU64::new(0),
        p_ser_wall_ns: AtomicU64::new(0),
    }
}

/// Orig-layout matvec rows [r0, r1); y is the full output slice.
fn matvec_rows_range(data: &[u8], type_id: u32, cols: usize,
                     acts: &[Q8K], y: &mut [f32],
                     r0: usize, r1: usize) {
    let mut r = r0;
    while r < r1 {
        y[r] = if type_id == GGML_Q4_K {
            q4k_row_int_simd(data, r, cols, acts)
        } else {
            q6k_row_int_simd(data, r, cols, acts)
        };
        r += 1;
    }
}

/// Execute units [u0, u1) of the current descriptor. Used by workers
/// and by main (chunk 0, or the whole job when serial).
/// SAFETY (unproved): main waits for done==workers before the
/// weight/acts/out buffers are reused or freed; chunks are disjoint.
fn pool_exec(pool: &Pool, u0: usize, u1: usize) {
    if u0 >= u1 {
        return;
    }
    let kind = pool.kind.load(Ordering::Acquire);
    let w_ptr = pool.w_ptr.load(Ordering::Acquire);
    let acts_ptr = pool.acts_ptr.load(Ordering::Acquire);
    let rows = pool.rows.load(Ordering::Acquire);
    let cols = pool.cols.load(Ordering::Acquire);
    let t_count = pool.t_count.load(Ordering::Acquire);
    let out_len = if kind >= 3 { rows * t_count } else { rows };
    let out = unsafe {
        core::slice::from_raw_parts_mut(
            pool.out_ptr.load(Ordering::Acquire) as *mut f32, out_len)
    };
    if kind == 0 {
        let rep = unsafe { &*(w_ptr as *const RepQ4Nib64) };
        let acts = unsafe {
            core::slice::from_raw_parts(acts_ptr as *const Q8K, cols / 256)
        };
        matvec_nib64_q4_range(rep, acts, out, u0, u1);
    } else if kind == 1 {
        let rep = unsafe { &*(w_ptr as *const RepQ6) };
        let acts = unsafe {
            core::slice::from_raw_parts(acts_ptr as *const Q8K, cols / 256)
        };
        matvec_r32_q6_range(rep, acts, out, u0, u1);
    } else if kind == 6 {
        let rep = unsafe { &*(w_ptr as *const RepQ4Nib64) };
        let at = unsafe { &*(acts_ptr as *const ActsT) };
        matmat_rep_q4_range(rep, at, t_count, out, u0, u1);
    } else if kind == 7 {
        let rep = unsafe { &*(w_ptr as *const RepQ6) };
        let at = unsafe { &*(acts_ptr as *const ActsT) };
        matmat_rep_q6_range(rep, at, t_count, out, u0, u1);
    } else {
        let data = unsafe {
            core::slice::from_raw_parts(
                w_ptr as *const u8,
                pool.w_len.load(Ordering::Acquire))
        };
        if kind == 2 {
            let acts = unsafe {
                core::slice::from_raw_parts(
                    acts_ptr as *const Q8K, cols / 256)
            };
            matvec_rows_range(
                data, pool.type_id.load(Ordering::Acquire) as u32,
                cols, acts, out, u0, u1);
        } else {
            let at = unsafe { &*(acts_ptr as *const ActsT) };
            if kind == 3 {
                matmat_n4_q4_range(data, rows, cols, at, t_count,
                                   out, u0, u1);
            } else if kind == 4 {
                matmat_tlane_q4_range(data, rows, cols, at, t_count,
                                      out, u0, u1);
            } else {
                matmat_tlane_q6_range(data, rows, cols, at, t_count,
                                      out, u0, u1);
            }
        }
    }
}

fn pool_worker(pool: Arc<Pool>, idx: usize) {
    {
        let mut guard = pool.threads.lock().unwrap();
        guard.push(std::thread::current());
    }
    let mut seen: u64 = 0;
    loop {
        let mut spins: usize = 0;
        while pool.generation.load(Ordering::Acquire) == seen {
            if spins < pool.spin {
                core::hint::spin_loop();
                spins += 1;
            } else {
                // parked++ BEFORE rechecking generation (Dekker):
                // if main bumps after the recheck it must see
                // parked > 0 and unpark; if it bumped before, the
                // recheck sees it and we never park. SeqCst both
                // sides; see header comment.
                pool.parked.fetch_add(1, Ordering::SeqCst);
                if pool.generation.load(Ordering::SeqCst) == seen {
                    std::thread::park();
                }
                pool.parked.fetch_add(18446744073709551615,
                                      Ordering::SeqCst);
                spins = 0;
            }
        }
        seen = pool.generation.load(Ordering::Acquire);
        if pool.shutdown.load(Ordering::Acquire) != 0 {
            return;
        }
        let units = pool.units.load(Ordering::Acquire);
        let chunk = pool.chunk.load(Ordering::Acquire);
        let u0 = idx * chunk;
        let u1 = if u0 + chunk < units { u0 + chunk } else { units };
        pool_exec(&pool, u0, u1);
        let prev = pool.done.fetch_add(1, Ordering::SeqCst);
        if prev + 1 == (pool.n - 1) as u64
            && pool.main_parked.load(Ordering::SeqCst) > 0 {
            let guard = pool.main_thread.lock().unwrap();
            if !guard.is_empty() {
                guard[0].unpark();
            }
        }
    }
}

/// Spawn n-1 workers; waits until every worker registered its Thread
/// handle so no dispatch unpark can be missed.
fn pool_start(pool: &Arc<Pool>) -> Vec<std::thread::JoinHandle<()>> {
    if pool.n > 1 {
        pool.main_thread.lock().unwrap().push(std::thread::current());
    }
    let mut handles: Vec<std::thread::JoinHandle<()>> = Vec::new();
    let mut idx = 1;
    while idx < pool.n {
        let worker_pool = pool.clone();
        handles.push(std::thread::spawn(
            move || pool_worker(worker_pool, idx)));
        idx += 1;
    }
    while pool.threads.lock().unwrap().len() < pool.n - 1 {
        std::thread::yield_now();
    }
    handles
}

fn pool_shutdown(pool: &Pool,
                 handles: &mut Vec<std::thread::JoinHandle<()>>) {
    if pool.n > 1 {
        pool.shutdown.store(1, Ordering::Release);
        let g = pool.generation.load(Ordering::Acquire);
        pool.generation.store(g + 1, Ordering::Release);
        let guard = pool.threads.lock().unwrap();
        let mut i = 0;
        while i < guard.len() {
            guard[i].unpark();
            i += 1;
        }
        drop(guard);
    }
    while !handles.is_empty() {
        let h = handles.pop().unwrap();
        h.join();
    }
}

/// Run one job: serial in main when threads<=1 / units<2 /
/// work_bytes < min_bytes, else dispatch + chunk 0 + wait.
fn pool_run(pool: &Pool, kind: usize, w_ptr: usize, w_len: usize,
            acts_ptr: usize, out_ptr: usize, rows: usize,
            cols: usize, t_count: usize, type_id: usize,
            units: usize, work_bytes: usize) {
    let pre = kind >= 3;
    let t0 = Instant::now();
    pool.kind.store(kind, Ordering::Relaxed);
    pool.w_ptr.store(w_ptr, Ordering::Relaxed);
    pool.w_len.store(w_len, Ordering::Relaxed);
    pool.acts_ptr.store(acts_ptr, Ordering::Relaxed);
    pool.out_ptr.store(out_ptr, Ordering::Relaxed);
    pool.rows.store(rows, Ordering::Relaxed);
    pool.cols.store(cols, Ordering::Relaxed);
    pool.t_count.store(t_count, Ordering::Relaxed);
    pool.type_id.store(type_id, Ordering::Relaxed);
    pool.units.store(units, Ordering::Relaxed);
    if pool.n <= 1 || units < 2 || work_bytes < pool.min_bytes {
        pool_exec(pool, 0, units);
        let ns = t0.elapsed().as_nanos() as u64;
        if pre {
            pool.p_ser_calls.fetch_add(1, Ordering::Relaxed);
            pool.p_ser_bytes.fetch_add(work_bytes as u64,
                                       Ordering::Relaxed);
            pool.p_ser_wall_ns.fetch_add(ns, Ordering::Relaxed);
        } else {
            pool.d_ser_calls.fetch_add(1, Ordering::Relaxed);
            pool.d_ser_bytes.fetch_add(work_bytes as u64,
                                       Ordering::Relaxed);
            pool.d_ser_wall_ns.fetch_add(ns, Ordering::Relaxed);
        }
        return;
    }
    let chunk = (units + pool.n - 1) / pool.n;
    pool.chunk.store(chunk, Ordering::Relaxed);
    pool.done.store(0, Ordering::Relaxed);
    let g = pool.generation.load(Ordering::Acquire);
    pool.generation.store(g + 1, Ordering::SeqCst);
    if pool.parked.load(Ordering::SeqCst) > 0 {
        let guard = pool.threads.lock().unwrap();
        let mut i = 0;
        while i < guard.len() {
            guard[i].unpark();
            i += 1;
        }
    }
    let dispatch_ns = t0.elapsed().as_nanos() as u64;
    pool_exec(pool, 0, if chunk < units { chunk } else { units });
    let t_wait = Instant::now();
    let want = (pool.n - 1) as u64;
    let mut spins: usize = 0;
    while pool.done.load(Ordering::Acquire) < want {
        if spins < pool.spin {
            core::hint::spin_loop();
            spins += 1;
        } else {
            // Park instead of yield-spinning: yield loop steals
            // quota from workers. Last worker unparks main;
            // SeqCst Dekker pair with worker done++/main_parked.
            pool.main_parked.store(1, Ordering::SeqCst);
            if pool.done.load(Ordering::SeqCst) < want {
                std::thread::park();
            }
            pool.main_parked.store(0, Ordering::SeqCst);
            spins = 0;
        }
    }
    let wait_ns = t_wait.elapsed().as_nanos() as u64;
    let wall_ns = t0.elapsed().as_nanos() as u64;
    if pre {
        pool.p_par_calls.fetch_add(1, Ordering::Relaxed);
        pool.p_par_bytes.fetch_add(work_bytes as u64, Ordering::Relaxed);
        pool.p_par_wall_ns.fetch_add(wall_ns, Ordering::Relaxed);
        pool.p_dispatch_ns.fetch_add(dispatch_ns, Ordering::Relaxed);
        pool.p_wait_ns.fetch_add(wait_ns, Ordering::Relaxed);
    } else {
        pool.d_par_calls.fetch_add(1, Ordering::Relaxed);
        pool.d_par_bytes.fetch_add(work_bytes as u64, Ordering::Relaxed);
        pool.d_par_wall_ns.fetch_add(wall_ns, Ordering::Relaxed);
        pool.d_dispatch_ns.fetch_add(dispatch_ns, Ordering::Relaxed);
        pool.d_wait_ns.fetch_add(wait_ns, Ordering::Relaxed);
    }
}

fn pool_stats_line(pool: &Pool, tag: &str, pre: bool) {
    let (pc, pb, pw, dn, wn, sc, sb, sw) = if pre {
        (pool.p_par_calls.load(Ordering::Acquire),
         pool.p_par_bytes.load(Ordering::Acquire),
         pool.p_par_wall_ns.load(Ordering::Acquire),
         pool.p_dispatch_ns.load(Ordering::Acquire),
         pool.p_wait_ns.load(Ordering::Acquire),
         pool.p_ser_calls.load(Ordering::Acquire),
         pool.p_ser_bytes.load(Ordering::Acquire),
         pool.p_ser_wall_ns.load(Ordering::Acquire))
    } else {
        (pool.d_par_calls.load(Ordering::Acquire),
         pool.d_par_bytes.load(Ordering::Acquire),
         pool.d_par_wall_ns.load(Ordering::Acquire),
         pool.d_dispatch_ns.load(Ordering::Acquire),
         pool.d_wait_ns.load(Ordering::Acquire),
         pool.d_ser_calls.load(Ordering::Acquire),
         pool.d_ser_bytes.load(Ordering::Acquire),
         pool.d_ser_wall_ns.load(Ordering::Acquire))
    };
    println!("pool {} par_calls={} par_MB={:.1} par_wall_ms={:.1} \
              par_GBs={:.2} dispatch_us_per_call={:.2} \
              wait_us_per_call={:.2} ser_calls={} ser_MB={:.1} \
              ser_wall_ms={:.1} ser_GBs={:.2}",
             tag, pc, pb as f64 / 1.0e6, pw as f64 / 1.0e6,
             if pw > 0 { pb as f64 / pw as f64 } else { 0.0 },
             if pc > 0 { dn as f64 / pc as f64 / 1000.0 } else { 0.0 },
             if pc > 0 { wn as f64 / pc as f64 / 1000.0 } else { 0.0 },
             sc, sb as f64 / 1.0e6, sw as f64 / 1.0e6,
             if sw > 0 { sb as f64 / sw as f64 } else { 0.0 });
}

'''

# Insert pool before matvec_q (its first dispatcher user).
sub("fn matvec_q(data: &[u8], w: Weight, x: &[f32], acts: &[Q8K],\n"
    "            y: &mut [f32]) {",
    POOL + "fn matvec_q(data: &[u8], w: Weight, x: &[f32], acts: &[Q8K],\n"
    "            y: &mut [f32], pool: &Pool) {")

# matvec_q body: row loop -> pool_run kind2
sub("""    assert!(acts.len() >= w.cols / 256);
    let mut r = 0;
    while r < w.rows {
        y[r] = if w.type_id == GGML_Q4_K {
            q4k_row_int_simd(data, r, w.cols, acts)
        } else {
            q6k_row_int_simd(data, r, w.cols, acts)
        };
        r += 1;
    }
}""",
"""    assert!(acts.len() >= w.cols / 256);
    let bb = if w.type_id == GGML_Q4_K { 144 } else { 210 };
    pool_run(pool, 2, data.as_ptr() as usize, data.len(),
             acts.as_ptr() as usize, y.as_mut_ptr() as usize,
             w.rows, w.cols, 1, w.type_id as usize, w.rows,
             w.rows * (w.cols / 256) * bb);
}""")

# matvec / matvec_q_rep / matvec_rep dispatchers
sub("""fn matvec(data: &[u8], w: Weight, x: &[f32], y: &mut [f32],
          acts: &mut [Q8K], stats: &mut QuantStats) {
    quantize_input(x, w.cols, acts, stats);
    matvec_q(data, w, x, acts, y);
}""",
"""fn matvec(data: &[u8], w: Weight, x: &[f32], y: &mut [f32],
          acts: &mut [Q8K], stats: &mut QuantStats, pool: &Pool) {
    quantize_input(x, w.cols, acts, stats);
    matvec_q(data, w, x, acts, y, pool);
}""")
sub("""fn matvec_q_rep(store: &RepStore, fb: &[Vec<u8>], w: Weight,
                x: &[f32], acts: &[Q8K], y: &mut [f32]) {
    assert!(x.len() >= w.cols && y.len() >= w.rows);
    if w.rep_kind == 1 {
        assert!(acts.len() >= w.cols / 256);
        matvec_nib64_q4(&store.q4[w.rep_idx], acts, y);
    } else if w.rep_kind == 2 {
        assert!(acts.len() >= w.cols / 256);
        matvec_r32_q6(&store.q6[w.rep_idx], acts, y);
    } else {
        matvec_q(fb_slice(fb, w), w, x, acts, y);
    }
}""",
"""fn matvec_q_rep(store: &RepStore, fb: &[Vec<u8>], w: Weight,
                x: &[f32], acts: &[Q8K], y: &mut [f32],
                pool: &Pool) {
    assert!(x.len() >= w.cols && y.len() >= w.rows);
    if w.rep_kind == 1 {
        assert!(acts.len() >= w.cols / 256);
        let rep = &store.q4[w.rep_idx];
        pool_run(pool, 0, rep as *const RepQ4Nib64 as usize, 0,
                 acts.as_ptr() as usize, y.as_mut_ptr() as usize,
                 rep.rows, rep.cols, 1, 0, rep.rows / 64,
                 repq4nib64_bytes(rep));
    } else if w.rep_kind == 2 {
        assert!(acts.len() >= w.cols / 256);
        let rep = &store.q6[w.rep_idx];
        pool_run(pool, 1, rep as *const RepQ6 as usize, 0,
                 acts.as_ptr() as usize, y.as_mut_ptr() as usize,
                 rep.rows, rep.cols, 1, 0, rep.rows / 32,
                 repq6_bytes(rep));
    } else {
        matvec_q(fb_slice(fb, w), w, x, acts, y, pool);
    }
}""")
sub("""fn matvec_rep(store: &RepStore, fb: &[Vec<u8>], w: Weight,
              x: &[f32], y: &mut [f32], acts: &mut [Q8K],
              stats: &mut QuantStats) {
    quantize_input(x, w.cols, acts, stats);
    matvec_q_rep(store, fb, w, x, acts, y);
}""",
"""fn matvec_rep(store: &RepStore, fb: &[Vec<u8>], w: Weight,
              x: &[f32], y: &mut [f32], acts: &mut [Q8K],
              stats: &mut QuantStats, pool: &Pool) {
    quantize_input(x, w.cols, acts, stats);
    matvec_q_rep(store, fb, w, x, acts, y, pool);
}""")

# --- decode kernel range bounds ---
sub("""fn matvec_r32_q6(rep: &RepQ6, acts: &[Q8K], out: &mut [f32]) {
    let groups = rep.rows / 32;
    let mut rg = 0;
    while rg < groups {""",
"""fn matvec_r32_q6_range(rep: &RepQ6, acts: &[Q8K], out: &mut [f32],
                       rg0: usize, rg1: usize) {
    let mut rg = rg0;
    while rg < rg1 {""")
sub("""fn matvec_nib64_q4(rep: &RepQ4Nib64, acts: &[Q8K], out: &mut [f32]) {
    let groups = rep.rows / 64;
    let mut rg = 0;
    while rg < groups {""",
"""fn matvec_nib64_q4_range(rep: &RepQ4Nib64, acts: &[Q8K],
                         out: &mut [f32], rg0: usize, rg1: usize) {
    let mut rg = rg0;
    while rg < rg1 {""")

# --- prefill dispatchers ---
sub("""fn matmat_q(data: &[u8], w: Weight, at: &ActsT, t_count: usize,
            out: &mut [f32]) {
    assert!(w.cols % 256 == 0 && t_count % 32 == 0);
    assert!(out.len() >= w.rows * t_count);
    assert!(w.type_id == GGML_Q4_K || w.type_id == GGML_Q6_K);
    let out = &mut out[..w.rows * t_count];
    if w.type_id == GGML_Q4_K && w.rows % 4 == 0 {
        matmat_n4_q4(data, w.rows, w.cols, at, t_count, out);
    } else if w.type_id == GGML_Q4_K {
        matmat_tlane_q4(data, w.rows, w.cols, at, t_count, out);
    } else {
        matmat_tlane_q6(data, w.rows, w.cols, at, t_count, out);
    }
}""",
"""fn matmat_q(data: &[u8], w: Weight, at: &ActsT, t_count: usize,
            out: &mut [f32], pool: &Pool) {
    assert!(w.cols % 256 == 0 && t_count % 32 == 0);
    assert!(out.len() >= w.rows * t_count);
    assert!(w.type_id == GGML_Q4_K || w.type_id == GGML_Q6_K);
    let bb = if w.type_id == GGML_Q4_K { 144 } else { 210 };
    let work = w.rows * (w.cols / 256) * bb * t_count;
    if w.type_id == GGML_Q4_K && w.rows % 4 == 0 {
        pool_run(pool, 3, data.as_ptr() as usize, data.len(),
                 at as *const ActsT as usize,
                 out.as_mut_ptr() as usize,
                 w.rows, w.cols, t_count, 0, w.rows / 4, work);
    } else if w.type_id == GGML_Q4_K {
        pool_run(pool, 4, data.as_ptr() as usize, data.len(),
                 at as *const ActsT as usize,
                 out.as_mut_ptr() as usize,
                 w.rows, w.cols, t_count, 0, w.rows, work);
    } else {
        pool_run(pool, 5, data.as_ptr() as usize, data.len(),
                 at as *const ActsT as usize,
                 out.as_mut_ptr() as usize,
                 w.rows, w.cols, t_count, 0, w.rows, work);
    }
}""")
sub("""fn matmat_any(arena: Option<&[u8]>, store: &RepStore,
              fb: &[Vec<u8>], w: Weight, at: &ActsT, t_count: usize,
              out: &mut [f32]) {
    assert!(w.cols % 256 == 0 && t_count % 32 == 0);
    assert!(out.len() >= w.rows * t_count);
    if arena.is_some() {
        matmat_q(arena_slice(arena.unwrap(), w), w, at, t_count, out);
    } else if w.rep_kind == 1 {
        matmat_rep_q4(&store.q4[w.rep_idx], at, t_count,
                      &mut out[..w.rows * t_count]);
    } else if w.rep_kind == 2 {
        matmat_rep_q6(&store.q6[w.rep_idx], at, t_count,
                      &mut out[..w.rows * t_count]);
    } else {
        matmat_q(fb_slice(fb, w), w, at, t_count, out);
    }
}""",
"""fn matmat_any(arena: Option<&[u8]>, store: &RepStore,
              fb: &[Vec<u8>], w: Weight, at: &ActsT, t_count: usize,
              out: &mut [f32], pool: &Pool) {
    assert!(w.cols % 256 == 0 && t_count % 32 == 0);
    assert!(out.len() >= w.rows * t_count);
    if arena.is_some() {
        matmat_q(arena_slice(arena.unwrap(), w), w, at, t_count, out,
                 pool);
    } else if w.rep_kind == 1 {
        let rep = &store.q4[w.rep_idx];
        pool_run(pool, 6, rep as *const RepQ4Nib64 as usize, 0,
                 at as *const ActsT as usize,
                 out.as_mut_ptr() as usize,
                 rep.rows, rep.cols, t_count, 0, rep.rows / 64,
                 repq4nib64_bytes(rep) * t_count);
    } else if w.rep_kind == 2 {
        let rep = &store.q6[w.rep_idx];
        pool_run(pool, 7, rep as *const RepQ6 as usize, 0,
                 at as *const ActsT as usize,
                 out.as_mut_ptr() as usize,
                 rep.rows, rep.cols, t_count, 0, rep.rows / 32,
                 repq6_bytes(rep) * t_count);
    } else {
        matmat_q(fb_slice(fb, w), w, at, t_count, out, pool);
    }
}""")

# --- prefill kernel range bounds (+ own-slice zeroing) ---
sub("""fn matmat_tlane_q4(data: &[u8], rows: usize, cols: usize,
                   at: &ActsT, t_count: usize, out: &mut [f32]) {
    let blocks = cols / 256;
    let mut i = 0;
    while i < out.len() { out[i] = 0.0; i += 1; }
    let mut s_arr = vec![0i32; t_count];
    let mut m_arr = vec![0i32; t_count];
    let mut wu = [0u8; 256];
    let mut r = 0;
    while r < rows {""",
"""fn matmat_tlane_q4_range(data: &[u8], rows: usize, cols: usize,
                         at: &ActsT, t_count: usize,
                         out: &mut [f32], r0: usize, r1: usize) {
    let blocks = cols / 256;
    let mut i = r0 * t_count;
    while i < r1 * t_count { out[i] = 0.0; i += 1; }
    let mut s_arr = vec![0i32; t_count];
    let mut m_arr = vec![0i32; t_count];
    let mut wu = [0u8; 256];
    let mut r = r0;
    while r < r1 {""")
sub("""fn matmat_tlane_q6(data: &[u8], rows: usize, cols: usize,
                   at: &ActsT, t_count: usize, out: &mut [f32]) {
    let blocks = cols / 256;
    let mut i = 0;
    while i < out.len() { out[i] = 0.0; i += 1; }
    let mut t_arr = vec![0i32; t_count];
    let mut wc = [0i16; 256];
    let mut r = 0;
    while r < rows {""",
"""fn matmat_tlane_q6_range(data: &[u8], rows: usize, cols: usize,
                         at: &ActsT, t_count: usize,
                         out: &mut [f32], r0: usize, r1: usize) {
    let blocks = cols / 256;
    let mut i = r0 * t_count;
    while i < r1 * t_count { out[i] = 0.0; i += 1; }
    let mut t_arr = vec![0i32; t_count];
    let mut wc = [0i16; 256];
    let mut r = r0;
    while r < r1 {""")
sub("""fn matmat_n4_q4(data: &[u8], rows: usize, cols: usize,
                at: &ActsT, t_count: usize, out: &mut [f32]) {
    let blocks = cols / 256;
    let mut i = 0;
    while i < out.len() { out[i] = 0.0; i += 1; }
    let mut wu = [[0i16; 256]; 4];
    let mut r = 0;
    while r < rows {""",
"""fn matmat_n4_q4_range(data: &[u8], rows: usize, cols: usize,
                      at: &ActsT, t_count: usize,
                      out: &mut [f32], tile0: usize, tile1: usize) {
    let blocks = cols / 256;
    let mut i = tile0 * 4 * t_count;
    while i < tile1 * 4 * t_count { out[i] = 0.0; i += 1; }
    let mut wu = [[0i16; 256]; 4];
    let mut r = tile0 * 4;
    while r < tile1 * 4 {""")
sub("""fn matmat_rep_q4(rep: &RepQ4Nib64, at: &ActsT, t_count: usize,
                 out: &mut [f32]) {
    let blocks = rep.blocks;
    let groups = rep.rows / 64;
    let mut i = 0;
    while i < out.len() { out[i] = 0.0; i += 1; }
    let mut wu_all = [[0i16; 64]; 256];
    let mut rg = 0;
    while rg < groups {""",
"""fn matmat_rep_q4_range(rep: &RepQ4Nib64, at: &ActsT,
                       t_count: usize, out: &mut [f32],
                       rg0: usize, rg1: usize) {
    let blocks = rep.blocks;
    let mut i = rg0 * 64 * t_count;
    while i < rg1 * 64 * t_count { out[i] = 0.0; i += 1; }
    let mut wu_all = [[0i16; 64]; 256];
    let mut rg = rg0;
    while rg < rg1 {""")
sub("""fn matmat_rep_q6(rep: &RepQ6, at: &ActsT, t_count: usize,
                 out: &mut [f32]) {
    let blocks = rep.blocks;
    let groups = rep.rows / 32;
    let mut i = 0;
    while i < out.len() { out[i] = 0.0; i += 1; }
    let mut t_arr = vec![0i32; t_count];
    let mut wc_all = [[0i16; 32]; 256];
    let mut rg = 0;
    while rg < groups {""",
"""fn matmat_rep_q6_range(rep: &RepQ6, at: &ActsT, t_count: usize,
                       out: &mut [f32], rg0: usize, rg1: usize) {
    let blocks = rep.blocks;
    let mut i = rg0 * 32 * t_count;
    while i < rg1 * 32 * t_count { out[i] = 0.0; i += 1; }
    let mut t_arr = vec![0i32; t_count];
    let mut wc_all = [[0i16; 32]; 256];
    let mut rg = rg0;
    while rg < rg1 {""")

# --- main: flags ---
sub("    let mut debug = false; // top5 + checksum in the timed loop",
    "    let mut debug = false; // top5 + checksum in the timed loop\n"
    "    let mut threads: usize = 1;\n"
    "    let mut spin: usize = 1000;\n"
    "    let mut min_bytes: usize = 1500000;")
sub('''            || arg == "--prefill" || arg == "--attn" || arg == "--chunk"''',
    '''            || arg == "--prefill" || arg == "--attn" || arg == "--chunk"
            || arg == "--threads" || arg == "--spin"
            || arg == "--min-bytes"''')
sub('''            } else if arg == "--chunk" {''',
    '''            } else if arg == "--threads" {
                threads = match parse_usize(&val) {
                    Some(n) if n >= 1 && n <= 8 => n,
                    _ => fail(format!("bad --threads \\"{}\\" (1..=8)",
                                      val)),
                };
            } else if arg == "--spin" {
                spin = match parse_usize(&val) {
                    Some(n) => n,
                    _ => fail(format!("bad --spin \\"{}\\"", val)),
                };
            } else if arg == "--min-bytes" {
                min_bytes = match parse_usize(&val) {
                    Some(n) => n,
                    _ => fail(format!("bad --min-bytes \\"{}\\"", val)),
                };
            } else if arg == "--chunk" {''')

# pool creation after qstats (before prefill+decode)
sub("    let mut qstats = QuantStats { ns: 0, calls: 0, blocks: 0 };",
    "    let mut qstats = QuantStats { ns: 0, calls: 0, blocks: 0 };\n"
    "    let pool = Arc::new(pool_new(threads, min_bytes, spin));\n"
    "    let mut pool_handles = pool_start(&pool);\n"
    "    println!(\"threads={} spin_iters={} min_bytes={}\",\n"
    "             threads, spin, min_bytes);")

# --- call sites ---
sub(", &mut out_c);", ", &mut out_c, &pool);", count=7)
for old, new in [
    ("matvec(arena_slice(arena_opt.unwrap(), wout), wout, &hn,\n"
     "                           &mut logits, &mut acts, &mut qstats);",
     "matvec(arena_slice(arena_opt.unwrap(), wout), wout, &hn,\n"
     "                           &mut logits, &mut acts, &mut qstats,\n"
     "                           &pool);"),
    ("matvec_rep(&store, &fb, wout, &hn, &mut logits,\n"
     "                               &mut acts, &mut qstats);",
     "matvec_rep(&store, &fb, wout, &hn, &mut logits,\n"
     "                               &mut acts, &mut qstats, &pool);"),
    ("matvec_q_rep(&store, &fb, lw.wq, &hn, &acts, &mut q);",
     "matvec_q_rep(&store, &fb, lw.wq, &hn, &acts, &mut q, &pool);"),
    ("matvec_q_rep(&store, &fb, lw.wk, &hn, &acts, &mut k);",
     "matvec_q_rep(&store, &fb, lw.wk, &hn, &acts, &mut k, &pool);"),
    ("matvec_q_rep(&store, &fb, lw.wv, &hn, &acts, &mut v);",
     "matvec_q_rep(&store, &fb, lw.wv, &hn, &acts, &mut v, &pool);"),
    ("matvec_rep(&store, &fb, lw.wo, &attn, &mut proj, &mut acts, &mut qstats);",
     "matvec_rep(&store, &fb, lw.wo, &attn, &mut proj, &mut acts, &mut qstats, &pool);"),
    ("matvec_q_rep(&store, &fb, lw.wgate, &hn, &acts, &mut gate);",
     "matvec_q_rep(&store, &fb, lw.wgate, &hn, &acts, &mut gate, &pool);"),
    ("matvec_q_rep(&store, &fb, lw.wup, &hn, &acts, &mut up);",
     "matvec_q_rep(&store, &fb, lw.wup, &hn, &acts, &mut up, &pool);"),
    ("matvec_rep(&store, &fb, lw.wdown, &act, &mut proj, &mut acts, &mut qstats);",
     "matvec_rep(&store, &fb, lw.wdown, &act, &mut proj, &mut acts, &mut qstats, &pool);"),
    ("matvec_q_rep(&store, &fb, wout, &hn, &acts, &mut logits);",
     "matvec_q_rep(&store, &fb, wout, &hn, &acts, &mut logits, &pool);"),
]:
    sub(old, new)

# --- stats + shutdown before done ---
sub('    println!("done gen={}", generated.len());',
    '    pool_stats_line(&pool, "decode", false);\n'
    '    pool_stats_line(&pool, "prefill", true);\n'
    '    pool_shutdown(&pool, &mut pool_handles);\n'
    '    println!("done gen={}", generated.len());')

(HERE / "engine.rt").write_text(src)
print(f"wrote engine.rt {len(src.splitlines())} lines")
