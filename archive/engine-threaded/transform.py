#!/usr/bin/env python3
"""Derive engine-threaded/engine.rt from ../engine-intdot/engine.rt.

Adds a persistent worker pool (spin on atomic generation counter, then
park; main unparks on dispatch) partitioning matvec rows. Anchor-asserted:
every replacement must match exactly the expected count.
"""
import pathlib

HERE = pathlib.Path(__file__).parent
src = (HERE.parent / "engine-intdot" / "engine.rt").read_text()

def sub(old, new, count=1):
    global src
    assert src.count(old) == count, f"anchor count {src.count(old)} != {count}: {old[:80]!r}"
    src = src.replace(old, new)

# --- header / imports ---
sub("// Engine-intdot: engine-real with integer SIMD matvec, unproved build.",
    "// Engine-threaded: engine-intdot + persistent worker pool matvec,\n"
    "// unproved build. Rows partitioned statically across threads; per-row\n"
    "// math unchanged, so logits/gen ids are bit-identical to 1-thread.")
sub("use std::time::Instant;",
    "use std::time::Instant;\n"
    "use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};\n"
    "use std::sync::{Arc, Mutex};")
sub("// Usage: engine_real <file.gguf> [prompt_csv] [gen_count]",
    "// Usage: engine_threaded <file.gguf> [prompt_csv] [gen_count]\n"
    "//        [threads=1] [min_parallel_bytes=1048576] [spin_iters=1000]")

POOL = r'''
// ---------- persistent worker pool (spin on generation, then park) ----------
// Main writes the job descriptor (raw pointers as usize in atomics), bumps
// `gen` (Release), unparks workers, computes chunk 0 itself, then spins /
// yields until `done` == workers. Workers spin `spin` iterations on `gen`
// (covers back-to-back matvecs: Q->K->V, gate->up), then park() so long
// non-matvec gaps (attention, argmax, printing) burn no CPU quota; the
// unpark token makes the check-then-park race safe. Static equal row
// chunks: every row costs the same, per-row accumulation order is
// unchanged, so results are bit-identical at any thread count. Pointers
// stay valid because main waits for all workers before returning, and
// chunks write disjoint y rows. Only matvecs with weight bytes >=
// min_bytes are parallelized (default 1 MiB: excludes 1024x1024 wk/wv at
// ~0.59 MB, includes wq/wo ~1.18 MB, gate/up/down ~1.77 MB, logits
// ~128 MB at Qwen3-0.6B shapes).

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
    // job descriptor, written by main before each gen bump
    arena_ptr: AtomicUsize,
    arena_len: AtomicUsize,
    acts_ptr: AtomicUsize,
    y_ptr: AtomicUsize,
    off: AtomicUsize,
    rows: AtomicUsize,
    cols: AtomicUsize,
    type_id: AtomicUsize,
    chunk: AtomicUsize,
    threads: Mutex<Vec<std::thread::Thread>>,
    main_thread: Mutex<Vec<std::thread::Thread>>, // 0/1 entries
    // stats, main-written atomics
    par_calls: AtomicU64,
    par_bytes: AtomicU64,
    par_wall_ns: AtomicU64,
    dispatch_ns: AtomicU64,
    wait_ns: AtomicU64,
    ser_calls: AtomicU64,
    ser_bytes: AtomicU64,
    ser_wall_ns: AtomicU64,
}

fn pool_new(n: usize, min_bytes: usize, spin: usize) -> Pool {
    Pool {
        n, min_bytes, spin,
        generation: AtomicU64::new(0), _pad1: [0; 7],
        done: AtomicU64::new(0), _pad2: [0; 7],
        shutdown: AtomicU64::new(0), parked: AtomicU64::new(0),
        main_parked: AtomicU64::new(0),
        arena_ptr: AtomicUsize::new(0), arena_len: AtomicUsize::new(0),
        acts_ptr: AtomicUsize::new(0), y_ptr: AtomicUsize::new(0),
        off: AtomicUsize::new(0), rows: AtomicUsize::new(0),
        cols: AtomicUsize::new(0), type_id: AtomicUsize::new(0),
        chunk: AtomicUsize::new(0),
        threads: Mutex::new(Vec::new()),
        main_thread: Mutex::new(Vec::new()),
        par_calls: AtomicU64::new(0), par_bytes: AtomicU64::new(0),
        par_wall_ns: AtomicU64::new(0), dispatch_ns: AtomicU64::new(0),
        wait_ns: AtomicU64::new(0),
        ser_calls: AtomicU64::new(0), ser_bytes: AtomicU64::new(0),
        ser_wall_ns: AtomicU64::new(0),
    }
}

/// Rows [row0, row1) of the int-SIMD matvec; y is the full output slice.
fn matvec_rows(data: &[u8], type_id: u32, cols: usize, acts: &[Q8K],
               y: &mut [f32], row0: usize, row1: usize) {
    let mut r = row0;
    while r < row1 {
        y[r] = if type_id == GGML_Q4_K {
            q4k_row_int_simd(data, r, cols, acts)
        } else {
            q6k_row_int_simd(data, r, cols, acts)
        };
        r += 1;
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
                // parked++ BEFORE rechecking generation: if main bumps
                // generation after the recheck it must see parked > 0 and
                // unpark; if it bumped before, the recheck sees it and we
                // never park. Lets main skip the unpark futex entirely
                // for back-to-back dispatches while workers still spin.
                // SeqCst on both sides of this Dekker pair (here and in
                // dispatch): Release/Acquire alone allows the store-load
                // reordering that misses the unpark and deadlocks (seen
                // live: worker parked, main yield-spinning in wait).
                pool.parked.fetch_add(1, Ordering::SeqCst);
                if pool.generation.load(Ordering::SeqCst) == seen {
                    std::thread::park();
                }
                pool.parked.fetch_add(18446744073709551615, Ordering::SeqCst);
                spins = 0;
            }
        }
        seen = pool.generation.load(Ordering::Acquire);
        if pool.shutdown.load(Ordering::Acquire) != 0 {
            return;
        }
        let rows = pool.rows.load(Ordering::Acquire);
        let cols = pool.cols.load(Ordering::Acquire);
        let chunk = pool.chunk.load(Ordering::Acquire);
        let row0 = idx * chunk;
        let row1 = if row0 + chunk < rows { row0 + chunk } else { rows };
        if row0 < row1 {
            // SAFETY (unproved): main waits for done==workers before the
            // arena/acts/y buffers are reused or freed; chunks are disjoint.
            let arena = unsafe {
                core::slice::from_raw_parts(
                    pool.arena_ptr.load(Ordering::Acquire) as *const u8,
                    pool.arena_len.load(Ordering::Acquire))
            };
            let acts = unsafe {
                core::slice::from_raw_parts(
                    pool.acts_ptr.load(Ordering::Acquire) as *const Q8K,
                    cols / 256)
            };
            let y = unsafe {
                core::slice::from_raw_parts_mut(
                    pool.y_ptr.load(Ordering::Acquire) as *mut f32, rows)
            };
            let data = &arena[pool.off.load(Ordering::Acquire)..];
            matvec_rows(data, pool.type_id.load(Ordering::Acquire) as u32,
                        cols, acts, y, row0, row1);
        }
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

/// Spawn n-1 workers; returns join handles. Waits until every worker has
/// registered its Thread handle so no dispatch unpark can be missed.
fn pool_start(pool: &Arc<Pool>) -> Vec<std::thread::JoinHandle<()>> {
    if pool.n > 1 {
        pool.main_thread.lock().unwrap().push(std::thread::current());
    }
    let mut handles: Vec<std::thread::JoinHandle<()>> = Vec::new();
    let mut idx = 1;
    while idx < pool.n {
        let worker_pool = pool.clone();
        handles.push(std::thread::spawn(move || pool_worker(worker_pool, idx)));
        idx += 1;
    }
    while pool.threads.lock().unwrap().len() < pool.n - 1 {
        std::thread::yield_now();
    }
    handles
}

fn pool_shutdown(pool: &Pool, handles: &mut Vec<std::thread::JoinHandle<()>>) {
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

'''

# --- matvec_q / matvec with pool dispatch ---
OLD_MATVEC = '''/// y = W . x with x already Q8_K-quantized in acts (shared inputs:
/// Q/K/V and gate/up quantize once). Falls back to scalar dequant
/// (using x) when cols % 256 != 0 (synthetic shapes only).
fn matvec_q(arena: &[u8], w: Weight, x: &[f32], acts: &[Q8K],
            y: &mut [f32]) {
    assert!(x.len() >= w.cols && y.len() >= w.rows);
    assert!(w.type_id == GGML_Q4_K || w.type_id == GGML_Q6_K);
    if w.cols % 256 != 0 {
        matvec_scalar(arena, w, x, y);
        return;
    }
    assert!(acts.len() >= w.cols / 256);
    let data = &arena[w.off..];
    let mut r = 0;
    while r < w.rows {
        y[r] = if w.type_id == GGML_Q4_K {
            q4k_row_int_simd(data, r, w.cols, acts)
        } else {
            q6k_row_int_simd(data, r, w.cols, acts)
        };
        r += 1;
    }
}

/// Quantize x once, then integer-SIMD matvec (single-consumer inputs:
/// attn_output, ffn_down, tied logits).
fn matvec(arena: &[u8], w: Weight, x: &[f32], y: &mut [f32],
          acts: &mut [Q8K], stats: &mut QuantStats) {
    quantize_input(x, w.cols, acts, stats);
    matvec_q(arena, w, x, acts, y);
}'''

NEW_MATVEC = POOL + '''/// y = W . x with x already Q8_K-quantized in acts (shared inputs:
/// Q/K/V and gate/up quantize once). Falls back to scalar dequant
/// (using x) when cols % 256 != 0 (synthetic shapes only). Parallel
/// row partition via pool when threads > 1 and weight bytes >=
/// pool.min_bytes; serial otherwise (identical per-row math either way).
fn matvec_q(arena: &[u8], w: Weight, x: &[f32], acts: &[Q8K],
            y: &mut [f32], pool: &Pool) {
    assert!(x.len() >= w.cols && y.len() >= w.rows);
    assert!(w.type_id == GGML_Q4_K || w.type_id == GGML_Q6_K);
    if w.cols % 256 != 0 {
        matvec_scalar(arena, w, x, y);
        return;
    }
    assert!(acts.len() >= w.cols / 256);
    let block_bytes = if w.type_id == GGML_Q4_K { 144 } else { 210 };
    let bytes = w.rows * (w.cols / 256) * block_bytes;
    if pool.n <= 1 || bytes < pool.min_bytes {
        let t0 = Instant::now();
        matvec_rows(&arena[w.off..], w.type_id, w.cols, acts, y, 0, w.rows);
        pool.ser_calls.fetch_add(1, Ordering::Relaxed);
        pool.ser_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
        pool.ser_wall_ns.fetch_add(t0.elapsed().as_nanos() as u64,
                                   Ordering::Relaxed);
        return;
    }
    let t0 = Instant::now();
    let chunk = (w.rows + pool.n - 1) / pool.n;
    pool.arena_ptr.store(arena.as_ptr() as usize, Ordering::Relaxed);
    pool.arena_len.store(arena.len(), Ordering::Relaxed);
    pool.acts_ptr.store(acts.as_ptr() as usize, Ordering::Relaxed);
    pool.y_ptr.store(y.as_mut_ptr() as usize, Ordering::Relaxed);
    pool.off.store(w.off, Ordering::Relaxed);
    pool.rows.store(w.rows, Ordering::Relaxed);
    pool.cols.store(w.cols, Ordering::Relaxed);
    pool.type_id.store(w.type_id as usize, Ordering::Relaxed);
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
    pool.dispatch_ns.fetch_add(t0.elapsed().as_nanos() as u64,
                               Ordering::Relaxed);
    let row1 = if chunk < w.rows { chunk } else { w.rows };
    matvec_rows(&arena[w.off..], w.type_id, w.cols, acts, y, 0, row1);
    let t_wait = Instant::now();
    let want = (pool.n - 1) as u64;
    let mut spins: usize = 0;
    while pool.done.load(Ordering::Acquire) < want {
        if spins < pool.spin {
            core::hint::spin_loop();
            spins += 1;
        } else {
            // Park instead of yield-spinning (yield loop burned >150 s
            // sys time in one deadlocked/starved run and steals quota
            // from workers). Last worker unparks main; SeqCst Dekker
            // pair with worker's done++/main_parked load.
            pool.main_parked.store(1, Ordering::SeqCst);
            if pool.done.load(Ordering::SeqCst) < want {
                std::thread::park();
            }
            pool.main_parked.store(0, Ordering::SeqCst);
            spins = 0;
        }
    }
    pool.wait_ns.fetch_add(t_wait.elapsed().as_nanos() as u64,
                           Ordering::Relaxed);
    pool.par_calls.fetch_add(1, Ordering::Relaxed);
    pool.par_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
    pool.par_wall_ns.fetch_add(t0.elapsed().as_nanos() as u64,
                               Ordering::Relaxed);
}

/// Quantize x once, then integer-SIMD matvec (single-consumer inputs:
/// attn_output, ffn_down, tied logits).
fn matvec(arena: &[u8], w: Weight, x: &[f32], y: &mut [f32],
          acts: &mut [Q8K], stats: &mut QuantStats, pool: &Pool) {
    quantize_input(x, w.cols, acts, stats);
    matvec_q(arena, w, x, acts, y, pool);
}'''
sub(OLD_MATVEC, NEW_MATVEC)

# --- main: extra args ---
sub('''    if prompt.is_empty() {
        fail("empty prompt".to_string());
    }''',
'''    if prompt.is_empty() {
        fail("empty prompt".to_string());
    }
    let threads = match std::env::args().nth(4) {
        Some(text) => match parse_usize(&text) {
            Some(n) if n >= 1 && n <= 8 => n,
            _ => fail(format!("bad threads \\"{}\\" (1..=8)", text)),
        },
        None => 1,
    };
    let min_bytes = match std::env::args().nth(5) {
        Some(text) => match parse_usize(&text) {
            Some(n) => n,
            _ => fail(format!("bad min_bytes \\"{}\\"", text)),
        },
        None => 1048576,
    };
    let spin = match std::env::args().nth(6) {
        Some(text) => match parse_usize(&text) {
            Some(n) => n,
            _ => fail(format!("bad spin \\"{}\\"", text)),
        },
        None => 1000,
    };''')

# --- pool creation after qstats (arena already loaded) ---
sub("    let mut qstats = QuantStats { ns: 0, calls: 0, blocks: 0 };",
    "    let mut qstats = QuantStats { ns: 0, calls: 0, blocks: 0 };\n"
    "    let pool = Arc::new(pool_new(threads, min_bytes, spin));\n"
    "    let mut pool_handles = pool_start(&pool);\n"
    "    println!(\"threads={} min_parallel_bytes={} spin_iters={}\",\n"
    "             threads, min_bytes, spin);")

# --- call sites ---
for old, new in [
    ("matvec_q(arena, lw.wq, &hn, &acts, &mut q);",
     "matvec_q(arena, lw.wq, &hn, &acts, &mut q, &pool);"),
    ("matvec_q(arena, lw.wk, &hn, &acts, &mut k);",
     "matvec_q(arena, lw.wk, &hn, &acts, &mut k, &pool);"),
    ("matvec_q(arena, lw.wv, &hn, &acts, &mut v);",
     "matvec_q(arena, lw.wv, &hn, &acts, &mut v, &pool);"),
    ("matvec(arena, lw.wo, &attn, &mut proj, &mut acts, &mut qstats);",
     "matvec(arena, lw.wo, &attn, &mut proj, &mut acts, &mut qstats, &pool);"),
    ("matvec_q(arena, lw.wgate, &hn, &acts, &mut gate);",
     "matvec_q(arena, lw.wgate, &hn, &acts, &mut gate, &pool);"),
    ("matvec_q(arena, lw.wup, &hn, &acts, &mut up);",
     "matvec_q(arena, lw.wup, &hn, &acts, &mut up, &pool);"),
    ("matvec(arena, lw.wdown, &act, &mut proj, &mut acts, &mut qstats);",
     "matvec(arena, lw.wdown, &act, &mut proj, &mut acts, &mut qstats, &pool);"),
    ("matvec(arena, wout, &hn, &mut logits, &mut acts, &mut qstats);",
     "matvec(arena, wout, &hn, &mut logits, &mut acts, &mut qstats, &pool);"),
]:
    sub(old, new)

# --- stats + shutdown before done ---
sub('    println!("done gen={}", generated.len());',
    '''    let par_calls = pool.par_calls.load(Ordering::Acquire);
    let par_bytes = pool.par_bytes.load(Ordering::Acquire);
    let par_wall = pool.par_wall_ns.load(Ordering::Acquire);
    let ser_calls = pool.ser_calls.load(Ordering::Acquire);
    let ser_bytes = pool.ser_bytes.load(Ordering::Acquire);
    let ser_wall = pool.ser_wall_ns.load(Ordering::Acquire);
    println!("pool threads={} par_calls={} par_MB={:.1} par_wall_ms={:.1} \\
              par_GBs={:.2} dispatch_us_per_call={:.2} wait_us_per_call={:.2} \\
              ser_calls={} ser_MB={:.1} ser_wall_ms={:.1} ser_GBs={:.2}",
             threads, par_calls, par_bytes as f64 / 1.0e6,
             par_wall as f64 / 1.0e6,
             if par_wall > 0 { par_bytes as f64 / par_wall as f64 } else { 0.0 },
             if par_calls > 0 {
                 pool.dispatch_ns.load(Ordering::Acquire) as f64
                     / par_calls as f64 / 1000.0
             } else { 0.0 },
             if par_calls > 0 {
                 pool.wait_ns.load(Ordering::Acquire) as f64
                     / par_calls as f64 / 1000.0
             } else { 0.0 },
             ser_calls, ser_bytes as f64 / 1.0e6, ser_wall as f64 / 1.0e6,
             if ser_wall > 0 { ser_bytes as f64 / ser_wall as f64 } else { 0.0 });
    pool_shutdown(&pool, &mut pool_handles);
    println!("done gen={}", generated.len());''')

(HERE / "engine.rt").write_text(src)
print(f"wrote engine.rt {len(src.splitlines())} lines")
