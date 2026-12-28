#!/usr/bin/env python3
"""s491 false-sharing delta audit: engine-v19-kvauto-threaded pool
vs s140 docs/FALSE-SHARING-AUDIT.md. Static, stdlib only.
Exit 0 iff all checks pass."""
import pathlib, re, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
cand = (ROOT / "archive/engine-v19-kvauto-threaded/engine.rt").read_text()
ship = (ROOT / "engine-v19-kvauto/engine.rt").read_text()
gate = (ROOT / "tools/check_threadpool_audit.py").read_text()
fails = []
def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")
    if not cond: fails.append(name)

# H1: Pool layout, source-order offsets (all 8B fields/pads)
m = re.search(r"struct Pool \{(.*?)\n\}", cand, re.S)
body = m.group(1)
check("H1 pool found", bool(m))
check("H1 no repr/align on Pool",
      "#[repr" not in cand[cand.index("struct Pool")-200:cand.index("struct Pool")]
      and "CachePadded" not in cand)
fields = [("n",8),("min_bytes",8),("spin",8),("generation",8),("_pad1",56),
          ("done",8),("_pad2",56),("shutdown",8),("parked",8),
          ("main_parked",8),("kind",8),("w_ptr",8),("w_len",8),
          ("acts_ptr",8),("out_ptr",8),("rows",8),("cols",8),
          ("t_count",8),("type_id",8),("units",8),("chunk",8),
          ("argmax_slots",64)]
off, pos = {}, 0
for name, size in fields:
    check(f"H1 field {name} in order", body.index(name) >= 0)
    off[name] = pos; pos += size
order = [body.index(n + ":") for n, _ in fields]
check("H1 source order as table", order == sorted(order))
print("offsets:", off, "argmax end", pos)
check("H1 done-generation=64", off["done"] - off["generation"] == 64)
check("H1 generation line != done line (any base)",
      all((b+off["generation"])//64 != (b+off["done"])//64 for b in range(0,64,8)))

# H2: argmax slots
check("H2 slots decl", "argmax_slots: [AtomicU64; 8]" in cand)
check("H2 slot store per idx",
      "pool.argmax_slots[idx].store(" in cand)
check("H2 slots absent in shipped + s140 pool",
      "argmax_slots" not in ship)
a0, a1 = off["argmax_slots"], off["argmax_slots"] + 64
print(f"H2 slots bytes {a0}..{a1}; chunk {off['chunk']}..{off['chunk']+8}")
for base in (0, 16):
    lines = sorted({(base+a0+i*8)//64 for i in range(8)})
    print(f"  base%64={base}: slot lines {lines}, chunk line {(base+off['chunk'])//64}")
check("H2 base0 slots span 2 lines, 0-6 share chunk line",
      (a0)//64 == off["chunk"]//64 and (a0+56)//64 == a0//64+1)
check("H2 kind9 once/token call site",
      cand.count("pool_run_argmax(pool, rep") == 1)
check("H2 kind9 units=rows/32", "rep.rows / 32" in cand)

# H3: unit byte sizes per kind (out element f32=4B)
units = {"k0 nib64 64rows": 64*4, "k1 r32 32rows": 32*4,
         "k3 n4 t=32": 4*32*4, "k4 tlane t=32": 32*4,
         "k5 n8 t=32": 8*32*4, "k6 tlane t=32": 32*4,
         "k7 rep64 t=32": 64*32*4, "k8 rep32 t=32": 32*32*4}
for k, v in units.items():
    check(f"H3 {k}={v}B %64==0", v % 64 == 0)
check("H3 t_count%32 asserted", "t_count % 32 == 0" in cand)
check("H3 kind2 units=rows (unit 4B)", "w.type_id as usize, w.rows," in cand)
check("H3 no chunk%16 guard", "chunk % 16" not in cand and "% 16 == 0" not in cand.split("fn pool_run(")[1].split("fn pool_run_argmax")[0])
for rows in (1024, 2048, 3072, 151936):
    for n in (2, 4):
        chunk = -(-rows // n)
        check(f"H3 qwen rows={rows} t{n} chunk={chunk} %16==0", chunk % 16 == 0)
# counterexample arbitrary shape
rows, n = 1000, 4; chunk = -(-rows // n)
print(f"H3 counterexample rows=1000 t4 chunk={chunk} boundary byte={chunk*4} %64={chunk*4%64}")
check("H3 counterexample splits line", (chunk*4) % 64 != 0)
for needle in ("let mut logits = vec![0.0f32; vocab];",
               "let mut out_c = vec![0.0f32; max_rows * chunk_t];",
               "let mut q = vec![0.0f32; nq * d];",
               "let mut gate = vec![0.0f32; ffn];"):
    check(f"H3 plain vec alloc: {needle[:40]}", needle in cand)
check("H3 no align64 alloc helper",
      "align(64)" not in cand and "Layout::from_size_align" not in cand)

# H4: tlane stack scratch, load fill, KV serial
check("H4 tlane s/m stack", "let mut s_arr = [0i32; 128];" in cand
      and "let mut m_arr = [0i32; 128];" in cand)
check("H4 tlane t stack", "let mut t_arr = [0i32; 128];" in cand)
check("H4 no tlane vec scratch", "vec![0i32; t_count]" not in cand)
check("H4 load scope+group_range", "thread::scope" in cand and "fn group_range" in cand)
# KV writes only in serial qk_norm_rope_kv paths: no pool kind touches kcache
pool = cand[cand.index("fn pool_exec"):cand.index("fn pool_stats_line")]
check("H4 pool never touches KV", "kcache" not in pool and "vcache" not in pool)

# H5: gate coverage
check("H5 gate pins threaded2", "engine-threaded2" in gate)
check("H5 gate pins strict", "engine-v19-full-combine-strict" in gate)
check("H5 gate does NOT pin candidate", "kvauto-threaded" not in gate)
check("H5 gate does NOT pin argmax_slots", "argmax_slots" not in gate)

# H6: atomic write inventory in pool fns
writes = sorted(set(re.findall(r"pool\.(\w+)(?:\[idx\])?\.(?:store|fetch_add)", pool)))
print("H6 pool atomic write targets:", writes)
worker = cand[cand.index("fn pool_worker"):cand.index("fn pool_start")]
ww = sorted(set(re.findall(r"pool\.(\w+)(?:\[idx\])?\.(?:store|fetch_add)", worker)))
print("H6 worker-fn write targets (excl pool_exec):", ww)
check("H6 worker writes = done/parked only", ww == ["done", "parked"])
check("H6 exec slot write is argmax only",
      re.findall(r"pool\.(\w+)\[idx\]\.store", pool) == ["argmax_slots"])
stats = [w for w in writes if w[0] in "dp" and "_" in w]
print("H6 stats targets (main, post-barrier):", stats)
check("H6 stats after wait in pool_run",
      cand.index("pool.done.load(Ordering::Acquire) < want")
      < cand.index("pool.p_par_calls.fetch_add"))

print("ALL PASS" if not fails else f"FAILURES: {fails}")
sys.exit(1 if fails else 0)
