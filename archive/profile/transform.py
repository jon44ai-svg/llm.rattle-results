#!/usr/bin/env python3
"""Derive engine-repack/engine.rt from ../engine-prefill/engine.rt.

- Repack layouts/converters/kernels extracted verbatim from
  ../perf-repack/body.rt (only q4k_scale_min -> scale_min, engine
  name): Q4_K r64-nib (RepQ4Nib64/convert_q4_nib64/q4_sm_nib64/
  matvec_nib64_q4), Q6_K r32-i8 (RepQ6/convert_q6(r=32)/q6_t_r32/
  matvec_r32_q6). Both bit-identical to the int-simd matvec
  (perf-repack CHECK PASS).
- Weight gains rep_kind/rep_idx into a RepStore built at load:
  every decode matvec weight (per-layer wq/wk/wv/wo/wgate/wup/
  wdown + wout; tied token_embd is wout) is repacked when its
  shape qualifies (Q4_K rows%64==0, Q6_K rows%32==0, cols%256==0),
  else rep_kind=0 falls back to the original int-simd matvec.
- Decode loop only: matvec_q/matvec -> matvec_q_rep/matvec_rep
  (repacked dispatch). Prefill is unchanged: chunked tlane
  matmat on the original arena, prefill logits matvec original.
  Original arena is kept (prefill tlane + embed_row read it).
Anchor-asserted; run via build.sh.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "..", "archive/engine-prefill", "engine.rt")).read()
body = open(os.path.join(HERE, "..", "perf-repack", "body.rt")).read()


def sub(s, old, new, n=1):
    assert s.count(old) == n, f"anchor count {s.count(old)} != {n}: {old[:80]!r}"
    return s.replace(old, new)


# ---- header comment ----
src = sub(src,
"""// Engine-prefill: engine-intdot + chunked batched prefill, unproved.""",
"""// Engine-repack: engine-prefill + repacked decode matvec, unproved.
// At load every decode weight is repacked (Q4_K -> r64-nib,
// Q6_K -> r32-i8, perf-repack layouts, bit-identical matvec);
// decode loop dispatches to the repacked kernels, shapes that do
// not qualify fall back to int-simd. Prefill unchanged (tlane on
// the original arena, kept alongside the repack).
// Engine-prefill: engine-intdot + chunked batched prefill, unproved.""")

# ---- Weight: repack handle ----
src = sub(src,
"""struct Weight {
    off: usize, // byte offset into the arena (data section)
    rows: usize,
    cols: usize,
    type_id: u32, // GGML_F32 norms, GGML_Q4_K / GGML_Q6_K matvec
}""",
"""struct Weight {
    off: usize, // byte offset into the arena (data section)
    rows: usize,
    cols: usize,
    type_id: u32, // GGML_F32 norms, GGML_Q4_K / GGML_Q6_K matvec
    rep_kind: u32, // 0 = none (int-simd), 1 = Q4 r64-nib, 2 = Q6 r32-i8
    rep_idx: usize, // index into RepStore.q4 / RepStore.q6
}""")
src = sub(src,
"""    Weight {
        off: t.offset as usize,
        rows: if t.n_dims == 2 { t.dims[1] as usize } else { 1 },
        cols: t.dims[0] as usize,
        type_id: t.type_id,
    }""",
"""    Weight {
        off: t.offset as usize,
        rows: if t.n_dims == 2 { t.dims[1] as usize } else { 1 },
        cols: t.dims[0] as usize,
        type_id: t.type_id,
        rep_kind: 0,
        rep_idx: 0,
    }""")

# ---- repack kernels extracted verbatim from perf-repack ----
def extract(start_marker, end_marker):
    start = body.index(start_marker)
    end = body.index(end_marker)
    assert start < end, (start_marker, end_marker)
    return body[start:end]

q6_struct = extract("struct RepQ6 {", "// ---- Q4_K block S/M")
q6_kernel = extract("/// T[lane32] for one block of a 32-row group.",
                    "fn matvec_baseline_q6")
q4_nib64 = extract("struct RepQ4Nib64 {", "fn q6_t_r64")
kernels = (q6_struct + q6_kernel + q4_nib64).replace(
    "q4k_scale_min", "scale_min")
assert "q4k_scale_min" not in kernels
for name in ["RepQ6", "convert_q6", "repq6_bytes", "q6_t_r32",
             "matvec_r32_q6", "RepQ4Nib64", "convert_q4_nib64",
             "repq4nib64_bytes", "q4_sm_nib64", "matvec_nib64_q4"]:
    assert name in kernels, name
    assert name not in src, f"name collision: {name}"

glue = r'''
// ---------- repacked decode matvec (perf-repack r64-nib/r32-i8) ----------
// Layouts/converters/kernels below extracted verbatim from
// ../perf-repack/body.rt by transform.py (only q4k_scale_min ->
// scale_min): SIMD lanes are rows (Q4_K 64-row groups, nibble-
// paired even/odd 32-lane accumulators, 152 B/block; Q6_K 32-row
// groups, centered i8, 276 B/block), activation scalar broadcast,
// no horizontal reduction, same per-block f32 epilogue order as
// int-simd, so bit-identical output. Original arena is kept for
// prefill tlane + embed_row; repack is decode-only extra memory.

/// All repacked decode weights, built once at load.
struct RepStore {
    q4: Vec<RepQ4Nib64>, // rep_kind == 1
    q6: Vec<RepQ6>,      // rep_kind == 2 (r = 32)
}

struct RepStats {
    q4_tensors: usize,
    q6_tensors: usize,
    fallback: usize,
    orig_bytes: usize, // orig quant bytes of repacked tensors
    rep_bytes: usize,  // repacked bytes
}

/// Repack one decode weight in place (sets rep_kind/rep_idx).
/// Non-qualifying shapes keep rep_kind=0 (int-simd fallback).
fn repack_one(arena: &[u8], w: &mut Weight, store: &mut RepStore,
              st: &mut RepStats) {
    let blocks = w.cols / 256;
    if w.type_id == GGML_Q4_K && w.cols % 256 == 0 && w.rows % 64 == 0 {
        let rep = convert_q4_nib64(&arena[w.off..], w.rows, w.cols);
        st.rep_bytes += repq4nib64_bytes(&rep);
        st.orig_bytes += w.rows * blocks * 144;
        st.q4_tensors += 1;
        w.rep_kind = 1;
        w.rep_idx = store.q4.len();
        store.q4.push(rep);
    } else if w.type_id == GGML_Q6_K && w.cols % 256 == 0
        && w.rows % 32 == 0 {
        let rep = convert_q6(&arena[w.off..], w.rows, w.cols, 32);
        st.rep_bytes += repq6_bytes(&rep);
        st.orig_bytes += w.rows * blocks * 210;
        st.q6_tensors += 1;
        w.rep_kind = 2;
        w.rep_idx = store.q6.len();
        store.q6.push(rep);
    } else {
        st.fallback += 1;
    }
}

/// Decode y = W . x, x already Q8_K-quantized in acts: repacked
/// kernel when available, else the original int-simd matvec_q.
fn matvec_q_rep(arena: &[u8], store: &RepStore, w: Weight, x: &[f32],
                acts: &[Q8K], y: &mut [f32]) {
    assert!(x.len() >= w.cols && y.len() >= w.rows);
    if w.rep_kind == 1 {
        assert!(acts.len() >= w.cols / 256);
        matvec_nib64_q4(&store.q4[w.rep_idx], acts, y);
    } else if w.rep_kind == 2 {
        assert!(acts.len() >= w.cols / 256);
        matvec_r32_q6(&store.q6[w.rep_idx], acts, y);
    } else {
        matvec_q(arena, w, x, acts, y);
    }
}

/// Quantize x once, then repacked decode matvec.
fn matvec_rep(arena: &[u8], store: &RepStore, w: Weight, x: &[f32],
              y: &mut [f32], acts: &mut [Q8K], stats: &mut QuantStats) {
    quantize_input(x, w.cols, acts, stats);
    matvec_q_rep(arena, store, w, x, acts, y);
}

'''
anchor = "// ---------- batched prefill matmat (perf-prefill tlane) ----------"
src = sub(src, anchor, glue + kernels + anchor)

# ---- main: load timer, mutable wout, repack at load ----
src = sub(src,
"""    // Load: prefix-read header (grow x2), then one pread of the data""",
"""    let t_load = Instant::now();
    // Load: prefix-read header (grow x2), then one pread of the data""")
src = sub(src, "    let wout = if cfg.tied {", "    let mut wout = if cfg.tied {")

repack = r'''
    // ---- Repack decode weights at load (Q4_K r64-nib / Q6_K r32-i8) ----
    // Every per-layer matvec weight + wout (tied token_embd). The
    // original arena stays for prefill tlane + embed_row, so peak
    // weight memory = arena + repacked (printed below).
    let t_repack = Instant::now();
    let mut store = RepStore { q4: Vec::new(), q6: Vec::new() };
    let mut rst = RepStats {
        q4_tensors: 0, q6_tensors: 0, fallback: 0,
        orig_bytes: 0, rep_bytes: 0,
    };
    repack_one(arena, &mut wout, &mut store, &mut rst);
    li = 0;
    while li < cfg.layers {
        let lw = &mut layers[li];
        repack_one(arena, &mut lw.wq, &mut store, &mut rst);
        repack_one(arena, &mut lw.wk, &mut store, &mut rst);
        repack_one(arena, &mut lw.wv, &mut store, &mut rst);
        repack_one(arena, &mut lw.wo, &mut store, &mut rst);
        repack_one(arena, &mut lw.wgate, &mut store, &mut rst);
        repack_one(arena, &mut lw.wup, &mut store, &mut rst);
        repack_one(arena, &mut lw.wdown, &mut store, &mut rst);
        li += 1;
    }
    let repack_s = t_repack.elapsed().as_nanos() as f64 / 1.0e9;
    println!("repack q4_tensors={} q6_tensors={} fallback={} \
              orig_bytes={} repacked_bytes={} arena_bytes={} \
              weights_total_bytes={} repack_s={:.3} load_plus_repack_s={:.3}",
             rst.q4_tensors, rst.q6_tensors, rst.fallback,
             rst.orig_bytes, rst.rep_bytes, data_len,
             data_len + rst.rep_bytes, repack_s,
             t_load.elapsed().as_nanos() as f64 / 1.0e9);

'''
anchor = "    let (h, d, nq, nkv, ffn, vocab) ="
src = sub(src, anchor, repack + anchor)

# ---- decode loop only: repacked dispatch ----
loop_anchor = "    // Decode (or prefill-as-decode fallback): feed tok, then feed"
head, tail = src.split(loop_anchor, 1)
assert tail.count("matvec_q(arena,") == 5, tail.count("matvec_q(arena,")
assert tail.count("matvec(arena,") == 3, tail.count("matvec(arena,")
tail = tail.replace("matvec_q(arena,", "matvec_q_rep(arena, &store,")
tail = tail.replace("matvec(arena,", "matvec_rep(arena, &store,")
src = head + loop_anchor + tail
# Prefill (head) must be untouched apart from the additions above:
# tlane dispatch + original prefill logits matvec still present.
assert "matmat_q(arena, lw.wq" in head
assert "matvec(arena, wout" in head
assert head.count("matvec_q_rep(arena, &store") == 0
assert head.count("matvec_rep(arena, &store") == 0

out = os.path.join(HERE, "engine.rt")
open(out, "w").write(src)
print(f"wrote {out} lines={src.count(chr(10))}")
