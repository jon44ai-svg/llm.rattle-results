#!/usr/bin/env python3
"""engine-v17 + `--dump-kv PATH` real KV/Q dump (s203).

Anchor-asserted, generation arithmetic untouched: the flag only
(1) appends each decode step's post-RoPE Q (all layers/heads) to a
buffer, and (2) at end of run writes a binary dump:
  magic "KVQ8DMP1", u32le x8: layers nkv nq d cap prompt_len
  filled qdump_floats, then f32le kcache, vcache (layout
  [L][NKV][cap][D], positions >= filled are zero tail), then
  qdump f32le in step-major/layer-minor order [step][L][NQ][D]
  for decode positions prompt_len, prompt_len+1, ...
Gate: without the flag, Paris + gen ids unchanged (README).
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
V17 = os.path.join(HERE, "..", "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")


def sub1(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new)


src = open(V17).read()

src = sub1(src, "    let mut debug = false; // top5 + checksum in the timed loop\n",
           "    let mut debug = false; // top5 + checksum in the timed loop\n"
           "    let mut dump_path = String::new(); // s203 --dump-kv PATH\n",
           "dump var")
src = sub1(src, '            || arg == "--prefill" || arg == "--attn" || arg == "--chunk"\n',
           '            || arg == "--prefill" || arg == "--attn" || arg == "--chunk"\n'
           '            || arg == "--dump-kv"\n',
           "dump value flag")
src = sub1(src, """            } else if arg == "--chunk" {
""",
           """            } else if arg == "--dump-kv" {
                dump_path = val;
            } else if arg == "--chunk" {
""", "dump flag branch")
src = sub1(src, "    let mut generated: Vec<usize> = Vec::new();\n",
           "    let mut generated: Vec<usize> = Vec::new();\n"
           "    let mut qdump: Vec<f32> = Vec::new(); // s203 decode Q capture\n",
           "qdump var")
src = sub1(src, """            rope_table_inplace(&mut q, &rope_cos, &rope_sin, pos, nq, d);
            rope_table_inplace(&mut k, &rope_cos, &rope_sin, pos, nkv, d); // v NOT roped
""",
           """            rope_table_inplace(&mut q, &rope_cos, &rope_sin, pos, nq, d);
            rope_table_inplace(&mut k, &rope_cos, &rope_sin, pos, nkv, d); // v NOT roped
            if dump_path.len() > 0 && pos >= prompt.len() {
                let mut qi = 0;
                while qi < nq * d {
                    qdump.push(q[qi]);
                    qi += 1;
                }
            }
""", "q capture")
src = sub1(src, '    print_rss("end");\n',
           """    if dump_path.len() > 0 {
        let total = 40 + 4 * (kcache.len() + vcache.len() + qdump.len());
        let mut out = vec![0u8; total];
        let magic = "KVQ8DMP1".as_bytes();
        let mut cur = 0;
        while cur < 8 {
            out[cur] = magic[cur];
            cur += 1;
        }
        cur = dump_u32(&mut out, cur, cfg.layers as u32);
        cur = dump_u32(&mut out, cur, nkv as u32);
        cur = dump_u32(&mut out, cur, nq as u32);
        cur = dump_u32(&mut out, cur, d as u32);
        cur = dump_u32(&mut out, cur, cap as u32);
        cur = dump_u32(&mut out, cur, prompt.len() as u32);
        cur = dump_u32(&mut out, cur, pos as u32);
        cur = dump_u32(&mut out, cur, qdump.len() as u32);
        cur = dump_f32s(&mut out, cur, &kcache);
        cur = dump_f32s(&mut out, cur, &vcache);
        cur = dump_f32s(&mut out, cur, &qdump);
        assert!(cur == total);
        match std::fs::write(dump_path.clone(), &out[..]) {
            Ok(_) => {}
            Err(_) => fail("dump-kv write failed".to_string()),
        }
        println!("dump_kv path={} bytes={} filled={} qfloats={}",
                 dump_path, total, pos, qdump.len());
    }
    print_rss("end");
""", "dump write")
src = sub1(src, "fn main() {\n",
           """fn dump_u32(out: &mut Vec<u8>, cur: usize, v: u32) -> usize {
    out[cur] = (v & 255) as u8;
    out[cur + 1] = ((v >> 8) & 255) as u8;
    out[cur + 2] = ((v >> 16) & 255) as u8;
    out[cur + 3] = ((v >> 24) & 255) as u8;
    cur + 4
}
fn dump_f32s(out: &mut Vec<u8>, cur0: usize, data: &[f32]) -> usize {
    let mut cur = cur0;
    let mut i = 0;
    while i < data.len() {
        let b = data[i].to_bits();
        out[cur] = (b & 255) as u8;
        out[cur + 1] = ((b >> 8) & 255) as u8;
        out[cur + 2] = ((b >> 16) & 255) as u8;
        out[cur + 3] = ((b >> 24) & 255) as u8;
        cur += 4;
        i += 1;
    }
    cur
}
fn main() {
""", "dump helpers")

open(OUT, "w").write(src)
print("wrote", OUT, len(src.splitlines()), "lines")
