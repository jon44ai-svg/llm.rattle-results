#!/usr/bin/env python3
"""engine-v18-ggufstrict = engine-v17 + s240 strict GGUF directory.

Ports the three P1 duplicate/overlap checks from the reference
loader (loader/gguf-rattle/gguf_parse.rt, docs/GGUF-METADATA-
AUDIT.md s236) into parse_header, where the engine copy had
drifted: duplicate metadata keys, duplicate tensor names, and
overlapping tensor extents now reject (None -> clean header-parse
failure) instead of first-match-wins / silent weight aliasing.
O(n^2) over ~32 KV / ~310 tensors, load-time only; valid-file
arithmetic untouched, so gen_sha must stay 6f9867799d6f.
Anchor-asserted; banner v17 -> v18-ggufstrict.

Out of scope (audit items 2-3, separate candidates): opt_*
present-but-wrong-type, known-but-unimplemented keys, shape
envelope policy, bos/eos < tokens, BOOL/UTF-8 strictness.
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
V17 = os.path.join(HERE, "..", "engine-v17", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")


def sub(src, old, new, what, count=1):
    assert src.count(old) == count, (what, src.count(old), count)
    return src.replace(old, new)


def main():
    src = open(V17).read()
    v17_sha = hashlib.sha256(src.encode()).hexdigest()

    # 1. Duplicate metadata key reject (gguf_parse.rt:401).
    src = sub(src, """    while i < kv_count {
        let (key_start, key_len) = cur.string_span()?;
        let type_id = cur.u32()?;""",
              """    while i < kv_count {
        let (key_start, key_len) = cur.string_span()?;
        // s240: duplicate metadata key rejects (reference loader
        // parity); first-wins made validity order-dependent.
        let mut j = 0;
        while j < kvs.len() {
            if &bytes[kvs[j].key_start..kvs[j].key_start + kvs[j].key_len]
                == &bytes[key_start..key_start + key_len]
            {
                return None;
            }
            j += 1;
        }
        let type_id = cur.u32()?;""", "dup kv")

    # 2. Duplicate tensor name reject (gguf_parse.rt:424).
    src = sub(src, """    while t < tensor_count {
        let (name_start, name_len) = cur.string_span()?;
        let n_dims = cur.u32()? as usize;""",
              """    while t < tensor_count {
        let (name_start, name_len) = cur.string_span()?;
        // s240: duplicate tensor name rejects; the no-extras check
        // in validate_qwen3 cannot see a second expected name.
        let mut j = 0;
        while j < tensors.len() {
            if &bytes[tensors[j].name_start
                ..tensors[j].name_start + tensors[j].name_len]
                == &bytes[name_start..name_start + name_len]
            {
                return None;
            }
            j += 1;
        }
        let n_dims = cur.u32()? as usize;""", "dup tensor")

    # 3. Overlapping tensor extents reject (gguf_parse.rt:483).
    # Pairwise on relative offsets (shared data_start cancels);
    # adjacent extents are fine. Runs after the extent loop, so
    # offset+byte_size <= file_len already holds (no overflow).
    src = sub(src, """        if end > file_len {
            return None;
        }
        j += 1;
    }
    Some(header)""",
              """        if end > file_len {
            return None;
        }
        j += 1;
    }
    // s240: overlapping tensor extents reject; aliased offsets
    // silently shared weights in v17.
    let mut a = 0;
    while a < header.tensors.len() {
        let ta = &header.tensors[a];
        let a_end = ta.offset + ta.byte_size;
        let mut b = a + 1;
        while b < header.tensors.len() {
            let tb = &header.tensors[b];
            if ta.offset < tb.offset + tb.byte_size && tb.offset < a_end {
                return None;
            }
            b += 1;
        }
        a += 1;
    }
    Some(header)""", "overlap")

    src = sub(src, 'println!("v17 attn={}',
              'println!("v18-ggufstrict attn={}', "banner")

    with open(OUT, "w") as f:
        f.write(src)
    print(f"engine-v18-ggufstrict: v17 sha256 {v17_sha[:12]} -> "
          f"{hashlib.sha256(src.encode()).hexdigest()[:12]}, "
          f"{len(src.splitlines())} lines")


if __name__ == "__main__":
    main()
