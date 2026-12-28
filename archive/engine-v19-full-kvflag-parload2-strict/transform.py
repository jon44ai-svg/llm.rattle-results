#!/usr/bin/env python3
"""engine-v19-full-kvflag-parload2-strict = s246 + s240 strict (s251).

Stacks the s240 GGUF strict-directory checks (duplicate
metadata keys, duplicate tensor names, overlapping tensor
extents reject in parse_header; engine-v18-ggufstrict) onto
the s246 promotion-shaped candidate (engine-v19-full-kvflag-
parload2: v19-topk stack + parload2 + P0 guards + runtime
--kv f32|f16), closing the adoption caveat that strict was
only stacked on v17. Input is the committed s246 engine.rt,
sha256-pinned below (drift there breaks this loudly); the
three s240 substitutions are anchor-asserted exactly once
(parse_header is untouched by the v19 stack, as s240
predicted). Load-time O(n^2) directory checks only; valid-
file arithmetic untouched, so gen_sha must stay
6f9867799d6f (--kv f32) / 4a9dee8c4031 (--kv f16) at every
--load-threads. Banner gains -strict. s246's dir untouched;
this supersedes it as the promotion candidate. Promotion is
Jon's call, gated on the quiet paired run both --kv modes.
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
BASE = os.path.join(ROOT, "engine-v19-full-kvflag-parload2",
                    "engine.rt")
OUT = os.path.join(HERE, "engine.rt")
BASE_SHA = ("eadcbd290e33780bafb8812393660d3ff87cc55fb47048a8"
            "ce8d6c49f184bc6b")


def sub(src, old, new, what, count=1):
    assert src.count(old) == count, (what, src.count(old), count)
    return src.replace(old, new)


def main():
    src = open(BASE).read()
    sha = hashlib.sha256(src.encode()).hexdigest()
    assert sha == BASE_SHA, ("s246 input drift", sha)
    assert "s251:" not in src

    # 1. Duplicate metadata key reject (s240, gguf_parse.rt:401).
    src = sub(src, """    while i < kv_count {
        let (key_start, key_len) = cur.string_span()?;
        let type_id = cur.u32()?;""",
              """    while i < kv_count {
        let (key_start, key_len) = cur.string_span()?;
        // s251 (s240): duplicate metadata key rejects
        // (reference loader parity); first-wins made validity
        // order-dependent.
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

    # 2. Duplicate tensor name reject (s240, gguf_parse.rt:424).
    src = sub(src, """    while t < tensor_count {
        let (name_start, name_len) = cur.string_span()?;
        let n_dims = cur.u32()? as usize;""",
              """    while t < tensor_count {
        let (name_start, name_len) = cur.string_span()?;
        // s251 (s240): duplicate tensor name rejects; the
        // no-extras check in validate_qwen3 cannot see a
        // second expected name.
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

    # 3. Overlapping tensor extents reject (s240,
    # gguf_parse.rt:483). Pairwise on relative offsets (shared
    # data_start cancels); adjacent extents are fine. Runs
    # after the extent loop, so offset+byte_size <= file_len
    # already holds (no overflow).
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
    // s251 (s240): overlapping tensor extents reject;
    // aliased offsets silently shared weights in v17.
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

    src = sub(src, 'println!("v19-full-kvflag-parload2 attn={}',
              'println!("v19-full-kvflag-parload2-strict attn={}',
              "banner")
    assert src.count("s251 (s240):") == 3
    for marker in ("fill_q4_serial", "fill_q6_serial",
                   "from_raw_parts_mut", "--load-threads", "--kv",
                   "guard_finite", "guard_denom",
                   "select_topk_masked"):
        assert marker in src, marker
    assert "extend_from_slice" not in src
    with open(OUT, "w") as f:
        f.write(src)
    print(f"engine.rt {len(src.splitlines())} lines sha256 "
          f"{hashlib.sha256(src.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
