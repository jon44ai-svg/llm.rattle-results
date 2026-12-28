#!/usr/bin/env python3
"""s276+s277: combine-strict + opt_* strict + kv16 inf/NaN guard.
Present-but-wrong-type known optional keys reject (alignment in
parse_header -> None; others named fail in validate_qwen3);
known-but-unimplemented semantic keys reject by name. kv16_load:
exponent-all-ones lanes blend to true inf/NaN (sign+payload
preserved); finite lanes use the exact s149 trick unchanged, so
gen_sha both --kv modes must stay exact."""
import hashlib, os
HERE=os.path.dirname(os.path.abspath(__file__))
SRC=os.path.join(HERE,"..","engine-v19-full-combine-strict","engine.rt")
OUT=os.path.join(HERE,"engine.rt")
def sub(s,old,new,what):
    assert s.count(old)==1,(what,s.count(old)); return s.replace(old,new)
def main():
    src=open(SRC).read(); base=hashlib.sha256(src.encode()).hexdigest()
    # s277 kv16 guard
    src=sub(src,"""    let f: Simd<f32, 16> =
        unsafe { core::mem::transmute(sign | mag) };
    f * Simd::splat(5.192296858534828e33f32) // 2^112""",
"""    let f: Simd<f32, 16> =
        unsafe { core::mem::transmute(sign | mag) };
    let finite = f * Simd::splat(5.192296858534828e33f32); // 2^112
    // s277: exponent-all-ones (inf/NaN) lanes: the finite trick
    // maps them to ~65536..98304, silently finite. Blend true
    // inf/NaN bits (sign + payload preserved); finite lanes exact.
    let special_bits = sign | Simd::splat(0x7f800000u32)
        | ((h & Simd::splat(0x03ffu32)) << Simd::splat(13u32));
    let special: Simd<f32, 16> =
        unsafe { core::mem::transmute(special_bits) };
    let is_special = (h & Simd::splat(0x7c00u32))
        .simd_eq(Simd::splat(0x7c00u32));
    is_special.select(special, finite)""","kv16")
    src=sub(src,"/// inf/NaN f16 are not preserved (see transform.py header).",
            "/// inf/NaN f16 preserved by s277 guard in kv16_load.","kv16doc")
    # s276 alignment wrong-type -> parse reject
    src=sub(src,"""    if let Some(a) = get_u32(bytes, &header, "general.alignment") {
        header.alignment = a as u64;
    }""",
"""    // s276: present-but-wrong-type alignment rejects; silently
    // falling back to 32 misreads files laid out otherwise.
    if let Some(kv) = find_kv(bytes, &header, "general.alignment") {
        if kv.type_id != 4 {
            return None;
        }
    }
    if let Some(a) = get_u32(bytes, &header, "general.alignment") {
        header.alignment = a as u64;
    }""","alignment")
    # helper after get_str/array_info: insert before Config section
    src=sub(src,"// ---------- Qwen3 config + validation ----------",
"""/// s276: known optional key present with wrong GGUF type rejects
/// by name (get_* alone conflates missing with wrong-type).
fn reject_wrong_type(bytes: &[u8], header: &Header, key: &str,
                     type_id: u32) {
    if let Some(kv) = find_kv(bytes, header, key) {
        if kv.type_id != type_id {
            fail(format!("metadata {} has wrong type {} (expected {})",
                         key, kv.type_id, type_id));
        }
    }
}

/// s276: known-but-unimplemented semantic key rejects by name
/// instead of loading with different semantics than declared.
fn reject_unimplemented(bytes: &[u8], header: &Header, key: &str) {
    if find_kv(bytes, header, key).is_some() {
        fail(format!("metadata {} is not implemented (unsupported)", key));
    }
}

// ---------- Qwen3 config + validation ----------""","helper")
    # calls at start of optional checks in validate (anchor value_length)
    src=sub(src,'    if let Some(v) = get_u32(bytes, header, "qwen3.attention.value_length") {',
"""    reject_wrong_type(bytes, header, "qwen3.attention.value_length", 4);
    reject_wrong_type(bytes, header, "qwen3.rope.dimension_count", 4);
    reject_wrong_type(bytes, header, "tokenizer.ggml.model", 8);
    reject_wrong_type(bytes, header, "tokenizer.ggml.pre", 8);
    reject_wrong_type(bytes, header, "tokenizer.ggml.tokens", 9);
    reject_wrong_type(bytes, header, "tokenizer.ggml.merges", 9);
    reject_wrong_type(bytes, header, "tokenizer.ggml.bos_token_id", 4);
    reject_wrong_type(bytes, header, "tokenizer.ggml.eos_token_id", 4);
    reject_wrong_type(bytes, header, "tokenizer.ggml.add_bos_token", 7);
    reject_unimplemented(bytes, header, "qwen3.rope.scaling.factor");
    reject_unimplemented(bytes, header, "qwen3.attention.sliding_window");
    reject_unimplemented(bytes, header, "tokenizer.ggml.add_eos_token");
    if let Some(v) = get_u32(bytes, header, "qwen3.attention.value_length") {""","calls")
    # banner: find v19 banner
    src=sub(src,'println!("v19-full-combine-strict attn=',
            'println!("v19-optstrict-kvguard attn=',"banner")
    open(OUT,"w").write(src)
    print(f"optstrict-kvguard: base {base[:12]} -> {hashlib.sha256(src.encode()).hexdigest()[:12]}, {len(src.splitlines())} lines")
if __name__=="__main__": main()
