#!/usr/bin/env python3
"""s456: shipped engine-v19-kvauto + user_defined added-token
parse in Encoder.encode() (row51 fix, candidate only).

llama.cpp parses user_defined (token_type 4) added tokens
unconditionally; --no-parse-special suppresses only control
(type 3) tokens (s435 golden, mode A 577/578, row 51
'<think>hidden</think>'). This transform collects the
user_defined literals from GGUF metadata at encoder build
(no hardcoded ids/literals) and splits encode() input on
them, leftmost-longest byte match; fragments between
literals go through the unchanged pretokenizer+BPE.
Control literals still encode as ordinary bytes (injection
guard kept). ChatML assembly unchanged (empty-think via
push_special). Banner v19-kvauto -> v19-kvauto-tokfix.
No numerics/kernel change.
"""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")

def sub(s, old, new, what):
    assert s.count(old) == 1, (what, s.count(old))
    return s.replace(old, new)

def main():
    src = open(SRC).read()
    base = hashlib.sha256(src.encode()).hexdigest()

    src = sub(src, "#![dialect(Rust)]\n",
              "#![dialect(Rust)]\n\n"
              "// tokenizer-fix candidate (s456): shipped\n"
              "// engine-v19-kvauto + user_defined added-token\n"
              "// parse in encode() (llama.cpp mode-A semantics,\n"
              "// s435 row51). Control literals still ordinary\n"
              "// bytes. Candidate only, not shipped.\n",
              "header")

    src = sub(src, """#[derive(Clone, Copy)]
struct PairEntry {""",
              """struct AddedTok {
    bytes: Vec<u8>, // literal symbol bytes (user_defined)
    id: u32,
}

#[derive(Clone, Copy)]
struct PairEntry {""", "AddedTok struct")

    src = sub(src, """struct Encoder {
    // Symbol buffer/spans are build-time only (engine-v2 drops
    // the GGUF header prefix after build); encode needs only:
    kind: Vec<u8>,      // token_type per id
    byte_id: [u32; 256],
    pairs: Vec<PairEntry>, // sorted strictly by key
}""",
              """struct Encoder {
    // Symbol buffer/spans are build-time only (engine-v2 drops
    // the GGUF header prefix after build); encode needs only:
    kind: Vec<u8>,      // token_type per id
    byte_id: [u32; 256],
    pairs: Vec<PairEntry>, // sorted strictly by key
    // s456: user_defined literals, copied out at build (the
    // symbol buffer is dropped); encode() parses these from
    // text, llama.cpp added-token semantics. Control-class
    // literals are NOT collected: they stay ordinary bytes.
    added: Vec<AddedTok>,
}""", "Encoder struct")

    src = sub(src, """    let mut kind: Vec<u8> = Vec::new();
    let mut index: Vec<SymEntry> = Vec::new();""",
              """    let mut kind: Vec<u8> = Vec::new();
    let mut index: Vec<SymEntry> = Vec::new();
    let mut added: Vec<AddedTok> = Vec::new();""", "added decl")

    src = sub(src, """        kind.push(k as u8);
        if k == KIND_NORMAL || k == KIND_UNKNOWN {
            index.push(SymEntry {
                start: symbols[id].start,
                len: symbols[id].len,
                id: id as u32,
            });
        }""",
              """        kind.push(k as u8);
        if k == KIND_NORMAL || k == KIND_UNKNOWN {
            index.push(SymEntry {
                start: symbols[id].start,
                len: symbols[id].len,
                id: id as u32,
            });
        } else if k == KIND_USER_DEFINED && symbols[id].len > 0 {
            // s456: literal added token. Empty symbol skipped:
            // it could never match without looping forever.
            let lit = match span_bytes(buf, symbols[id]) {
                Some(v) => copy_bytes(v),
                None => return Err(EncError::SymbolOutOfBounds(id)),
            };
            added.push(AddedTok { bytes: lit, id: id as u32 });
        }""", "collect added")

    src = sub(src, "    sort_sym_entries(buf, &mut index);",
              """    // Duplicate user_defined literal would make the parse
    // ambiguous (which id?): load error, not a guess. The
    // added set is tiny (6 on Qwen3), O(n^2) is fine.
    let mut a1 = 0;
    while a1 < added.len() {
        let mut a2 = a1 + 1;
        while a2 < added.len() {
            if cmp_bytes(&added[a1].bytes, &added[a2].bytes) == 0 {
                return Err(EncError::DuplicateSymbol(
                    added[a2].id as usize));
            }
            a2 += 1;
        }
        a1 += 1;
    }
    sort_sym_entries(buf, &mut index);""", "added dup check")

    src = sub(src, """    Ok(Encoder {
        kind,
        byte_id,
        pairs,
    })""",
              """    Ok(Encoder {
        kind,
        byte_id,
        pairs,
        added,
    })""", "Encoder ctor")

    src = sub(src, """    /// Encode ordinary text. Specials are not parsed (see header):
    /// every produced id is normal/unknown, asserted before return.
    fn encode(&self, text: &[u8]) -> Result<Vec<u32>, EncError> {
        let spans = pretokenize(text)?;
        let mut out: Vec<u32> = Vec::new();
        let mut s = 0;
        while s < spans.len() {
            let piece = match span_bytes(text, spans[s]) {
                Some(p) => p,
                None => return Err(EncError::InvalidUtf8),
            };
            self.encode_pretoken(piece, &mut out);
            s += 1;
        }
        let mut i = 0;
        while i < out.len() {
            let id = out[i] as usize;
            assert!(id < self.vocab());
            let k = self.kind[id] as i32;
            assert!(k == KIND_NORMAL || k == KIND_UNKNOWN);
            i += 1;
        }
        Ok(out)
    }""",
              """    /// Encode one fragment with no added-token literal in it:
    /// pretokenize + BPE, the pre-s456 encode() body verbatim.
    fn encode_fragment(&self, text: &[u8], out: &mut Vec<u32>)
        -> Result<(), EncError> {
        let spans = pretokenize(text)?;
        let mut s = 0;
        while s < spans.len() {
            let piece = match span_bytes(text, spans[s]) {
                Some(p) => p,
                None => return Err(EncError::InvalidUtf8),
            };
            self.encode_pretoken(piece, out);
            s += 1;
        }
        Ok(())
    }

    /// Longest user_defined literal matching at text[pos..];
    /// (len, id), len 0 = no match. Byte match: literals in
    /// this vocab are ASCII ('<'-led), which never occurs
    /// inside a multi-byte UTF-8 sequence, so a match cannot
    /// split a codepoint here.
    fn added_match(&self, text: &[u8], pos: usize) -> (usize, u32) {
        let mut best_len = 0;
        let mut best_id = 0;
        let mut a = 0;
        while a < self.added.len() {
            let lit_len = self.added[a].bytes.len();
            if lit_len > best_len && pos + lit_len <= text.len() {
                let mut q = 0;
                while q < lit_len
                    && self.added[a].bytes[q] == text[pos + q] {
                    q += 1;
                }
                if q == lit_len {
                    best_len = lit_len;
                    best_id = self.added[a].id;
                }
            }
            a += 1;
        }
        (best_len, best_id)
    }

    /// Encode text with llama.cpp added-token semantics
    /// (s456, s435 row51): user_defined literals (e.g.
    /// "<think>") parse to their ids anywhere in the text,
    /// leftmost-longest; fragments between them encode as
    /// ordinary BPE. Control literals ("<|im_end|>" etc.)
    /// are NOT parsed -- ordinary bytes, so user content
    /// still cannot inject a control token; template
    /// specials enter only via push_special. Produced ids
    /// are normal/unknown/user_defined, asserted.
    fn encode(&self, text: &[u8]) -> Result<Vec<u32>, EncError> {
        let mut out: Vec<u32> = Vec::new();
        let mut pos = 0;
        let mut frag_start = 0;
        while pos < text.len() {
            let (lit_len, lit_id) = self.added_match(text, pos);
            if lit_len > 0 {
                self.encode_fragment(&text[frag_start..pos],
                                     &mut out)?;
                out.push(lit_id);
                pos += lit_len;
                frag_start = pos;
            } else {
                pos += 1;
            }
        }
        self.encode_fragment(&text[frag_start..], &mut out)?;
        let mut i = 0;
        while i < out.len() {
            let id = out[i] as usize;
            assert!(id < self.vocab());
            let k = self.kind[id] as i32;
            assert!(k == KIND_NORMAL || k == KIND_UNKNOWN
                    || k == KIND_USER_DEFINED);
            i += 1;
        }
        Ok(out)
    }""", "encode split")

    src = sub(src, """    /// system/question are encoded as ordinary text. No BOS.""",
              """    /// system/question encode via encode() (s456:
    /// user_defined literals in them parse, control
    /// literals stay ordinary bytes). No BOS.""",
              "chatml doc")

    src = sub(src, 'println!("v19-kvauto attn={}',
              'println!("v19-kvauto-tokfix attn={}', "banner")

    open(OUT, "w").write(src)
    print(f"tokfix: base {base[:12]} -> "
          f"{hashlib.sha256(src.encode()).hexdigest()[:12]}, "
          f"{src.count(chr(10))} lines")

if __name__ == "__main__":
    main()
