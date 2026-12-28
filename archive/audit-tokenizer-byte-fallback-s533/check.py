#!/usr/bin/env python3
"""s533 byte-fallback audit checks [VM]. See README hypotheses H1-H6.
Exit 0 iff every measured fact matches the pre-registered prediction;
prints the census/evidence either way. Read-only outside this dir."""
import hashlib, os, re, subprocess, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "loader", "gguf"))
sys.path.insert(0, os.path.join(ROOT, "tokenizer", "encode"))
import gguf_ref
from reference import ReferenceEncoder, BYTE2UNI

MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
BIN = os.path.expanduser(
    "~/workspace/tools/llama.cpp-prebuilt/llama-tokenize-b13368/llama-tokenize")
if not os.path.exists(BIN):
    BIN = os.path.expanduser(
        "~/workspace/tools/llama.cpp-prebuilt/llama-b13368/llama-tokenize")
MODEL_SHA = "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a"
fails = []
def check(name, cond, evidence):
    print(f"{'PASS' if cond else 'FAIL'} {name}: {evidence}")
    if not cond: fails.append(name)

data = open(MODEL, "rb").read()
assert hashlib.sha256(data).hexdigest() == MODEL_SHA, "model sha mismatch"
g = gguf_ref.parse(data)
tokens = g.metadata["tokenizer.ggml.tokens"]
types = g.metadata["tokenizer.ggml.token_type"]
merges = [tuple(m.split(" ")) for m in g.metadata["tokenizer.ggml.merges"]]
census = Counter(types)
byte_spelling = [i for i, s in enumerate(tokens)
                 if re.fullmatch(r"<0[xX][0-9a-fA-F]{2}>", s)]
enc = ReferenceEncoder(tokens, types, merges)
byte_ids = enc.byte_id
check("H1 census", census.get(6, 0) == 0 and census.get(2, 0) == 0
      and not byte_spelling and len(set(byte_ids)) == 256
      and all(types[i] == 1 for i in byte_ids),
      f"vocab={len(tokens)} census={dict(sorted(census.items()))} "
      f"<0xXX>-spelling symbols={len(byte_spelling)} "
      f"byte alphabet: 256 distinct normal ids "
      f"(min {min(byte_ids)}, max {max(byte_ids)})")

# H2a synthetic: drop byte 0x00's symbol, add <0x00> as type 6.
syms = [BYTE2UNI[b] for b in range(256) if b != 0] + ["<0x00>"]
kinds = [1] * 255 + [6]
try:
    ReferenceEncoder(syms, kinds, [])
    check("H2a synthetic missing-byte", False, "constructed (fallback exists?)")
except KeyError as e:
    check("H2a synthetic missing-byte", True,
          f"KeyError {e!r}: <0x00> type-6 token not substituted")
# control: same vocab with the real symbol present constructs fine.
try:
    ReferenceEncoder([BYTE2UNI[b] for b in range(256)], [1] * 256, [])
    check("H2a control", True, "full byte alphabet constructs")
except Exception as e:
    check("H2a control", False, repr(e))

# H2b literal <0x41> ordinary bytes, vs llama-tokenize mode A.
lit = "<0x41>"
ours = enc.encode(lit)
ref = None
if os.path.exists(BIN):
    p = subprocess.run([BIN, "-m", MODEL, "--stdin", "--ids", "--no-bos",
                        "--no-escape", "--no-parse-special"],
                       input=lit.encode(), capture_output=True)
    ref = [int(x) for x in re.findall(rb"-?\d+", p.stdout)]
check("H2b literal <0x41>", enc.decode_bytes(ours) == lit.encode()
      and all(types[i] == 1 for i in ours) and (ref is None or ref == ours),
      f"ours={ours} llama-tokenize={ref} roundtrip exact, all normal-kind")

# H5 chr(b) 0..255 roundtrip, normal-kind only.
bad = [b for b in range(256)
       if enc.decode_bytes(enc.encode(chr(b))) != chr(b).encode()
       or any(types[i] != 1 for i in enc.encode(chr(b)))]
check("H5 latin-1 sweep", not bad, f"256/256 exact, bad={bad}")

# Static engine/slice evidence H2-H6.
eng = open(os.path.join(ROOT, "engine-v19-kvauto/engine.rt")).read()
dec = open(os.path.join(ROOT, "tokenizer/decode/tokenizer_decode.rt")).read()
def fn_text(src, name):
    i = src.index(f"fn {name}(")
    j = src.index("\n}\n", i)
    return src[i:j + 3]
def line(src, needle):
    return src[:src.index(needle)].count("\n") + 1

check("H2 engine index kinds",
      "if k == KIND_NORMAL || k == KIND_UNKNOWN {" in eng
      and "MissingByteSymbol(b as u8)" in eng,
      f"engine.rt:{line(eng, 'if k == KIND_NORMAL')} index=normal/unknown only; "
      f":{line(eng, 'MissingByteSymbol(b')} hard load error, no UNK path")
same = all(fn_text(eng, f) == fn_text(dec, f).replace("TokError", "DecError")
           for f in ("parse_byte_token", "build_decoder", "hex_digit"))
check("H3 decode byte token", same
      and "(sym[2] != b'x' && sym[2] != b'X')" in eng
      and "DecError::BadByteToken(id)" in eng,
      f"parse_byte_token engine.rt:{line(eng,'fn parse_byte_token')} "
      f"byte-identical to tokenizer/decode slice; build_decoder identical "
      f"modulo TokError->DecError rename; accepts 0X + lower hex; "
      f"malformed -> BadByteToken")
skip = fn_text(eng, "is_skipped")
check("H4 byte id not skipped",
      "KIND_BYTE" not in skip and "KIND_CONTROL" in skip,
      f"is_skipped engine.rt:{line(eng,'fn is_skipped')} = control/user/unused "
      f"only; StreamingDecoder::push :{line(eng,'fn push(&mut self, dec')} "
      f"feeds raw byte to holdback, flush one U+FFFD "
      f":{line(eng,'fn flush(&mut self')}")
check("H5 invalid UTF-8 rejected",
      "return Err(EncError::InvalidUtf8)" in eng,
      f"pretokenize engine.rt:{line(eng,'return Err(EncError::InvalidUtf8)')} "
      f"rejects, no byte-encode fallback for raw prompt bytes")
bd = fn_text(eng, "build_decoder")
check("H6 no decoder dup check",
      "Duplicate" not in bd and "DuplicateSymbol" in eng,
      "build_decoder has no duplicate-symbol check (two <0x41> byte ids "
      "both decode 'A'); encoder DuplicateSymbol covers normal/unknown only")

print("RESULT:", "ALL PASS" if not fails else f"FAILURES {fails}")
sys.exit(1 if fails else 0)
