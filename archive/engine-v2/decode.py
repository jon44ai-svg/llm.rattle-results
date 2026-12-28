#!/usr/bin/env python3
"""Decode generated ids with tokenizer-real vocab.txt (kind<TAB>symbol).

Normal symbols are GPT-2 byte-unicode encoded; map back via UNI2BYTE
from ../tokenizer-encode/reference.py. Specials print literally.
Usage: decode.py [run_q1.txt]  (parses 'gen i id' lines)
       decode.py --ids 785,6722,...
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tokenizer-encode"))
from reference import UNI2BYTE

vocab = []
with open(os.path.join(HERE, "..", "tokenizer-real", "vocab.txt"),
          encoding="utf-8") as f:
    for line in f:
        kind, sym = line.rstrip("\n").split("\t", 1)
        vocab.append((int(kind), sym))

if len(sys.argv) > 1 and sys.argv[1] == "--ids":
    ids = [int(t) for t in sys.argv[2].split(",")]
else:
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "run_q1.txt")
    ids = [int(m.group(1)) for m in
           re.finditer(r"^gen \d+ (\d+)$", open(path).read(), re.M)]

out = bytearray()
for i in ids:
    kind, sym = vocab[i]
    print(f"{i}\tkind={kind}\t{sym!r}")
    if kind == 1:  # normal: byte-unicode -> raw bytes
        out += bytes(UNI2BYTE[c] for c in sym)
    else:          # control/user_defined/unused: literal
        out += sym.encode()
print("ids:", ids)
print("text:", out.decode("utf-8", "replace"))
