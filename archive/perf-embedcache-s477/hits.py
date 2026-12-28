#!/usr/bin/env python3
"""s477: embedding-row cache hit rates on real in-repo token streams."""
import os, re
from collections import OrderedDict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STREAMS = {
    "decode2_pp128gen128": "archive/bench-decode2/run_r1_decode2.txt",
    "decode2_paris_gen32": "archive/bench-decode2/run_verify_decode2.txt",
    "fair6_pp128gen128": "bench-fair6/run_t1_r1p1_A_kvauto.txt",
}
SIZES = [1, 8, 16, 64, 256, 1024]


def parse(path):
    t = open(os.path.join(ROOT, path)).read()
    m = re.search(r"^prompt_ids ([\d,]+)", t, re.M)
    prompt = [int(v) for v in m.group(1).rstrip(",").split(",")] if m else []
    gen = [int(v) for v in re.findall(r"^gen \d+ (\d+)", t, re.M)]
    return prompt, gen


def lru_hits(seq, n, warm=()):
    cache = OrderedDict()
    for tok in warm:
        cache[tok] = 1
        cache.move_to_end(tok)
        while len(cache) > n:
            cache.popitem(last=False)
    hits = 0
    for tok in seq:
        if tok in cache:
            hits += 1
            cache.move_to_end(tok)
        else:
            cache[tok] = 1
            while len(cache) > n:
                cache.popitem(last=False)
    return hits


def dm_hits(seq, n, warm=()):
    tags = [-1] * n
    for tok in warm:
        tags[tok % n] = tok
    hits = 0
    for tok in seq:
        if tags[tok % n] == tok:
            hits += 1
        else:
            tags[tok % n] = tok
    return hits


for name, path in STREAMS.items():
    prompt, gen = parse(path)
    dec = gen[:-1]  # tokens actually fed to embed_any in decode loop
    print(f"{name}: prompt={len(prompt)} (unique {len(set(prompt))}) "
          f"gen={len(gen)} (unique {len(set(gen))}) decode_inputs={len(dec)}")
    consec = sum(1 for a, b in zip(dec, dec[1:]) if a == b)
    print(f"  consecutive repeats in decode inputs: {consec}")
    for label, seq, warm in [
        ("prompt cold", prompt, ()),
        ("decode cold", dec, ()),
        ("decode warm-from-prompt", dec, prompt),
    ]:
        if not seq:
            continue
        cells = []
        for n in SIZES:
            lh = lru_hits(seq, n, warm) / len(seq)
            dh = dm_hits(seq, n, warm) / len(seq)
            cells.append(f"N={n}: LRU {lh:.3f} DM {dh:.3f}")
        print(f"  {label} (n={len(seq)}): " + " | ".join(cells))
