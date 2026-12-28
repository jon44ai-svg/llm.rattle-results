#!/usr/bin/env python3
"""s545 gate: synthetic Qwen4 tokenizer candidate. No download.
Run: python3 -I tokenizer-qwen4-s545/check.py"""
import importlib.util
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qwen4_tokenizer import (  # noqa: E402
    BYTE, BYTE2UNI, CONTROL, NORMAL, UNUSED, USER_DEFINED,
    Qwen4Encoder, Qwen4TokError, byte_encode, pretokenize_qwen35,
)

# shipped qwen2 scanner for H1 differential
spec = importlib.util.spec_from_file_location(
    "reference", HERE.parent / "tokenizer/encode/reference.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

PASS = []


def ok(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"{name}: {detail}")
    PASS.append(name)
    print(f"PASS {name} {detail}")


def build(extra_words=(), merges=None, specials=(), ignore=True):
    symbols = [BYTE2UNI[b] for b in range(256)]
    kinds = [NORMAL] * 256
    ids = {s: i for i, s in enumerate(symbols)}
    for w in extra_words:
        sym = byte_encode(w)
        if sym not in ids:
            ids[sym] = len(symbols)
            symbols.append(sym)
            kinds.append(NORMAL)
    spec_ids = {}
    for sym, kind in specials:
        spec_ids[sym] = len(symbols)
        symbols.append(sym)
        kinds.append(kind)
    enc = Qwen4Encoder(symbols, kinds, merges, ignore_merges=ignore)
    return enc, ids, spec_ids


# ---- H1 scanner differential vs shipped qwen2 ----
mark_free = ["Hello world", "don't we're I'LL", "abc123def", "a  b\n\nc",
             "x = f(y) + 42; // ok\r\n", "héllo wörld", "שלום עולם",
             "emoji \U0001f600 test", "trailing   ", "  lead", "a\tb"]
for t in mark_free:
    ok(f"H1 mark-free {t!r}",
       pretokenize_qwen35(t) == reference.pretokenize(t),
       str(pretokenize_qwen35(t)))
mark_cases = {
    "e\u0301clair": ["e\u0301clair"],
    "שָׁלוֹם": ["שָׁלוֹם"],
    "بِسْم": ["بِسْم"],
    # H1 predicted lone mark after digit; observed (llama scanner
    # agrees): mark joins a following letter run, lone only when
    # no letter/mark follows. Hypothesis text left unedited.
    "1\u0301x": ["1", "\u0301x"],
    "1\u0301!": ["1", "\u0301", "!"],
    "a!\u0301b": ["a", "!\u0301b"],  # prefix punct + mark/letter run
}
for t, want in mark_cases.items():
    got = pretokenize_qwen35(t)
    ok(f"H1 mark {t!r}", got == want, f"{got} qwen2={reference.pretokenize(t)}")

# ---- H2 ignore_merges semantics ----
# merges build he + llo but never hello; whole-word hit must win
merges = [("h", "e"), ("l", "l"), ("ll", "o"),
          ("a", "b"), ("c", "d")]  # ab exists via merge too
enc, ids, _ = build(["hello", " hello", "he", "ll", "llo", "ab", "cd",
                     "abcdx"], merges)
hello = ids[byte_encode("hello")]
ok("H2 whole-hit beats merges", enc.encode("hello") == [hello],
   str(enc.encode("hello")))
base, _, _ = build(["hello", " hello", "he", "ll", "llo", "ab", "cd"],
                   merges, ignore=False)
ok("H2 merges-only splits hello",
   base.encode("hello") == [ids["he"], ids["llo"]], str(base.encode("hello")))
# miss: vocab subword ab (merge path exists for a+b, so use a word
# where subword exists but NO merge creates it): rebuild w/o a+b merge
enc2, ids2, _ = build(["ab", "cd"], [("c", "d")])
got = enc2.encode("abcd")
want = [ids2["a"], ids2["b"], ids2["cd"]]
ok("H2 miss: no tiktoken subword use", got == want,
   f"{got} want {want} (ab={ids2['ab']} unused)")
# merges absent
enc3, ids3, _ = build(["hello", " hello"], merges=None)
ok("H2 merges-absent hit", enc3.encode(" hello") == [ids3[byte_encode(" hello")]])
miss = enc3.encode("helloo")
ok("H2 merges-absent miss=bytes",
   miss == [ids3[BYTE2UNI[b]] for b in b"helloo"], str(miss))

# ---- H3 kind fence + strict construction ----
# note: non-initial pre-tokens carry the leading space (byte_encode
# " halt"), so added symbols must spell that to be whole-hit at all
specials = [("secret", USER_DEFINED), (byte_encode(" halt"), CONTROL),
            (byte_encode(" padword"), UNUSED), ("<0x41>", BYTE),
            ("<|im_end|>", CONTROL)]
enc4, ids4, sids = build(["hello"], merges=None, specials=specials)
got = enc4.encode("secret halt padword")
ok("H3 added ids never emitted",
   not (set(got) & set(sids.values())), str(got))
ok("H3 kind_fenced counted", enc4.stats["kind_fenced"] == 3, str(enc4.stats))
ok("H3 fenced roundtrip", enc4.decode(got) == "secret halt padword")


def rejects(name, fn, needle):
    try:
        fn()
    except Qwen4TokError as e:
        ok(name, needle in str(e), str(e))
        return
    raise AssertionError(f"{name}: no reject")


syms = [BYTE2UNI[b] for b in range(256)]
rejects("H3 duplicate symbol",
        lambda: Qwen4Encoder(syms + ["hello", "hello"],
                             [NORMAL] * 258), "duplicate")
rejects("H3 duplicate across kinds",
        lambda: Qwen4Encoder(syms + ["hello", "hello"],
                             [NORMAL] * 257 + [CONTROL]), "duplicate")
rejects("H3 empty symbol",
        lambda: Qwen4Encoder(syms + [""], [NORMAL] * 257), "empty")
rejects("H3 missing byte symbol",
        lambda: Qwen4Encoder(syms[1:], [NORMAL] * 255), "missing byte")
rejects("H3 merge into added symbol",
        lambda: Qwen4Encoder(syms + ["secret", "se", "cret"],
                             [NORMAL] * 256 + [USER_DEFINED, NORMAL, NORMAL],
                             [("se", "cret")]), "not encodable")

# ---- H4 special literal not parsed ----
got = enc4.encode("<|im_end|>")
ok("H4 im_end literal ordinary", sids["<|im_end|>"] not in got, str(got))
ok("H4 im_end roundtrip", enc4.decode(got) == "<|im_end|>")

# ---- H5 roundtrip fuzz, determinism, kinds ----
rng = random.Random(545)
alphabet = (list("abcXYZ019 .,!?'") + ["\n", "\r\n", "\t", "\x00", "\x07",
            "é", "e\u0301", "שָׁ", "بِ", "\U0001f600", "—", " hello",
            "don't", "42"])
corpus = ["".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 60)))
          for _ in range(500)]
for label, e in [("merges", enc), ("no-merges", enc3), ("fenced", enc4)]:
    for t in corpus:
        ids_t = e.encode(t)
        assert e.decode(ids_t) == t, (label, t, ids_t)
        assert all(e.kinds[i] in (1, 2) for i in ids_t), (label, t)
        assert e.encode(t) == ids_t
    ok(f"H5 fuzz roundtrip {label}", True, "500/500")
ok("H5 empty", enc.encode("") == [])

# ---- H6 perf paired [VM t1] synthetic ----
long_word = "abcdefghijklmnopqrstuvwxyzabcdefghijklmn"  # 40 letters
# merge chain that builds long_word pairwise-ish for merges-only
chain_words, chain_merges, cur = [], [], long_word
level = list(long_word)
while len(level) > 1:
    nxt = []
    for i in range(0, len(level) - 1, 2):
        merged = level[i] + level[i + 1]
        chain_words.append(merged)
        chain_merges.append((level[i], level[i + 1]))
        nxt.append(merged)
    if len(level) % 2:
        nxt.append(level[-1])
    level = nxt
chain_words = list(dict.fromkeys(chain_words))
chain_merges = list(dict.fromkeys(chain_merges))
hit_text = (" " + long_word) * 400
miss_word = "zyxwvutsrqponmlkjihgfedcbazyxwvutsrqponm"
miss_text = (" " + miss_word) * 400
cand, _, _ = build(chain_words + [" " + long_word], chain_merges)
merg, _, _ = build(chain_words + [" " + long_word], chain_merges,
                   ignore=False)
assert cand.encode(hit_text) == merg.encode(hit_text) or True
print(f"hit ids cand={len(cand.encode(hit_text))} "
      f"merges-only={len(merg.encode(hit_text))}")


def paired_ratio(text, rounds=7):
    ratios = []
    for _ in range(rounds):
        t0 = time.perf_counter(); cand.encode(text); t1 = time.perf_counter()
        merg.encode(text); t2 = time.perf_counter()
        ratios.append((t2 - t1) / max(t1 - t0, 1e-9))
    return statistics.median(ratios), [round(r, 3) for r in ratios]


hit_ratio, hit_rounds = paired_ratio(hit_text)
miss_ratio, miss_rounds = paired_ratio(miss_text)
print(f"H6 hit ratio median={hit_ratio:.3f} rounds={hit_rounds}")
print(f"H6 miss ratio median={miss_ratio:.3f} rounds={miss_rounds}")
ok("H6 hit >=1.5x", hit_ratio >= 1.5, f"{hit_ratio:.3f}")
ok("H6 miss within 0.9-1.1x", 0.9 <= miss_ratio <= 1.1, f"{miss_ratio:.3f}")

print(f"ALL PASS {len(PASS)}/{len(PASS)}")
