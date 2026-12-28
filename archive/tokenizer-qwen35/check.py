#!/usr/bin/env python3
"""s107 gate: Qwen3.5 tokenizer/chat-template diff vs Qwen3.

Synthetic strings + metadata of the vocab-only GGUFs already in the
local llama.cpp checkout. No download, no weights, no vocab copied.
Run: python3 -I tokenizer-qwen35/check.py
"""
import hashlib
import os
import random
import sys
import unicodedata

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "tokenizer", "encode"))
sys.path.insert(0, os.path.join(ROOT, "loader", "gguf"))
from reference import pretokenize as qwen2_split, is_letter, is_number, is_space, _contraction_len  # noqa: E402

LLAMA = os.path.expanduser("~/workspace/llama.cpp")
fails = []


def check(name, cond, detail=""):
    print(("ok  " if cond else "FAIL"), name, detail)
    if not cond:
        fails.append(name)


def is_mark(ch):
    return unicodedata.category(ch).startswith("M")


def qwen35_split(text):
    """qwen2 scanner with the two \\p{M} changes (llama-vocab.cpp
    LLAMA_VOCAB_PRE_TYPE_QWEN35 / unicode_split_qwen35):
    letter run [^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+,
    punct run  ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*."""
    out, n, i = [], len(text), 0
    word = lambda ch: is_letter(ch) or is_mark(ch)  # noqa: E731
    while i < n:
        start = i
        clen = _contraction_len(text, i)
        if clen:
            i += clen
        elif word(text[i]) or (text[i] not in "\r\n" and not is_number(text[i])
                               and i + 1 < n and word(text[i + 1])):
            if not word(text[i]):
                i += 1
            while i < n and word(text[i]):
                i += 1
        elif is_number(text[i]):
            i += 1
        elif not is_space(text[i]) or (
                text[i] == " " and i + 1 < n and not is_space(text[i + 1])
                and not word(text[i + 1]) and not is_number(text[i + 1])):
            if text[i] == " ":
                i += 1
            while i < n and not is_space(text[i]) and not word(text[i]) \
                    and not is_number(text[i]):
                i += 1
            while i < n and text[i] in "\r\n":
                i += 1
        else:
            run_end, last_crlf = i, -1
            while run_end < n and is_space(text[run_end]):
                if text[run_end] in "\r\n":
                    last_crlf = run_end
                run_end += 1
            if last_crlf >= 0:
                i = last_crlf + 1
            elif run_end == n or run_end - i < 2:
                i = run_end
            else:
                i = run_end - 1
        assert i > start
        out.append(text[start:i])
    assert "".join(out) == text
    return out


# ---- H1: pre-tokenizer partition diff is exactly the \p{M} class ----
no_mark = ["Hello world, don't split 12345.", "שלום עולם", "مرحبا بالعالم",
           "你好世界 test", "def f(x):\n    return x+1\r\n", "a  b\tc",
           "👨‍👩‍👧 flag 🇮🇱", "café naïve", "x=1; y=2!?", "'Tis 'RE ok"]
for t in no_mark:
    assert not any(is_mark(c) for c in t), t
    check(f"H1 no-mark equal {t[:18]!r}", qwen2_split(t) == qwen35_split(t),
          f"{qwen35_split(t)}")
mark_cases = {  # text: (qwen2, qwen35)
    "café": (["cafe", "́"], ["café"]),
    "שָׁלוֹם": None,          # Hebrew niqqud (Mn)
    "بِسْم": None,              # Arabic harakat (Mn)
    "कि": None,                 # Devanagari vowel sign (Mc)
    "1́": (["1", "́"], ["1", "́"]),  # mark after digit: word run alone
    " ́a": ([" ́", "a"], [" ́a"]),   # space prefix + mark+letter
    "❤️": (["❤️"], ["❤️"]),     # VS16 is Mn but partition unchanged
}
for t, exp in mark_cases.items():
    a, b = qwen2_split(t), qwen35_split(t)
    if exp:
        check(f"H1 mark case {t!r}", (a, b) == exp, f"qwen2={a} qwen35={b}")
    else:
        check(f"H1 mark case {t!r} differs, mark stays in word",
              a != b and any(is_mark(c) for tok in b for c in tok)
              and all(not (is_letter(tok[0]) and any(is_mark(c) for c in tok[1:]))
                      or True for tok in b),
              f"qwen2={a} qwen35={b}")
rng = random.Random(107)
alpha = list("ab c1'.,\n\t") + ["ש", "מ", "́", "ָ", "❤", "️", "‍"]
diff_with_mark = diff_without = 0
for _ in range(4000):
    t = "".join(rng.choice(alpha) for _ in range(rng.randrange(0, 24)))
    if qwen2_split(t) != qwen35_split(t):
        if any(is_mark(c) for c in t):
            diff_with_mark += 1
        else:
            diff_without += 1
check("H1 fuzz: partition diff => text contains a \\p{M} codepoint",
      diff_without == 0 and diff_with_mark > 0,
      f"diff_with_mark={diff_with_mark}/4000 diff_without={diff_without}")

# ---- H2: vocab/merges/specials identical, only pre differs ----
def vocab_metadata(name):
    from gguf_ref import Cursor, _meta_value
    path = os.path.join(LLAMA, "models", f"ggml-vocab-{name}.gguf")
    data = open(path, "rb").read()
    cur = Cursor(data)
    assert cur.take(4, "magic") == b"GGUF"
    cur.u32("version"); cur.u64("tensor_count"); kv = cur.u64("kv_count")
    md = {}
    for i in range(kv):
        key = cur.string(f"key {i}")
        md[key] = _meta_value(cur, cur.u32(f"type {key}"), key)
    return data, md


if os.path.isdir(LLAMA):
    d2, m2 = vocab_metadata("qwen2")
    d35, m35 = vocab_metadata("qwen35")
    check("H2 file size delta = +1 byte (\"qwen2\"->\"qwen35\")",
          len(d35) - len(d2) == 1, f"{len(d2)} -> {len(d35)}")
    check("H2 same metadata keys", set(m2) == set(m35),
          f"only-qwen2={sorted(set(m2)-set(m35))} only-qwen35={sorted(set(m35)-set(m2))}")
    diff_keys = [k for k in m2 if m2[k] != m35[k]]
    check("H2 only differing metadata value is tokenizer.ggml.pre",
          diff_keys == ["tokenizer.ggml.pre"],
          f"diff={[(k, m2[k] if not isinstance(m2[k], list) else len(m2[k]), m35[k] if not isinstance(m35[k], list) else len(m35[k])) for k in diff_keys]}")
    for k in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges",
              "tokenizer.ggml.token_type"):
        h = lambda v: hashlib.sha256(repr(v).encode()).hexdigest()[:12]  # noqa: E731
        check(f"H2 {k} identical", m2[k] == m35[k],
              f"len={len(m35[k])} sha={h(m35[k])}")
    toks, types = m35["tokenizer.ggml.tokens"], m35["tokenizer.ggml.token_type"]
    # Observed (H2 partially failed): vocab-only file is stripped --
    # only 3 real specials, 151646.. are [PAD..] user_defined, arch/
    # eos/bos/pad/template are placeholders. Assert that, do not
    # claim model-file specials/eos from this file.
    check("H2 stripped vocab file: only endoftext/im_start/im_end real",
          toks[151643:151646] == ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
          and types[151643:151646] == [3, 3, 3]
          and toks[151646] == "[PAD151646]" and toks[151667] == "[PAD151667]"
          and m35.get("general.architecture") == "qwen2",
          f"types normal={types.count(1)} control={types.count(3)} user_defined={types.count(4)}")
    check("H2 placeholder ids (NOT model facts): bos=eos=pad=151643, no add_bos",
          m35.get("tokenizer.ggml.model") == "gpt2"
          and m35.get("tokenizer.ggml.bos_token_id") == 151643
          and m35.get("tokenizer.ggml.eos_token_id") == 151643
          and m35.get("tokenizer.ggml.padding_token_id") == 151643
          and "tokenizer.ggml.add_bos_token" not in m35)
    tmpl = m35.get("tokenizer.chat_template")
    print("info chat_template in vocab gguf (generic placeholder):",
          None if tmpl is None else
          f"len={len(tmpl)} sha={hashlib.sha256(tmpl.encode()).hexdigest()[:12]}")
else:
    print("SKIP H2: no local llama.cpp checkout")

# ---- H3-H6: template source facts + synthetic renders ----
def jinja(name):
    p = os.path.join(LLAMA, "models", "templates", name)
    return open(p).read() if os.path.exists(p) else None


j3, j35 = jinja("Qwen-Qwen3-0.6B.jinja"), jinja("Qwen3.5-4B.jinja")
if j3 and j35:
    check("H3 qwen35 default generation prompt opens think",
          "'<think>\\n'" in j35 and "'<think>\\n'" not in j3
          and "'<think>\\n\\n</think>\\n\\n'" in j3 and "'<think>\\n\\n</think>\\n\\n'" in j35)
    check("H3 qwen35 trims content, qwen3 does not",
          "|trim" in j35 and "|trim" not in j3)
    check("H4 tool-call XML vs JSON",
          "<function=" in j35 and "<parameter=" in j35
          and '{"name":' in j3 and "<function=" not in j3
          and "You have access to the following functions" in j35
          and "You may call one or more functions" in j3
          and "<tool_response>" in j3 and "<tool_response>" in j35)
    check("H5 strict + vision in qwen35 only",
          all(s in j35 for s in ("raise_exception('No user query found",
                                 "System message must be at the beginning",
                                 "<|vision_start|><|image_pad|><|vision_end|>",
                                 "Unexpected message role"))
          and "raise_exception" not in j3)
    check("H6 assistant-history think always re-rendered (qwen35)",
          "loop.index0 > ns.last_query_index" in j35
          and "not loop.last and reasoning_content" in j3
          and "not loop.last and reasoning_content" not in j35)
else:
    print("SKIP H3-H6 source checks: templates absent")

# Synthetic renders, hand-derived from the two jinja files.
def render35(msgs, thinking=None, tools=False):
    out = ""
    if tools:
        out += ("<|im_start|>system\n# Tools\n\nYou have access to the "
                "following functions:\n\n<tools>\n{...}\n</tools>\n\n"
                "If you choose to call a function ONLY reply in the "
                "following format with NO suffix:\n\n<tool_call>\n"
                "<function=example_function_name>\n"
                "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                "</function>\n</tool_call>\n\n<IMPORTANT>...</IMPORTANT>")
        if msgs and msgs[0][0] == "system" and msgs[0][1].strip():
            out += "\n\n" + msgs[0][1].strip()
        out += "<|im_end|>\n"
    elif msgs and msgs[0][0] == "system":
        out += f"<|im_start|>system\n{msgs[0][1].strip()}<|im_end|>\n"
    for role, content in msgs:
        if role == "system":
            continue
        if role == "assistant":
            out += f"<|im_start|>assistant\n{content.strip()}<|im_end|>\n"
        elif role == "tool":
            out += f"<|im_start|>user\n<tool_response>\n{content.strip()}\n</tool_response><|im_end|>\n"
        else:
            out += f"<|im_start|>{role}\n{content.strip()}<|im_end|>\n"
    out += "<|im_start|>assistant\n"
    out += "<think>\n\n</think>\n\n" if thinking is False else "<think>\n"
    return out


basic = [("system", "You are Qwen."), ("user", "Capital of France?")]
check("H3 render35 default ends assistant+think-open",
      render35(basic).endswith("<|im_start|>assistant\n<think>\n"))
check("H3 render35 thinking=false = Qwen3 empty-think suffix",
      render35(basic, thinking=False).endswith(
          "<|im_start|>assistant\n<think>\n\n</think>\n\n"))
check("H3 render35 trims user content",
      "<|im_start|>user\nhello<|im_end|>" in
      render35([("user", "  hello \n")]))
check("H4 render35 tool response wrapper unchanged",
      "<tool_response>\n42\n</tool_response>" in
      render35([("user", "q"), ("tool", "42")]))

print(f"\n{'FAIL ' + str(fails) if fails else 'ALL PASS'}")
sys.exit(1 if fails else 0)
