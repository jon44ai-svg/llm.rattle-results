#!/usr/bin/env python3
"""s517: tokenizer golden EXPANSION vs llama.cpp llama-tokenize b13368.

Expansion of s435 `tokenizer-golden/` (578 rows: 78 curated + 500
fuzz seed 207). New texts only, except the 3 control literals s435
already had, repeated to complete the all-20 set (overlap asserted
to be exactly those 3): scripts s435 never touched (Thai/Indic/Georgian/
...), every Unicode White_Space codepoint between letters, format/
bidi controls, other digit systems, combining/emoji sequences,
structured text, ALL 20 control literals + all 6 user_defined
literals (alone/embedded/partial/case/nested) + unused PAD literals,
plus 300 seeded fuzz (seed 517, different generators).

Ours: shipped `tokenizer/encode/reference.py` ReferenceEncoder
(never parses specials from text). Reference: prebuilt
llama-tokenize b13368, Qwen3-0.6B-Q4_K_M.gguf (sha asserted),
exact bytes on stdin, `--ids --no-bos --no-escape`.
Mode A `--no-parse-special` on every row is the gate; mode B
(parse-special) only on the specials subset, diagnostic.

Known semantics (s435/s456): llama.cpp parses user_defined
(type 4) literals even in mode A; ours encodes them as ordinary
bytes. So the gate here is not "all exact": exit 0 iff the
mode-A mismatch set is EXACTLY the rows containing a user_defined
literal, mode-B (specials subset) mismatches are exactly rows
containing a control or user_defined literal, our roundtrip is
exact, and we emit no special/unused id. Any other mismatch is a
new divergence and exits 1.
"""
import ast, concurrent.futures as cf, hashlib, json, os, random
import subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "loader", "gguf"))
sys.path.insert(0, os.path.join(ROOT, "tokenizer", "encode"))
sys.path.insert(0, os.path.join(ROOT, "fuzz-tokenizer"))
import gguf_ref
from reference import ReferenceEncoder, WHITE_SPACE
from fuzz_roundtrip import CURATED as S435_CURATED, fuzz_corpus, MODEL_SHA

MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
BIN = os.path.expanduser(
    "~/workspace/tools/llama.cpp-prebuilt/llama-b13368/llama-tokenize")

CONTROL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>",
           "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>",
           "<|box_end|>", "<|quad_start|>", "<|quad_end|>",
           "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
           "<|image_pad|>", "<|video_pad|>", "<|fim_prefix|>",
           "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
           "<|repo_name|>", "<|file_sep|>"]
USER_DEFINED = ["<tool_call>", "</tool_call>", "<tool_response>",
                "</tool_response>", "<think>", "</think>"]

SCRIPTS = [
    "สวัสดีชาวโลก นี่คือการทดสอบ",            # Thai, no word spaces
    "ภาษาไทยไม่มีช่องว่างระหว่างคำ",
    "नमस्ते दुनिया, यह एक परीक्षण है",          # Devanagari
    "क्षत्रिय ज्ञानी त्रिशूल",                  # conjuncts
    "আসসালামু আলাইকুম, কেমন আছেন?",          # Bengali
    "வணக்கம் உலகம், எப்படி இருக்கீங்க?",       # Tamil
    "హలో ప్రపంచం, మీరు ఎలా ఉన్నారు?",          # Telugu
    "ಹಲೋ ವಿಶ್ವ, ನೀವು ಹೇಗಿದ್ದೀರಿ?",               # Kannada
    "ഹലോ ലോകം, സുഖമാണോ?",                    # Malayalam
    "નમસ્તે દુનિયા, કેમ છો?",                   # Gujarati
    "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ ਦੁਨਿਆ",                      # Gurmukhi
    "ନମସ୍କାର ବିଶ୍ୱ",                            # Oriya
    "ආයුබෝවන් ලෝකය",                            # Sinhala
    "မင်္ဂလာပါ ကမ္ဘာလောက",                       # Myanmar
    "សួស្តីពិភពលោក",                            # Khmer
    "ສະບາຍດີໂລກ",                                # Lao
    "བཀྲ་ཤིས་བདེ་ལེགས།",                          # Tibetan
    "გამარჯობა მსოფლიო",                        # Georgian
    "բարև աշխարհ",                              # Armenian
    "ሰላም ዓለም",                                 # Ethiopic
    "ᎣᏏᏲ ᎡᎶᎯ",                                 # Cherokee
    "ᠰᠠᠶᠨ ᠪᠠᠶᠨᠠ ᠤᠤ",                            # Mongolian
    "繁體中文測試，簡體中文测试",                  # Han trad+simp
    "ｶﾀｶﾅ ﾊﾝｶｸ ｱｲｳｴｵ",                          # halfwidth kana
    "한국어 자모",                            # Hangul jamo decomposed
    "ﷺ ﷲ ﻻ إله إلا الله",                       # Arabic presentation forms
    "می‌خواهم کتاب‌ها را بخوانم",               # Persian ZWNJ
    "שלום־עולם מקף־עברי",                        # Hebrew maqaf
    "a\u202eBC\u202cD \u2066isolate\u2069 end",  # bidi embed/isolate
    "\u200fRTL mark\u200e LTR mark",             # RLM/LRM
    "हिन्दी English मिश्रित mixed पाठ 123",
    "日本語とEnglishと中文の混合テキストです",
    "한국어English中文日本語혼합",
    "Ω≈ç√∫˜µ≤≥÷", "∀x∈ℝ: x²≥0 ∧ ¬(x<0)",
    "①②③ ⑴⑵⑶ ⒜⒝⒞ ⓐⓑⓒ",
]
NUMBERS = [
    "٠١٢٣٤٥٦٧٨٩", "०१२३४५६७८९", "০১২৩৪৫৬৭৮৯", "๑๒๓๔๕๖๗๘๙",
    "𝟏𝟐𝟑 𝟙𝟚𝟛 𝟭𝟮𝟯", "Ⅻ ⅻ Ⅳ ⅳ", "↉ ⅓ ⅔ ⅛ ⅜ ⅝ ⅞",
    "2026-12-28T04:48:19+02:00", "28/12/2026 04:48",
    "192.168.1.1:8080", "v19.2.3-beta.1+build.517",
    "0b1010_1111 0o777 0xdead_beef", "1_000_000.000_001",
    "6.02214076e23 1.602176634e-19", "-0.0 +0.00 .5 5.",
    "100% 50‰ 25‱", "$1,234.56 €1.234,56 ₪4,321",
    "3rd 21st 42nd 100th", "a1b2c3 1a2b3c x9y8",
    "123456789012345678901234567890",
    "١٢٣٤٥٦٧٨٩٠١٢٣٤٥٦٧٨٩٠",
    "²⁰²⁶ ₂₀₂₆ x²+y²=z² H₂O CO₂",
    "⅞″ ½′ 3′6″", "№ 517 §12 ¶3 †‡",
]
FORMAT = [f"a{chr(cp)}b" for cp in sorted(WHITE_SPACE)] + [
    "a\u200bb", "a\u2060b", "\ufeffBOM start", "mid\ufeffword",
    "soft\u00adhyphen", "a\ufffdb", "a\u034fb", "a\u061cb",
    "word\u2028line\u2029para", "nel\u0085next",
    "x\u200dy \u200c z", "\t \u00a0 \u2003 mixed trailing \u2003 ",
]
COMBINING_EMOJI = [
    "a\u0301\u0302\u0303\u0304 stacked", "o\u0308\u0301",
    "क\u093f क\u0940 क\u0941 क\u0942 क\u0947 क\u0948 क\u094b क\u094c",
    "1\ufe0f\u20e3 2\ufe0f\u20e3 #\ufe0f\u20e3 *\ufe0f\u20e3",
    "👩🏽‍🚀 👨🏿‍💻 🧑‍🧑‍🧒‍🧒", "🏴󠁧󠁢󠁥󠁮󠁧󠁿 🏴󠁳󠁣󠁴󠁸󠁿",  # subdivision flags (tag chars)
    "☀︎ ☀️ ♀︎ ♀️ ⚧︎", "❤︎ ❤️ 🫠🫡🫥", "🩷🩵🩶",
    "👁️‍🗨️ 🏳️‍⚧️ 🏴‍☠️", "🧑🏽‍🤝‍🧑🏻",
    "é e\u0301 É E\u0301", "Å A\u030a Å",
    "ﬀ ﬁ ﬂ ﬃ ﬄ ﬅ ﬆ", "Ǆ ǅ ǆ Ǉ ǈ ǉ",
    "ﬀect ﬁle ﬂow", "ﬀ" * 40,
    "😀" * 3 + "a" + "😀" * 3, "a" * 31 + " " + "a" * 31,
    "\U0001f600\U0001f601\U0001f602",
    "𐍈𐌰𐌹𐌻𐍃", "𐌰𐌱𐌲𐌳", "𝔄𝔅ℭ𝔇𝔈𝔉", "𝒜ℬ𝒞𝒟",
]
STRUCTURED = [
    "# Title\n\n- item one\n- item **two**\n\n```python\nprint('hi')\n```\n",
    "| a | b |\n|---|---|\n| 1 | 2 |\n",
    "\\\\frac{-b \\\\pm \\\\sqrt{b^2-4ac}}{2a}",
    "^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}$",
    "ls -la ~/workspace | grep -E 's51[0-9]' && echo done",
    "aGVsbG8gd29ybGQhIFRoaXMgaXMgYmFzZTY0Lg==",
    "550e8400-e29b-41d4-a716-446655440000",
    "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
    "<div class=\"x\" data-id='517'>text &amp; more</div>",
    "{\"a\":[1,2,{\"b\":\"c\\\\nd\"}],\"e\":null}",
    "key=value; other='quoted value'; third=\"dq\"",
    "TODO(s517): fix — FIXME: later; NOTE: see §4a",
    "snake_case SCREAMING_SNAKE kebab-case dot.case",
    "don't-stop believin' 'cause it's o'clock",
    "DON'T CAN'T WE'LL I'M IT'S", "Don'T CaN'T We'Ll",
    "it’s curly ’s ’t ’re ’ve ’m ’ll ’d",
    "l'homme d'accord qu'il", "rock'n'roll 'n' 'tis",
    "''\"\"``~~^^**__--==++",
    "a...b?!c!?d…e", "wait... what?! really!?",
]
SPECIALS = (
    USER_DEFINED[:]                                   # each alone
    + [f"a{u}b" for u in USER_DEFINED]                # embedded
    + ["<think></think>", "<think>\n\n</think>\n\n",
       "<tool_call>{\"name\":\"f\"}</tool_call>",
       "<tool_response>ok</tool_response> done",
       "x <think> y", "<think><think>nested</think></think>",
       "<<think>>", "<think>>", "<<think>",
       "<Think>case</Think>", "<THINK>upper</THINK>",
       "<think", "think>", "<thin>", "<think >", "< think>",
       "</ think>", "<tool_call", "tool_call>",
       "a<think>b</think>c<tool_call>d</tool_call>e"]
    + CONTROL[:]                                      # each alone
    + ["a<|im_end|>b", "<|fim_prefix|>code<|fim_suffix|>",
       "<|vision_start|><|image_pad|><|vision_end|>",
       "<|im_start|>user\nhi<|im_end|>",
       "<|IM_END|> case", "<|im_end", "im_end|>"]
    + ["[PAD151669]", "[PAD151935]", "a[PAD151700]b", "[PAD0]"]
)

def fuzz517(rng, n=300):
    out = []
    blocks = [(0x0E00, 0x0E80), (0x0900, 0x0980), (0x10A0, 0x1200),
              (0x0530, 0x0590), (0x1200, 0x1380), (0x1780, 0x1800),
              (0x1000, 0x10A0), (0x0F00, 0x0FC0), (0x3040, 0x30A0),
              (0xAC00, 0xAC80), (0x0400, 0x0500), (0x0370, 0x0400),
              (0x1F600, 0x1F650), (0x2000, 0x2070), (0x2100, 0x2150)]
    frags = ["<", ">", "|", "think", "/think", "tool_call", "im_end",
             "<|", "|>", "<think", "think>", " ", "a", "1", "\n",
             "[PAD", "]", "151669"]
    for _ in range(n):
        kind = rng.randrange(5)
        if kind == 0:      # script-block soup
            lo, hi = rng.choice(blocks)
            s = "".join(chr(rng.randrange(lo, hi))
                        for _ in range(rng.randrange(1, 50)))
        elif kind == 1:    # digit/punct soup
            s = "".join(rng.choice("0123456789.,:;+-eExX_%$€₪/\\")
                        for _ in range(rng.randrange(1, 60)))
        elif kind == 2:    # whitespace/format soup
            pool = [chr(cp) for cp in sorted(WHITE_SPACE)] + \
                   ["\u200b", "\u2060", "\ufeff", "\u00ad", "a", "1", "."]
            s = "".join(rng.choice(pool) for _ in range(rng.randrange(1, 40)))
        elif kind == 3:    # special-fragment soup
            s = "".join(rng.choice(frags) for _ in range(rng.randrange(1, 14)))
        else:              # mixed words, new separators
            words = ["สวัสดี", "नमस्ते", "გამარჯობა", "token", "517",
                     "don't", "🧑🏽‍💻", "café", "x_y", "१२३"]
            seps = ["\u00a0", "\u2003", "\u2028", "—", "·", "|", "\t\t", ""]
            s = rng.choice(seps).join(rng.choice(words)
                                      for _ in range(rng.randrange(1, 12)))
        out.append(s)
    return out

def corpus():
    rows = []
    for cat, texts in [("scripts", SCRIPTS), ("numbers", NUMBERS),
                       ("format", FORMAT),
                       ("combining_emoji", COMBINING_EMOJI),
                       ("structured", STRUCTURED),
                       ("specials", SPECIALS)]:
        rows += [(cat, t) for t in texts]
    rows += [("fuzz517", t) for t in fuzz517(random.Random(517), 300)]
    s435 = set(S435_CURATED) | set(fuzz_corpus(random.Random(207), 500))
    seen, out = set(), []
    for cat, t in rows:  # dedupe; fuzz must not re-tread s435 texts
        if t in seen or (cat == "fuzz517" and t in s435):
            continue
        seen.add(t); out.append((cat, t))
    return out

def ref_ids(text, parse_special):
    cmd = [BIN, "-m", MODEL, "--stdin", "--ids", "--no-bos", "--no-escape"]
    if not parse_special:
        cmd.append("--no-parse-special")
    p = subprocess.run(cmd, input=text.encode(), capture_output=True,
                       timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"rc={p.returncode} {p.stderr.decode()[-400:]}")
    return ast.literal_eval(p.stdout.decode().strip())

def main():
    if "--counts" in sys.argv:   # corpus enumeration only, no tokenization
        rows = corpus()
        from collections import Counter
        print(Counter(c for c, _ in rows), "total", len(rows))
        print("user_defined-literal rows",
              sum(any(u in t for u in USER_DEFINED) for _, t in rows))
        print("specials rows", sum(c == "specials" for c, _ in rows))
        s435 = set(S435_CURATED) | set(fuzz_corpus(random.Random(207), 500))
        print("overlap with s435", sum(t in s435 for _, t in rows),
              "dupes in corpus", len(rows) - len({t for _, t in rows}))
        return 0
    data = open(MODEL, "rb").read()
    assert hashlib.sha256(data).hexdigest() == MODEL_SHA, "model sha mismatch"
    g = gguf_ref.parse(data)
    tokens = g.metadata["tokenizer.ggml.tokens"]
    types = g.metadata["tokenizer.ggml.token_type"]
    enc = ReferenceEncoder(
        tokens, types,
        [tuple(m.split(" ")) for m in g.metadata["tokenizer.ggml.merges"]])
    # vocab sanity: literal lists match GGUF type-3/4 tokens exactly
    assert CONTROL == [tokens[i] for i, t in enumerate(types) if t == 3]
    assert USER_DEFINED == [tokens[i] for i, t in enumerate(types) if t == 4]
    rows = corpus()
    s435 = set(S435_CURATED) | set(fuzz_corpus(random.Random(207), 500))
    overlap = [i for i, (_, t) in enumerate(rows) if t in s435]
    ours = [enc.encode(t) for _, t in rows]
    roundtrip_bad = [i for i, (_, t) in enumerate(rows)
                     if enc.decode_bytes(ours[i]) != t.encode()]
    special_ours = [i for i in range(len(rows))
                    if any(types[x] not in (1, 2) for x in ours[i])]
    jobs = [(i, "A") for i in range(len(rows))] + \
           [(i, "B") for i, (c, _) in enumerate(rows) if c == "specials"]
    ref = {}
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(ref_ids, rows[i][1], mode == "B"): (i, mode)
                for i, mode in jobs}
        for f in cf.as_completed(futs):
            ref[futs[f]] = f.result()
    def has(text, lits):
        return [u for u in lits if u in text]
    pred_a = {i for i, (_, t) in enumerate(rows) if has(t, USER_DEFINED)}
    bad_a = {i for i in range(len(rows)) if ref[(i, "A")] != ours[i]}
    spec_idx = [i for i, (c, _) in enumerate(rows) if c == "specials"]
    pred_b = {i for i in spec_idx
              if has(rows[i][1], CONTROL + USER_DEFINED)}
    bad_b = {i for i in spec_idx if ref[(i, "B")] != ours[i]}
    out = {
        "rows": len(rows), "model_sha256": MODEL_SHA,
        "reference": "llama-tokenize b13368",
        "corpus_sha256": hashlib.sha256(
            "\n".join(t.encode().hex() for _, t in rows).encode()
        ).hexdigest(),
        "overlap_s435": overlap, "roundtrip_bad": roundtrip_bad,
        "special_ids_ours": special_ours,
        "modeA": {"exact": len(rows) - len(bad_a),
                  "mismatch_ids": sorted(bad_a),
                  "predicted_mismatch_ids": sorted(pred_a),
                  "unexpected": sorted(bad_a - pred_a),
                  "missing_predicted": sorted(pred_a - bad_a)},
        "modeB_specials": {"rows": len(spec_idx),
                           "exact": len(spec_idx) - len(bad_b),
                           "mismatch_ids": sorted(bad_b),
                           "predicted_mismatch_ids": sorted(pred_b),
                           "unexpected": sorted(bad_b - pred_b),
                           "missing_predicted": sorted(pred_b - bad_b)},
        "mismatches": [
            {"id": i, "category": rows[i][0],
             "text_repr": repr(rows[i][1])[:200],
             "our_ids": ours[i], "refA_ids": ref[(i, "A")],
             **({"refB_ids": ref[(i, "B")]} if (i, "B") in ref else {})}
            for i in sorted(bad_a | bad_b)],
    }
    with open(os.path.join(HERE, "golden.jsonl"), "w") as fh:
        for i, (cat, t) in enumerate(rows):
            fh.write(json.dumps(
                {"id": i, "category": cat, "text_hex": t.encode().hex(),
                 "our_ids": ours[i], "refA_ids": ref[(i, "A")]}) + "\n")
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False); fh.write("\n")
    print(f"rows {len(rows)} overlap_s435 {len(overlap)} "
          f"roundtrip_bad {len(roundtrip_bad)} special_ours {len(special_ours)}")
    print(f"modeA exact {out['modeA']['exact']}/{len(rows)} "
          f"mismatches={sorted(bad_a)} predicted={sorted(pred_a)}")
    print(f"modeB specials exact {out['modeB_specials']['exact']}/"
          f"{len(spec_idx)} mismatches={sorted(bad_b)} "
          f"predicted={sorted(pred_b)}")
    ok = (len(overlap) == 3 and not roundtrip_bad and not special_ours
          and bad_a == pred_a and bad_b == pred_b)
    print("GATE", "PASS (mismatches exactly the predicted added-token set)"
          if ok else "FAIL (unpredicted divergence)")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
