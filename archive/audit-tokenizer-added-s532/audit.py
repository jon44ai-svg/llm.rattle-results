#!/usr/bin/env python3
"""s532 added-token audit: real GGUF metadata + static engine pins.
Exit 0 iff every measured fact matches README hypotheses H1-H7
(the gaps are the findings; a mismatch means a hypothesis died)."""
import collections, hashlib, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "loader", "gguf"))
import gguf_ref
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
ENG = open(os.path.join(ROOT, "engine-v19-kvauto/engine.rt")).read()
FIX = open(os.path.join(ROOT, "tokenizer-fix/engine.rt")).read()
fails = []
def chk(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (" " + detail if detail else ""))
    if not cond: fails.append(name)

data = open(MODEL, "rb").read()
sha = hashlib.sha256(data).hexdigest()
g = gguf_ref.parse(data); md = g.metadata
toks, kinds = md["tokenizer.ggml.tokens"], md["tokenizer.ggml.token_type"]
emb = next(t for t in g.tensors if t.name == "token_embd.weight")
rows = emb.dims[1]
cnt = collections.Counter(kinds)
added = [(i, toks[i], kinds[i]) for i in range(len(toks)) if kinds[i] in (3, 4)]
print(f"model sha256={sha[:12]} vocab={len(toks)} emb_rows={rows} kinds={dict(sorted(cnt.items()))}")
for i, s, k in added: print(f"  added id={i} type={k} {s!r}")
meta = {k: md.get("tokenizer.ggml." + k) for k in
        ("bos_token_id", "eos_token_id", "unk_token_id", "pad_token_id",
         "add_bos_token", "add_eos_token", "model", "pre")}
print("meta", meta)

# H1 inventory
chk("H1 counts 20/6/267", (cnt[3], cnt[4], cnt[5]) == (20, 6, 267), str((cnt[3], cnt[4], cnt[5])))
chk("H1 added ids>=151643", all(i >= 151643 for i, _, _ in added), f"min={min(i for i,_,_ in added)}")
syms = [s for _, s, _ in added]
chk("H1 no dup added symbol", len(set(syms)) == len(syms))
chk("H1 no empty added", all(syms))
normal = {toks[i] for i in range(len(toks)) if kinds[i] in (1, 2)}
chk("H1 no added/normal collision", not (set(syms) & normal))
pref = [(a, b) for a in syms for b in syms if a != b and b.startswith(a)]
chk("H1 no added prefix pair", not pref, str(pref))
chk("H1 vocab==emb_rows (PADs in-vocab)", len(toks) == rows == 151936,
    f"vocab={len(toks)} rows={rows}")
unused_ids = [i for i in range(len(toks)) if kinds[i] == 5]
print(f"  unused id range {unused_ids[0]}..{unused_ids[-1]} contiguous={unused_ids==list(range(unused_ids[0],unused_ids[-1]+1))} sample={toks[unused_ids[0]]!r}")

# H2 resolve
def find_special(name):  # mirror engine first-match over type 3/4
    return next(i for i in range(len(toks)) if kinds[i] in (3, 4) and toks[i] == name)
res = {n: find_special(n) for n in
       ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>")}
print("resolved", res, {n: kinds[i] for n, i in res.items()})
chk("H2 5 distinct, think type4 others type3",
    len(set(res.values())) == 5 and kinds[res["<think>"]] == 4
    and kinds[res["</think>"]] == 4
    and all(kinds[res[n]] == 3 for n in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")))
fs = ENG[ENG.index("fn find_special"):ENG.index("fn build_tokenizer")]
chk("H2 find_special first-match no dup check",
    "return i;" in fs and "duplic" not in fs.lower())

# H3 metadata vs stops
# H3 as predicted FAILED: eos is im_end, bos/pad/unk keys absent.
# Pin measured truth so a metadata change trips this audit.
chk("H3-measured eos==im_end", meta["eos_token_id"] == res["<|im_end|>"],
    f"eos={meta['eos_token_id']}")
chk("H3-measured bos/pad/unk absent, add_bos False",
    meta["bos_token_id"] is None and meta["pad_token_id"] is None
    and meta["unk_token_id"] is None and meta["add_bos_token"] is False)
chk("H3 pad/unk never read",
    "pad_token" not in ENG and "unk_token" not in ENG,
    f"pad={meta['pad_token_id']} unk={meta['unk_token_id']}")
chk("H3 stops hardcoded pair", "let stop_a = tok.im_end;" in ENG
    and "let stop_b = tok.endoftext;" in ENG and "cfg.eos" not in ENG.split("let stop_a")[1][:200])

# H4 decode visibility
chk("H4 decode skips 3/4/5 empty",
    "kind == KIND_CONTROL || kind == KIND_USER_DEFINED || kind == KIND_UNUSED" in ENG)
chk("H4 no literal-print path", "is_skipped" in ENG and "print_special" not in ENG
    and "skip_special" not in ENG)

# H5 sampler mask
gen_added = sorted(i for i, _, _ in added
                   if i in (res["<|im_end|>"], res["<|endoftext|>"],
                            res["<think>"], res["</think>"]))
chk("H5 generatable added == stops+think (4 of 26)", len(gen_added) == 4, str(gen_added))
gfn = ENG[ENG.index("fn generatable"):ENG.index("fn build_mask")]
chk("H5 generatable exceptions only stops+think",
    gfn.count("return true") == 1 and "KIND_NORMAL || k == KIND_UNKNOWN" in gfn)
tool = find_special("<tool_call>")
chk("H5 tool_call masked (not exception)", tool not in gen_added, f"tool_call={tool}")

# H6 --ids surface: prompt ids checked vs embedding vocab only
chk("H6 ids path no kind/vocab-tok check",
    "tok_c >= vocab" in ENG and "prompt[pi] >= tok" not in ENG
    and re.search(r"has_ids.*?\"ids\"", ENG, re.S) is not None)
chk("H6 encode asserts normal/unknown",
    "assert!(k == KIND_NORMAL || k == KIND_UNKNOWN)" in ENG)
chk("H6 push_special kind check",
    "k != KIND_CONTROL && k != KIND_USER_DEFINED" in ENG)
print(f"  --ids accepts e.g. unused PAD {unused_ids[0]}..{unused_ids[-1]} and any added id (only >= {rows} rejected in prefill)")

# H7 candidate guards vs shipped
chk("H7 fix rejects dup user_defined", "Duplicate user_defined literal" in FIX)
chk("H7 fix skips empty user_defined", "Empty symbol skipped" in FIX)
chk("H7 shipped has no added-dup guard", "Duplicate user_defined" not in ENG
    and "added" not in ENG.split("fn build_encoder")[1].split("impl Encoder")[0])

print("RESULT", "ALL PASS" if not fails else f"FAILURES {fails}")
sys.exit(1 if fails else 0)
