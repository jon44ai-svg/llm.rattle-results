#!/usr/bin/env python3
"""s435: id-for-id golden vs llama.cpp llama-tokenize (b13368).

Corpus = s275 prep: CURATED (78) + fuzz_corpus(Random(207), 500).
Mode A --no-parse-special is the gate (our encode never parses
specials); mode B default parse-special is diagnostic. Writes
golden.jsonl (mode A {id, ids}, golden_prep --compare format) and
results.json (counts + every mismatch with both id lists).
Exit 0 iff mode A exact on all rows."""
import ast, concurrent.futures as cf, hashlib, json, os, random, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "loader", "gguf"))
sys.path.insert(0, os.path.join(ROOT, "tokenizer", "encode"))
sys.path.insert(0, os.path.join(ROOT, "fuzz-tokenizer"))
import gguf_ref
from reference import ReferenceEncoder
from fuzz_roundtrip import CURATED, fuzz_corpus, MODEL_SHA

MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
BIN = os.path.expanduser(
    "~/workspace/tools/llama.cpp-prebuilt/llama-b13368/llama-tokenize")
CHATML = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. "
          "You are a helpful assistant.<|im_end|>\n"
          "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n"
          "<|im_start|>assistant\n<think>\n\n</think>\n\n")
CHATML_EXPECTED = [151644, 8948, 198, 2610, 525, 1207, 16948, 11, 3465,
                   553, 54364, 14817, 13, 1446, 525, 264, 10950, 17847,
                   13, 151645, 198, 151644, 872, 198, 3838, 374, 279,
                   6722, 315, 9625, 30, 151645, 198, 151644, 77091, 198,
                   151667, 271, 151668, 271]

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
    data = open(MODEL, "rb").read()
    assert hashlib.sha256(data).hexdigest() == MODEL_SHA, "model sha mismatch"
    g = gguf_ref.parse(data)
    enc = ReferenceEncoder(
        g.metadata["tokenizer.ggml.tokens"],
        g.metadata["tokenizer.ggml.token_type"],
        [tuple(m.split(" ")) for m in g.metadata["tokenizer.ggml.merges"]])
    texts = ([("curated", t) for t in CURATED]
             + [("fuzz207", t) for t in fuzz_corpus(random.Random(207), 500)])
    ours = [enc.encode(t) for _, t in texts]
    jobs = [(i, mode) for i in range(len(texts)) for mode in ("A", "B")]
    ref = {}
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(ref_ids, texts[i][1], mode == "B"): (i, mode)
                for i, mode in jobs}
        for f in cf.as_completed(futs):
            ref[futs[f]] = f.result()
    out = {"rows": len(texts), "curated": len(CURATED),
           "model_sha256": MODEL_SHA, "reference": "llama-tokenize b13368"}
    for mode in ("A", "B"):
        bad = [i for i in range(len(texts)) if ref[(i, mode)] != ours[i]]
        out[f"mode{mode}"] = {
            "exact": len(texts) - len(bad), "mismatch_ids": bad,
            "mismatches": [{"id": i, "source": texts[i][0],
                            "text_repr": repr(texts[i][1])[:200],
                            "our_ids": ours[i], "ref_ids": ref[(i, mode)]}
                           for i in bad]}
    chat_ref = ref_ids(CHATML, True)
    out["chatml"] = {"ref_ids": chat_ref, "expected": CHATML_EXPECTED,
                     "ref_eq_expected": chat_ref == CHATML_EXPECTED,
                     "our_encode_ids": enc.encode(CHATML),
                     "our_eq_ref": enc.encode(CHATML) == chat_ref}
    with open(os.path.join(HERE, "golden.jsonl"), "w") as fh:
        for i in range(len(texts)):
            fh.write(json.dumps({"id": i, "ids": ref[(i, "A")]}) + "\n")
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    print(f"modeA exact {out['modeA']['exact']}/{len(texts)} "
          f"mismatches={out['modeA']['mismatch_ids']}")
    print(f"modeB exact {out['modeB']['exact']}/{len(texts)} "
          f"mismatches={out['modeB']['mismatch_ids']}")
    print(f"chatml ref==expected {out['chatml']['ref_eq_expected']} "
          f"ours==ref {out['chatml']['our_eq_ref']}")
    return 0 if not out["modeA"]["mismatch_ids"] else 1

if __name__ == "__main__":
    sys.exit(main())
