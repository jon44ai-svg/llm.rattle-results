#!/usr/bin/env python3
"""s426 post-run audit: (1) tokenizer validation against the s169
commit's file contents (README/CLAUDE changed after s169, so current
files cannot reproduce tok_repo_*); (2) brute-force check of
study.draft_tables longest-match choices on every gen/repo-s169
stream position. Writes audit.txt."""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import study

HERE = study.HERE
lines = []
def emit(s=""):
    lines.append(s); print(s)

enc = study.load_encoder()
for raw_name, path, cap in study.VALIDATE:
    cur = open(os.path.join(study.REPO, path), encoding="utf-8").read()[:cap]
    old = subprocess.run(["git", "-C", study.REPO, "show",
                          f"6c629ab:{path}"], capture_output=True,
                         text=True, check=True).stdout[:cap]
    ref, _ = study.parse_stream(os.path.join(study.RAW, f"tok_{raw_name}.txt"))
    emit(f"{raw_name}: current-file exact={enc.encode(cur) == ref} "
         f"s169-commit(6c629ab)-file exact={enc.encode(old) == ref} "
         f"ref_len={len(ref)}")

def brute_longest(seq, L):
    best_len, best_pos = 0, None
    for pos in range(1, L - 1):  # occurrence end, continuation inside ctx
        m = 0
        while (L - m - 1 >= 0 and pos - m >= 0
               and seq[L - m - 1] == seq[pos - m]):
            m += 1
        if m >= 2 and (m > best_len or (m == best_len and pos > best_pos)):
            best_len, best_pos = m, pos
    if best_pos is None:
        return None
    draft = tuple(seq[best_pos + 1:min(best_pos + 8, L)])
    return (best_len, draft) if draft else None

streams = {}
for name in study.GEN:
    p, g = study.parse_stream(os.path.join(study.RAW, f"gen_{name}.txt"))
    if g and g[-1] in (151645, 151643):
        g = g[:-1]
    streams[name] = (p + g, len(p))
for name in study.REPO_S169:
    p, _ = study.parse_stream(os.path.join(study.RAW, f"tok_{name}.txt"))
    streams[name] = (p, 64)

total_bad = 0
for name, (seq, ctx0) in streams.items():
    table = study.draft_tables(seq, ctx0)["longest"]
    bad = sum(1 for L in range(ctx0, len(seq) + 1)
              if table.get(L) != brute_longest(seq, L))
    total_bad += bad
    emit(f"{name}: positions={len(seq) - ctx0 + 1} draft_mismatches={bad}")
emit(f"TOTAL mismatches={total_bad}")

with open(os.path.join(HERE, "audit.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
sys.exit(1 if total_bad else 0)
