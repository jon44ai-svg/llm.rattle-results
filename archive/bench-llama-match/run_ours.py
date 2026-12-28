#!/usr/bin/env python3
"""Generate our greedy-128 artifacts [VM t1] for s165 llama.cpp match.
Raw prompts, temp 0. Parses prompt_ids/gen lines; gen_sha = sha256 of
comma-joined gen ids, first 12 hex (documented here; compare ids directly)."""
import hashlib, json, pathlib, re, subprocess, sys
HERE = pathlib.Path(__file__).parent
ENGINE = pathlib.Path.home()/"workspace/llm.rattle-build/engine_v17"
MODEL = pathlib.Path.home()/"workspace/models/Qwen3-0.6B-Q4_K_M.gguf"
prompts = [l.rstrip("\n") for l in (HERE/"prompts.txt").read_text().splitlines() if l]
out = []
for i, p in enumerate(prompts):
    r = subprocess.run(["taskset","-c","3",str(ENGINE),str(MODEL),
                        "--raw","--prompt",p,"--gen","128","--temp","0"],
                       capture_output=True, text=True, check=True)
    (HERE/f"ours_p{i}.txt").write_text(r.stdout)
    pids = [int(x) for x in re.search(r"^prompt_ids ([\d,]+)$", r.stdout, re.M).group(1).split(",")]
    gen = [int(x) for x in re.findall(r"^gen \d+ (\d+)$", r.stdout, re.M)]
    text = re.search(r"text_begin\n(.*?)\ntext_end", r.stdout, re.S).group(1)
    sha = hashlib.sha256(",".join(map(str,gen)).encode()).hexdigest()[:12]
    out.append(dict(prompt=p, prompt_ids=pids, gen_ids=gen, gen_count=len(gen),
                    gen_sha=sha, text=text))
    print(i, len(pids), len(gen), sha, text[:60].replace("\n"," "))
(HERE/"ours.json").write_text(json.dumps(out, indent=1, ensure_ascii=False)+"\n")
