#!/usr/bin/env python3
"""s163: decode tok/s vs context length, engine-v17 [VM t1].

Prompt = engine-v17/ids_pp128.txt pattern repeated/truncated to ctx
tokens; greedy gen (default 32). Each run is a fresh process pinned
taskset -c 3. Parses the engine `timing`/`rss` lines and hashes the
generated ids (gen_sha, first 12 hex of sha256 of csv) so repeats can
be checked bit-consistent. Prefill cost is reported, not hidden:
decode_tok_s is the engine's own decode-only rate.
"""
import argparse, hashlib, os, re, statistics, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.environ.get("ENGINE", os.path.expanduser("~/workspace/llm.rattle-build/engine_v17"))
MODEL = os.environ.get("MODEL", os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf"))
PATTERN = [int(x) for x in open(os.path.join(ROOT, "engine-v17/ids_pp128.txt")).read().split()]

def prompt_ids(ctx):
    return [PATTERN[i % len(PATTERN)] for i in range(ctx)]

def run_once(ctx, gen, cpu):
    ids = ",".join(map(str, prompt_ids(ctx)))
    cmd = ["taskset", "-c", str(cpu), ENGINE, MODEL, "--ids", ids,
           "--gen", str(gen), "--prefill", "repack", "--chunk", "128"]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    out = p.stdout
    if p.returncode != 0:
        print(out[-2000:], p.stderr[-2000:], file=sys.stderr)
        raise SystemExit(f"engine failed ctx={ctx} rc={p.returncode}")
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) prefill_tok_s=([\d.]+) "
                  r"decode_steps=(\d+) decode_s=([\d.]+) decode_tok_s=([\d.]+)", out)
    rss = re.findall(r"rss stage=(\w+) rss_kb=(\d+) hwm_kb=(\d+)", out)
    gen_ids = [int(x) for x in re.findall(r"^gen \d+ (\d+)$", out, re.M)]
    text = re.search(r"text_begin\n(.*?)\ntext_end", out, re.S)
    return dict(ctx=ctx, wall_s=wall, prefill_s=float(m.group(2)),
                prefill_tok_s=float(m.group(3)), decode_steps=int(m.group(4)),
                decode_s=float(m.group(5)), decode_tok_s=float(m.group(6)),
                gen_n=len(gen_ids),
                gen_sha=hashlib.sha256(",".join(map(str, gen_ids)).encode()).hexdigest()[:12],
                rss_end_kb=int(rss[-1][1]), hwm_kb=max(int(r[2]) for r in rss),
                text=(text.group(1)[:80] if text else ""),
                loadavg=os.getloadavg()[0])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", default="128,1024,4096,8192")
    ap.add_argument("--reps", default="5,3,3,1", help="per-ctx reps, aligned with --ctx")
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--cpu", type=int, default=3)
    a = ap.parse_args()
    ctxs = [int(x) for x in a.ctx.split(",")]
    reps = [int(x) for x in a.reps.split(",")]
    assert len(ctxs) == len(reps)
    print(f"# engine={ENGINE} model={MODEL} gen={a.gen} cpu={a.cpu} [VM t1]")
    for ctx, n in zip(ctxs, reps):
        rows = []
        for r in range(n):
            row = run_once(ctx, a.gen, a.cpu)
            rows.append(row)
            print(f"ctx={ctx} rep={r} prefill_s={row['prefill_s']:.2f} "
                  f"prefill_tok_s={row['prefill_tok_s']:.2f} decode_steps={row['decode_steps']} "
                  f"decode_tok_s={row['decode_tok_s']:.2f} gen_n={row['gen_n']} "
                  f"gen_sha={row['gen_sha']} rss_end_kb={row['rss_end_kb']} hwm_kb={row['hwm_kb']} "
                  f"wall_s={row['wall_s']:.2f} loadavg={row['loadavg']:.2f} [VM t1]", flush=True)
        shas = {r["gen_sha"] for r in rows}
        med = statistics.median(r["decode_tok_s"] for r in rows)
        print(f"SUMMARY ctx={ctx} reps={n} decode_tok_s_median={med:.2f} "
              f"range=[{min(r['decode_tok_s'] for r in rows):.2f},"
              f"{max(r['decode_tok_s'] for r in rows):.2f}] "
              f"prefill_s_median={statistics.median(r['prefill_s'] for r in rows):.2f} "
              f"gen_sha_consistent={len(shas) == 1} gen_sha={rows[0]['gen_sha']} "
              f"text={rows[0]['text']!r} [VM t1]", flush=True)

if __name__ == "__main__":
    main()
