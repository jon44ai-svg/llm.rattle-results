#!/usr/bin/env python3
"""s503: KV long-ctx degradation profile, shipped engine-v19-kvauto [VM t1].

Ladder ctx 128/512/1024/2048 x --kv f32|f16, gen32, orig-drop chunk64,
taskset -c 3, fresh process per run. Round1 ascending ctx, round2 exact
reverse; kv order alternates per ctx (adjacent AB/BA pairs).
Memory gate per run: MemAvailable >= predicted RSS + 256MiB, wait <=240s
sampling 10s, else record blocked and skip. Hypotheses: README.md
(committed before first run)."""
import hashlib, json, os, re, statistics, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WS = os.path.expanduser("~/workspace")
ENGINE = "/tmp/bench6/engine_v19kvauto"
MODEL = os.path.join(WS, "models/Qwen3-0.6B-Q4_K_M.gguf")
PATTERN = [int(x) for x in open(os.path.join(ROOT, "engine-v19-kvauto/ids_pp128.txt")).read().split()]
assert len(PATTERN) == 128
GEN = 32
CTXS = [128, 512, 1024, 2048]
BASE_MIB = 820  # corrected 2026-12-28 after r1: orig-drop base RSS ~817-821MiB
# (ctx128 hwm 872,800KiB f32 / 858,468KiB f16 minus KV), not the 460MiB
# repack-mode base assumed pre-run; see README gate-correction note.
MARGIN_KB = 256 * 1024
WAIT_S = 240

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()

def mem_avail_kb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])
    raise RuntimeError("no MemAvailable")

def predicted_rss_kb(ctx, kv):
    cap = ctx + GEN
    kv_kib_per_tok = 224 if kv == "f32" else 112
    return BASE_MIB * 1024 + kv_kib_per_tok * cap

def gate(ctx, kv):
    need = predicted_rss_kb(ctx, kv) + MARGIN_KB
    samples = []
    t0 = time.time()
    while True:
        avail = mem_avail_kb()
        samples.append({"t_s": round(time.time() - t0, 1), "mem_avail_kb": avail})
        if avail >= need:
            return True, need, samples
        if time.time() - t0 >= WAIT_S:
            return False, need, samples
        print(f"gate wait ctx={ctx} kv={kv} avail={avail} need={need} [VM t1]", flush=True)
        time.sleep(10)

def run_once(ctx, kv, rnd, pos):
    ids = ",".join(str(PATTERN[i % 128]) for i in range(ctx))
    cmd = [ENGINE, MODEL, "--ids", ids, "--gen", str(GEN),
           "--prefill", "orig-drop", "--chunk", "64", "--kv", kv]
    tag = f"r{rnd}p{pos}_ctx{ctx}_{kv}"
    admitted, need, samples = gate(ctx, kv)
    rec = {"tag": tag, "round": rnd, "pos": pos, "ctx": ctx, "kv": kv,
           "gate_need_kb": need, "gate_samples": samples, "admitted": admitted,
           "load_before": open("/proc/loadavg").read().split()[:3],
           "start_ist": time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200))}
    if not admitted:
        print(json.dumps({k: rec[k] for k in ("tag", "admitted", "gate_need_kb")}), flush=True)
        return rec
    out = os.path.join(HERE, f"run_{tag}.txt")
    t0 = time.time()
    with open(out, "w") as f:
        f.write("$ taskset -c 3 " + " ".join("<ids>" if c == ids else c for c in cmd) + "\n")
        f.flush()
        rc = subprocess.run(["taskset", "-c", "3"] + cmd, stdout=f,
                            stderr=subprocess.STDOUT, timeout=1200).returncode
    text = open(out).read()
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) prefill_tok_s=([\d.]+) "
                  r"decode_steps=(\d+) decode_s=([\d.]+) decode_tok_s=([\d.]+)", text)
    gen = [l.split()[2] for l in text.splitlines() if l.startswith("gen ")]
    rss = [int(x) for x in re.findall(r"hwm_kb=(\d+)", text)]
    rec.update(rc=rc, wall_s=round(time.time() - t0, 2),
               pp=float(m.group(3)) if m else None,
               tg=float(m.group(6)) if m else None,
               decode_steps=int(m.group(4)) if m else None,
               gen_n=len(gen),
               gen_sha=hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],
               peak_hwm_kb=max(rss) if rss else None,
               load_after=open("/proc/loadavg").read().split()[:3],
               mem_avail_after_kb=mem_avail_kb())
    print(json.dumps({k: rec.get(k) for k in
          ("tag", "rc", "pp", "tg", "decode_steps", "gen_sha", "peak_hwm_kb", "wall_s")}), flush=True)
    return rec

def main():
    meta = {"start_ist": time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200)),
            "engine": ENGINE, "engine_sha256": sha(ENGINE),
            "model_sha256": sha(MODEL), "gen": GEN, "ctxs": CTXS,
            "loadavg_start": open("/proc/loadavg").read().split()[:3],
            "mem_avail_start_kb": mem_avail_kb()}
    print(json.dumps(meta), flush=True)
    seq1 = []
    for i, ctx in enumerate(CTXS):
        pair = ["f32", "f16"] if i % 2 == 0 else ["f16", "f32"]
        seq1 += [(ctx, kv) for kv in pair]
    seqs = {1: seq1, 2: list(reversed(seq1))}
    runs = []
    import sys
    if "--resume-r2p2" in sys.argv:
        # VM restart killed r2p2 mid-prefill (2026-12-28 ~04:57 IST);
        # prior completed recs are the JSON lines in run.log after meta.
        for line in open(os.path.join(HERE, "run.log")):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if "tag" in rec and rec.get("rc") == 0:
                m = re.match(r"r(\d)p(\d)_ctx(\d+)_(f32|f16)", rec["tag"])
                rec.update(round=int(m.group(1)), pos=int(m.group(2)),
                           ctx=int(m.group(3)), kv=m.group(4), admitted=True)
                rec.setdefault("load_before", ["?", "?", "?"])
                runs.append(rec)
        meta["resumed_from"] = "r2p2 after VM restart; prior runs from run.log"
        print(f"resume: {len(runs)} prior runs loaded", flush=True)
        for pos, (ctx, kv) in enumerate(seqs[2], 1):
            if pos >= 2:
                runs.append(run_once(ctx, kv, 2, pos))
    else:
        for rnd in (1, 2):
            for pos, (ctx, kv) in enumerate(seqs[rnd], 1):
                runs.append(run_once(ctx, kv, rnd, pos))
    meta["end_ist"] = time.strftime("%Y-%m-%dT%H:%M:%S+02:00", time.gmtime(time.time() + 7200))
    meta["loadavg_end"] = open("/proc/loadavg").read().split()[:3]
    meta["mem_avail_end_kb"] = mem_avail_kb()

    ok = [r for r in runs if r.get("rc") == 0 and r.get("tg")]
    lines = [f"[VM t1] s503 runs ok={len(ok)}/{len(runs)} blocked="
             f"{[r['tag'] for r in runs if not r['admitted']]}"]
    def get(ctx, kv, rnd):
        return next((r for r in ok if r["ctx"] == ctx and r["kv"] == kv and r["round"] == rnd), None)
    for ctx in CTXS:
        for kv in ("f32", "f16"):
            rs = [r for r in ok if r["ctx"] == ctx and r["kv"] == kv]
            if rs:
                lines.append(
                    f"[VM t1] ctx={ctx} kv={kv} pp={[r['pp'] for r in rs]} "
                    f"tg={[r['tg'] for r in rs]} tg_median={statistics.median(r['tg'] for r in rs):.2f} "
                    f"pp_median={statistics.median(r['pp'] for r in rs):.2f} "
                    f"hwm_kb={[r['peak_hwm_kb'] for r in rs]} gen_sha={sorted({r['gen_sha'] for r in rs})} "
                    f"steps={[r['decode_steps'] for r in rs]}")
    for ctx in CTXS:
        for metric in ("tg", "pp"):
            paired = []
            for rnd in (1, 2):
                a, b = get(ctx, "f16", rnd), get(ctx, "f32", rnd)
                if a and b:
                    paired.append(round(a[metric] / b[metric], 4))
            if paired:
                lines.append(f"[VM t1] ctx={ctx} paired f16/f32 {metric}={paired} "
                             f"median={statistics.median(paired):.4f}")
        deltas = []
        for rnd in (1, 2):
            a, b = get(ctx, "f16", rnd), get(ctx, "f32", rnd)
            if a and b:
                deltas.append(a["peak_hwm_kb"] - b["peak_hwm_kb"])
        if deltas:
            lines.append(f"[VM t1] ctx={ctx} RSS f16-f32 KiB={deltas} "
                         f"predicted={-112 * (ctx + GEN)}")
    for kv in ("f32", "f16"):
        for metric in ("tg", "pp"):
            for ctx in CTXS[1:]:
                ratios = []
                for rnd in (1, 2):
                    a, base = get(ctx, kv, rnd), get(128, kv, rnd)
                    if a and base:
                        ratios.append(round(a[metric] / base[metric], 4))
                if ratios:
                    lines.append(f"[VM t1] kv={kv} {metric} degradation ctx{ctx}/ctx128 "
                                 f"per-round={ratios} median={statistics.median(ratios):.4f}")
    # decode step-time slope vs ctx from per-(ctx,kv) median tg
    for kv in ("f32", "f16"):
        pts = []
        for ctx in CTXS:
            rs = [r for r in ok if r["ctx"] == ctx and r["kv"] == kv]
            if rs:
                pts.append((ctx, 1000.0 / statistics.median(r["tg"] for r in rs)))
        if len(pts) >= 2:
            n = len(pts); mx = sum(p[0] for p in pts) / n; my = sum(p[1] for p in pts) / n
            slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / sum((p[0] - mx) ** 2 for p in pts)
            lines.append(f"[VM t1] kv={kv} decode step ms vs ctx pts={[(c, round(s, 2)) for c, s in pts]} "
                         f"fit slope={slope * 1000:.2f} us/ctx-token intercept={my - slope * mx:.2f} ms")
    lines.append(f"[VM t1] load_before_1m={[r['load_before'][0] for r in runs]}")
    summary = "\n".join(lines)
    print(summary)
    json.dump({"meta": meta, "runs": runs, "summary": summary},
              open(os.path.join(HERE, "results.json"), "w"), indent=1)
    open(os.path.join(HERE, "summary.txt"), "w").write(summary + "\n")

if __name__ == "__main__":
    main()
