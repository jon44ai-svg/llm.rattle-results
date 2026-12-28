import hashlib,json,os,re,statistics,subprocess
HERE=os.path.dirname(os.path.abspath(__file__)); WS=os.path.expanduser("~/workspace")
MODEL=os.path.join(WS,"models/Qwen3-0.6B-Q4_K_M.gguf")
IDS=open(os.path.join(HERE,"../engine-v19-kvauto/ids_pp128.txt")).read().split(); CSV=",".join(IDS)
NAMES=["a_base","b_slice_u4","c_slice_u8"]
def parse(t):
 m=re.search(r"prefill_tok_s=([\d.]+).*decode_tok_s=([\d.]+)",t)
 gen=[l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
 return {"pp":float(m.group(1)),"tg":float(m.group(2)),"ngen":len(gen),
  "gen_sha":hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],"paris":"Paris" in t}
def run(tag,args):
 out=os.path.join(HERE,f"run_q_{tag}.txt"); l0=open("/proc/loadavg").read().split()[:3]
 with open(out,"w") as f: rc=subprocess.run(["taskset","-c","3"]+args,stdout=f,stderr=subprocess.STDOUT).returncode
 r=parse(open(out).read()); r.update(tag=tag,rc=rc,load_before=l0); print(json.dumps(r),flush=True); return r
verify=[run(f"verify_{n}",[f"/tmp/s470/{n}",MODEL,"--prompt","What is the capital of France?","--gen","32","--prefill","orig-drop"]) for n in NAMES]
res=[]
for i in range(5):
 order=NAMES[i%3:]+NAMES[:i%3]
 if i%2: order=order[::-1]
 for n in order:
  r=run(f"r{i+1}_{n}",[f"/tmp/s470/{n}",MODEL,"--ids",CSV,"--gen","128","--prefill","orig-drop","--chunk","64"])
  r.update(name=n,round=i+1); res.append(r)
lines=[]
for n in NAMES:
 for m in ("pp","tg"):
  v=[r[m] for r in res if r["name"]==n]
  lines.append(f"[VM t1] {n} {m} vals={[round(x,2) for x in v]} median={statistics.median(v):.2f}")
for num,den in [("b_slice_u4","a_base"),("c_slice_u8","a_base"),("c_slice_u8","b_slice_u4")]:
 for m in ("pp","tg"):
  p=[next(r[m] for r in res if r["name"]==num and r["round"]==i)/next(r[m] for r in res if r["name"]==den and r["round"]==i) for i in range(1,6)]
  lines.append(f"[VM t1] paired {num}/{den} {m}={[round(x,4) for x in p]} median={statistics.median(p):.4f} mean={statistics.mean(p):.4f}")
lines.append(f"gen_sha={sorted({r['gen_sha'] for r in res})} paris={[v['paris'] for v in verify]} load1m={[r['load_before'][0] for r in res]}")
s="\n".join(lines); print(s); open(os.path.join(HERE,"summary-quiet.txt"),"w").write(s+"\n")
json.dump({"verify":verify,"runs":res},open(os.path.join(HERE,"results-quiet.json"),"w"),indent=1)
