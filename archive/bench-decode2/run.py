#!/usr/bin/env python3
import hashlib,json,os,re,statistics,subprocess,time
HERE=os.path.dirname(os.path.abspath(__file__)); WS=os.path.expanduser("~/workspace")
MODEL=os.path.join(WS,"models/Qwen3-0.6B-Q4_K_M.gguf")
IDS=open(os.path.join(WS,"llm.rattle/engine-v19-kvauto/ids_pp128.txt")).read().split(); CSV=",".join(IDS)
CMDS={"shipped":["/tmp/bench6/engine_v19kvauto",MODEL,"--ids",CSV,"--gen","128","--prefill","orig-drop","--chunk","64"],
"decode2":["/tmp/decode2/engine_decode2",MODEL,"--ids",CSV,"--gen","128","--prefill","orig-drop","--chunk","64"]}
def parse(t):
 m=re.search(r"prefill_tok_s=([\d.]+).*decode_tok_s=([\d.]+)",t)
 gen=[l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
 return {"pp":float(m.group(1)),"tg":float(m.group(2)),"gen_sha":hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],"paris":"Paris" in t}
def run(tag,cmd):
 out=os.path.join(HERE,f"run_{tag}.txt"); l0=open("/proc/loadavg").read().split()[:3]
 with open(out,"w") as f: rc=subprocess.run(["taskset","-c","3"]+cmd,stdout=f,stderr=subprocess.STDOUT).returncode
 r=parse(open(out).read()); r.update(tag=tag,rc=rc,load_before=l0); print(json.dumps(r),flush=True); return r
verify=[run(f"verify_{n}",[c[0],MODEL,"--prompt","What is the capital of France?","--gen","32","--prefill","orig-drop"]) for n,c in CMDS.items()]
res=[]
for i in range(5):
 order=["shipped","decode2"] if i%2==0 else ["decode2","shipped"]
 for name in order:
  r=run(f"r{i+1}_{name}",CMDS[name]); r.update(name=name,round=i+1); res.append(r)
lines=[]
for name in CMDS:
 for metric in ("pp","tg"):
  vals=[r[metric] for r in res if r["name"]==name]
  lines.append(f"[VM t1] {name} {metric} vals={vals} median={statistics.median(vals):.2f}")
for metric in ("pp","tg"):
 paired=[round(next(r[metric] for r in res if r["name"]=="decode2" and r["round"]==i)/next(r[metric] for r in res if r["name"]=="shipped" and r["round"]==i),4) for i in range(1,6)]
 lines.append(f"[VM t1] ratio decode2/shipped {metric} paired={paired} paired_median={statistics.median(paired):.4f}")
lines.append(f"gen_sha={sorted({r['gen_sha'] for r in res})} paris={[v['paris'] for v in verify]} load={[r['load_before'][0] for r in res]}")
s="\n".join(lines); print(s); open(os.path.join(HERE,"summary.txt"),"w").write(s+"\n")
json.dump({"verify":verify,"runs":res},open(os.path.join(HERE,"results.json"),"w"),indent=1)
