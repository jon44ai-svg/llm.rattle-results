#!/usr/bin/env python3
import hashlib,json,os,re,statistics,subprocess
HERE=os.path.dirname(os.path.abspath(__file__));WS=os.path.expanduser("~/workspace")
MODEL=os.path.join(WS,"models/Qwen3-0.6B-Q4_K_M.gguf")
IDS=open(os.path.join(WS,"llm.rattle/engine-v19-kvauto/ids_pp128.txt")).read().split();CSV=",".join(IDS)
GG=os.path.join(WS,"llm-test-vm/llama-b13368/llama-b13368/llama-bench")
def parse_e(t):
 m=re.search(r"prefill_tok_s=([\d.]+).*decode_tok_s=([\d.]+)",t);gen=[l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
 rss=re.findall(r"hwm_kb=(\d+)",t)
 return {"pp":float(m.group(1)),"tg":float(m.group(2)),"gen_sha":hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],"hwm":max(map(int,rss)) if rss else None}
def parse_g(t):
 return {"pp":float(re.search(r"\|\s*pp128\s*\|\s*([\d.]+)",t).group(1)),"tg":float(re.search(r"\|\s*tg128\s*\|\s*([\d.]+)",t).group(1))}
def run(tag,cmd,parse):
 out=os.path.join(HERE,f"run_{tag}.txt");l=os.getloadavg()
 with open(out,"w") as f:rc=subprocess.run(["taskset","-c","3"]+cmd,stdout=f,stderr=subprocess.STDOUT).returncode
 r=parse(open(out).read());r.update(tag=tag,rc=rc,load=l[0]);print(json.dumps(r),flush=True);return r
def series(name,cmds,parse_map):
 res=[]
 for i in range(5):
  order=list(cmds) if i%2==0 else list(reversed(cmds))
  for n in order:
   r=run(f"{name}_r{i+1}_{n}",cmds[n],parse_map[n]);r.update(name=n,round=i+1);res.append(r)
 for n in cmds:
  for m in ("pp","tg"):
   v=[r[m] for r in res if r["name"]==n];print(f"[VM t1] {name} {n} {m} {v} median={statistics.median(v):.2f}")
 a,b=list(cmds)
 for m in ("pp","tg"):
  p=[round(next(r[m] for r in res if r["name"]==a and r["round"]==i)/next(r[m] for r in res if r["name"]==b and r["round"]==i),4) for i in range(1,6)]
  print(f"[VM t1] {name} ratio {a}/{b} {m} paired={p} median={statistics.median(p):.4f}")
 print(name,"gen_sha",sorted({r.get("gen_sha") for r in res if r.get("gen_sha")}),"hwm",{n:[r.get("hwm") for r in res if r["name"]==n] for n in cmds},"load",[round(r["load"],2) for r in res])
 return res
allres={}
allres["s433"]=series("s433",{"decode2":["/tmp/decode2/engine_decode2",MODEL,"--ids",CSV,"--gen","128","--prefill","orig-drop","--chunk","64"],
"ggml":[GG,"-m",MODEL,"-p","128","-n","128","-r","1","-t","1","-ngl","0"]},{"decode2":parse_e,"ggml":parse_g})
allres["s458"]=series("s458",{"orig":["/tmp/bench6/engine_v19kvauto",MODEL,"--ids",CSV,"--gen","128","--prefill","orig-drop","--chunk","64"],
"repack":["/tmp/bench6/engine_v19kvauto",MODEL,"--ids",CSV,"--gen","128","--chunk","128"]},{"orig":parse_e,"repack":parse_e})
json.dump(allres,open(os.path.join(HERE,"results.json"),"w"),indent=1)
