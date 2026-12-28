#!/usr/bin/env python3
"""threading-w2 s590/s591/s595/s596 [VM quota-bound]: A t1, B t2,
C t2 min10m (logits-only parallel), pp128/gen128, 5 rounds rotated.
Hypotheses pre-registered in README.md (committed/published first)."""
import hashlib, json, os, re, statistics, subprocess, time
HERE=os.path.dirname(os.path.abspath(__file__)); WS=os.path.expanduser("~/workspace")
MODEL=os.path.join(WS,"models/Qwen3-0.6B-Q4_K_M.gguf")
IDS=",".join(open(os.path.join(HERE,"../archive/engine-v19-kvauto-threaded/ids_pp128.txt")).read().split())
assert len(IDS.split(","))==128
E="/tmp/threading-w2/engine_v19kvautothreaded"
ARMS={"A_t1":(1,[]),"B_t2":(2,[]),"C_t2logits":(2,["--min-bytes","10000000"])}
PIN={1:"3",2:"2-3"}
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1<<20),b""): h.update(b)
 return h.hexdigest()
def load1(): return float(open("/proc/loadavg").read().split()[0])
def siblings():
 out=subprocess.run(["ps","-eo","args"],capture_output=True,text=True).stdout
 return sum(1 for l in out.splitlines() if ("engine_v19" in l or "llama-bench" in l) and "ps -eo" not in l and "run.py" not in l)
def parse(txt):
 m=re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) prefill_tok_s=([\d.]+) decode_steps=(\d+) decode_s=([\d.]+) decode_tok_s=([\d.]+)",txt)
 gen=[l.split()[2] for l in txt.splitlines() if l.startswith("gen ")]
 pool={}
 for l in txt.splitlines():
  if l.startswith("pool "):
   d=dict(kv.split("=",1) for kv in l.split()[2:] if "=" in kv)
   pool[l.split()[1]]={k:float(v) for k,v in d.items()}
 return {"pp":float(m.group(3)) if m else None,"tg":float(m.group(6)) if m else None,
  "gen_sha":hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],"gen_n":len(gen),"pool":pool}
meta={"rows":["s590","s591","s595","s596"],"model_sha256":sha(MODEL),"E_sha256":sha(E),
 "nproc":os.cpu_count(),"loadavg_start":open("/proc/loadavg").read().split()[:3],
 "quota_caveat":"VM ~1.5-CPU shared quota, 4 vCPU visible; [VM t2] quota-affected, paired only"}
waited=0
while waited<240 and not (siblings()==0 and load1()<=2.0):
 print(f"load-gate load1={load1():.2f} siblings={siblings()} waited={waited}s",flush=True)
 time.sleep(15); waited+=15
meta["gate_wait_s"]=waited; meta["gate_load1"]=load1(); meta["gate_siblings"]=siblings()
meta["gate_pass"]=siblings()==0 and load1()<=2.0
print(json.dumps(meta),flush=True)
results=[]; pauses=0
orders=[["A_t1","B_t2","C_t2logits"],["B_t2","C_t2logits","A_t1"],["C_t2logits","A_t1","B_t2"],
        ["A_t1","C_t2logits","B_t2"],["B_t2","A_t1","C_t2logits"]]
for rnd,order in enumerate(orders,1):
 pw=0
 while siblings()>0 and pw<120:
  print(f"round{rnd} pause siblings={siblings()} load1={load1():.2f}",flush=True)
  time.sleep(15); pw+=15; pauses+=15
 for pos,name in enumerate(order,1):
  t,extra=ARMS[name]
  cmd=[E,MODEL,"--ids",IDS,"--gen","128","--prefill","orig-drop","--chunk","64",
       "--load-threads","1","--threads",str(t)]+extra
  tag=f"r{rnd}p{pos}_{name}"; out=os.path.join(HERE,f"run_{tag}.txt")
  l0=open("/proc/loadavg").read().split()[:3]; t0=time.time()
  with open(out,"w") as f:
   f.write(f"$ taskset -c {PIN[t]} "+" ".join("<ids>" if c==IDS else c for c in cmd)+"\n"); f.flush()
   rc=subprocess.run(["taskset","-c",PIN[t]]+cmd,stdout=f,stderr=subprocess.STDOUT,timeout=600).returncode
  r=parse(open(out).read())
  r.update(tag=tag,name=name,round=rnd,pos=pos,rc=rc,wall_s=round(time.time()-t0,2),
           load_before=l0,load_after=open("/proc/loadavg").read().split()[:3])
  results.append(r)
  print(json.dumps({k:v for k,v in r.items() if k!="pool"}),flush=True)
def get(name,rnd,metric): return next(r[metric] for r in results if r["name"]==name and r["round"]==rnd)
lines=[]; summ={"medians":{},"paired":{},"pool":{}}
for name in ARMS:
 for metric in ("pp","tg"):
  vals=[r[metric] for r in results if r["name"]==name]; med=statistics.median(vals)
  summ["medians"][f"{name}_{metric}"]={"vals":vals,"median":med}
  lines.append(f"[VM {name}] {metric}: vals={vals} median={med:.2f}")
for num,den in (("B_t2","A_t1"),("C_t2logits","A_t1"),("C_t2logits","B_t2")):
 for metric in ("pp","tg"):
  paired=[round(get(num,i,metric)/get(den,i,metric),4) for i in range(1,6)]
  pm=round(statistics.median(paired),4)
  summ["paired"][f"{num}/{den}_{metric}"]={"paired":paired,"paired_median":pm}
  lines.append(f"[VM paired] {num}/{den} {metric}: paired={paired} paired_median={pm:.4f}")
for name in ("B_t2","C_t2logits"):
 for phase in ("decode","prefill"):
  for k in ("par_calls","dispatch_us_per_call","wait_us_per_call"):
   vals=[r["pool"][phase][k] for r in results if r["name"]==name and phase in r["pool"]]
   if vals:
    med=statistics.median(vals); summ["pool"][f"{name}_{phase}_{k}"]={"vals":vals,"median":med}
    lines.append(f"[VM t2 pool] {name} {phase} {k}: vals={vals} median={med:.2f}")
loads=[float(r["load_before"][0]) for r in results]
summ["load_before_1m"]=loads; summ["load_before_1m_median"]=statistics.median(loads)
lines.append(f"gen_sha: {sorted({r['gen_sha'] for r in results})} gen_n={sorted({r['gen_n'] for r in results})} rc={sorted({r['rc'] for r in results})}")
lines.append(f"load_before_1m: {loads} median={statistics.median(loads):.2f} gate_pass={meta['gate_pass']} gate_wait_s={waited} pause_s={pauses}")
meta["pause_s"]=pauses; meta["loadavg_end"]=open("/proc/loadavg").read().split()[:3]
summary="\n".join(lines); print(summary)
json.dump({"meta":meta,"runs":results,"summary":summ},open(os.path.join(HERE,"results.json"),"w"),indent=1)
open(os.path.join(HERE,"summary.txt"),"w").write(summary+"\n")
