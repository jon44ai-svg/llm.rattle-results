#!/usr/bin/env python3
"""s523 decode ctx2048 fair E(kvauto f32 repack) vs G(ggml d2048), memory gate. Hypotheses in README pre-registered."""
import hashlib,json,os,re,statistics,subprocess,time
HERE=os.path.dirname(os.path.abspath(__file__)); WS=os.path.expanduser("~/workspace")
MODEL=os.path.join(WS,"models/Qwen3-0.6B-Q4_K_M.gguf")
IDS=open(os.path.join(WS,"llm-rattle-s523/engine-v19-kvauto/ids_pp128.txt")).read().split()
assert len(IDS)==128
CSV=",".join(IDS*16)
E="/tmp/s523/engine_v19kvauto"
G=os.path.join(WS,"llm-test-vm/llama-b13368/llama-b13368/llama-bench")
GATE_KB=1197056
CMDS={"E_kvauto":[E,MODEL,"--ids",CSV,"--gen","32","--prefill","repack","--chunk","128"],
"G_ggml":[G,"-m",MODEL,"-p","0","-n","32","-d","2048","-r","1","-t","1","-ngl","0","--no-warmup"]}
def mem():
 d={}
 for l in open("/proc/meminfo"):
  k,v=l.split(":"); d[k]=int(v.split()[0])
 return d
def gate(wait_s,label):
 t0=time.time(); samples=[]
 while True:
  m=mem(); s={"label":label,"t":round(time.time()-t0,1),"MemAvailable_kB":m["MemAvailable"],
   "SwapFree_kB":m["SwapFree"],"loadavg":open("/proc/loadavg").read().split()[:3]}
  samples.append(s); print("gate",json.dumps(s),flush=True)
  if m["MemAvailable"]>=GATE_KB: return True,samples
  if time.time()-t0>=wait_s: return False,samples
  time.sleep(20)
def parse_e(t):
 m=re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) prefill_tok_s=([\d.]+) decode_steps=(\d+) decode_s=([\d.]+) decode_tok_s=([\d.]+)",t)
 gen=[l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
 rss=re.findall(r"rss stage=(\w+) rss_kb=(\d+) hwm_kb=(\d+)",t)
 return {"pp_tok_s":float(m.group(3)) if m else None,"prefill_s":float(m.group(2)) if m else None,
  "tg":float(m.group(6)) if m else None,"decode_steps":int(m.group(4)) if m else None,
  "decode_s":float(m.group(5)) if m else None,
  "gen_sha":hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],"gen_n":len(gen),
  "rss":rss,"peak_hwm_kb":max((int(x[2]) for x in rss),default=None)}
def parse_g(t):
 tg=re.search(r"tg32[^\n|]*\|\s*([\d.]+)\s*±",t)
 be=re.search(r"loaded CPU backend from (\S+)",t)
 return {"tg":float(tg.group(1)) if tg else None,
  "backend":os.path.basename(be.group(1)) if be else None}
def run(tag,name,timeout):
 out=os.path.join(HERE,f"run_{tag}.txt"); l0=open("/proc/loadavg").read().split()[:3]
 m0=mem(); t0=time.time(); rc=None
 with open(out,"w") as f:
  f.write("$ taskset -c 3 "+" ".join("<ids2048>" if c==CSV else c for c in CMDS[name])+"\n"); f.flush()
  try:
   rc=subprocess.run(["taskset","-c","3"]+CMDS[name],stdout=f,stderr=subprocess.STDOUT,timeout=timeout).returncode
  except subprocess.TimeoutExpired:
   rc="timeout"; f.write("\nTIMEOUT\n")
 r=(parse_e if name=="E_kvauto" else parse_g)(open(out).read())
 m1=mem()
 r.update(tag=tag,name=name,rc=rc,wall_s=round(time.time()-t0,2),load_before=l0,
  load_after=open("/proc/loadavg").read().split()[:3],
  memavail_before_kB=m0["MemAvailable"],memavail_after_kB=m1["MemAvailable"],
  swapfree_before_kB=m0["SwapFree"],swapfree_after_kB=m1["SwapFree"],
  start_ist=time.strftime("%Y-%m-%dT%H:%M:%S+02:00",time.gmtime(t0+7200)))
 print(json.dumps(r),flush=True); return r
meta={"start_ist":time.strftime("%Y-%m-%dT%H:%M:%S+02:00",time.gmtime(time.time()+7200)),
 "gate_kB":GATE_KB,"E_sha256":hashlib.sha256(open(E,'rb').read()).hexdigest(),
 "model_bytes":os.path.getsize(MODEL),"loadavg_start":open("/proc/loadavg").read().split()[:3]}
print(json.dumps(meta),flush=True)
orders=[["E_kvauto","G_ggml"],["G_ggml","E_kvauto"],["E_kvauto","G_ggml"]]
results=[]; gates=[]; admitted_all=True
for i,order in enumerate(orders,1):
 for pos,name in enumerate(order,1):
  ok,samples=gate(600 if not results else 180,f"r{i}p{pos}_{name}")
  gates+=samples
  if not ok:
   admitted_all=False; print(f"GATE NOT ADMITTED r{i}p{pos}_{name}, stopping",flush=True); break
  r=run(f"r{i}p{pos}_{name}",name,1200 if name=="E_kvauto" else 600)
  r.update(round=i,pos=pos); results.append(r)
 if not admitted_all: break
lines=[]; summ={"medians":{},"paired_E_over_G_tg":[]}
for name in CMDS:
 rs=[r for r in results if r["name"]==name and r["tg"]]
 if rs:
  vals=[r["tg"] for r in rs]; summ["medians"][name]={"vals":vals,"median":statistics.median(vals)}
  lines.append(f"[VM t1] {name} tg@ctx2048 vals={vals} median={statistics.median(vals):.2f}")
for i in range(1,4):
 e=[r["tg"] for r in results if r["round"]==i and r["name"]=="E_kvauto" and r["tg"]]
 g=[r["tg"] for r in results if r["round"]==i and r["name"]=="G_ggml" and r["tg"]]
 if e and g: summ["paired_E_over_G_tg"].append(round(e[0]/g[0],4))
if summ["paired_E_over_G_tg"]:
 summ["paired_median"]=round(statistics.median(summ["paired_E_over_G_tg"]),4)
 lines.append(f"[VM t1] paired E/G tg={summ['paired_E_over_G_tg']} median={summ['paired_median']:.4f}")
lines.append(f"E gen_sha={sorted({r['gen_sha'] for r in results if 'gen_sha' in r})} gen_n={[r.get('gen_n') for r in results if r['name']=='E_kvauto']} peak_hwm_kB={[r.get('peak_hwm_kb') for r in results if r['name']=='E_kvauto']}")
lines.append(f"load_before_1m={[r['load_before'][0] for r in results]} admitted_all={admitted_all}")
meta["end_ist"]=time.strftime("%Y-%m-%dT%H:%M:%S+02:00",time.gmtime(time.time()+7200))
summary="\n".join(lines); print(summary,flush=True)
json.dump({"meta":meta,"gates":gates,"runs":results,"summary":summ},open(os.path.join(HERE,"results.json"),"w"),indent=1)
open(os.path.join(HERE,"summary.txt"),"w").write(summary+"\n")
