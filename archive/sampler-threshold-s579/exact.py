import hashlib,os,subprocess,time
ROOT=os.path.expanduser("~/workspace/llm-rattle-s579"); H=os.path.join(ROOT,"sampler-threshold-s579")
MODEL=os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
ids=open(os.path.join(ROOT,"engine-v17","ids_pp128.txt")).read().split()[:32]; csv=",".join(ids)
bins={"shipped":os.path.join(H,"bin/shipped_s579"),"cand":os.path.join(H,"bin/cand_s579")}
cfgs=[("greedy","0","40"),("k256","0.7","256"),("k300","0.7","300"),("k512","0.7","512"),("k1024","0.7","1024"),("k2048","0.7","2048")]
res={}
for label,temp,k in cfgs:
 for eng,binp in bins.items():
  out=os.path.join(H,"runs",f"exact_{eng}_{label}.txt"); os.makedirs(os.path.dirname(out),exist_ok=True)
  t0=time.time()
  with open(out,"w") as f: rc=subprocess.run(["taskset","-c","3",binp,MODEL,"--ids",csv,"--gen","8","--temp",temp,"--seed","42","--top-k",k,"--kv","f32","--load-threads","1"],stdout=f,stderr=subprocess.STDOUT).returncode
  lines=open(out).read().splitlines(); gen=[l.split()[2] for l in lines if l.startswith("gen ")]
  gh=hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]; res[(eng,label)]=gh
  print(f"{eng} {label} rc={rc} wall={time.time()-t0:.1f}s gen={gen} sha={gh} loadavg={tuple(round(x,2) for x in os.getloadavg())}",flush=True)
for label,_,_ in cfgs: print(label,"EXACT" if res[("shipped",label)]==res[("cand",label)] else "MISMATCH",res[("shipped",label)],res[("cand",label)])
