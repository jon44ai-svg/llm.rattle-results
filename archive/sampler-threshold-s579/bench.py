#!/usr/bin/env python3
"""s579 cap-cliff probe [VM t1]. Hypotheses in README (pre-registered).
Build shipped engine-v19-kvauto + candidate (cap 256->1024, one anchor),
pp128/gen64/seed42/temp0.7 (greedy temp0), taskset -c 3, 3 rounds rotate."""
import hashlib, os, statistics, subprocess, time
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE)
MODEL=os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
CONFIGS=[("greedy","0","40"),("k256","0.7","256"),("k300","0.7","300"),
 ("k512","0.7","512"),("k1024","0.7","1024"),("k2048","0.7","2048")]
def transform():
    src=open(os.path.join(ROOT,"engine-v19-kvauto","engine.rt")).read()
    old="let use_topk = temp > 0.0 && top_k > 0 && top_k <= 256;"
    assert src.count(old)==1, src.count(old)
    out=src.replace(old,old.replace("256","1024"))
    p=os.path.join(HERE,"engine_cap1024.rt"); open(p,"w").write(out)
    print(f"transform ok sha256={hashlib.sha256(out.encode()).hexdigest()[:16]} lines={out.count(chr(10))}")
    return p
def build(name,src):
    os.makedirs(os.path.join(HERE,"bin"),exist_ok=True)
    binp=os.path.join(HERE,"bin",name)
    if os.path.exists(binp): print(f"reuse {binp} {os.path.getsize(binp)} B"); return binp
    rattle=os.path.expanduser("~/workspace/openrattle-01736db1/rattle")
    crate="engine_"+name
    cmd=["build/rattle","build","--unproved","-O3","--threads","2","--crate-name",crate,
     "--output",binp,"--library-crates","core,os,access,heap,global,alloc,std,mapped",
     "core=library/core/src/lib.rt","os=library/os/src/lib.rt,core",
     "access=library/access/src/lib.rt,core,os","heap=library/heap/src/lib.rt,core,access,os",
     "global=library/global/src/lib.rt,core","alloc=library/alloc/src/lib.rt,core,global",
     "std=library/std/src/lib.rt,core,access,alloc,global,heap,os","mapped=library/mapped/src/lib.rt,core",
     f"{crate}={src},core,std,mapped"]
    log=subprocess.run(cmd,cwd=rattle,capture_output=True,text=True)
    open(os.path.join(HERE,f"build_{name}.log"),"w").write(log.stdout+log.stderr)
    assert log.returncode==0,(log.stdout+log.stderr)[-2000:]
    n=(log.stdout+log.stderr).count("simplify"); assert n==1,("simplify",name,n)
    print(f"built {name} {os.path.getsize(binp)} B 1 simplify note",flush=True); return binp
def run_one(engine,binp,label,temp,k,rnd,csv):
    os.makedirs(os.path.join(HERE,"runs"),exist_ok=True)
    out=os.path.join(HERE,"runs",f"{engine}_{label}_r{rnd}.txt")
    cmd=["taskset","-c","3",binp,MODEL,"--ids",csv,"--gen","64","--temp",temp,
         "--seed","42","--top-k",k,"--kv","f32","--load-threads","1"]
    t0=time.time()
    with open(out,"w") as f: rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
    lines=open(out).read().splitlines()
    gen=[ln.split()[2] for ln in lines if ln.startswith("gen ")]
    gh=hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
    pp=dec=None
    for ln in lines:
        if ln.startswith("timing "):
            kv=dict(p.split("=",1) for p in ln.split()[1:] if "=" in p)
            pp,dec=float(kv["prefill_tok_s"]),float(kv["decode_tok_s"])
    assert rc==0 and pp and dec and 32<=len(gen)<=64,(engine,label,rnd,rc,len(gen))
    print(f"[{engine} {label} r{rnd}] wall={time.time()-t0:.1f}s gen={len(gen)} pp={pp:.2f} dec={dec:.2f} gen_sha={gh} loadavg={tuple(round(x,2) for x in os.getloadavg())}",flush=True)
    return pp,dec,gh
def main():
    cand_src=transform()
    bins={"shipped":build("shipped_s579",os.path.join(ROOT,"engine-v19-kvauto","engine.rt")),
          "cand":build("cand_s579",cand_src)}
    ids=open(os.path.join(ROOT,"engine-v17","ids_pp128.txt")).read().split(); assert len(ids)==128
    csv=",".join(ids); res={}
    print(f"start loadavg={os.getloadavg()} pp128 gen64 seed42 [VM t1]",flush=True)
    for rnd in range(1,4):
        jobs=[(e,b,l,t,k) for l,t,k in CONFIGS for e,b in bins.items()]
        jobs=jobs[rnd-1:]+jobs[:rnd-1]
        if rnd%2==0: jobs=jobs[::-1]
        for e,b,l,t,k in jobs: res.setdefault((e,l),{})[rnd]=run_one(e,b,l,t,k,rnd,csv)
    print(f"end loadavg={os.getloadavg()}\n== summary [VM t1 paired]")
    med=lambda e,l,i=1: statistics.median([res[(e,l)][r][i] for r in (1,2,3)])
    for l,_,_ in CONFIGS:
        ss={res[("shipped",l)][r][2] for r in (1,2,3)}; cs={res[("cand",l)][r][2] for r in (1,2,3)}
        ratios=[res[("cand",l)][r][1]/res[("shipped",l)][r][1] for r in (1,2,3)]
        print(f"{l:7s} sha_shipped={sorted(ss)} sha_cand={sorted(cs)} exact={ss==cs and len(ss)==1} "
              f"dec_med shipped={med('shipped',l):.2f} cand={med('cand',l):.2f} "
              f"paired_cand/shipped median={statistics.median(ratios):.4f} ratios={[round(x,4) for x in ratios]}")
    for name,num,den in [("cliff shipped k300/k256",("shipped","k300"),("shipped","k256")),
                         ("cand k1024/k256",("cand","k1024"),("cand","k256")),
                         ("cand k512/k256",("cand","k512"),("cand","k256"))]:
        ratios=[res[num][r][1]/res[den][r][1] for r in (1,2,3)]
        print(f"{name}: paired median={statistics.median(ratios):.4f} ratios={[round(x,4) for x in ratios]}")
if __name__=="__main__": main()
