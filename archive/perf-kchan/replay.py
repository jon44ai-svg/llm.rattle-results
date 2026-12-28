#!/usr/bin/env python3
"""s216 quality replay on s203 real-KV dumps: kchan128 variants vs f32 ref.
Variants: f16; kchan128-f (K per-(kvhead,128tok-block,channel) scale,
V per-row q8, float q); kchan128-i / -m: same K/V but q prescaled by
channel scales then quantized per block to +-127 / +-63 (integer dot
in C bench; replayed as exact dequant). Gate cos_min>=0.99 KL_max<=1e-2.
Usage: replay.py DUMP [LABEL]"""
import struct, sys
import numpy as np

def qrows(x, levels=127):
    amax=np.abs(x).max(-1,keepdims=True); s=amax/levels
    safe=np.where(s>0,s,1.0)
    return (np.clip(np.rint(x/safe),-levels,levels)*s).astype(np.float32)

def kchan(K, block=128):
    nkv,ctx,d=K.shape; pad=(-ctx)%block
    Kp=np.pad(K,((0,0),(0,pad),(0,0))) if pad else K
    Kb=Kp.reshape(nkv,-1,block,d)
    amax=np.abs(Kb).max(2,keepdims=True); s=amax/127.0
    safe=np.where(s>0,s,1.0)
    q=np.clip(np.rint(Kb/safe),-127,127)
    deq=(q*s).reshape(nkv,-1,d)[:,:ctx]
    return deq.astype(np.float32), (s[:, :, 0, :]).astype(np.float32)  # [nkv,nblk,d]

def attn_scores(Q,K,plen,group,scale,Kdeq=None,kscale=None,qlevels=None):
    # returns outs computed later; here scores per step/head
    steps,nq,d=Q.shape; out=[]
    for st in range(steps):
        length=plen+st+1; sc=np.empty((nq,length))
        for j in range(nq):
            h=j//group
            if qlevels is None:
                sc[j]=Kdeq[h,:length].astype(np.float64)@Q[st,j].astype(np.float64)*scale
            else:
                # per-block prescaled+quantized q against dequant K / kscale = int codes
                codes=(Kdeq[h,:length]/np.repeat(kscale[h],128,axis=0)[:length])
                qs=np.empty(length)
                for b in range((length+127)//128):
                    lo,hi=b*128,min(length,(b+1)*128)
                    qsc=Q[st,j].astype(np.float64)*kscale[h,b].astype(np.float64)
                    lev,ng=qlevels if isinstance(qlevels,tuple) else (qlevels,1)
                    qq=np.empty_like(qsc)
                    for g in range(ng):
                        seg=qsc[g*128//ng:(g+1)*128//ng]
                        am=np.abs(seg).max(); s=am/lev if am>0 else 1.0
                        qq[g*128//ng:(g+1)*128//ng]=np.clip(np.rint(seg/s),-lev,lev)*s
                    qs[lo:hi]=codes[lo:hi]@qq
                sc[j]=qs*scale
        out.append(sc)
    return out

def finish(scores,V,plen,group):
    outs,ps=[],[]
    for st,sc in enumerate(scores):
        length=plen+st+1
        m=sc.max(1,keepdims=True); e=np.exp(sc-m); p=e/e.sum(1,keepdims=True)
        o=np.stack([p[j]@V[j//group,:length].astype(np.float64) for j in range(sc.shape[0])])
        outs.append(o); ps.append(p)
    return outs,ps

def main():
    path=sys.argv[1]; label=sys.argv[2] if len(sys.argv)>2 else path
    with open(path,'rb') as f: head=f.read(40)
    assert head[:8]==b'KVQ8DMP1'
    L,nkv,nq,d,cap,plen,filled,qf=struct.unpack('<8I',head[8:40])
    steps=qf//(L*nq*d); group=nq//nkv; scale=1/np.sqrt(d)
    kv=L*nkv*cap*d
    data=np.memmap(path,dtype='<f4',mode='r',offset=40)
    Ka=data[:kv].reshape(L,nkv,cap,d); Va=data[kv:2*kv].reshape(L,nkv,cap,d)
    Qa=data[2*kv:].reshape(steps,L,nq,d)
    print(f"{label}: L={L} nkv={nkv} nq={nq} d={d} plen={plen} filled={filled} steps={steps}")
    variants=['f16','kchan128-f','kchan128-i127','kchan128-i127g4','kchan128-i127g8','kchan128-i127g16','kchan128-m63g8']
    agg={v:dict(cosmin=2.,cossum=0.,n=0,num=0.,den=0.,kl=0.,serr=0.) for v in variants}
    for li in range(L):
        K=np.asarray(Ka[li,:,:filled],np.float32); V=np.asarray(Va[li,:,:filled],np.float32)
        Q=np.asarray(Qa[:,li],np.float32)
        ref_sc=attn_scores(Q,K,plen,group,scale,Kdeq=K)
        ref_out,ref_p=finish(ref_sc,V,plen,group)
        Kd,ks=kchan(K); Vq=qrows(V)
        specs={'f16':(K.astype(np.float16).astype(np.float32),V.astype(np.float16).astype(np.float32),None,None),
               'kchan128-f':(Kd,Vq,None,None),'kchan128-i127':(Kd,Vq,ks,127),
               'kchan128-i127g4':(Kd,Vq,ks,(127,4)),'kchan128-i127g8':(Kd,Vq,ks,(127,8)),
               'kchan128-i127g16':(Kd,Vq,ks,(127,16)),'kchan128-m63g8':(Kd,Vq,ks,(63,8))}
        for v,(Kv,Vv,ksv,ql) in specs.items():
            sc=attn_scores(Q,K,plen,group,scale,Kdeq=Kv,kscale=ksv,qlevels=ql)
            out,p=finish(sc,Vv,plen,group); a=agg[v]
            for st in range(steps):
                for j in range(nq):
                    r,o=ref_out[st][j],out[st][j]
                    cos=float(r@o/(np.linalg.norm(r)*np.linalg.norm(o)+1e-300))
                    pr,pv=ref_p[st][j],p[st][j]; mask=pr>1e-12
                    kl=float(np.sum(pr[mask]*np.log(pr[mask]/np.maximum(pv[mask],1e-300))))
                    a['cosmin']=min(a['cosmin'],cos); a['cossum']+=cos; a['n']+=1
                    a['num']+=float(np.sum((o-r)**2)); a['den']+=float(np.sum(r**2))
                    a['kl']=max(a['kl'],kl)
                    a['serr']=max(a['serr'],float(np.abs(sc[st][j]-ref_sc[st][j]).max()))
    for v in variants:
        a=agg[v]; gate='PASS' if a['cosmin']>=0.99 and a['kl']<=1e-2 else 'FAIL'
        print(f"{v:<14} cos_min={a['cosmin']:.5f} cos_mean={a['cossum']/a['n']:.5f} "
              f"relL2={np.sqrt(a['num']/a['den']):.2e} scoreErr={a['serr']:.4f} KL_max={a['kl']:.2e} {gate}")

if __name__=='__main__': main()
