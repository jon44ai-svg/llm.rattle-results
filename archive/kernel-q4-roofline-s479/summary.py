#!/usr/bin/env python3
import csv, statistics, sys
rows=list(csv.DictReader([l for l in open(sys.argv[1]) if ',' in l and not l.startswith('EXACT')]))
sizes={'256KiB':(8,800),'4MiB':(128,64),'64MiB':(2048,4)}
data={}
for r in rows: data.setdefault((r['size'],r['variant']),{})[int(r['round'])]=(int(r['ns']),int(r['checksum']))
for (size,var),d in sorted(data.items()):
    chks={c for _,c in d.values()}
    assert len(chks)==1,(size,var,chks)
print('checksum stable per size/variant: PASS')
full_med={}
for size,(G,reps) in sizes.items():
    elem=G*64*4*256*reps
    print(f"\n{size} u-footprint [VM t1] (elem/pass={G*64*4*256}, reps={reps})")
    for var in ['full','full2','load','extract','noextract','noepi']:
        d=data[(size,var)]; med=statistics.median(ns for ns,_ in d.values())
        gelem=elem/med; gbs=gelem*0.5625
        paired=[data[(size,'full')][r][0]/d[r][0] for r in d]
        pm=statistics.median(paired)
        if var=='full': full_med[size]=gelem
        best=elem/min(ns for ns,_ in d.values())
        print(f"  {var:10s} median {med/1e6:8.2f} ms  {gelem:6.2f} Gelem/s  {gbs:6.2f} GB/s orig-equiv  best {best:6.2f} Gelem/s  paired vs full {pm:.3f}x [{min(paired):.3f}-{max(paired):.3f}]")
print(f"\nfull Gelem/s ratios: 256KiB/64MiB={full_med['256KiB']/full_med['64MiB']:.3f} 4MiB/64MiB={full_med['4MiB']/full_med['64MiB']:.3f}")
