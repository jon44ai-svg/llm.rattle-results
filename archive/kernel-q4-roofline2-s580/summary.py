#!/usr/bin/env python3
import csv, statistics, sys
rows=list(csv.DictReader([l for l in open(sys.argv[1]) if ',' in l and not l.startswith('EXACT')]))
sizes={'256KiB':(8,100),'4MiB':(128,8),'64MiB':(2048,1)}
vars_=['full','full2','load','noepi','epi-nomin','epi-noscale','epi-nometa','epi-madd']
data={}
for r in rows: data.setdefault((r['size'],r['variant']),{})[int(r['round'])]=(int(r['ns']),int(r['checksum']))
for (size,var),d in sorted(data.items()):
    assert len(d)==25,(size,var,len(d))
    assert len({c for _,c in d.values()})==1,(size,var)
print('checksum stable per size/variant, 25 rounds each: PASS')
for size,(G,reps) in sizes.items():
    elem=G*64*4*256*reps
    print(f"\n{size} u-footprint [VM t1] (elem/meas={elem})")
    for var in vars_:
        d=data[(size,var)]; med=statistics.median(ns for ns,_ in d.values())
        paired=[data[(size,'full')][r][0]/d[r][0] for r in d]
        print(f"  {var:12s} median {med/1e6:8.2f} ms {elem/med:6.2f} Gelem/s {elem/med*0.5625:6.2f} GB/s orig-equiv paired vs full {statistics.median(paired):.3f}x [{min(paired):.3f}-{max(paired):.3f}]")
for small in ['256KiB','4MiB']:
    e_s=sizes[small][0]*65536*sizes[small][1]; e_b=sizes['64MiB'][0]*65536*sizes['64MiB'][1]
    ratios=[(e_s/data[(small,'full')][r][0])/(e_b/data[('64MiB','full')][r][0]) for r in range(25)]
    print(f"\nfull paired per-round Gelem/s {small}/64MiB median {statistics.median(ratios):.3f} [{min(ratios):.3f}-{max(ratios):.3f}] rounds={[round(x,2) for x in ratios]}")
