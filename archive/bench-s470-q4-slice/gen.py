import re
base=open('../engine-v19-kvauto/engine.rt').read()
dec2=open('../engine-v19-kvauto-decode2/engine.rt').read()
def q4fn(src):
    i=src.index('fn q4_sm_nib64')
    i=src.rindex('///',0,i)
    j=src.index('\nfn ',src.index('fn q4_sm_nib64')+10)
    return i,j,src[i:j]
bi,bj,bfn=q4fn(base); _,_,dfn=q4fn(dec2)
# C: slice-u8 = base with decode2 q4 fn only
open('c_slice_u8.rt','w').write(base[:bi]+dfn+base[bj:])
# B: slice-u4 = hoist slices in base fn, keep u4
b=bfn
b=b.replace("    let u_base = (rg * rep.blocks + b) * 256 * 32;\n",
            "    let u_base = (rg * rep.blocks + b) * 256 * 32;\n    let u = &rep.u[u_base..u_base + 256 * 32];\n")
b=b.replace("    let meta_base = (rg * rep.blocks + b) * 8 * 64;\n",
            "    let meta_base = (rg * rep.blocks + b) * 8 * 64;\n    let scales = &rep.scales[meta_base..meta_base + 8 * 64];\n    let mins = &rep.mins[meta_base..meta_base + 8 * 64];\n")
b,n=re.subn(r"let off(\d) = u_base \+ (\(j \* 32 \+ k \+ \d\)) \* 32;\n(\s+)let v\1 = Simd::<u8, 32>::from_slice\(&rep\.u\[off\1\.\.off\1 \+ 32\]\)",
            r"let v\1 = Simd::<u8, 32>::from_slice(&u[\2 * 32..\2 * 32 + 32])",b)
print('u loads hoisted',n); assert n==8,n
b=b.replace("let moff = meta_base + j * 64;","let moff = j * 64;")
b=b.replace("&rep.scales[moff","&scales[moff").replace("&rep.scales[moff + 32","&scales[moff + 32")
b=b.replace("&rep.mins[moff","&mins[moff").replace("&rep.mins[moff + 32","&mins[moff + 32")
assert b.count('rep.u[')==1 and b.count('rep.scales[')==1 and b.count('rep.mins[')==1, (b.count('rep.u['),b.count('rep.scales['),b.count('rep.mins['))
open('b_slice_u4.rt','w').write(base[:bi]+b+base[bj:])
open('a_base.rt','w').write(base)
print('ok')
