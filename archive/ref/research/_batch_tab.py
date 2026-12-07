def padf(n): return ((n+7)//8)*8
def blkdim(n): return 40 if (64<n<=200) else 20
def cls(n):
    if 1<=n<=64: return "aLine"
    n2 = (n>64 and n<=200 and padf(n)==n)
    if n2: return "n2Ub"
    if n>256: return "RETURN"
    return "GM"
print("=== n2Ub parOk / barrier-geometry check ===")
bad=[]
for n in range(65,201):
    if padf(n)!=n: continue
    for batch in [1,2,4,5,8,10,20,40]:
        blk=40
        parOk = (blk%batch==0) and (blk//batch>=2)
        if not parOk: continue
        nSub=blk//batch
        cw=((n+nSub-1)//nSub+7)//8*8
        if (n+2)*cw > n*n: bad.append((n,batch,nSub,cw))
        wantPs=(n+63)//64; ps=min(nSub,wantPs); pw2=((n+ps-1)//ps+7)//8*8
        writers=sum(1 for s in range(nSub) if s*pw2<n)
        cover=min(pw2, n-0)
print("parNb margin violations:", bad if bad else "none  ((n+2)*cw <= n*n holds for every n2Ub x parOk batch)")
print()
print("=== batch table ===")
print("batch | n=16(aLine,blk20) | n=200(n2Ub,blk40) | n=100(GM non8,blk40) | n=256(GM,blk20)")
def rows(n,batch):
    blk=blkdim(n); c=cls(n)
    parOk = (c=="n2Ub") and (blk>=batch) and (blk%batch==0) and (blk//batch>=2)
    if parOk: return ("par nSub=%d"%(blk//batch), blk)
    act=min(batch,blk)
    # matrices per core
    per=[len(range(k,batch,blk)) for k in range(blk)]
    hi=max(per) if per else 0
    lo=min([p for p in per[:act]] or [0])
    return ("ser 1mat*%d cores(min%d/max%d)"%(act,lo,hi), blk)
for batch in list(range(1,13))+[16,20,21,32,40,41,50,64]:
    line="%-5d |"%batch
    for n in (16,200,100,256):
        s,blk=rows(n,batch); line+=" %-28s |"%s
    print(line)
print()
print("=== which batches give parOk (n2Ub path, blkNum=40) ===")
print([b for b in range(1,65) if 40%b==0 and 40//b>=2])
print("=== n2Ub n values in (64,200] ===")
print([n for n in range(65,201) if padf(n)==n])
print("=== GM-path n values (non-aLine, non-n2Ub, n<=256) ===")
gm=[n for n in range(65,257) if padf(n)!=n]
print("count=",len(gm), " 65..127 subset=",len([n for n in gm if n<=127]))
print("=== n=200 phase-6 writer count per parOk batch ===")
for batch in [1,2,4,5,8,10,20]:
    nSub=40//batch; n=200
    wantPs=(n+63)//64; ps=min(nSub,wantPs); pw2=((n+ps-1)//ps+7)//8*8
    w=sum(1 for s in range(nSub) if s*pw2<n)
    cw=((n+nSub-1)//nSub+7)//8*8
    wq=sum(1 for s in range(nSub) if s*cw<n)
    print("  batch=%-2d nSub=%-2d cw=%-3d QL-slice cores=%-2d wantPs=%d ps=%d pw2=%d phase6 writers=%d"%(batch,nSub,cw,wq,wantPs,ps,pw2,w))