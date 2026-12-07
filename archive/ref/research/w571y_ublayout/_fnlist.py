import ubprobe as U
e,k=U.build("var_fns")
A,W,V,err=U.run(e,256,1,0,0,12345,blocks=1,out=".cache/f2.bin",env={})
fns={}
for l in err.splitlines():
    if l.startswith("[UBPROBE] FN "):
        p=l.split(); fns[p[2]]=int(p[3])
print("kernel",k,"fired",len(fns))
for k2,v in sorted(fns.items(), key=lambda kv:-kv[1]):
    print("%-30s %d"%(k2,v))
print("score",U.score(A,W,V))
