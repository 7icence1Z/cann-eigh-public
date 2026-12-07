import hashlib, ubprobe as U
exe_f, kid = U.build(r"D:\cann2026\ref\research\w571y_ublayout\var_fns")
print("kernel", kid)
PATHFN = ["M1DTridiagBulkF32","M1DTridiagPar","M1DTridiagQ","M1DN2Solve","M1DSmallQL",
          "M1DScaleAndDlaed0","M1DBacktransformGmVec","M1DBacktransformGm","M1DDlaed3",
          "M1DSturmScan","M1DSturmMultiSec","M1DALineSolve","M1DSmSolveGather"]
rows=[]
for n in (256,200,64,50,16,15):
    e={"HS_UB_CANARY":"1","EIGH_PHASE_STATS":"1"}
    A,W,V,err = U.run(exe_f,n,1,0,0,12345,blocks=1,out=".cache/sw%d.bin"%n,env=e)
    nbuf=decl=leftw=None
    for l in err.splitlines():
        if l.startswith("[UBPROBE] n="):
            p=l.split(); nbuf=p[2]
        if l.startswith("[UBPROBE] SUM declared="):
            decl=int(l.split("declared=")[1].split()[0])
        if l.startswith("[UBPROBE] LIMIT"):
            leftw=int(l.split("left_declared=")[1].split()[0])
    fns={l.split()[2]:int(l.split()[3]) for l in err.splitlines() if l.startswith("[UBPROBE] FN ")}
    path=[k for k in PATHFN if k in fns]
    sc=U.score(A,W,V)[0][0]
    rows.append((n,nbuf,decl,leftw,"%.2e"%sc,",".join(path)))
for r in rows: print("%4d buf=%-3s declared=%6d left=%6d err=%-10s path=%s"%r)
