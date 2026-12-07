import ubprobe as U
exe_o, kid = U.build(r"D:\cann2026\ref\research\w571y_ublayout\var_orig")
for n,blk in ((256,4),(200,4),(256,2)):
    A,W,V,err = U.run(exe_o,n,1,0,0,12345,blocks=blk,out=".cache/m%d_%d.bin"%(n,blk),
                      env={"HS_UB_CANARY":"1"})
    decl=[l for l in err.splitlines() if "SUM declared" in l]
    lim=[l for l in err.splitlines() if "LIMIT" in l]
    bad=[l for l in err.splitlines() if "[UB-" in l and "OOB" in l or "OVEREND" in l or "CROSS" in l]
    print("n=%d blocks=%d err=%.2e pr=%s"%(n,blk,U.score(A,W,V)[0][0],U.score(A,W,V)[0][1]))
    for l in decl+lim: print("   ",l)
    for l in bad[:3]: print("   !!",l)
