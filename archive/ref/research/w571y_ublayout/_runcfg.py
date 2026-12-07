import ubprobe as U
exe_c,_ = U.build(r"D:\cann2026\ref\research\w571y_ublayout\var_cfg")
for n in (50,16):
    A,W,V,err = U.run(exe_c,n,1,0,0,12345,blocks=1,out=".cache/cfg%d.bin"%n,env={"HS_UB_CANARY":"1"})
    ab=[l for l in err.splitlines() if "[UB-" in l and ("OOB" in l or "OVEREND" in l or "CROSS" in l)]
    decl=[l for l in err.splitlines() if "SUM declared" in l]
    print("cfg n=%d err=%.2e pr=%s abort=%d"%(n,U.score(A,W,V)[0][0],U.score(A,W,V)[0][1],len(ab)))
    for l in decl+ab[:4]: print("   ",l[:200])
