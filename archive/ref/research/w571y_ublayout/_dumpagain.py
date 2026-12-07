import ubprobe as U
exe_o, kid = U.build(r"D:\cann2026\ref\research\w571y_ublayout\var_orig")
A,W,V,err = U.run(exe_o,256,1,0,0,12345,blocks=1,out=".cache/o256d.bin",
                  env={"HS_UB_CANARY":"1","HS_UB_DUMP":"1"})
for l in err.splitlines():
    if l.startswith("[UBPROBE] tail") or l.startswith("[UBPROBE] zeros") or l.startswith("[UBPROBE] SUM") or "[UB-OOB" in l or "[UB-CROSS" in l or "[UB-OVEREND" in l:
        print(l[:400])
print("SCORE", U.score(A,W,V))
