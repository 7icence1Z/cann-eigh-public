import ubprobe as U
exe_p, kid_p = U.build(r"D:\cann2026\ref\research\w571y_ublayout\var_probe")
for tag, env in (("zeroON", {}), ("zeroOFF", {"HS_NO_ZERO_LOOP":"1"})):
    e = {"HS_UB_CANARY":"1","EIGH_PHASE_STATS":"1"}; e.update(env)
    A,W,V,err = U.run(exe_p,256,1,0,0,12345,blocks=1,out=".cache/p_%s.bin"%tag,env=e)
    for l in err.splitlines():
        if l.startswith("[UBPROBE] PROBE") or l.startswith("[UBPROBE] SUM counters"):
            print(tag, "|", l)
