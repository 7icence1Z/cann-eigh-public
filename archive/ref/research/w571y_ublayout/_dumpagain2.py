import ubprobe as U
exe_o, kid = U.build(r"D:\cann2026\ref\research\w571y_ublayout\var_orig")
A,W,V,err = U.run(exe_o,256,1,0,0,12345,blocks=1,out=".cache/o256d.bin",
                  env={"HS_UB_CANARY":"1","HS_UB_DUMP":"1"})
for l in err.splitlines():
    if "[tail]" in l or "[zeros]" in l:
        print(l[:520])
