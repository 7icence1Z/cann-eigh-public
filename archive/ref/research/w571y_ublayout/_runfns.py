import hashlib
import ubprobe as U
exe_f, kid_f = U.build(r"D:\cann2026\ref\research\w571y_ublayout\var_fns")
print("var_fns kernel", kid_f)
e = {"HS_UB_CANARY":"1","EIGH_PHASE_STATS":"1"}
A,W,V,err = U.run(exe_f,256,1,0,0,12345,blocks=1,out=".cache/f1.bin",env=e)
print("out md5", hashlib.md5(open(".cache/f1.bin","rb").read()).hexdigest())
print("SCORE", U.score(A,W,V))
fns = [(l.split()[2], int(l.split()[3])) for l in err.splitlines() if l.startswith("[UBPROBE] FN ")]
print("FIRED", len(fns))
for n,c in sorted(fns, key=lambda t:-t[1]): print("  %-28s %d" % (n,c))
