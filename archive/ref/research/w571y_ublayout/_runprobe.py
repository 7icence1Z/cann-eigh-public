import hashlib
import ubprobe as U
exe_o, kid_o = U.build(r"D:\cann2026\ref\research\w571y_ublayout\var_orig")
exe_p, kid_p = U.build(r"D:\cann2026\ref\research\w571y_ublayout\var_probe")
print("orig kernel", kid_o, "probe kernel", kid_p)
runs = [("P1 probe zeroON", exe_p, {}, ".cache/p1.bin"),
        ("P2 probe zeroOFF", exe_p, {"HS_NO_ZERO_LOOP":"1"}, ".cache/p2.bin"),
        ("O1 orig", exe_o, {}, ".cache/o1.bin")]
res = {}
for tag, exe, env, out in runs:
    e = {"HS_UB_CANARY":"1","EIGH_PHASE_STATS":"1"}; e.update(env)
    A,W,V,err = U.run(exe,256,1,0,0,12345,blocks=1,out=out,env=e)
    h = hashlib.md5(open(out,"rb").read()).hexdigest()
    probe = [l for l in err.splitlines() if "PROBE" in l]
    res[tag] = (h, U.score(A,W,V), probe[0] if probe else "")
    print(tag, "outmd5", h, "score", U.score(A,W,V))
    print("   ", probe[0] if probe else "no probe line")
print("P1==P2 (zero loop is dead?):", res["P1 probe zeroON"][0]==res["P2 probe zeroOFF"][0])
print("P1==O1 (probe does not perturb):", res["P1 probe zeroON"][0]==res["O1 orig"][0])
