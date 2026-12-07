import sys, time, numpy as np
sys.path.insert(0, r'D:\cann2026\ref\research\w571y_hostsim')
import hs571y as H
exe = str(H.build(H.HERE / "var_orig", 1))
CELLS = [(72,40),(80,40),(100,40),(127,40),(128,40),(150,40),(192,40),(200,40),
         (201,20),(220,20),(255,20),(256,20),(257,20),(300,20),(512,20)]
print("exe", exe, flush=True)
for n, b in CELLS:
    A = H.fam("random", n, 70000+n)
    t0 = time.time()
    try:
        Ao, W, V, err = H.run(exe, A, uplo=0, stats=True, blocks=b)
        j = H.judge(A,0,W,V); oc=H.occ(j)
        ub=[l for l in err.splitlines() if l.startswith("[HS] UB total")]
        fail = (not j["fin"]) or oc["lam"]>1 or oc["orth"]>1 or oc["recon"]>1
        print("n=%-4d b=%-2d %-5s ub=%-7d lam=%-9.3g orth=%-9.3g rec=%-9.3g wzero=%s %5.1fs %s"
              % (n,b,"FAIL" if fail else "pass", int(ub[0].split("=")[1].split("B")[0]) if ub else -1,
                 oc["lam"], oc["orth"], oc["recon"], bool(np.all(W==0)), time.time()-t0, ub), flush=True)
    except Exception as e:
        print("n=%-4d b=%-2d EXC %5.1fs %s" % (n,b,time.time()-t0,str(e)[:300]), flush=True)