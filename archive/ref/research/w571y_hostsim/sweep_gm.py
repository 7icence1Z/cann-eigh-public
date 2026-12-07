import sys, time, numpy as np
sys.path.insert(0, r'D:\cann2026\ref\research\w571y_hostsim')
import hs571y as H
exe = r'D:\cann2026\ref\research\w571y_hostsim\.cache\b_e88e4f976228\kmt.exe'
print("exe", exe, flush=True)
CELLS=[(201,20),(210,20),(220,20),(240,20),(255,20),(256,20),
       (300,20),(384,20),(512,20),(511,20),
       (112,40),(120,40),(150,40),(176,40),(199,40),(73,40)]
for n,b in CELLS:
    A = H.fam("random", n, 70000+n)[None,:,:]
    t0=time.time()
    try:
        Ao, W, V, err = H.run(exe, A, uplo=0, blocks=b)
        W1=np.asarray(W).reshape(n)
        j=H.judge(A[0],0,W1,V[0]); oc=H.occ(j)
        ok = j["fin"] and oc["lam"]<=1 and oc["orth"]<=1 and oc["recon"]<=1
        empty = bool(np.all(W1==0))
        ub=[l for l in err.splitlines() if l.startswith("[HS] UB total")]
        print("n=%-4d b=%-2d %-5s ub=%-7d W0=%-5s lam=%-9.3g orth=%-9.3g rec=%-9.3g %5.1fs"
              %(n,b,"pass" if ok else "FAIL", int(ub[0].split("=")[1].split("B")[0]) if ub else -1,
                empty,oc["lam"],oc["orth"],oc["recon"],time.time()-t0), flush=True)
    except Exception as e:
        print("n=%-4d b=%-2d EXC %s"%(n,b,str(e)[:160]), flush=True)