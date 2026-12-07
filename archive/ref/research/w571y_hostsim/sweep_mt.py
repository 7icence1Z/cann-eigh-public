import sys, time, numpy as np
sys.path.insert(0, r'D:\cann2026\ref\research\w571y_hostsim')
import hs571y as H
exe = r'D:\cann2026\ref\research\w571y_hostsim\.cache\b_e88e4f976228\kmt.exe'
CELLS = [(72,1,40),(80,1,40),(96,1,40),(128,1,40),(200,1,40),
         (200,2,40),(200,4,40),(200,20,40),(200,3,40),
         (65,1,40),(100,1,40),(127,1,40),
         (193,1,20),(256,1,20),(256,64,20),(24,3,20),(16,64,20),(257,1,20)]
def cells_for(n,batch,seed):
    if batch==1: return H.fam("random", n, seed)[None,:,:]
    return np.stack([H.fam("random", n, seed*100+j) for j in range(batch)])
print("exe", exe, flush=True)
A0 = H.fam("random", 8, 1)
_, Wt, Vt, _ = H.run(exe, A0, uplo=0, blocks=1)
print("probe shapes: W", np.shape(Wt), "V", np.shape(Vt), flush=True)
for n, batch, b in CELLS:
    A = cells_for(n,batch,90000+n)
    t0 = time.time()
    try:
        Ao, W, V, err = H.run(exe, A, uplo=0, stats=False, blocks=b)
        Wm = np.asarray(W).reshape(batch, n)
        occs=[]
        for j in range(batch):
            oc = H.occ(H.judge(A[j],0,Wm[j],V[j])); occs.append(oc)
        ok = all(o["lam"]<=1 and o["orth"]<=1 and o["recon"]<=1 for o in occs)
        mx = {k: max(o[k] for o in occs) for k in ("lam","orth","recon")}
        ub=[l for l in err.splitlines() if l.startswith("[HS] UB total")]
        print("n=%-4d batch=%-2d b=%-2d %-5s ub=%-7d lam=%-9.3g orth=%-9.3g rec=%-9.3g %6.1fs"
              % (n,batch,b,"pass" if ok else "FAIL", int(ub[0].split("=")[1].split("B")[0]) if ub else -1,
                 mx["lam"], mx["orth"], mx["recon"], time.time()-t0), flush=True)
    except Exception as e:
        print("n=%-4d batch=%-2d b=%-2d EXC %6.1fs %s" % (n,batch,b,time.time()-t0,str(e)[:200]), flush=True)
print("=== clu2 gap=1e-4 (judge-like) ===", flush=True)
for n,b in [(24,20),(40,20),(56,20),(48,20),(64,20),(65,40),(100,40),(128,40),(200,40),(256,20)]:
    A = H.fam("clu2", n, 555+n, gap=1e-4)
    t0=time.time()
    try:
        Ao, W, V, err = H.run(exe, A, uplo=0, blocks=b)
        j=H.judge(A,0,np.asarray(W).reshape(n),V); oc=H.occ(j)
        ok = j["fin"] and oc["lam"]<=1 and oc["orth"]<=1 and oc["recon"]<=1
        print("clu2 n=%-4d b=%-2d %-5s lam=%-9.3g orth=%-9.3g rec=%-9.3g %6.1fs"
              % (n,b,"pass" if ok else "FAIL",oc["lam"],oc["orth"],oc["recon"],time.time()-t0), flush=True)
    except Exception as e:
        print("clu2 n=%-4d b=%-2d EXC %s" % (n,b,str(e)[:200]), flush=True)