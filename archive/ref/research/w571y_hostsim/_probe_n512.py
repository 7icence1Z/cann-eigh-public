import sys, time, numpy as np
sys.path.insert(0, r'D:\cann2026\ref\research\w571y_hostsim')
import hs571y as H
exe = str(H.build(H.HERE / "var_orig", 1))
print("exe", exe)
for n, blocks in [(8,20),(65,40),(257,20)]:
    A = H.fam("random", n, 70000+n)
    t0=time.time()
    try:
        Ao,W,V,err = H.run(exe, A, uplo=0, stats=True, blocks=blocks)
        j = H.judge(A,0,W,V); oc=H.occ(j)
        ub=[l for l in err.splitlines() if l.startswith("[HS] UB total")]
        print("n=%d blocks=%d dt=%.1fs fin=%s lam_occ=%.4g orth_occ=%.4g recon_occ=%.4g %s"%(n,blocks,time.time()-t0,j["fin"],oc["lam"],oc["orth"],oc["recon"], ub))
        print("   W[:3]=",W.ravel()[:3]," Vnorm=",np.linalg.norm(V))
    except Exception as e:
        print("n=%d EXC %s"%(n,str(e)[:500]))