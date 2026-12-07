import sys, numpy as np
sys.path.insert(0, r'D:\cann2026\ref\research\w571y_hostsim')
import hs571y as H
exe = str(H.build(H.HERE / "var_orig", 1))
import scipy.linalg as sla
for n in (23,24,25,40,55,56,57):
  for seed in (1,2,3):
    A = H.fam("random", n, seed)
    Ao,W,V,err = H.run(exe, A, uplo=0, stats=True, blocks=20)
    ref = sla.eigh(H.a_eff(A,0), driver="ev", eigvals_only=True)
    w = W.ravel()
    j = H.judge(A,0,W,V); oc=H.occ(j)
    # permutation test
    perm_err = np.max(np.abs(np.sort(w)-ref)/(1+np.abs(ref)))
    print("n=%-3d seed=%d lam_occ=%-8.3g sorted_lam_occ=%-9.3g mono=%s"%(n,seed,oc["lam"],perm_err/1e-4,bool(np.all(np.diff(w)>=-1e-9))))