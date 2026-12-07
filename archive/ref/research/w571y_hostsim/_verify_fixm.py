import sys, numpy as np
sys.path.insert(0, r'D:\cann2026\ref\research\w571y_hostsim')
import hs571y as H
A_ = str(H.build(H.HERE / "var_orig", 1))
B_ = str(H.build(H.HERE / "var_FIXM", 1))
print("orig  exe:", A_)
print("fixM  exe:", B_)
print("%-4s %-7s %-6s | %-28s | %-28s" % ("n","uplo","seed","orig lam/orth/recon occ","FIXM lam/orth/recon occ"))
for n in (23,24,25,39,40,41,55,56,57,64,16,8):
  for uplo in (0,1):
    A = H.fam("random", n, 11)
    line = ""
    for tag, exe in (("orig", A_), ("fixM", B_)):
        Ao,W,V,err = H.run(exe, A, uplo=uplo, stats=True, blocks=20)
        j = H.judge(A, uplo, W, V); oc = H.occ(j)
        line += " %-28s |" % ("%s %-8.3g %-8.3g %-8.3g" % ("FAIL" if ((not j["fin"]) or oc["lam"]>1 or oc["orth"]>1 or oc["recon"]>1) else "pass", oc["lam"], oc["orth"], oc["recon"]))
    print("%-4d %-7d %-6d |%s" % (n, uplo, 11, line), flush=True)