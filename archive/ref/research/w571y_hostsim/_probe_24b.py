import sys, numpy as np
sys.path.insert(0, r'D:\cann2026\ref\research\w571y_hostsim')
import hs571y as H, scipy.linalg as sla
exe = str(H.build(H.HERE / "var_orig", 1))
for n in (24,40):
    A = H.fam("random", n, 1)
    Ao,W,V,err = H.run(exe, A, uplo=0, stats=True, blocks=20)
    Ae = H.a_eff(A,0); ref = sla.eigh(Ae, driver="ev", eigvals_only=True)
    Vr = sla.eigh(Ae, driver="ev")[1]
    w = W.ravel()
    print("n=%d"%n)
    print("  W  =", np.array2string(w, precision=5, max_line_width=200))
    print("  ref=", np.array2string(ref, precision=5, max_line_width=200))
    print("  diff idx:", np.argsort(-np.abs(w-ref))[:6], " maxdiff=", np.max(np.abs(w-ref)))
    # V check: overlap with ref vectors
    ov = np.abs(Vr.T @ V)
    print("  |Vr^T V| diag(first 6):", np.array2string(np.diag(ov)[:6], precision=4))
    print("  |Vr^T V| max offdiag:", np.max(ov - np.diag(np.diag(ov))))
    # Rayleigh quotient of A on V columns
    R = np.einsum('ij,jk,ki->i', V, Ae, V) if False else np.diag(V.T @ Ae @ V)
    print("  Rayleigh diag(V^T A V):", np.array2string(R, precision=5, max_line_width=200))
    print("  |R-W| max =", np.max(np.abs(R-w)), " |R-ref| max=", np.max(np.abs(R-ref)))
    # eigen-residual per column
    res = np.linalg.norm(Ae @ V - V*w, axis=0)
    print("  per-col residual: first 8", np.array2string(res[:8], precision=3), " max=", res.max())