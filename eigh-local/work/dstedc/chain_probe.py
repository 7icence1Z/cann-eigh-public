"""链路验证：自研三对角化 + LAPACK stedc + 自研回溯 vs numpy.linalg.eigh
目的：确认 dstedc 路线链路正确（不实现 dstedc 本身，用 scipy 直调 LAPACK）
判据：反号列 = 0
"""
import numpy as np, scipy.linalg as sla, sys
sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/work/householder')
import chain_fix as C
R = C.mk_R(53)

def chain(A, driver):
    n = A.shape[0]
    d, e, tau, Vh = C.tridiag(A, R)
    d = np.array([float(x) for x in d]); e = np.array([float(x) for x in e])
    ev, Z = sla.eigh_tridiagonal(d, e, lapack_driver=driver)
    order = np.argsort(ev)
    ev = np.array(ev)[order]; Z = np.array(Z)[:, order]
    V = np.zeros((n, n))
    for col in range(n):
        out = [float(Z[i, col]) for i in range(n)]
        for k in range(n - 3, -1, -1):
            bta = float(tau[k])
            if bta == 0.0: continue
            beg = k + 1
            pr = out[beg]
            for i in range(beg + 1, n):
                pr = R(pr + R(float(Vh[k][i]) * out[i]))
            pr = R(pr * bta)
            out[beg] = R(out[beg] - pr)
            for i in range(beg + 1, n):
                out[i] = R(out[i] - R(float(Vh[k][i]) * pr))
        V[:, col] = out
    return ev, V

for n in (16, 24, 25, 26, 32, 50, 64):
    tot_er = tot_ed = tot = 0
    for seed in range(4):
        rng = np.random.default_rng(seed)
        Q0, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = Q0 @ np.diag(np.sort(rng.uniform(-9, 9, n))) @ Q0.T
        A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)
        wg, Vg = np.linalg.eigh(A)
        _, Ver = chain(A, 'stev')
        _, Ved = chain(A, 'stevd')
        tot_er += sum(1 for j in range(n) if np.dot(Ver[:, j], Vg[:, j]) < 0)
        tot_ed += sum(1 for j in range(n) if np.dot(Ved[:, j], Vg[:, j]) < 0)
        tot += n
    print(f"n={n:3d}: stev 反号 {tot_er:3d}/{tot} ({tot_er/tot:5.1%}) | stevd 反号 {tot_ed:3d}/{tot} ({tot_ed/tot:5.1%})")
