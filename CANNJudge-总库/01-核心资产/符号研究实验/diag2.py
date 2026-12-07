"""diag2.py — 四元对照（同一矩阵）：
  Q1 = jacobi_ref (ref 收敛, NS 重正交)
  Q2 = rr_sim_var(conv='ref', reorth='ns')
  Q3 = rr_sim_var(conv='ref', reorth='none')
  Q4 = rr_sim_var(conv='kernel')
"""
import sys
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, '/tmp/eigh_sign_exp')
from kernel_sim import F32
import exp9
from jacobi_ref import jacobi_eigh

rng = np.random.default_rng(11)


def tri_rand(n):
    A = np.zeros((n, n), dtype=F32)
    A[np.arange(n), np.arange(n)] = rng.uniform(1, 10, n)
    e = rng.uniform(-2, 2, n - 1).astype(F32)
    i = np.arange(n - 1)
    A[i, i + 1] = e; A[i + 1, i] = e
    return A


n = 16
for trial in range(2):
    A = tri_rand(n)
    _, V_sp = sla.eigh(A.astype(np.float64))
    _, Q1 = jacobi_eigh(A, uplo='L', tol=1e-6, max_sweeps=100, dtype=np.float32, reorth=True)
    Q1 = Q1.astype(np.float64)
    Q2 = exp9.rr_sim_var(A, n, conv='ref', reorth='ns')
    Q3 = exp9.rr_sim_var(A, n, conv='ref', reorth='none')
    Q4 = exp9.rr_sim_var(A, n, conv='kernel')
    a1 = np.mean(np.sign(Q1) == np.sign(V_sp))
    a2 = np.mean(np.sign(Q2) == np.sign(V_sp))
    a3 = np.mean(np.sign(Q3) == np.sign(V_sp))
    a4 = np.mean(np.sign(Q4) == np.sign(V_sp))
    print(f"trial{trial}: Q1(jacobi_ref)={a1:.4f}  Q2(rrsim-ref-ns)={a2:.4f}  "
          f"Q3(rrsim-ref-none)={a3:.4f}  Q4(rrsim-kernel)={a4:.4f}")
    print(f"         Q1 vs Q2 元素同号率 = {np.mean(np.sign(Q1)==np.sign(Q2)):.4f}")
