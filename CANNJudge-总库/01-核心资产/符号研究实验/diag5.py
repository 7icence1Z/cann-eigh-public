"""diag5.py — jacobi_ref 本尊 vs preview：逐 sweep 对拍（找分歧 sweep）。"""
import sys
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, '/tmp/eigh_sign_exp')
sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/ref')
from kernel_sim import F32
from kernel_rrsim_preview import rrsim_solve, tri_rand
from jacobi_ref import jacobi_eigh

rng = np.random.default_rng(11)
n = 16
A = tri_rand(n)
_, V_sp = sla.eigh(A.astype(np.float64))

print("sweeps | max|dQ|(raw) | sign差 | 各自对齐率")
for k in (1, 2, 3, 4, 5):
    _, QJ = jacobi_eigh(A, uplo='L', tol=1e-6, max_sweeps=k, dtype=np.float32, reorth=True)
    QJ = QJ.astype(np.float64)
    QP = rrsim_solve(A, n, max_sweeps=k)
    dq = np.abs(QJ - QP).max()
    sign_diff = np.mean(np.sign(QJ) != np.sign(QP))
    aJ = np.mean(np.sign(QJ) == np.sign(V_sp))
    aP = np.mean(np.sign(QP) == np.sign(V_sp))
    print(f"  k={k}: max|dQ|={dq:.3e}  sign差={sign_diff:.3f}  ref={aJ:.3f}  prev={aP:.3f}")
