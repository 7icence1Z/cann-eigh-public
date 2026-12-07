"""diag.py — 轮数诊断：为什么 X1/X3 与 RR-sim 不同？跑多少 sweeps？"""
import sys
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, '/tmp/eigh_sign_exp')
from kernel_sim import KernelSim, F32
sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/ref')
from jacobi_ref import jacobi_eigh

F32d = np.float32
rng = np.random.default_rng(11)


def tri_rand(n):
    A = np.zeros((n, n), dtype=F32d)
    A[np.arange(n), np.arange(n)] = rng.uniform(1, 10, n)
    e = rng.uniform(-2, 2, n - 1).astype(F32d)
    i = np.arange(n - 1)
    A[i, i + 1] = e; A[i + 1, i] = e
    return A


n = 16
for trial in range(3):
    A = tri_rand(n)
    _, V_sp = sla.eigh(A.astype(np.float64))
    # jacobi_ref（RR-sim, ref 收敛, reorth=True）— 记录 info
    w, Qrr, info = jacobi_eigh(A, uplo='L', tol=1e-6, max_sweeps=100,
                               dtype=np.float32, reorth=True, return_info=True)
    Qrr = Qrr.astype(np.float64)
    ag_rr = np.mean(np.sign(Qrr) == np.sign(V_sp))
    print(f"trial{trial}: jacobi_ref sweeps={info['sweeps']} converged={info['converged']} "
          f"final_off={info['final_off_ratio_max']:.2e} agree={ag_rr:.4f}")

    # kernel_sim 串行（记录 sweeps 需要加——用 hack：包装）
    sim = KernelSim(n, sym_mode='raw')
    w, Qk = sim.solve(A, 'L')
    ag_k = np.mean(np.sign(Qk) == np.sign(V_sp))
    print(f"         kernel_sim(serial) agree={ag_k:.4f}")

    # 关键诊断：jacobi_ref 只跑 1 sweep 时的对齐率 vs 跑满
    w1, Q1 = jacobi_eigh(A, uplo='L', tol=1e-6, max_sweeps=1, dtype=np.float32, reorth=True)
    ag1 = np.mean(np.sign(Q1.astype(np.float64)) == np.sign(V_sp))
    w5, Q5 = jacobi_eigh(A, uplo='L', tol=1e-6, max_sweeps=5, dtype=np.float32, reorth=True)
    ag5 = np.mean(np.sign(Q5.astype(np.float64)) == np.sign(V_sp))
    print(f"         jacobi_ref max_sweeps=1 agree={ag1:.4f}; =5 agree={ag5:.4f}")
