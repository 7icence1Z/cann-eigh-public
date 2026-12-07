"""exp10.py — kernel_sim 的枚举顺序对照：serial vs rr（逐对即时）+ jacobi_ref（RR 同时）。"""
import sys
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, '/tmp/eigh_sign_exp')
sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/ref')
from kernel_sim import KernelSim, F32
from jacobi_ref import jacobi_eigh

rng = np.random.default_rng(113)

def tri_rand(n):
    A = np.zeros((n, n), dtype=F32)
    A[np.arange(n), np.arange(n)] = rng.uniform(1, 10, n)
    e = rng.uniform(-2, 2, n - 1).astype(F32)
    i = np.arange(n - 1)
    A[i, i + 1] = e; A[i + 1, i] = e
    return A

def lap_scaled(n):
    A = np.zeros((n, n), dtype=F32)
    A[np.arange(n), np.arange(n)] = rng.uniform(2.5, 6, n)
    e = np.full(n - 1, -1.0, dtype=F32)
    i = np.arange(n - 1)
    A[i, i + 1] = e; A[i + 1, i] = e
    return A

def run(n, trials):
    print(f"=== n={n} trials={trials} ===", flush=True)
    for cname, ctor in {'tri_rand': tri_rand, 'lap_scaled': lap_scaled}.items():
        r_serial, r_rr, r_ref = [], [], []
        for t in range(trials):
            A = ctor(n)
            _, V_sp = sla.eigh(A.astype(np.float64))
            Qs = KernelSim(n, pair_order='serial').solve(A, 'L')[1]
            Qr = KernelSim(n, pair_order='rr').solve(A, 'L')[1]
            _, Qf = jacobi_eigh(A, uplo='L', tol=1e-6, max_sweeps=100, dtype=np.float32, reorth=True)
            r_serial.append(np.mean(np.sign(Qs) == np.sign(V_sp)))
            r_rr.append(np.mean(np.sign(Qr) == np.sign(V_sp)))
            r_ref.append(np.mean(np.sign(Qf) == np.sign(V_sp)))
            print(f"  [{cname} {t+1}/{trials}] serial={r_serial[-1]:.3f} rrseq={r_rr[-1]:.3f} jacobi_ref={r_ref[-1]:.3f}", flush=True)
        print(f"--- {cname} n={n}: serial={np.mean(r_serial):.4f}  rr-seq={np.mean(r_rr):.4f}  RR-sim(ref)={np.mean(r_ref):.4f}", flush=True)

if __name__ == '__main__':
    n = int(sys.argv[1]); trials = int(sys.argv[2])
    run(n, trials)
