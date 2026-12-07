# -*- coding: utf-8 -*-
"""Same matrix, same machine, different LAPACK drivers, fp32.

Q4 of the brief asks whether "forming Q1 explicitly" (xORGTR + GEMM) differs in
accuracy from "applying it implicitly" (xORMTR).  LAPACK exposes both through
scipy.linalg.eigh(driver=...):

  driver='ev'  -> SSYEV  : SSYTRD + SORGTR (form Q1, 4/3 n^3) + SGEMM (2 n^3)
  driver='evd' -> SSYEVD : SSYTRD + SSTEDC (D&C) + SORMTR (apply Q1, 2 n^3)
  driver='evr' -> SSYEVR : MRRR, back-transformation applied per eigenvector
  driver='evx' -> SSYEVX : bisection + inverse iteration (+ reorthogonalisation)

We measure ||V^T V - I||_F and the residual, always in fp64 from the fp32 output.
"""
import numpy as np
import scipy.linalg as sla

f32 = np.float32
u0 = 2.0 ** -24


def sym(A):
    return (A + A.T) * f32(0.5)


def defect(V):
    V = np.asarray(V, dtype=np.float64)
    n = V.shape[0]
    E = V.T @ V - np.eye(n)
    off = E[~np.eye(n, dtype=bool)]
    return np.abs(off).max(), np.linalg.norm(E, "fro")


def fams(n, rng):
    G = rng.standard_normal((n, n)).astype(f32)
    yield "random", sym(G)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)).astype(f32))
    lam = np.ones(n, dtype=f32)
    lam[: n // 8] = np.linspace(1.0, 1.0 + 1e-4, n // 8)
    yield "cluster", sym(((Q * lam) @ Q.T).astype(f32))
    idx = np.arange(n)
    yield "toeplitz", (0.5 ** np.abs(idx[:, None] - idx[None, :])).astype(f32)
    A = np.zeros((n, n), dtype=f32)
    A[np.arange(n), np.arange(n)] = 2.0
    A[np.arange(n - 1), np.arange(1, n)] = -1.0
    A[np.arange(1, n), np.arange(n - 1)] = -1.0
    yield "laplace", A


def main():
    print(f"u0 = 2^-24 = {u0:.4e}")
    print(f"{'n':>4} {'family':<9} {'driver':<5} {'max|off|':>10} "
          f"{'||E||_F':>10} {'FRO/u0':>9} {'FRO/(sqrt(n)u0)':>16}")
    rng = np.random.default_rng(11)
    for n in (64, 128, 256):
        for name, A in fams(n, rng):
            for drv in ("ev", "evd", "evr", "evx"):
                try:
                    w, V = sla.eigh(A, driver=drv)
                except Exception as e:            # noqa: BLE001
                    print(f"{n:>4} {name:<9} {drv:<5} FAILED {e}")
                    continue
                mo, fr = defect(V)
                print(f"{n:>4} {name:<9} {drv:<5} {mo:>10.3e} {fr:>10.3e} "
                      f"{fr/u0:>9.1f} {fr/(np.sqrt(n)*u0):>16.3f}")
        print()


if __name__ == "__main__":
    main()
