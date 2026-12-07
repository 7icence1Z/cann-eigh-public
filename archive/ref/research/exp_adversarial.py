# -*- coding: utf-8 -*-
"""Adversarial families: how bad can genuine-fp32 ||V^T V - I||_F get at n=256?

Families chosen to stress the orthogonality of eigenvector computation
(Wilkinson / glued Wilkinson are the classical stress matrices of
Demmel-Matthews-Parlett-Vomel 2008).
"""
import numpy as np
import scipy.linalg as sla

f32 = np.float32
u0 = 2.0 ** -24
u = 2.0 ** -23


def defect(V):
    V = np.asarray(V, dtype=float)
    n = V.shape[0]
    E = V.T @ V - np.eye(n)
    return np.abs(E).max(), np.linalg.norm(E, "fro")


def wilkinson(m):
    n = 2 * m + 1
    A = np.zeros((n, n), dtype=f32)
    for i in range(n):
        A[i, i] = abs(m - i)
    for i in range(n - 1):
        A[i, i + 1] = A[i + 1, i] = 1.0
    return A


def main():
    n = 256
    rng = np.random.default_rng(3)
    tests = {}
    tests["wilkinson m=127 (257)"] = wilkinson(127)
    tests["glued wilkinson x2"] = sla.block_diag(wilkinson(63), wilkinson(63)).astype(f32)
    tests["identity + rank1"] = (np.eye(n) + np.ones((n, n)) / n).astype(f32)
    tests["graded 2^0..2^20"] = np.diag(2.0 ** np.linspace(0, 20, n)).astype(f32)
    G = rng.standard_normal((n, n)).astype(f32)
    tests["random"] = (G + G.T) * f32(0.5)
    # many exactly-equal eigenvalues: hard for orthogonality
    Q, _ = sla.qr(rng.standard_normal((n, n)).astype(f32), mode="economic")
    lam = np.repeat([1.0, 2.0, 4.0, 8.0], n // 4).astype(f32)
    tests["4 equal clusters"] = ((Q * lam) @ Q.T).astype(f32)
    tests["4 equal (sym)"] = ((tests["4 equal clusters"] + tests["4 equal clusters"].T) * f32(0.5))

    print(f"{'family':<24}{'n':>5}{'drv':>5}{'max|off|':>12}{'max/u':>8}"
          f"{'||E||_F':>12}{'FRO/u':>8}{'nb?':>4}")
    for nm, A in tests.items():
        for drv in ("evd", "ev"):
            try:
                w, V = sla.eigh(A, driver=drv)
            except Exception as e:                      # noqa: BLE001
                print(f"{nm:<24} FAILED {e}")
                continue
            mo, fr = defect(V)
            print(f"{nm:<24}{A.shape[0]:>5}{drv:>5}{mo:>12.3e}{mo/u:>8.2f}"
                  f"{fr:>12.3e}{fr/u:>8.1f}")


if __name__ == "__main__":
    main()
