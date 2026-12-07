# -*- coding: utf-8 -*-
"""Genuine fp32 orthogonality losses (no upcasting).

WARNING discovered in this session: ``numpy.linalg.eigh`` / ``numpy.linalg.qr``
on float32 input return float32 *outputs* but the LAPACK computation is not
single precision (residuals are ~30x smaller than a genuine ssyevd run and the
eigenvectors differ from scipy's ssyevd by up to 0.46).  Every number below is
therefore produced with ``scipy.linalg`` (which really calls ssyevd/ssyev/
sgeqrf), and each row prints the eigen-residual so that the reader can verify
that the arithmetic really was fp32 (~c*n*u0*||A||).

Conventions: u0 = 2^-24 = 5.96e-8 (unit roundoff), u = 2^-23 (the brief's "u").
"""
import numpy as np
import scipy.linalg as sla

f32 = np.float32
u0 = 2.0 ** -24
u = 2.0 ** -23


def sym(A):
    return (A + A.T) * f32(0.5)


def defect(V):
    V = np.asarray(V, dtype=np.float64)
    n = V.shape[0]
    E = V.T @ V - np.eye(n)
    off = E[~np.eye(n, dtype=bool)]
    return np.abs(off).max(), np.linalg.norm(E, "fro"), np.sqrt((off ** 2).mean())


def residual(A, w, V):
    Af = A.astype(np.float64)
    Vf = V.astype(np.float64)
    R = Af @ Vf - Vf * w.astype(np.float64)
    return np.linalg.norm(R, "fro") / (np.linalg.norm(Af, "fro") * A.shape[0])


def families(n, rng):
    G = rng.standard_normal((n, n)).astype(f32)
    yield "random", sym(G)
    Q, _ = sla.qr(rng.standard_normal((n, n)).astype(f32), mode="economic")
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
    rng = np.random.default_rng(20261104)
    print(f"u0=2^-24={u0:.4e}  u(brief)=2^-23={u:.4e}")
    print("\n=== [1] V from SSYEVD (D&C + SORMTR), genuine fp32 ===")
    h = (f"{'n':>4} {'family':<9} {'max|off|':>10} {'max/u':>7} {'||E||_F':>10} "
         f"{'FRO/u':>7} {'FRO/(n u0)':>11} {'res/u':>7}")
    print(h)
    for n in (16, 32, 64, 128, 256):
        for name, A in families(n, rng):
            mo = fr = rm = rs = 0.0
            for _ in range(3):
                w, V = sla.eigh(A, driver="evd")
                a, b, c = defect(V)
                mo, fr, rm = max(mo, a), max(fr, b), max(rm, c)
                rs = max(rs, residual(A, w, V))
            print(f"{n:>4} {name:<9} {mo:>10.3e} {mo/u:>7.2f} {fr:>10.3e} "
                  f"{fr/u:>7.1f} {fr/(n*u0):>11.4f} {rs:>7.1f}")

    print("\n=== [2] Q from SGEQRF+SORGQR (pure product of n reflections), fp32 ===")
    print(f"{'n':>4} {'max|off|':>10} {'max/u0':>7} {'||E||_F':>10} {'FRO/u0':>8} "
          f"{'FRO/(sqrt(n)u0)':>16}")
    for n in (16, 32, 64, 128, 256):
        mo = fr = 0.0
        for _ in range(3):
            A = rng.standard_normal((n, n)).astype(f32)
            Q, R = sla.qr(A, mode="economic")
            a, b, _ = defect(Q)
            mo, fr = max(mo, a), max(fr, b)
        print(f"{n:>4} {mo:>10.3e} {mo/u0:>7.2f} {fr:>10.3e} {fr/u0:>8.1f} "
              f"{fr/(np.sqrt(n)*u0):>16.3f}")

    print("\n=== [3] V = Q1 * Q2, both near-orthogonal, fp32 sgemm ===")
    print("    exact-arithmetic identity: ||E_prod||_F <= ||E_1||_F + ||E_2||_F")
    print(f"{'n':>4} {'d(Q1)':>10} {'d(Vt)':>10} {'d(prod)':>10} {'sum':>10} "
          f"{'prod/sum':>8} {'prod_exact':>11} {'gemm_part':>10} {'gemm/(n u0)':>12}")
    for n in (64, 128, 256):
        A = rng.standard_normal((n, n)).astype(f32)
        Q1, _ = sla.qr(A, mode="economic")
        B = rng.standard_normal((n, n)).astype(f32)
        Vt, _ = sla.qr(B, mode="economic")
        d1 = defect(Q1)[1]
        d2 = defect(Vt)[1]
        P = (Q1 @ Vt).astype(f32)
        dp = defect(P)[1]
        Pex = Q1.astype(np.float64) @ Vt.astype(np.float64)
        dpe = defect(Pex)[1]
        print(f"{n:>4} {d1:>10.3e} {d2:>10.3e} {dp:>10.3e} {d1+d2:>10.3e} "
              f"{dp/(d1+d2):>8.3f} {dpe:>11.3e} {dp-dpe:>10.3e} {(dp-dpe)/(n*u0):>12.3f}")


if __name__ == "__main__":
    main()
