# -*- coding: utf-8 -*-
"""fp32 Jacobi vs Householder: does the orthogonality defect grow with the
NUMBER of rotations (n^2/2 for Jacobi) or only with n?

Motivation (task brief, Q1): a cyclic Jacobi run at n=256 applies
n(n-1)/2 = 32640 plane rotations, yet empirically gives the *best*
orthogonality.  If orthogonality errors accumulated linearly (or even as a
random walk) in the number of rotations, Jacobi would be ~sqrt(n) times
worse than the n-reflection Householder product.  This script measures it.
"""
import numpy as np

f32 = np.float32
u0 = 2.0 ** -24


def sym(A):
    return (A + A.T) * f32(0.5)


def jacobi_fp32(A, Vdt=np.float32, sweeps=12, tol=1e-7):
    """Classic cyclic Jacobi.  A in fp32; V accumulated in dtype Vdt.
    Returns eigenvalues (diag), V, number of rotations, number of sweeps."""
    A = A.copy().astype(f32)
    n = A.shape[0]
    V = np.eye(n, dtype=Vdt)
    nrot = 0
    off = np.sqrt(np.sum((A - np.diag(np.diag(A))) ** 2))
    scale = np.sqrt(np.sum(A * A))
    for sw in range(sweeps):
        if off <= tol * scale:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = float(A[p, q])
                if apq == 0.0:
                    continue
                app = float(A[p, p])
                aqq = float(A[q, q])
                # angle computed in fp64, then rounded  (the "reliable rotation"
                # recipe of Bindel-Demmel-Kahan-Marques); this isolates the
                # *accumulation* error, which is what this experiment is about
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 if tau >= 0 else -1.0) / (abs(tau) + np.sqrt(1.0 + tau * tau))
                c = f32(1.0 / np.sqrt(1.0 + t * t))
                s = f32(t) * c
                # rotate columns/rows p,q of A
                Ap = A[:, p].copy()
                Aq = A[:, q].copy()
                A[:, p] = c * Ap - s * Aq
                A[:, q] = s * Ap + c * Aq
                Ap = A[p, :].copy()
                Aq = A[q, :].copy()
                A[p, :] = c * Ap - s * Aq
                A[q, :] = s * Ap + c * Aq
                # accumulate V  (V <- V G)
                Vp = V[:, p].copy()
                Vq = V[:, q].copy()
                V[:, p] = c * Vp - s * Vq
                V[:, q] = s * Vp + c * Vq
                nrot += 1
        off = np.sqrt(np.sum((A - np.diag(np.diag(A))) ** 2))
    return np.diag(A).copy(), V, nrot, sw + 1


def defect(V):
    V = V.astype(np.float64)
    n = V.shape[0]
    E = V.T @ V - np.eye(n)
    off = E[~np.eye(n, dtype=bool)]
    return np.abs(off).max(), np.linalg.norm(E, "fro")


def main():
    rng = np.random.default_rng(7)
    print(f"u0=2^-24={u0:.4e}")
    print(f"{'n':>4} {'method':<26} {'rotations':>10} {'max|off|':>10} "
          f"{'||E||_F':>10} {'FRO/u0':>8} {'FRO/(sqrt(n)u0)':>16}")
    for n in (16, 32, 64, 128, 256):
        G = rng.standard_normal((n, n)).astype(f32)
        A = sym(G)
        # reference: Householder via LAPACK
        w, Vh = np.linalg.eigh(A)
        mo, fr = defect(Vh)
        print(f"{n:>4} {'LAPACK ssyevd (HH+DC)':<26} {0:>10} {mo:>10.3e} "
              f"{fr:>10.3e} {fr/u0:>8.1f} {fr/(np.sqrt(n)*u0):>16.3f}")
        # fp32 Jacobi, V in fp32
        w2, V2, nrot, sw = jacobi_fp32(A, np.float32)
        mo, fr = defect(V2)
        print(f"{n:>4} {'Jacobi fp32, V in fp32':<26} {nrot:>10} {mo:>10.3e} "
              f"{fr:>10.3e} {fr/u0:>8.1f} {fr/(np.sqrt(n)*u0):>16.3f}")
        # fp32 Jacobi, V in fp64 (isolates accumulation-of-rotations form error)
        if n <= 128:
            w3, V3, nrot, sw = jacobi_fp32(A, np.float64)
            mo, fr = defect(V3)
            print(f"{n:>4} {'Jacobi fp32, V in fp64':<26} {nrot:>10} {mo:>10.3e} "
                  f"{fr:>10.3e} {fr/u0:>8.1f} {fr/(np.sqrt(n)*u0):>16.3f}")
        print()


if __name__ == "__main__":
    main()
