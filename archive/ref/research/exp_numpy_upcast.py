# -*- coding: utf-8 -*-
"""Is numpy.linalg.eigh on float32 really computing in single precision?

We compare (a) numpy's float32 output and (b) scipy's genuine ssyevd float32
output against the float32 rounding of a float64 computation.  The library whose
output coincides with the rounded float64 result is not doing fp32 arithmetic.
"""
import numpy as np
import scipy.linalg as sla

f32 = np.float32
rng = np.random.default_rng(11)
n = 256
G = rng.standard_normal((n, n)).astype(f32)
A = (G + G.T) * f32(0.5)

w32, V32 = np.linalg.eigh(A)
w64, V64 = sla.eigh(A.astype(np.float64))
s = np.sign((V32.astype(np.float64) * V64).sum(0))
V64a = V64 * s


def d(V):
    V = V.astype(np.float64)
    E = V.T @ V - np.eye(n)
    E = E[~np.eye(n, dtype=bool)]
    return np.abs(E).max(), np.linalg.norm(E)


wS, VS = sla.eigh(A, driver="evd")
print("dtype of numpy output      :", V32.dtype)
print("numpy fp32 vs rounded fp64 : max|dV| = %.3e" % np.abs(V32 - V64a).max())
print("scipy fp32 vs rounded fp64 : max|dV| = %.3e" % np.abs(VS - V64a).max())
print("numpy defect               : max %.3e  fro %.3e" % d(V32))
print("scipy defect               : max %.3e  fro %.3e" % d(VS))
print("rounded-fp64 defect        : max %.3e  fro %.3e" % d(V64a.astype(f32)))
