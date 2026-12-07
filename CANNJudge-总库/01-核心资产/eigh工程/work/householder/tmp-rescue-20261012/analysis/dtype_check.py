import numpy as np, scipy.linalg as sla
rng = np.random.default_rng(7)
n=16
X = rng.standard_normal((n,n)); A = ((X+X.T)/2)
A32 = A.astype(np.float32)
print("numpy float32 ->", np.linalg.eigh(A32)[1].dtype, np.linalg.eigh(A32)[0].dtype)
for drv in ('ev','evd','evr'):
    w,Q = sla.eigh(A32, driver=drv)
    print(f"scipy(A32, {drv}) -> Q.dtype={Q.dtype} w.dtype={w.dtype}")
print()
print("=== 同一 float32 输入：numpy(ssyevd) vs scipy(ev) 逐元素差异 ===")
w1,Q1 = np.linalg.eigh(A32)
w2,Q2 = sla.eigh(A32, driver='ev')
print("Q2 dtype", Q2.dtype)
Q2f = Q2.astype(np.float32)
d = np.abs(Q1.astype(np.float32) - Q2f)
print("max|dQ| =", d.max(), " mean|dQ| =", d.mean())
dots = np.array([np.dot(Q1.astype(np.float64)[:,j], Q2.astype(np.float64)[:,j]) for j in range(n)])
print("sign_neg =", int((dots<0).sum()), "/", n)
# 题面容差口径的 mismatch 率
for tol in (1e-4, 1e-5, 1e-6):
    m = ~np.isclose(Q1.astype(np.float64), Q2.astype(np.float64), rtol=tol, atol=tol)
    print(f"  rtol=atol={tol:g}: Q mismatch = {m.mean():.4f}")
