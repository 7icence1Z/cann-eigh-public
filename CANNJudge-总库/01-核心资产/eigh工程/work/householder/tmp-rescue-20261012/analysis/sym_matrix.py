import numpy as np, scipy.linalg as sla
rng = np.random.default_rng(20261012)
def sym(n):
    X = rng.standard_normal((n,n)); return (X+X.T)/2

print("=== ① numpy 对 float32 输入：内部精度是不是 float64？ ===")
n=16; A=sym(n); A32=A.astype(np.float32)
w32,Q32 = np.linalg.eigh(A32)
w64,Q64 = np.linalg.eigh(A.astype(np.float64))
print("  np.eigh(A32) vs np.eigh(A64) 逐元素一致?", np.array_equal(Q32.astype(np.float64), Q64),
      " max|dQ| =", np.abs(Q32.astype(np.float64)-Q64).max())
print("  λ 一致?", np.array_equal(w32.astype(np.float64), w64))
print()
print("=== ② 各实现对 np.linalg.eigh(A32) 的符号一致率（题面容差 5e-3）===")
for n in (15,16,24):
    for t in range(2):
        A=sym(n); A32=A.astype(np.float32)
        wref,Qref = np.linalg.eigh(A32); ref=Qref.astype(np.float64)
        cands = {
          "np.eigh(A64)":      np.linalg.eigh(A.astype(np.float64)),
          "sla A64 ev":        sla.eigh(A.astype(np.float64), driver='ev'),
          "sla A64 evd":       sla.eigh(A.astype(np.float64), driver='evd'),
          "sla A32 ev":        sla.eigh(A32, driver='ev'),
          "sla A32 evd":       sla.eigh(A32, driver='evd'),
        }
        print(f" n={n:3d} t={t}")
        for k,(w,Q) in cands.items():
            Qf=Q.astype(np.float64)
            dots=np.array([np.dot(ref[:,j],Qf[:,j]) for j in range(n)])
            neg=int((dots<0).sum())
            mism=float((~np.isclose(Qf,ref,rtol=5e-3,atol=5e-3)).mean())
            wet=float(np.abs(w.astype(np.float64)-wref.astype(np.float64)).max())
            print(f"   {k:16s} sign_neg={neg:2d}/{n}  mism@5e-3={mism:.4f}  dλmax={wet:.2e}")
