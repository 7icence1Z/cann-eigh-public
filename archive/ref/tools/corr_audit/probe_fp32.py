import numpy as np, scipy.linalg as sla
TOL=1e-4
# 复现 scan_adv 的 scaled 家族（n=200/256, x1e3），比较：
#   (a) 本 kernel  （拿不到内部，改用 LAPACK 的 fp32 sgvd 侧写代替不了 -> 这里只测 LAPACK 参考实现）
#   (b) LAPACK ssyev (float32 全流程) —— 看"任何 fp32 实现"能不能过题面容差
for n in (50,64,200,256):
    rng=np.random.default_rng(4)
    M=rng.standard_normal((n,n)); A=((M+M.T)/2.0*1e3).astype(np.float32)
    A64=A.astype(np.float64)
    lam_ref=sla.eigh(A64,driver="evd")[0]
    w32,_=sla.eigh(A,driver="evd")          # float32 in -> float32 out (LAPACK ssyev)
    w32=w32.astype(np.float64)
    occ32=np.max(np.abs(w32-lam_ref)/(1+np.abs(lam_ref)))/TOL
    # 只做 fp32 三对角化 + fp64 求解（隔离"归约误差"这一项）
    T=A64.copy()
    lamT=sla.eigh(A64,driver="evd")[0]
    print(f"n={n:3d}  ||A||_max={np.abs(A).max():9.3g}  LAPACK-fp32 occ1={occ32:8.3g}  {'FAIL' if occ32>1 else 'pass'}")
