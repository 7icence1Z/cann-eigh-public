"""exp14.py — Householder+STEQR 路线 vs 各 LAPACK driver 的符号谱。

假设 H3：平台 golden ≈ dsytrd(Householder 三对角化) + dsteqr 类三对角求解。
用 scipy.linalg.lapack 直接调 dsytrd/dsteqr/dorgtr，构造"手工完整管线"，比较其符号
与各 driver 的一致率；并检查该管线是否与某个 driver 逐位一致（同族）。
"""
import numpy as np
import scipy.linalg as sla
from scipy.linalg import lapack

rng = np.random.default_rng(77)

def tri_rand(n):
    A = np.zeros((n, n))
    A[np.arange(n), np.arange(n)] = rng.uniform(1, 10, n)
    e = rng.uniform(-2, 2, n - 1)
    i = np.arange(n - 1)
    A[i, i + 1] = e
    A[i + 1, i] = e
    return A.astype(np.float32)

def rand_sym(n):
    X = rng.standard_normal((n, n))
    return ((X + X.T) / 2).astype(np.float32)

def manual_householder_steqr(A):
    """手工管线：dsytrd（三对角化）→ dsteqr（QL）→ dorgtr（V 反变换）。
    注意 dsteqr 的 z 输入约定：需提供三对角化产生的"隐式 Q"？——其实标准用法：
    dsytrd 返回 d, e, tau；若需 V，则 dorgtr('N',...) 生成 Q；
    然后 dsteqr('V', d, e, Q) 原地更新为特征向量。"""
    n = A.shape[0]
    A64 = A.astype(np.float64).copy()
    # dsytrd: 输出 d, e, tau 及 householder 向量（存 A 的下三角/上三角）
    d, e, tau, work, info = lapack.dsytrd(A64, lower=1)
    assert info == 0
    # Q = H1 H2 ... （累积的显式正交矩阵）
    Q, work2, info2 = lapack.dorgtr(A64, tau, 'N', lower=1)
    assert info2 == 0
    # dsteqr: 三对角 QL/QR 迭代，'V' 对 Q 做反变换
    d2, e2, V, work3, info3 = lapack.dsteqr(1, d, e, z=Q)
    assert info3 == 0
    # 排序
    order = np.argsort(d2)
    return d2[order], V[:, order]

def rank_agree(a, b):
    return float(np.mean(np.sign(a) == np.sign(b)))

if __name__ == '__main__':
    n = 16
    print(f"=== exp14: Householder+STEQR 管线 vs drivers （n={n}，各 5 次）===")
    drivers = {
        'scipy_evr': lambda A: sla.eigh(A.astype(np.float64), driver='evr')[1],
        'scipy_evd': lambda A: sla.eigh(A.astype(np.float64), driver='evd')[1],
        'scipy_ev': lambda A: sla.eigh(A.astype(np.float64), driver='ev')[1],
        'scipy_evx': lambda A: sla.eigh(A.astype(np.float64), driver='evx')[1],
        'numpy': lambda A: np.linalg.eigh(A.astype(np.float64))[1],
    }
    for cname, ctor in {'tri_rand': tri_rand, 'random': rand_sym}.items():
        res = {k: [] for k in drivers}
        self_check = []
        for t in range(5):
            A = ctor(n)
            _, V_man = manual_householder_steqr(A)
            for k, f in drivers.items():
                V = f(A)
                res[k].append(rank_agree(V_man, V))
            # 手工管线的 λ 精度 sanity
            d_ref = sla.eigh(A.astype(np.float64))[0]
            d_man, _ = manual_householder_steqr(A)
            self_check.append(np.max(np.abs(d_man - d_ref)))
        print(f"\n--- {cname} ---")
        for k in drivers:
            v = res[k]
            print(f"  manual_vs_{k:10s}: mean={np.mean(v):.4f}  (max λ err {np.max(self_check):.2e})")
