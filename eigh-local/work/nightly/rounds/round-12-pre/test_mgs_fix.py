#!/usr/bin/env python3
"""round-12 前置实验：验证任务书方向（MGS+重归一化）能否真正消除失配。

用法: python test_mgs_fix.py <sim_out.txt> [...]
判据与平台同口径 rtol=atol=5e-3。纯离线：只读已捕获的仿真输出，不碰 submit/。
"""
import sys
import numpy as np

RTOL = ATOL = 5e-3


def mism_of(V, Q):
    tol = ATOL + RTOL * np.abs(Q)
    return int((np.abs(V - Q) / tol > 1.0).sum())


def kahan_sq(x):
    """Kahan 补偿的平方和（float32 输入，float64 累加以便离线复算）。"""
    s = c = np.float64(0.0)
    for v in x:
        a = np.float64(v) * np.float64(v)
        y = a - c
        t = s + y
        c = (t - s) - y
        s = t
    return s + c


def run(path):
    with open(path) as fh:
        head = fh.readline().split()
        n, batch, uplo, seed = (int(head[0]), int(head[1]), int(head[2]), int(head[3]))
        vals = [float(x) for x in fh]
    it = iter(vals)
    t_raw = t_norm = t_mgs = 0
    nbad = 0
    maxcolerr = 0.0
    maxorth = 0.0
    for b in range(batch):
        A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        _w = np.array([next(it) for _ in range(n)])
        V = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        _lam, Q = np.linalg.eigh(A, UPLO=("L" if uplo == 0 else "U"))

        t_raw += mism_of(V, Q)
        if mism_of(V, Q):
            nbad += 1

        # 变体 A：无条件全列归一化（任务书步骤4的“无条件”口径）
        Vn = V.copy()
        for j in range(n):
            s = kahan_sq(Vn[:, j])
            if s > 1e-30:
                Vn[:, j] /= np.sqrt(s)
        t_norm += mism_of(Vn, Q)

        # 变体 B：任务书原算法（条件触发 MGS(k<j) + 高精度重归一化）
        Vm = V.copy()
        for j in range(n):
            s = kahan_sq(Vm[:, j])
            if abs(s - 1.0) > 5e-5:
                for k in range(j):
                    d = float(np.dot(Vm[:, k], Vm[:, j]))
                    if abs(d) > 1e-5:
                        Vm[:, j] -= d * Vm[:, k]
                s = kahan_sq(Vm[:, j])
            if abs(s - 1.0) > 1e-6 and s > 1e-30:
                Vm[:, j] /= np.sqrt(s)
        t_mgs += mism_of(Vm, Q)

        maxcolerr = max(maxcolerr, max(abs(np.linalg.norm(Vm[:, j]) - 1.0) for j in range(n)))
        maxorth = max(maxorth, float(np.abs(Vm.T @ Vm - np.eye(n)).max()))

    print(f"{path.rsplit('/', 1)[-1]}: n={n} batch={batch} uplo={uplo} bad_batches={nbad}/{batch}")
    print(f"   raw mism           = {t_raw}")
    print(f"   normalize-all      = {t_norm}")
    print(f"   brief(MGS+renorm)  = {t_mgs}   <-- 任务书算法")
    print(f"   after-fix max|‖col‖-1| = {maxcolerr:.3e}   max|VᵗV-I| = {maxorth:.3e}")
    return t_mgs


if __name__ == "__main__":
    tot = 0
    for p in sys.argv[1:]:
        tot += run(p)
    print(f"\nALL residual mismatches = {tot}")
