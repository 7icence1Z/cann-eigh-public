#!/usr/bin/env python3
"""ql_ablation.py — 定位符号差出自哪一步：三对角化 还是 QL 约定（2026-10-12，零额度）

依据三模型（haiku/luna）建议：
  不要只看平台 pr —— 把链路拆开逐阶段与 LAPACK 对齐，先定位差异发生在哪一步。

链路：A --(三对角化)--> (d,e) --(QL/D&C)--> Z --(回溯)--> Q
  · 我们的三对角化 = dlarfg 约定（alpha = -sign(x1)*norm），已校准（λ(T)=λ(A) 1e-15）
  · 我们的 QL = NR-tqli 结构；已知「f64 下与 numpy 差 ~50%」⇒ 嫌疑在**约定**

本脚本：
  1) 用我们的 dlarfg 三对角化得 (d,e)
  2) 对同一 (d,e) 分别求特征向量：
       a) scipy.linalg.eigh_tridiagonal(d, e, driver='stev')  ← 真 LAPACK dstev(含 dsteqr/QL)
       b) 我们的 NR-tqli（f64）
  3) 比 a 与 b 的逐列符号
判读：
  · a≠b  ⇒ **我们的 QL 约定 ≠ LAPACK** ⇒ M1/M1-TF 失败的真因是**约定**（加精度无用）
  · a==b  ⇒ 约定没问题 ⇒ 嫌疑转向精度/其他环节
用法：/home/wzh/go/cannjudge/pyvenv/bin/python ql_ablation.py
"""
import numpy as np
import scipy.linalg as sla

EPS = 2.220446049250313e-16


def tridiag(A):
    """dlarfg 约定 Householder 三对角化（与 LAPACK dsytrd 一致；此前已校准）"""
    n = A.shape[0]
    W = np.array(A, dtype=np.float64)
    d = np.zeros(n); e = np.zeros(max(n - 1, 0)); tau = np.zeros(n)
    for k in range(n - 2):
        beg = k + 1
        x = W[beg:n, k]
        nrm = np.linalg.norm(x)
        if nrm == 0.0:
            continue
        alpha = -np.sign(x[0]) * nrm
        W[beg, k] = x[0] - alpha
        v = W[beg:n, k] / W[beg, k]
        beta = 2.0 / np.dot(v, v)
        tau[k] = beta; e[k] = alpha
        w = beta * W[beg:n, beg:n] @ v
        corr = -0.5 * beta * np.dot(v, w)
        w = w + corr * v
        W[beg:n, beg:n] -= np.outer(w, v) + np.outer(v, w)
        W[beg, k] = alpha
    if n >= 2:
        e[n - 2] = W[n - 1, n - 2]
    d = np.diag(W).copy()
    return d, e


def nr_tqli(d_in, e_in, n):
    """我们的 QL（NR tqli 结构，1-based 翻译）：与 M1/M1-TF 同源约定"""
    d = np.concatenate([[0.0], np.array(d_in, dtype=np.float64)])
    e = np.concatenate([[0.0], np.array(e_in, dtype=np.float64), [0.0]])
    Z = np.eye(n + 1)
    for l in range(1, n + 1):
        for _ in range(300):
            m = l
            while m <= n - 1:
                dd = abs(d[m]) + abs(d[m + 1])
                if abs(e[m]) + dd == dd:
                    break
                m += 1
            if m == l:
                break
            g = (d[l + 1] - d[l]) / (2.0 * e[l])
            r = np.hypot(g, 1.0)
            g = d[m] - d[l] + e[l] / (g + np.copysign(r, g))
            s = 1.0; c = 1.0; p = 0.0
            for i in range(m - 1, l - 1, -1):
                f = s * e[i]; b = c * e[i]
                if abs(f) >= abs(g):
                    c = g / f; r = np.sqrt(1.0 + c * c); e[i + 1] = f * r; s = 1.0 / r; c *= s
                else:
                    s = f / g; r = np.sqrt(1.0 + s * s); e[i + 1] = g * r; c = 1.0 / r; s *= c
                g = d[i + 1] - p
                r = (d[i] - g) * s + 2.0 * c * b
                p = s * r
                d[i + 1] = g + p
                g = c * r - b
                for k in range(1, n + 1):
                    fz = Z[k, i + 1]
                    Z[k, i + 1] = s * Z[k, i] + c * fz
                    Z[k, i] = c * Z[k, i] - s * fz
            d[l] = d[l] - p
            e[l] = g
            e[m] = 0.0
    w = d[1:n + 1]
    Zm = Z[1:n + 1, 1:n + 1]
    return w, Zm


def main():
    rng = np.random.default_rng(20261012)
    print("=== 同一 (d,e)：LAPACK dstev(QL) vs 我们的 NR-tqli —— 逐列符号差 ===")
    tot = []
    for n in (8, 15, 16, 24):
        for t in range(3):
            Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
            lam = np.sort(np.linspace(-float(n), float(n), n) + rng.uniform(-0.05, 0.05, n))
            A = Q @ np.diag(lam) @ Q.T
            A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)   # 平台风格 f32 输入
            d, e = tridiag(A)
            # a) LAPACK
            wa, Za = sla.eigh_tridiagonal(d, e, lapack_driver='stev')
            # b) 我们的
            wb, Zb = nr_tqli(d, e, n)
            oa = np.argsort(wa); ob = np.argsort(wb)
            Za = Za[:, oa]; Zb = Zb[:, ob]
            neg = sum(1 for j in range(n) if float(np.dot(Za[:, j], Zb[:, j])) < 0)
            dl = float(np.abs(wa[oa] - wb[ob]).max())
            tot.append(neg / n)
            print(f"  n={n:2d} t={t}: 反号 {neg:2d}/{n}   λ差={dl:.1e}")
    print()
    print(f"--- 平均反号率 = {np.mean(tot):.1%} ---")
    print("判读：若显著 >0 ⇒ **我们的 QL 约定 ≠ LAPACK dsteqr** ⇒ M1/M1-TF 失败的真因是约定（非精度）。")
    print("⇒ 下一步：把 QL 换成严格 LAPACK dsteqr 约定（不需要 dstedc），再重跑 M1 系列。")


if __name__ == "__main__":
    main()
