#!/usr/bin/env python3
"""dsteqr_strict.py — 严格 LAPACK dsteqr 约定 的 QL 实现（最小验证，2026-10-12）

目标：把"我们自己的 QL"换成**严格 LAPACK dsteqr 约定**后，符号与 LAPACK 对齐（反号率 → 0）。
本脚本**不实现 dstedc**（三模型的共识：不需要）。

与 NR-tqli 的关键差异（这些正是 53.2% 反号的来源）：
  1. **dlartg 约定**：LAPACK 保证 c,s ≥ 0（c=|f|/h, s=|g|/h），r = SIGN(h, f)；NR 允许负 ⇒ 旋转方向不同
  2. **收敛判据**：LAPACK 用 THRESH = max(ULP*|d(m)|, ULP*|d(m+1)|, SAFMIN)；NR 用"吸收判据"
  3. **LEND 块收缩**：LAPACK 维护 LEND 并从右往左收缩（QL 语义）
  4. **迭代控制**：`M < LEND ⇒ E(M)=0`；`M == L ⇒ LEND = M`；否则 `GO TO 20` 继续同一 L

校准（本脚本已内置）：与 scipy.linalg.eigh_tridiagonal(d, e, 'stev') 比逐列符号。
  · 反号率 → 0 ⇒ 约定已对齐 ⇒ 可移植 kernel
  · 仍高 ⇒ 继续按 LAPACK 源码逐行核对

用法：/home/wzh/go/cannjudge/pyvenv/bin/python dsteqr_strict.py
"""
import numpy as np
import scipy.linalg as sla

ULP = 2.220446049250313e-16
SAFMIN = 2.2250738585072014e-308


def dlartg_lapack(f, g):
    """严格 LAPACK dlartg：c,s ≥ 0；r = SIGN(hypot(f,g), f)"""
    if g == 0.0:
        return 1.0, 0.0, f
    if f == 0.0:
        return 0.0, 1.0, g
    f1, g1 = abs(f), abs(g)
    scale = max(f1, g1)
    fs, gs = f1 / scale, g1 / scale
    hh = np.sqrt(fs * fs + gs * gs)
    h = scale * hh
    c = fs / hh          # ≥ 0
    s = gs / hh          # ≥ 0
    r = float(np.copysign(h, f))
    return c, s, r


def dsteqr_strict(d_in, e_in, n):
    """严格按 LAPACK dsteqr 的 QL 分支（1-based 翻译，含 LEND 收缩与 THRESH）"""
    d = np.concatenate([[0.0], np.array(d_in, dtype=np.float64)])
    e = np.concatenate([[0.0], np.array(e_in, dtype=np.float64), [0.0]])
    Z = np.eye(n + 1)

    lend = n
    l = 1
    while l <= n:
        if l == lend:
            # 1x1 块：直接收缩
            lend -= 1
            l += 1
            continue
        # --- 迭代（LAPACK 的标号 20 处）---
        it = 0
        while True:
            it += 1
            if it > 30 * n:               # ★ LAPACK MAXIT = 30*N（防死循环）
                break
            # 找 M
            m = lend                       # 未找到 ⇒ M = LEND
            for mm in range(l, lend):
                thresh = max(ULP * abs(d[mm]), max(ULP * abs(d[mm + 1]), SAFMIN))
                if abs(e[mm]) <= thresh:
                    m = mm
                    break
            if m < lend:
                e[m] = 0.0
            p = d[l]
            if m == l:
                lend = m                   # 块收缩
                break
            # --- 形成 shift ---
            g = (d[l + 1] - d[l]) / (2.0 * e[l])
            r = np.hypot(g, 1.0)
            g = d[m] - d[l] + e[l] / (g + np.copysign(r, g))
            s = 1.0
            c = 1.0
            p = 0.0
            for i in range(m - 1, l - 1, -1):
                f = s * e[i]
                b = c * e[i]
                c, s, r_ = dlartg_lapack(g, f)      # ★ c,s ≥ 0
                if i != m - 1:
                    e[i + 1] = r_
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
            # GO TO 20 ⇒ 继续同一 L 的下一轮
        l += 1
    return d[1:n + 1], Z[1:n + 1, 1:n + 1]


# ---- 三对角化（dlarfg 约定，与 dsytrd 一致）----
def tridiag_dlarfg(A):
    n = A.shape[0]
    W = np.array(A, dtype=np.float64)
    d = np.zeros(n); e = np.zeros(max(n - 1, 0))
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
        e[k] = alpha
        w = beta * W[beg:n, beg:n] @ v
        w = w - (0.5 * beta * np.dot(v, w)) * v
        W[beg:n, beg:n] -= np.outer(w, v) + np.outer(v, w)
        W[beg, k] = alpha
    if n >= 2:
        e[n - 2] = W[n - 1, n - 2]
    return np.diag(W).copy(), e


def main():
    print("=== 严格 LAPACK dsteqr 约定 vs scipy stev：同 (d,e) 逐列符号差 ===")
    rng = np.random.default_rng(20261012)
    tot = []
    for n in (8, 15, 16, 24):
        for t in range(3):
            Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
            lam = np.sort(np.linspace(-float(n), float(n), n) + rng.uniform(-0.05, 0.05, n))
            A = Q @ np.diag(lam) @ Q.T
            A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)
            d, e = tridiag_dlarfg(A)
            wa, Za = sla.eigh_tridiagonal(d, e, lapack_driver='stev')   # 基准
            wb, Zb = dsteqr_strict(d, e, n)
            oa = np.argsort(wa); ob = np.argsort(wb)
            Za = Za[:, oa]; Zb = Zb[:, ob]
            neg = sum(1 for j in range(n) if float(np.dot(Za[:, j], Zb[:, j])) < 0)
            dl = float(np.abs(wa[oa] - wb[ob]).max())
            tot.append(neg / n)
            print(f"  n={n:2d} t={t}: 反号 {neg:2d}/{n}   λ差={dl:.1e}")
    print()
    m = float(np.mean(tot))
    print(f"--- 平均反号率 = {m:.1%} ---")
    print("目标 0% ⇒ 约定已对齐 LAPACK ⇒ 可移植 kernel（仅 n≤24 分流）。")
    if m > 0.01:
        print("仍 >1% ⇒ 还需按 LAPACK dsteqr 源码逐行核对（候选：QL/QR 选择、LEND 语义、旋转方向）。")


if __name__ == "__main__":
    main()
