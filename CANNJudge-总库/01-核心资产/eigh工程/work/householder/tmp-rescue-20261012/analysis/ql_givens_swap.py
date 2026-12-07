#!/usr/bin/env python3
"""ql_givens_swap.py — 最小改动判别：NR 块结构 + **LAPACK dlartg**（c,s ≥ 0）（2026-10-12）

思路（承接三模型建议）：
  ql_ablation.py 已证明「NR-tqli 结构 + NR 的 Givens」在 f64 下与 LAPACK dstev 反号 **53.2%**。
  两套实现的主要离散差异就在 **Givens 的构造约定**：
    · NR : c = g/f; r = sqrt(1+c²); e[i+1] = f*r; s = 1/r; c *= s      （c,s 可正可负）
    · LAPACK: (c,s,r) = dlartg(g, f)，其中 c = |f|/h ≥ 0, s = |g|/h ≥ 0, r = SIGN(h,f)，且 e[i+1] = r
  本脚本只把 Givens 换成 LAPACK 约定，其余（shift、更新式、块搜索）保持 NR 结构 ⇒ 看反号率是否 → 0。
用法：/home/wzh/go/cannjudge/pyvenv/bin/python ql_givens_swap.py
"""
import numpy as np
import scipy.linalg as sla


def dlartg_lapack(f, g):
    """LAPACK dlartg：c,s ≥ 0；r = SIGN(hypot(f,g), f)"""
    if g == 0.0:
        return 1.0, 0.0, f
    if f == 0.0:
        return 0.0, 1.0, g
    f1, g1 = abs(f), abs(g)
    scale = max(f1, g1)
    fs, gs = f1 / scale, g1 / scale
    hh = np.sqrt(fs * fs + gs * gs)
    h = scale * hh
    return fs / hh, gs / hh, float(np.copysign(h, f))


def ql_swap(d_in, e_in, n):
    """NR 块结构 + LAPACK Givens"""
    d = np.concatenate([[0.0], np.array(d_in, dtype=np.float64)])
    e = np.concatenate([[0.0], np.array(e_in, dtype=np.float64), [0.0]])
    Z = np.eye(n + 1)
    for l in range(1, n + 1):
        it = 0
        while True:
            it += 1
            if it > 50 * n:
                break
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
            s = 1.0
            c = 1.0
            p = 0.0
            for i in range(m - 1, l - 1, -1):
                f = s * e[i]
                b = c * e[i]
                c, s, r = dlartg_lapack(g, f)      # ★ 只改这里
                if i != m - 1:
                    e[i + 1] = r
                g = d[i + 1] - p
                r2 = (d[i] - g) * s + 2.0 * c * b
                p = s * r2
                d[i + 1] = g + p
                g = c * r2 - b
                for k in range(1, n + 1):
                    fz = Z[k, i + 1]
                    Z[k, i + 1] = s * Z[k, i] + c * fz
                    Z[k, i] = c * Z[k, i] - s * fz
            d[l] = d[l] - p
            e[l] = g
            e[m] = 0.0
    return d[1:n + 1], Z[1:n + 1, 1:n + 1]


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
    print("=== NR 块结构 + LAPACK dlartg  vs  scipy stev：同 (d,e) 逐列符号差 ===")
    rng = np.random.default_rng(20261012)
    tot = []
    for n in (8, 15, 16):
        for t in range(3):
            Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
            lam = np.sort(np.linspace(-float(n), float(n), n) + rng.uniform(-0.05, 0.05, n))
            A = Q @ np.diag(lam) @ Q.T
            A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)
            d, e = tridiag_dlarfg(A)
            wa, Za = sla.eigh_tridiagonal(d, e, lapack_driver='stev')
            wb, Zb = ql_swap(d, e, n)
            oa = np.argsort(wa); ob = np.argsort(wb)
            Za = Za[:, oa]; Zb = Zb[:, ob]
            neg = sum(1 for j in range(n) if float(np.dot(Za[:, j], Zb[:, j])) < 0)
            dl = float(np.abs(wa[oa] - wb[ob]).max())
            tot.append(neg / n)
            print(f"  n={n:2d} t={t}: 反号 {neg:2d}/{n}   λ差={dl:.1e}")
    print()
    print(f"--- 平均反号率 = {np.mean(tot):.1%} （对照：NR Givens 版 = 53.2%）---")


if __name__ == "__main__":
    main()
