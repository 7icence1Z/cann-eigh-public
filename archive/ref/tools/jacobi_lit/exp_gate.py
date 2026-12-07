#!/usr/bin/env python3
"""W571y_LIT_BULK_JACOBI 的判定门实验（literature agent，仅离线数值，不实现 kernel）。

目的：回答"循环 Jacobi 路线在硬约束（逐元素匹配参考特征向量）下能不能活"。
硬约束：element-wise isclose(V, V_ref, atol=1e-4, rtol=1e-4)，命中率必须 = 100%。
参考：scipy.linalg.eigh(A32, driver='evd')（真 ssyevd，与 W571y_B2R13 判据④同口径）。

E0  收敛：每 sweep 的 off_F/||A||_F，需要几个 sweep
E1  判定门（核心）：cluster(gap) 族上 Jacobi 的逐元素 pr，扫 gap 找悬崖
E2  机理：受污染对的旋转角 vs off_stop/gap
E3  工作量：Jacobi 与 B2 在同一种"元素级"计数下的比值
"""
import sys
import numpy as np
import scipy.linalg as sla

ATOL = RTOL = 1e-4


# ---------------------------------------------------------------- 矩阵族
def rand_orth(n, rng):
    A = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(A)
    return Q * np.sign(np.diag(R))


def fam_cluster(n, seed, gap=2.5e-4, k=2):
    """与 w571y_needrep/abl.py::cluster_gap 逐字同族：
    d = linspace(-1,1)，d[p:p+k] = d[p] + gap*arange(k)，A = Q diag(d) Q^T，fp32。"""
    rng = np.random.default_rng(seed)
    d = np.arange(n, dtype=np.float64) * (2.0 / max(n - 1, 1)) - 1.0
    p = n // 3
    d[p:p + k] = d[p] + gap * np.arange(k)
    Q = rand_orth(n, rng)
    return (Q @ np.diag(d) @ Q.T).astype(np.float32)


def fam_gauss(n, seed):
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((n, n))
    return ((B + B.T) / 2).astype(np.float32)


# ---------------------------------------------------------------- 调度表
def rounds(n):
    """circle method；返回 [[(p,q),...], ...]，每轮 n//2 对、轮内不相交。"""
    m = n if n % 2 == 0 else n + 1
    circle = list(range(m))
    out = []
    for _ in range(m - 1):
        pairs = []
        for i in range(m // 2):
            a, b = circle[i], circle[m - 1 - i]
            if a < n and b < n:
                pairs.append((a, b))
        out.append(pairs)
        circle = [circle[0]] + [circle[-1]] + circle[1:-1]
    return out


# ---------------------------------------------------------------- Jacobi
def jacobi_f32(A0, tol_off=1e-6, max_sweeps=12, trace=False):
    """循环（round-robin）Jacobi，纯 fp32，向量化（lane = 旋转对）。
    真实对称矩阵全程维护，返回 (d, V, sweeps, off_traj)。"""
    A = np.array(A0, dtype=np.float32, copy=True)
    n = A.shape[0]
    V = np.eye(n, dtype=np.float32)
    sch = rounds(n)
    nrm = np.float32(np.sqrt(np.sum(A.astype(np.float64) ** 2)))
    traj = []
    off = np.float32(np.sqrt(np.sum(A.astype(np.float64) ** 2)
                             - np.sum(np.diag(A).astype(np.float64) ** 2)))
    traj.append(float(off / nrm))
    sw = 0
    while sw < max_sweeps and off / nrm > tol_off:
        sw += 1
        for pairs in sch:
            if not pairs:
                continue
            p = np.array([a for a, _ in pairs], dtype=np.intp)
            q = np.array([b for _, b in pairs], dtype=np.intp)
            app = A[p, p].copy()
            aqq = A[q, q].copy()
            apq = A[p, q].copy()
            zero = (apq == 0.0)
            apq_s = np.where(zero, np.float32(1.0), apq)
            tau = (aqq - app) / (np.float32(2.0) * apq_s)
            # t = sign(tau)/(|tau| + sqrt(1+tau^2))，branchless（apq==0 时置 0）
            t = np.sign(tau) / (np.abs(tau) + np.sqrt(np.float32(1.0) + tau * tau))
            t = np.where(zero, np.float32(0.0), t).astype(np.float32)
            c = (np.float32(1.0) / np.sqrt(np.float32(1.0) + t * t)).astype(np.float32)
            s = (t * c).astype(np.float32)
            # 列相：B = J^T A
            Bp = A[:, p].copy()
            Bq = A[:, q].copy()
            A[:, p] = c * Bp - s * Bq
            A[:, q] = s * Bp + c * Bq
            # 行相：A' = B J（对 p,q 两行用当前（=B）行）
            Rp = A[p, :].copy()
            Rq = A[q, :].copy()
            A[p, :] = c[:, None] * Rp - s[:, None] * Rq
            A[q, :] = s[:, None] * Rp + c[:, None] * Rq
            # 特征向量 V <- V J（只列相）
            Vp = V[:, p].copy()
            Vq = V[:, q].copy()
            V[:, p] = c * Vp - s * Vq
            V[:, q] = s * Vp + c * Vq
        d = np.diag(A)
        off = np.float32(np.sqrt(max(0.0, np.sum(A.astype(np.float64) ** 2)
                                      - np.sum(d.astype(np.float64) ** 2))))
        traj.append(float(off / nrm))
    d = np.diag(A)
    o = np.argsort(d)
    return d[o], V[:, o], sw, traj


# ---------------------------------------------------------------- 判据
def pr_sign(V, Vref, colset=None):
    """逐列符号对齐后逐元素 isclose 命中率。返回 (pr, 最差列命中率, 最差列号)。"""
    n = V.shape[0]
    cols = range(n) if colset is None else colset
    tot = hit = 0
    worst = 1.0
    wj = -1
    for j in cols:
        a = V[:, j].astype(np.float64)
        b = Vref[:, j].astype(np.float64)
        s = 1.0 if float(np.dot(a, b)) >= 0.0 else -1.0
        ok = np.isclose(a * s, b, atol=ATOL, rtol=RTOL)
        tot += ok.size
        hit += int(ok.sum())
        r = float(ok.mean())
        if r < worst:
            worst, wj = r, j
    return hit / tot, worst, wj


def sign_canon(V):
    """列内 argmax|.| 为正（我方 kernel B3 的约定）。"""
    V = V.copy()
    for j in range(V.shape[1]):
        k = int(np.argmax(np.abs(V[:, j])))
        if V[k, j] < 0:
            V[:, j] = -V[:, j]
    return V


# ---------------------------------------------------------------- E0
def E0():
    print("=" * 78)
    print("E0  收敛：需要几个 sweep（判据 off_F/||A||_F <= 1e-6；官方 cheevj 用 1e-6 档）")
    print(f"{'n':>4} {'族':>9} {'sweep':>6} {'off/||A||_F 逐 sweep':>10}")
    for n in (16, 32, 64):
        for fam, name in ((fam_gauss, "gauss"), (fam_cluster, "cluster")):
            A = fam(n, 12345)
            d, V, sw, traj = jacobi_f32(A, tol_off=1e-6, max_sweeps=12)
            print(f"{n:>4} {name:>9} {sw:>6}   " +
                  " ".join(f"{x:.2e}" for x in traj[:9]))
    print()


# ---------------------------------------------------------------- E1
def E1():
    print("=" * 78)
    print("E1  判定门：cluster 族上「Jacobi vs scipy fp32 evd」逐元素 pr（必须 = 1.000000）")
    print(f"{'n':>4} {'gap':>9} {'seed':>4} {'pr(V_jac)':>10} {'最差列':>7} "
          f"{'pr(fp64ref)':>12} {'sweep':>6}")
    rows = []
    n = 64
    for gap in (2.5e-2, 2.5e-3, 1e-3, 5e-4, 2.5e-4, 1e-5):
        aggs = []
        for seed in (12345, 7, 2024):
            A = fam_cluster(n, seed, gap=gap)
            w32, V32 = sla.eigh(A, driver='evd')          # 参考 = 真 ssyevd
            w64, V64 = sla.eigh(A.astype(np.float64))     # 稳健参考
            dj, Vj, sw, _ = jacobi_f32(A)
            pr32, worst32, wj = pr_sign(Vj, V32)
            pr64, _, _ = pr_sign(Vj, V64)
            aggs.append((pr32, worst32, pr64))
            if seed == 12345:
                print(f"{n:>4} {gap:>9.1e} {seed:>4} {pr32:>10.6f} {worst32:>7.3f} "
                      f"{pr64:>12.6f} {sw:>6}")
        m = np.mean([a[0] for a in aggs])
        rows.append((gap, m))
    print("\n  按 gap 平均 pr（n=64, 3 seed）：")
    for gap, m in rows:
        flag = "  <-- 判死" if m < 1.0 else ""
        print(f"    gap={gap:>8.1e}   pr={m:.6f}{flag}")
    print()


# ---------------------------------------------------------------- E2
def E2():
    print("=" * 78)
    print("E2  机理：近简并对的『计算向量 vs 参考向量』夹角，与 off_stop/gap 的关系")
    print(f"{'n':>4} {'gap':>9} {'off_abs':>10} {'off/gap':>8} "
          f"{'sinθ(对)':>10} {'该对 pr':>8}")
    n = 64
    for gap in (2.5e-3, 5e-4, 2.5e-4, 1e-5):
        A = fam_cluster(n, 12345, gap=gap)
        w32, V32 = sla.eigh(A, driver='evd')
        dj, Vj, sw, traj = jacobi_f32(A)
        # 定位簇：参考谱里最近的一对
        p = int(np.argmin(np.diff(w32)))
        Z = Vj[:, [p, p + 1]]
        Zr = V32[:, [p, p + 1]]
        # 子空间夹角（2x2）：sinθ = || (I-Zr Zr^T) Z ||_2
        M = Z - Zr @ (Zr.T @ Z)
        s2 = np.linalg.svd(M, compute_uv=False)
        sinth = float(s2[0])
        off_abs = traj[-1] * float(np.sqrt(np.sum(A.astype(np.float64) ** 2)))
        prp, _, _ = pr_sign(Vj, V32, colset=[p, p + 1])
        print(f"{n:>4} {gap:>9.1e} {off_abs:>10.2e} {off_abs / gap:>8.2f} "
              f"{sinth:>10.2e} {prp:>8.3f}")
    print()


# ---------------------------------------------------------------- E3
def E3():
    print("=" * 78)
    print("E3  工作量：同一把『元素级』尺子（1 元素更新 = 1）")
    print(f"{'n':>4} {'Jacobi 元素/sweep':>18} {'S':>4} {'Jacobi 总':>12} "
          f"{'n^3':>10} {'倍数(n^3)':>10}")
    for n in (16, 32, 64, 128):
        # 每 sweep：旋转 n(n-1)/2 个；每个旋转改 2 行 A(2n) + 2 列 A(2n) 的并
        # （2x2 块重复计） + V 的 2 列(2n) => 6n-4 个元素
        per_sweep = (n * (n - 1) // 2) * (6 * n - 4)
        S = {16: 5, 32: 6, 64: 7, 128: 8}[n]
        print(f"{n:>4} {per_sweep:>18} {S:>4} {per_sweep * S:>12} "
              f"{n ** 3:>10} {per_sweep * S / n ** 3:>10.2f}")
    print()
    print("  对照（同一把尺子，B2 现状）：Householder 三对角化 4/3 n^3 + 形成 Q 4/3 n^3")
    print("  + 隐式 QL 累积 ~2n^3 => 约 4.7 n^3；B2 实测每核 20 416 条语句 × 64 lane")
    print("  = 1.31e6 元素 / n^3 = 262144 => 5.0 n^3（n=64）。")
    print()


def main():
    np.seterr(all='ignore')
    E0()
    E1()
    E2()
    E3()


if __name__ == '__main__':
    main()
