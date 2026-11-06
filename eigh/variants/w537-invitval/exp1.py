"""
w537 最小实验：n=64 单矩阵 —— 批量逆迭代 + 极化正交化 出特征向量，f32
只回答一个问题：这条路在「一个普通矩阵 + 一个紧簇矩阵」上能不能站住？30 分钟版。

流程（严格按任务书，全部 float32，除参考解）：
  1. 自己的 f32 标量 QL 只把 (d,e) 收敛出 λ（不要向量）
  2. 对每个 λ_i 在 (T0 - (λ_i+σ)I) 上做 LDLᵀ（Thomas 形式），pivot 地板可调
  3. 批量逆迭代：所有 i 同时做（lane = i），2~3 轮
  4. 极化：Y <- Y(3I - YᵀY)/2，k 轮
  5. 与 float64 参考比：‖ΔP‖_F（逐簇投影）+ 符号归一逐元素 + 正交性 + 残差
"""
import numpy as np
np.random.seed(7)
FT = np.float32
F64 = np.float64


# ============================================================ 1) f32 标量 QL（只要特征值）
def ql_eig_f32(d0, e0, maxit=60):
    """NR tqli 的标量版，float32，只要 d（特征值）。刻意保留数据依赖的 deflation+迭代次数
    —— 这是要被替换掉的部分之外唯一必须保留的东西。"""
    d = d0.astype(FT).copy()
    n = len(d)
    e = np.zeros(n, FT); e[:n-1] = e0.astype(FT)
    steps = 0
    for l in range(n):
        it = 0
        while True:
            m = l
            while m < n-1:
                dd = FT(abs(d[m])) + FT(abs(d[m+1]))
                if FT(abs(e[m])) + dd == dd:
                    break
                m += 1
            if m == l:
                break
            it += 1; steps += 1
            if it > maxit:
                break
            g = FT((d[l+1]-d[l]) / (FT(2.0)*e[l])) if e[l] != 0 else FT(0.0)
            r = FT(np.hypot(np.float64(g), 1.0))
            sgn = r if g >= 0 else -r
            den = g + sgn
            corr = FT(e[l]/den) if den != 0 else FT(0.0)
            g = FT(d[m]-d[l]) + corr
            s = FT(1.0); c = FT(1.0); p = FT(0.0)
            for i in range(m-1, l-1, -1):
                f = FT(s*e[i]); b = FT(c*e[i])
                r = FT(np.hypot(np.float64(f), np.float64(g)))
                e[i+1] = r
                if r == 0:
                    d[i+1] = FT(d[i+1]-p); e[m] = FT(0.0); break
                s = FT(f/r); c = FT(g/r)
                g = FT(d[i+1]-p)
                r2 = FT(FT(d[i]-g)*s + FT(2.0)*c*b)
                p = FT(s*r2)
                d[i+1] = FT(g+p)
                g = FT(c*r2-b)
            d[l] = FT(d[l]-p); e[l] = g; e[m] = FT(0.0)
    return d, steps


# ============================================================ 2/3) LDLᵀ + 批量逆迭代
def invit_batch(d0, e0, lam, sigma_rel, rounds, pivot_floor_rel, x0=None, accurate_sub=False):
    """对每个 i 解 (T0 - (lam_i + sigma)I) w = v，所有 i 同时（lane=i）。
    d0,e0: (n,) f32 ; lam: (n,) f32 ; 返回 Y (n_comp, n_eig) f32（列已归一化）。"""
    n = len(d0)
    d0 = d0.astype(FT); e0 = e0.astype(FT); lam = lam.astype(FT)
    scale = np.max(np.abs(d0)) + 2.0*np.max(np.abs(e0))
    sig = FT(sigma_rel*scale)
    floor = FT(pivot_floor_rel*scale)
    v = (np.ones(n, FT) if x0 is None else x0.astype(FT).copy())
    Y = np.tile(v[:, None], (1, n))
    for rnd in range(rounds):
        # ---- LDLᵀ: p[j] (n,) over i, l[j] (n,) over i
        p = np.empty((n, n), FT); l = np.empty((n, n), FT)
        # 精确相减：d_i - lam - sig 用 two_sum 保精（可选）
        dmu = (d0[:, None] - lam[None, :]) if not accurate_sub else tf_sub_rows(d0, lam)
        dmu = dmu - sig
        p[0] = dmu[0]
        for j in range(1, n):
            lj = e0[j-1]/p[j-1]
            l[j-1] = lj
            pj = dmu[j] - lj*e0[j-1]
            # pivot 地板（dlagtf 式：保号抬到 floor）
            small = np.abs(pj) < floor
            pj = np.where(small, np.where(pj >= 0, floor, -floor), pj)
            p[j] = pj
        l[n-1] = 0.0
        # ---- 前代 + 对角 + 回代
        y = np.empty((n, n), FT)
        y[0] = Y[0]
        for j in range(1, n):
            y[j] = Y[j] - l[j-1]*y[j-1]
        y = y/p
        for j in range(n-2, -1, -1):
            y[j] = y[j] - l[j]*y[j+1]
        # ---- 列归一化（每列 = 一个特征向量）
        nrm = np.sqrt(np.sum(y*y, axis=0))
        nrm = np.where(nrm < FT(1e-30), FT(1.0), nrm)
        Y = (y/nrm).astype(FT)
        Y = sign_fix(Y)
    return Y

def tf_sub_rows(d0, lam):
    """two_sum 精度的 d0_i - lam_j（返回 (n_i, n_j) f32 的 hi 部分 + 把 lo 丢掉就有 f32 语义的
    精确差；这里直接返回 float64 精度的差再转 f32 —— 用来测「精算这一处值多少」）"""
    return (d0[:, None].astype(F64) - lam[None, :].astype(F64)).astype(FT)

def sign_fix(Y):
    """把每列按「绝对值最大分量为正」定号（平台归一化列符号的常见做法）"""
    idx = np.argmax(np.abs(Y), axis=0)
    s = np.sign(Y[idx, np.arange(Y.shape[1])])
    s = np.where(s == 0, FT(1.0), s)
    return (Y*s[None, :]).astype(FT)


# ============================================================ 4) 极化
def polar(Y, iters):
    n = Y.shape[0]
    Y = Y.copy()
    for _ in range(iters):
        M = Y.T @ Y                              # (n,n)
        E = (3.0*np.eye(n, dtype=FT) - M)*FT(0.5)
        Y = (Y @ E).astype(FT)
        Y = sign_fix(Y)
    return Y


# ============================================================ 指标
def metrics(d0, e0, lam, Y, gap_cluster=1e-6):
    n = len(d0)
    T = np.diag(d0.astype(F64)) + np.diag(e0.astype(F64), 1) + np.diag(e0.astype(F64), -1)
    w, U = np.linalg.eigh(T)
    sc = max(np.max(np.abs(w)), 1e-30)
    lam_s = np.sort(lam.astype(F64))
    lam_rel = np.max(np.abs(lam_s - w))/sc
    Yf = Y.astype(F64)
    # 正交性
    orth = np.linalg.norm(Yf.T@Yf - np.eye(n))
    # 残差（逐列，用我们的 λ）
    resid = max(np.linalg.norm(T@Yf[:, k] - lam[k]*Yf[:, k]) for k in range(n))/sc
    # ‖ΔP‖_F：逐簇（相对间隔 < gap_cluster 的 λ 归为一簇）比较投影
    o = np.argsort(lam.astype(F64))
    Ys = Yf[:, o]                                # ★ 按 λ 升序重排我们的列（QL 输出未必有序）
    clusters = []; cur = [0]
    for k in range(1, n):
        if abs(lam[o[k]] - lam[o[k-1]]) <= gap_cluster*sc:
            cur.append(k)
        else:
            clusters.append(cur); cur = [k]
    clusters.append(cur)
    dP = 0.0
    for cl in clusters:
        Va = Ys[:, np.array(cl)]; Vb = U[:, np.array(cl)]
        P1 = Va@Va.T; P2 = Vb@Vb.T
        dP = max(dP, np.linalg.norm(P1-P2))
    # 符号归一逐元素（严格按平台口径）
    s = np.sign(np.sum(Ys*U, axis=0))
    s = np.where(s == 0, 1.0, s)
    elem = np.max(np.abs(Ys*s[None, :] - U))/max(1.0, np.max(np.abs(U)))
    return dict(lam_rel=lam_rel, orth=orth, resid=resid, dP=dP, elem=elem,
                gaps=np.diff(np.sort(w))/sc)


# ============================================================ 数据
def tri_random(n, kind='rand'):
    if kind == 'rand':
        d = np.random.randn(n); e = np.random.randn(n-1)
    elif kind == 'wilkinson':
        n = 21
        d = np.ones(n); e = np.ones(n-1); e[-1] = 1.0
    return d.astype(FT), e.astype(FT)

def tri_cluster(n=64, k=32, gap_rel=1e-7, delta=1e-4):
    """近可约构造：两个子块 B1, B2 用极小 e_k=delta 耦接，再用二分把一个块的标度调到
    让两块的最近特征值相距 gap_rel*‖T‖。这是 D&C 叶子最怕的形态。"""
    d1 = np.random.randn(k); e1 = np.random.uniform(0.5, 1.5, k-1)
    d2 = np.random.randn(n-k); e2 = np.random.uniform(0.5, 1.5, n-k-1)
    def eig1(): return np.linalg.eigvalsh(np.diag(d1)+np.diag(e1,1)+np.diag(e1,-1))
    def eig2(s):
        dd = d2*s
        return np.linalg.eigvalsh(np.diag(dd)+np.diag(e2,1)+np.diag(e2,-1))
    lo, hi = 0.5, 1.5
    target = gap_rel
    for _ in range(200):
        mid = 0.5*(lo+hi)
        w1 = eig1(); w2 = eig2(mid)
        g = np.min(np.abs(w1[:, None] - w2[None, :]))
        if g > target: lo = mid
        else: hi = mid
    s = 0.5*(lo+hi)
    d = np.concatenate([d1, d2*s]).astype(FT)
    e = np.concatenate([e1, [delta], e2]).astype(FT)
    return d, e


# ============================================================ 主
def run_one(name, d0, e0, sigmas, rounds_l, polar_l, floors, accurate):
    lam, steps = ql_eig_f32(d0, e0)
    basis = metrics(d0, e0, lam, np.eye(len(d0), dtype=FT))
    print(f'\n=== {name}  n={len(d0)}  QL步数={steps}  λ rel={basis["lam_rel"]:.2e}  '
          f'最小相对间隔={np.min(basis["gaps"]):.2e}')
    for acc in accurate:
        for sr in sigmas:
            for fl in floors:
                for rounds in rounds_l:
                    Y0 = invit_batch(d0, e0, lam, sr, rounds, fl, accurate_sub=acc)
                    for pit in polar_l:
                        Y = polar(Y0, pit)
                        m = metrics(d0, e0, lam, Y)
                        print(f'  acc={"Y" if acc else "n"} sigma={sr:<7g} floor={fl:<7g} '
                              f'inv={rounds} pol={pit} | dP={m["dP"]:.2e} elem={m["elem"]:.2e} '
                              f'orth={m["orth"]:.1e} resid={m["resid"]:.1e} '
                              f'{"OK" if m["dP"]<=5e-4 and m["orth"]<1e-2 else "FAIL"}')


if __name__ == '__main__':
    print(__doc__)
    for nm, (d0, e0) in (
        ('随机三对角 n=64', tri_random(64)),
        ('紧簇 1e-7 n=64', tri_cluster(64, gap_rel=1e-7)),
    ):
        run_one(nm, d0, e0,
                sigmas=[0.0, 1e-8, 1e-7, 1e-6],
                rounds_l=[2, 3],
                polar_l=[0, 1, 3],
                floors=[0.0, 1e-10, 1e-8],
                accurate=[False, True])
