#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dc32lib.py -- fp32 分治（D&C / divide & conquer）对称特征分解的数值研究库。

只依赖 numpy + scipy，全部脚本可 `py -3 xxx.py` 直接跑。

提供三个东西：
  1. 与判题程序 **逐字一致**（tools/hostsim/judge.py:33-72）的数据族与三项判据；
  2. 一个可调参的 **D&C 复刻**（numpy 实现，按 netlib dlaed0/dlaed2/dlaed3/dlaed4 的语义）：
        - 工作精度 prec = float32 / float64
        - SMLSIZ（底部块大小）
        - 收缩阈值 TOL 用的 eps（fp32 eps 还是 fp64 eps）  <- 实验 C 的旋钮
        - 是否收缩（deflate on/off）
        - 久期方程的 maxit 与是否允许「不收敛即放弃」
     每个合并节点都记录 (N, K, 迭代次数, 失败数, 极点塌缩数, GEMM flop)，供实验 B/C/D 用；
  3. 三项判据的「占用率」= 实测误差 / 容差（>1 即挂）。

判据（题面，见 tools/hostsim/judge.py:5-8 与 run.py:265-279）：
  1) max_i |lam_i - lam_ref_i| <= 1e-4 + 1e-4*|lam_ref_i|
  2) ||V^T V - I||_F          <= 1e-4
  3) ||A - V Lam V^T||_F      <= 1e-4 * ||A||_F
score_mode=1：12 格全过才计分，一格挂整轮 0 分。

关键事实（本库依赖）：
  * 判题的 A_eff 是 **fp32 输入矩阵本身**（judge.py:72 把 fp32 值升到浮点），
    参考解 lam_ref 是 A_eff 的 fp64 精确特征值（judge.py:78 eigvalsh）。
    => **输入 A 的 fp32 舍入不计入误差**，判据只考核「求解器在 fp32 算术下的误差」。
    这一条决定了风险分析的全部形状（详见 W571y_DC_FP32.md §1）。
"""
import numpy as np

F32 = np.float32
F64 = np.float64
EPS32 = float(np.finfo(np.float32).eps)          # 1.1920929e-07
EPS64 = float(np.finfo(np.float64).eps)          # 2.220446e-16
SQRT2 = np.sqrt(2.0)

TOL1_ATOL = 1e-4
TOL1_RTOL = 1e-4
TOL2 = 1e-4
TOL3 = 1e-4

FAMILIES = ('random', 'cluster', 'tight', 'laplacian', 'scaled')
SHAPES = (15, 16, 50, 64, 200, 256)              # 判题 12 格的真实 n（(n,batch) 的 n）


# =====================================================================
# 1. 数据族：逐字照抄 tools/hostsim/judge.py:33-72
# =====================================================================
def make_A(n, family, seed, garbage=1e6):
    """返回 (A_in(float32, 未选中三角填垃圾), A_eff(float64, 判题用真实矩阵))."""
    rng = np.random.default_rng(seed)
    if family == "random":
        B = rng.standard_normal((n, n))
        A = B + B.T
    elif family == "cluster":
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        d = np.sort(rng.uniform(0.5, 2.5, n))
        for i in range(1, n, 2):
            d[i] = max(d[i], d[i - 1] + 1e-4 * 2.5)
        A = (Q * d) @ Q.T
    elif family == "tight":
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        d = np.sort(rng.uniform(0.5, 2.5, n))
        for i in range(1, n, 2):
            d[i] = max(d[i], d[i - 1] + 1e-6 * 2.5)
        A = (Q * d) @ Q.T
    elif family == "laplacian":
        W = rng.uniform(0.1, 1.0, (n, n))
        W = np.triu(W, 1)
        W = W + W.T
        A = np.diag(W.sum(1)) - W
    elif family == "scaled":
        B = rng.standard_normal((n, n))
        A = (B + B.T) * 1e3
    else:
        raise ValueError(family)
    Ai = A.astype(np.float32)
    Ai = np.tril(Ai) + np.tril(Ai, -1).T        # 严格对称的合法矩阵
    # judge.py 会往未选中三角填 1e6 垃圾；A_eff 只由选中三角补全 => 就是 Ai 本身。
    A_in = Ai.astype(np.float32).copy()
    A_eff = Ai.astype(np.float64)               # = tril + tril^T
    return A_in, A_eff


def reference(A_eff):
    """判题用的 fp64 参考特征值（judge.py:78 np.linalg.eigvalsh，即 dsyevd/LAPACK D&C）。"""
    return np.linalg.eigvalsh(np.asarray(A_eff, dtype=F64))


# =====================================================================
# 2. 三项判据的占用率
# =====================================================================
def occupancy(A_eff, lam, V, w_ref=None):
    """返回 (o1, o2, o3) = 实测误差 / 容差；>1 即该判据挂。

    lam, V 可以是 fp32（判题读进来的就是 fp32），内部升到 fp64 再算
    （judge.py:79-82 也是升到 fp64 算），所以这里不额外引入 fp32 舍入。
    """
    n = A_eff.shape[0]
    A = np.asarray(A_eff, dtype=F64)
    if w_ref is None:
        w_ref = reference(A)
    lam = np.asarray(lam, dtype=F64)
    Vl = np.asarray(V, dtype=F64)
    o1 = float(np.max(np.abs(lam - w_ref) / (TOL1_ATOL + TOL1_RTOL * np.abs(w_ref))))
    o2 = float(np.linalg.norm(Vl.T @ Vl - np.eye(n), 'fro') / TOL2)
    rec = np.linalg.norm(A - (Vl * lam) @ Vl.T, 'fro')
    o3 = float(rec / (TOL3 * (np.linalg.norm(A, 'fro') + 1e-300)))
    return o1, o2, o3


# =====================================================================
# 3. Householder 三对角化（照抄 ref/tools/sturm_acc/sturm_lib.py:143-195）
#    返回 d, e, Q 使 Q^T A Q = T(d,e)
# =====================================================================
def householder_tridiag(A, dtype=F32):
    dt = np.dtype(dtype)
    cast = dt.type
    A = np.array(A, dtype=dt, copy=True)
    n = A.shape[0]
    d = np.zeros(n, dtype=dt)
    e = np.zeros(max(n - 1, 0), dtype=dt)
    vs, betas = [], []
    for k in range(n - 2):
        x = A[k + 1:, k].copy()
        nx = cast(np.sqrt(np.sum(x * x, dtype=dt)))
        if nx == 0:
            d[k] = A[k, k]
            e[k] = cast(0)
            continue
        alpha = cast(-nx) if x[0] >= 0 else cast(nx)
        v = x.copy()
        v[0] = v[0] - alpha
        vtv = np.sum(v * v, dtype=dt)
        if vtv == 0:
            d[k] = A[k, k]
            e[k] = cast(0)
            continue
        beta = cast(2.0) / vtv
        A22 = A[k + 1:, k + 1:]
        p = beta * (A22 @ v)
        K = cast(0.5) * beta * np.sum(v * p, dtype=dt)
        q = p - K * v
        A22 -= np.outer(v, q) + np.outer(q, v)
        e[k] = alpha
        A[k + 1:, k] = cast(0)
        A[k, k + 1:] = cast(0)
        A[k + 1, k] = alpha
        A[k, k + 1] = alpha
        d[k] = A[k, k]
        vs.append(v)
        betas.append(beta)
    if n >= 2:
        d[n - 2] = A[n - 2, n - 2]
        d[n - 1] = A[n - 1, n - 1]
        e[n - 2] = A[n - 1, n - 2]
    elif n == 1:
        d[0] = A[0, 0]
    Q = np.eye(n, dtype=dt)
    for k in range(len(vs) - 1, -1, -1):
        v = vs[k]
        beta = betas[k]
        w = beta * (v @ Q[k + 1:, :])
        Q[k + 1:, :] = Q[k + 1:, :] - np.outer(v, w)
    return d, e, Q


# =====================================================================
# 4. 久期方程（dlaed4 语义）：1/rho + sum_j z_j^2/(d_j - lam) = 0
# =====================================================================
def _quad_roots(Bq, Cq):
    """u^2 + Bq*u + Cq = 0 的两个实根（稳定形式），无实根返回 []。"""
    disc = float(Bq) * float(Bq) - 4.0 * float(Cq)
    if disc < 0 or not np.isfinite(disc):
        return []
    sq = np.sqrt(disc)
    q = -0.5 * (float(Bq) + np.copysign(sq, float(Bq)))
    out = []
    if q != 0.0:
        out.append(float(Cq) / q)
    out.append(q)
    return out


def secular_root(d, z, rho, i, dt, maxit=30, eps=None, stop='step'):
    """解第 i 个久期方程 1/rho + sum_j z_j^2/(d_j - lam) = 0（0-based）。

    返回 (lam, niter, ok, delta)。delta 是 LAPACK 语义的 (d_j - lam) 数组
    （按位移表示算出，见下），dlaed3 用它构造特征向量。

    区间约定（用 netlib SLAED4 实测标定，见 W571y_DC_FP32.md §4）：
      第 i 个根落在 (d[i], d[i+1])，且 lam_i >= d[i]（正 rank-1 修改只抬高特征值）；
      最后一个根落在 (d[K-1], d[K-1] + rho*||z||^2)。

    与 dlaed4.f 同构的四条要点：
      1) 位移表示：迭代 tau = lam - d[ORIGIN]，delta_j = (d_j - d[ORIGIN]) - tau。
         直接算 d_j - lam 会在根离极点不到 1 ulp 时把该极点项抹成 0/Inf —— 实测这是
         fp64 下 30 次不收敛的主因。
      2) ORGATI：先在中点试算一次 W，据此把 ORIGIN 定在离根更近的那个极点上
         （dlaed4.f:501/:517）。否则最近极点的 delta 要靠 (隙宽 - tau) 相减得到，
         大数相消会让特征向量那一分量失真 —— 实测 V^T V-I 掉到 1e-2、残差 O(1)。
         换成近极点做 ORIGIN 后，最近极点的 delta 就是 -tau 本身，没有相消。
      3) 步长不是裸 Newton：内部根用「最近两个极点精确 + 其余极点一阶展开」的二次方程，
         末根只有单侧极点，改用「单极点精确 + 远场一阶」。
      4) 区间夹紧 + 二分兜底。

    ok=False 对应 LAPACK 的 INFO=1（30 次迭代未收敛，致命错、无降级路径）。
    """
    dt = np.dtype(dt).type
    if eps is None:
        eps = EPS32 if np.dtype(dt) == np.dtype(F32) else EPS64
    eps = float(eps)
    K = int(d.size)
    d64 = np.asarray(d, dtype=np.float64)
    z64 = np.asarray(z, dtype=np.float64)
    z2 = z64 * z64
    rho = float(rho)
    if K == 1:
        lam = dt(d64[0] + rho * z2[0])
        return lam, 1, True, (d64 - float(lam)).astype(dt)
    if K == 2:                    # 两极点：直接解二次（dlaed5.f 的等价形式）
        lam64 = _solve_2pole(d64[0], d64[1], z2[0], z2[1], rho, i)
        lam = dt(lam64)
        return lam, 1, True, (d64 - lam64).astype(dt)
    last = (i == K - 1)
    ia = i                               # ORIGIN 极点（离根更近的那个）
    ib = K - 2 if last else i + 1        # 另一个「精确处理」的极点
    if last:
        tlb, tub = 0.0, rho * float(np.sum(z2))
    else:
        mid = 0.5 * (d64[ia] + d64[ib])
        wm = dt(dt(1.0) / dt(rho)) + dt(np.sum(z2.astype(dt) / (d64 - mid).astype(dt), dtype=dt))
        if wm > 0:                       # 根在下半 → ORGIN 取下极点
            tlb, tub = 0.0, mid - d64[ia]
        else:                            # 根在上半 → ORGIN 取上极点，tau < 0
            ia, ib = ib, ia
            tlb, tub = -(d64[i + 1] - d64[i]), 0.0
    a = d64[ia]
    za2 = dt(z2[ia])
    zb2 = dt(z2[ib])
    ob = dt(d64[ib] - a)
    if not (tub > tlb):
        lam = dt(a)
        return lam, 0, False, (d64 - float(lam)).astype(dt)
    o = (d64 - a).astype(dt)             # 各极点相对 ORIGIN 的距离（一次算好，免得相减丢位）
    mask = np.ones(K, dtype=bool)
    mask[ia] = False
    if not last:
        mask[ib] = False
    of = o[mask]
    z2f = z2[mask].astype(dt)

    def pack(tv, ok):
        # delta 必须按位移表示算：delta_j = (d_j - a) - tau。若先做 a+tau 舍入再相减，
        # 根贴极点时 delta 会直接舍成 0（特征向量变成 Inf）—— 这正是 dlaed4 返回
        # DELTA 数组而不让调用方自己算 (D(j)-DLAM) 的原因。
        return dt(float(a) + float(tv)), niter, ok, ((d64 - a) - float(tv)).astype(dt)

    tau = dt(0.5 * tlb + 0.5 * tub)
    niter = 0
    for it in range(1, int(maxit) + 1):
        niter = it
        da = dt(-tau)                    # ORIGIN 极点的 delta（精确，无舍入）
        db = dt(ob - tau)
        df = of - tau
        if da == 0 or (not last and db == 0) or bool(np.any(df == 0)):
            tau = dt(np.nextafter(float(tau), 1e300 if tub > 0 else -1e300))
            if not (tlb < float(tau) < tub):
                break
            continue
        sa = za2 / da
        sb = zb2 / db if not last else dt(0)
        sf = dt(np.sum(z2f / df, dtype=dt)) if of.size else dt(0)
        sfd = dt(np.sum(z2f / (df * df), dtype=dt)) if of.size else dt(0)
        rhoinv = dt(1.0) / dt(rho)
        W = dt(rhoinv + sf + sa + sb)
        # 误差尺度：三组各自同号的量之和（没有抵消）再乘 8，见 dlaed4.f:234/:311
        dter = abs(tau) * (sfd + abs(sa / da) + (abs(sb / db) if not last else dt(0)))
        erretm = dt(dt(8.0) * (abs(sf) + abs(sa) + abs(sb)) + dter + rhoinv)
        if abs(W) <= dt(eps) * erretm:
            return pack(tau, True)
        # 用 W 的符号收缩区间（W 关于 lam 单调递增）
        if W < 0:
            tlb = float(tau)
        else:
            tub = float(tau)
        # 二次步：最近极点精确 + 远场一阶
        if not last:
            c = dt(rhoinv + sf)
            A2 = float(c) - float(sfd) * (float(da) + float(db))
            A1 = (-float(c) * (float(da) + float(db)) + float(sfd) * float(da) * float(db)
                  - float(za2) - float(zb2))
            A0 = float(c) * float(da) * float(db) + float(za2) * float(db) + float(zb2) * float(da)
        else:
            E = dt(rhoinv + sf)
            A2 = -float(sfd)
            A1 = -float(E) + float(sfd) * float(da)
            A0 = float(E) * float(da) + float(za2)
        cands = []
        if A2 != 0.0:
            cands = _quad_roots(A1 / A2, A0 / A2)
        elif A1 != 0.0:
            cands = [-A0 / A1]
        good = [x for x in cands if tlb < float(tau) + x < tub]
        u = min(good, key=abs) if good else 0.5 * (tlb + tub) - float(tau)
        # 停机判据必须是「相对」的：根可能贴极点近到 tau~1e-29（此时该极点权重
        # z_j^2/tau 才是主导项，tau 的相对精度直接决定特征向量那一分量的对错）。
        # 用绝对阈值 eps*max|d| 停在 tau~1e-16 会把特征向量算废（实测 V^T V-I~1e-3）。
        rel = abs(float(tau))
        if rel == 0.0:
            rel = abs(tub - tlb)
        if u == 0.0 or abs(u) <= eps * max(rel, 1e-300):
            if (tub - tlb) <= 2.0 * eps * max(rel, 1e-300):
                return pack(tau, True)
            tau = dt(0.5 * (tlb + tub))
            continue
        ntau = dt(float(tau) + u)
        if not (tlb < float(ntau) < tub):
            ntau = dt(0.5 * (tlb + tub))
        if ntau == tau:
            return pack(tau, True)
        tau = ntau
    return pack(tau, False)


def _solve_2pole(a, b, wa, wb, rho, i):
    """K=2 的久期方程（dlaed5.f 语义）：1/rho + wa/(a-lam) + wb/(b-lam) = 0。

    两个根：小的那个落在 (a,b) 里（i=0 要它），大的那个在 b 之上（i=1 要它）。
    必须按 i 取对应的根 —— 早先版本对 i=0/1 返回同一个根，K=2 节点会整条错一位。
    """
    Bq = -(a + b) - rho * (wa + wb)
    Cq = a * b + rho * (wa * b + wb * a)
    cands = sorted(_quad_roots(Bq, Cq))
    if not cands:
        return 0.5 * (a + b)
    if len(cands) == 1:
        return cands[0]
    return cands[0] if i == 0 else cands[1]


# =====================================================================
# 5. D&C 复刻（dlaed0/dlaed2/dlaed3 语义）
# =====================================================================
class DCOpts(object):
    """D&C 的可调参数（实验 B/C/D 的旋钮都在这里）。"""

    def __init__(self, prec=F32, smlsiz=25, tol_eps=None, deflate=True,
                 maxit=30, record=False, collect=None, stop='step', qr=True):
        self.prec = prec
        self.smlsiz = int(smlsiz)
        # tol_eps=None => 跟随工作精度的 eps（真实实现就是这么做的）；
        # 显式给一个数 => 强行指定收缩阈值用的 eps（实验 C 的对照）
        self.tol_eps = tol_eps
        self.deflate = bool(deflate)
        self.maxit = int(maxit)
        self.record = bool(record)
        self.collect = collect        # list => 收集每个久期方程的输入 (dk, zk, rho)
        self.stop = stop              # 'step' | 'lapack'（久期方程停机判据）
        self.qr = bool(qr)            # 是否在合并末尾做 DGEQRF+DORGQR 显式正交化

    def eps_tol(self):
        if self.tol_eps is not None:
            return float(self.tol_eps)
        return EPS32 if np.dtype(self.prec) == np.dtype(F32) else EPS64


def _leaf(d, e, opts):
    """底部块：sstev/dstev（= dsteqr 隐式 QL/QR），与 dlaed0.f:233 的 DSTEQR('I') 对应。"""
    from scipy.linalg import eigh_tridiagonal
    dt = np.dtype(opts.prec)
    d = np.asarray(d, dtype=dt)
    if d.size == 1:
        return d.copy(), np.ones((1, 1), dtype=dt)
    e = np.asarray(e, dtype=dt)
    w, V = eigh_tridiagonal(d, e, lapack_driver='stev')
    return np.asarray(w, dtype=dt), np.asarray(V, dtype=dt)


def _merge(d1, V1, d2, V2, rho_in, opts, stats):
    """把一个 rank-1 修改合并回去：T = Q_sub diag(d) Q_sub^T + rho*z*z^T。

    逐条对应 dlaed2（收缩）+ dlaed3（久期方程 + GEMM）。
    """
    dt = np.dtype(opts.prec)
    cast = dt.type
    n1 = d1.size
    n2 = d2.size
    N = n1 + n2
    # Cuppen 分裂：T = blkdiag(T1,T2) + |rho| * u u^T，
    #   u = e_m + sign(e_m) * e_{m+1}   （e_m 就是被切开的那条次对角线）
    # 位移表示下 u 在子基里的像是 [V1 的最后一行 ; sign * V2 的第一行]。
    # 丢掉这个 sign 会让下半块的列整体反号 —— 特征值仍然对、正交性仍然对，
    # 但 V 不是 A 的特征向量（实测 maxres 可达 O(1)，见 W571y_DC_FP32.md §1）。
    sg = 1.0 if float(rho_in) >= 0.0 else -1.0
    z0 = np.concatenate([V1[-1, :], cast(sg) * V2[0, :]]).astype(dt)   # 范数 sqrt(2)
    d = np.concatenate([d1, d2]).astype(dt)
    z = (z0 / cast(SQRT2)).astype(dt)                        # 范数 1（dlaed2.f:189-190）
    rho = cast(abs(2.0 * float(rho_in)))                     # dlaed2.f:194

    eps_tol = opts.eps_tol()
    tol = cast(8.0 * eps_tol * max(float(np.max(np.abs(d))), float(np.max(np.abs(z)))))
    rec = dict(N=N, n1=n1, n2=n2, rho=float(rho), tol=float(tol),
               K=N, defl1=0, defl2=0, defl_global=0, nfail=0,
               ncollapse=0, iters=[], flop=0.0)
    if opts.record:
        stats.append(rec)

    perm = np.argsort(d, kind='stable')
    dp = d[perm]
    zp = z[perm]

    # --- 全局短路（dlaed2.f:223）：rank-1 太小，整个合并退化成拼接
    if not opts.deflate or float(rho) * float(np.max(np.abs(zp))) <= float(tol):
        rec['K'] = 0
        rec['defl_global'] = 1
        Qs = _gather_columns(V1, V2, perm)
        return dp.copy(), Qs

    # --- 收缩扫描（dlaed2.f:253-340）
    Qs = _gather_columns(V1, V2, perm)
    dd = dp.copy()
    zz = zp.copy()
    kept = []            # 存活极点（在 perm 序里的位置，递增）
    defl = []            # (特征值, 列位置) —— 已收缩，特征向量就是该列本身
    pj = -1
    for j in range(N):
        nj = j
        # 判据 1（dlaed2.f:255）：单元素太小
        if not opts.deflate or float(rho) * abs(float(zz[nj])) <= float(tol):
            if opts.deflate:
                rec['defl1'] += 1
            defl.append((dd[nj], nj))
            continue
        if pj < 0:                       # 第一个不能收缩的极点就是 PJ（dlaed2.f:265）
            pj = nj
            continue
        # 判据 2（dlaed2.f:285-307）：与上一个存活者 PJ 配对
        s = cast(zz[pj])
        c = cast(zz[nj])
        tau = cast(np.hypot(float(c), float(s)))
        t = cast(dd[nj] - dd[pj])
        cn = cast(c / tau) if tau != 0 else cast(0)
        sn = cast(-s / tau) if tau != 0 else cast(0)
        if opts.deflate and abs(float(t) * float(cn) * float(sn)) <= float(tol):
            # DROT：旋转两列，把这一对拆掉；PJ 被收缩，NJ 继续做存活者
            qp = Qs[:, pj].copy()
            qn = Qs[:, nj].copy()
            Qs[:, pj] = cast(cn) * qp + cast(sn) * qn
            Qs[:, nj] = -cast(sn) * qp + cast(cn) * qn
            zz[nj] = tau
            zz[pj] = cast(0)
            tnew = cast(dd[pj] * cn * cn + dd[nj] * sn * sn)
            dd[nj] = cast(dd[pj] * sn * sn + dd[nj] * cn * cn)
            dd[pj] = tnew
            rec['defl2'] += 1
            defl.append((dd[pj], pj))
            pj = nj
        else:
            kept.append(pj)
            pj = nj
    if pj >= 0:
        kept.append(pj)                  # dlaed2.f:337-340：最后一个 PJ 记为存活

    K = len(kept)
    rec['K'] = K
    dk = dd[kept].copy()
    zk = zz[kept].copy()
    # 极点按 ulp 微调，保证严格递增（dlaed3.f:175-177 的 DLAMC3 在这里退化为 nextafter）
    for i in range(1, K):
        if dk[i] <= dk[i - 1]:
            rec['ncollapse'] += 1
            dk[i] = cast(np.nextafter(float(dk[i - 1]), np.inf))
    # --- 久期方程（dlaed3.f:179-186）：K 个互相独立
    if opts.collect is not None:
        opts.collect.append(dict(d=dk.copy(), z=zk.copy(), rho=float(rho),
                                 N=N, K=K, tol=float(tol)))
    lam = np.empty(K, dtype=dt)
    Wc = np.zeros((N, K), dtype=dt)      # 系数矩阵（= dlaed3 里 S 的非零部分）
    for i in range(K):
        li, nit, ok, delta = secular_root(dk, zk, rho, i, dt, maxit=opts.maxit, stop=opts.stop)
        lam[i] = li
        rec['iters'].append(int(nit))
        dz = np.asarray(delta, dtype=dt)
        if not ok or bool(np.any(dz == 0)):
            rec['nfail'] += 1
            w = np.zeros(K, dtype=dt)
            w[i] = cast(1)               # 失败时退化成「第 i 个子问题特征向量」
        else:
            # 系数取 LAPACK 语义的 delta（位移表示里的 (d_j - lam)），
            # 不能重新算 dk - li：根贴极点时 dk-li 会舍成 0 而 delta 仍是有效的小量
            w = (zk / dz).astype(dt)
            nrm = cast(np.sqrt(float(np.sum(w * w, dtype=dt))))
            w = w / nrm if nrm != 0 else w
        Wc[kept, i] = w
    # --- 组装 = dlaed3.f:245/:253 的两个 DGEMM（数学等价：V = Q_sub · coefficient）
    M = np.zeros((N, N), dtype=dt)
    M[:, :K] = Wc
    out_lam = np.concatenate([lam, np.array([e for e, _ in defl], dtype=dt)])
    for t, (_, p) in enumerate(defl):
        M[p, K + t] = cast(1)            # 已收缩列的系数是单位向量
    Vnew = Qs @ M
    # 与 dlaed3.f:270-330 相同的一步：GEMM 之后再显式正交化（DGEQRF + DORGQR）。
    # 久期方程的特征向量 w_i = z/(d-lam_i) 在精确算术下两两正交，浮点下不保证；
    # 不做这一步，V^T V - I 会掉到 ~1e-3 量级（实测见 §1/§6）。
    if opts.qr:
        Vnew = _qr_orth(Vnew, dt)
    o = np.argsort(out_lam, kind='stable')
    rec['flop'] = 2.0 * float(N) * float(N) * float(K) + 2.0 * float(N) * float(N) * float(N) / 1.5
    return out_lam[o], Vnew[:, o]


def _qr_orth(V, dt):
    """按工作精度做一次 Householder QR（= DGEQRF + DORGQR），返回正交的 Q。"""
    dt = np.dtype(dt).type
    if dt is np.float32:
        # numpy 的 qr 对 float32 保持 float32
        q, r = np.linalg.qr(V)
        sgn = np.sign(np.diag(r)).astype(dt)
        sgn[sgn == 0] = dt(1)
        return (q * sgn).astype(dt)
    q, r = np.linalg.qr(V)
    sgn = np.sign(np.diag(r))
    sgn[sgn == 0] = 1
    return (q * sgn).astype(dt)


def _gather_columns(V1, V2, perm):
    """blockdiag(V1, V2) 的列按 perm 重排 => Q_sub（N x N）。"""
    n1 = V1.shape[0]
    n2 = V2.shape[0]
    N = n1 + n2
    dt = V1.dtype
    Q = np.zeros((N, N), dtype=dt)
    for i, p in enumerate(perm):
        if p < n1:
            Q[:n1, i] = V1[:, p]
        else:
            Q[n1:, i] = V2[:, p - n1]
    return Q


def _dc(d, e, opts, stats):
    n = d.size
    if n <= opts.smlsiz:
        return _leaf(d, e, opts)
    m = n // 2
    rho = float(e[m - 1])            # 带符号！符号进 z 向量的后半块（见 _merge）
    d1 = d[:m].copy()
    d2 = d[m:].copy()
    d1[-1] = d1[-1] - np.dtype(opts.prec).type(abs(rho))
    d2[0] = d2[0] - np.dtype(opts.prec).type(abs(rho))
    l1, V1 = _dc(d1, e[:m - 1], opts, stats)
    l2, V2 = _dc(d2, e[m:], opts, stats)
    return _merge(l1, V1, l2, V2, rho, opts, stats)


def dc_eigh_tridiag(d, e, opts=None):
    """对三对角 (d,e) 做 D&C，返回 (lam, V, stats)。V 是 (n,n)，列已按 lam 升序排列。"""
    if opts is None:
        opts = DCOpts()
    dt = np.dtype(opts.prec)
    d = np.asarray(d, dtype=dt)
    e = np.asarray(e, dtype=dt)
    stats = []
    lam, V = _dc(d, e, opts, stats)
    o = np.argsort(lam, kind='stable')
    return lam[o], V[:, o], stats


def full_solve(A32, opts=None, Q_dtype=None):
    """完整通路：fp32/fp64 三对角化 + D&C + 回代，返回 (lam, V, stats, tri)。"""
    if opts is None:
        opts = DCOpts()
    dt = np.dtype(opts.prec)
    A = np.asarray(A32, dtype=dt)
    d, e, Q = householder_tridiag(A, dt)
    lam, Vt, stats = dc_eigh_tridiag(d, e, opts)
    V = (Q @ Vt)
    if Q_dtype is not None:
        V = V.astype(Q_dtype)
    return lam, V, stats, (d, e, Q)


def summarise(stats):
    """把 stats 列表聚合成一行摘要（合并节点数、总迭代、失败、塌缩、GEMM flop）。"""
    if not stats:
        return dict(nodes=0, iters_mean=0.0, iters_max=0, nfail=0, neq=0,
                    ncollapse=0, flop=0.0, K_over_N=0.0, defl1=0, defl2=0,
                    glos=0, tol=0.0)
    iters = [i for r in stats for i in r['iters']]
    neq = len(iters)
    return dict(
        nodes=len(stats),
        iters_mean=float(np.mean(iters)) if neq else 0.0,
        iters_max=int(np.max(iters)) if neq else 0,
        nfail=int(sum(r['nfail'] for r in stats)),
        neq=int(neq),
        ncollapse=int(sum(r['ncollapse'] for r in stats)),
        flop=float(sum(r['flop'] for r in stats)),
        K_over_N=float(np.mean([r['K'] / float(r['N']) for r in stats])),
        defl1=int(sum(r['defl1'] for r in stats)),
        defl2=int(sum(r['defl2'] for r in stats)),
        glos=int(sum(r['defl_global'] for r in stats)),
        tol=float(max(r['tol'] for r in stats)),
    )
