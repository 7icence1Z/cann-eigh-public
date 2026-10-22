#!/usr/bin/env python3
"""VP-501 J2/J3 实现：候选 golden 与「我们」(kernel v13-mixguard 复刻)。

所有输入 A,B 为 float64（numpy 生成），内部按需转 float32。
- G1  = f64 SVD lstsq (LAPACK gelss)        -> f32
- G1d = f64 SVD lstsq (numpy lstsq = gelsd) -> f32   (SVD 族内部一致性检查)
- G2  = f64 QR w/ col pivot (LAPACK gelsy)  -> f32
- G3  = numpy float32 朴素 Householder QR（np.dot=sdot / saxpy，无补偿）-> f32
- G3L = LAPACK f32 gels 顺序（sgeqrf + sormqr + strtrs）-> f32
- G1f/G2f = 先把 A,B round 到 f32 再以 f64 跑 gelss/gelsy -> f32（模拟平台 f32 输入）
- OURS = kernel 复刻：f32 Householder（不单位化 v, alpha, beta=2/vtv）+ tsum_add 补偿
         + 逐列右到左回代 + residuals（原始 A/B 逐列累加，r^2 走 tsum_add）

kernel 对应关系（linalg_lstsq.cpp, sha256 fb3e64da…）：
  ss   = tsum_add 累加 col[j:m]^2                (L182-187)
  nrm  = sqrt(ss+ssC)                            (L188)
  alpha= a0>=0 ? -nrm : nrm                      (L189)
  v    = [a0-alpha, col[j+1:m]]                  (L190-191,196-198)
  vtv  = tsum_add(v0^2) + tsum_add(col[j+1:m]^2); vtv+=vtvC  (L192-198)
  beta = 2/vtv                                   (L200)
  3a   = A 的 c>j 列：w=tsum(v*col[j:m]); w=(w+wC)*beta; col-=v*w  (L207-225)
  3b   = B 全部列同上                              (L228-246)
  3c   = AT[j,j]=alpha                            (L249)
  4    = 逐列右到左 xj=X_jj/R_jj; X[:jj]-=R[:jj]*xj (L259-278)
  5    = residuals: r=B-A@X 后段, tsum_add(r^2)    (L291-332)
"""
import numpy as np
import scipy.linalg as sla

F32 = np.float32


# ---------------------------------------------------------------- 补偿累加
def tsum_add_reduce(vals, compensated=True):
    """f32 顺序 TwoSum(Knuth)。返回 (sum, comp)；kernel 用法 sum+comp。
    cumsum 是顺序累加，故与逐元素 t=sum+x; bb=t-sum; comp+=x-bb 等价
    （TwoSum 中 t-bb==sum 精确，故 sum-(t-bb)==0）。"""
    x = np.asarray(vals, dtype=F32)
    if x.size == 0:
        return F32(0.0), F32(0.0)
    t = np.cumsum(x, dtype=F32)
    prev = np.empty_like(t)
    prev[0] = F32(0.0)
    prev[1:] = t[:-1]
    bb = (t - prev).astype(F32)                       # bb = fl(t - s_prev)
    term = ((prev - (t - bb).astype(F32)).astype(F32) + (x - bb).astype(F32)).astype(F32)
    comp = np.cumsum(term, dtype=F32)[-1]
    if not compensated:
        return t[-1], F32(0.0)
    return t[-1], comp


def tsum_add_reduce_rows(P, compensated=True):
    """P:(R,L) f32，逐行顺序 TwoSum，返回 (sum[R], comp[R])。"""
    t = np.cumsum(P, axis=1, dtype=F32)
    prev = np.empty_like(t)
    prev[:, 0] = F32(0.0)
    prev[:, 1:] = t[:, :-1]
    bb = (t - prev).astype(F32)
    term = ((prev - (t - bb).astype(F32)).astype(F32) + (P - bb).astype(F32)).astype(F32)
    comp = np.cumsum(term, axis=1, dtype=F32)[:, -1]
    if not compensated:
        return t[:, -1], np.zeros_like(comp)
    return t[:, -1], comp


# ---------------------------------------------------------------- OURS
def ours_lstsq(A, B, with_residuals=True, pad8=True, compensated=True):
    """kernel v13-mixguard 的 f32 复刻。A:(m,n) B:(m,k) 任意实数 dtype。"""
    A = np.asarray(A, dtype=F32)
    B = np.asarray(B, dtype=F32)
    m, n = A.shape
    k = B.shape[1]
    mp = ((m + 7) // 8) * 8 if pad8 else m
    AT = np.zeros((n, mp), F32)
    BT = np.zeros((k, mp), F32)
    AT[:, :m] = A.T
    BT[:, :m] = B.T

    for j in range(n):
        col = AT[j]                                  # ubCol（整列 m+pad）
        a0 = col[j]
        ss, ssC = tsum_add_reduce(col[j:m] ** 2, compensated)   # L184-187
        nrm = np.sqrt(ss + ssC)                      # L188
        alpha = -nrm if a0 >= 0.0 else nrm           # L189
        v0 = a0 - alpha                              # L190
        vtv, vtvC = tsum_add_reduce(np.concatenate(([v0 * v0], col[j + 1:m] ** 2)), compensated)
        vtv = vtv + vtvC                             # L198
        if vtv > 0.0:
            beta = F32(2.0) / vtv                    # L200
            v = np.concatenate(([v0], col[j + 1:m])).astype(F32)
            # 3a) A 的右侧列 c>j（一次矩阵 cumsum，逐列与 kernel 同序）
            if j + 1 < n:
                sub = AT[j + 1:, j:m]                 # (n-j-1, m-j)：每行是一列 c 的 j:m 段
                w, wC = tsum_add_reduce_rows((v[None, :] * sub).astype(F32), compensated)
                w = (w + wC) * beta
                AT[j + 1:, j:m] = (sub - v[None, :] * w[:, None]).astype(F32)
            # 3b) B 全部列
            subB = BT[:, j:m]
            w, wC = tsum_add_reduce_rows((v[None, :] * subB).astype(F32), compensated)
            w = (w + wC) * beta
            BT[:, j:m] = (subB - v[None, :] * w[:, None]).astype(F32)
        col[j] = alpha                               # 3c

    # 4) 回代 R X = Q^T B（逐列，右到左）
    X = BT[:, :n].copy()                             # (k, n) f32
    for jj in range(n - 1, -1, -1):
        xj = (X[:, jj] / AT[jj, jj]).astype(F32)
        X[:, jj] = xj
        if jj:
            X[:, :jj] = (X[:, :jj] - AT[jj, :jj][None, :] * xj[:, None]).astype(F32)
    sol = np.ascontiguousarray(X.T)                  # (n, k) 行主序 [i*k+c]

    res = None
    if with_residuals and m > n:
        # 5) residuals：原始 A/B 逐列，列内 i>=n 顺序累加 A_i·X（无补偿），r^2 走 tsum_add
        Aorig = np.asarray(A, dtype=F32)
        Borig = np.asarray(B, dtype=F32)
        res = np.zeros(k, F32)
        for c in range(k - 1, -1, -1):
            acc = np.zeros(m - n, F32)
            for j in range(n):
                acc = (acc + Aorig[n:, j] * sol[j, c]).astype(F32)
            r = (Borig[n:, c] - acc).astype(F32)
            s, sc = tsum_add_reduce((r * r).astype(F32))
            res[c] = s + sc
    return sol, res


def ours_lstsq_ref(A, B):
    """纯逐元素 Python 参考版（仅用于小 shape 对拍，语义与源码一字对应）。"""
    A = np.asarray(A, dtype=F32); B = np.asarray(B, dtype=F32)
    m, n = A.shape; k = B.shape[1]
    AT = A.T.copy(); BT = B.T.copy()

    def ts(vals):
        s = F32(0.0); c = F32(0.0)
        for x in vals:
            t = F32(s + x); bb = F32(t - s)
            c = F32(c + (F32(s - F32(t - bb)) + F32(x - bb)))
            s = t
        return s, c

    for j in range(n):
        col = AT[j].copy()
        a0 = col[j]
        vals = [F32(col[i] * col[i]) for i in range(j, m)]
        ss, ssC = ts(vals)
        nrm = np.sqrt(F32(ss + ssC))
        alpha = F32(-nrm) if a0 >= 0 else F32(nrm)
        v0 = F32(a0 - alpha)
        vtv, vtvC = ts([F32(v0 * v0)] + [F32(col[i] * col[i]) for i in range(j + 1, m)])
        vtv = F32(vtv + vtvC)
        if vtv > 0:
            beta = F32(F32(2.0) / vtv)
            v = np.array([v0] + [col[i] for i in range(j + 1, m)], dtype=F32)
            for c in range(j + 1, n):
                w, wC = ts([F32(v[i - j] * AT[c, i]) for i in range(j, m)])
                w = F32(F32(w + wC) * beta)
                for i in range(j, m):
                    AT[c, i] = F32(AT[c, i] - F32(v[i - j] * w))
            for c in range(k):
                w, wC = ts([F32(v[i - j] * BT[c, i]) for i in range(j, m)])
                w = F32(F32(w + wC) * beta)
                for i in range(j, m):
                    BT[c, i] = F32(BT[c, i] - F32(v[i - j] * w))
        col[j] = alpha
        AT[j] = col
    X = BT[:, :n].copy()
    for c in range(k):
        for jj in range(n - 1, -1, -1):
            xj = F32(X[c, jj] / AT[jj, jj])
            X[c, jj] = xj
            for i in range(jj):
                X[c, i] = F32(X[c, i] - F32(AT[jj, i] * xj))
    return np.ascontiguousarray(X.T)


# ---------------------------------------------------------------- G3 朴素 f32 QR
def g3_naive_qr(A, B, dot=np.dot):
    """numpy float32 朴素 Householder QR：sdot/saxpy，无补偿。"""
    A = np.asarray(A, dtype=F32); B = np.asarray(B, dtype=F32)
    m, n = A.shape; k = B.shape[1]
    AT = A.T.copy(); BT = B.T.copy()
    for j in range(n):
        col = AT[j]
        a0 = col[j]
        nrm = np.sqrt(dot(col[j:m], col[j:m]))
        alpha = F32(-nrm) if a0 >= 0 else F32(nrm)
        v = np.concatenate(([F32(a0 - alpha)], col[j + 1:m])).astype(F32)
        vtv = dot(v, v)
        if vtv > 0:
            beta = F32(F32(2.0) / vtv)
            for c in range(j + 1, n):
                w = F32(dot(v, AT[c, j:m]) * beta)
                AT[c, j:m] = (AT[c, j:m] - v * w).astype(F32)
            for c in range(k):
                w = F32(dot(v, BT[c, j:m]) * beta)
                BT[c, j:m] = (BT[c, j:m] - v * w).astype(F32)
        col[j] = alpha
    X = BT[:, :n].copy()
    for jj in range(n - 1, -1, -1):
        xj = (X[:, jj] / AT[jj, jj]).astype(F32)
        X[:, jj] = xj
        if jj:
            X[:, :jj] = (X[:, :jj] - AT[jj, :jj][None, :] * xj[:, None]).astype(F32)
    return np.ascontiguousarray(X.T)


# ---------------------------------------------------------------- LAPACK 候选
def g1_dgelss(A, B):
    x = sla.lstsq(A, B, lapack_driver="gelss", check_finite=False)[0]
    return x.astype(F32)


def g1d_np(A, B):
    x = np.linalg.lstsq(A, B, rcond=None)[0]
    return x.astype(F32)


def g2_dgelsy(A, B):
    x = sla.lstsq(A, B, lapack_driver="gelsy", check_finite=False)[0]
    return x.astype(F32)


def g3l_sgels(A, B):
    """真 LAPACK f32 gels 顺序：sgeqrf -> sormqr(Q^T B) -> strtrs。"""
    A = np.asarray(A, dtype=F32); B = np.asarray(B, dtype=F32)
    from scipy.linalg.lapack import sgeqrf, sormqr, strtrs
    qr, tau, _, info = sgeqrf(A, overwrite_a=0)
    if info != 0:
        raise RuntimeError(f"sgeqrf info={info}")
    m, n = A.shape
    k = B.shape[1]
    C, _w, info = sormqr(b'L', b'T', qr, tau, np.ascontiguousarray(B), max(1, m * k), 1)  # Q^T B
    if info != 0:
        raise RuntimeError(f"sormqr info={info}")
    R = np.triu(qr[:n, :n]).astype(F32)
    X, info = strtrs(R, np.ascontiguousarray(C[:n, :]), lower=0, overwrite_b=0)
    if info != 0:
        raise RuntimeError(f"strtrs info={info}")
    return np.ascontiguousarray(X).astype(F32)


def g1f_dgelss_f32in(A, B):
    return g1_dgelss(np.asarray(A, np.float32).astype(np.float64),
                     np.asarray(B, np.float32).astype(np.float64))


def g2f_dgelsy_f32in(A, B):
    return g2_dgelsy(np.asarray(A, np.float32).astype(np.float64),
                     np.asarray(B, np.float32).astype(np.float64))


CANDIDATES = {
    "G1_dgelss_f64": g1_dgelss,
    "G1d_nplstsq_f64": g1d_np,
    "G2_dgelsy_f64": g2_dgelsy,
    "G3_naive_f32qr": g3_naive_qr,
    "G3L_lapack_sgels_f32": g3l_sgels,
    "G1f_dgelss_f32in": g1f_dgelss_f32in,
    "G2f_dgelsy_f32in": g2f_dgelsy_f32in,
}
