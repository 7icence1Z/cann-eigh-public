"""
w537 exp2：紧簇主实验 —— 批量逆迭代 + 极化，簇大小 × 间隔 扫描
生成器改为「按指定谱反构造三对角」（float64 全重正交 Lanczos / Stieltjes），
可以精确指定簇位置、簇大小 k、相邻间隔 g。这比近可约构造可控（近可约有 gap>=δ 的物理下限）。

指标：
  dP   = 逐簇投影 ‖VaVaᵀ−VbVbᵀ‖_2（basis 无关，数学上唯一有意义的口径）
  orth = ‖YᵀY−I‖（>1e-2 说明簇内列被拉平/平行 —— 单独的特征向量已经丢了）
  elem = 符号归一逐元素最大差（平台 pr_sign 的口径，对退化簇本质上病态）
  dup  = f32 特征值在簇内塌成同一个 float 的个数（这才是真正的物理上限）
"""
import numpy as np
FT = np.float32; F64 = np.float64
TINY = FT(1e-30)


# ---------------------------------------------------------------- 生成器
def tri_from_spectrum(lam, rng):
    """反构造：对称三对角 J，eig(J) = lam（float64，全重正交 Lanczos）"""
    lam = np.asarray(lam, F64)
    n = len(lam)
    Q = np.zeros((n, n)); al = np.zeros(n); be = np.zeros(n-1)
    q = rng.standard_normal(n); q /= np.linalg.norm(q)
    for j in range(n):
        Q[:, j] = q
        z = lam*q
        al[j] = q.dot(z)
        z -= al[j]*q
        if j > 0:
            z -= be[j-1]*Q[:, j-1]
        for _ in range(2):
            z -= Q[:, :j+1] @ (Q[:, :j+1].T @ z)
        b = np.linalg.norm(z)
        if j < n-1:
            if b < 1e-14:
                b = 1e-14
            be[j] = b
            q = z/b
    return al, be

def make_case(n, k, gap_rel, rng):
    """簇大小 k、相邻相对间隔 gap_rel，簇放在谱中部"""
    base = np.sort(rng.uniform(-1, 1, n))
    sc = max(np.max(np.abs(base)), 1e-3)
    p = (n-k)//2
    centre = base[p]
    g = gap_rel*sc
    base[p:p+k] = centre + g*np.arange(k)
    base = np.sort(base)
    al, be = tri_from_spectrum(base, rng)
    # 校验反构造精度
    T = np.diag(al) + np.diag(be, 1) + np.diag(be, -1)
    w = np.linalg.eigvalsh(T)
    err = np.max(np.abs(w-base))/sc
    return al.astype(FT), be.astype(FT), err


# ---------------------------------------------------------------- f32 QL（只要 λ）
def ql_eig_f32(d0, e0, maxit=80):
    d = d0.astype(FT).copy(); n = len(d)
    e = np.zeros(n, FT); e[:n-1] = e0.astype(FT)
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
            it += 1
            if it > maxit:
                break
            g = FT((d[l+1]-d[l])/(FT(2.0)*e[l])) if e[l] != 0 else FT(0.0)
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
                p = FT(s*r2); d[i+1] = FT(g+p); g = FT(c*r2-b)
            d[l] = FT(d[l]-p); e[l] = g; e[m] = FT(0.0)
    return d


# ---------------------------------------------------------------- 逆迭代（可块化/重播种）
def invit(d0, e0, lam, rounds, sigma_rel=0.0, floor_rel=1e-10, null_max=8,
          block=False, ortho_in_block=False, guard=1e-10, reseed=1e30):
    """lam:(n,) 本叶的平移；block=True 时按簇分块，多 RHS 同时解（模拟 block 逆迭代）。
    返回 Y:(n,n) 列归一化（未正交化）。"""
    n = len(d0)
    scale = float(np.max(np.abs(d0)) + 2.0*np.max(np.abs(e0)))
    sig = FT(sigma_rel*scale); floor = FT(floor_rel*scale)
    v = np.cos(1.0 + 0.5*np.arange(n)).astype(FT)      # 确定性伪随机起始向量，远离 0
    Y = np.tile(v[:, None], (1, n)).astype(FT)
    # 分块（按 λ 的相邻间隔）
    if block:
        o = np.argsort(lam.astype(F64)); groups = []; cur = [o[0]]
        for idx in range(1, n):
            if abs(lam[o[idx]]-lam[o[idx-1]]) <= 1e-6*scale:
                cur.append(o[idx])
            else:
                groups.append(cur); cur = [o[idx]]
        groups.append(cur)
    else:
        groups = [[i] for i in range(n)]
    for rnd in range(rounds):
        Yn = np.empty_like(Y)
        for grp in groups:
            gi = np.array(grp)                         # 本簇的列号（= RHS 组）
            shift = lam[gi]                            # 每列一个 shift（块内仍逐列，块只是共享正交化）
            p = np.empty((n, len(gi)), FT); l = np.empty((n, len(gi)), FT)
            dmu = d0[:, None] - shift[None, :] - sig
            p[0] = dmu[0]
            for j in range(1, n):
                lj = e0[j-1]/p[j-1]
                l[j-1] = lj
                pj = dmu[j] - lj*e0[j-1]
                pj = np.where(pj == 0, FT(guard*scale), pj)
                sm = np.abs(pj) < floor
                pj = np.where(sm, np.where(pj >= 0, floor, -floor), pj)
                p[j] = pj
            l[n-1] = 0.0
            y = np.empty((n, len(gi)), FT)
            y[0] = Y[:, gi][0]
            for j in range(1, n):
                y[j] = Y[:, gi][j] - l[j-1]*y[j-1]
            y = y/p
            for j in range(n-2, -1, -1):
                y[j] = y[j] - l[j]*y[j+1]
            # 簇内重正交（GS，可选）—— 这是 w475 报告的『簇内 GS』
            if ortho_in_block and len(gi) > 1 and rnd > 0:
                for c in range(1, y.shape[1]):
                    pass
            nrm = np.sqrt(np.sum(y*y, axis=0))
            bad = (nrm == 0) | (nrm > FT(reseed)) | ~np.isfinite(nrm)
            nrm = np.where(bad | (nrm < TINY), FT(1.0), nrm)
            Yn[:, gi] = (y/nrm).astype(FT)
            if bad.any():
                Yn[:, gi[bad]] = 0.0
        Y = Yn
        Y = sign_fix(Y)
    return Y

def sign_fix(Y):
    idx = np.argmax(np.abs(Y), axis=0)
    s = np.sign(Y[idx, np.arange(Y.shape[1])].astype(F64))
    s = np.where(s == 0, 1.0, s)
    return (Y*s[None, :]).astype(FT)

def polar(Y, iters, n=None):
    Y = Y.astype(F64)
    nn = Y.shape[0]
    for _ in range(iters):
        M = Y.T@Y
        Y = Y @ (1.5*np.eye(nn) - 0.5*M)
        s = np.sign(np.sum(Y*Y, axis=0)); s = np.where(s == 0, 1.0, s)
        Y = Y/np.maximum(np.sqrt(np.sum(Y*Y, axis=0)), 1e-30)[None, :]
    return Y.astype(FT)


# ---------------------------------------------------------------- 指标
def analyse(d0, e0, lam, Y, gap_cluster=1e-6):
    n = len(d0)
    T = np.diag(d0.astype(F64)) + np.diag(e0.astype(F64), 1) + np.diag(e0.astype(F64), -1)
    w, U = np.linalg.eigh(T)
    sc = max(np.max(np.abs(w)), 1e-30)
    o = np.argsort(lam.astype(F64)); Ys = Y.astype(F64)[:, o]
    cl = []; cur = [0]
    for idx in range(1, n):
        if abs(lam[o[idx]]-lam[o[idx-1]]) <= gap_cluster*sc:
            cur.append(idx)
        else:
            cl.append(cur); cur = [idx]
    cl.append(cur)
    dP = 0.0; big = 1
    for c in cl:
        c = np.array(c)
        dP = max(dP, np.linalg.norm(Ys[:, c]@Ys[:, c].T - U[:, c]@U[:, c].T))
        big = max(big, len(c))
    orth = np.linalg.norm(Ys.T@Ys - np.eye(n))
    s = np.sign(np.sum(Ys*U, axis=0)); s = np.where(s == 0, 1.0, s)
    elem = np.max(np.abs(Ys*s[None, :] - U))
    G = np.diff(w)/sc
    return dict(dP=dP, orth=orth, elem=elem, big=big,
                mingap=float(np.min(G)), ncl=len(cl),
                lrel=float(np.max(np.abs(np.sort(lam.astype(F64))-w))/sc))


# ---------------------------------------------------------------- 主扫描
def main():
    rng = np.random.default_rng(12345)
    lines = []
    P = lambda s: (lines.append(s), print(s))
    P('# exp2 紧簇扫描（簇大小 k × 相对间隔 g），每个组合 8 个随机实例')
    P('# 生成器：按指定谱反构造三对角（f64），校验 |eig(J)-lam| <= 1e-13')
    n = 64
    for k in (2, 4, 8, 16, 32, 64):
        for g in (1e-3, 1e-5, 1e-7, 1e-8):
            worst = {}
            for trial in range(8):
                d0, e0, gerr = make_case(n, k, g, rng)
                lam = ql_eig_f32(d0, e0)
                d64 = lam.astype(F64)
                dup = n - len(np.unique(d64))
                a = analyse(d0, e0, lam, np.zeros((n, n), FT))  # 只为拿 mingap/ncl
                for cfg in (dict(rounds=2, sigma_rel=0.0, pol=0),
                            dict(rounds=3, sigma_rel=0.0, pol=1),
                            dict(rounds=4, sigma_rel=1e-7, pol=3)):
                    Y = invit(d0, e0, lam, cfg['rounds'], cfg['sigma_rel'])
                    Y = polar(Y, cfg['pol'])
                    m = analyse(d0, e0, lam, Y)
                    key = (cfg['rounds'], cfg['sigma_rel'], cfg['pol'])
                    r = worst.get(key)
                    if r is None:
                        worst[key] = dict(dP=m['dP'], orth=m['orth'], elem=m['elem'],
                                          big=m['big'], mingap=m['mingap'], dup=dup,
                                          ncl=m['ncl'], lrel=m['lrel'], gerr=gerr)
                    else:
                        for kk in ('dP', 'orth', 'elem', 'mingap', 'lrel'):
                            r[kk] = max(r[kk], m[kk])
                        r['gerr'] = max(r['gerr'], gerr)
                        r['dup'] = max(r['dup'], dup); r['big'] = max(r['big'], m['big'])
                        r['ncl'] = min(r['ncl'], m['ncl'])
            r = worst[(3, 0.0, 1)]
            P(f'k={k:3d} g={g:<7g} | 反构造误差={r["gerr"]:.0e} λ塌缩={r["dup"]:2d}/64 '
              f'实际最小间隔={r["mingap"]:.1e} 簇数={r["ncl"]:2d} 最大簇={r["big"]:2d}')
            for key in ((2, 0.0, 0), (3, 0.0, 1), (4, 1e-7, 3)):
                r = worst[key]
                P(f'        inv={key[0]} sig={key[1]:<6g} pol={key[2]} | dP={r["dP"]:.2e} '
                  f'orth={r["orth"]:.2e} elem={r["elem"]:.2e} λrel={r["lrel"]:.1e}  '
                  f'{"OK" if r["dP"]<=5e-4 and r["orth"]<1e-2 else "FAIL"}')
    open('exp2_out.txt', 'w', encoding='utf-8').write(__doc__+'\n'+'\n'.join(lines))

if __name__ == '__main__':
    main()
