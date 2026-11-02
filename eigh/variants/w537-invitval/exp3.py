"""
w537 exp3：★决定性 A/B —— 紧簇上「逆迭代+极化」vs「QL 累积 Z」，并分离失败的成因
A: 平移精度（pivot 用 f32 / f64 / two-float）—— 判断失败是精度还是结构
B: 基线 QL（f32 标量 tqli 累积 Z）在同一批矩阵上是什么样
C: 块逆迭代（同shift、块内正交化）是否能救

判据: dP（逐簇投影，1e-6·‖T‖ 合并）= 数学唯一有意义的量; orth = ‖YᵀY−I‖
      dP 大 ⇒ 连簇子空间都错了（硬失败）; 只有 orth 大 ⇒ 只是簇内基旋转（软失败）
"""
import numpy as np
FT = np.float32; F64 = np.float64
TINY = FT(1e-30)


# ---------------------------------------------------------------- 生成器（同 exp2）
def tri_from_spectrum(lam, rng):
    lam = np.asarray(lam, F64); n = len(lam)
    Q = np.zeros((n, n)); al = np.zeros(n); be = np.zeros(n-1)
    q = rng.standard_normal(n); q /= np.linalg.norm(q)
    for j in range(n):
        Q[:, j] = q
        z = lam*q; al[j] = q.dot(z); z -= al[j]*q
        if j > 0: z -= be[j-1]*Q[:, j-1]
        for _ in range(2): z -= Q[:, :j+1] @ (Q[:, :j+1].T @ z)
        b = np.linalg.norm(z)
        if j < n-1:
            be[j] = max(b, 1e-14); q = z/be[j]
    return al, be

def make_case(n, k, gap_rel, rng):
    base = np.sort(rng.uniform(-1, 1, n))
    sc = max(np.max(np.abs(base)), 1e-3); p = (n-k)//2; centre = base[p]
    base[p:p+k] = centre + gap_rel*sc*np.arange(k)
    base = np.sort(base)
    al, be = tri_from_spectrum(base, rng)
    return al.astype(FT), be.astype(FT)


# ---------------------------------------------------------------- f32 标量 QL（λ + 可选 Z）
def tqli(d0, e0, want_Z=False):
    d = d0.astype(FT).copy(); n = len(d)
    e = np.zeros(n, FT); e[:n-1] = e0.astype(FT)
    Z = np.eye(n, dtype=FT)
    for l in range(n):
        it = 0
        while True:
            m = l
            while m < n-1:
                dd = FT(abs(d[m])) + FT(abs(d[m+1]))
                if FT(abs(e[m])) + dd == dd: break
                m += 1
            if m == l: break
            it += 1
            if it > 80: break
            g = FT((d[l+1]-d[l])/(FT(2.0)*e[l])) if e[l] != 0 else FT(0.0)
            r = FT(np.hypot(np.float64(g), 1.0)); sgn = r if g >= 0 else -r
            den = g+sgn
            g = FT(d[m]-d[l]) + (FT(e[l]/den) if den != 0 else FT(0.0))
            s = FT(1.0); c = FT(1.0); p = FT(0.0)
            for i in range(m-1, l-1, -1):
                f = FT(s*e[i]); b = FT(c*e[i])
                r = FT(np.hypot(np.float64(f), np.float64(g))); e[i+1] = r
                if r == 0:
                    d[i+1] = FT(d[i+1]-p); e[m] = FT(0.0); break
                s = FT(f/r); c = FT(g/r); g = FT(d[i+1]-p)
                r2 = FT(FT(d[i]-g)*s + FT(2.0)*c*b)
                p = FT(s*r2); d[i+1] = FT(g+p); g = FT(c*r2-b)
                if want_Z:
                    z0 = Z[:, i].copy(); z1 = Z[:, i+1].copy()
                    Z[:, i+1] = (s*z0 + c*z1).astype(FT)
                    Z[:, i] = (c*z0 - s*z1).astype(FT)
            d[l] = FT(d[l]-p); e[l] = g; e[m] = FT(0.0)
    return d, Z


# ---------------------------------------------------------------- 逆迭代（精度可切）
def disentangle(d0, e0, lam_hi, lam_lo, rounds, mode, floor_rel=1e-10,
                block_shift=None, inblock_orth=False):
    """mode='f32': pivot 全 f32（λ 只有 hi）
       mode='f64': pivot 在 f64 里算、每步四舍五入到 f32；λ 用 hi+lo（高精度）
       mode='2f' : pivot 用 two-float 形式 ((d−λhi)−λlo)，全 f32"""
    n = len(d0)
    d0 = d0.astype(FT); e0 = e0.astype(FT)
    scale = float(np.max(np.abs(d0)) + 2.0*np.max(np.abs(e0)))
    floor = FT(floor_rel*scale)
    v = np.cos(1.0+0.5*np.arange(n)).astype(FT)
    Y = np.tile(v[:, None], (1, n)).astype(FT)
    lh = lam_hi.astype(FT)
    ll = lam_lo.astype(FT) if lam_lo is not None else np.zeros(n, FT)
    for _ in range(rounds):
        if mode == 'f64':
            D = (d0.astype(F64)[:, None] - (lh.astype(F64)+ll.astype(F64))[None, :])
        elif mode == '2f':
            D = (d0[:, None] - lh[None, :]) - ll[None, :]     # Sterbenz 精确相减 + lo 修正
        else:
            D = d0[:, None] - lh[None, :]
        p = np.empty((n, n), FT); l = np.empty((n, n), FT)
        p[0] = D[0].astype(FT)
        for j in range(1, n):
            pj = e0[j-1]/np.where(p[j-1] == 0, floor, p[j-1])
            l[j-1] = pj
            nxt = D[j] - pj.astype(F64)*e0[j-1] if mode == 'f64' else D[j] - pj*e0[j-1]
            nxt = nxt.astype(FT)
            nxt = np.where(nxt == 0, FT(floor), nxt)
            sm = np.abs(nxt) < floor
            p[j] = np.where(sm, np.where(nxt >= 0, floor, -floor), nxt)
        l[n-1] = 0.0
        y = np.empty((n, n), FT); y[0] = Y[0]
        for j in range(1, n): y[j] = Y[j] - l[j-1]*y[j-1]
        y = y/p
        for j in range(n-2, -1, -1): y[j] = y[j] - l[j]*y[j+1]
        if inblock_orth:                    # 簇内 GS（按 λ 间隔分组，组内 MGS）
            o = np.argsort(lh.astype(F64)); gs = []; cur = [o[0]]
            for idx in range(1, n):
                if abs(lh[o[idx]]-lh[o[idx-1]]) <= 1e-6*scale: cur.append(o[idx])
                else: gs.append(cur); cur = [o[idx]]
            gs.append(cur)
            for grp in gs:
                if len(grp) < 2: continue
                gi = np.array(grp)
                for a in range(len(gi)):
                    col = int(gi[a]); vv = y[:, col].copy()
                    for b2 in range(a):
                        vv = vv - (y[:, gi[b2]] @ vv)*y[:, gi[b2]]
                    y[:, col] = vv
        nrm = np.sqrt(np.sum(y*y, axis=0)).astype(FT)
        bad = (nrm == 0) | (nrm > FT(1e30)) | ~np.isfinite(nrm)
        nrm = np.where(bad | (nrm < TINY), FT(1.0), nrm)
        Y = (y/nrm).astype(FT)
        Y = fixsgn(Y)
    return Y

def fixsgn(Y):
    idx = np.argmax(np.abs(Y), axis=0)
    s = np.sign(Y[idx, np.arange(Y.shape[1])].astype(F64))
    return (Y*np.where(s == 0, 1.0, s)[None, :]).astype(FT)

def polar(Y, iters):
    Y = Y.astype(F64); n = Y.shape[0]
    for _ in range(iters):
        Y = Y @ (1.5*np.eye(n) - 0.5*(Y.T@Y))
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
        if abs(lam[o[idx]]-lam[o[idx-1]]) <= gap_cluster*sc: cur.append(idx)
        else: cl.append(cur); cur = [idx]
    cl.append(cur)
    dP = 0.0
    for c in cl:
        c = np.array(c)
        dP = max(dP, np.linalg.norm(Ys[:, c]@Ys[:, c].T - U[:, c]@U[:, c].T))
    orth = np.linalg.norm(Ys.T@Ys - np.eye(n))
    s = np.sign(np.sum(Ys*U, axis=0)); s = np.where(s == 0, 1.0, s)
    return dict(dP=dP, orth=orth, elem=float(np.max(np.abs(Ys*s[None, :]-U))),
                mingap=float(np.min(np.diff(w)/sc)), ncl=len(cl),
                lrel=float(np.max(np.abs(np.sort(lam.astype(F64))-w))/sc))


# ---------------------------------------------------------------- 主
def main():
    rng = np.random.default_rng(999)
    out = []
    P = lambda s: (out.append(s), print(s))
    P('# exp3  紧簇 A/B：逆迭代(三种 pivot 精度) vs QL-累积-Z vs 块内正交化')
    n = 64
    for k in (2, 4, 8, 16, 32):
        for g in (1e-5, 1e-7, 1e-8):
            acc = {}
            for trial in range(6):
                d0, e0, = make_case(n, k, g, rng)
                lam32, Z = tqli(d0, e0, want_Z=True)
                # f64 高精度 λ（模拟『标量 QL 用 f64』）
                Tf = np.diag(d0.astype(F64))+np.diag(e0.astype(F64), 1)+np.diag(e0.astype(F64), -1)
                lam64 = np.linalg.eigvalsh(Tf)
                lam_hi = lam64.astype(FT)
                lam_lo = (lam64 - lam_hi.astype(F64)).astype(FT)   # two-float 的 lo
                lamq = lam32.astype(F64)
                lamq_hi = lamq.astype(FT); lamq_lo = (lamq-lamq_hi.astype(F64)).astype(FT)
                cands = {
                  'QL累积Z(f32)':      Z,
                  'inv f32λ/f32pivot': polar(disentangle(d0, e0, lamq_hi, None, 3, 'f32'), 1),
                  'inv f64λ/f32pivot': polar(disentangle(d0, e0, lam_hi, None, 3, 'f32'), 1),
                  'inv f64λ/f64pivot': polar(disentangle(d0, e0, lam_hi, lam_lo, 3, 'f64'), 1),
                  'inv f64λ/2f pivot': polar(disentangle(d0, e0, lam_hi, lam_lo, 3, '2f'), 1),
                  'inv f64λ/2f+簇内GS': polar(disentangle(d0, e0, lam_hi, lam_lo, 3, '2f', inblock_orth=True), 1),
                }
                for nm, Y in cands.items():
                    m = analyse(d0, e0, lam32 if nm.startswith('QL') else lam_hi, Y)
                    a = acc.get(nm)
                    if a is None: acc[nm] = {kk: m[kk] for kk in ('dP', 'orth', 'elem', 'mingap')}
                    else:
                        for kk in ('dP', 'orth', 'elem'): a[kk] = max(a[kk], m[kk])
                        a['mingap'] = min(a['mingap'], m['mingap'])
            P(f'\nk={k:2d} g={g:<7g} 实际最小间隔={acc["QL累积Z(f32)"]["mingap"]:.1e}'
              f'  （6 个随机实例取最坏）')
            for nm, a in acc.items():
                flag = 'OK  ' if (a['dP'] <= 5e-4 and a['orth'] < 1e-2) else 'FAIL'
                P(f'   {flag} {nm:22s} dP={a["dP"]:.2e} orth={a["orth"]:.2e} elem={a["elem"]:.2e}')
    open('exp3_out.txt', 'w', encoding='utf-8').write(__doc__+'\n'+'\n'.join(out))

if __name__ == '__main__':
    main()
