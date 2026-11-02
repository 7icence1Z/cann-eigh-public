"""
w537 exp4：真实数据全流程 + pivot 地板扫描 + 溢出复现

数据：work\w522\b\cases.bin（36 个真实三对角，来自 eigh 判题链）+ cases_big.bin（n=200/256）
问题：
 1. 真实数据的紧簇到底有多紧？（相对间隔 / 1e-6 阈值下的簇大小）—— 决定簇风险是不是现实风险
 2. 全流程在 36 个真实矩阵上 0 失败吗？两种 λ 精度（f32 QL / f64）分别怎样？
 3. pivot 地板 1e-10 → 1e-13 → 1e-15 能不能提高紧簇分辨率？到哪溢出？
 4. 复现 w475 的 pivGuard=1e-18 ⇒ norm=inf
"""
import struct, sys
import numpy as np
FT = np.float32; F64 = np.float64
TINY = FT(1e-30)


# ---------------------------------------------------------------- 读 cases.bin
def load_cases(path):
    blob = open(path, 'rb').read()
    off = 0
    magic, ver, nc = struct.unpack_from('<iii', blob, off); off += 12
    assert magic == 0x45494748, hex(magic)
    out = []
    for _ in range(nc):
        n, nlen = struct.unpack_from('<ii', blob, off); off += 8
        name = blob[off:off+nlen].decode('utf-8', 'replace'); off += nlen
        d = np.frombuffer(blob, dtype='<f8', count=n, offset=off).copy(); off += 8*n
        e = np.frombuffer(blob, dtype='<f8', count=max(n-1, 0), offset=off).copy(); off += 8*(n-1)
        off += 8*n*2
        out.append((n, name, d, e))
    return out


# ---------------------------------------------------------------- f32 标量 QL（λ，可选 Z）
def tqli(d0, e0, want_Z=False, maxit=80):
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
            if it > maxit: break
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
                    Z[:, i+1] = (s*z0+c*z1).astype(FT); Z[:, i] = (c*z0-s*z1).astype(FT)
            d[l] = FT(d[l]-p); e[l] = g; e[m] = FT(0.0)
    return d, Z


# ---------------------------------------------------------------- 逆迭代
def invit(d0, e0, lam, rounds=3, floor_rel=1e-10, sig_rel=0.0, lam_lo=None,
          ret_norm=False):
    n = len(d0)
    d0 = d0.astype(FT); e0 = e0.astype(FT)
    scale = FT(np.max(np.abs(d0)) + 2.0*np.max(np.abs(e0)))
    floor = FT(floor_rel)*scale
    sig = FT(sig_rel)*scale
    lh = lam.astype(FT)
    ll = np.zeros(n, FT) if lam_lo is None else lam_lo.astype(FT)
    v = np.cos(1.0+0.5*np.arange(n)).astype(FT)
    Y = np.tile(v[:, None], (1, n)).astype(FT)
    maxnrm = 0.0; ninf = 0
    for _ in range(rounds):
        D = ((d0[:, None]-lh[None, :]) - ll[None, :]) - sig
        p = np.empty((n, n), FT); l = np.empty((n, n), FT)
        p[0] = D[0]
        for j in range(1, n):
            lj = e0[j-1]/np.where(p[j-1] == 0, floor, p[j-1])
            l[j-1] = lj
            nxt = D[j] - lj*e0[j-1]
            nxt = np.where(nxt == 0, floor, nxt)
            sm = np.abs(nxt) < floor
            p[j] = np.where(sm, np.where(nxt >= 0, floor, -floor), nxt)
        l[n-1] = 0.0
        y = np.empty((n, n), FT); y[0] = Y[0]
        for j in range(1, n): y[j] = Y[j]-l[j-1]*y[j-1]
        y = y/p
        for j in range(n-2, -1, -1): y[j] = y[j]-l[j]*y[j+1]
        nrm = np.sqrt(np.sum(y*y, axis=0)).astype(FT)
        maxnrm = max(maxnrm, float(np.max(nrm)))
        ninf += int(np.sum(~np.isfinite(nrm)))
        bad = (nrm == 0) | (nrm > FT(1e30)) | ~np.isfinite(nrm)
        nrm = np.where(bad | (nrm < TINY), FT(1.0), nrm)
        Y = fixsgn((y/nrm).astype(FT))
    if ret_norm:
        return Y, maxnrm, ninf
    return Y

def fixsgn(Y):
    i0 = np.argmax(np.abs(Y), axis=0)
    s = np.sign(Y[i0, np.arange(Y.shape[1])].astype(F64))
    return (Y*np.where(s == 0, 1.0, s)[None, :]).astype(FT)

def polar(Y, iters):
    Y = Y.astype(F64); n = Y.shape[0]
    for _ in range(iters):
        Y = Y @ (1.5*np.eye(n)-0.5*(Y.T@Y))
        Y = Y/np.maximum(np.sqrt(np.sum(Y*Y, axis=0)), 1e-30)[None, :]
    return Y.astype(FT)


# ---------------------------------------------------------------- 指标
def analyse(d0, e0, lam, Y, thr=1e-6):
    n = len(d0)
    T = np.diag(d0.astype(F64))+np.diag(e0.astype(F64), 1)+np.diag(e0.astype(F64), -1)
    w, U = np.linalg.eigh(T)
    sc = max(np.max(np.abs(w)), 1e-30)
    o = np.argsort(lam.astype(F64)); Ys = Y.astype(F64)[:, o]
    cl = []; cur = [0]
    for idx in range(1, n):
        if abs(lam[o[idx]]-lam[o[idx-1]]) <= thr*sc: cur.append(idx)
        else: cl.append(cur); cur = [idx]
    cl.append(cur)
    dP = 0.0
    for c in cl:
        c = np.array(c)
        dP = max(dP, np.linalg.norm(Ys[:, c]@Ys[:, c].T - U[:, c]@U[:, c].T))
    s = np.sign(np.sum(Ys*U, axis=0)); s = np.where(s == 0, 1.0, s)
    return dict(dP=dP, orth=float(np.linalg.norm(Ys.T@Ys-np.eye(n))),
                elem=float(np.max(np.abs(Ys*s[None, :]-U))),
                big=max(len(c) for c in cl),
                mingap=float(np.min(np.diff(w)/sc)),
                lrel=float(np.max(np.abs(np.sort(lam.astype(F64))-w))/sc))


def gap_stats(d0, e0):
    n = len(d0)
    T = np.diag(d0.astype(F64))+np.diag(e0.astype(F64), 1)+np.diag(e0.astype(F64), -1)
    w = np.linalg.eigvalsh(T)
    sc = max(np.max(np.abs(w)), 1e-30)
    g = np.diff(w)/sc
    out = {'mingap': float(np.min(g))}
    for thr in (1e-4, 1e-5, 1e-6):
        cl = []; cur = [0]
        for idx in range(1, n):
            if g[idx-1] <= thr: cur.append(idx)
            else: cl.append(cur); cur = [idx]
        cl.append(cur)
        out[f'big{thr:g}'] = max(len(c) for c in cl)
    return out


# ---------------------------------------------------------------- 主
def main():
    log = []
    P = lambda s: (log.append(s), print(s))
    P('# exp4 真实数据 cases.bin（36 个）+ 地板扫描 + 溢出复现')

    # ---------------- 1. 真实数据的簇统计
    cases = load_cases('D:/cann2026/work/w522/b/cases.bin')
    try:
        cases_big = load_cases('D:/cann2026/work/w522/b/cases_big.bin')
    except Exception:
        cases_big = []
    P(f'\n== 1. {len(cases)} 个真实三对角（n<=64）+ {len(cases_big)} 个大 n 的谱结构')
    P('   name            n   最小相对间隔  最大簇@1e-4 @1e-5 @1e-6')
    allmin = []
    for (n, nm, d, e) in cases:
        s = gap_stats(d, e); allmin.append(s['mingap'])
        P(f'   {nm[:14]:14s} {n:3d}  {s["mingap"]:.3e}   '
          f'{s["big0.0001"]:3d} {s["big1e-05"]:3d} {s["big1e-06"]:3d}')
    P(f'   ⇒ 36 例最小相对间隔：min={np.min(allmin):.3e} 中位={np.median(allmin):.3e}')
    if cases_big:
        bm = [gap_stats(d, e)['mingap'] for (n, nm, d, e) in cases_big]
        P(f'   big({len(cases_big)} 例)：最小相对间隔 min={np.min(bm):.3e}')

    # ---------------- 2. 全流程在真实矩阵上
    P('\n== 2. 全流程 36 个真实矩阵（判据 dP<=5e-4, orth<1e-2）')
    P('   name            n  | f32λ+f32piv  dP / orth / rand | f64λ+f32piv | f64λ+1e-13fl | QL累积Z')
    nfail = {'f32': 0, 'f64': 0, 'f64f13': 0, 'ql': 0}
    worst = {k: 0.0 for k in nfail}
    for (n, nm, d, e) in cases:
        if n > 64:
            continue
        lam32, Z = tqli(d, e, want_Z=True)
        T = np.diag(d)+np.diag(e, 1)+np.diag(e, -1)
        lam64 = np.linalg.eigvalsh(T)
        hi = lam64.astype(FT); lo = (lam64-hi.astype(F64)).astype(FT)
        res = {}
        for tag, Y, lam in (
            ('f32', polar(invit(d, e, lam32, 3, 1e-10), 1), lam32),
            ('f64', polar(invit(d, e, hi, 3, 1e-10, lam_lo=lo), 1), hi),
            ('f64f13', polar(invit(d, e, hi, 3, 1e-13, lam_lo=lo), 1), hi),
            ('ql', Z, lam32),
        ):
            m = analyse(d, e, lam, Y); res[tag] = m
            w = max(m['dP'], m['orth'])
            worst[tag] = max(worst[tag], w)
            if m['dP'] > 5e-4 or m['orth'] >= 1e-2:
                nfail[tag] += 1
        P(f'   {nm[:14]:14s} {n:3d} | {res["f32"]["dP"]:.1e}/{res["f32"]["orth"]:.0e}/'
          f'{res["f32"]["lrel"]:.0e} | {res["f64"]["dP"]:.1e}/{res["f64"]["orth"]:.0e} | '
          f'{res["f64f13"]["dP"]:.1e}/{res["f64f13"]["orth"]:.0e} | {res["ql"]["dP"]:.1e}/'
          f'{res["ql"]["orth"]:.0e}')
    P(f'   ⇒ 失败数：f32λ+f32piv={nfail["f32"]}  f64λ+f32piv={nfail["f64"]}  '
      f'f64λ+1e-13={nfail["f64f13"]}  QL累积Z={nfail["ql"]}')
    P(f'   ⇒ 最坏 dP/orth：' + '  '.join(f'{k}={v:.2e}' for k, v in worst.items()))

    # ---------------- 3. 地板扫描：紧簇 g=1e-7 时的分辨率
    P('\n== 3. pivot 地板 vs 紧簇分辨率（f64λ；g=1e-7；k=8/16/32；6 例取最坏）')
    rng = np.random.default_rng(4242)

    def tri_from_spectrum(lam):
        lam = np.asarray(lam, F64); nn = len(lam)
        Q = np.zeros((nn, nn)); al = np.zeros(nn); be = np.zeros(nn-1)
        q = rng.standard_normal(nn); q /= np.linalg.norm(q)
        for j in range(nn):
            Q[:, j] = q; z = lam*q; al[j] = q.dot(z); z -= al[j]*q
            if j: z -= be[j-1]*Q[:, j-1]
            for _ in range(2): z -= Q[:, :j+1] @ (Q[:, :j+1].T @ z)
            b = np.linalg.norm(z)
            if j < nn-1: be[j] = max(b, 1e-14); q = z/be[j]
        return al.astype(FT), be.astype(FT)

    for k in (8, 16, 32):
        acc = {}
        for t in range(6):
            nn = 64
            base = np.sort(rng.uniform(-1, 1, nn)); sc = np.max(np.abs(base))
            p0 = (nn-k)//2
            base[p0:p0+k] = base[p0] + 1e-7*sc*np.arange(k)
            base = np.sort(base)
            d0, e0 = tri_from_spectrum(base)
            T = np.diag(d0.astype(F64))+np.diag(e0.astype(F64), 1)+np.diag(e0.astype(F64), -1)
            lam64 = np.linalg.eigvalsh(T); hi = lam64.astype(FT)
            lo = (lam64-hi.astype(F64)).astype(FT)
            for fl in (1e-8, 1e-10, 1e-12, 1e-14, 1e-16, 1e-18):
                Y, mn, ni = invit(d0, e0, hi, 3, fl, lam_lo=lo, ret_norm=True)
                m = analyse(d0, e0, hi, polar(Y, 1))
                a = acc.setdefault(fl, dict(dP=0, orth=0, maxnrm=0, ninf=0))
                a['dP'] = max(a['dP'], m['dP']); a['orth'] = max(a['orth'], m['orth'])
                a['maxnrm'] = max(a['maxnrm'], mn); a['ninf'] += ni
        P(f'   k={k}')
        for fl, a in sorted(acc.items()):
            P(f'      floor={fl:<7g} dP={a["dP"]:.2e} orth={a["orth"]:.2e} '
              f'max|x|={a["maxnrm"]:.2e} norm=inf 次数={a["ninf"]}  '
              f'{"OK" if a["dP"]<=5e-4 and a["orth"]<1e-2 else "FAIL"}')

    # ---------------- 4. 溢出复现（w475 的 pivGuard=1e-18）
    P('\n== 4. 溢出复现：floor=1e-18 在真实大 n 矩阵上（w475 报告的现象）')
    for (n, nm, d, e) in cases_big[:4]:
        lam64 = np.linalg.eigvalsh(np.diag(d)+np.diag(e, 1)+np.diag(e, -1))
        hi = lam64.astype(FT); lo = (lam64-hi.astype(F64)).astype(FT)
        for fl in (1e-10, 1e-15, 1e-18):
            _, mn, ni = invit(d, e, hi, 3, fl, lam_lo=lo, ret_norm=True)
            P(f'   {nm[:14]:14s} n={n:3d} floor={fl:<7g} max|x|={mn:.2e} '
              f'inf/nan 列数={ni}  {"← 溢出" if mn > 1e18 or ni else ""}')
    open('exp4_out.txt', 'w', encoding='utf-8').write(__doc__+'\n'+'\n'.join(log))

if __name__ == '__main__':
    main()
