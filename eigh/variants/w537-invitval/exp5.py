"""
w537 exp5：紧簇（g=1e-7/1e-8）上「列怎么拉回正交」—— 极化 vs 每轮 MGS vs 簇内共同 shift
背景：exp3/exp4 显示 g<=1e-7 时列会近乎平行 ⇒ 投影都错。要判定哪个正交化手段能救、代价多少。
输出：dP/orth/最小奇异值 sigma_min（sigma_min 才是能不能救的物理量）
"""
import numpy as np
FT = np.float32; F64 = np.float64
TINY = FT(1e-30)
rng = np.random.default_rng(20261101)


def tri_from_spectrum(lam):
    lam = np.asarray(lam, F64); n = len(lam)
    Q = np.zeros((n, n)); al = np.zeros(n); be = np.zeros(n-1)
    q = rng.standard_normal(n); q /= np.linalg.norm(q)
    for j in range(n):
        Q[:, j] = q; z = lam*q; al[j] = q.dot(z); z -= al[j]*q
        if j: z -= be[j-1]*Q[:, j-1]
        for _ in range(2): z -= Q[:, :j+1] @ (Q[:, :j+1].T @ z)
        b = np.linalg.norm(z)
        if j < n-1: be[j] = max(b, 1e-14); q = z/be[j]
    return al.astype(FT), be.astype(FT)


def invit(d0, e0, lam, rounds, floor_rel=1e-10, each_mgs=False, common_shift=None,
          ret_iter=False):
    n = len(d0); d0 = d0.astype(FT); e0 = e0.astype(FT)
    scale = FT(np.max(np.abs(d0))+2.0*np.max(np.abs(e0)))
    floor = FT(floor_rel)*scale
    lh = lam.astype(FT) if common_shift is None else np.full(n, FT(common_shift), FT)
    v = np.cos(1.0+0.5*np.arange(n)).astype(FT)
    Y = np.tile(v[:, None], (1, n)).astype(FT)
    sigs = []
    for _ in range(rounds):
        D = d0[:, None]-lh[None, :]
        p = np.empty((n, n), FT); l = np.empty((n, n), FT)
        p[0] = D[0]
        for j in range(1, n):
            lj = e0[j-1]/np.where(p[j-1] == 0, floor, p[j-1]); l[j-1] = lj
            nxt = D[j]-lj*e0[j-1]; nxt = np.where(nxt == 0, floor, nxt)
            sm = np.abs(nxt) < floor
            p[j] = np.where(sm, np.where(nxt >= 0, floor, -floor), nxt)
        l[n-1] = 0.0
        y = np.empty((n, n), FT); y[0] = Y[0]
        for j in range(1, n): y[j] = Y[j]-l[j-1]*y[j-1]
        y = y/p
        for j in range(n-2, -1, -1): y[j] = y[j]-l[j]*y[j+1]
        nr = np.sqrt(np.sum(y*y, axis=0)).astype(FT)
        nr = np.where(nr < TINY, FT(1.0), nr)
        Y = fixsgn((y/nr).astype(FT))
        if each_mgs:
            Y = mgs(Y.astype(F64)).astype(FT)
        if ret_iter:
            sigs.append(float(np.min(np.linalg.svd(Y.astype(F64), compute_uv=False))))
    return (Y, sigs) if ret_iter else Y

def mgs(Y):
    n = Y.shape[0]
    Q = Y.copy()
    for i in range(n):
        for _ in range(2):
            for j in range(i):
                Q[:, i] -= (Q[:, j] @ Q[:, i])*Q[:, j]
        nb = np.linalg.norm(Q[:, i])
        Q[:, i] = Q[:, i]/max(nb, 1e-300)
    return Q

def polar(Y, iters):
    Y = Y.astype(F64); k = Y.shape[1]
    out = []
    for _ in range(iters):
        Y = Y @ (1.5*np.eye(k)-0.5*(Y.T@Y))
        Y = Y/np.maximum(np.sqrt(np.sum(Y*Y, axis=0)), 1e-300)[None, :]
        out.append(float(np.linalg.norm(Y.T@Y-np.eye(k))))
    return Y.astype(FT), out

def fixsgn(Y):
    i0 = np.argmax(np.abs(Y), axis=0)
    s = np.sign(Y[i0, np.arange(Y.shape[1])].astype(F64))
    return (Y*np.where(s == 0, 1.0, s)[None, :]).astype(FT)

def analyse(d0, e0, lam, Y, thr=1e-6):
    n = len(d0)
    T = np.diag(d0.astype(F64))+np.diag(e0.astype(F64), 1)+np.diag(e0.astype(F64), -1)
    w, U = np.linalg.eigh(T); sc = max(np.max(np.abs(w)), 1e-30)
    o = np.argsort(lam.astype(F64)); Ys = Y.astype(F64)[:, o]
    cl = []; cur = [0]
    for i2 in range(1, n):
        if abs(lam[o[i2]]-lam[o[i2-1]]) <= thr*sc: cur.append(i2)
        else: cl.append(cur); cur = [i2]
    cl.append(cur)
    dP = max(np.linalg.norm(Ys[:, np.array(c)]@Ys[:, np.array(c)].T
                            - U[:, np.array(c)]@U[:, np.array(c)].T) for c in cl)
    return dP, float(np.linalg.norm(Ys.T@Ys-np.eye(n)))


print('# exp5 紧簇列正交化手段对比')
# ---- 0. 极化对「近退化列」的收敛率（理论 vs 实测）
print('\n== 0. 极化迭代对近平行两列的收敛（sigma_min 对应的收敛率）')
A = np.random.randn(64, 2)
for eps in (1e-1, 1e-3, 1e-6, 1e-9):
    Y = np.zeros((64, 2)); Y[:, 0] = A[:, 0]/np.linalg.norm(A[:, 0])
    u = A[:, 1]-A[:, 0]*np.dot(A[:, 0], A[:, 1]); u /= np.linalg.norm(u)
    Y[:, 1] = np.cos(eps)*Y[:, 0]+np.sin(eps)*u
    _, errs = polar(Y, 8)
    print(f'   eps={eps:.0e}  sigma_min={np.sin(eps):.0e}  orth 逐轮: ' +
          ' '.join(f'{e:.1e}' for e in errs[:5]))

# ---- 1. 紧簇上三种正交化
print('\n== 1. g=1e-7 / 1e-8，k=8/16/32（6 例取最坏；f64 λ）')
for g in (1e-7, 1e-8):
    for k in (8, 16, 32):
        acc = {}
        for t in range(6):
            n = 64
            base = np.sort(rng.uniform(-1, 1, n)); sc = np.max(np.abs(base))
            p0 = (n-k)//2; base[p0:p0+k] = base[p0]+g*sc*np.arange(k)
            base = np.sort(base)
            d0, e0 = tri_from_spectrum(base)
            T = np.diag(d0.astype(F64))+np.diag(e0.astype(F64), 1)+np.diag(e0.astype(F64), -1)
            lam = np.linalg.eigvalsh(T).astype(FT)
            cands = {}
            Y0 = invit(d0, e0, lam, 3)
            cands['inv3 + polar1'] = polar(Y0, 1)[0]
            cands['inv3 + polar3'] = polar(Y0, 3)[0]
            cands['inv3(mgs每轮) + polar1'] = polar(invit(d0, e0, lam, 3, each_mgs=True), 1)[0]
            cands['inv3(mgs每轮) + mgs'] = mgs(invit(d0, e0, lam, 3, each_mgs=True).astype(F64)).astype(FT)
            # 簇内共同 shift（用簇中点的 λ），前缀 RHS 用单位阵块
            cen = float(np.median(lam.astype(F64)[np.argsort(lam.astype(F64))[p0:p0+k]]))
            Yc, sigs = invit(d0, e0, lam, 3, each_mgs=True, ret_iter=True)
            smin = min(sigs)
            for nm, Y in cands.items():
                dP, orth = analyse(d0, e0, lam, Y)
                a = acc.setdefault(nm, [0, 0])
                a[0] = max(a[0], dP); a[1] = max(a[1], orth)
        print(f'   g={g:.0e} k={k:2d}  σ_min(迭代 3 轮后, mgs 版本, 6 例最坏)={smin:.1e}')
        for nm, (dP, orth) in acc.items():
            print(f'      {nm:32s} dP={dP:.2e} orth={orth:.2e} '
                  f'{"OK" if dP<=5e-4 and orth<1e-2 else "FAIL"}')
