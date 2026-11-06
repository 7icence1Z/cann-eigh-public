"""
w537 exp7：正交化算子选择（CGS/MGS/块内 MGS）× 真实数据 → 定最小可行配置
关键：exp5 的 MGS 通过、exp6 的 CGS 全崩 ⇒ 必须顺序消去。本实验量化：
  (a) 12 个真实 n<=64 矩阵上，末轮正交化用 none/polar1/cgs2/mgs 各是多少 dP
  (b) g=1e-8 紧簇上，per-round 全 MGS vs 仅簇内块 MGS，inv=2/3
  (c) 块内 MGS 的语句成本公式
"""
import struct
import numpy as np
FT = np.float32; F64 = np.float64
TINY = FT(1e-30)
rng = np.random.default_rng(555)


def load_cases(path):
    blob = open(path, 'rb').read(); off = 0
    magic, ver, nc = struct.unpack_from('<iii', blob, off); off += 12
    out = []
    for _ in range(nc):
        n, nlen = struct.unpack_from('<ii', blob, off); off += 8
        name = blob[off:off+nlen].decode('utf-8', 'replace'); off += nlen
        d = np.frombuffer(blob, dtype='<f8', count=n, offset=off).copy(); off += 8*n
        e = np.frombuffer(blob, dtype='<f8', count=max(n-1, 0), offset=off).copy(); off += 8*(n-1)
        off += 8*n*2
        out.append((n, name, d, e))
    return out


def tri_from_spectrum(lam, rng):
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


def blocks_of(lam, thr=1e-6):
    o = np.argsort(lam.astype(F64)); sc = max(np.max(np.abs(lam.astype(F64))), 1e-30)
    bl = []; cur = [o[0]]
    for i in range(1, len(o)):
        if abs(lam[o[i]]-lam[o[i-1]]) <= thr*sc: cur.append(o[i])
        else: bl.append(np.array(cur)); cur = [o[i]]
    bl.append(np.array(cur))
    return bl

def mgs(Y, passes=2, cols=None):
    Y = Y.astype(F64).copy(); n = Y.shape[1]
    idx = list(range(n)) if cols is None else sorted(int(c) for c in cols)
    for i in idx:
        for _ in range(passes):
            for jj in idx:
                if jj >= i: break
                Y[:, i] -= (Y[:, jj] @ Y[:, i])*Y[:, jj]
        nb = np.linalg.norm(Y[:, i])
        Y[:, i] = Y[:, i]/max(nb, 1e-300)
    return Y.astype(FT)

def cgs2(Y, passes=2):
    Y = Y.astype(F64).copy()
    for _ in range(passes):
        C = Y.T@Y; np.fill_diagonal(C, 0.0); Y = Y-Y@C
    nb = np.sqrt(np.sum(Y*Y, axis=0)); nb = np.where(nb < 1e-300, 1.0, nb)
    return (Y/nb[None, :]).astype(FT)

def polar(Y, iters):
    Y = Y.astype(F64); k = Y.shape[1]
    for _ in range(iters):
        Y = Y@(1.5*np.eye(k)-0.5*(Y.T@Y))
        Y = Y/np.maximum(np.sqrt(np.sum(Y*Y, axis=0)), 1e-300)[None, :]
    return Y.astype(FT)

def invit(d0, e0, lam, rounds, orth_mode='none', floor_rel=1e-10, thr=1e-6):
    n = len(d0); d0 = d0.astype(FT); e0 = e0.astype(FT)
    sc = FT(np.max(np.abs(d0))+2.0*np.max(np.abs(e0)))
    floor = FT(floor_rel)*sc; lh = lam.astype(FT)
    bl = blocks_of(lam, thr)
    v = np.cos(1.0+0.5*np.arange(n)).astype(FT)
    Y = np.tile(v[:, None], (1, n)).astype(FT)
    for rd in range(rounds):
        D = d0[:, None]-lh[None, :]
        p = np.empty((n, n), FT); l = np.empty((n, n), FT); p[0] = D[0]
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
        if orth_mode == 'mgs_mid' and rd < rounds:
            Y = mgs(Y)
        elif orth_mode == 'blk_mid' and rd < rounds:
            Y = Y.astype(F64)
            for b in bl:
                if len(b) > 1: Y = mgs(Y, cols=list(b))
            Y = Y.astype(FT)
    return Y

def fixsgn(Y):
    i0 = np.argmax(np.abs(Y), axis=0)
    s = np.sign(Y[i0, np.arange(Y.shape[1])].astype(F64))
    return (Y*np.where(s == 0, 1.0, s)[None, :]).astype(FT)

def analyse(d0, e0, lam, Y, thr=1e-6):
    n = len(d0)
    T = np.diag(d0.astype(F64))+np.diag(e0.astype(F64), 1)+np.diag(e0.astype(F64), -1)
    w, U = np.linalg.eigh(T); sc = max(np.max(np.abs(w)), 1e-30)
    o = np.argsort(lam.astype(F64)); Ys = Y.astype(F64)[:, o]
    bl = blocks_of(lam, thr)
    dP = 0.0
    for b in bl:
        c = np.sort(np.searchsorted(o, b))
        dP = max(dP, np.linalg.norm(Ys[:, c]@Ys[:, c].T - U[:, c]@U[:, c].T))
    return dP, float(np.linalg.norm(Ys.T@Ys-np.eye(n))), max(len(b) for b in bl)


print('# exp7 正交化算子 × 真实数据 / 紧簇')

print('\n== (a) 12 个真实 n<=64 矩阵（inv=3, f64λ, floor=1e-10）')
final = {'none': lambda Y: Y, 'polar1': lambda Y: polar(Y, 1),
         'cgs2': cgs2, 'mgs': mgs}
worst = {k: 0.0 for k in final}
maxblk = 0
for (n, nm, d, e) in load_cases('D:/cann2026/work/w522/b/cases.bin'):
    if n > 64: continue
    T = np.diag(d)+np.diag(e, 1)+np.diag(e, -1)
    lam = np.linalg.eigvalsh(T).astype(FT)
    Y0 = invit(d, e, lam, 3)
    line = [f'   {nm[:14]:14s} n={n:2d}']
    for k, f in final.items():
        Y = f(Y0)
        dP, orth, mb = analyse(d, e, lam, Y)
        maxblk = max(maxblk, mb)
        worst[k] = max(worst[k], max(dP, orth))
        line.append(f'{k}={dP:.1e}/{orth:.0e}')
    print('  '.join(line))
print('   ⇒ 最坏：' + '  '.join(f'{k}={v:.2e}' for k, v in worst.items()) +
      f'   （最大簇@1e-6 = {maxblk}）')

print('\n== (b) g=1e-8 紧簇：全 MGS vs 仅簇内块 MGS（6 例取最坏）')
for k in (8, 16, 32):
    acc = {}
    for t in range(6):
        n = 64
        base = np.sort(rng.uniform(-1, 1, n)); sc = np.max(np.abs(base))
        p0 = (n-k)//2; base[p0:p0+k] = base[p0]+1e-8*sc*np.arange(k)
        base = np.sort(base)
        d0, e0 = tri_from_spectrum(base, rng)
        T = np.diag(d0.astype(F64))+np.diag(e0.astype(F64), 1)+np.diag(e0.astype(F64), -1)
        lam = np.linalg.eigvalsh(T).astype(FT)
        for name, om, rounds, fin in (
                ('inv2 无正交+polar1', 'none', 2, lambda Y: polar(Y, 1)),
                ('inv3 无正交+polar1', 'none', 3, lambda Y: polar(Y, 1)),
                ('inv2 块MGS每轮', 'blk_mid', 2, mgs),
                ('inv3 块MGS每轮', 'blk_mid', 3, mgs),
                ('inv2 全MGS每轮', 'mgs_mid', 2, mgs),
                ('inv3 全MGS每轮', 'mgs_mid', 3, mgs),
        ):
            Y = fin(invit(d0, e0, lam, rounds, om))
            dP, orth, _ = analyse(d0, e0, lam, Y)
            a = acc.setdefault(name, [0.0, 0.0])
            a[0] = max(a[0], dP); a[1] = max(a[1], orth)
    print(f'   k={k}')
    for name, (dP, orth) in acc.items():
        print(f'      {name:20s} dP={dP:.2e} orth={orth:.2e} '
              f'{"OK" if dP<=5e-4 and orth<1e-2 else "FAIL"}')

print('\n== (c) 块内 MGS 语句成本（n=64, 一条 = 一个 n-长向量语句）')
print('   簇大小 k_c：块内 MGS 每条通道 2×(k_c-1) 条 ⇒ 块内共 2·k_c² 条')
for kc in (1, 2, 4, 8, 16, 32, 64):
    print(f'   k_c={kc:2d}: 2·k_c² = {2*kc*kc:5d} 条/轮   三轮 = {6*kc*kc:6d} 条'
          f'   （对比 QL Z 更新 16 000 条）')
