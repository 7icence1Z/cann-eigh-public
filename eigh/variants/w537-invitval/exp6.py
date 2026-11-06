"""
w537 exp6：最小代价配置 —— 正交化「只在末轮」vs「每轮」+ 逆迭代轮数
同时确认：正交化只做一次（末轮）能不能达到每轮都做的效果；多做的代价是多少条语句。
"""
import numpy as np
FT = np.float32; F64 = np.float64
TINY = FT(1e-30)
rng = np.random.default_rng(777)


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


def cgs2(Y, passes=2):
    """两遍经典 GS（= 子空间投影再减），对病态基也稳定；与 cube 两次 GEMM 等价"""
    Y = Y.astype(F64).copy()
    for _ in range(passes):
        C = Y.T @ Y
        np.fill_diagonal(C, 0.0)
        Y = Y - Y @ C
    nb = np.sqrt(np.sum(Y*Y, axis=0))
    nb = np.where(nb < 1e-300, 1.0, nb)
    return (Y/nb[None, :]).astype(FT)

def mgs(Y):
    Y = Y.astype(F64); n = Y.shape[1]; Q = Y.copy()
    for i in range(n):
        for _ in range(2):
            for j in range(i):
                Q[:, i] -= (Q[:, j] @ Q[:, i])*Q[:, j]
        Q[:, i] /= max(np.linalg.norm(Q[:, i]), 1e-300)
    return Q.astype(FT)


def invit(d0, e0, lam, rounds, floor_rel=1e-10, orth_mid=0):
    n = len(d0); d0 = d0.astype(FT); e0 = e0.astype(FT)
    scale = FT(np.max(np.abs(d0))+2.0*np.max(np.abs(e0)))
    floor = FT(floor_rel)*scale; lh = lam.astype(FT)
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
        if orth_mid and rd < rounds-1:
            Y = cgs2(Y)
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
    cl = []; cur = [0]
    for i2 in range(1, n):
        if abs(lam[o[i2]]-lam[o[i2-1]]) <= thr*sc: cur.append(i2)
        else: cl.append(cur); cur = [i2]
    cl.append(cur)
    dP = max(np.linalg.norm(Ys[:, np.array(c)]@Ys[:, np.array(c)].T
                            - U[:, np.array(c)]@U[:, np.array(c)].T) for c in cl)
    return dP, float(np.linalg.norm(Ys.T@Ys-np.eye(n)))


print('# exp6 最小代价：正交化位置 × 逆迭代轮数（f64 λ, floor=1e-10, thr=1e-6）')
print('   （每格 = 6 个随机实例的最坏 dP / orth）')
rows = []
for tag, g, k in [('紧簇 g=1e-8 k=32', 1e-8, 32), ('紧簇 g=1e-8 k=8', 1e-8, 8),
                  ('紧簇 g=1e-5 k=32', 1e-5, 32), ('随机(无簇)', 0.0, 0)]:
    acc = {}
    for t in range(6):
        n = 64
        base = np.sort(rng.uniform(-1, 1, n)); sc = np.max(np.abs(base))
        if k:
            p0 = (n-k)//2; base[p0:p0+k] = base[p0]+g*sc*np.arange(k); base = np.sort(base)
        d0, e0 = tri_from_spectrum(base)
        T = np.diag(d0.astype(F64))+np.diag(e0.astype(F64), 1)+np.diag(e0.astype(F64), -1)
        lam = np.linalg.eigvalsh(T).astype(FT)
        for rounds in (1, 2, 3):
            for om in (0, 1):
                Y = invit(d0, e0, lam, rounds, orth_mid=om)
                Y = cgs2(Y)                      # 末轮正交化总是做（1 次 cgs2 = 2 GEMM）
                dP, orth = analyse(d0, e0, lam, Y)
                key = f'inv{rounds}+midGS{om}'
                a = acc.setdefault(key, [0.0, 0.0])
                a[0] = max(a[0], dP); a[1] = max(a[1], orth)
    print(f'\n  {tag}')
    for key in sorted(acc):
        dP, orth = acc[key]
        nstmt = 3*int(key[3]) if False else 0
        print(f'     {key:14s} dP={dP:.2e} orth={orth:.2e} '
              f'{"OK" if dP<=5e-4 and orth<1e-2 else "FAIL"}')
    rows.append(acc)

# ---- 语句数估算（n<=64 标量/向量口径）
print('\n== 语句数估算（n=64，一条 = 一个 n-长向量指令）')
print('   LDLᵀ+前代+回代：3 × n = 192 条/轮   （j 串行，每步 1 条向量语句）')
print('   归一化+符号：2 × 1 = 2 条/轮')
print('   cgs2（2 遍）：每遍 2 个 64×64 GEMM ≈ cube，不计入向量语句；若按向量句算 = 2n=128 条')
for rounds in (1, 2, 3):
    print(f'   inv{rounds}: 向量语句 ≈ {rounds*194} 条（不含 cgs2）')
print('   对比：现有 QL 的 Z 更新 16 000 条 ⇒ 逆迭代整层 ~400-800 条，省 95%+')
