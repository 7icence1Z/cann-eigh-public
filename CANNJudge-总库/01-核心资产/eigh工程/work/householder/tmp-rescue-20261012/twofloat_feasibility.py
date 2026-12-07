"""可行性验证：Ascend 的 two-float(=2×fp32, ~48bit 尾数) 能否复刻 float64 LAPACK 的符号？
方法：实现"精度可调"的 LAPACK 路径（Householder 三对角化 + 严格 dsteqr QL，dlartg 分支），
      只把每次算术结果 round 到指定尾数位，比较与 f64 numpy golden 的列符号。
"""
import numpy as np

BITS = [53, 48, 40, 24]
def mk_round(bits):
    drop = 52 - bits
    if drop <= 0:
        return lambda x: np.float64(x)
    mask = ~np.int64((1 << drop) - 1)
    def r(x):
        v = np.float64(x).view(np.int64)
        return (v & mask).view(np.float64)
    return r

def dlartg(f, g, R):
    """严格 LAPACK dlartg（f2c 版语义）：返回 (c, s, r)，r 的符号取 f"""
    if g == 0.0:
        return (1.0, 0.0, f)
    if f == 0.0:
        return (0.0, 1.0, g)
    f1 = abs(f); g1 = abs(g)
    scale = max(f1, g1)
    fs = R(f / scale); gs = R(g / scale)
    rr = R(np.sqrt(R(R(fs * fs) + R(gs * gs))))
    r = R(rr * scale)
    fs = R(fs / rr); gs = R(gs / rr)
    if f1 > g1:
        c = fs; s = gs
    else:
        c = -gs; s = -fs
    r = float(np.copysign(r, f))          # ★ LAPACK: R = SIGN(R, F)
    return (c, s, r)


def tridiag_then_steqr(A64, R):
    n = A64.shape[0]
    W = np.array(A64, dtype=np.float64)
    d = np.zeros(n); e = np.zeros(n); tau = np.zeros(n); ph = np.ones(n)
    # Householder 三对角化（dlarfg 约定）
    for step in range(n - 2):
        begin = step + 1; act = n - begin
        ref = W[begin:n, step].copy()
        nrm = R(np.sqrt(R(np.sum([R(v*v) for v in ref]))))
        if nrm == 0.0:
            continue
        first = ref[0]
        alpha = R(-(1.0 if first >= 0 else -1.0) * nrm)
        ref[0] = R(first - alpha)
        lead = ref[0]
        ref = np.array([R(v / lead) for v in ref])
        beta = R(2.0 / R(np.sum([R(v*v) for v in ref])))
        tau[step] = beta; e[step] = alpha
        U = W[begin:n, begin:n]
        upd = np.array([R(beta * R(sum([R(U[i, j] * ref[j]) for j in range(act)]))) for i in range(act)])
        proj = R(sum([R(ref[i] * upd[i]) for i in range(act)]))
        corr = R(R(-0.5 * beta) * proj)
        upd = np.array([R(upd[i] + R(corr * ref[i])) for i in range(act)])
        for i in range(act):
            for j in range(act):
                W[begin+i, begin+j] = R(W[begin+i, begin+j] - R(upd[i]*ref[j]) - R(ref[i]*upd[j]))
        W[begin, step] = alpha
    if n > 1:
        e[n-2] = W[n-1, n-2]
    for i in range(n):
        d[i] = W[i, i]
        if i + 1 < n:
            v = e[i]; mag = abs(v)
            e[i] = mag
            ph[i+1] = ph[i] * (v/mag) if mag > 0 else ph[i]
    Z = np.eye(n)
    for left in range(n):
        for it in range(200):
            right = left
            while right + 1 < n:
                scale = abs(d[right]) + abs(d[right+1])
                if abs(e[right]) <= 2.22e-16 * scale: break
                right += 1
            if right == left: break
            # 严格 dsteqr 的 QL 单块
            g = R(R(d[left+1] - d[left]) / R(2.0*e[left]))
            r = R(np.sqrt(R(g*g + 1.0)))
            g = R(d[right] - d[left] + R(e[left] / R(g + np.copysign(r, g))))
            s = 1.0; c = 1.0; p = 0.0
            for i in range(right-1, left-1, -1):
                f = R(s * e[i]); b = R(c * e[i])
                c, s, r_ = dlartg(R(g), f, R)
                if i != left:
                    e[i-1] = r_
                g = R(d[i] - p)
                rr = R(R(R(d[i+1] - g) * s) + R(2.0 * R(c * b)))
                p = R(s * rr)
                d[i] = R(g + p)
                g = R(R(c * rr) - b)
                for k in range(n):
                    f1 = Z[k, i]; f2 = Z[k, i+1]
                    Z[k, i] = R(c*f1 - s*f2); Z[k, i+1] = R(s*f1 + c*f2)
                if abs(f) < 1e-300 and abs(g) < 1e-300: break
            d[left] = R(d[left] - p); e[left] = g; e[right] = 0.0
    perm = np.argsort(d, kind='stable')
    w = d[perm]
    V = np.zeros((n, n))
    for col in range(n):
        src = perm[col]
        out = np.array([R(ph[row] * Z[row, src]) for row in range(n)])
        for step in range(n-3, -1, -1):
            bta = tau[step]
            if bta == 0.0: continue
            begin = step + 1
            pr = out[begin]
            for row in range(begin+1, n): pr = R(pr + R(W[row, step] * out[row]))
            pr = R(pr * bta)
            out[begin] = R(out[begin] - pr)
            for row in range(begin+1, n): out[row] = R(out[row] - R(W[row, step] * pr))
        V[:, col] = out
    return w, V

rng = np.random.default_rng(20261012)
print("=== two-float 可行性：精度 vs 与 f64 golden 的列符号差 ===")
for n in (15, 16):
    for t in range(2):
        X = rng.standard_normal((n, n)); A = ((X + X.T)/2)
        A64 = A.astype(np.float64); A32 = A.astype(np.float32)
        wg, Qg = np.linalg.eigh(A32)      # golden（numpy 内部 f64）
        ref = Qg.astype(np.float64)
        out = []
        for bits in BITS:
            R = mk_round(bits)
            w, V = tridiag_then_steqr(A64, R)
            dots = np.array([np.dot(ref[:, j], V[:, j]) for j in range(n)])
            neg = int((dots < 0).sum())
            dl = float(np.abs(w - wg).max())
            out.append(f"{bits}bit: neg={neg:2d}/{n} dlam={dl:.1e}")
        print(f" n={n} t={t}: " + " | ".join(out))
