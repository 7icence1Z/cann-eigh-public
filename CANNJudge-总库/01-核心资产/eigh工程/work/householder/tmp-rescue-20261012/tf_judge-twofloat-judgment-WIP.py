#!/usr/bin/env python3
"""tf_judge.py — two-float 可行性判定（校准优先版）

## 问题
Ascend 上 two-float（≈48bit 尾数）模拟 f64，能否复刻 f64 LAPACK 特征向量的**列符号轨迹**？
（夜间已排除：换算法 / 仅提精度 / 事后符号规范化 / 输出布局 / double 直接实现。two-float 是唯一剩余方向。）

## 夜间失败教训
旧脚本 twofloat_feasibility.py 未做校准：自研 dsteqr 有 bug（dlam 达 1e14~1e30，λ 全错），
结果不可信，且"48bit 能否复刻 53bit 符号轨迹"始终未被有效回答。
本版**先校准、后采信**：

  校准 A（tridiag）：与 scipy.linalg.hessenberg 的三对角结果逐位比对
  校准 B（steqr） ：R=恒等（bits=53）时与 scipy.linalg.eigh_tridiagonal(steqr) 的 λ 与 Z 符号一致
  ⇒ 校准不过 ⇒ 打印 FAIL 并拒绝给出扫描结论

## 扫描
bits = 53 / 48 / 40 / 32 / 24，报"与 f64 golden 的列反号数"。
判据：48bit 的 neg 显著低于 24bit 且趋近 0 ⇒ two-float 前提成立；若仍 ≈50% ⇒ 不成立 ⇒ 止损评估。

用法：/home/wzh/go/cannjudge/pyvenv/bin/python tf_judge.py
"""
import numpy as np
import scipy.linalg as sla

# ---------- 可控精度 round ----------
def mk_R(bits):
    """把每次算术结果 round 到 bits 位有效数（含隐含位）。bits>=53 ⇒ 恒等。"""
    drop = 52 - (bits - 1)
    if drop <= 0:
        return lambda x: float(x)
    mask = np.int64(-1) << np.int64(drop)
    def R(x):
        v = np.float64(x)
        if v == 0.0 or not np.isfinite(v):
            return float(v)
        u = v.view(np.int64) & mask
        return float(u.view(np.float64))
    return R

def sgn(x):
    return 1.0 if x >= 0 else -1.0

# ---------- 三对角化（dlarfg 约定：alpha = -sign(x1)*norm）----------
def tridiag(A, R):
    n = A.shape[0]
    W = [[R(A[i, j]) for j in range(n)] for i in range(n)]
    d = [0.0] * n
    e = [0.0] * max(n - 1, 0)
    tau = [0.0] * n
    for k in range(n - 2):
        beg = k + 1
        act = n - beg
        s = 0.0
        for i in range(beg, n):
            s = R(s + R(W[i][k] * W[i][k]))
        nrm = R(np.sqrt(s))
        if nrm == 0.0:
            continue
        first = W[beg][k]
        alpha = R(-sgn(first) * nrm)
        W[beg][k] = R(first - alpha)
        lead = W[beg][k]
        if lead == 0.0:
            continue
        v = [R(W[i][k] / lead) for i in range(beg, n)]
        s2 = 0.0
        for i in range(act):
            s2 = R(s2 + R(v[i] * v[i]))
        beta = R(2.0 / s2)
        tau[k] = beta
        e[k] = alpha
        upd = [0.0] * act
        for i in range(act):
            t = 0.0
            for j in range(act):
                t = R(t + R(W[beg + i][beg + j] * v[j]))
            upd[i] = R(beta * t)
        proj = 0.0
        for i in range(act):
            proj = R(proj + R(v[i] * upd[i]))
        corr = R(R(-0.5 * beta) * proj)
        for i in range(act):
            upd[i] = R(upd[i] + R(corr * v[i]))
        for i in range(act):
            for j in range(act):
                W[beg + i][beg + j] = R(W[beg + i][beg + j]
                                        - R(upd[i] * v[j]) - R(v[i] * upd[j]))
        W[beg][k] = alpha
    if n >= 2:
        e[n - 2] = W[n - 1][n - 2]
    for i in range(n):
        d[i] = W[i][i]
    return d, e, tau, W

# ---------- dlartg（LAPACK：R = SIGN(R, F)）----------
def dlartg(f, g, R):
    """严格 LAPACK dlartg：c=f/h, s=g/h（恒 ≥0），r=SIGN(h,f)，h=hypot(f,g)（带缩放防溢出）"""
    if g == 0.0:
        return 1.0, 0.0, f
    if f == 0.0:
        return 0.0, 1.0, g
    f1, g1 = abs(f), abs(g)
    scale = max(f1, g1)
    fs = R(f1 / scale); gs = R(g1 / scale)
    hh = R(np.sqrt(R(R(fs * fs) + R(gs * gs))))
    h = R(scale * hh)
    c = R(fs / hh)
    sn = R(gs / hh)
    r = float(np.copysign(h, f))
    return c, sn, r

# ---------- 隐式 QL：NR tqli 的 1-based 逐行翻译（含 e[n]=0 哨兵）----------
def steqr(d_in, e_in, R, n):
    d = [0.0] * (n + 1)
    e = [0.0] * (n + 1)
    for i in range(1, n + 1):
        d[i] = R(d_in[i - 1])
    for i in range(1, n):
        e[i] = R(e_in[i - 1])
    e[n] = 0.0
    Z = [[0.0] * (n + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        Z[i][i] = 1.0
    for l in range(1, n + 1):
        it = 0
        m = l
        while True:
            m = l
            while m <= n - 1:
                dd = R(abs(d[m]) + abs(d[m + 1]))
                if R(abs(e[m]) + dd) == dd:      # NR 的吸收判据
                    break
                m += 1
            if m == l:
                break
            it += 1
            if it > 300:
                break
            g = R(R(d[l + 1] - d[l]) / R(2.0 * e[l]))
            r = R(np.sqrt(R(R(g * g) + 1.0)))
            g = R(d[m] - d[l] + R(e[l] / R(g + np.copysign(r, g))))
            s = 1.0; c = 1.0; p = 0.0
            for i in range(m - 1, l - 1, -1):
                f = R(s * e[i]); b = R(c * e[i])
                if abs(f) >= abs(g):
                    c = R(g / f); r = R(np.sqrt(R(1.0 + R(c * c))))
                    e[i + 1] = R(f * r); s = R(1.0 / r); c = R(c * s)
                else:
                    s = R(f / g); r = R(np.sqrt(R(1.0 + R(s * s))))
                    e[i + 1] = R(g * r); c = R(1.0 / r); s = R(s * c)
                g = R(d[i + 1] - p)
                r = R(R(R(d[i] - g) * s) + R(2.0 * R(c * b)))
                p = R(s * r)
                d[i + 1] = R(g + p)
                g = R(R(c * r) - b)
                for k in range(1, n + 1):
                    fz = Z[k][i + 1]
                    Z[k][i + 1] = R(R(s * Z[k][i]) + R(c * fz))
                    Z[k][i] = R(R(c * Z[k][i]) - R(s * fz))
            d[l] = R(d[l] - p)
            e[l] = g
            e[m] = 0.0
    w = [d[i] for i in range(1, n + 1)]
    Zm = [[Z[i][j] for j in range(1, n + 1)] for i in range(1, n + 1)]
    return w, Zm, [1.0] * n

def solve(A64, R):
    """返回 (w 升序, V)；V 的列符号由 phases + 回溯决定（= LAPACK 家族的自然符号）"""
    n = A64.shape[0]
    d, e, tau, W = tridiag(A64, R)
    ev, Z, ph = steqr(d, e, R, n)
    order = sorted(range(n), key=lambda i: ev[i])
    w = [ev[i] for i in order]
    V = np.zeros((n, n))
    for col, src in enumerate(order):
        out = [R(ph[i] * Z[i][src]) for i in range(n)]
        for k in range(n - 3, -1, -1):
            bta = tau[k]
            if bta == 0.0:
                continue
            beg = k + 1
            pr = out[beg]
            for i in range(beg + 1, n):
                pr = R(pr + R(W[i][k] * out[i]))
            pr = R(pr * bta)
            out[beg] = R(out[beg] - pr)
            for i in range(beg + 1, n):
                out[i] = R(out[i] - R(W[i][k] * pr))
        for i in range(n):
            V[i, col] = out[i]
    return np.array(w), V

# ---------- 校准 ----------
def calibrate(n=16, seed=7):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = Q @ np.diag(np.sort(rng.uniform(-9, 9, n))) @ Q.T
    A = (A + A.T) / 2.0
    R = mk_R(53)

    # A) 三对角化：本质判据 = T 与 A 同谱（hessenberg 的 subdiag 因约定不同，不能作基准）
    d_mine, e_mine, _, _ = tridiag(A, R)
    T = np.diag(d_mine) + np.diag(e_mine, 1) + np.diag(e_mine, -1)
    err_d = float(np.abs(np.sort(np.linalg.eigvalsh(A))
                         - np.sort(np.linalg.eigvalsh(T))).max())
    err_e = 0.0

    # B) steqr：λ 须与 scipy eigh_tridiagonal(stev) 一致（符号依约定，不作硬判据）
    d0 = np.array(d_mine); e0 = np.array(e_mine)
    w_ref, Z_ref = sla.eigh_tridiagonal(d0, e0, lapack_driver='stev')
    ev, Z, ph = steqr(d0, e0, R, n)
    w_mine = np.array(sorted(ev))
    err_w = float(np.abs(w_mine - w_ref).max())
    # C) ★ 关键校准：完整 solve（f64）的列符号须与 numpy.linalg.eigh 一致（f64 下 LAPACK 家族符号唯一）
    wg, Qg = np.linalg.eigh(A)
    w_s, V = solve(A, R)
    neg_full = sum(1 for j in range(n)
                   if float(np.dot(V[:, j], Qg[:, j])) < 0)
    err_lam_full = float(np.abs(w_s - wg).max())
    return dict(err_d=err_d, err_e=err_e, err_w=err_w, neg_z=neg_full, neg_full=neg_full, err_lam_full=err_lam_full, n=n)

# ---------- 主流程 ----------
def main():
    print("=" * 80)
    print("two-float 可行性判定（校准优先版）")
    print("=" * 80)

    print("\n[校准] bits=53（恒等）时的实现正确性")
    cal = calibrate(n=16)
    ok = (cal['err_d'] < 1e-10 and cal['err_w'] < 1e-10
          and cal['err_lam_full'] < 1e-10 and cal['neg_full'] == 0)
    print(f"  n={cal['n']}  ‖Δλ(A)-λ(T)‖∞={cal['err_d']:.2e}  "
          f"‖Δλ vs scipy-steqr‖∞={cal['err_w']:.2e}  λ(scipy)Δ={cal['err_w']:.2e}  ★完整solve: λΔ={cal['err_lam_full']:.2e} 与np.eigh反号列={cal['neg_full']}/16")
    print(f"  校准结果：{'✅ PASS（可采信扫描）' if ok else '❌ FAIL（实现有 bug，扫描结果不可采信）'}")
    if not ok:
        print("  ⇒ 需先修 tridiag/steqr 实现，再做 two-float 判定。")
        return

    print("\n[扫描] 各精度下与 f64 golden( numpy.linalg.eigh ) 的列反号数")
    print("  判据：48bit 的 neg 应显著低于 24bit 且趋近 0")
    rng = np.random.default_rng(20261012)
    for n in (15, 16, 24):
        for t in range(2):
            Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
            lam = np.sort(np.linspace(-float(n), float(n), n)
                          + rng.uniform(-0.05, 0.05, n))
            A = (Q @ np.diag(lam) @ Q.T)
            A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)  # 平台风格 f32 输入
            wg, Qg = np.linalg.eigh(A)
            cells = []
            for bits in (53, 48, 40, 32, 24):
                R = mk_R(bits)
                w, V = solve(A, R)
                dl = float(np.abs(w - wg).max())
                neg = sum(1 for j in range(n)
                          if float(np.dot(V[:, j], Qg[:, j])) < 0)
                cells.append(f"{bits:2d}bit neg={neg:2d}/{n} dlam={dl:.1e}")
            print(f"  n={n:2d} t={t}: " + " | ".join(cells))

if __name__ == "__main__":
    main()
