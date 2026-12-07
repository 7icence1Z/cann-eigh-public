#!/usr/bin/env python3
"""W571y_LIT_BULK_JACOBI 判定门 part 2 (ASCII output to avoid console codepage issues).

E4  cross-algorithm agreement: is the element-wise 1e-4 criterion algorithm-agnostic?
    pr(A,B) between LAPACK drivers themselves (evd vs evr), and vs fp64 reference.
E5  in-pair mixing angle: subspace angle vs in-subspace basis rotation.
E6  gap cliff location, fine scan.
"""
import numpy as np
import scipy.linalg as sla

ATOL = RTOL = 1e-4
U32 = 2.0 ** -24


def rand_orth(n, rng):
    A = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(A)
    return Q * np.sign(np.diag(R))


def fam_cluster(n, seed, gap=2.5e-4, k=2):
    rng = np.random.default_rng(seed)
    d = np.arange(n, dtype=np.float64) * (2.0 / max(n - 1, 1)) - 1.0
    p = n // 3
    d[p:p + k] = d[p] + gap * np.arange(k)
    Q = rand_orth(n, rng)
    return (Q @ np.diag(d) @ Q.T).astype(np.float32)


def rounds(n):
    m = n if n % 2 == 0 else n + 1
    circle = list(range(m))
    out = []
    for _ in range(m - 1):
        pairs = []
        for i in range(m // 2):
            a, b = circle[i], circle[m - 1 - i]
            if a < n and b < n:
                pairs.append((a, b))
        out.append(pairs)
        circle = [circle[0]] + [circle[-1]] + circle[1:-1]
    return out


def jacobi(A0, tol_off=1e-6, max_sweeps=12):
    A = np.array(A0, dtype=np.float32, copy=True)
    n = A.shape[0]
    V = np.eye(n, dtype=np.float32)
    sch = rounds(n)
    nrm = np.float32(np.sqrt(np.sum(A.astype(np.float64) ** 2)))
    off = np.float32(np.sqrt(np.sum(A.astype(np.float64) ** 2)
                             - np.sum(np.diag(A).astype(np.float64) ** 2)))
    sw = 0
    while sw < max_sweeps and off / nrm > tol_off:
        sw += 1
        for pairs in sch:
            if not pairs:
                continue
            p = np.array([a for a, _ in pairs], dtype=np.intp)
            q = np.array([b for _, b in pairs], dtype=np.intp)
            app = A[p, p].copy(); aqq = A[q, q].copy(); apq = A[p, q].copy()
            zero = (apq == 0.0)
            apq_s = np.where(zero, np.float32(1.0), apq)
            tau = (aqq - app) / (np.float32(2.0) * apq_s)
            t = np.sign(tau) / (np.abs(tau) + np.sqrt(np.float32(1.0) + tau * tau))
            t = np.where(zero, np.float32(0.0), t).astype(np.float32)
            c = (np.float32(1.0) / np.sqrt(np.float32(1.0) + t * t)).astype(np.float32)
            s = (t * c).astype(np.float32)
            Bp = A[:, p].copy(); Bq = A[:, q].copy()
            A[:, p] = c * Bp - s * Bq
            A[:, q] = s * Bp + c * Bq
            Rp = A[p, :].copy(); Rq = A[q, :].copy()
            A[p, :] = c[:, None] * Rp - s[:, None] * Rq
            A[q, :] = s[:, None] * Rp + c[:, None] * Rq
            Vp = V[:, p].copy(); Vq = V[:, q].copy()
            V[:, p] = c * Vp - s * Vq
            V[:, q] = s * Vp + c * Vq
        d = np.diag(A)
        off = np.float32(np.sqrt(max(0.0, np.sum(A.astype(np.float64) ** 2)
                                      - np.sum(d.astype(np.float64) ** 2))))
    d = np.diag(A)
    o = np.argsort(d)
    return d[o], V[:, o], sw


def pr_sign(V, Vref):
    n = V.shape[1]
    tot = hit = 0
    worst = 1.0
    wj = -1
    for j in range(n):
        a = V[:, j].astype(np.float64); b = Vref[:, j].astype(np.float64)
        s = 1.0 if float(np.dot(a, b)) >= 0.0 else -1.0
        ok = np.isclose(a * s, b, atol=ATOL, rtol=RTOL)
        tot += ok.size; hit += int(ok.sum())
        r = float(ok.mean())
        if r < worst:
            worst, wj = r, j
    return hit / tot, worst, wj


def E4():
    print("=" * 92)
    print("E4  cross-algorithm element-wise agreement (n=64, cluster family, 3 seeds)")
    print("    if evd vs evr disagree -> the 1e-4 element-wise criterion is PATH-PINNED,")
    print("    i.e. only reproducible by an algorithm numerically close to the reference.")
    print(f"{'gap':>8} | {'evd32~evr32':>12} {'evd32~evd64':>12} {'evr32~evd64':>12} "
          f"| {'JAC~evd32':>10} {'JAC~evd64':>10} | {'u|A|/gap':>9}")
    for gap in (2.5e-2, 2.5e-3, 1e-3, 5e-4, 2.5e-4, 1e-4, 1e-5):
        acc = {k: [] for k in ('a', 'b', 'c', 'd', 'e')}
        cond = []
        for seed in (12345, 7, 2024):
            A = fam_cluster(n=64, seed=seed, gap=gap)
            w_e32, V_e32 = sla.eigh(A, driver='evd')
            w_r32, V_r32 = sla.eigh(A, driver='evr')
            w_64, V_64 = sla.eigh(A.astype(np.float64))
            dj, Vj, _ = jacobi(A)
            acc['a'].append(pr_sign(V_e32, V_r32)[0])
            acc['b'].append(pr_sign(V_e32, V_64)[0])
            acc['c'].append(pr_sign(V_r32, V_64)[0])
            acc['d'].append(pr_sign(Vj, V_e32)[0])
            acc['e'].append(pr_sign(Vj, V_64)[0])
            g = float(np.min(np.diff(np.sort(w_64))))
            nrmA = float(np.linalg.norm(A.astype(np.float64), 2))
            cond.append(U32 * nrmA / max(g, 1e-300))
        m = {k: float(np.mean(v)) for k, v in acc.items()}
        print(f"{gap:>8.1e} | {m['a']:>12.6f} {m['b']:>12.6f} {m['c']:>12.6f} "
              f"| {m['d']:>10.6f} {m['e']:>10.6f} | {np.mean(cond):>9.2f}")
    print()


def E5():
    print("=" * 92)
    print("E5  mechanism: subspace angle vs in-subspace basis rotation for the planted pair")
    print(f"{'gap':>8} {'sinTheta':>10} {'|O11|,|O22|':>16} {'in-pair rot':>12} "
          f"{'col pr p':>9} {'col pr p+1':>10}")
    for gap in (1e-3, 5e-4, 2.5e-4, 1e-4, 1e-5):
        A = fam_cluster(n=64, seed=12345, gap=gap)
        w32, V32 = sla.eigh(A, driver='evd')
        w64, V64 = sla.eigh(A.astype(np.float64))
        dj, Vj, _ = jacobi(A)
        p = int(np.argmin(np.diff(w64)))
        Z = Vj[:, [p, p + 1]].astype(np.float64)
        Zr = V64[:, [p, p + 1]]
        M = Z - Zr @ (Zr.T @ Z)
        sinth = float(np.linalg.svd(M, compute_uv=False)[0])
        O = Zr.T @ Z
        o11, o22 = abs(O[0, 0]), abs(O[1, 1])
        rot = float(np.degrees(np.arctan2(abs(O[1, 0]), abs(O[0, 0]))))
        pr0 = pr_sign(Vj[:, [p]], V32[:, [p]])[0]
        pr1 = pr_sign(Vj[:, [p + 1]], V32[:, [p + 1]])[0]
        print(f"{gap:>8.1e} {sinth:>10.2e} {o11:>7.4f},{o22:>7.4f} {rot:>11.2f}d "
              f"{pr0:>9.3f} {pr1:>10.3f}")
    print()


def E6():
    print("=" * 92)
    print("E6  cliff scan (n=64, seed 12345 and 7): element-wise pr vs gap")
    print(f"{'gap':>9} {'JAC~evd32':>10} {'JAC~evd64':>10} {'evd32~evr32':>12} {'n fail col':>10}")
    for gap in (1e-2, 5e-3, 2e-3, 1e-3, 7e-4, 5e-4, 3e-4, 2.5e-4, 2e-4, 1e-4, 5e-5, 1e-5):
        a = []; b = []; c = []; nf = []
        for seed in (12345, 7):
            A = fam_cluster(n=64, seed=seed, gap=gap)
            _, V_e32 = sla.eigh(A, driver='evd')
            _, V_r32 = sla.eigh(A, driver='evr')
            _, V_64 = sla.eigh(A.astype(np.float64))
            _, Vj, _ = jacobi(A)
            a.append(pr_sign(Vj, V_e32)[0])
            b.append(pr_sign(Vj, V_64)[0])
            c.append(pr_sign(V_e32, V_r32)[0])
            nf.append(sum(1 for j in range(64)
                          if pr_sign(Vj[:, [j]], V_e32[:, [j]])[0] < 1.0))
        print(f"{gap:>9.1e} {np.mean(a):>10.6f} {np.mean(b):>10.6f} {np.mean(c):>12.6f} "
              f"{int(np.mean(nf)):>10}")
    print()


if __name__ == '__main__':
    np.seterr(all='ignore')
    E4(); E5(); E6()
