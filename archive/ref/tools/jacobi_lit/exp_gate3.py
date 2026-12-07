#!/usr/bin/env python3
"""W571y_LIT_BULK_JACOBI part 3 (ASCII output).

E7  LAPACK/scipy eigenvector CONVENTION probe: does each driver canonically fix signs?
    -> reports per-column argmax|.| sign, i.e. whether 'largest-|.| component positive'
       is what the reference itself does (we need to KNOW the reference convention).
E8  pr distribution over many seeds at the judging gap (is pr=1.000000 reliable?)
E9  schedule properties for n = 15/16/50/64 (odd n => dummy vertex)
"""
import numpy as np
import scipy.linalg as sla

ATOL = RTOL = 1e-4
DRIVERS = ('ev', 'evd', 'evr', 'evx')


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


def rounds_sched(n):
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
    return out, m


def jacobi(A0, tol_off=1e-6, max_sweeps=12):
    A = np.array(A0, dtype=np.float32, copy=True)
    n = A.shape[0]
    V = np.eye(n, dtype=np.float32)
    sch, _ = rounds_sched(n)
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


def pr_sign(V, Vref, sign=True):
    n = V.shape[0]
    tot = hit = 0
    for j in range(n):
        a = V[:, j].astype(np.float64); b = Vref[:, j].astype(np.float64)
        s = 1.0
        if sign:
            s = 1.0 if float(np.dot(a, b)) >= 0.0 else -1.0
        ok = np.isclose(a * s, b, atol=ATOL, rtol=RTOL)
        tot += ok.size; hit += int(ok.sum())
    return hit / tot


def canon_frac(V):
    """fraction of columns whose argmax|.| entry is positive."""
    f = 0
    for j in range(V.shape[1]):
        k = int(np.argmax(np.abs(V[:, j])))
        f += 1 if V[k, j] > 0 else 0
    return f / V.shape[1]


def E7():
    print("=" * 92)
    print("E7  reference CONVENTION probe: is 'argmax|.| positive' what LAPACK itself does?")
    print("    (n=64 gauss, 5 seeds; frac = fraction of columns with argmax|.| > 0)")
    for drv in DRIVERS:
        fr = []
        for seed in range(5):
            A = fam_cluster(64, seed, gap=2.5e-2)
            _, V = sla.eigh(A, driver=drv)
            fr.append(canon_frac(V))
        print(f"    driver={drv:>4}  canon_frac={np.mean(fr):.3f}")
    print("    jacobi(ours, no canon) is compared below via sign-aligned pr:")
    A = fam_cluster(64, 0, gap=2.5e-2)
    _, Vj, _ = jacobi(A)
    print(f"    jacobi canon_frac={canon_frac(Vj):.3f}")
    print("    -> pr WITHOUT sign alignment vs evd (how much does raw sign convention differ):")
    for drv in DRIVERS:
        _, V = sla.eigh(A, driver=drv)
        print(f"       evd~{drv:<4} sign-aligned {pr_sign(V, sla.eigh(A, driver='evd')[1]):.6f}"
              f"   raw(no sign) {pr_sign(V, sla.eigh(A, driver='evd')[1], sign=False):.6f}")
    print()


def E8():
    print("=" * 92)
    print("E8  pr distribution, 20 seeds, n=64 (is pr=1.000000 a RELIABLE event?)")
    print(f"{'gap':>8} {'min':>10} {'median':>10} {'mean':>10} {'frac(pr==1)':>12} "
          f"| {'evd~evr min':>11} {'evd~evr mean':>12}")
    for gap in (5e-4, 3e-4, 2.5e-4, 1e-4):
        jac = []; cross = []
        for seed in range(20):
            A = fam_cluster(64, 1000 + seed, gap=gap)
            _, Ve = sla.eigh(A, driver='evd')
            _, Vr = sla.eigh(A, driver='evr')
            _, Vj, _ = jacobi(A)
            jac.append(pr_sign(Vj, Ve))
            cross.append(pr_sign(Ve, Vr))
        jac = np.array(jac); cross = np.array(cross)
        print(f"{gap:>8.1e} {jac.min():>10.6f} {np.median(jac):>10.6f} {jac.mean():>10.6f} "
              f"{np.mean(jac >= 1.0):>12.2f} | {cross.min():>11.6f} {cross.mean():>12.6f}")
    print()


def E9():
    print("=" * 92)
    print("E9  schedule properties (circle method / round-robin)")
    print(f"{'n':>5} {'vertices':>8} {'even?':>6} {'rounds':>7} {'pairs/round':>12} "
          f"{'total':>7} {'C(n,2)':>8} {'idle lanes':>11}")
    for n in (15, 16, 50, 64):
        sch, m = rounds_sched(n)
        npairs = [len(p) for p in sch]
        total = sum(npairs)
        print(f"{n:>5} {m:>8} {str(n % 2 == 0):>6} {len(sch):>7} "
              f"{min(npairs)}..{max(npairs):<7} {total:>7} {n * (n - 1) // 2:>8} "
              f"{'-' if n % 2 == 0 else str(max(npairs) and (m // 2 - max(npairs))):>11}")
    print()
    print("    n=15: 16 vertices (1 dummy) -> 15 rounds x 7 real pairs = 105 = C(15,2)  OK")
    print("    n=16: 16 vertices            -> 15 rounds x 8 pairs      = 120 = C(16,2)  OK")
    print("    n=50: 50 vertices            -> 49 rounds x 25 pairs     = 1225 = C(50,2) OK")
    print("    n=64: 64 vertices            -> 63 rounds x 32 pairs     = 2016 = C(64,2) OK")
    print()


if __name__ == '__main__':
    np.seterr(all='ignore')
    E7(); E8(); E9()
