import numpy as np
rng = np.random.default_rng(5)

def corner_shift(d, e):
    a, b, c = d[-2], e[-1], d[-1]
    m = (a + c) / 2.0; s = np.hypot((a - c) / 2.0, b)
    mu_near = m + np.sign(c - a) * s          # eigenvalue of trailing 2x2 nearer to t_nn
    return m - s, m + s, mu_near

def batchED_shift(d, e, eps=1e-10):
    """exactly utils_ed.py:92-96: returns (a00-temp, a11-temp)"""
    a, b, c = d[-2], e[-1], d[-1]
    sig = (a - c) / 2.0
    temp = np.sign(sig) * b * b / (abs(sig) + np.sqrt(sig * sig + b * b) + eps)
    return a - temp, c - temp

def qr_step(T, mu):
    Q, R = np.linalg.qr(T - mu * np.eye(T.shape[0]))
    return R @ Q + mu * np.eye(T.shape[0])

def run(T0, variant, tol=1e-12, maxsteps=50000):
    T = T0.copy(); n = T.shape[0]; lo, hi = 0, n - 1
    steps = 0; work = 0
    while hi > lo:
        moved = True
        while moved and hi > lo:
            moved = False
            d = np.diag(T); e = np.diag(T, 1)
            if abs(e[hi - 1]) <= tol * (abs(d[hi - 1]) + abs(d[hi])): hi -= 1; moved = True
            elif abs(e[lo]) <= tol * (abs(d[lo]) + abs(d[lo + 1])): lo += 1; moved = True
        if hi <= lo: break
        sub = T[lo:hi + 1, lo:hi + 1]; m = sub.shape[0]
        if variant == "single":
            _, _, mu = corner_shift(np.diag(sub), np.diag(sub, 1))
            T[lo:hi + 1, lo:hi + 1] = qr_step(sub, mu); steps += 1; work += m
        elif variant == "double_nearfirst":
            lo_e, hi_e, mu = corner_shift(np.diag(sub), np.diag(sub, 1))
            far = lo_e if abs(mu - hi_e) < abs(mu - lo_e) else hi_e
            sub = qr_step(sub, mu); steps += 1; work += m          # correct Wilkinson shift first
            T[lo:hi + 1, lo:hi + 1] = qr_step(sub, far); steps += 1; work += m
        elif variant == "batchED":
            mu1, mu2 = batchED_shift(np.diag(sub), np.diag(sub, 1))
            sub = qr_step(sub, mu2); steps += 1; work += m          # their code applies coef2 first
            T[lo:hi + 1, lo:hi + 1] = qr_step(sub, mu1); steps += 1; work += m
        if steps > maxsteps: break
    return steps, work, np.sort(np.diag(T))

print("steps = # of shifted QR steps;  work = sum of active block size per step (proxy for flops)")
for n in (16, 32, 64):
    for trial in range(3):
        d = rng.uniform(-2, 2, n); e = rng.uniform(0.3, 1.0, n - 1)
        T0 = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
        ref = np.sort(np.linalg.eigvalsh(T0))
        line = f"n={n:3d} trial{trial}:"
        for v in ("single", "double_nearfirst", "batchED"):
            s, w, ev = run(T0, v)
            line += f"  {v}: steps={s:5d} work={w:6d} err={np.abs(ev-ref).max():.1e} |"
        print(line)
