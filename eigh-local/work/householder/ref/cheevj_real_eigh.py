"""复刻官方 cheevj_host.cpp 的实对称路径：Householder 三对角化 + 隐式 QL + 相位回溯。
用途：验证 float64 版是否 ≡ np.linalg.eigh，以及 float32 版的符号漂移量。
"""
import numpy as np


def _ql(d, e, Z, n, left, right):
    g = (d[left + 1] - d[left]) / (2.0 * e[left])
    r = np.hypot(g, 1.0)
    g = d[right] - d[left] + e[left] / (g + np.copysign(r, g))
    sine = 1.0; cosine = 1.0; shift = 0.0
    idx = right - 1
    while idx >= left:
        f = sine * e[idx]
        b = cosine * e[idx]
        if abs(f) >= abs(g):
            cosine = g / f
            r = np.hypot(cosine, 1.0)
            e[idx + 1] = f * r
            sine = 1.0 / r if r > 0 else 1.0
            cosine *= sine
        else:
            sine = f / g
            r = np.hypot(sine, 1.0)
            e[idx + 1] = g * r
            cosine = 1.0 / r if r > 0 else 1.0
            sine *= cosine
        g = d[idx + 1] - shift
        r = (d[idx] - g) * sine + 2.0 * cosine * b
        shift = sine * r
        d[idx + 1] = g + shift
        g = cosine * r - b
        first = Z[:, idx].copy(); second = Z[:, idx + 1].copy()
        Z[:, idx + 1] = sine * first + cosine * second
        Z[:, idx] = cosine * first - sine * second
        idx -= 1
    d[left] -= shift
    e[left] = g
    e[right] = 0.0


def cheevj_real_eigh(A, dtype=np.float64):
    n = A.shape[0]
    W = np.array(A, dtype=dtype).copy()
    e_sub = np.zeros(n, dtype=dtype)
    refbeta = np.zeros(n, dtype=dtype)
    # --- Householder 三对角化 ---
    for step in range(n - 2):
        begin = step + 1
        ref = W[begin:n, step].copy()
        nrm = float(np.sqrt(np.sum(ref * ref)))
        if nrm == 0.0:
            continue
        first = ref[0]
        phase = 1.0 if first >= 0 else -1.0
        alpha = -phase * nrm
        ref[0] -= alpha
        ref = ref / ref[0]
        beta = 2.0 / float(np.sum(ref * ref))
        refbeta[step] = beta
        e_sub[step] = alpha
        U = W[begin:n, begin:n]
        upd = beta * (U @ ref)
        proj = float(ref @ upd)
        upd = upd + (-0.5 * beta * proj) * ref
        W[begin:n, begin:n] = U - np.outer(upd, ref) - np.outer(ref, upd)
        W[begin, step] = alpha
        W[begin + 1:n, step] = ref[1:]
    if n > 1:
        e_sub[n - 2] = W[n - 1, n - 2]
    # --- 实三对角 + 相位累积 ---
    d = np.zeros(n, dtype=dtype); e = np.zeros(n, dtype=dtype); ph = np.ones(n, dtype=dtype)
    for i in range(n):
        d[i] = W[i, i]
        if i + 1 < n:
            val = e_sub[i]
            mag = abs(val)
            e[i] = mag
            ph[i + 1] = ph[i] * (val / mag) if mag > 0 else ph[i]
    # --- 隐式 QL（Z 同步累积）---
    Z = np.eye(n, dtype=dtype)
    eps = np.finfo(dtype).eps
    for left in range(n):
        for it in range(97):
            right = left
            while right + 1 < n:
                scale = abs(d[right]) + abs(d[right + 1])
                if abs(e[right]) <= eps * scale:
                    break
                right += 1
            if right == left:
                break
            if it == 96:
                raise RuntimeError("QL no converge")
            _ql(d, e, Z, n, left, right)
    perm = np.argsort(d, kind="stable")
    w = d[perm]
    # --- 相位 + Householder 回溯 ---
    V = np.zeros((n, n), dtype=dtype)
    for col in range(n):
        src = perm[col]
        out = ph * Z[:, src]
        for step in range(n - 3, -1, -1):
            beta = refbeta[step]
            if beta == 0.0:
                continue
            begin = step + 1
            proj = out[begin] + float(np.dot(W[begin + 1:n, step], out[begin + 1:n]))
            proj *= beta
            out[begin] -= proj
            out[begin + 1:n] -= W[begin + 1:n, step] * proj
        V[:, col] = out
    return w, V


if __name__ == "__main__":
    rng = np.random.default_rng(20261012)
    print("=== cheevj 复刻 vs np.linalg.eigh 符号一致性 ===")
    for n in (8, 15, 16, 24, 32, 64):
        for t in range(2):
            X = rng.standard_normal((n, n))
            A = (X + X.T) / 2
            A64 = A.astype(np.float64); A32 = A.astype(np.float32)
            wg, Qg = np.linalg.eigh(A32)          # 平台风格 golden（输入 f32，numpy 内部 f64）
            ref = Qg.astype(np.float64)
            for tag, Ad, dt in (("f64", A64, np.float64), ("f32", A32, np.float32)):
                w, V = cheevj_real_eigh(Ad, dt)
                Vf = V.astype(np.float64)
                dots = np.array([np.dot(ref[:, j], Vf[:, j]) for j in range(n)])
                neg = int((dots < 0).sum())
                mism = float((~np.isclose(Vf, ref, rtol=5e-3, atol=5e-3)).mean())
                dl = float(np.abs(w.astype(np.float64) - wg.astype(np.float64)).max())
                print(f" n={n:3d} t={t} {tag}: sign_neg={neg:3d}/{n}  mism@5e-3={mism:.4f}  dlam={dl:.2e}")
