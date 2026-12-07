#!/usr/bin/env python3
"""W571y_N2UB_CLUSTER_ORTHO 用：**修完之后 occ② 是多少**（离线等价验证）。

做法：拿 kernel 真实输出的 V（md5 58dcfc… 的二进制），在 float32 里对每个簇做
      「逐对 CGS + 立刻重归一」，再交回同一条判据 judge()。
      —— 与提案在 kernel 里的算术完全同序（Mul→点积→Axpy→重归一），
         唯一差别是 ReduceSum 的求和次序（树上 vs 顺序），量级 ~eps*sqrt(n)。

输出：n=200（10 个种子，对上"6/10"）、n=128（6 个种子）、n=72..200 的整条趋势，
      以及 iid 随机谱（对照组：证明不会把好数据弄坏）。
"""
import json
import sys

import numpy as np

sys.path.insert(0, r"D:\cann2026\ref\research\w571y_hostsim")
sys.path.insert(0, r"D:\cann2026\ref\research\w571y_stress200")

import hs571y as H          # noqa: E402
import s2lib as S           # noqa: E402

EPS = 1.0e-3


def clusters(W, n, eps=EPS):
    """闸门本体：返回簇区间 + gate 判定（m2 >= m1/2 且 m1+m2 >= n/2）。"""
    w = np.asarray(W, np.float64).ravel()
    w = np.sort(w)
    width = float(w[-1] - w[0])
    thr = eps * (width if width > 0 else 1.0)
    bnd = [0]
    for i in range(n - 1):
        if (w[i + 1] - w[i]) >= thr:
            bnd.append(i + 1)
    bnd.append(n)
    segs = [(bnd[i], bnd[i + 1]) for i in range(len(bnd) - 1)]
    sz = sorted([b - a for a, b in segs], reverse=True)
    m1 = sz[0]
    m2 = sz[1] if len(sz) > 1 else 0
    g = (m2 >= m1 // 2) and (m1 + m2 >= n // 2)
    return segs, g, m1, m2, width


def fix_fp32(V, segs):
    """逐簇 CGS + 逐列重归一，全部 float32（与提案同序）。"""
    V = np.asarray(V)
    if V.ndim == 3:
        V = V[0]
    X = np.ascontiguousarray(V.T.astype(np.float32))     # 行 = 特征向量
    for lo, hi in segs:
        if hi - lo < 2:
            continue
        for j in range(lo, hi):
            for k in range(lo, j):
                h = np.float32(np.dot(X[k], X[j]))
                X[j] = X[j] - h * X[k]
            s = np.float32(np.dot(X[j], X[j]))
            nrm = np.float32(np.sqrt(s))
            if nrm > 0:
                X[j] = X[j] * np.float32(1.0 / nrm)
    return X.T.astype(np.float64)

def one(exe, A, uplo=0):
    r = S.measure(exe, A, uplo)
    n = np.asarray(A).shape[-1]
    segs, g, m1, m2, width = clusters(r["W"], n)
    V2 = fix_fp32(r["V"], segs) if g else r["V"].astype(np.float64)
    j2 = H.judge(A, uplo, r["W"], V2)
    return dict(n=n, occ_before=r["oc"]["orth"], occ_after=j2["orth"] / S.TOL,
                lam_before=r["oc"]["lam"], lam_after=j2["lam"] / S.TOL,
                rec_before=r["oc"]["recon"], rec_after=j2["recon"] / S.TOL,
                gate=bool(g), m1=m1, m2=m2, nseg=len(segs))


def main():
    exe = str(H.build(H.HERE / "var_orig", 1))
    print("md5", H.md5f(H.HERE / "var_orig" / "linalg_eigh.cpp"), flush=True)
    rows = []

    print("\n== n=200 bal kmax=2 gap=1e-4, 10 seeds ==", flush=True)
    for s in range(10):
        A = S.fam_clusters(200, 770000 + s, kmax=2, gap=1e-4, shape="bal")
        d = one(exe, A)
        rows.append(dict(case="n200", s=s, **d))
        print("  s=%d gate=%d m=%d/%d occ %6.3f -> %6.3f | lam %.2e->%.2e rec %.3f->%.3f"
              % (s, d["gate"], d["m1"], d["m2"], d["occ_before"], d["occ_after"],
                 d["lam_after"], d["lam_before"], d["rec_before"], d["rec_after"]), flush=True)

    print("\n== n=128 bal kmax=2 gap=1e-4, 6 seeds ==", flush=True)
    for s in range(6):
        A = S.fam_clusters(128, 880000 + s, kmax=2, gap=1e-4, shape="bal")
        d = one(exe, A)
        rows.append(dict(case="n128", s=s, **d))
        print("  s=%d gate=%d occ %6.3f -> %6.3f | rec %.3f->%.3f"
              % (s, d["gate"], d["occ_before"], d["occ_after"], d["rec_before"], d["rec_after"]), flush=True)

    print("\n== n = 72..200 趋势（gap=1e-4, 每尺寸 2 个种子）==", flush=True)
    for n in range(72, 201, 8):
        ob, oa, gs = [], [], []
        for s in range(2):
            A = S.fam_clusters(n, 990000 + s, kmax=2, gap=1e-4, shape="bal")
            d = one(exe, A)
            rows.append(dict(case="trend", s=s, **d))
            ob.append(d["occ_before"])
            oa.append(d["occ_after"])
            gs.append(int(d["gate"]))
        print("  n=%3d gate=%s occ %s -> %s" % (n, gs,
              " ".join("%.3f" % x for x in ob), " ".join("%.3f" % x for x in oa)), flush=True)

    print("\n== 对照：iid 随机谱（n=200/128）==", flush=True)
    for n in (128, 200):
        for s in range(3):
            rng = np.random.default_rng(555000 + s)
            B = rng.uniform(-1, 1, (n, n)).astype(np.float32)
            B = ((B + B.T) * np.float32(0.5)).astype(np.float32)
            d = one(exe, B)
            rows.append(dict(case="iid_n%d" % n, s=s, **d))
            print("  n=%3d s=%d gate=%d occ %6.3f -> %6.3f | rec %.3f->%.3f"
                  % (n, s, d["gate"], d["occ_before"], d["occ_after"],
                     d["rec_before"], d["rec_after"]), flush=True)

    (S.LOG / "ortho_after.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("saved")


if __name__ == "__main__":
    main()
