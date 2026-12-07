#!/usr/bin/env python3
"""W571y_N2UB_CLUSTER_ORTHO 用：**闸门的判别力**（形状家族）。

对每个谱形状，给出
  occ②                       —— 要不要修
  run 列表 / m1, m2          —— 闸门看到的簇结构
  gate = (m2 >= m1/2 && m1+m2 >= n/2)  —— 「平衡双簇」判据
要求：occ②>=1 的形状必须 gate=open；已知 PASS 的 one_last/big_small 最好 gate=closed。
"""
import json
import sys

import numpy as np

sys.path.insert(0, r"D:\cann2026\ref\research\w571y_hostsim")
sys.path.insert(0, r"D:\cann2026\ref\research\w571y_stress200")

import hs571y as H          # noqa: E402
import s2lib as S           # noqa: E402

EPS = 1.0e-3


def clus(W, eps=EPS):
    W = np.asarray(W, np.float64).ravel()
    n = W.size
    w = float(W[-1] - W[0])
    if w <= 0.0:
        return n, [n]
    thr = eps * w
    g = np.diff(W)
    runs, cur = [], 1
    for x in g:
        if x < thr:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    return w, runs


def gate_of(W):
    w, runs = clus(W)
    s = sorted(runs, reverse=True)
    m1 = s[0]
    m2 = s[1] if len(s) > 1 else 0
    n = len(W)
    return (m2 >= m1 // 2) and (m1 + m2 >= n // 2), w, runs, m1, m2


def main():
    exe = str(H.build(H.HERE / "var_orig", 1))
    print("md5", H.md5f(H.HERE / "var_orig" / "linalg_eigh.cpp"), flush=True)
    rows = []
    n = 200
    cases = [(2, "bal"), (2, "big_small"), (2, "one_last"), (3, "bal"), (4, "bal")]
    for kmax, shape in cases:
        for s in range(3):
            A = S.fam_clusters(n, 4400 + s, kmax=kmax, gap=1e-4, shape=shape)
            r = S.measure(exe, A, 0)
            g, w, runs, m1, m2 = gate_of(r["W"])
            rows.append(dict(kmax=kmax, shape=shape, s=s, occ2=r["oc"]["orth"], gate=bool(g),
                             width=w, runs=runs, m1=m1, m2=m2))
            print("kmax=%d %-9s s=%d occ2=%6.3f gate=%-5s m1=%3d m2=%3d runs=%s"
                  % (kmax, shape, s, r["oc"]["orth"], g, m1, m2, runs[:12]), flush=True)
    (S.LOG / "ortho_gate.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("saved")


if __name__ == "__main__":
    main()
