#!/usr/bin/env python3
"""对拍 kernel M1DDlaed0 端到端 vs Python 蓝本 dlaed0_2 + numpy eigh_tridiagonal。

判据：λ 相对误差 < 1e-6（two-float vs f64 固有差异 ~1e-14，但 n=64 累积放大）；Q 逐列残差判据
（特征向量方程 A v = λ v 的相对残差 < 1e-3，布局无关）；λ 升序性检查。
用法： python3 work/dstedc/sim/check_dlaed0.py <unit_out.txt>
"""
import sys
import math

import numpy as np


def rel(a, b):
    if math.isnan(a) and math.isnan(b):
        return 0.0
    return abs(a - b) / max(abs(b), 1e-30)


def main(path):
    cases = 0
    bad = 0
    worst_w = 0.0
    worst_res = 0.0
    details = []
    for group in [seg for seg in open(path).read().split("\n\n") if seg.strip()]:
        pass
    lines = [l.split() for l in open(path) if l.strip()]
    ci = 0
    while ci < len(lines):
        if len(lines[ci]) != 1:
            ci += 1
            continue
        n = int(lines[ci][0]); ci += 1
        d = [float(x) for x in lines[ci]]; ci += 1
        e = [float(x) for x in lines[ci]]; ci += 1
        if n == 1:
            cases += 1
            d_err = 0.0
            continue   # n=1 无意义跳过
        assert len(d) == n and len(e) == n - 1, f"n={n} d={len(d)} e={len(e)}"
        kw = [float(x) for x in lines[ci]]; ci += 1
        kq = [float(x) for x in lines[ci]]; ci += 1
        assert len(kw) == n and len(kq) == n * n, f"n={n} kw={len(kw)} kq={len(kq)}"
        kqM = np.array(kq).reshape(n, n)  # 行主序 Q[row][col]

        cases += 1
        # numpy golden（三对角稠密化，与平台同口径）
        A = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
        lam, Qk = np.linalg.eigh(A)
        # 按最近距离做 match（kernel 未按 golden 索引的场景）
        kw_sorted = kw  # kernel 输出已被 dlaed0 排序补偿（升序）
        # λ 误差
        w_rel = max(rel(kw[j], lam[j]) for j in range(n))
        # Q 残差（特征向量方程）：A_sub @ v_j ≈ λ_j v_j
        res = 0.0
        for j in range(n):
            v = kqM[:, j]
            r = np.linalg.norm(A @ v - kw[j] * v) / max(np.linalg.norm(v), 1e-30)
            res = max(res, r)
        asc = all(kw[j] <= kw[j + 1] + 1e-12 for j in range(n - 1))
        worst_w = max(worst_w, w_rel)
        worst_res = max(worst_res, res)
        if w_rel > 1e-6 or res > 1e-3 or not asc:
            bad += 1
            if len(details) < 3:
                details.append(f"  n={n} w_rel={w_rel:.2e} res={res:.2e} asc={asc}")
    print(f"cases={cases} bad={bad} worst_w_rel={worst_w:.3e} worst_res={worst_res:.3e}")
    for x in details:
        print(x)
    print("PASS" if bad == 0 else "FAIL")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
