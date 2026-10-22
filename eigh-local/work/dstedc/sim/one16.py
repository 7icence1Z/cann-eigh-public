#!/usr/bin/env python3
"""n=16 单块对比（dlaed0 单叶子 = dsteqr 直算 + 排序补偿）。"""
import numpy as np

lines = [l.split() for l in open('/tmp/d0.txt') if l.strip()]
i = 0
while i < len(lines):
    try:
        n = int(lines[i][0])
    except ValueError:
        i += 1
        continue
    if n == 16:
        d = [float(x) for x in lines[i + 1]]
        e0 = [float(x) for x in lines[i + 2]]
        kw = [float(x) for x in lines[i + 3]]
        lam, Q = np.linalg.eigh(np.diag(d) + np.diag(e0, 1) + np.diag(e0, -1))
        print("n=16 kw[:6] :", ["%.4f" % x for x in kw[:6]])
        print("     lam[:6]:", ["%.4f" % x for x in lam[:6]])
        break
    i += 1
