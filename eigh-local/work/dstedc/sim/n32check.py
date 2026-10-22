#!/usr/bin/env python3
"""n=32 精核对拍：kernel kw vs numpy golden，打最小距离匹配。"""
import numpy as np

lines = [l.split() for l in open('/tmp/d0.txt') if l.strip()]
i = 0
while i < len(lines):
    try:
        n = int(lines[i][0])
    except ValueError:
        i += 1
        continue
    if n == 32:
        d = [float(x) for x in lines[i + 1]]
        e0 = [float(x) for x in lines[i + 2]]
        kw = [float(x) for x in lines[i + 3]]
        kq = [float(x) for x in lines[i + 4]]
        lam, Q = np.linalg.eigh(np.diag(d) + np.diag(e0, 1) + np.diag(e0, -1))
        print("kernel kw      lap:")
        for x, y in zip(kw, lam):
            m = ("%.4f" % min(abs(lam - x))) if x == x else "nan"
            print("  %10.4f     %10.4f   nearest_delta=%s" % (x, 0.0, m))
        # 找 nearest for each
        for idx, x in enumerate(kw[:8]):
            j = int(np.argmin(np.abs(lam - x)))
            print("kw[%d]=%.6f nearest=lam[%d]=%.6f delta=%.4f" % (idx, x, j, lam[j], abs(x - lam[j])))
        break
    i += 1
