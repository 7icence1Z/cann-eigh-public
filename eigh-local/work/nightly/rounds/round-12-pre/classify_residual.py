#!/usr/bin/env python3
"""分类残余失配：是「列范数/正交污染」(本修复目标) 还是「整列反号」(第13轮已知类)？"""
import sys
import numpy as np
RTOL = ATOL = 5e-3
for path in sys.argv[1:]:
    with open(path) as fh:
        h = fh.readline().split(); n, batch, uplo, seed = map(int, h[:4])
        vals = [float(x) for x in fh]
    it = iter(vals)
    nflip = npoll = 0
    for b in range(batch):
        A = np.array([next(it) for _ in range(n*n)]).reshape(n, n)
        w = np.array([next(it) for _ in range(n)]); V = np.array([next(it) for _ in range(n*n)]).reshape(n, n)
        lam, Q = np.linalg.eigh(A, UPLO=("L" if uplo == 0 else "U"))
        tol = ATOL + RTOL*np.abs(Q)
        bad = [j for j in range(n) if (np.abs(V[:, j]-Q[:, j])/tol[:, j] > 1.0).any()]
        if not bad: continue
        for j in bad:
            cn = np.linalg.norm(V[:, j]); orth = max(abs(np.dot(V[:, k], V[:, j])) for k in range(n) if k != j)
            normdev = abs(cn-1.0)
            if normdev < 5e-7 and orth < 1e-5:
                nflip += 1     # 正交归一良好 => 只能是符号/子空间旋转类
            else:
                npoll += 1     # 范数或正交性坏 => 污染类
    print(f"{path.rsplit('/',1)[-1]:18s} bad_cols: 反号/正交类={nflip}  污染类(norm/orth坏)={npoll}")
