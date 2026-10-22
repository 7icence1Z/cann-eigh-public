#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L-14：生成 m=n=64,k=4 的 f32 用例 + numpy 真值，并给出题面契约证据。"""
import numpy as np

m = n = 64
k = 4
rng = np.random.default_rng(20261018)
A = rng.standard_normal((m, n)).astype(np.float32)
B = rng.standard_normal((m, k)).astype(np.float32)
A = A + np.eye(m, n, dtype=np.float32) * np.float32(8.0)   # 良态：对角占优
A.tofile('/tmp/vm3-L-14/case.A.f32')
B.tofile('/tmp/vm3-L-14/case.B.f32')

Af = A.astype(np.float64)
Bf = B.astype(np.float64)
x, res, rank, sv = np.linalg.lstsq(Af, Bf, rcond=None)
np.save('/tmp/vm3-L-14/np_sol.npy', x)
print(f"[case] m={m} n={n} k={k} rank={rank} cond={float(np.linalg.cond(Af)):.4f}")
print(f"[case] A bytes={A.nbytes} B bytes={B.nbytes} (raw f32 行主序)")
print(f"[numpy] solution.shape={x.shape}")
print(f"[numpy] residuals.size={res.size} -> residuals 是空张量: {res.size == 0}")
print(f"[numpy] residuals.shape={res.shape}  dtype={res.dtype}")
# 交叉校验：numpy residual 与手算尾部平方和（m==n 时尾部为空 → 0）
if m > n:
    print("[numpy] tail sum:", np.sum((Af @ x - Bf)[n:, :] ** 2, axis=0))
else:
    print("[numpy] m==n ⇒ 尾部行数 = 0 ⇒ 残差平方和应为 0（且题面契约是空张量）")
