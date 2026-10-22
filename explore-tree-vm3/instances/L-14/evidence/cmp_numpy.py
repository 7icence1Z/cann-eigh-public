#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L-14 numpy 对拍：kernel solution（f32, 行主序 n*k）vs numpy.linalg.lstsq（fp64）。
residuals 不参与（m==n ⇒ 契约要求空张量）。"""
import numpy as np

n, k, m = 64, 4, 64
got = np.fromfile('/tmp/vm3-L-14/kernel_sol.f32', dtype=np.float32)
want = np.load('/tmp/vm3-L-14/np_sol.npy')
print(f"[shapes] kernel={got.shape} numpy={want.shape}")
got = got.reshape(n, k)

err = np.abs(got.astype(np.float64) - want)
lim = 1e-4 + 1e-4 * np.abs(want)
bad = int((err > lim).sum())
rel = float((err / np.maximum(np.abs(want), 1e-30)).max())
print(f"[cmp] max_abs_err={err.max():.3e} worst_rel={rel:.3e} "
      f"max_err/lim={(err/lim).max():.3f} bad={bad}/{want.size}")
print(f"[cmp] atol=1e-4 rtol=1e-4 => {'PASS' if bad == 0 else 'FAIL'}")
# residuals 契约（题面）：m==n 时为空张量，因此 numpy 侧 residuals.size == 0
_, res, rank, _ = np.linalg.lstsq(
    np.fromfile('/tmp/vm3-L-14/case.A.f32', dtype=np.float32).astype(np.float64).reshape(m, n),
    np.fromfile('/tmp/vm3-L-14/case.B.f32', dtype=np.float32).astype(np.float64).reshape(m, k),
    rcond=None)
print(f"[numpy] rank={rank} residuals.size={res.size} shape={res.shape} empty={res.size == 0}")
print(f"[verdict] numpy_xcheck={'PASS' if bad == 0 else 'FAIL'} residuals_empty={res.size == 0}")
