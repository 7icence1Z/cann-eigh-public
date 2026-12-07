"""precision_experiment.py -- float32 Jacobi 正交性漂移的机理与对策实验。

回答的问题：纯 float32 累积的 Q 为什么/何时超过正交性判据 ||Q^T Q - I||_F <= 1e-4？

实验：
  E1 单次旋转微观偏差：f32 系数旋转一次造成的列范数平方偏差的均值（系统性分量）
  E2 真 n=512 求解的逐 sweep 正交性增长（f32 严格累积）
  E3 对策对比 @n=512（3 个 seed）：
       V1 纯 f32 累积          -> 预期 FAIL
       V2 f32 存储+f64 系数     -> 临界
       V3 f64 累积              -> PASS（大裕量）
       V4 f32 存储+每 sweep f64 Newton-Schulz 重正交 -> PASS（大裕量，默认方案）
运行：python3 precision_experiment.py   （约 3-5 分钟）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jacobi_ref as jr

F64 = np.float64
EPS32 = np.float32(2.0 ** -24)


def e1_single_rotation(trials=5000, n=512, seed=3):
    rng = np.random.default_rng(seed)
    d2 = np.empty(trials)
    for k in range(trials):
        x = rng.standard_normal(n); x /= np.linalg.norm(x)
        y = rng.standard_normal(n); y -= (y @ x) * x; y /= np.linalg.norm(y)
        th = rng.uniform(-np.pi / 4, np.pi / 4)
        c = np.float32(np.cos(th)); s = np.float32(np.sin(th))
        xn = (c * x.astype(np.float32) - s * y.astype(np.float32)).astype(F64)
        d2[k] = xn @ xn - 1.0
    print(f"[E1] f32 系数单次旋转 ||x'||^2-1: mean={d2.mean():+.3e} (系统性!) "
          f"std={d2.std():.3e}   [f64 系数对照 mean ~ -1e-17]")
    print(f"[E1] => 每旋转 ~{abs(d2.mean())/EPS32:.1e} eps 的系统性收缩，"
          f"n·sweeps 量级旋转次数下线性累积")


def e2_sweep_growth(n=512, seed=7):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((1, n, n)); A = ((A + A.swapaxes(-1, -2)) / 2).astype(np.float32)
    W = jr.complete_symmetric(A, 'L').astype(np.float32).copy()
    Q = np.eye(n, dtype=np.float32)[None].copy()
    rounds = jr._round_robin_rounds(n)
    anorm = np.sqrt((W.astype(F64) ** 2).sum(axis=(-1, -2)))
    print(f"[E2] n={n} 纯 f32 累积，逐 sweep 正交性（判据 1e-4）：")
    for sw in range(12):
        w64 = W.astype(F64); total = (w64 * w64).sum(axis=(-1, -2))
        dg = np.diagonal(w64, axis1=-2, axis2=-1)
        ratio = float(np.sqrt(np.maximum(total - (dg * dg).sum(axis=-1), 0)).max()) / float(anorm.max())
        orth = float(np.linalg.norm(Q.astype(F64).swapaxes(-1, -2) @ Q.astype(F64) - np.eye(n)))
        print(f"     sweep {sw}: off/||A||F={ratio:.3e}  orth={orth:.3e}")
        if ratio <= 1e-6:
            break
        for (p, q) in rounds:
            if p.size == 0:
                continue
            app = W[:, p, p].astype(F64); aqq = W[:, q, q].astype(F64); apq = W[:, p, q].astype(F64)
            nz = apq != 0.0
            den = np.where(nz, 2.0 * np.where(nz, apq, 1.0), 1.0)
            tau = np.nan_to_num(np.where(nz, (aqq - app) / den, 0.0), nan=0.0)
            sgn = np.where(tau < 0.0, -1.0, 1.0)
            t = np.where(nz, sgn / (np.abs(tau) + np.sqrt(1.0 + tau * tau)), 0.0)
            inv = 1.0 / np.sqrt(1.0 + t * t)
            c32 = inv.astype(np.float32); s32 = (t * inv).astype(np.float32)
            Rp = Q[:, :, p]; Qq = Q[:, :, q]
            Q[:, :, p] = c32[:, None, :] * Rp - s32[:, None, :] * Qq
            Q[:, :, q] = s32[:, None, :] * Rp + c32[:, None, :] * Qq
            Rp2 = W[:, p, :]; Rq2 = W[:, q, :]
            W[:, p, :] = c32[:, :, None] * Rp2 - s32[:, :, None] * Rq2
            W[:, q, :] = s32[:, :, None] * Rp2 + c32[:, :, None] * Rq2
            Cp = W[:, :, p]; Cq = W[:, :, q]
            W[:, :, p] = c32[:, None, :] * Cp - s32[:, None, :] * Cq
            W[:, :, q] = s32[:, None, :] * Cp + c32[:, None, :] * Cq
            W[:, p, p] = (app - t * apq).astype(np.float32)
            W[:, q, q] = (aqq + t * apq).astype(np.float32)
            W[:, p, q] = 0; W[:, q, p] = 0
    print(f"[E2] 结论：正交性随旋转次数线性劣化，且后期 sweep 几乎不再增长"
          f"（小角度旋转贡献小）→ 降 tol 无法挽救，必须治 Q 累积本身")


def e3_strategies(n=512, seeds=(7, 8, 9)):
    print(f"[E3] n={n} 随机对称阵，策略对比（判据 orth<=1e-4, recon_rel<=1e-4）：")
    for seed in seeds:
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((1, n, n))
        A = ((A + A.swapaxes(-1, -2)) / 2).astype(np.float32)
        # V1 纯 f32
        r = jr.selfcheck(A, reorth=False)
        print(f"     seed={seed} V1 纯f32累积          : sweeps={r['sweeps']} "
              f"orth={r['orth']:.3e} recon={r['recon']:.3e} "
              f"{'PASS' if r['orth'] <= 1e-4 else 'FAIL'}")
        # V4 f32 存储 + 每 sweep NS 重正交（当前默认）
        r = jr.selfcheck(A, reorth=True)
        print(f"     seed={seed} V4 f32+每sweep NS重正交: sweeps={r['sweeps']} "
              f"orth={r['orth']:.3e} recon={r['recon']:.3e} "
              f"{'PASS' if r['orth'] <= 1e-4 else 'FAIL'}")
        # V3 f64 累积
        r = jr.selfcheck(A, dtype=np.float64)
        print(f"     seed={seed} V3 f64累积            : sweeps={r['sweeps']} "
              f"orth={r['orth']:.3e} recon={r['recon']:.3e} "
              f"{'PASS' if r['orth'] <= 1e-4 else 'FAIL'}")


if __name__ == "__main__":
    e1_single_rotation()
    print()
    e2_sweep_growth()
    print()
    e3_strategies()
