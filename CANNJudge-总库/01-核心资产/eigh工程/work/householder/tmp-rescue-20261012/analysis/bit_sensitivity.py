#!/usr/bin/env python3
"""bit_sensitivity.py — 精度敏感性曲线（2026-10-12，零额度）

问题：two-float 只到 ≈48bit，而 golden 是 f64(53bit)。48bit 够不够？
方法（不依赖自研 QL）：把 f64 的 A **逐元素 round 到 bits 位有效数**（保持对称），
      再用 f64 LAPACK 分解 ⇒ 测"输入精度对符号的影响"（这是必要条件的下界估计）。
判读：
  - 若 48bit 的符号差已 ≈0 ⇒ 输入精度影响小 ⇒ 48bit 内部精度**可能够** ⇒ two-float 可行
  - 若 48bit 仍差 ~30% ⇒ 符号对精度极敏感 ⇒ 48bit 不够 ⇒ two-float 危险
对照：f32(24bit) 已知差 33%（driver_probe 实测）
用法：/home/wzh/go/cannjudge/pyvenv/bin/python bit_sensitivity.py
"""
import numpy as np


def mk_R(bits):
    drop = 52 - (bits - 1)
    if drop <= 0:
        return lambda x: float(x)
    mask = np.int64(-1) << np.int64(drop)
    def R(x):
        v = np.float64(x)
        if v == 0.0 or not np.isfinite(v):
            return float(v)
        return float((v.view(np.int64) & mask).view(np.float64))
    return R


def main():
    rng = np.random.default_rng(20261012)
    BITS = (53, 48, 44, 40, 36, 32, 24)
    agg = {b: [] for b in BITS}
    print("=== 输入精度 → 符号差（相对 f64 未降精度的 numpy.linalg.eigh）===")
    for n in (15, 16, 24):
        for t in range(3):
            Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
            lam = np.sort(np.linspace(-float(n), float(n), n) + rng.uniform(-0.05, 0.05, n))
            A = Q @ np.diag(lam) @ Q.T
            A = (A + A.T) / 2.0
            A64 = A.astype(np.float64)
            base = np.linalg.eigh(A64)[1]
            cells = []
            for b in BITS:
                R = mk_R(b)
                Ar = np.array([[R(A64[i, j]) for j in range(n)] for i in range(n)])
                Ar = (Ar + Ar.T) / 2.0                      # 保对称（round 引入的微差）
                V = np.linalg.eigh(Ar)[1]
                neg = sum(1 for j in range(n) if float(np.dot(base[:, j], V[:, j])) < 0)
                agg[b].append(neg / n)
                cells.append(f"{b}bit={neg:2d}/{n}")
            print(f"  n={n:2d} t={t}  " + " | ".join(cells))
    print()
    print("--- 平均反号率 ---")
    for b in BITS:
        print(f"  {b:2d}bit: {np.mean(agg[b]):6.1%}")
    print()
    print("判读：曲线若在 48bit 附近就掉到 ≈0 ⇒ 48bit 足够；若仍高 ⇒ 需 53bit 或换路线。")


if __name__ == "__main__":
    main()
