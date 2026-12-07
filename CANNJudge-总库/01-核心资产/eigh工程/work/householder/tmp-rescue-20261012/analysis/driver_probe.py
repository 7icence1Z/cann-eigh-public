#!/usr/bin/env python3
"""driver_probe.py — 澄清「符号对 driver 的敏感性」（2026-10-12，零额度）

背景矛盾：
  - expA（上一棒）：scipy **默认** driver vs driver='evd' ⇒ 反号 46% ⇒ 结论"符号由 driver 决定"。
  - v8_symbol_stat（本棒）：sla.eigh(A64, driver='ev') 与 np.linalg.eigh(A64) ⇒ 反号 **0** ⇒ 结论"f64 下 ev≡evd"。

假设：scipy.linalg.eigh 的**默认 driver 是 'evr'**（不是 ev/evd）⇒ expA 实际测的是 **evr vs evd**。

本脚本对**同一个 A**（平台风格谱）并列比较：numpy(evd) / ev / evd / evr / f32-ev。
用法：/home/wzh/go/cannjudge/pyvenv/bin/python driver_probe.py
"""
import numpy as np
import scipy.linalg as sla


def main():
    print("scipy 默认 driver =", end=' ')
    try:
        import inspect
        sig = inspect.signature(sla.eigh)
        print(sig.parameters['driver'].default)
    except Exception:
        print('?')
    rng = np.random.default_rng(20261012)
    print()
    print("=== f64 同一 A 下各 driver 与 numpy.linalg.eigh(evd) 的列符号差（平台风格谱）===")
    agg = {}
    for n in (15, 16, 24):
        for t in range(4):
            Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
            lam = np.sort(np.linspace(-float(n), float(n), n) + rng.uniform(-0.05, 0.05, n))
            A = Q @ np.diag(lam) @ Q.T
            A = (A + A.T) / 2.0
            A64 = A.astype(np.float64)
            A32 = A.astype(np.float32)
            base = np.linalg.eigh(A64)[1]                     # numpy = dsyevd
            cands = {
                'ev':      sla.eigh(A64, driver='ev')[1],
                'evd':     sla.eigh(A64, driver='evd')[1],
                'evr':     sla.eigh(A64, driver='evr')[1],
                'f32-ev':  sla.eigh(A32, driver='ev')[1].astype(np.float64),
                'f32-evd': sla.eigh(A32, driver='evd')[1].astype(np.float64),
            }
            out = []
            for k, v in cands.items():
                neg = sum(1 for j in range(n) if float(np.dot(base[:, j], v[:, j])) < 0)
                out.append(f"{k}={neg:2d}/{n}")
                agg.setdefault(k, []).append(neg / n)
            print(f"  n={n:2d} t={t}  " + " | ".join(out))
    print()
    print("--- 平均反号率（相对 numpy evd）---")
    for k, v in agg.items():
        print(f"  {k:8s}: {np.mean(v):6.1%}")
    print()
    print("判读：若 ev / evd ≈ 0 而 evr 显著 >0 ⇒ 矛盾源于 scipy 默认driver=evr；")
    print("      ⇒ 'golden=numpy(evd)' 时，实现 ev(QL) 的**约定**即可对齐符号（f64 下）。")


if __name__ == "__main__":
    main()
