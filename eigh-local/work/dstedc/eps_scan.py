#!/usr/bin/env python3
"""eps_scan.py — EPS（DLAMCH_E）敏感性扫描：检验"符号翻转是否由 eps/阈值边界效应导致"。

★ 为什么需要它（2026-10-13 血泪教训，务必别重蹈）：
  最初用 `dstedc_lapack._run(..., bits=…)` 扫【尾数】精度（mk_R(bits) 掩码尾数），
  得到"bits 45→24 反号恒 0"，并据此宣布"浮点假说被证伪"——**这是实验设计缺陷**：
  `mk_R(bits)` **只截尾数、不改 `EPS`**（chain_fix.py:114、dstedc_lapack.py:24-27 硬编码 f64 eps），
  而符号翻转的杠杆恰恰是 **eps 阈值**（dlaed2 deflation / dlaed4 收敛判定）⇒ 尾数扫描检不出翻转。
  **正解 = 直接 monkey-patch `DLAMCH_E`。**

实测结论（n=50，本脚本产出）：
  EPS=f64(2.2e-16) → 0/250；EPS=f32(1.19e-07) → 0/250；
  **EPS=1e-05 → 5/250（失配 2.00%，与平台 tc4 的 1.99% 吻合）**；EPS=1e-03 → 57/250（22.8%）
  ⇒ 平台残余 ~2% **可由 eps 边界效应解释**；真机 f32 = 误差大 + eps 大 ⇒ 翻转 plausible。

原理：`dstedc_lapack.py:146/303/790/1119` 均为**函数内** `EPS = DLAMCH_E` ⇒ 改模块属性即生效。

用法：
  cd /home/wzh/go/cannjudge/eigh/work/dstedc
  /home/wzh/go/cannjudge/pyvenv/bin/python eps_scan.py
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent / "householder"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np          # noqa: E402
import dstedc_lapack as D   # noqa: E402


def main():
    base = np.float64(D.DLAMCH_E)
    variants = [
        ("f64 eps (基线 2.2e-16)", base),
        ("f32 eps (真机量级 1.19e-07)", np.float64(np.finfo(np.float32).eps)),
        ("1e-05", np.float64(1e-5)),
        ("1e-03", np.float64(1e-3)),
    ]
    print("EPS 值 | n | 反号列 | 匹配% | λ最大差")
    try:
        for name, ev in variants:
            D.DLAMCH_E = np.float64(ev)      # 函数内 EPS = DLAMCH_E 会读到新值
            for n in (32, 50):
                try:
                    rows = D._run([1, 2, 3, 4, 5], [n], 53)
                    for (nn, neg, tot, mw) in rows:
                        print(f"{name:26s} | {nn:3d} | {neg:3d}/{tot:3d} | "
                              f"{(1 - neg / tot) * 100:6.2f}% | {mw:.3e}")
                except Exception as exc:                      # noqa: BLE001
                    print(f"{name:26s} | {n:3d} | EXC: {type(exc).__name__}: {str(exc)[:60]}")
    finally:
        D.DLAMCH_E = base        # 还原，勿污染后续会话
    return 0


if __name__ == "__main__":
    sys.exit(main())
