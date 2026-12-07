#!/usr/bin/env python3
"""expA — 符号的决定因素：精度 vs driver（2026-10-12 抢救会话，决定性实验）

## 背景
夜间收敛到"two-float（提高精度）"作为唯一剩余方向，依据是：
  "float32 vs float64 → 符号差 25%~58%"（夜间结论）
本实验用**不依赖任何自研 QL**的方法复核该前提。

## 结果（2026-10-12，平台风格谱 lam=linspace(±n,n)+U(-0.05,0.05)，对称化后 f32/f64）
  跨精度（同 driver）：f32 vs f64 反号 = 0~5/n   ← 小
  同精度（跨 driver）：f32 ev vs evd = 2~17/n / f64 ev vs evd = 0~15/n   ← 大（可达 50%+）

## 结论
★ **符号主要由 driver（ev: QL/QR vs evd: divide&conquer）决定，精度只是次要扰动。**
  ⇒ "two-float 提高精度即可对齐 golden"的夜间前提 **被本实验否定**。
  ⇒ 正解方向：在 Ascend 上复刻 **golden 所用 driver 的符号规范**（golden = numpy.linalg.eigh = **dsyevd/dstedc**）；
     而 M1 走的是 Householder+隐式 QL（= **ev 风格**）⇒ 与 golden 的 driver 不同 ⇒ 符号必然不匹配（与实测 pr 反降一致）。

## 待复核（下一棒）
夜间称"float64: numpy.eigh ≡ scipy(ev) ≡ scipy(evd) → 符号差 0"，与本实验的 f64 ev/evd 差 0~15/16 **矛盾**。
须用与平台 tc0 一致的构造复核；若本实验成立，则"复刻 evd 符号规范"就是正解路径。

用法：/home/wzh/go/cannjudge/pyvenv/bin/python expA-driver-vs-precision.py
"""
import numpy as np
import scipy
import scipy.linalg as sla


def neg(a, b, n):
    return sum(1 for j in range(n) if float(np.dot(a[:, j], b[:, j])) < 0)


def main():
    print(f"scipy {scipy.__version__}  numpy {np.__version__}")
    print("符号的决定因素：精度 vs driver（不依赖自研 QL）")
    print("=" * 92)
    print(f"{'case':>10} | {'f32 vs f64':>11} | {'f32 ev/evd':>11} | {'f64 ev/evd':>11} | 说明")
    print("-" * 92)
    rng = np.random.default_rng(20261012)
    agg = []
    for n in (8, 15, 16, 24, 50):
        for t in range(4):
            Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
            lam = np.sort(np.linspace(-float(n), float(n), n)
                          + rng.uniform(-0.05, 0.05, n))
            A = Q @ np.diag(lam) @ Q.T
            A = (A + A.T) / 2.0
            A32 = A.astype(np.float32)
            A64 = A.astype(np.float64)
            _, V32 = sla.eigh(A32)                       # ssyev  (f32 LAPACK)
            _, V64 = sla.eigh(A64)                       # dsyev  (f64 LAPACK)
            _, V32b = sla.eigh(A32, driver='evd')        # ssyevd
            _, V64b = sla.eigh(A64, driver='evd')        # dsyevd
            a = neg(V32.astype(np.float64), V64, n)              # 跨精度，同 driver(ev)
            b = neg(V32.astype(np.float64), V32b.astype(np.float64), n)   # 同精度 f32，跨 driver
            c = neg(V64, V64b, n)                                 # 同精度 f64，跨 driver
            agg.append((a / n, b / n, c / n))
            print(f"n={n:<3d} t={t:<2d}   | {a:>4d}/{n:<3d}   | {b:>4d}/{n:<3d}   | {c:>4d}/{n:<3d}   |")
    m = np.array(agg).mean(axis=0)
    print("-" * 92)
    print(f"{'平均反号率':>10} | {m[0]:>10.1%} | {m[1]:>10.1%} | {m[2]:>10.1%} |")
    print()
    print("⇒ 跨精度差 < 跨 driver 差 ⇒ 符号由 driver 决定，非精度")
    print("⇒ two-float（只提精度）不能解决符号问题；正解 = 复刻 golden 的 driver（dsyevd）符号规范")


if __name__ == "__main__":
    main()
