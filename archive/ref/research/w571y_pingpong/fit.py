#!/usr/bin/env python3
# [W571y-pingpong] 八小格（n<=64）价格模型辨识：哪个"计数"能解释 t？
# 输入全部是 [实测]：t/tbest 来自 W571y_CELL_TIMES.md 同一快照；计数来自本轮 hostsim 仪表（每核/每矩阵）。
import numpy as np

# (label, n, t, tbest, vecOps, vecElems, ubacc, syncPairs, lineExec)  —— 全部"每核/每矩阵"
CELLS = [
    ("i1",  16,  51.87, 30.83,  810,   32769,   151,  48,  8742),
    ("i7",  16,  53.13, 30.71,  810,   32769,   151,  48,  8742),
    ("i4",  15,  49.71, 29.70,  756,   30248,   142,  45,  8453),
    ("i10", 15,  48.77, 29.74,  756,   30248,   142,  45,  8453),
    ("i5",  50, 153.78,108.08, 5283, 1006101,   741, 155, 17701),
    ("i11", 50, 153.33,108.30, 5283, 1006101,   741, 155, 17701),
    ("i2",  64, 185.56,145.95, 6983, 1642305,  1083, 197, 23195),
    ("i8",  64, 199.17,141.95, 6983, 1642305,  1083, 197, 23195),
]

NAMES = ["vecOps", "vecElems", "ubacc", "syncPairs", "lineExec"]
IDX = {k: i + 4 for i, k in enumerate(NAMES)}


def make(cols):
    X = np.array([[c[IDX[k]] for k in cols] for c in CELLS], dtype=float)
    y = np.array([c[2] for c in CELLS], dtype=float)
    return np.column_stack([np.ones(len(CELLS)), X]), y


def fit(cols, tag):
    A, y = make(cols)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    res = y - pred
    rms = float(np.sqrt((res ** 2).mean()))
    mx = float(np.abs(res).max())
    print(f"{tag:22s} c0={coef[0]:9.3f}  " +
          "  ".join(f"{n}={c:+.5f}" for n, c in zip(cols, coef[1:])) +
          f"   RMS={rms:6.3f} max|res|={mx:6.3f}")
    # tbest 反解：冠军在同一固定成本下需要多少"计数"
    tb = np.array([c[3] for c in CELLS], dtype=float)
    for i, (k, c) in enumerate(zip(cols, coef[1:])):
        if abs(c) < 1e-12:
            continue
    if len(cols) == 1:
        k = cols[0]; c = coef[1]
        need = (tb - coef[0]) / c
        print(f"     tbest 反解 {k} = " + ", ".join(f"{v:8.0f}" for v in need))
    return coef, rms


print("=== 1 参数模型（八小格，8 点）===")
for k in NAMES:
    fit([k], "t = c0 + c*" + k)
print()
print("=== 组合模型 ===")
for cols, tag in [(["vecOps", "syncPairs"], "vecOps+sync"),
                  (["vecOps", "vecElems"], "vecOps+vecElems"),
                  (["vecOps", "lineExec"], "vecOps+lineExec"),
                  (["vecOps", "syncPairs", "vecElems"], "vecOps+sync+vecElems")]:
    fit(cols, tag)

print()
print("=== 校核：官方空 kernel 地板（blockDim=20, A2 Mix）= 11.84 / p=1 = 2.72 ===")
print("   任何被接受的模型，截距 c0 必须 >= 11.84（我们 blockDim=20 的下限）。")

# 单参数模型的斜率换算成"每拍"（1 榜面单位 ≈ 1650 拍）
print()
print("=== 每拍换算（1 榜面单位 ≈ 1650 拍，见 §1.3 标定）===")
for k in NAMES:
    A, y = make([k])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    print(f"   {k:10s}: c={coef[1]:.5f} 榜面单位/次 = {coef[1]*1650:8.2f} 拍/次")
