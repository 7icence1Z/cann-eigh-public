# -*- coding: utf-8 -*-
"""p3-vec-plus-mgs：给 BRG-VEC 的向量回溯分支补上 GM 上的正交化（MGS）。

依据：
  平台实测 p2（n>128 只做标量 UB 回溯、不调 MGS）-> 全部 Fail
    ⇒ 崩溃源是标量回溯自身：n=200 时需要 n³=8e6 次跨行 GM 标量读
      （ZB + r*n + col，每次换 cache line），慢到整批连坐
    ⇒ 标量回溯在 n=200 上是死路，必须走快的向量路径

  向量路径的症状（本地实测）：列范数为 1，但 ‖VᵀV − I‖ = 0.414，
  残差 ‖AV − VΛ‖ = 9.0 —— 典型的「缺少正交化」。
  BRG-VEC 的向量分支只调 M1DBacktransformVec，**没有**调用
  PostMGSAndNormalizeColsGm；标量 else 分支才调。

本变体只在向量分支后补一行 MGS（O(n²) 扫描 + 条件 O(n³) 清理），
保持向量路径的高速搬运不变。预期本地 10/12（n=64、n=200 修好，n=256 仍空返回）。
"""
import shutil
from pathlib import Path

ROOT = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
SRC = ROOT / "w28-brg-vec"
DST = ROOT / "p3-vec-plus-mgs"

if DST.exists():
    shutil.rmtree(DST)
shutil.copytree(SRC, DST)

k = DST / "linalg_eigh.cpp"
raw = k.read_bytes().decode("utf-8")
nl = "\r\n" if "\r\n" in raw else "\n"
t = raw.replace("\r\n", "\n")

OLD = """        M1DBacktransformVec(t, ZB, VB, TB2, n, QoutGm, Qub, uSz, uSv, RB);
    } else {"""

NEW = """        M1DBacktransformVec(t, ZB, VB, TB2, n, QoutGm, Qub, uSz, uSv, RB);
        // [P3] 向量分支原本不做正交化，导致列范数为 1 但彼此不正交
        //   （本地：‖VᵀV − I‖ = 0.414，残差 9.0）。这里补上 GM 上的 MGS。
        //   O(n²) 扫描 + 仅在 |normSq-1| > 5e-5 时触发 O(n³) 清理，代价远低于标量回溯。
        PostMGSAndNormalizeColsGm(QoutGm, n);
    } else {"""

assert t.count(OLD) == 1, t.count(OLD)
t = t.replace(OLD, NEW, 1)

k.write_bytes(t.replace("\n", nl).encode("utf-8"))
print("OK ->", DST)
