# -*- coding: utf-8 -*-
"""p2-no-mgs-n200：n>128 走 UB 工作列标量回溯，但**不调用** PostMGSAndNormalizeColsGm。

平台实测事实链：
  p1（n<=128 用 UB 工作列 + MGS，n>128 保持向量）-> 6/12，12 点有时间
      ⇒ 该新代码在 n=64 上安全，且 n=64 的 6.64% 误差与它无关
  w32/w33/w31（n>128 也启用）  -> Fail / 100% / 用时 -（连坐）
      ⇒ 崩溃发生在 n=200 或 n=256

平台在 BRG-VEC 下从未执行过 `M1DBacktransformGm` 与 `PostMGSAndNormalizeColsGm`
（n=64/200/256 都是 8 的倍数，全走向量路径），所以这两个函数在真机大 n 上是
全新代码。本探针把 n>128 的调用减到只剩回溯本身，去掉 MGS：

  n<=128 且 n%8==0 -> 向量路径（与 BRG-VEC 一致，n=64 维持现状）
  n<=128 其他      -> 标量 GM + MGS（与 BRG-VEC 原 else 分支一致）
  n>128            -> 仅标量 UB 回溯，不调用 MGS     ← 唯一变量

判读：
  8/12 且 12 点有时间 -> 崩溃是 MGS 造成的，且 n=200 已能算对
  6/12 且 12 点有时间 -> 不崩了，但 n=200 数值不对（缺 MGS 归一化）
  Fail / 用时 -       -> 崩溃在回溯本身，与 MGS 无关
"""
import shutil
from pathlib import Path

ROOT = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
SRC = ROOT / "p1-ubcol-n128"
DST = ROOT / "p2-no-mgs-n200"

if DST.exists():
    shutil.rmtree(DST)
shutil.copytree(SRC, DST)

k = DST / "linalg_eigh.cpp"
raw = k.read_bytes().decode("utf-8")
nl = "\r\n" if "\r\n" in raw else "\n"
t = raw.replace("\r\n", "\n")

OLD = """    (void)SC3;
    if ((n & 7) == 0 && n > 128) {
        M1DBacktransformVec(t, ZB, VB, TB2, n, QoutGm, Qub, uSz, uSv, RB);
    } else {
        M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, uSz);
        PostMGSAndNormalizeColsGm(QoutGm, n);
    }"""

NEW = """    // [P2] 三分支：大 n 只用回溯、不调 MGS，用来隔离 MGS 是否为崩溃源。
    (void)SC3;
    if ((n & 7) == 0 && n <= 128) {
        M1DBacktransformVec(t, ZB, VB, TB2, n, QoutGm, Qub, uSz, uSv, RB);
    } else if (n <= 128) {
        M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, uSz);
        PostMGSAndNormalizeColsGm(QoutGm, n);
    } else {
        // [P2 唯一变量] n>128：仅回溯，不调用 PostMGSAndNormalizeColsGm
        M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, uSz);
    }"""

assert t.count(OLD) == 1, t.count(OLD)
t = t.replace(OLD, NEW, 1)

k.write_bytes(t.replace("\n", nl).encode("utf-8"))
print("OK ->", DST)
