# -*- coding: utf-8 -*-
"""p1-ubcol-n128：只在 n<=128 启用「UB 工作列 + 条件 MGS」，n>128 保留原向量路径。

诊断逻辑（基于平台实测的三次 Fail / 100% / 用时 -）：
  平台对每条用例都给出了「输出错误占比 100.00%」但「用时 -」，
  ⇒ 用例未跑完 ⇒ 连坐：任一大 n 崩掉则整批无时间。

BRG-VEC 在 n=64 和 n=200 都走**向量路径**（n%8==0），因此
`PostMGSAndNormalizeColsGm` 与「UB 工作列回溯」这两个函数在真机大 n 上
从未被执行过——它们是完全未测的代码。w32/w33/w31 一启用它们就整批 `-`。

本探针把二者在 n 维度上切开：
  n <= 128（tc2/tc8 的 n=64）→ 新代码
  n >  128（tc6/tc12 的 n=200）→ 原向量路径（与 BRG-VEC 完全一致）

判读：
  8/12 且 12 点有时间 → 新代码在 n=64 上是安全的，崩溃只在 n=200
  12 个 `-`           → 新代码连 n=64 都过不去，UB 工作列方案必须放弃
"""
import shutil
from pathlib import Path

ROOT = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
SRC = ROOT / "w33-ubcol-local"
DST = ROOT / "p1-ubcol-n128"

if DST.exists():
    shutil.rmtree(DST)
shutil.copytree(SRC, DST)

k = DST / "linalg_eigh.cpp"
raw = k.read_bytes().decode("utf-8")
nl = "\r\n" if "\r\n" in raw else "\n"
t = raw.replace("\r\n", "\n")

OLD = """    (void)Qub; (void)SC3; (void)uSv; (void)RB;
    M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, uSz);
    PostMGSAndNormalizeColsGm(QoutGm, n);"""

NEW = """    // [P1] 按 n 切开：n<=128 启用「UB 工作列 + 条件 MGS」，n>128 保留原向量路径。
    //   BRG-VEC 的 n=64 与 n=200 原本都走向量路径，所以下面 else 分支里的
    //   两个函数在真机大 n 上从未执行过；本探针先在 n=64 上验证它们是否安全。
    (void)SC3;
    if ((n & 7) == 0 && n > 128) {
        M1DBacktransformVec(t, ZB, VB, TB2, n, QoutGm, Qub, uSz, uSv, RB);
    } else {
        M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, uSz);
        PostMGSAndNormalizeColsGm(QoutGm, n);
    }"""

assert t.count(OLD) == 1, t.count(OLD)
t = t.replace(OLD, NEW, 1)

k.write_bytes(t.replace("\n", nl).encode("utf-8"))
print("OK ->", DST)
