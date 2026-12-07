# -*- coding: utf-8 -*-
"""w33-ubcol-local：w32 + 把 TfCtx 的 ub 指针指向一个真实局部变量。

诊断依据（已有平台实测）：
  probe-c1（仅 1 行注释差异）      -> 6/12，12 点有时间 ⇒ 平台会重编改动的 kernel
  probe-c2（仅加 LocalTensor 引用参数）-> 6/12，12 点有时间 ⇒ 引用参数本身被接受
  w32（引用参数 + 真正拿它读写 UB）  -> 12 个 `-`

因此死因落在 w32 第 2412 行：

    const TfCtx tU{&Xub, nullptr};

这里 `&Xub` 取的是**引用参数**的地址。文件里所有已在平台跑通的同类写法
（第 2950、2976 行的 `const TfCtx cUb{&tM, nullptr};`）取的都是**真实局部变量**
的地址。AscendC 编译器的 UB 偏移分析依赖「指针指向真实局部对象」，指向引用
参数会破坏这一前提。

本变体的改动只有一行：把句柄切到一个真实局部再取地址。
其余与 w32 完全一致（BRG-VEC 尺寸、守卫 n>200），所以预期本地 10/12。
若平台返回 10/12（n=64、n=200 均通过），即证实该诊断，再放开 n=256 即可冲 12/12。
"""
import shutil
from pathlib import Path

ROOT = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
SRC = ROOT / "w32-brgv-sizing"
DST = ROOT / "w33-ubcol-local"

if DST.exists():
    shutil.rmtree(DST)
shutil.copytree(SRC, DST)

k = DST / "linalg_eigh.cpp"
raw = k.read_bytes().decode("utf-8")
nl = "\r\n" if "\r\n" in raw else "\n"
t = raw.replace("\r\n", "\n")

OLD = "    const TfCtx tU{&Xub, nullptr};"
NEW = """    // [W33-LOCAL] 句柄先切到真实局部变量，再取地址交给 TfCtx。
    //   直接写 `&Xub`（Xub 是引用参数）会让 ub 指向引用参数本身，破坏 AscendC
    //   编译器对 UB 偏移的分析——这是 w32/w31 在平台返回 12 个 `-` 的唯一剩余差异。
    //   LocalTensor 是句柄，拷贝安全；本文件原有写法（&tM）同样是取局部地址。
    LocalTensor<float> szLocal = Xub;
    const TfCtx tU{&szLocal, nullptr};"""

assert t.count(OLD) == 1, t.count(OLD)
t = t.replace(OLD, NEW, 1)

k.write_bytes(t.replace("\n", nl).encode("utf-8"))
print("OK ->", DST)
