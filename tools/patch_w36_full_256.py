# -*- coding: utf-8 -*-
"""w36-full-256：w31 + 同样的「句柄切真实局部」修复。

w31 = 工作列驻 UB + 小缓冲（qb=8、sz=2n、sv=8）+ 守卫放开到 n=256
      —— 本地 12/12，但平台 12 个 `-`。
w33 = w32（BRG-VEC 尺寸、守卫 200）+ 局部句柄修复 —— 本地 10/12。

若平台确认 w33 返回 10/12，则说明死因就是 `&Xub`（引用参数取址）。
w36 把同一修复应用到 w31 上：

    LocalTensor<float> szLocal = Xub;
    const TfCtx tU{&szLocal, nullptr};

其余与 w31 完全一致：qbFloats=8、szFloats=2n、svFloats=8、守卫 n>256、
写回读 tQbV。三项小缓冲是为了让 n=256 的 UB 占用降到 ~11.5 KB（BRG-VEC 需 281 KB）。
预期本地 12/12。
"""
import shutil
from pathlib import Path

ROOT = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
SRC = ROOT / "w31-ub-col"
DST = ROOT / "w36-full-256"

if DST.exists():
    shutil.rmtree(DST)
shutil.copytree(SRC, DST)

k = DST / "linalg_eigh.cpp"
raw = k.read_bytes().decode("utf-8")
nl = "\r\n" if "\r\n" in raw else "\n"
t = raw.replace("\r\n", "\n")

OLD = "    const TfCtx tU{&Xub, nullptr};"
NEW = """    // [W36-LOCAL] 与 w33 相同的修复：句柄先切到真实局部再取地址。
    LocalTensor<float> szLocal = Xub;
    const TfCtx tU{&szLocal, nullptr};"""

assert t.count(OLD) == 1, t.count(OLD)
t = t.replace(OLD, NEW, 1)

k.write_bytes(t.replace("\n", nl).encode("utf-8"))
print("OK ->", DST)
