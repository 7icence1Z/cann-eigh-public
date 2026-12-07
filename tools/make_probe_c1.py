# -*- coding: utf-8 -*-
"""probe-c1：BRG-VEC + 仅一行注释（行为完全相同，字节不同）。

用途：把「平台是否接受一个被改动的 kernel」与「我的改动是否被平台编译器拒绝」
彻底分开。真机已证明 brgvec/w31/w32 三者都能在 CANN 9.0.0 下编译通过，
0 error，warning 数完全相同，所以构建本身不该是原因。

判读：
  - 返回 6/12 且 12 点有时间 → 平台会重新编译被改动的 kernel，
    那么 w32 的 12 个 `-` 只能是「平台编译器拒绝我的写法」或「运行时失败」
  - 返回 12 个 `-` → 平台只认某一批字节（粘贴/缓存/校验环节有问题），
    那么再改多少版代码都没用，必须先修提交链路
"""
import shutil
from pathlib import Path

ROOT = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
SRC = ROOT / "w28-brg-vec"
DST = ROOT / "probe-c1-comment"

if DST.exists():
    shutil.rmtree(DST)
shutil.copytree(SRC, DST)

k = DST / "linalg_eigh.cpp"
raw = k.read_bytes().decode("utf-8")
nl = "\r\n" if "\r\n" in raw else "\n"
t = raw.replace("\r\n", "\n")

OLD = "#include \"kernel_operator.h\""
assert t.count(OLD) == 1, t.count(OLD)
t = t.replace(OLD, OLD + "\n// [PROBE-C1] 仅此一行注释：用于判断平台是否重新编译被改动的 kernel。", 1)

k.write_bytes(t.replace("\n", nl).encode("utf-8"))
print("OK ->", DST)
