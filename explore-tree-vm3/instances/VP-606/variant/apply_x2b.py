#!/usr/bin/env python3
"""VP-606 / X2b：在 W32-V712 基线的 64..256 向量分支内补 3 处 PipeBarrier<PIPE_ALL>。
用法: apply_x2b.py <baseline_op_kernel.cpp> <out.cpp>
幂等：重复运行不会重复插入（检查 marker）。
"""
import sys, pathlib

MARK = "X2b"
base = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
src = base.read_text(encoding="utf-8")
assert "X2b" not in src, "already patched"

IND = " " * 24

# 1) Mul 前
a1 = f"{IND}AscendC::Mul(ubMul, ubV, ubC, (int32_t)len);\n"
assert src.count(a1) == 1, "anchor Mul not unique"
p1 = (f"{IND}// [X2b] 全栅栏①：Mul 前 —— 隔开标量侧对 ubV/ubC 的写与向量侧读（真机乱序假说）\n"
      f"{IND}AscendC::PipeBarrier<PIPE_ALL>();\n")
src = src.replace(a1, p1 + a1)

# 2) ReduceSum 后（该点在 W27 已有一条 PIPE_ALL；按任务书「三点各一条」再补一条，幂等冗余）
a2 = (f"{IND}AscendC::ReduceSum<float>(ubRed, ubMul, ubWork, (int32_t)len);\n"
      f"{IND}AscendC::PipeBarrier<PIPE_ALL>();\n")
assert src.count(a2) == 1, "anchor ReduceSum+barrier not unique"
p2 = (f"{IND}// [X2b] 全栅栏②：ReduceSum 后 —— 与上一条同点冗余（幂等），保持三点各一条的可判定口径\n"
      f"{IND}AscendC::PipeBarrier<PIPE_ALL>();\n")
src = src.replace(a2, a2 + p2)

# 3) Axpy 前（门控路径内的最后一点：w 标量已取回，Axpy 即将读 ubV/ubC）
a3 = f"{IND}w = tau * ubRed.GetValue(0);\n"
assert src.count(a3) == 1, "anchor w=tau*red not unique"
p3 = (f"{IND}// [X2b] 全栅栏③：Axpy 前 —— 确认 ReduceSum 结果与后续向量写之间全同步\n"
      f"{IND}AscendC::PipeBarrier<PIPE_ALL>();\n")
src = src.replace(a3, a3 + p3)

out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(src, encoding="utf-8")
print(f"[ok] wrote {out}  added_barriers={src.count('PipeBarrier<PIPE_ALL>()')}")
