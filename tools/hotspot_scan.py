# -*- coding: utf-8 -*-
"""统计 BRG-VEC kernel 各函数的标量访存 / 向量搬运密度，定位真正的热点。

本地仿真跑在 CPU 上，没有设备耗时信号，所以用「标量 UB/GM 访存次数」作为
加速指标的代理：AscendC 上 tf_get/tf_set 走标量单元（~几十 ns/次），
DataCopy/矢量指令一次搬 32 个 float（~几 ns/element），差两个数量级。
"""
import re
import sys
from pathlib import Path

p = Path(sys.argv[1] if len(sys.argv) > 1 else
         r"D:\cann2026\cann-eigh-w27\eigh\variants\w28-brg-vec\linalg_eigh.cpp")
lines = p.read_bytes().decode("utf-8", "replace").replace("\r\n", "\n").split("\n")

# 找所有 __aicore__ 函数定义
def_re = re.compile(r'^__aicore__\s+(?:inline\s+)?\w[\w:<>\s\*&]*?\s+(\w+)\s*\(')
defs = []
for i, ln in enumerate(lines):
    m = def_re.match(ln)
    if m:
        defs.append((i, m.group(1)))

res = []
for idx, (start, name) in enumerate(defs):
    end = defs[idx + 1][0] if idx + 1 < len(defs) else len(lines)
    body = "\n".join(lines[start:end])
    # 去掉注释，避免统计注里的词
    body_nc = re.sub(r'//[^\n]*', '', body)
    res.append({
        "name": name,
        "lines": end - start,
        "tf_get": len(re.findall(r'\btf_get\s*\(', body_nc)),
        "tf_set": len(re.findall(r'\btf_set\s*\(', body_nc)),
        "getv": len(re.findall(r'\.GetValue\s*\(', body_nc)),
        "setv": len(re.findall(r'\.SetValue\s*\(', body_nc)),
        "dcopy": len(re.findall(r'\bDataCopy\w*\s*\(', body_nc)),
        "vec": len(re.findall(r'\b(?:Add|Mul|Muls|Adds|Sub|Madd|Cast|Exp|Sqrt|Max|Min|Abs|Duplicate)\s*\(', body_nc)),
        "gmidx": len(re.findall(r'\[\s*\w+\s*\*\s*n\s*\+', body_nc)),
    })

print("%-26s %6s %7s %7s %7s %7s %7s %7s %7s" %
      ("函数", "行数", "tf_get", "tf_set", "GetValue", "SetValue", "DataCopy", "矢量", "GM跨行"))
print("-" * 96)
for r in sorted(res, key=lambda x: -(x["tf_get"] + x["tf_set"] + x["getv"] + x["setv"])):
    print("%-26s %6d %7d %7d %7d %7d %7d %7d %7d" %
          (r["name"], r["lines"], r["tf_get"], r["tf_set"], r["getv"], r["setv"],
           r["dcopy"], r["vec"], r["gmidx"]))

tot = {k: sum(r[k] for r in res) for k in ("tf_get", "tf_set", "getv", "setv", "dcopy", "vec")}
print("-" * 96)
print("合计 ".ljust(26) + "%6s %7d %7d %7d %7d %7d %7d" % ("", tot["tf_get"], tot["tf_set"],
      tot["getv"], tot["setv"], tot["dcopy"], tot["vec"]))
print("\n标量访存点合计 (tf_get+tf_set+GetValue+SetValue) = %d" %
      (tot["tf_get"] + tot["tf_set"] + tot["getv"] + tot["setv"]))
print("向量点合计 (DataCopy+矢量指令) = %d" % (tot["dcopy"] + tot["vec"]))
