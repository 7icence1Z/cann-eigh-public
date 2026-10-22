#!/usr/bin/env python3
# [W33 / VP-608 / B3] 从变体 kernel 源码抽取 tprod/tinv2/f32_nonfinite，注入 host 单测并编译运行。
# 用法： python3 03-extract-and-test.py [变体kernel.cpp]  （默认 /tmp/vm3-VP-608/code/op_kernel/linalg_lstsq.cpp）
# 产物： /tmp/vm3-VP-608-host/test.cpp, /tmp/vm3-VP-608-host/test
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else "/tmp/vm3-VP-608/code/op_kernel/linalg_lstsq.cpp"
TPL = os.path.join(HERE, "03-host-inv2-test.cpp")
OUT = "/tmp/vm3-VP-608-host"
os.makedirs(OUT, exist_ok=True)

text = open(SRC, encoding="utf-8").read()


def grab(sig):
    """按签名抓取函数定义（花括号配平），并从 braceless 版本开始。"""
    i = text.index(sig)
    j = text.index("{", i)
    depth = 0
    while True:
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                break
        j += 1
    return text[i:j + 1]


def strip_aicore(s):
    return s.replace("__aicore__ inline ", "")


body = "\n\n".join(strip_aicore(grab(s)) for s in (
    "__aicore__ inline void tprod(",
    "__aicore__ inline void tinv2(",
    "__aicore__ inline bool f32_nonfinite(",
))
tpl = open(TPL, encoding="utf-8").read()
assert "// EXTRACT-BEGIN\n// EXTRACT-END" in tpl
gen = tpl.replace("// EXTRACT-BEGIN\n// EXTRACT-END", "// EXTRACT-BEGIN\n" + body + "\n// EXTRACT-END")
p = os.path.join(OUT, "test.cpp")
open(p, "w", encoding="utf-8").write(gen)
print(f"[gen] {p} ({len(body)} bytes extracted)")

for cxx in (["g++", "-std=c++17", "-O0", "-Wall"],):
    r = subprocess.run(cxx + [p, "-o", os.path.join(OUT, "test")], capture_output=True, text=True)
    print("[cc]", " ".join(cxx), "rc=", r.returncode)
    if r.returncode != 0:
        print(r.stderr)
        sys.exit(1)
r = subprocess.run([os.path.join(OUT, "test")], capture_output=True, text=True)
print(r.stdout)
sys.exit(r.returncode)
