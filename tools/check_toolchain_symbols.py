#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_toolchain_symbols.py —— 上机前拦「引用了 hostsim 专属符号」这类编译错误

为什么需要它
  hostsim（g++ 替身）比真机工具链宽松：它额外定义了一批只存在于注水头文件里的
  辅助函数（McBlockIdx / McSetBlocks / UbCheck / ...）。kernel 源码一旦引用它们，
  **本地编译全绿、真机 12 个用例全 Compile Error**（w97 第一次上机就是这么废掉的）。

用法
  python tools/check_toolchain_symbols.py <变体目录> [<变体目录> ...]
  exit 0 = 干净；exit 1 = 有阻塞项（打印 文件:行 与符号）

备注
  注释和字符串里的出现不算（v97 的注释里就提到了 McBlockIdx）。
"""
import re
import sys
from pathlib import Path

# 只存在于 tools/hostsim*/kernel_operator.h 的名字。kernel 里绝不能出现。
SHIM_ONLY = {
    "McBlockIdx", "McBlockNum", "McSetBlocks", "McSetThreadCtx",
    "McBarrierPtr", "McBarrierObj", "McGiveUpFlag",
    "UbAllocBytes", "UbLimitBytes", "UbReset", "UbCheck",
    "SyncAllCount", "CopyRaw",
}
SRC_EXT = {".cpp", ".h", ".hpp", ".cce", ".cc"}


def strip_comments_and_strings(text: str) -> str:
    """把 // 注释、/* */ 注释、字符串/字符字面量替换成空白（保留换行，便于报行号）。"""
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            i += 2
        elif c in "\"'":
            q = c
            out.append(" ")
            i += 1
            while i < n and text[i] != q:
                if text[i] == "\\":
                    i += 1
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            i += 1
            out.append(" ")
        else:
            out.append(c)
            i += 1
    return "".join(out)


def check(d: Path) -> list:
    hits = []
    for f in sorted(d.rglob("*")):
        if not f.is_file() or f.suffix not in SRC_EXT:
            continue
        code = strip_comments_and_strings(f.read_text(encoding="utf-8", errors="replace"))
        for lineno, line in enumerate(code.splitlines(), 1):
            for sym in SHIM_ONLY:
                if re.search(r"\b" + re.escape(sym) + r"\b", line):
                    hits.append((f, lineno, sym, line.strip()))
    return hits


def main(argv: list) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    bad = 0
    for d in argv[1:]:
        p = Path(d)
        hits = check(p)
        name = p.name
        if not hits:
            print(f"[OK]   {name}: 无 hostsim 专属符号")
            continue
        bad += 1
        print(f"[FAIL] {name}: {len(hits)} 处会真机 Compile Error")
        for f, ln, sym, line in hits:
            print(f"   {f.name}:{ln}: {sym}   | {line[:90]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
