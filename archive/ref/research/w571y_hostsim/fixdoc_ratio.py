#!/usr/bin/env python3
"""把正文里手写的倍数区间统一改成实测区间（n<=64 合计 vecOps 1.97~2.54、est 2.93~4.18、UB 0.296~0.386）。"""
import io

MD = r"D:\cann2026\ref\research\W571y_OPTION_B_VERIFY.md"
t = io.open(MD, encoding="utf-8").read()


def sub(old, new, expect):
    global t
    c = t.count(old)
    assert c == expect, (old[:40], c, expect)
    t = t.replace(old, new)


sub("**2.16~2.54 倍**、UB 占用降到 **0.30~0.39 倍**",
    "**1.97~2.54 倍**（est **2.93~4.18 倍**）、UB 占用降到 **0.30~0.39 倍**", 1)
sub("B 的向量语句数是 aLine 的 2.16~2.54 倍、est 是 3.08~4.18 倍，UB 是 0.30~0.39 倍。",
    "B 的向量语句数是 aLine 的 1.97~2.54 倍（按格 min~max）、est 是 2.93~4.18 倍、UB 是 0.296~0.386 倍。", 1)
sub("| **2.16~2.54×** | **0.30~0.39×** |", "| **1.97~2.54×** | **0.30~0.39×** |", 1)
sub("| 2.16~2.54× | 0.30~0.39× |", "| 1.97~2.54× | 0.30~0.39× |", 2)
sub("**n≤64 语句数 2.16~2.54 倍（est 3.08~4.18 倍）**", "**n≤64 语句数 1.97~2.54 倍（est 2.93~4.18 倍）**", 1)
sub("只主张\"同一语句计数口径下 B 的向量语句数是 2.16~2.54 倍\"",
    "只主张\"同一语句计数口径下 B 的向量语句数是 1.97~2.54 倍\"", 1)

io.open(MD, "w", encoding="utf-8", newline="\n").write(t)
print("ok, 字节", len(t.encode("utf-8")))
