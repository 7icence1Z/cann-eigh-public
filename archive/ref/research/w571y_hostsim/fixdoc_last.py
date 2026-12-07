#!/usr/bin/env python3
import io

MD = r"D:\cann2026\ref\research\W571y_OPTION_B_VERIFY.md"
t = io.open(MD, encoding="utf-8").read()
old = 'B 用 n≤64 的 2.2~2.5 倍语句换'
assert t.count(old) == 1
t = t.replace(old, 'B 用 n≤64 的 2.0~2.5 倍语句换')
io.open(MD, "w", encoding="utf-8", newline="\n").write(t)
print("ok", len(t.encode("utf-8")))
