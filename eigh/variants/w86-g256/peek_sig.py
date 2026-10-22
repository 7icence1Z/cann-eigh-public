s = open(r"D:\cann2026\cann-eigh-w27\eigh\variants\w86-g256\linalg_eigh.cpp", encoding="utf-8").read().split("\n")
# 找 2207 之前最近的函数签名
import re
sig = None
for i in range(2206, 2100, -1):
    if re.search(r"__aicore__\s+inline\s+\w+\s+\w+\(", s[i]) or re.search(r"^\s*int64_t \w+,\s*$", s[i]):
        if "__aicore__" in s[i]:
            sig = i; break
print("=== 最近的函数签名 ===")
for j in range(sig, min(sig+10, 2210)):
    print(f"L{j+1}: {s[j].rstrip()[:150]}")
print("\n=== while 循环上下文 ===")
for j in range(2199, 2214):
    print(f"L{j+1}: {s[j].rstrip()[:150]}")
