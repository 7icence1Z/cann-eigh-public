# -*- coding: utf-8 -*-
"""只改 ref\\research\\w571y_n50n64\\shim\\ 里的副本：
1) run.py 编译命令加 -DEIGH_SEGPROF
2) host_main.cpp 的 kName 换成我这一轮的 14 个段名
"""
from pathlib import Path

H = Path(__file__).resolve().parent / "shim"

# ---- 1) run.py ----
p = H / "run.py"
s = p.read_text(encoding="utf-8")
old = 'cmd = [GXX, "-O2", "-std=c++17", "-w", "-pthread"]'
assert s.count(old) == 1, s.count(old)
s = s.replace(old, 'cmd = [GXX, "-O2", "-std=c++17", "-w", "-pthread", "-DEIGH_SEGPROF"]')
p.write_text(s, encoding="utf-8")
print("run.py patched")

# ---- 2) host_main.cpp kName ----
p = H / "host_main.cpp"
s = p.read_text(encoding="utf-8")
start = s.index("static const char* kName[16] = {")
end = s.index("};", start)
new = """static const char* kName[16] = {
            "0 entry", "1 fill+rbInit", "2 rowInit16", "3 tridiagFwd", "4 postFwd",
            "5 sturm", "6 invit", "7 invitOrth", "8 qlFallback", "9 reorder5HD",
            "10 reflBwdQ", "11 Wwrite", "12 S6sign", "13 gVwrite",
            "14 misc", "15 misc" }"""
s = s[:start] + new + s[end:]
p.write_text(s, encoding="utf-8")
print("host_main.cpp patched")
