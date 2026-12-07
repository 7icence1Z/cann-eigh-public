#!/usr/bin/env python3
# [W571y-pingpong] 精确抽取：指定行号的动态执行次数 + "已执行源码行数"（基本块执行数）总量
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent / "gcov"
FILES = {
    15: "n64_n50_n15_linalg_eigh.cpp.gcov",
    16: "n64_n50_n15_n16_linalg_eigh.cpp.gcov",
    50: "n64_n50_linalg_eigh.cpp.gcov",
    64: "n64_linalg_eigh.cpp.gcov",
}
WATCH = [
    (3306, "QL: for(t=n-1..1)  外层"),
    (3308, "QL: for(;;) 迭代"),
    (3334, "QL: 内层 for(i=L..t-1)  (withZ=0)"),
    (3339, "QL: sqrt(f*f+g*g)"),
    (3342, "QL: 1.0f/r 除法"),
    (3371, "QL: 内层 for(i=L..t-1)  (withZ=1)"),
    (3902, "扫程 for(k=0;k+2<n)"),
    (3904, "扫程 Mul"),
    (3906, "扫程 ReduceSum"),
    (3907, "扫程 SetFlag V_S #1"),
    (3911, "扫程 GetValue r0"),
    (3925, "扫程 SetFlag S_V"),
    (4022, "扫程 SetFlag V_S #2"),
    (4024, "扫程 GetValue 尾部"),
    (4048, "M1DSmallQL(主) 调用"),
    (4147, "后变换 for(k=n-3..0)"),
    (4154, "后变换 GetValue"),
    (4135, "后变换 SetFlag V_S"),
]


def parse(path):
    rows = {}
    linecnt = {}
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\s*([-\d#=]+):\s*(\d+):(.*)$", ln)
        if not m:
            continue
        c, no = m.group(1), int(m.group(2))
        try:
            cnt = int(c)
        except ValueError:
            cnt = 0
        rows[no] = (cnt, m.group(3).strip()[:88])
        if cnt > 0 and not m.group(3).strip().startswith(("//", "*")):
            linecnt[no] = cnt
    return rows, linecnt


for n, fn in FILES.items():
    p = HERE / fn
    if not p.exists():
        print(f"n={n}: 缺 {fn}")
        continue
    rows, linecnt = parse(p)
    tot = sum(linecnt.values())
    print(f"===== n={n}：已执行源码行次（基本块执行数）合计 = {tot} ；非空行 {len(linecnt)} =====")
    for no, name in WATCH:
        if no in rows:
            cnt, src = rows[no]
            print(f"   :{no:<5d} x{cnt:<8d} {name}")
        else:
            print(f"   :{no:<5d} (gcov 无此行)")
    print()
