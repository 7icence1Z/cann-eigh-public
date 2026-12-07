#!/usr/bin/env python3
# [W571y-pingpong] gcov 逐行执行计数 → 标量算子动态次数普查
# 读 n16/n15/n50/n64 的 linalg_eigh.cpp.gcov，按源行静态权重（二元算符数 + sqrt/abs 调用数）
# 乘上动态执行次数，得到"标量算子执行次数"分区统计。权重是启发式，只用于排序与量级。
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent / "gcov"
FILES = {
    16: "n64_n50_n15_n16_linalg_eigh.cpp.gcov",
    15: "n64_n50_n15_linalg_eigh.cpp.gcov",
    50: "n64_n50_linalg_eigh.cpp.gcov",
    64: "n64_linalg_eigh.cpp.gcov",
}
# 分区（行号闭区间，取自 linalg_eigh.cpp 的函数定义处）
REGIONS = [
    ("M1DSmallQL      ", 3293, 3392),
    ("M1DALineInvit   ", 3393, 3577),
    ("M1DALineInvitOrth", 3578, 3650),
    ("M1DS0* 填UB     ", 3651, 3817),
    ("M1DALineSolve   ", 3818, 4400),
    ("M1DALineFwd/其它", 4401, 6519),
]

OPRE = re.compile(r"[+\-*/<>]=?|sqrtf?\(|SqrtScalar|Abs\(|fabsf?\(")


def parse(path):
    rows = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\s*([-\d#=]+):\s*(\d+):(.*)$", ln)
        if not m:
            continue
        c, no, src = m.group(1), int(m.group(2)), m.group(3)
        if c.startswith("-"):
            cnt = 0
        elif c.startswith("#"):
            cnt = 0
        elif c == "=====":
            cnt = 0
        else:
            try:
                cnt = int(c)
            except ValueError:
                cnt = 0
        rows.append((no, cnt, src))
    return rows


def static_weight(src):
    s = src
    # 去掉注释行
    st = s.strip()
    if st.startswith("//") or st.startswith("*"):
        return 0
    # 只统计出现在表达式里的算符；声明行/控制行给最小权重
    w = len(OPRE.findall(st))
    return w


def main():
    for n, fn in FILES.items():
        p = HERE / fn
        if not p.exists():
            print(f"n={n}: 缺 {fn}")
            continue
        rows = parse(p)
        total_ops = 0
        per = {}
        for no, cnt, src in rows:
            w = static_weight(src)
            if w == 0 or cnt == 0:
                continue
            ops = w * cnt
            total_ops += ops
            for name, a, b in REGIONS:
                if a <= no <= b:
                    per[name] = per.get(name, 0) + ops
                    break
            else:
                per["<其它>"] = per.get("<其它>", 0) + ops
        print(f"===== n={n}  加权标量算子动态次数合计 = {total_ops} =====")
        for name, _, _ in REGIONS:
            if name in per:
                print(f"   {name}  {per[name]:9d}  {100.0*per[name]/max(total_ops,1):5.1f}%")
        if "<其它>" in per:
            print(f"   {'<其它>':16s}  {per['<其它>']:9d}")
        # 热点行
        hot = []
        for no, cnt, src in rows:
            w = static_weight(src)
            if w and cnt:
                hot.append((w * cnt, no, cnt, src.strip()[:96]))
        hot.sort(reverse=True)
        print("   -- 前 12 热点行（权重×次数）--")
        for ops, no, cnt, src in hot[:12]:
            print(f"   {ops:9d}  :{no:<5d} x{cnt:<7d} {src}")
        print()


if __name__ == "__main__":
    main()
