#!/usr/bin/env python3
# [W571y-pingpong] 逐行执行计数 → 分区 × 四类（矢量原语 / 标量 / 同步 / UB标量访问）普查
# 输入：gcov/L{n}.gcov（每形状单次运行的干净数据）
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent / "gcov"

VEC = re.compile(r"AscendC::(Mul|Add|Sub|Div|Muls|Adds|Axpy|MulAddDst|Duplicate|Abs|ReduceSum|"
                 r"Gather|Copy|Max|Min|Sqrt|Compare|Select|Brcb|Transpose|Cast|AddRelu|Reciprocal)|"
                 r"TransDataTo5HD|DataCopy|PipeBarrier<PIPE_V>|Axpy\(")
SYNC = re.compile(r"SetFlag<|WaitFlag<|PipeBarrier<")
UBACC = re.compile(r"\.GetValue\(|\.SetValue\(")
SQRTDIV = re.compile(r"sqrt\(|SqrtScalar\(|1\.0f / |/ r\b")

REGIONS = [
    ("S0 填 UB + line 准备 ", 3640, 3816),
    ("M1DALineSolve 主扫程 ", 3818, 4109),
    ("后变换/正交化      ", 4110, 4340),
    ("M1DSmallQL(纯标量) ", 3293, 3392),
    ("M1DALineInvit      ", 3393, 3577),
    ("InvitOrth          ", 3578, 3639),
    ("其它(宿主/收尾)    ", 4341, 6519),
    ("<开头>             ", 0, 3280),
]


def region(no):
    for name, a, b in REGIONS:
        if a <= no <= b:
            return name
    return "<其它>"


def main():
    print(f"{'region':22s} {'行执行':>9s} {'其中矢量':>9s} {'标量行':>8s} {'同步':>6s} {'UB标量':>7s} {'sqrt/div':>9s}")
    for n in (15, 16, 50, 64):
        p = HERE / f"L{n}.gcov"
        rows = []
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"\s*([-\d#=]+):\s*(\d+):(.*)$", ln)
            if not m:
                continue
            try:
                c = int(m.group(1))
            except ValueError:
                c = 0
            rows.append((int(m.group(2)), c, m.group(3)))
        agg = {}
        taken = set()
        for no, c, src in rows:
            if c <= 0:
                continue
            st = src.strip()
            if st.startswith(("//", "*", "/*")):
                continue
            if no + 1 in taken:
                pass
            r = region(no)
            d = agg.setdefault(r, dict(line=0, vec=0, sync=0, ub=0, sq=0))
            d["line"] += c
            if SYNC.search(st):
                d["sync"] += c
            elif VEC.search(st):
                d["vec"] += c
            if UBACC.search(st):
                d["ub"] += c
            if SQRTDIV.search(st):
                d["sq"] += c
        print(f"===== n={n} =====")
        print(f"{'region':22s} {'行执行':>9s} {'其中矢量':>9s} {'标量行':>8s} {'同步':>6s} {'UB标量':>7s} {'sqrt/div':>9s}")
        tot = dict(line=0, vec=0, sync=0, ub=0, sq=0)
        for name, _, _ in REGIONS:
            if name not in agg:
                continue
            d = agg[name]
            for k in tot:
                tot[k] += d[k]
            print(f"{name:22s} {d['line']:9d} {d['vec']:9d} {d['line']-d['vec']-d['sync']:8d} "
                  f"{d['sync']:6d} {d['ub']:7d} {d['sq']:9d}")
        print(f"{'TOTAL':22s} {tot['line']:9d} {tot['vec']:9d} "
              f"{tot['line']-tot['vec']-tot['sync']:8d} {tot['sync']:6d} {tot['ub']:7d} {tot['sq']:9d}")
        print()


if __name__ == "__main__":
    main()
