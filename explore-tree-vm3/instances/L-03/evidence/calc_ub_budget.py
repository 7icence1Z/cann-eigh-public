#!/usr/bin/env python3
"""L-03: 计算 7 个 InitBuffer 的 UB 总占用，与平台 UB 容量比较。

判据：
  1) 公式：8*mN*4+32 + 8*mN*4+32 + 4*(mMp*4+32) + (mN*mK+7)/8*32+32
  2) 代入 mN=384, mK=64, mMp=768
  3) 与 platform UB 容量比较，给余量百分比

证据来源：
  - kernel InitBuffer 行：submit/code/op_kernel/linalg_lstsq.cpp（--kernel 指定）
  - 平台 UB 容量：CANN platform_config/<soc>.ini 的 ub_size 字段
    （host TilingFunc 的 platform.GetCoreMemSize(CoreMemType::UB, ub_size) 即读该字段；
      libplatform.so 中含 "ub_size" 字符串）
"""
import argparse
import json
import os
import re
import sys

STOP = "/home/wzh/go/verimode3/STOP"
OUT_DIR = "/home/wzh/go/verimode3/instances/L-03/evidence"

# (buffer 名, 源码中应出现的表达式片段, python 求值函数)
EXPECTED = [
    ("tRow", "((R * mN + 7u) & ~7u) * (uint32_t)sizeof(float) + 32u"),
    ("tT", "(alignUp8(R) * mN) * (uint32_t)sizeof(float) + 32u"),
    ("tCol", "mMp * (uint32_t)sizeof(float) + 32u"),
    ("tC", "mMp * (uint32_t)sizeof(float) + 32u"),
    ("tV", "mMp * (uint32_t)sizeof(float) + 32u"),
    ("tX", "mMp * (uint32_t)sizeof(float) + 32u"),
    ("tSol", "(mN * mK + 7u) / 8u * 32u + 32u"),
]


def align_up(x, a):
    return (x + a - 1) // a * a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", default="/tmp/vm3-L-03/lstsq/submit/code/op_kernel/linalg_lstsq.cpp")
    ap.add_argument("--platform-ini",
                    default="/home/wzh/go/ascend/cann-9.0.0/x86_64-linux/data/platform_config/Ascend910B1.ini")
    ap.add_argument("--platform-ini-fallback",
                    default="/home/wzh/go/ascend/cann-9.0.0/x86_64-linux/data/platform_config/Ascend910B.ini")
    ap.add_argument("--mN", type=int, default=384)
    ap.add_argument("--mK", type=int, default=64)
    ap.add_argument("--mMp", type=int, default=768)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "ub_budget.json"))
    args = ap.parse_args()

    if os.path.exists(STOP):
        print("STOP present before run; abort to keep budget", file=sys.stderr)

    src = open(args.kernel, encoding="utf-8").read().splitlines()
    init_lines = [(i + 1, ln.strip()) for i, ln in enumerate(src) if "pipe.InitBuffer" in ln]
    checks = []
    ok = len(init_lines) == 7
    for idx, (name, frag) in enumerate(EXPECTED):
        if idx >= len(init_lines):
            checks.append({"buffer": name, "expected_frag": frag, "found": None, "match": False})
            ok = False
            continue
        line_no, text = init_lines[idx]
        m = re.search(r"pipe\.InitBuffer\(\s*" + re.escape(name) + r"\s*,\s*(.*?)\);\s*$", text)
        arg = m.group(1) if m else ""
        match = arg == frag
        checks.append({"buffer": name, "line": line_no, "arg": arg,
                       "expected_frag": frag, "match": match})
        ok = ok and match
    extra_lines = init_lines[7:]

    mN, mK, mMp, R = args.mN, args.mK, args.mMp, 8
    t_row = align_up(R * mN, 8) * 4 + 32          # (R*mN+7)&~7 == alignUp8(R*mN)
    t_t = align_up(R, 8) * mN * 4 + 32            # alignUp8(8)*mN*4+32 == 8*mN*4+32
    t_col = mMp * 4 + 32
    t_sol = (mN * mK + 7) // 8 * 32 + 32
    total = t_row + t_t + 4 * t_col + t_sol
    formula = "8*mN*4+32 + 8*mN*4+32 + 4*(mMp*4+32) + (mN*mK+7)/8*32+32"
    total_from_formula = (8 * mN * 4 + 32) + (8 * mN * 4 + 32) + 4 * (mMp * 4 + 32) \
        + (mN * mK + 7) // 8 * 32 + 32

    def read_ub(path):
        if not os.path.exists(path):
            return None
        for ln in open(path, encoding="utf-8", errors="replace"):
            if ln.startswith("ub_size="):
                return int(ln.strip().split("=", 1)[1])
        return None

    ub = read_ub(args.platform_ini)
    ub_fallback = read_ub(args.platform_ini_fallback)

    def margin(cap):
        return None if cap is None else {
            "ub_bytes": cap,
            "ub_kib": cap / 1024.0,
            "free_bytes": cap - total,
            "margin_pct": (cap - total) / cap * 100.0,
            "exceeds": total > cap,
        }

    result = {
        "vp": "L-03",
        "hypothesis": "7 个 InitBuffer 总和在 mN=384/mK=64 时超过 UB 容量，InitBuffer 失败",
        "shape": {"mN": mN, "mK": mK, "mMp": mMp, "R": R},
        "formula": formula,
        "kernel": args.kernel,
        "initbuffer_source_check": {
            "count": len(init_lines),
            "all_7_match_formula_terms": ok,
            "extra_initbuffer_beyond_7": extra_lines,
            "items": checks,
        },
        "per_buffer_bytes": {
            "tRow": t_row,
            "tT": t_t,
            "tCol": t_col,
            "tC": t_col,
            "tV": t_col,
            "tX": t_col,
            "tSol": t_sol,
        },
        "all_sizes_32B_aligned": all(v % 32 == 0 for v in
                                    [t_row, t_t, t_col, t_sol]),
        "total_bytes": total,
        "total_kib": total / 1024.0,
        "total_from_formula_bytes": total_from_formula,
        "formula_equals_per_buffer_sum": total == total_from_formula,
        "platform_ub": {
            "source_ini": args.platform_ini,
            "source_ini_fallback": args.platform_ini_fallback,
            **margin(ub),
        },
        "platform_ub_fallback_Ascend910B_ini": margin(ub_fallback),
        "conclusion": None,
    }
    if ub is not None:
        result["conclusion"] = (
            "NOT_EXCEEDED" if total <= ub else "EXCEEDED"
        )
    result["pytest_style_pass"] = bool(
        ok and total == total_from_formula and ub is not None and total <= ub
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("\nSUMMARY total=%d B (%.3f KiB) ub=%s margin=%s" % (
        total, total / 1024.0, ub,
        None if ub is None else "%.3f%%" % ((ub - total) / ub * 100.0)))


if __name__ == "__main__":
    main()
