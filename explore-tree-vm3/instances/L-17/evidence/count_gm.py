#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L-17: 逐条 DataCopyPad 动态次数计数器（镜像 linalg_lstsq.cpp v6 的循环结构）

用法:
  python3 count_gm.py --src <kernel.cpp> [--json out.json]

输出: 每个 call-site 的动态次数 + 闭式公式校验 + G3a(768,384,k) 汇总 +
      100ns/次 下界时间 vs 2.8ms / 316us。
"""
import argparse
import json
import math
import re

# (行号, 所属段, 语义) —— 行号对应 submit/code/op_kernel/linalg_lstsq.cpp (348 行版本)
SITES = [
    (112, "T_A", "read  A 行块(8 行 x n)"),
    (125, "T_A", "write AT  列块"),
    (126, "T_A", "write AT0 列块"),
    (139, "T_B", "read  B 行块(8 行 x k)"),
    (152, "T_B", "write BT  列块"),
    (153, "T_B", "write BT0 列块"),
    (166, "QR", "read  colJ (对角列载入)"),
    (197, "QR", "read  colC (3a A 右侧列)"),
    (210, "QR", "write colC (3a A 右侧列)"),
    (220, "QR", "read  colC (3b B 全列)"),
    (233, "QR", "write colC (3b B 全列)"),
    (244, "QR", "write colJ (3c 对角 alpha)"),
    (256, "BS", "read  bCol (RHS 列)"),
    (261, "BS", "read  colR (R 的列)"),
    (279, "SOL", "write solution (n*k)"),
    (300, "RES", "read  colA (AT0 列)"),
    (309, "RES", "read  colB (BT0 列)"),
    (321, "RES", "write residual (1 float)"),
]


def simulate(m, n, k):
    """按源码循环结构逐次计数。假设每步 vtv>0（一般情形，也是次数上界）。"""
    c = {ln: 0 for ln, _, _ in SITES}
    R = 8
    # 1) transpose A -> AT/AT0   (L109-132)
    i0 = 0
    while i0 < m:
        Re = min(R, m - i0)
        c[112] += 1
        for _col in range(n):
            c[125] += 1
            c[126] += 1
        i0 += R
    # 2) transpose B -> BT/BT0   (L136-159)
    i0 = 0
    while i0 < m:
        Re = min(R, m - i0)
        c[139] += 1
        for _col in range(k):
            c[152] += 1
            c[153] += 1
        i0 += R
    # 3) Householder QR          (L163-249)
    for j in range(n):
        c[166] += 1
        # vtv > 0 分支（一般情形）
        for _col in range(j + 1, n):
            c[197] += 1
            c[210] += 1
        for _col in range(k):
            c[220] += 1
            c[233] += 1
        c[244] += 1
    # 4) 回代 R X = C            (L253-273)
    for _rhs in range(k):
        c[256] += 1
        for _jj in range(n):
            c[261] += 1
    # 5) solution 一次性写出     (L275-284)
    c[279] += 1
    # 6) residuals (仅 m>n)      (L289-327)
    if m > n:
        for _rhs in range(k):
            for _j in range(n):
                c[300] += 1
            c[309] += 1
            c[321] += 1
    return c


def closed_form(m, n, k):
    rb = math.ceil(m / 8)
    terms = {
        "transpose_A": rb * (1 + 2 * n),        # ceil(m/8) 读 + 2n 写
        "transpose_B": rb * (1 + 2 * k),        # ceil(m/8) 读 + 2k 写
        "QR": 2 * n + n * (n - 1) + 2 * n * k,  # 对角读/对角写 + A 尾列 (读+写) + B 全列 (读+写)
        "backsub": k * (1 + n),                 # 每 RHS 列: 1 读 bCol + n 次读 R 列
        "solution": 1,
        "residuals": (k * (n + 2)) if m > n else 0,
    }
    terms["total"] = sum(terms.values())
    return terms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    src = open(args.src, encoding="utf-8").read().splitlines()
    # 静态核对：每个 site 行确实含 DataCopyPad 调用（排除注释行 5/6 的说明文字）
    static = []
    for ln, sec, desc in SITES:
        line = src[ln - 1]
        ok = ("DataCopyPad(" in line) and (not line.lstrip().startswith("//"))
        static.append({"line": ln, "section": sec, "desc": desc, "line_text": line.strip(), "is_call": ok})

    cases = {}
    for (m, n, k) in [(768, 384, 1), (768, 384, 2), (768, 384, 4),
                      (768, 384, 8), (768, 384, 16), (768, 384, 64),
                      (512, 256, 4), (192, 96, 4), (128, 64, 4), (32, 16, 4)]:
        sim = simulate(m, n, k)
        cf = closed_form(m, n, k)
        sim_total = sum(sim.values())
        cases[f"m{m}_n{n}_k{k}"] = {
            "sim_total": sim_total,
            "closed_form_total": cf["total"],
            "match": sim_total == cf["total"],
            "terms": cf,
            "per_site": {str(ln): sim[ln] for ln, _, _ in SITES},
            "ns_100ns_per_call": sim_total * 100,
            "ms_100ns_per_call": sim_total * 100 / 1e6,
            "ratio_vs_2800us": (sim_total * 100 / 1e3) / 2800.0,
            "ratio_vs_316us": (sim_total * 100 / 1e3) / 316.0,
        }

    # QR 段的逐列分解校验: 每个 A 列 c 的 QR 触碰次数 = 2c+2, 加回代 k
    m, n, k = 768, 384, 4
    qr_per_col = [2 * c + 2 for c in range(n)]
    qr_check = {
        "sum_2c_plus_2": sum(qr_per_col),
        "plus_2nk_B_cols": sum(qr_per_col) + 2 * n * k,
        "equals_QR_term": sum(qr_per_col) + 2 * n * k == closed_form(m, n, k)["QR"],
        "col0": qr_per_col[0], "col383": qr_per_col[-1],
    }

    out = {
        "src": args.src,
        "static_call_sites": static,
        "static_call_site_count": sum(1 for s in static if s["is_call"]),
        "grep_c_lines": len([l for l in src if "DataCopyPad" in l and not l.lstrip().startswith("//")]),
        "g3a_768_384_4": cases["m768_n384_k4"],
        "cases": cases,
        "qr_per_column": qr_check,
        "verdict_math": {
            "total_calls": cases["m768_n384_k4"]["sim_total"],
            "lower_bound_ns_at_100ns": cases["m768_n384_k4"]["sim_total"] * 100,
            "lower_bound_ms": cases["m768_n384_k4"]["sim_total"] * 100 / 1e6,
            "target_2p8ms": 2.8,
            "exceeds_2p8ms": cases["m768_n384_k4"]["sim_total"] * 100 / 1e6 > 2.8,
            "exceeds_316us": cases["m768_n384_k4"]["sim_total"] * 100 / 1e3 > 316.0,
        },
    }
    txt = json.dumps(out, ensure_ascii=False, indent=2)
    if args.json:
        open(args.json, "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
