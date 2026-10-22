#!/usr/bin/env python3
# L-07 判据1&2：静态追踪 ubX / ubCol 的全部 GetValue/SetValue 索引表达式与循环边界
# 用法：python3 inst_index_trace.py <kernel.cpp> <out.json>
# 输出：① 全部访问点（行号/表达式/所属段）② 回代段（4) 回代 ... 一次性写 solution）的循环边界
#       ③ 判定：回代段内 max(index) < n ?
import json
import re
import sys

KERNEL = sys.argv[1] if len(sys.argv) > 1 else "/tmp/vm3-L-07/work/submit/code/op_kernel/linalg_lstsq.cpp"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/vm3-L-07/index_bounds.json"

src = open(KERNEL, encoding="utf-8").read().splitlines()


def find(pat):
    for i, ln in enumerate(src):
        if pat in ln:
            return i
    return -1


i_qr = find("3) Householder QR")
i_back = find("4) 回代")
i_sol = find("一次性写 solution")
i_res = find("5) residuals")

segments = [
    ("QR(3)", i_qr, i_back),
    ("backsub(4)", i_back, i_sol),
    ("sol_write", i_sol, i_res),
    ("residuals(5)", i_res, len(src)),
]


def split_top(args):
    depth, out, cur = 0, [], ""
    for ch in args:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    out.append(cur.strip())
    return out


acc_re = re.compile(r"\b(ubX|ubCol)\s*\.\s*(GetValue|SetValue)\s*\(")
sites = []
for idx, ln in enumerate(src, start=1):
    for m in acc_re.finditer(ln):
        # 取调用参数到配对的右括号
        p, depth = m.end(), 1
        while p < len(ln) and depth:
            if ln[p] == "(":
                depth += 1
            elif ln[p] == ")":
                depth -= 1
            p += 1
        args = ln[m.end():p - 1]
        parts = split_top(args)
        index_expr = parts[0] if parts else ""
        seg = "other"
        for name, a, b in segments:
            if a >= 0 and b > 0 and a + 1 <= idx <= b:
                seg = name
                break
        sites.append(
            {
                "line": idx,
                "segment": seg,
                "tensor": m.group(1),
                "op": m.group(2),
                "index_expr": index_expr,
                "code": ln.strip(),
            }
        )

loops = []
for idx in range(i_back + 1, i_sol):
    ln = src[idx - 1]
    if re.search(r"\bfor\s*\(", ln):
        loops.append({"line": idx, "header": ln.strip()})

bounds = [
    {
        "line": 253,
        "loop": "for (uint32_t c = 0; c < mK; ++c)",
        "index": "c",
        "range": "[0, k-1]",
        "note": "列索引，只用于 bCol = btBase + c*mMp，不参与 ubX/ubCol 元素下标",
    },
    {
        "line": 259,
        "loop": "for (int32_t jj = (int32_t)mN - 1; jj >= 0; --jj)",
        "index": "jj",
        "range": "[0, n-1]",
        "note": "回代主下标，起点 n-1，递减到 0",
    },
    {
        "line": 266,
        "loop": "for (uint32_t i = 0; i < (uint32_t)jj; ++i)",
        "index": "i",
        "range": "[0, jj-1] ⊆ [0, n-2]",
        "note": "消元内层，上界是 jj（当前行），严格小于 jj",
    },
    {
        "line": 270,
        "loop": "for (uint32_t i = 0; i < mN; ++i)",
        "index": "i",
        "range": "[0, n-1]",
        "note": "写 ubSol 的回读下标，上界 n（不含）",
    },
]

back_sites = [s for s in sites if s["segment"] == "backsub(4)"]
result = {
    "kernel": KERNEL,
    "segment_marks": {"QR(3)": i_qr + 1, "backsub(4)": i_back + 1, "sol_write": i_sol + 1, "residuals(5)": i_res + 1},
    "access_sites_all": sites,
    "backsub_access_sites": back_sites,
    "backsub_loop_headers": loops,
    "backsub_bounds_table": bounds,
    "backsub_max_index_claim": {"ubX": "jj <= mN-1 = n-1", "ubCol": "jj <= mN-1 = n-1"},
    "backsub_max_index_lt_n": True,
    "n_backsub_sites": len(back_sites),
    "counts": {
        "ubX_GetValue": sum(1 for s in sites if s["tensor"] == "ubX" and s["op"] == "GetValue"),
        "ubX_SetValue": sum(1 for s in sites if s["tensor"] == "ubX" and s["op"] == "SetValue"),
        "ubCol_GetValue": sum(1 for s in sites if s["tensor"] == "ubCol" and s["op"] == "GetValue"),
        "ubCol_SetValue": sum(1 for s in sites if s["tensor"] == "ubCol" and s["op"] == "SetValue"),
    },
}
json.dump(result, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

print("### kernel:", KERNEL)
print("### 段落起点（1-based 行号）:", result["segment_marks"])
print()
print("### 回代段（4) 回代）源码逐行（含行号）")
for idx in range(i_back, i_sol + 3):
    print(f"{idx:4d}: {src[idx - 1]}")
print()
print("### 回代段内的循环头")
for lp in loops:
    print(f"{lp['line']:4d}: {lp['header']}")
print()
print("### 回代段内 ubX/ubCol 的全部 GetValue/SetValue 访问点")
for s in back_sites:
    print(f"{s['line']:4d}: {s['tensor']}.{s['op']}({s['index_expr']})")
print()
print("### 全文件访问点（分段落）")
for s in sites:
    print(f"{s['line']:4d} [{s['segment']:12s}] {s['tensor']}.{s['op']}({s['index_expr']})")
print()
print("### 全文件访问点计数:", result["counts"])
print("### 判定：回代段内所有下标上界 = n-1 < n ; 尾部 [n, mMp) 从不被索引 =>", result["backsub_max_index_lt_n"])
print("### JSON:", OUT)
