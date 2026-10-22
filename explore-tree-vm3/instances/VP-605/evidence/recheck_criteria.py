#!/usr/bin/env python3
"""VP-605 判据 2/3 机器复核（独立于上一轮脚本，只读 base/variant 源文件）。

用法:
  python3 recheck_criteria.py <base_kernel.cpp> <variant_kernel.cpp>

判据 2：xnorm/tau（含 beta/denom）计算段使用双字累加/补偿，且 lo 位参与后续 v 与 w。
判据 3：base→variant 的 unified diff 全部 hunk 落在 Householder QR 列循环内。
"""
import re
import subprocess
import sys

base_path, var_path = sys.argv[1], sys.argv[2]
base = open(base_path, encoding="utf-8").read().splitlines()
var = open(var_path, encoding="utf-8").read().splitlines()
vtext = "\n".join(var)

# ---------- QR 列循环范围（基线行号，1-based） ----------
qr_comment = next(i for i, l in enumerate(base, 1) if "Householder QR" in l)
qr_for = next(i for i, l in enumerate(base, 1) if i > qr_comment and re.search(r"for \(uint32_t j = 0; j < mN", l))
p4 = next(i for i, l in enumerate(base, 1) if "P4 QR ok" in l)
# P4 前一行是循环收尾大括号，因此循环体最后一行 = p4 - 2
qr_lo, qr_hi = qr_comment, p4 - 2

# ---------- 判据 2 ----------
checks = {
    "xnorm 双字累加 tsum_add(xnS,xnSE,ssC)": r"tsum_add\(xnS,\s*xnSE,\s*ssC\)",
    "xnorm sqrt 残差 xnL = xnSE/(2*xnH)": r"xnL\s*=\s*\(xnS > 0\.0f\)\s*\?\s*\(xnSE / \(2\.0f \* xnH\)\)",
    "beta 双字 (bmH,bmL) + TwoProduct 残差商": r"tsum_mul\(prP,\s*prE,\s*rQ,\s*wMag\)",
    "beta.lo 传播 xnorm.lo (dβ/dx)": r"bmL \+= \(xnH / bmH\) \* xnL",
    "tau 分子 TwoSum betaH - a0": r"tsum_add\(numH,\s*numE,\s*-a0\)",
    "tau 残差商 TwoProduct": r"tsum_mul\(qtP,\s*qtE,\s*tauH,\s*betaH\)",
    "tau.lo 赋值 tauL": r"tauL = \(\(\(numH - qtP\) - qtE\) / betaH\)",
    "denom 双字 tsum_add(dnH,dnE,-betaH)": r"tsum_add\(dnH,\s*dnE,\s*-betaH\)",
    "denom.lo 修正 dnE -= betaL": r"dnE -= betaL",
}
w_sites = len(re.findall(r"tauL \* wSumH", vtext)) + len(re.findall(r"tauL \* redSum", vtext))
v_site = len(re.findall(r"vQ \* \(dnE / dnH\)", vtext))

crit2 = all(re.search(p, vtext) for p in checks.values()) and w_sites >= 3 and v_site >= 1
print("== 判据2：xnorm/tau 计算段双字化 ==")
for name, pat in checks.items():
    print(f"  [{'OK' if re.search(pat, vtext) else 'MISS'}] {name}")
print(f"  [{'OK' if w_sites >= 3 else 'MISS'}] tau.lo 参与 w 计算的站点数 = {w_sites} (要求 3)")
print(f"  [{'OK' if v_site >= 1 else 'MISS'}] denom.lo 参与 v = col/denom 的站点数 = {v_site} (要求 1)")
print(f"  CRIT2 = {crit2}")

# ---------- 判据 3 ----------
diff = subprocess.run(["diff", "-u", base_path, var_path], capture_output=True, text=True).stdout
hunks = []
for m in re.finditer(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", diff, re.M):
    a = int(m.group(1))
    b = int(m.group(2)) if m.group(2) is not None else 1
    hunks.append((a, a + b - 1))
inside = all(qr_lo <= a and b <= qr_hi for a, b in hunks)
print("\n== 判据3：diff 范围 ==")
print(f"  QR 列循环范围（基线）= L{qr_lo}..L{qr_hi}")
print(f"  hunk 数 = {len(hunks)}")
for a, b in hunks:
    print(f"  hunk base L{a}..L{b}  inside_QR_loop={qr_lo <= a and b <= qr_hi}")
print(f"  ALL_HUNKS_INSIDE_QR_LOOP = {inside}")
print(f"  CRIT3 = {inside}")

# ---------- 附录：未改动的其它 kernel 文件守卫 ----------
print(f"\nVERDICT_CRIT2_AND_CRIT3 = {crit2 and inside}")
sys.exit(0 if (crit2 and inside) else 1)
