#!/usr/bin/env python3
# [W33 / VP-608 / B3] 判据3：验证 diff 只落在「列均衡（段0/段1b + ubS 双字缓冲 + 双字倒数 helper）」与「回代缩放（段4）」。
# 用法： python3 05-diff-scope.py <BASE_CODE> <VAR_CODE>
# 判定：
#   1) 全树 diff 只涉及 op_kernel/linalg_lstsq.cpp（文件级）
#   2) patch 的每个 hunk 新行区间必须落在允许区（helper 区 / tS 分配行 / 段0 / 段1b / 段4）
#   3) 明确检查 段1(转置A) / 段2(转置B) / 段3(QR) / 段5(residuals) 区间内 diff 行数 = 0
import difflib
import os
import subprocess
import sys

base, var = sys.argv[1], sys.argv[2]
bf = os.path.join(base, "op_kernel", "linalg_lstsq.cpp")
vf = os.path.join(var, "op_kernel", "linalg_lstsq.cpp")

# --- 1) 全树文件级 diff
r = subprocess.run(["diff", "-rq", base, var], capture_output=True, text=True)
tree_diff = [ln for ln in r.stdout.splitlines() if ln.strip()]
print("[tree] diff -rq 输出行数 =", len(tree_diff))
for ln in tree_diff:
    print("  ", ln)
only_one = len(tree_diff) == 1 and "linalg_lstsq.cpp" in tree_diff[0]

# --- 2) 语义区间（新文件行号，1-based）
new = open(vf, encoding="utf-8").read().splitlines()


def find(marker):
    for i, ln in enumerate(new):
        if marker in ln:
            return i + 1
    raise SystemExit(f"[error] marker not found: {marker!r}")


m_sec0 = find("---------- 0) W17-V76")
m_sec1 = find("---------- 1) 转置 A -> AT")
m_sec1b = find("---------- 1b)")
m_sec2 = find("---------- 2) 转置 B -> BT")
m_sec3 = find("---------- 3) Householder QR")
m_sec4 = find("---------- 4) 回代")
m_sec5 = find("---------- 5) residuals")
m_ts = find("pipe.InitBuffer(tS,")
m_dl = find("// [W29-V707] LAPACK dlapy2")
# 允许区（含注释行外扩 12 行以容纳段内注释）
allowed = [
    ("helper 区（双字倒数/位掩码 helper，段1b+段4 共用）", 1, m_dl - 1),
    ("ubS 双字缓冲分配（tS InitBuffer，列均衡）", m_ts - 2, m_ts + 1),
    ("段0 列 inf-范数 hi/lo", m_sec0 - 3, m_sec1 - 1),
    ("段1b 列均衡缩放（AT *= invS）", m_sec1b - 3, m_sec2 - 1),
    ("段4 回代缩放（sol *= invS）", m_sec4 - 3, m_sec5 - 1),
]
forbidden = [
    ("段1 转置 A->AT", m_sec1, m_sec1b - 4),
    ("段2 转置 B->BT", m_sec2, m_sec3 - 1),
    ("段3 Householder QR", m_sec3, m_sec4 - 4),
    ("段5 residuals", m_sec5, len(new)),
]

# --- 3) 解析 patch hunk
b = open(bf, encoding="utf-8").read().splitlines()
v = new
diff = list(difflib.unified_diff(b, v, fromfile="BASE", tofile="VAR", lineterm="", n=3))
hunks = []
cur = None
for ln in diff:
    if ln.startswith("@@"):
        import re
        m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", ln)
        cur = {"new_start": int(m.group(3)), "new_len": int(m.group(4) or 1), "lines": 0,
               "header": ln.split("@@")[2].strip()}
        hunks.append(cur)
    elif cur is not None and (ln.startswith("+") or ln.startswith("-")) and not ln.startswith("+++") \
            and not ln.startswith("---"):
        cur["lines"] += 1

print(f"[hunks] 数量 = {len(hunks)}")
ok = only_one
touched_forbidden = 0
for i, h in enumerate(hunks, 1):
    lo, hi = h["new_start"], h["new_start"] + max(h["new_len"], 1) - 1
    hit = [name for name, a, z in allowed if not (hi < a or lo > z)]
    bad = [name for name, a, z in forbidden if not (hi < a or lo > z)]
    print(f"  H{i}: 新行 [{lo},{hi}] 改行 {h['lines']:>2} 归属={hit or 'NONE'} 违规={bad or '-'}  {h['header'][:40]}")
    if not hit or bad:
        ok = False
    touched_forbidden += len(bad)

# --- 4) 关键实现点
txt = "\n".join(v)
checks = {
    "位掩码判定式 (bits & 0x7F800000U) == 0x7F800000U 出现 1 处": txt.count("(cv.u & 0x7F800000U) == 0x7F800000U"),
    "f32_nonfinite 定义 1 处": txt.count("__aicore__ inline bool f32_nonfinite(float x)"),
    "f32_nonfinite 调用 2 处（段1b+段4）": txt.count("if (f32_nonfinite(sj))") + txt.count("if (f32_nonfinite(si))"),
    "非有限取 1.0f 赋值 2 处": txt.count("inv = 1.0f;") + txt.count("invS = 1.0f;"),
    "tinv2 定义 1 处": txt.count("__aicore__ inline void tinv2("),
    "tinv2 调用 2 处": txt.count("tinv2(sj, sjLo") + txt.count("tinv2(si, siLo"),
    "ubS 低字索引 (mN + c) 出现": txt.count("ubS.SetValue((uint64_t)(mN + c)") + txt.count("ubS.GetValue((uint64_t)(mN + c)"),
    "ubS 低字索引 (mN + i) 出现": txt.count("ubS.GetValue((uint64_t)(mN + i))"),
}
for k, n in checks.items():
    print(f"[impl] {k}: {n}")
impl_ok = (checks["位掩码判定式 (bits & 0x7F800000U) == 0x7F800000U 出现 1 处"] == 1 and checks["f32_nonfinite 定义 1 处"] == 1
           and checks["f32_nonfinite 调用 2 处（段1b+段4）"] == 2 and checks["非有限取 1.0f 赋值 2 处"] == 2
           and checks["tinv2 定义 1 处"] == 1 and checks["tinv2 调用 2 处"] == 2
           and checks["ubS 低字索引 (mN + c) 出现"] == 3 and checks["ubS 低字索引 (mN + i) 出现"] == 1)

print()
print("[J3] diff 局限两段 =", "PASS" if (ok and impl_ok) else "FAIL",
      f"(文件级唯一={only_one}, 违规段 hunk={touched_forbidden}, impl={impl_ok})")
sys.exit(0 if (ok and impl_ok) else 1)
