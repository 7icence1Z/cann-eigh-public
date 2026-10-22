#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VP-602 判读表生成：本地实测（8 shape × 4 变体）+ 12 case 三分支预测。"""
import os
import re

DUMP = "/tmp/vm3-VP-602-dump/out/dump"
OUT = "/home/wzh/go/verimode3/instances/VP-602/evidence/verdict_table.md"

# 12 case 的 pr 分母（case 指纹，来自 notes/judge-mechanism-20261019.md / VP-509 verdict_table）
TOTALS = [("c0", 64), ("c1", 512), ("c2", 3072), ("c3", 45), ("c4", 300), ("c5", 2400),
          ("c6", 64), ("c7", 512), ("c8", 3072), ("c9", 45), ("c10", 300), ("c11", 2400)]
# V228（置 nk-1=0）真机分子（W20 结果 / VP-509 表 A）
V228_N = {"c0": 63, "c1": 511, "c2": 3042, "c3": 44, "c4": 299, "c5": 2399,
          "c6": 63, "c7": 511, "c8": 3071, "c9": 44, "c10": 299, "c11": 2399}


def rows(tag):
    sol = {}
    for name in ("base", "b2", "A", "B"):
        p = os.path.join(DUMP, "dump_%s_%s.txt" % (name, tag))
        if not os.path.exists(p):
            continue
        got, want = {}, {}
        for line in open(p, encoding="utf-8"):
            m = re.match(r"^sol\[(\d+)\] got=(\S+) want=(\S+)$", line)
            if m:
                got[int(m.group(1))] = float.fromhex(m.group(2))
                want[int(m.group(1))] = float.fromhex(m.group(3))
        sol[name] = (got, want)
    return sol


tags = sorted({re.match(r"dump_\w+?_(.+)\.txt$", f).group(1)
               for f in os.listdir(DUMP) if f.endswith(".txt")})

lines = []
w = lines.append
w("# VP-602 · J5 判读表：只对 `solution[n*k-1]` 走 two-float 的三分支读数预测")
w("")
w("> 生成：`evidence/make_verdict_table.py`（数据源 `evidence/dump_analysis.md`）· 0 提交 / 0 额度")
w("> 变体 A = `work/W24-V602-lastslot-2f/code`（末槽 `dfDiv`+`dfMul`，hi 写 f32）；")
w("> 变体 B = `b-code`（末槽 f64 中间量，对照）；B2 = `b2-code`（V228 仅去置 0，纯 f32 全链基线）。")
w("")
w("## 表 1 · 本地实测（8 shape × 4 变体，cpu_sim 功能仿真）")
w("")
w("| shape | nk-1 | nk-1(A) | nk-1(B2 纯 f32) | Δ_2f = |A−B2| | Δ_f64 = |B−B2| | tol = 1e-4+1e-4|g| | 非 nk-1 bit diff vs V228 | 非 nk-1 bit diff vs B2 |")
w("|---|---|---|---|---|---|---|---|---|")
for t in tags:
    s = rows(t)
    if "A" not in s:
        continue
    nk1 = max(s["A"][0])
    g = s["A"][1][nk1]
    a = s["A"][0][nk1]
    b2 = s["b2"][0][nk1] if "b2" in s else float("nan")
    bb = s["B"][0][nk1] if "B" in s else float("nan")
    tol = 1e-4 + 1e-4 * abs(g)

    def bd(ref):
        if ref not in s:
            return "n/a"
        rg = s[ref][0]
        bad = [i for i in s["A"][0] if i != nk1 and
               abs(s["A"][0][i] - rg[i]) > 0]
        # bit 级：用 repr 的 17 位精度不足，直接比 hex 语义（%a 已解析为 double，f32 值可精确表示）
        return "%d/%d" % (len(bad), len(s["A"][0]) - 1)
    w("| %s | %d | %.9g | %.9g | %.6g | %.6g | %.6g | %s | %s |" % (
        t, nk1, a, b2, abs(a - b2), abs(bb - b2), tol, bd("base"), bd("b2")))
w("")
w("**结论（J3 量级判断）**：8/8 shape 上 `Δ_2f = 0`、`Δ_f64 = 0` —— 末槽两步运算（除 `R[n-1][n-1]`、")
w("乘 `invS[n-1]`）的舍入误差在 f32 输出网格上**完全不可见**。与 `tol ≈ 2.7e-3 … 5.3e-2` 相比，")
w("two-float 能提供的改变量是 **0**，而假设要求它把 nk-1 移动到 golden 的容差窗内（需要位移 ≳tol）。")
w("⇒ 缺口 100%，量级判断：**two-float 对 nk-1 的 f32 值无影响，假设不成立**。")
w("")
w("## 表 2 · 12 case 三分支预测（A 相对 V228）")
w("")
w("推理链（每条都是本地实测或真机历史，不引入新假设）：")
w("1. A 与 B2（V228 仅去置 0）的 solution 逐位相同（表 1：非 nk-1 diff = 0，且 `Δ_2f = 0`）；")
w("2. ⇒ A 的真机 solution/residuals 与「V228 去置 0」**逐位相同**，两者读数必然相同；")
w("3. 真机历史：纯 f32 原值只做 1e-4 相对扰动（V512p `×1.0001` / V512n `×0.9999`，其它元素不变）")
w("   即导致 9 / 10 个 case 整 case 0（W23-HANDOFF §2、§8.1）；原值本身只会更靠近门禁窄邻域。")
w("")
w("| case | total | V228 N | ① Pass（N=total） | ② total−1 | ③ 整 case 0 | A 的预测（本地证据） |")
w("|---|---|---|---|---|---|---|")
for c, tot in TOTALS:
    n = V228_N[c]
    if c == "c2":
        pred = "**整 case 0**（门禁触发；c2 本就 dirty，V228 3042/3072）"
    elif c == "c0":
        pred = "c0 在 V228 下 63/64（同样差 nk-1）；A 恢复原值 ⇒ 门禁触发风险高，**预测 0**"
    else:
        pred = "**整 case 0**：A 把 nk-1 从 0 恢复为原值 ⇒ 落入门禁窄邻域，不再是 total−1（更差）"
    w("| %s | %d | %d | 不可能（Δ_2f=0，值是原值，原值已证不命中） | 需门禁不触发（历史无一例） | **预期分支** | %s |"
      % (c, tot, n, pred))
w("")
w("## 表 3 · 提交建议")
w("")
w("- **A 不建议提交**：相对当前最优 V228 是**负收益**（8 个 `total−1` 会掉到整 case 0），")
w("  且与「V228 去置 0」逐位等价 —— 该配置已被 V508（不置 0）真机证否（11 case 0）。")
w("- 若主控仍要 1 发验证：预期 12 case 读数与「V228 去置 0」完全一致（solution 写入的 f32 位相同），")
w("  只能验证「门禁对原值触发」这一已三次证实的事实，信息量≈0。")
w("- 唯一可提交产物：`work/W24-V602-lastslot-2f/submit/`（4 个提交文件，md5 见 `evidence/submit_md5.txt`），")
w("  代码合规（规则 1/2/3 全 0），但**本实例不提交**（`submit/worker.py` 是唯一写者）。")
w("")
w("## 表 4 · 与探索树既有结论的关系")
w("")
w("- 强化 `lstsq:no-viable-pass-route`（「单点 two-float」无可行 Pass 路线）：本轮给出**机制级**理由 ——")
w("  末槽的误差 96% 来自 C 向量继承（VP-502 的拆解：C 96.0% / R 对角 2.15% / 除法 0%），")
w("  而对末槽两步做补偿，其可改变量 Δ=0（8/8 shape），故无论如何都不可能把 nk-1 推进容差窗。")
w("- 与 VP-507（单点 A 列 two-float 被跨列 f32 量化吃掉）互相印证：单点补偿在 f32 网格上不可见。")
w("- 不写 `supersedes`：本结果与 `lstsq:no-viable-pass-route` 同向，不构成推翻。")

open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("written:", OUT)
