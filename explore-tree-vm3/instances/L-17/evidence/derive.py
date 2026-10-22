#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L-17 criterion 1/2/3: 从 gm_count.json 生成可复核的推导文本。"""
import json

P = "/home/wzh/go/verimode3/instances/L-17/evidence/gm_count.json"
d = json.load(open(P, encoding="utf-8"))
g = d["g3a_768_384_4"]
t = g["terms"]
m, n, k = 768, 384, 4
rb = (m + 7) // 8


def f(x):
    return f"{x:,}"


lines = []
lines.append("L-17 计数公式推导（源码: submit/code/op_kernel/linalg_lstsq.cpp，348 行）")
lines.append("=" * 74)
lines.append("")
lines.append("【判据 1】计数公式（逐段，均来自源码循环结构；vtv>0 一般分支）")
lines.append("")
lines.append("令 rb = ceil(m/8) = %d（m=%d）。" % (rb, m))
lines.append("")
lines.append("1) 转置 A -> AT/AT0  (L109-132)：外层 i0 += 8 共 rb 次")
lines.append("     每次: 1 次读行块(L112) + n 次写 AT(L125) + n 次写 AT0(L126)")
lines.append("     T_A = rb*(1 + 2n) = %d*(1+2*%d) = %s" % (rb, n, f(t["transpose_A"])))
lines.append("")
lines.append("2) 转置 B -> BT/BT0  (L136-159)：同样 rb 次")
lines.append("     T_B = rb*(1 + 2k) = %d*(1+2*%d) = %s" % (rb, k, f(t["transpose_B"])))
lines.append("")
lines.append("3) Householder QR (L163-249)，j=0..n-1，每步 DataCopyPad：")
lines.append("     载入对角列 colJ            (L166)  1")
lines.append("     3a A 右侧列 c=j+1..n-1:   读(L197)+写(L210) = 2 次/列/步")
lines.append("     3b B 全部 k 列:           读(L220)+写(L233) = 2 次/列/步")
lines.append("     写回对角 alpha colJ        (L244)  1")
lines.append("     每步 = 2 + 2(n-1-j) + 2k")
lines.append("     QR = sum_j[...] = 2n + n(n-1) + 2nk")
lines.append("        = 2*%d + %d*%d + 2*%d*%d = %s" % (n, n, n - 1, n, k, f(t["QR"])))
lines.append("     [题面『QR 每列 3 次』的对应] 每个 A 列在 QR+回代中被 3 类站点触碰：")
lines.append("       3a 读 L197 / 3a 写 L210 / 回代读 L261（对角步另有 L166 读 + L244 写）;")
lines.append("       按列累加: sum_c(2c+2) = %s（QR 的 A 部分）, 再加 B 列 2nk = %s, 合 %s"
             % (f(d["qr_per_column"]["sum_2c_plus_2"]), f(2 * n * k), f(t["QR"])))
lines.append("")
lines.append("4) 回代 R X = C (L253-273)：每个 RHS 列 1 次读 bCol(L256) + n 次读 R 列(L261)")
lines.append("     T_BS = k*(1+n) = %d*(1+%d) = %s" % (k, n, f(t["backsub"])))
lines.append("")
lines.append("5) solution 一次写出 (L279): %d" % t["solution"])
lines.append("")
lines.append("6) residuals 仅 m>n (L289-327)：每 RHS 列 n 次读 AT0 列(L300) + 1 次读 BT0(L309)")
lines.append("     + 1 次写残差(L321) ⇒ T_RES = k*(n+2) = %d*(%d+2) = %s" % (k, n, f(t["residuals"])))
lines.append("")
lines.append("闭式：T(m,n,k) = rb*(1+2n) + rb*(1+2k) + [2n + n(n-1) + 2nk]")
lines.append("                 + k(n+1) + 1 + [m>n]*k(n+2)")
lines.append("")
lines.append("动态循环模拟 vs 闭式：sim_total=%s, closed_form=%s, match=%s"
             % (f(g["sim_total"]), f(g["closed_form_total"]), g["match"]))
lines.append("")
lines.append("【判据 2】代入 G3a(m=768, n=384)，k 由宿主 tiling 决定（平台未公布；")
lines.append("          L-04 实测档位用 k=4；batch 由 work≈295k=m*n*batch 反推为 1，")
lines.append("          且 op_host L44-48 在 batch=1 时只启 1 个 AIV 核 ⇒ 全部调用落在单核）")
lines.append("")
lines.append("  段           次数")
lines.append("  ------------ ----------")
for key in ["transpose_A", "transpose_B", "QR", "backsub", "solution", "residuals"]:
    lines.append("  %-12s %s" % (key, f(t[key])))
lines.append("  ------------ ----------")
lines.append("  TOTAL        %s" % f(t["total"]))
lines.append("")
lines.append("  k 敏感性（同一 m,n；k=1..64 全部 > 2.8ms）:")
for kk in [1, 2, 4, 8, 16, 64]:
    c = d["cases"]["m768_n384_k%d" % kk]
    lines.append("    k=%-2d total=%-8s  100ns/次 => %.3f ms  (x%.2f vs 2.8ms)"
                 % (kk, f(c["sim_total"]), c["ms_100ns_per_call"], c["ratio_vs_2800us"]))
lines.append("")
lines.append("【判据 3】tmax 下界（按 100 ns/次）")
lines.append("  total_calls              = %s" % f(g["sim_total"]))
lines.append("  lower_bound              = %s × 100 ns = %s ns = %.4f ms"
             % (f(g["sim_total"]), f(int(g["sim_total"] * 100)), g["ms_100ns_per_call"]))
lines.append("  目标 rank3 tmax            = 2.800 ms")
lines.append("  ratio                    = %.2f×  (>1 ⇒ 在 100ns/次 模型下 2.8ms 不可达)"
             % g["ratio_vs_2800us"])
lines.append("  G3a best_time (平台参考)  = 0.316 ms;  ratio = %.1f×  ⇒ 也远超 316us"
             % g["ratio_vs_316us"])
lines.append("")
lines.append("【边界/口径】100 ns/次 是题面给定的单次 GM 访问代价模型，不是实测 DMA 吞吐；")
lines.append("  它把 228,685 次搬运按串行发出计价。若硬件能流水/多核重叠，实际时间会低于该下界，")
lines.append("  因此本结果证明的是『在该代价模型下 2.8ms 不可达』，而非真机必然 >2.8ms。")
lines.append("")
txt = "\n".join(lines) + "\n"
open("/home/wzh/go/verimode3/instances/L-17/evidence/formula.txt", "w", encoding="utf-8").write(txt)
print(txt)
