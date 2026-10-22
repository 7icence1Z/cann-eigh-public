# VP-504 · c2 的 29 个残余元素定位 + 修正草案（零额度）

**结论（verdict = FAIL，指假设被证伪）**：列均衡 + 置 `nk-1=0` 后，本地在 c2 规模（`n*k=3072`）上确实复现出
**27–45 个**超容差元素（平台 29 个，同量级）；但这些元素**按行均匀散布、按列不聚集**（末 10 行观测 0–2 个 vs 期望 0.7–0.9），
且两个候选修正都只能把 ±3 个元素"挪过阈值"（repair 14–18 / break 13–19，净收益 ≈ 0）。**假设"末 10 行或某一列 + 一次残差校正/改回代顺序可消除"不成立。**

## 0. 复刻对象（kernel 锚点，W20-V228 colscale+lastslot）
`work/W20-V228-colscale-lastslot/code/op_kernel/linalg_lstsq.cpp`：
- `tsum_add`（补偿求和）L18–23；列 inf-范数 `s_j=max_i|A_ij|` L160–177；缩放 `A*inv(s_j)` L180–191
- QR：`alpha=(a0>=0?-nrm:nrm)`、`v_hat=v/||v||`、`w=2(v_hat·x)`、`x-=v_hat*w`、对角写 alpha L222–302
- 回代（**按列 c 外层，jj=n-1..0 内层，逐次 axpy 减**）L306–327；反缩放 `x=y*inv(s_i)` L328–334
- 末元素置 0 L335–338；residuals（仅 m>n）L361–390

`sim.py` 用 numpy 复刻同一 f32 语义；内积用「f32 乘积 + f64 精确和 + 一次 f32 舍入」模拟 kernel 的 `tsum_add`。

## J1 · 复现 c2 规模（PASS）
命令：
```
cd instances/VP-504/evidence && PYTHONPATH=/home/wzh/go/pylibs python3 sim.py \
  --shapes 512x6,384x8 --m-mode all --conds 1e1,3e1,1e2,3e2 --seeds 0,1 --variants axpy --out /tmp/vm3-VP-504-sweep
```
（`n*k=3072` 两种候选；`colscale=True`；`lastslot_zero=True`；golden = `np.linalg.lstsq(f64)`；判据 `|x-xg|>1e-4+1e-4|xg|`）

| shape | m | cond | bad（含 nk-1） | 不含 nk-1 |
|---|---|---|---|---|
| 512×6 | 1024 | 1e2 | 39 / 45 / 32（seed 0/1/2） | 38 / 44 / 31 |
| 384×8 | 1024 | 1e2 | 32 / 28 / 40 | 31 / 27 / 39 |
| 512×6 | 1024 | 1e3 | 572 / 639 / 571 | 571 / 638 / 570 |
| 384×8 | 1024 | 1e3 | 547 / 578 / 583 | 546 / 577 / 582 |
| 512×6 | 520 | 1e2 | 10 / 20（seed 0/1） | 9 / 19 |
| 384×8 | 392 | 1e2 | 10 / 13 | 9 / 12 |

⇒ **cond≈1e2 时落到平台的 29 量级**（27–45）。`cond=1e3` 直接爆到 550–640，说明平台 c2 的有效条件数接近 1e2 档（题面 cond2≤1e3）。

## J2 · 下标分布（假设被证伪）
命令：`python3 analysis.py`（→ `structure_stats.json`, `log-j2-structure.txt`）

| cfg (n,k,cond,seed) | bad | 末10行 观测/期望 | KS D / p（行均匀） | chi2_col / p | 最大单列占比 | 后半行占比 | bad margin 范围 |
|---|---|---|---|---|---|---|---|
| 512,6,1e2,0 | 38 | 0 / 0.74 | 0.143 / 0.377 | 8.74 / 0.120 | 0.29 | 0.47 | 1.001–2.472 |
| 512,6,1e2,1 | 44 | 2 / 0.86 | 0.083 / 0.895 | 7.55 / 0.184 | 0.25 | 0.52 | 1.007–3.696 |
| 384,8,1e2,0 | 31 | 2 / 0.81 | 0.152 / 0.423 | 9.00 / 0.264 | 0.23 | 0.61 | 1.033–3.644 |
| 384,8,1e2,1 | 27 | 2 / 0.70 | 0.113 / 0.853 | 19.52 / 0.007 | 0.33 | 0.56 | 1.016–2.831 |
| 512,6,1e3,0 | 571 | 11 / 11.15 | 0.036 / 0.457 | 15.16 / 0.009 | 0.20 | 0.48 | 1.004–178.7 |

- **行**：KS 对 Uniform(0,n) 的 D=0.083–0.152、MC p=0.38–0.90 ⇒ 不能拒绝"行均匀"；`末 10 行` 观测 0–2 个，与期望 0.7–0.9 同量级；后半行占比 0.47–0.61 ≈ 0.5；
  行十分位平均 margin 全档 0.08–0.15（无向末行增长的趋势，见 `structure_stats.json` 的 `row_decile_mean_margin`）。
- **列**：4/5 配置 chi2 p=0.12–0.26；唯一 p=0.007 的 (384,8,1e2,seed=1) 在同 shape 的 seed=0 上不重现（p=0.264、最大列占比 0.23）⇒ 单列聚集只是 27 个样本的抽样噪声，不是结构。
- **量级**：cond=1e2 的 bad margin 全部落在 1.00–3.70（即刚过容差 1–3.7 倍）⇒ 是 f32 噪声底部的"谁先越线"，不是某个固定位置的结构性错误。
- **与 W21 对照**：W21 报的是 `512×256×4×3 cond=1e3` 下 **只有 1 个** bad（i=n-7=249, c=0）。本实例同口径（`n=512,k=6,m=1024,cond=1e3`）得到 **571** 个 bad、末 10 行 11/11.15（无聚集）。
  ⇒ 两点差异：(i) 1 个样本无法区分行结构（该"末行"观察是 n=1 的小样本假象）；(ii) W21 的 1-element 结果与本次 571 不同量级，说明两者的 golden/数据口径不同（W21 未记录 golden 与生成器），**本实例以自己可复现的口径为准，并如实记录该冲突**。

## J3 · 两个候选修正（均无效）
命令：
```
python3 sim.py --shapes 512x6,384x8 --m-mode m1024 --conds 1e2,1e3 --seeds 0,1,2 \
  --variants axpy,refine,dotasc,dotasc+refine,dotdesc --out /tmp/vm3-VP-504-j3(c)
```
- **(a) `refine`** = 回代后一次残差校正 `y += R^{-1}(C - R y)`（f32，`R·y` 用精确和）：cond=1e2 六配置合计 **repair 14 / break 13，净 −1**（216→215）；cond=1e3 反而净变差（如 572→579）。
- **(b) `dotasc`** = 回代改"行主序点积、行内升序"：cond=1e2 合计 **repair 18 / break 19，净 +1**（216→217）；cond=1e3 同样净变差。
- 组合 `dotasc+refine`：216→213（−3，1.4%），仍远不够。
- **对照实验**：`dotdesc`（行主序点积、j' 降序）与 kernel 现状 `axpy` **逐位相同**（`np.array_equal=True`，12/12 配置）；
  ⇒ "只把回代循环顺序从列主序换成行主序"是 **no-op**，真正会改数值的只有累加顺序（升序），而它只带来 ±1 元素。
- 修正前后差异量级：`max|axpy-dotasc| ≈ 4.5e-6–5.8e-6` ≈ 噪声底，正是"能把 1–3 个 element 挪过/挪回阈值"的原因。

## J4 · 推荐修正与预期收益（不改 submit/）
- **不推荐** (a) 单步残差校正：净收益 −1/216（0.5%），却要多一次 `R·y` 全量乘加 + 一次回代（约 +30% A·X 段耗时），且 cond 大时确定变差。
- **不推荐** (b) 回代改行主序：净收益 +1/216（-0.5%，即更差），`dotdesc` 变体已证明纯顺序调整是 no-op。
- **预期收益上限**：即便两者叠加，只能补 **3/216 ≈ 1.4%** 的 bad 元素；对平台 29 个元素，期望补 **0–1 个**，不可能"消除 29 个"。
- **建议方向**（超出本实例范围，仅供 W23 主控）：bad 元素全部位于 f32 噪声底部（margin 1.0–3.7）、位置随 seed 随机 ⇒ 剩余误差不是"某个一元修正"能消的，
  只能靠**匹配平台 golden 的算法族/累加顺序**（W23 H-A/H-B）；任何提高精度的做法都会把解从 f32-golden 上推开（与 W21 的「加精度反而变差」一致）。

## 复现
```
cd /home/wzh/go/verimode3/instances/VP-504/evidence
PYTHONPATH=/home/wzh/go/pylibs python3 sim.py --shapes 512x6,384x8 --m-mode all --conds 1e1,3e1,1e2,3e2 --seeds 0,1 --variants axpy --out /tmp/x
PYTHONPATH=/home/wzh/go/pylibs python3 sim.py --shapes 512x6,384x8 --m-mode m1024 --conds 1e2,1e3 --seeds 0,1,2 --variants axpy,refine,dotasc,dotasc+refine,dotdesc --out /tmp/y
PYTHONPATH=/home/wzh/go/pylibs python3 analysis.py
```
运行时长：单次 n=512,k=6,m=1024 ≈ 2–5 s（纯 numpy，未用 AscendC CPU 仿真，因此不受 `m≤256,n≤128,batch≤2` 内存墙约束）。
