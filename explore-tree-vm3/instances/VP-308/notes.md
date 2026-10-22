# VP-308 notes（n08-tolerance · 平台容差模型反推）

1. **怎么测的**：只读 `trial-ledger.jsonl`（104 行，md5 `b4530662...`，未写入）+ VP-209 的 `c{0,1,6,8}.json`；用 `evidence/extract_pr.py` 抽 pr 向量，用 `evidence/j2_j3.py` 做 `m/total` 网格与容差计算。零真机额度。
2. **关键突破（P-01）**：台账 L19 的 `P-01` 探针每 case 恰好命中 1 个元素 ⇒ `pr = 1/total` 直接给出 total：`c0/c6=64, c1/c7=512, c2/c8=3072, c3/c9=45, c4/c10=300, c5/c11=2400`，与任务书给的 `nk=16/128/768` × batch 完全一致。
3. **交叉验证**：`W15-V42-b3nowrite` 相对基线恰好降 `1/batch`（48/64、384/512、2304/3072）；`W15-V47-b3write1` 恰好 `+1` 个元素；104 行 pr 的网格残差 `<1e-6`。⇒ `pr = m/total` 是硬结论。
4. **容差**：VP-209 的 `|x|=|C/R|∈[1.71,167.4]`，容差 `1e-4+1e-4|x|` 只有 `[2.7e-4,1.7e-2]`，超容差 `6.3e3~9.9e3` 倍；K3 置 0 必然把该元素翻成不匹配（若原本匹配）。
5. **坑 1**：`W8-A9`（L25）的 pr 被台账手工截断到 4 位小数（`0.3333`、`0.0016`），会让网格检验误报；统计时必须排除或按 1/batch 还原。
6. **坑 2**：VP-209 的 shape 字段（`n*k*batch`）会给出 total=256/1536，与 pr 网格的 64/512 冲突；**以 pr 网格为准**，shape 只能用于 |x| 数量级。
7. **坑 3**：`W15-V61-b3lastzero` 在 c1/c6/c7/c8 上从 0 跳到 `1-1/total`（+511/+3071 个元素），远超"单点置 0"的 ±1 ⇒ 写路径 scalar touch 副作用，不能当容差反例（已写入 tolerance_model.md §4.3-4）。
8. **结论**：K3 置 0 **不必然**改变 pr——情形 A 降 1/total、情形 B 升 1/total、情形 C 不变（c11 观测 Δm=0 实证）。
9. **复现**：`python3 instances/VP-308/evidence/extract_pr.py` → `python3 instances/VP-308/evidence/j2_j3.py`（后者重写 `pr_table.json`）。
