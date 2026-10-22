# VP-209 notes（毒值数值机制候选枚举）

1. **怎么测的**：只读 `work/W16-V70-normV/code` 与 `trial-ledger.jsonl`。用 `evidence/cand_dump.cpp`（VP-206 `replica.cpp` 的逐位算术序 + 候选量采集）在 c0/c1/c6/c8 四形状 batch=4 上复刻 b3；CPU-sim dump 由 `/tmp/vm3-VP-206-dump/run_dump.sh` 生成（c0/c1/c6），c8 因 CPU-sim ~550s 改用 `gen_inputs`×4 生成输入后纯复刻。
2. **保真锚点**：c0 b3 最后元素 `-76.6981277` (`0xc2996571`) 与 VP-207 记录的 CPU-sim 值逐位一致；c0/c1/c6 复刻解与官方 harness `sol.f32` 逐位一致。
3. **形状来源**：W14-P0A §四 time 反解 + 启动与 testcase 探测 §五（G1 32×16 / G2a 192×96 / G3a 768×384），并用 V61 pr 分数反解分母交叉验证（c1 1533/1536、c8 6142/6144）。平台不直接暴露 shape，此为推断值，已在 `candidates.json` 标注。
4. **W16 画像**：台账 L92/L93 显示 V61（最后元素写 0）与 V62（写 1.0）的 6 个抽样 pr **完全相同**；L89/90/94/97/98 显示 Inf/NaN、denormal、>1e3、>8.4e6 四类清理全部无效 ⇒ 毒值是有限正常指数、|v|≤1e3 的 float。
5. **判读**：7 个候选中 K3（C[n-1][k-1]）唯一通过；`x_lastlast/C_lastlast = 1/R_nn` 四形状相对误差 ≤5e-8；K1/K2 恒 ±0.01/±100 无 case 自由度；K5 相对量 1e-9；K6 不在回代通路；K7 是输入统计量。排除 5 个，最优先 K3 → VP-211（1 发，回代前把 C 最后分量写 0 并打印 bits）。
6. **坑 1**：c8 的 CPU-sim 太慢（按 c1 的 8.6s×64 估 ~550s），改用 `gen_inputs` 逐批 seed；这不是 harness 的连续 RNG 流，已作为 documented deviation 写入 candidates.json。
7. **坑 2**：`R[n-1][n-1]` 在 cond=100 的数据生成器下恒为 ±1e-2（最后一列被缩放 10^-2），因此"R 对角元毒化"类假设在同 shape 内天然不可判别——这是 K1/K2 被排除的结构性原因，不是数值噪声。
8. **复现**：见 `evidence/candidates.md` §6（run_dump.sh ×3 + gen_c8.sh + cand_dump ×4 + summarize.py）。
9. 本实例零真机额度，未调用任何提交脚本/接口；所有写操作限于 `instances/VP-209/` 与 `/tmp/vm3-VP-209-*`。
