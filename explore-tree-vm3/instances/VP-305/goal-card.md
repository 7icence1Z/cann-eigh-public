# 目标卡 · VP-305

- 假设：W17 的 pivoting 在 harness 上退化为恒等（nswap=0）是因为 MakeMatrix 列范数单调；在列范数非单调的病态矩阵上，pivoting 会改变 C 的最后一列并降低其误差。
- 判据：

```
J1 构造至少 3 组合成矩阵：列范数严格递增、随机缩放 1e-6..1e6、近奇异（cond 1e8），并用 f32 复刻跑「无 pivoting / 有 pivoting」两版。
J2 输出每组的 nswap 次数（必须 >0，证明 pivoting 真的触发）。
J3 输出 C[n-1][k-1] 的相对误差（两版对比）与 sol_worst_rel。
J4 结论必须回答：pivoting 是否改变 C 的最后一列；若改变，改善倍数是多少。
J5 判读：给出「W19 是否值得发 1 发 V73」的明确建议（含预算）。
J1-J5 全满足 → PASS。零真机额度。
本节点登记信息（写进 result.json 的 exploration 字段）：node_id=n05-pivot-static，parent=n-qr-err。

[探索树协议 · 本波强制]
1) 结束时必须写探索卡：explore/lstsq/<node_id>.md（模板见
   /mnt/c/Users/汪子恒/.reasonix/skills/Standard_Mode_Two/templates/explore-card.md，结构化事实段 ≤500 字）。
2) result.json 必须额外包含：
   "exploration": {"node_id":"<node_id>","parent":"<parent>","status":"done|dead_end|uncertain","card":"explore/lstsq/<node_id>.md","summary":"<一句话结论>"}
3) 不要自己 append ledger（并发写会断 prev_hash 链）；主控会在收集后串行登记。
4) 死路也要落卡（三件套：结论/死因/证据指针），死路卡是最高价值产出。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：30 分钟
