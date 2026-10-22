# 目标卡 · VP-308

- 假设：平台 pr 是「匹配元素数/总数」，容差为 1e-4+1e-4*|x|；用 12 case 的 pr 历史值可反推每个 case 的形状与容差边界，从而判断 K3 是否会必然判 0。
- 判据：

```
J1 从 trial-ledger.jsonl 提取 W16/W17 的 pr 向量（至少 3 组不同变体），按 pr = m/total 反解 total 与匹配数。
J2 结合已知形状（c0/c6 nk=16、c1 nk=128、c8 nk=768），给出每个 case 的 total 与 pr 的最小单位（1/total）。
J3 用 VP-209 的 C 量级推算：C 置 0 后 x 的变化是否超过容差 → 预测 pr 是否变化。
J4 输出容差模型文档（含不确定项），并回答「K3 置 0 是否一定会改变 pr」。
J5 判读：给出会否证该模型的观测（若真机 pr 不变）。
J1-J5 全满足 → PASS。零真机额度。
本节点登记信息（写进 result.json 的 exploration 字段）：node_id=n08-tolerance，parent=n-k3-c-last。

[探索树协议 · 本波强制]
1) 结束时必须写探索卡：explore/lstsq/<node_id>.md（模板见
   /mnt/c/Users/汪子恒/.reasonix/skills/Standard_Mode_Two/templates/explore-card.md，结构化事实段 ≤500 字）。
2) result.json 必须额外包含：
   "exploration": {"node_id":"<node_id>","parent":"<parent>","status":"done|dead_end|uncertain","card":"explore/lstsq/<node_id>.md","summary":"<一句话结论>"}
3) 不要自己 append ledger（并发写会断 prev_hash 链）；主控会在收集后串行登记。
4) 死路也要落卡（三件套：结论/死因/证据指针），死路卡是最高价值产出。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：25 分钟
