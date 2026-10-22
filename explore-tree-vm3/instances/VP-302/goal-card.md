# 目标卡 · VP-302

- 假设：若把 C[n-1][k-1] 置 0，12 个 case 的 pr 会按「匹配元素数/总数」精确变化；离线可算出预测表，用于判定 VP-301/303 的真机结果。
- 判据：

```
J1 复用 f32 逐位复刻（VP-206/209 的 replica；若无则重建并先证明与 CPU 仿真逐位一致）。
J2 对 c0/c1/c6/c8 四个形状（batch=4）分别算出：C[n-1][k-1] 置 0 前后，解向量 x 的变化元素数与相对误差。
J3 按平台口径（pr = 匹配元素 / 总元素，容差 1e-4+1e-4*|x|）给出每个 case 的预测 pr（置 0 前后各一列）。
J4 给出 12 个 case 的完整预测表（未知形状的 case 标 UNKNOWN，不猜）。
J5 判读：明确指出「若真机 c6/c8 pr 跳到 >=0.98 ⇒ K3 确认」，并列出会否证该预测的观测组合。
J1-J5 全满足 → PASS。零真机额度。
本节点登记信息（写进 result.json 的 exploration 字段）：node_id=n02-c-zero-predict，parent=n-k3-c-last。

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
