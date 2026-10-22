# 目标卡 · VP-309

- 假设：若毒值 = C[n-1][k-1]，则不同 case 的 C 量级应与其 pr 失配程度单调相关；4 个 batch=4 case（c0/c1/c6/c8）的 C 值可以验证这一预测。
- 判据：

```
J1 复用 VP-209 的 c0/c1/c6/c8 的 C 值（已有 evidence），补充各自的总元素数与 pr。
J2 计算每个 case 的 |C/R| 与 pr 的秩相关（n=4，报告但不夸大显著性）。
J3 给出「若 C 置 0，pr 预期变化幅度」的排序，并与 VP-302 的预测表对齐。
J4 明确指出反例（若有 case 不符合单调关系），并给出可能解释（形状/容差/其他误差源）。
J5 判读：给出下一发实验的 case 选择建议（优先能区分模型的那个）。
J1-J5 全满足 → PASS。零真机额度。
本节点登记信息（写进 result.json 的 exploration 字段）：node_id=n09-cross-case，parent=n-k3-c-last。

[探索树协议 · 本波强制]
1) 结束时必须写探索卡：explore/lstsq/<node_id>.md（模板见
   /mnt/c/Users/汪子恒/.reasonix/skills/Standard_Mode_Two/templates/explore-card.md，结构化事实段 ≤500 字）。
2) result.json 必须额外包含：
   "exploration": {"node_id":"<node_id>","parent":"<parent>","status":"done|dead_end|uncertain","card":"explore/lstsq/<node_id>.md","summary":"<一句话结论>"}
3) 不要自己 append ledger（并发写会断 prev_hash 链）；主控会在收集后串行登记。
4) 死路也要落卡（三件套：结论/死因/证据指针），死路卡是最高价值产出。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：20 分钟
