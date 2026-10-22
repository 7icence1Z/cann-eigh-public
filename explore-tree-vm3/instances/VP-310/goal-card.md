# 目标卡 · VP-310

- 假设：在共享账号额度（约 47 发，题目配额 50/日）下，只需 3 发即可判定 K3 并决定后续路线；应把预算集中在「能一次区分多个假设」的实验上。
- 判据：

```
J1 汇总 W17/W18/W19 的节点状态，输出探索树快照（存活/死路/未决）。
J2 给出 ≤3 发的试错序列：每发的 node_id、判读分支、若失败后的下一发（决策树）。
J3 计算每发的 EIG（能区分几种原因），并证明排序合理。
J4 明确「哪些节点不发」（如 V78 reorth、V74 iterrefine 已死）。
J5 给出停止条件：连续 2 发零信息 ⇒ 转本地复刻/换路线。
J1-J5 全满足 → PASS。零真机额度。
本节点登记信息（写进 result.json 的 exploration 字段）：node_id=n10-budget，parent=root。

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
