# 目标卡 · VP-307

- 假设：C[n-1][k-1] 的误差不是均匀累积，而是在某个 j（某个 Householder 步）被一次放大；定位该步可把修复从「全局补偿」缩小到「单步保护」。
- 判据：

```
J1 用 f32 复刻（VP-206 replica）逐步记录 C 最后一列在 j=0..n-1 的相对误差（每步与 f64 参考比）。
J2 输出误差随 j 的曲线（至少 n=64、n=128 两形状），标出最大跃变步 j*。
J3 判定 j* 处的机制（v_hat 归一化、w 量级、c 的量级），给出数值证据。
J4 若误差均匀累积（无跃变），必须明确说「单步保护不可行」，并给替代建议。
J5 判读：给出 n0x 实验建议（若 j* 明确，则设计单步 two-float 变体，预算 1 发）。
J1-J5 全满足 → PASS。零真机额度。
本节点登记信息（写进 result.json 的 exploration 字段）：node_id=n07-c-pollution，parent=n-k3-c-last。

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
