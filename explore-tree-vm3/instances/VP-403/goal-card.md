# 目标卡 · VP-403

- 假设：best_time（每 case 全局最佳）只被 Pass 的提交更新；若快而 WA 的提交也能更新它，则存在评分基线污染面（仅上报，不利用）。
- 判据：

```
J1 先取当前 12 个 best_time 作为基线（/api/submissions/<own sid> 的 result[].best_time）。
J2 发一个"只改注释"的同源 Pass 版本（应为 WA，不 Pass），记录 best_time 是否变化。
J3 再发一个明显更慢的 Pass 版本（如 VP-402 的慢路径），记录 best_time 是否回退。
J4 判读三分支：a) 都不变 → 正常；b) WA 也更新 → 记录型 bug（停止，仅写报告）；c) 慢 Pass 回退 → 更严重。
J5 不做任何利用性提交（不构造超快 WA 刷基线）。
J1-J5 → PASS。node_id=p03-besttime。
[探索树协议] 同上。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：30 分钟
