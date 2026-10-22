# 目标卡 · VP-09

- 假设：kill -9 后 get-state 可续跑且不重复提交
- 判据：

```
在 ADJUDICATE 节点前 kill -9 → 重启：
  get-state 恢复到最近节点
  已 enqueue 的提交 sha256 重复数 == 0

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：60 分钟
