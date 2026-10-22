# 目标卡 · VP-07

- 假设：6 个 campaign.db 并行运行互不干扰
- 判据：

```
6 库各跑 init→transition→status：
  每库 journal 只含本 campaign 记录（跨库记录数 == 0）
  status 的 state 与各库自身迁移序列一致

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：20 分钟
