# 目标卡 · VP-04

- 假设：6 个 reasonix run + 6 个 critic_pool 并存可控制在 7GB available 内
- 判据：

```
峰值 RSS < 7GB；无 OOM kill（dmesg 无 oom）；swap 使用 < 1GB
若超限 → 降并发行数（每降 1 实例，峰值应线性下降）

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：40 分钟
