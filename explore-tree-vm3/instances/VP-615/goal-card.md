# 目标卡 · VP-615

- 假设：n>128 的 12/12 Fail 不是时间墙，而是内核崩溃导致 profiler 文件缺失；用可调标量循环 K 步编码（VP-605 的设计）在同一次提交内反解平台单 case 可容忍时长。
- 判据：

```
J1 从 work/W24-V605-sideband/（或 lstsq 的 W17 侧信道实现）取 K 步编码法，移植到 eigh 的 n=16 小 case（改 K 不改变数值）。
J2 产出 3 档 K（短/中/长，预测 60s/200s/320s），编译 rc=0，本地 time 与 K 线性（给斜率 ns/步）。
J3 产 submit-candidate（3 档合并为 1 个变体：不同 case 用不同 K，或按 testcase 分组编码）。
J4 给判读表：若长档 case Fail 而中档 Pass → 墙在 200-320s；若全 Pass → 墙 >320s（则 12/12 Fail 另有原因）。
node_id=w25-e10-wallprobe。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：50 分钟
