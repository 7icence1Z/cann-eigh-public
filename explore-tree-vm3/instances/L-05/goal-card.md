# 目标卡 · L-05

- 假设：Re<8 时 ubT 按 Rt=alignUp8(Re) 排布而 DataCopyPad 源用 c*Rt，导致列错位或越界
- 判据：

```
1) 列表 Re=1..8 的 Rt 与 c*Rt+r 上界
2) 与 InitBuffer(alignUp8(R)*mN) 比较，给出是否越界
3) 用 m=33（最后一块 Re=1）仿真，与 m=32 结果对比 solution 最大误差

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：25 分钟
