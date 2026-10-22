# W27-V633-hybrid — 分段 two-float 向量化（WIP，本地已知 bug）

> 目标：在 V630（−82.5% time、pr 0.9718）基础上把 pr 修回 ≥0.9919。

## 做法

`mA>=64` 时按 64 元素分组：组内 `Mul + ReduceSum`（树形，误差 O(64)），组间 `tsum_add`（two-float 补偿）。

## 本地状态：**FAIL（solution 全 0）**

```
m=64 n=64 k=2 b=1 → got[0..3] = 0 0 0 0（bad_sol=128）
m=16 n=16 k=1 b=1 → 正常（走标量分支）
```

判别：`ubV[base]` 的切片语义或组内 `SetFlag/WaitFlag` 事件复用导致向量结果未落库。
修法二选一：
1. 查 `LocalTensor::operator[]` 的切片契约（须返回带正确 PhyAddr 偏移的子 tensor）；
2. 改用 `DataCopy(ubMul, ubV[base], len)` 显式搬组，再 `Mul`（多一次 UB→UB 拷贝，仍比标量快）。

未提交平台。
