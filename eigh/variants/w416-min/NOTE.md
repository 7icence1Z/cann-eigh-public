# w416-min — w386 + 对齐/单 lane/屏障三重加固（逐位相同，167 259 B）

**用途**：若新机器因硬件准入更严而 `Runtime Error`，这是对症的一发。算术**逐位不变**。

## 改动三类（各有 constexpr 开关）
1. `kEnforceAlignedVec`：11 处向量基址强制 8 float（32 B）对齐（如 `M1DTridiagBulkF32` 的 `tile[r*n]`、`Axpy(u=vectors[n])`）；
2. `kNoOneLaneVec`：5 处 count 可能为 1 的向量操作改为逐 lane 标量（`M1DDlaed3` `kk=k-c0`、`M1DBacktransformGmVec` `w=min(W,n-j0)`）；
3. `kFullBarrierPad`：23 处 `DataCopyPad` 前后加 `PipeBarrier<PIPE_ALL>`（共 45 个）。

依据：厂商 cheevj 源码警告“未对齐地址上的 1-lane 向量操作在 C220 上 fault”，且其所有 `DataCopyPad` 均用 `PipeBarrier<PIPE_ALL>` 包裹。

## 等价性
与 `work/w386/pkg` 逐位相同：27/27 `max|dV|=max|dW|=0`；18/18 输出二进制相同（blocks=40 亦然）；presubmit PASS（12/12 + 8/12）。

## 注意
审计结论：n=50 执行**零条**向量指令，n=15/16 只有 6 条 `Axpy`（常量 16-float 步长、count 15/16）⇒ 对齐与单 lane 两类**无法解释**这些形状的失败；
三类中唯一在所有 12 条路径都生效的是**屏障**（F3）。
