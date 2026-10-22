# J5 · 真机判读口径（写死，提交后照此判读）

变体行为（代码事实，L87-96）：只有 blk 0 存活；对 `b=0` 连续执行 `SolveOne` 两次；
`b>=1` 的 batch 完全未写（solution/residuals 保持调用方传入的初始值）。

因此真机若按 batch 计通过率：
- 期望形态是 **只有 batch0 通过**：逐 batch 向量 = (1, 0, 0, …)；标量口径 pr ≈ 1/batch。
- 这是"写部分 batch"的预期，不是失败信号；它同时是重复调用的探针：batch0 经历了两次完整 SolveOne。

判读表：
| 真机现象 | 说明 |
|---|---|
| **pr 仍 = 1/batch**（batch0 逐元素正确，其余 batch 未写） | **重复无害**：第二次进入 SolveOne 不破坏第一次的 UB/workspace/solution 结果，状态残留假设被否证；重复次数与正确性无关。结合本地 batch=1 PASS、batch=2 bad_sol=64、batch=4 bad_sol=192（恰等于未写元素数）⇒ 基线多 batch 异常不能归因于"重复进入 SolveOne 引入状态残留"，应指向 batch>0 的地址/DMA/执行路径。 |
| **pr = 0**（连 batch0 都不对） | **存在跨调用状态残留**：第二次 SolveOne 读到了第一次就地 QR 修改后的 AT/BT 或遗留 event/TBuf 状态，破坏了结果。此时基线"单核串行多 batch"方案不安全，必须为每个 batch 重建 workspace/UB 或显式隔离，且不能把多 batch 崩溃解释为单 batch 计算问题。 |
| 出现 RE / TLE / Fail(NA)，无 pr 数值 | 两次 SolveOne 触发执行异常（历史同类为 507035 VECTOR_CORE_EXCEPTION 或重复 InitBuffer 类问题），同样判"重复不安全"；该次提交不能用于 pr 判读，需查 `_probe_<sid>.json` 的 msg。 |
| pr 介于 0 与 1/batch 之间（如 batch0 部分元素错） | 部分状态残留（例如 ubSol/ubV 只在部分路径被覆盖），按元素级 bad_sol 定位；不可判"无害"。 |

本地已给出的先验（CPU 功能仿真，非真机）：重复调用在 tikicpulib 上完全幂等，故真机若偏离上表第一行，差异只能来自真机侧的 UB 复用/DMA event 语义，而不是算法逻辑。
