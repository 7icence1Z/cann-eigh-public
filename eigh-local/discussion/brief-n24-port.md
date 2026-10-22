# 任务书：n>24 路径移植 two-float LAPACK 路径（三模型并发评审）

## 背景（已确认的事实）
- CANNJudge eigh 判分 = precision_ratio（5e-3 容差下逐列符号匹配），12 测试点全 Pass 为满分目标。
- 当前平台 latest `6acc56a4`（tag m1dsteqr3b）：**n≤24 四 case 全 Pass（pr=1.0）**，n>24 四 case 仍是 v8 Jacobi 值。
- 已坐实：golden 符号 = LAPACK dsytrd+dsteqr+dorgtr 自然符号轨迹；**必须 two-float(~48bit) 模拟**（f32 裸跑反号 32.9%，48bit 反号 0.42%）。
- n≤24 已有可用实现：`/home/wzh/go/cannjudge/eigh/versions/vM1D3/linalg_eigh.cpp`（907 行，含 tf_* two-float 算术 + M1DTridiag + M1DDsteqr + M1DBacktransform + M1DSolve）。

## 硬约束（请复核我的计算）
- UB 上限 `EIGH_UB_USABLE = 188416` **字节**（op_kernel/linalg_eigh_tiling.h）。
- 现有保护线（v8 路径）：`2*n*n*4 + n*4 > EIGH_UB_USABLE` ⇒ n ≤ 153。
- two-float 全量方案内存：A_2f(2n²) + Q_2f(2n²) + Vh_2f(2n²) = **6n² floats = 24n² 字节**
  ⇒ n ≤ 88.6 ⇒ **n ≤ 88**。
- 目标 case 与 n：tc1/tc7 = (128,1) 【需 n=128】；tc4/tc10 = (50,3) 或 (25,12)；tc2/tc8 = (512,1)。

## 待评审问题（按优先级）
1. **本棒范围**：是先做 n∈(24,88]（覆盖 tc4/tc10，n=50/25）验证方向，还是一次做到 n=128（tc1/tc7）？
   给出取舍理由与风险。
2. **若要做 n=128**：内存压缩方案排序（各方案的正确性与工程量）：
   a) Vh 用 f32 存（省一半，假设符号不受影响）
   b) Vh 压缩为下三角 n(n-1)/2（再省）
   c) Q 直接累积（不单独存 Z_2f）
   d) A 块与 Q 块复用（三对角化后 A 无用）
   e) DataCopy 分块（逐块 two-float 处理，UB 只留活跃块）
   请评估每个方案的精度风险（尤其 a：f32 存反射子是否影响符号？）
3. **M1DSolve 泛化**：现有实现有 `TwoFloat v[24]` / `upd[24]` 之类的硬编码数组（24 上限）。
   改造为 n 动态的正确姿势？栈数组 vs UB 张量？
4. **保护线设计**：新阈值公式怎么定（既能跑 n≤88，又保证 n>88 走 v8 且不 OOM）？
5. **batch 结构**：tc4/tc10 是 (50,3) 或 (25,12)，多 block 循环（blkIdx/blkNum）下每个 block 处理不同 batch，
   UB 分配是 per-block 的 ⇒ 内存判据是否只看单实例 n？还有其他坑吗？
6. **风险清单**：M1DSolve 从 n≤24 推广到大 n 时，最可能翻车的地方（数值/内存/同步）？

## 已知可参考
- n≤24 实现与移植笔记：`versions/vM1D3/linalg_eigh.cpp` + `versions/vM1D3/PORT-NOTES.md`（含 10 处骨架缺陷修复记录）
- Python 权威蓝本：`eigh/work/householder/chain_fix.py`
- 平台探针：kernel 里有 `AscendC::PRINTF("EIGHPROBE n=%d batch=%d ...")` 可回传真实 n/batch

## 输出要求
≤2000 字，给出：范围建议 + 内存方案排序 + 改造要点 + 风险清单。要可执行、要点名具体函数/变量。
