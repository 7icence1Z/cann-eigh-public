# W405 · D&C 叶子步：把"fp32 决策分歧"钉死，以及 25 叶子为什么仍然不行

**一句话**：w397 的 fp32+向量叶子步在 `matsiz = 25` 时会整列反号。本桶实现了两条
候选修法（**A5 确定性旋转/符号规则**、**混合式：决策量走 TwoFloat、体量旋转走 fp32**），
实测**两条都救不了 25 叶子**；并用一个受控实验证明**根因不在叶子步的决策**，而在叶子
特征向量的 fp32 误差（2.7e-7）本身。故出厂配置退回 `kLeafF32MaxM = 16`（= w397 逐位相同），
`work/w405/REPORT.md` 给出完整证据链、计数表和下一步建议。

## 一、相对 w397 改了什么

1. **A5 确定性规则**（`kLeafF32DecRules`，默认 off）：
   * `M1DDlartgDecF32`：`c = |t|/sqrt(1+t²) ≥ 0` 恒正，符号只留在 `s = sgn(f)·t·h`；
   * `M1DDlaev2F32`：无相消的大根 + 小根 = 迹 − 大根（规则 2），并保留 LAPACK 自己的
     `sgn1 == sgn2` 交换（强行令 `cs1 ≥ 0` 会把 2×2 块的两列一起反号，比不修更坏）；
   * `M1DDlasrF32`：`|s| ≤ kLeafRotSkipTol = 2^-24` 的旋转**跳过不施加**（规则 3，
     供应商 `cheevj_jacobi_common.inc:121-141` 同款），等价于"扰动小于列自身表示误差"；
   * 全部符号判定改成**符号位**（`ShiftRight 31`）+ `-kLeafSignBias = -1e-20` 偏置（规则 4，
     供应商 `tridiag_sturm.hpp:229-250`），不再用 fp32 `Compare/Select`。
2. **混合式叶子**（`kLeafF32HybridDec`，默认 off）：`M1DDsteqrHybV` 是 TwoFloat
   `M1DDsteqr` 的逐句转写——d/e 用 `TwoFloat` 栈数组、lartg/laev2/位移/收敛判定全走
   TwoFloat，**只有 O(matsiz) 的列旋转还是 fp32 向量指令**；`M1DLeafSolveF32V` 读/写回
   完整 TwoFloat 的 d/e。
3. `M1DDsteqrF32V` 的入口换成 `(hi, lo)` 双数组，`lo` 只在混合式下非零。

## 二、开关（三处 constexpr，`linalg_eigh.cpp` 第 2364–2400 行附近）

```cpp
constexpr bool    kLeafF32Vec       = true;   // false -> w386 TwoFloat 叶子（逐位）
constexpr bool    kLeafF32DecRules  = false;  // A5 四条规则
constexpr bool    kLeafF32HybridDec = false;  // 决策量 TwoFloat + 体量 fp32
constexpr int64_t kLeafF32MaxM      = 16;     // 形状门；25 已实测不行，见 REPORT §4
```

出厂 = `true / false / false / 16`：10/10 random config 与 w397 **逐位相同**
（`maxdV = 0.000e+00`、`#Vdiff = 0`），27 计数表也相同（n=128 叶子桶 6 992 等）。

## 三、UB 布局 / 32 B 对齐（未变）

`gtile`（= `tQb` tile）内 float 偏移，全为 8 的倍数（32 B）：`X` 在 `[0, mpad)`，
`ZT` 列主序在 `[mpad, mpad+mpad²)`，`mpad = roundup8(matsiz)`。16 叶子 `pad = 0 lane`，
25 叶子 `mpad = 32`、7 个 pad lane（pad lane 恒 0，不参与内积）。UB 用量 1088 B / 4224 B。

## 四、25 叶子：实测结论（细节见 `work/w405/REPORT.md`）

| 配置（8 必需点里 n=200 两点） | n=200 b=1 | n=200 b=3 |
|---|---|---|
| w386（TwoFloat 叶子，基线） | 0.00 % / 0 反号列 | 0.00 % / 0 |
| 门 25，纯 fp32 | 0.49 % / 1 列 | 0.64 % / 4 列 |
| 门 25，**A5 only** | **0.00 % / 0 列** | 0.48 % / 3 列 |
| 门 25，**混合式** | 0.49 % / 1 列 | 0.16 % / 1 列 |
| 门 25，A5 + 混合式 | 0.49 % / 1 列 | 0.16 % / 1 列 |

混合式的叶子输出其实**已经和 w386 一致**：n=200 八个叶子 d **逐位相同**
（`max|dλ| = 0.00e+00`）、Z 最大差 2.7e-7、**0 个反号列**；但最终 V 仍反号。
受控实验（`mkzr2.py`）：把 **w386 自己的** TwoFloat 叶子只加 ±4e-7 的 Z 扰动，
n=200 seed 1000 出现**完全相同的失败**（同样是第 196 列、同样 `max|v−vref| = 3.76e-01`）；
只做 1 ulp 舍入（6e-8）则不失败。机制：n=200 顶层 merge 的 `M1DDlaed2` 去膨胀判据
`rho·z(j)² ≤ 8·eps·max|d|`（阈 ≈ 1e-16）里 `z(j)` 可以小到 1e-8，比任何 fp32 叶子
特征向量的 3e-7 误差还小 —— 顶层 `k` 从 193 变 195，最终整列反号。
**叶子步内部无解**；要进门 25，叶子特征向量本身要 TwoFloat 精度。
