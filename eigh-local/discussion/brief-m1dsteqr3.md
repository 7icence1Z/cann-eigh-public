# 任务书：M1Dsteqr3 kernel 移植设计（三模型并发评审）

## 背景（CANNJudge eigh 精度攻关）
- 首要目标：12/12 testcase 全 Pass。判分 = `precision_ratio`（5e-3 容差下列级符号匹配）。
- 平台 golden 符号 = LAPACK `dsytrd`+`dsteqr`+`dorgtr` 路径（已多实验坐实，ev≡evd≡numpy 符号差 0）。
- v8 Jacobi 原理上无法 Pass（0/12，最好 58.35%）。

## 本棒有突破（本地 f64 全绿）
`chain_fix.py`（已验证：QL 反号 0/189、段A/段B/段E 全 0 反号）：
- 运算法 = 严格 LAPACK dsteqr 逐行翻译（1 基）：QL/QR 分块选择（`|D(LEND)|<|D(L)|`）、
  dlartg（C=|F|/d≥0，S=G/R 带符号）、QL 存 -S/QR 存 +S、2×2 块直调 dlaev2（保留 SGN1==SGN2 交换）、
  DLASR 统一应用旋转（QL='B'、QR='F'）、块判据 `|e|²≤eps²|d||d+1|+safmin`。
- 回溯 = dorgtr 等价（按 tau/Vh 从 n-3→0 应用反射子）。
- 排序后再回溯（回溯列序 = 排序列序）。

## 精度关键实验（决定 kernel 方案）
- bits 扫描（约定对齐后）：24b=32.9% / 40b=18.75% / 44b=5.69% / 48b=0.42% / 51b=0%。
- ⇒ **必须 two-float（~48bit）模拟，f32 裸跑不可行**。
- M1-TF（旧版 48bit）提交失败真因 = "当时约定未对齐"；现在约定已对，48bit 重新生效。

## 请评审/提出的问题（按优先级）
1. **two-float 关键算术（Ascend C / AIV-only 平台，f32 硬件）**：
   - twoSum/Knuth、Dekker twoProd（硬件无 FMA 直接可用，需要 split）——实现风险哪个最低？
   -平方根（SqrtScalar 只给 f32）：two-float 开方（Karp 高精度法 / Newton 二次迭代）；如何保 e²、d² 的精度？
   - Rounding R(x) 每次操作后 ⇒ 如何在 kernel 内封装（数据结构 struct TwoFloat { float hi, lo; }；运算符重载 vs 手写）？
2. **内存预算**：n≤24 场景下 two-float 全量数组（A/Q/d/e/tau/ph/upd），UB 上限 188416 floats。
   - Q（24×24×2 floats）、A（24×24×2）、d/e/tau/ph/upd（6×24×2）= 1152×2×2+288×2 ≈ 5184 floats —— 够。
   - 是否需要 scratch 池？分配策略？
3. **回溯层是否可以 f32 简化**（回溯只差 24/37800 列反号，f32 就够了？）——还是必须 two-float？给出实测数据（我们已有 24/32 档数据，需要你给判断依据和建议）。
4. **dlaev2 的 2×2 分支在 two-float 下**：RT1/RT2/CS1/SN1 如何 two-float 化？分支 SGN1==SGN2 交换保留。
5. **eps/safmin/收敛判据**：在 two-float 下，eps 应取什么？
6. **性能预估为零（不关心时间）**：精度第一。
7. **对策：残余 0.42% 反号能否再压？**（f64 加权平均 / sweep 计数？）

## 参考（已知）
- `chain_fix.py` 在 `/home/wzh/go/cannjudge/eigh/work/householder/`（权威蓝本），
  `mk_R(bits)` 逐位舍入，`dsteqr`+`tridiag`+`solve_full` 全 f64 验证通过。
- 平台 kernel 模板 = M1（`versions/vM1-n24-householder/linalg_eigh.cpp`），可 fork 改造。
- Ascend C 语法限制：无 double（硬件禁）、无 FMA 编译器 Promise、用 `SqrtScalar`/`__aicore__` 内联。

## 输出
1. 优先级方案选择 + 理由（two-float 用哪种 twoProd/twoSum/twoSumSqrt？）。
2. 具体代码骨架（关键函数，标注精度点）。
3. 回溯层是否简化到 f32 的判断。
4. 残余 0.42% 对策。

回复请在 2500 字内，给出可执行的命令/代码。
