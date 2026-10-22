# (b) 前提验证结论 — R10

## 命令与结果

| # | 验证项 | 命令 | 结果 |
|---|--------|------|------|
| 1 | `asm volatile("" : "+r"(x))` 在 AscendC kernel 域可用 | g++ -fsyntax-only probe_cann.cpp（含 kernel_operator.h + __global__ __aicore__） | **EXIT=0 可用** |
| 2 | `__builtin_fmaf(a,b,c)` 在 AscendC kernel 域可用 | 同上 | **EXIT=0 可用** |
| 3 | 宿主 g++ -O2 编译（严格 IEEE） | g++ -O2 -S probe.cpp | EXIT=0 |
| 4 | 宿主 g++ -O2 **-ffast-math** 编译 | g++ -O2 -ffast-math -S probe.cpp | EXIT=0（但语义被破坏，见下） |

→ **路线 1 的两个前提均成立，可以走。**

## ⚠ 关键副产物（比预期更重要）：asm 屏障挡不住 fast-math

对 `tf_two_sum(1.0f, 2^-24)`（和为不可表示值，e 必须 = 2^-24）实测：

| 编译选项 | s | e | 判定 |
|----------|---|---|------|
| `-O2`（严格） | 1 | **5.960464478e-08** | 补偿存活 ✓ |
| `-O2 -ffast-math` | 1 | **0** | **补偿死亡 ✗** |

汇编对照（`twosum_err`）：
- `-O2`：`addss` + 3×`subss` + `addss` —— 完整 6 步 TwoSum 代数保留。
- `-ffast-math`：仅 1×`addss` + 2×`subss` —— `(a-(s-v))` 与 `(b-v)` 被**代数化简合并**，误差项塌成 0。

**`asm volatile` 未能阻止该化简**：屏障只强制了一次寄存器往返
（`movd %xmm0,%eax; movd %eax,%xmm0`），编译器仍跨屏障做了表达式级重结合。

→ 这**实证了 Gemini 的根因假设**（"编译器 ffast-math/FMA 破坏 Dekker/Knuth EFT 不变量"），
  也解释了"two-float 重新归一化在平台零收益"。
  **推论：若后续要走路线 1，仅加 `asm volatile` 不够；必须改用 FMA 形式
  （`e = fmaf(a,b,-p)`）——实测 FMA 残差在 strict 与 fast-math 两种构建下
  均给出精确低位（5.960463767e-08，与 f64 精确值一致），是 fast-math 免疫的。**

## 对当前 kernel 的影响判断（重要但非本轮改动）
`submit/code/op_kernel/linalg_eigh.cpp:233 tf_two_sum` 即上述被破坏的函数。
其是否真正失效取决于**平台 bisheng 是否默认开 fast-math** —— 项目 CMakeLists 中
未显式指定任何 `-ffast-math/-ffp-contract`，故**本地无法定论**。
这一条属于路线 1 的输入，本轮不动。
