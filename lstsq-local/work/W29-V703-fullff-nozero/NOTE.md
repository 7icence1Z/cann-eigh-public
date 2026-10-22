# W27-V630-dotvec — lstsq QR 点积向量化（试验 A）

> 基线 `W24-V603-vecaxpy`（线上 latest 源，含 7 处 PRINTF，保留以避免 RE）
> 目的：`L269-271` 的 two-float 标量点积占 c2 时间 **91.63%**（44.7e6 步 / 163.9 ms），改 `Mul + ReduceSum`。

## 改动

1. 新增 3 个 UB buffer：`tMul`（mMp floats）、`tRed`（32B）、`tWork`（mMp floats）
2. `mA >= 64` 时：`Mul(ubV,ubC) → 尾部清零 → ReduceSum`；`<64` 保留 two-float 标量（c0/c3 不受影响）
3. 保留全部 PRINTF（W26 已证：删 print → 真机 RE）

## 判据

- 真编译 rc=0（A2）
- 数值：non-`nk-1` 元素相对误差 ≤1e-4·|g|（本地 `n=64` 实测 Δ≈3e-6，非逐位）
- 计时：c1（n=64）与 c2（n=256）真机 time 下降 ≥40% 才算成立；<10% 判负

## 风险

改变归约顺序 → 所有列的点积舍入变化 → **pr 可能从 0.9919 退化**。A2 只能验数值，最终判据仍需平台 1 发。

## 回滚

`work/W24-V603-vecaxpy`。
