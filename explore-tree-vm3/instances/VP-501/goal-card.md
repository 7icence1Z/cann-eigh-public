# 目标卡 · VP-501

- 假设：平台 golden 在病态方向（nk-1）上与我们的 f32 QR 分歧；若 golden 来自 f64 SVD（numpy lstsq 默认 gelss）或 f32 LAPACK sgeqrf 朴素顺序，则本地可复现「除 nk-1 外全对」的签名。
- 判据：

```
J1 用 numpy float64 生成 cond≤1e3 的数据（多 seed：1/20261017/42/7），按平台 total 反推的 6 组 shape 各生成 3 组。
J2 计算三条候选 golden：G1=f64 SVD lstsq→f32；G2=f64 QR(gelsy)→f32；G3=numpy f32 顺序 QR（朴素 sdot/saxpy，非补偿）→f32。
J3 用我们的 kernel f32 顺序（含 tsum_add 补偿）作为「我们」，按 rel/abs 1e-4 统计每组的匹配数。
J4 找出哪个候选能复现：8 组 total-1、c2≈3042、c11≈2399 的签名；给出匹配数表与置信度。
J5 结论二选一并写可证伪预测：H-A（转 SVD/Jacobi）或 H-B（转朴素 LAPACK 顺序）。
J1-J5 → PASS。node_id=g01-golden-family。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：40 分钟
