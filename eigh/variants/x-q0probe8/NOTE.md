# x-q0probe8 —— 三对角化探针：Z := I，输出 V = Q0

来源：`w216-base8`（平台 8/12 的逐位还原）**插入 4 行**：

```cpp
// 在 M1DScaleAndDlaed0 之后、回溯之前：
// [X-PROBE] Z := I ⇒ 回溯输出 V = Q0（Householder 乘积）
for (int64_t i = 0; i < n; ++i)
    for (int64_t j = 0; j < n; ++j)
        tf_set(t, ZB + i * n + j, tf_mk((i == j) ? 1.0f : 0.0f));
```

用途：把最终 V = Q0·Z 拆成两半，判定「整列符号翻转」出在三对角化(Q0) 还是 D&C(Z)。

配套脚本（`work/w95/`）：

| 脚本 | 用途 |
|---|---|
| `q0cmp.py` | 我们的 Q0 vs LAPACK `dsytrd`+`dorgtr` 的 Q0（含符号） |
| `zsrc.py` | `Z = Q0ᵀ·V`，比较 Z 层的符号 |
| `zsrule.py` | 检验 Z/V 的列符号是否存在可复现规则 |

**结论（W222/W223）**：Q0 与 LAPACK **64/64 逐列同号**，翻转全部发生在 Z。
本探针仅供诊断，**不是可提交版本**。
