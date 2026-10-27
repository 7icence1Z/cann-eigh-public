# w103-nanfix —— 修 `tf_sqrt(0) = NaN`（数值上对现有 12 tc 逐位透明）

底座 = `w99-zbzero100`（线上 8/12），只加一个守卫：

```cpp
__aicore__ inline TwoFloat tf_sqrt(TwoFloat a) {
    if (a.hi == 0.0f && a.lo == 0.0f) { TwoFloat z; z.hi = 0.0f; z.lo = 0.0f; return z; }
    ... 原牛顿迭代 ...
}
```

## 为什么必须修

`tf_sqrt` 的牛顿迭代 `y1 = 0.5*(y0 + num/y0)` 在 `a == 0` 时 `y0 = SqrtScalar(0) = 0` ⇒ **`0/0 = NaN`**。
而调用点写的是

```cpp
const TwoFloat nrm = tf_sqrt(sacc);
if (nrm.hi == 0.0f) { ...跳过这一列（已解耦）... }
```

**`NaN == 0.0f` 判假** ⇒ 不跳过 ⇒ `alpha = -sign*nrm = NaN` ⇒ `v / beta / TB / EB / D / AB` 全变 NaN。
凡"某一列的 Householder 范数恰为 0"的数据都会整条崩掉：对角阵、单位阵、零阵、块对角、任何解耦结构。

实测（n=64，mode=9 外部矩阵）：

| 输入 | w99（修前） | w103（修后） |
|---|---|---|
| `n64_p1_diag_only_s0.bin`（纯对角，λ 互异） | pr_sign **0.0000**（W、V 全 NaN） | **1.0000** |
| `n64_p1_identity.bin` | 0.0000 | **1.0000** |
| `n64_p1_zero.bin` | 0.0000 | **1.0000** |

不是 n=64 专有：n=50/56/64/65/72/80/96/128/200 的 UB 与 GM 两条路径都中。

## 数值透明性（关键）

`lam_diff 0 / V_diff 0`，与 w99 **逐位相同**：

| 检查 | 结果 |
|---|---|
| n=200 b=2 uplo=0 | lam 0/400，V 0/80000 ⇒ bit-identical |
| n=64 b=1 / n=50 b=3 | 同上，逐位相同 |
| `check_toolchain_symbols.py` | 通过 |

⇒ 只在"恰好 0"这一条路径上改变行为，正常数据一次都不进 ⇒ **上机成绩不可能因此变差**。

## 同批被否掉的两条（记录，避免重复劳动）

1. **把零范数判据也改成 NaN 安全**（`!(nrm.hi > 0.0f)`，共 3 处）：**改坏正常数据** ——
   近简并样本 `n64_p5_gaptriple3e-10_s2.bin` 的 pr_sign 从 0.9871 掉到 0.9329。已回退，不要再用。
   （`tf_sqrt(0)` 守卫已经覆盖了真正的 NaN 来源，判据不必动。）
2. **`M1DDlaed3` 无视 `dlaed4` 的 info**：NaN 确实来自这条路（插桩实测 info=1、dlam=NaN），
   但"info≠0 时退回 DLAMBDA[j]"的兜底**没能救回** `n64_p2_cluster1x4` / `n64_p3_laplace2d`
   （仍 64/64 列 NaN）⇒ NaN 另有传播源，需继续定位。只在 D 里有**精确重根**（单簇 ≥4 重）时触发，
   与平台 tc2/tc8 的 6.64% 签名无关（那种情况会 100% 错）。
