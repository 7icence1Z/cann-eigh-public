# w523-ql-sqrtf — QL 热路径的设备侧 f32 开方

> 记录目录（无源码副本）。实际包在 `work\w523\ql\pkg\`，可直接用 `work\w511\sub2.py` 提交。

## 底座（身份用哈希确认，不看目录名）

| 文件 | md5 / sha |
|---|---|
| `op_kernel\linalg_eigh.cpp` | **md5 `2378EF6F0EB88BCCE47636ADCD50BDE1`**，385 990 B |
| 父变体 | `work\w517\impl_kind2` = 今天榜面 26.76 分那份（SID `6ae5b6e81dac5d235bb5f118`） |

底座来源：`work\w517\impl_kind2\`，逐字节复制，行尾 LF、无 BOM。

## 改了什么（爆炸半径 = 2 个调用点 + 1 段宏，共 +613 B）

1. 在 `SqrtScalar` 定义之前插入：
```cpp
#if defined(__DAV_C220_VEC__) || defined(__CCE_AICORE__)
#define M1D_SQRT_HOT(x) __builtin_sqrtf(x)
#else
#define M1D_SQRT_HOT(x) sqrt(x)
#endif
```
2. L4111（每次 chase 一次）：`sqrt(dlt * dlt + e2 * e2)` → `M1D_SQRT_HOT(...)`
3. **L4133（每次 QL 旋转一次）**：`sqrt(f * f + g * g)` → `M1D_SQRT_HOT(...)`

新 kernel md5 **`13899E3DBA27D1AF7F2B973252A1E076`**，386 603 B。

## 为什么

`eigh_big_dc.h:196-197` 的注释给出实测事实：**设备侧没有 `sqrtf`，只有 `sqrt`**，而 `DcSqrtF` 的设备分支就是 `(float)::sqrt((double)x)` —— 即裸 `sqrt` 会把 f32 提升成 double。**AIV 上 FP64 是软件模拟。**

QL 的旋转循环是全 kernel 最内层热点（n=64 时约 4 000 次旋转），每次都要算一次 Givens 范数 `sqrt(f²+g²)` ⇒ **每旋转付一次 FP64 开方**。

`eigh_big_sec.h:72` 里已经在用同样的设备垫片 `#define EIGHSEC_SQRTF __builtin_sqrtf`，所以这不是新机制。

## 预期

- **上限**：若 42.2 ns/旋转里 double sqrt 占 15~25 ns，n=64 可省 60~100 µs（695 → 595~635 µs，即 9~14%），8 个小 n case 合计约 **+1.3 ~ +2.1 分**。
- **下限**：若设备本来就把 `sqrt(float)` 编成 f32 硬件开方，则**收益为 0**，但代价也应为 0。

## 已知风险

1. **编译风险（主要风险）**：`__builtin_sqrtf` 在 ccec/bisheng 上是否可用**本地无法验证**（没有设备编译器）。若不可用 ⇒ Compile Error，浪费一次提交，榜面不变。
2. **数值风险（低）**：f32 开方与 double 开方差 ≤1 ulp。叶子级扰动，经由 Givens 传播后仍需实测确认 `lam_err` / `pr_sign` 不恶化。
3. **本地无法验证数值**：host 分支文本与改前**逐字相同**（裸 `sqrt` + float 实参 ⇒ f32 重载），所以本地 12 例结果必须**逐位不变** —— 这证明的是"没碰坏 host"，**不能证明设备侧变好**。设备侧只能靠提交后与 `impl_kind2` 的逐 case 时间对比来判定。

## 判定方法（提交后怎么读）

对比 `work\w517\impl_kind2` 今天的 12 例实测（tc1 60.16 / tc2 695.50 / tc4 53.66 / tc5 439.50 µs …）：

- **n=64（tc2/tc8，695 µs）掉到 ~600-640 µs** ⇒ double sqrt 假设成立，可继续（下一步：把 `SqrtScalar` 的 25 个调用点、以及 QL 循环里的 3 个分支一并处理）。
- **时间基本不变（±2%）** ⇒ 假设不成立，设备已用 f32 开方，此路收益为 0，不再投入。
- **Compile Error** ⇒ `__builtin_sqrtf` 不可用，改用其他设备 f32 开方途径或放弃。

## 结果（如实记录，2026-10-31 20:5x）

| SID | 时间 | status | kernel md5 | 分数 |
|---|---|---|---|---|
| `6ae5dd821dac5d235be3dfbd` | 2026-10-31 晚 | **Compile Error**（12/12 全 Compile Error，time 0.00） | `13899E3DBA27D1AF7F2B973252A1E076`，386 603 B | 榜面不变 |

**★ 结论：`__builtin_sqrtf` 在 ccec 上不存在。这条路封死。**

**证据链（这次提交之前就该被查到，是我的疏漏）**：`eigh_big_sec.h:114` 早就写着一句

> `// 真机请 -DEIGHSEC_SQRTF=sqrt -DEIGHSEC_FABSF=fabs（AscendC 标量版）。`

即 **设备侧可用的标量数学只有 `sqrt` / `fabs`**，也就是只有 double 版；L72 那句 `#define EIGHSEC_SQRTF __builtin_sqrtf` 是**从未在真机编译过的假设**（`big1` 整包今晚没提交）。

**⇒ 由此得到两条确定事实**：
1. QL 热路径每旋转确实付一次 **double 开方**（裸 `sqrt` + f32 实参 ⇒ 提升）；
2. **没有更便宜的设备侧 f32 标量开方可用** ⇒ 这一行 `sqrt` **不可压**。

**⇒ 对我的决策影响**：原估的"砍掉 double sqrt 换 +1.3~2.1 分"作废。QL 链的剩余可动项只有 **A 提的两件**（剥 3 个分支 = 逐位等价；标量链与向量重叠 = 需 ccec 配合），不含 sqrt。

## 不做的事

- **不碰 `SqrtScalar` 的 25 个调用点**：它本身是 `sqrt(x)` 再加一次 Newton 除法，比裸 `sqrt` 更贵；但改它的爆炸半径大得多，等本步判定成立后再单独立项。
- **不碰 `eigh_big_*` 新路径**：那条线按设备实测每矩阵成本只值 +0.04 分（见 `variants\README.md`），今晚不提交。
