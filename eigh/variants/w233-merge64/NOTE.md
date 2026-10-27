# W233：顶层合并的 f32 泄漏（修 = `kUseVecMerge=false`）

> ## ⛔ 已平台实测，停止使用（2026-10-25）
> 提交结果 **8/12，tc2 6.64% / tc8 5.47% 与 w232 一位不差**，而 tc6/tc12 从 1018 ms
> 变成 **1493 / 1468 ms（+47%）** ⇒ 精度提升对平台判分**无影响**，只有变慢的代价。
> **提交面回退 `w232-FINAL-8of12`（或 `w234-zerosqrt`）。** 本变体只留作记录。

## 一句话

`M1DDlaed3` 的 `[w75]` 向量化 GEMM 只在 `n == rootN`（**顶层合并**）生效，而它是 **f32** 的
⇒ 整条 D&C 的输出实际只有 f32 精度（2^-24）。本变体把它关掉。

## 一、怎么发现的（可复现）

`work/w95/mk_zprobe.py` 生成 hostsim 专用探针 `x-zprobe`：在 `M1DScaleAndDlaed0` 里
落盘 **D&C 的输入 (d,e)** 和**输出 Z**（`M1_ZPROBE_DIR=<dir>`，必须 `blocks=1`），
再用 `work/w95/zacc.py` / `zcmp2.py` 在**同一 (d,e)** 上与 LAPACK `dstedc` 对拍：

| 数据 | max\|ΔZ\| | 我们的正交性 | LAPACK 正交性 |
|---|---|---|---|
| random n=64 | 1.4e-07 | 1.3e-06 | 1e-14 |
| rowscale4 n=64 | 0.24 ~ 0.98 | 1.3e-05 | 7e-15 |

只改 `kSmlsiz` 做二分：

| kSmlsiz | 合并层数 | 我们的 Z 正交性 |
|---|---|---|
| 256 | 0（单叶片） | **2.5e-12** |
| 32 | 1 | 1.3e-06 |
| 25（基线） | 2 | 1.3e-06 |

⇒ 叶片（dsteqr）是好的，**合并段掉 6 个数量级**。

## 二、真凶

`linalg_eigh.cpp` 的 `M1DDlaed3`，两处（GEMM1 / GEMM2）：

```cpp
if (gtile != nullptr && gacc != nullptr && k > 0 && n == rootN) {   // ← 只有顶层合并走这里
    bt.SetValue(tt * kcS + cc, tf_get(t, SB + (c0+cc)*n23 + (tt+1)).hi);  // S 截成 .hi
    AscendC::Axpy(ac, bt[(tt-1)*kcS], av, (uint32_t)kk);                  // f32 乘加
    tf_set(t, Qb + …, tf_mk(ac.GetValue(cc)));                            // lo = 0
}
```

else 分支是 two-float 忠实的（蓝本 763-766 逐行）⇒ 结果就是"顶层合并 f32、其余 48 位"。

## 三、改法

```cpp
constexpr bool kUseVecMerge = false;   // 放在 M1DDlaed4EvalILess 之前
...
if (kUseVecMerge && gtile != nullptr && gacc != nullptr && k > 0 && n == rootN) {
```

生成脚本：`work/w95/mk_merge64.py`（从 `w216-base8` 复制 + 两处替换）。

## 四、效果与代价

| 项目 | w216-base8（基线） | w233-merge64 |
|---|---|---|
| Z 正交性（random n=64） | 1.3e-06 | **7.0e-13** |
| max\|ΔZ\| vs LAPACK | 1.4e-07 | 4.6e-13 |
| rowscale4 翻列（256 列） | 17 | 17（**未变**） |
| 本地官方 12-case | 10/12 | 10/12 |
| hostsim n=200 b=3 | 0.188 s | 0.261 s（+39%） |

- 平台 n=200 原 ~1018 ms ⇒ 约 **1.4 s**，仍在 ≥2.2 s 限额内（余量 2.1× → 1.55×）。
- `presubmit.py …\w233-merge64`：**devcheck PASS / suite 10/12 / guard PASS ⇒ 可以提交**。
- ⚠ 翻列数没变 ⇒ 簇内翻列的**直接原因不是**这个 f32（精度到 7e-13 仍翻）。
  提交是为了验"平台 tc2/tc8 的 gap 是否落在 1e-6~1e-13 之间"这个假设；无变化就回退 w232。

## 五、若要找回速度（可选，下一步）

不改也行，但如果 n=200 余量吃紧：把 f32 GEMM 改成"三趟拆分 + 误差补偿"——
`hi·hi` 用 f32 GEMM 出主项、`hi·lo` 与 `lo·hi` 各一趟补一阶项、主项求和用 TwoSum 补偿
（补偿项本身只有一阶量级，f32 足够）。目标：保持 1e-12 级而只慢 10% 以内。
