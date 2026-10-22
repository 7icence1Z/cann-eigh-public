# 第 7 轮完成说明（dsh 执行体 → 主控）

> 注：任务书 `work/nightly/briefs/round-7.md` 的红线要求「不要修改 submit/code 以外的任何文件」，
> 而 MAIN-CONTROLLER 指示「更新 round-7.md 完成说明」。为不违反红线，本文档写在
> `work/nightly/rounds/`（属 work/ 目录，非 submit/code），**未改动 round-7.md**。如需正式回填请主控裁示。

## 结论一句话

**本轮未提交任何改动**（`submit/code` 三个文件与轮前备份逐字节相同）。
Option 2 在本地目标形状上**不可能通过**：n>128 的失败**不是** workspace/UB/装载问题，
而是 `M1DSolve2`（dstedc 合并链）在 n>128 处**本来就有的数值缺陷**——旧代码的 `n>128 return`
一直在掩盖它。按任务书第 5 步与 MAIN-CONTROLLER 第 3 条，本地目标 n 不通过 ⇒ 不提交。

## 用的公式（MAIN-CONTROLLER 要求核对 parity）

本轮实测结论修正了两处公式口径，供主控核对：

1. **workspace 片数 = numBlocks（不是 batch）** — 与批评者一致
   ```
   perCoreBytes(n) = align512( perCoreFloats(n) * 4 ) + 512
   totalWorkspace  = num_cores_aiv * perCoreBytes(n)
   ```
   - 小 n 档 `perCoreFloats = 2*(6n² + 12n + 128)`（TfCtx 段：wsSlots × 2 floats）
   - 大 n 档再 `+ n²`（A_eff）
   - **平台 vs 仿真**：平台 AIV=48 / AIC=24 ⇒ `num_cores_aiv=48`⇒48 片；
     本地 `sim_main.cpp` 用 `ICPU_RUN_KF(..., 1u, ...)` ⇒ `blkNum=1` ⇒ 1 片。
     两者同用 `numBlocks*perCore` 公式，天然自洽，**host 内无需特判仿真**（这点与主控设想不同）。
   - n=256 时 48 片 × perCore ≈ 152 MB（按 batch=4 估会低估 12 倍 ⇒ 越界）。

2. **UB 预算律（决定档位上界）**
   ```
   A+Q 同时驻 UB：need(n) = 2n²·4 + 6(n+8)·4 + n·4 ≤ EIGH_UB_USABLE(188416) ⇒ 上界 n=151
   A 移出 UB（仅 Q+tI+tw+2 行中转）：need(n) = n²·4 + 6(n+8)·4 + n·4 + 2n·4 ⇒ 上界 n=212
   ```
   n=200 在 A 移出 UB 时余量 21024 B（可行）；n=256 时**仅 Q 就 262144 B > 188416 B** ⇒ 无论怎样都不行。

## 决定性实验（本轮最高价值产出）

在**未改动的 baseline kernel**（md5 `abfbf42cd09d5362dc28f8d2bed54929`）上，
**只放宽 3 个数字**（UB 守护 `n>151`、GM 分支 `n<=151`、`iFloats` `n<=151`），零结构改动：

| n | pr_V | pr_w | 说明 |
|---|---|---|---|
| 120 | 0.991667 | 1.0 | |
| 127 | 0.977060 | 1.0 | |
| **128** | **1.000000** | 1.0 | 旧边界，完美 |
| **129** | **0.500691** | 1.0 | **断崖** |
| 130 | 0.547811 | 1.0 | |
| 140 | 0.526429 | 1.0 | |
| 200 | 0.054225 | 0.000 | |

所有失败点 `pr_w=1.000000`、`λ_relmax≈4e-07`（**特征值完全正确**）而 `pr_V≈0.5`、约半数特征向量整列反号。
⇒ 求解器在 n≤128 正确、n>128 有本质缺陷。

**归因探针**：把 `kSmlsiz` 扫 {8,16,32,64}，n=140 的 `pr_V` 恒为 `0.526429`（6 位小数完全相同）
⇒ 缺陷**不在叶子/dsteqr**，而在**合并-deflation 路径（dlaed1/dlaed2/dlaed3）**或该处某个随 n 跳变的界。

**交叉验证**：我按 Option 2 完整实现的「A 驻 GM 切片」版本，在 n=129 得到 `pr_V=0.500691`
——与上述最小探针**逐位相同**。⇒ A 装载 / UB 压力 / workspace **从来不是瓶颈**，Option 2 无法达成目标。

## 已排除的嫌疑（本轮已逐一算过）

- TfCtx `wsSlots=6n²+12n+128` 覆盖实际布局：n=50/64/128/200/256 均余 24 槽 ✓
- `tI=6(n+8)`：`CT+2*subpbs` 在 n=129/200 均有余量 ✓
- `S/TMP/QL = n²+8`：SB 峰值 `k*n23 ≤ n²`、Q2B 峰值 `n1*n12+n23*n2 ≤ n²` ✓
- 提高 `kSmlsiz` 无效（见上）⇒ 非叶子问题 ✓

## 下一步建议（取代原「workspace 公式」方向）

到 n=129 用 golden 对拍定位 `M1DDlaed1/M1DDlaed2/M1DDlaed3`，
蓝本 `work/dstedc/dstedc_lapack.py::dlaed2/dlaed3`。重点看 `M1DDlaed2` 的 `ctot[5]`
分类随 n 的变化，与 `M1DDlaed3` 的 `iq2 = 1+(ctot[1]+ctot[2])*n1` 之后的增长。
另：tc2/tc8(n=256) 在修好求解器后**仍**需把 `Qout` 走 GM（改 `M1DBacktransform` 签名），是第二个独立战役。

## 本轮验收记录

- 备份：`work/nightly/rounds/round-7-pre/`（kernel/host/tiling 三份）
- 最终 `submit/code` 三文件与备份**逐字节相同**（已 diff 验证）
- `bash submit/check_build.sh` → **exit 0**（kernel ✅ / host ✅）
- `verify.py gate` → **全绿**（n=16/1、n=15/1、n=50/3 均 pr=1.0）
- 目标形状 n=200/batch=2 → **FAIL**（pr_V=0.054）⇒ 依规定**未提交**
- 红线遵守：`submit/code` 以外文件**未改动**（round-7.md 未动）
