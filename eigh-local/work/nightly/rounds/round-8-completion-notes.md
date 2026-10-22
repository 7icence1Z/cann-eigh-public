# 第 8 轮完成说明（dsh 执行体 → 主控）

> 红线要求「不要修改 submit/code 以外的任何文件」，故本文档写在 `work/nightly/rounds/`
> （属 work/ 目录），**未改动 round-8.md**。如需正式回填请主控裁示。

## 结论一句话

**本轮最终未提交任何改动**：`submit/code` 三个文件与轮前备份 `round-8-pre/` **逐字节相同**
（md5 已验证）。任务书写明的方向已按序完整实现并跑通本地验收，但**目标形状 n=200/n=256 实测仍
FAIL（pr_V≈0.054，pr_w=0）**，不满足任务书验收判据 2 ⇒ 依第 5 步回退。

## ① 改了什么（曾实施、已验证、后按第 5 步回退）

三处改动（行号按改动后文件）：

1. `submit/code/op_kernel/linalg_eigh_tiling.h:17-20` — 把未使用的 `float reserve0;`
   替换为 `uint32_t nMaxGm;`（GM 后端规模上界通道，host→kernel 下发）。
2. `submit/code/op_kernel/linalg_eigh.cpp:2488-2511` — `KernelLinalgEigh<DT_A>::Process()`
   规模保护改造：删除对 n>151 一律 return 的旧判据，改为
   - `n<=50`：执行原 UB 容量公式（UB 后端，逐位不变）；
   - `n>50`：跳过 `2n²` 判据，改用「Q 单块 `n²·4` + 标量段」判据；
   - 上界改由 `nMaxGm`（默认 256）治理。
3. `submit/code/op_host/linalg_eigh.cpp:49-87` — workspace 公式改为
   `片数 = numBlocks（核数，**不是 batch**）`（采纳批评者意见 1/3），
   `perCore = align512((2*(6n²+12n+128)+n²)*4)+512`；
   并从 `CoreMemType::L2`（HBM 兜底）取一半作为 GM 预算，循环求出满足
   `numBlocks*perCore(n) <= gmBudget` 的最大 n 作为 `nMaxGm`。

> 顺带修正：任务书写的是 `op_host/linalg_eigh_tiling.cpp`，**该文件不存在**；
> 对应的 host 文件是 `op_host/linalg_eigh.cpp`。平台 API 的 `CoreMemType` **无 `GM` 项**
> （枚举仅 L0_A/L0_B/L0_C/L1/L2/UB/HBM/FB/BT/RESERVED），故用 `L2`+`HBM` 兜底。

## ② 本地验收结果

| 步骤 | 命令 | 结果 |
|---|---|---|
| 语法 | `bash submit/check_build.sh` | **exit 0**（kernel ✅ / host ✅） |
| 回归 | `verify.py gate` | **全绿**：n=16/1、n=15/1、n=50/3 均 pr=1.0 |
| 逐位 | n=64、n=128 vs baseline | **bitwise diff=0**（`cmp` 通过，验收判据 3 满足） |
| 目标 | n=200/batch=2 | **FAIL** pr_V=0.054225 / 0.057150，pr_w=0.000，λ_relmax=1.0 |
| 目标 | n=256/batch=4 | **FAIL** pr_V≈0.062~0.064，pr_w=0.000，λ_relmax=1.0 |

## ③ 是否成功

**否**（本地目标形状不通过 ⇒ 按第 5 步回退，未提交）。

## ④ 失败原因（本轮最高价值产出：把「守护」和「真因」彻底解耦）

任务书假设「n>128 被 return 跳过 ⇒ 删掉保护即可恢复」。实测**证伪**，且证伪得比第 7 轮更硬——
因为本轮**真的把守护放宽了**，于是看到了放宽之后的真实死法：

1. **守护根本不是瓶颈（实测）**。放宽后 n=200 **已通过守护**（Q-only 判据 160832 ≤ 188416），
   kernel 正常进入执行，然后死在下一行：
   ```
   [ERROR][InitBuffer][43] curPoolAddr is 320000, exceeds the limit 196608
   ```
   `tA` 与 `tQ` 是 **无条件** UB 分配（各 `n²·4`），与走不走 GM 后端无关：
   n=200 ⇒ A+Q = 320000B > 196608B。**TfCtx 段驻 GM 并不能让 A/Q 脱离 UB。**
   ⇒ n>153 是本 kernel 结构的**硬上界**（`2n²·4 ≤ 188416 ⇒ n ≤ 153`），
   连「只放 Q」也仅能到 n=217（`n²·4 ≤ 188416`）⇒ **n=256 在 UB 里物理不可能**。
2. **主控方向里的第二条前提也不成立**。任务书说「n>50 跳过 2n² UB 检查，直接进入 GM 后端」——
   该前提在代码里没有对应实现：GM 后端只把 *数值段* 放 workspace，A/Q 的 UB 分配未变。
3. **数值缺陷独立存在**。n=200 即使绕过 UB（第 7 轮已用最小探针 + 完整实现两种方式验证），
   结果恒为 pr_V≈0.5007（n=129）~0.054（n=200）、**pr_w=0.000、λ_relmax=1.0**。
   注意 **pr_w=0 说明特征值本身就是错的**（不只是特征向量反号/混合）——
   这与第 7 轮「合并-deflation（dlaed1/2/3）路径随 n 跳变」的归因一致，
   与本轮独立复现的 pr_w=0.000 完全吻合。
4. **批评者意见 1 部分成立、但结论要修正**：workspace 片数确实该按核数（48）而非 batch
   ——本轮已采纳；但 n=200/256 的真实阻碍**不是** workspace OOM（本地工件死在 UB InitBuffer，
   连 workspace 都没用上），所以「改 workspace 公式」对本轮目标是**无效方向**。

## 下一步建议（取代「改守护/改 workspace」）

n>153 需要两个**独立**工程改动，缺一不可，且都不在本轮方向内：
1. **让 A/Q 脱离 UB**：改 `M1DBacktransform`/主循环签名，A、Q 全走 GM 分块（含 tiling 的
   `nMaxGm` 预算），目标是 UB 占用降到 `O(n)` 而非 `O(n²)`。
2. **修 n>128 的数值缺陷**：按第 7 轮建议到 n=129 用 golden 对拍定位
   `M1DDlaed1/2/3`，蓝本 `work/dstedc/dstedc_lapack.py::dlaed2/dlaed3`，
   重点看 `M1DDlaed2` 的 `ctot[5]` 分类随 n 的变化与 `M1DDlaed3` 的
   `iq2 = 1+(ctot[1]+ctot[2])*n1` 之后增长。
   **先修这个**——否则即便 A/Q 搬出 UB，n=200 仍只有 pr_V≈0.054。

## 本轮验收记录（回退后复验）

- 备份：`work/nightly/rounds/round-8-pre/`（kernel/host/tiling 三份，改动前）
- 回退后 `submit/code` 三文件与备份**逐字节相同**（md5 一致，已 diff 验证）
- `bash submit/check_build.sh` → **exit 0**
- `verify.py gate` → **全绿**
- `git status --porcelain submit/code` → **空**（工作树干净）
- 红线遵守：`submit/code` 以外**未改动**（round-8.md 未动）；未提交平台
- 证据文件：`work/nightly/state/simbuild2/`（改动版 n=64/128/200/256）、
  `work/nightly/state/r8base/`（baseline n=64/128）
