# 评审：CANNJudge eigh · 单变量实验「分流阈值 25→64」（判定 golden 算法家族）

## 背景（已坐实的硬事实）
- 平台 12 个 testcase；已 Pass 4 个（tc0/tc3/tc6/tc9，n=15/16）。
- golden 符号 = LAPACK 家族「自然符号轨迹」（事后符号规范化实测全败）。
- 我方实现 = 严格复刻 LAPACK `dsytrd`(dlarfg) + `dsteqr`(QL/QR) + `dorgtr`(回溯)，用 two-float(~48bit) 模拟。
- **★ 本会话新发现（决定性）**：本地实测
  - 我们的实现 vs `scipy.eigh(driver='ev')`（= **dsyev**，dsytrd+dsteqr 非分治）：
    n=30 → 反号 **0.0%**；n=50 → **0.3%**；n=64 → **3.6%** ⇒ 基本一致
  - 我们的实现 vs `numpy.linalg.eigh`（= **dsyevd**，dsytrd+dstedc 分治）：
    n=30/50/64 → 反号 **~50%** ⇒ 不一致
  - 阈值精确判别：n=25 → 0%（一致）；n=26 → 49.2%（不一致）
    ⇒ **LAPACK `SMLSIZ=25`**：`dstedc` 对 N≤25 直调 `dsteqr`，超过走分治（dlasd0 系列）
  - `scipy.eigh_tridiagonal(driver='stev')`（真 QL 非分治）vs numpy @ n=50 也差 49.2% ⇒ 佐证

## 本次提交（单变量）
把 kernel 的 M1 分流阈值从 `n<=25` 改为 `n<=64`（外加 m1Floats 与 UB 保护线同步），
**算法零改动**。预期让 tc4/tc10（推测 n=50，即 D=7500=(50,3)）首次走 M1 路径。

## 判读矩阵（本次实验的信息价值）
| 平台结果（tc4/tc10） | 结论 |
|---|---|
| pr → **1.0（Pass）** | golden = **dsyev**（非分治）⇒ n>25 全线可行，只剩精度工程 |
| pr 提升但 <1.0 | golden = dsyev，但 two-float 精度不足（n=50 反号 0.3%/n=64 3.6%） |
| pr 仍 ≈0.5（0.5268/0.4401 不动） | golden = **dsyevd**（分治）⇒ 需复刻 dstedc，成本极高 |

## 请评审（按优先级）
1. **上述判读矩阵有无逻辑漏洞？** 是否可能存在第三种解释（例如 golden 既非 ev 也非 evd）？
2. **阈值 64 的选择**：n=64 时 UB 需求 133952B < 188416 ✓；n=128 仍走 Jacobi（131584B）。
   是否有更好的阈值选择（例如就 51，只覆盖 n=50）？为什么？
3. **若判定 = dsyevd（分治）**：复刻 `dstedc`（dlasd0/dlasd1/dlaeda + secular equation）
   的可行性与成本评估？有无"只对齐符号"的捷径（例如 dstedc 的 base case 是 dsteqr，
   分治合并的符号是否有可预测规律）？
4. **two-float 精度**：n=64 时 3.6% 反号率偏高。在不改算法的前提下，
   提高精度的手段（three-float 关键路径？tf_sqrt/tf_mul 精化？）哪个性价比最高？
5. **单变量纪律**：本次"阈值+缓冲+保护线"三处同步改动，是否应拆成两次提交？

## 输出要求
≤1500 字，给出可执行结论（尤其第 1、2、5 条）。
