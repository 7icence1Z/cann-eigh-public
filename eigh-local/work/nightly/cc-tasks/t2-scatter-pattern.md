# 任务：本地复现「平台 n=64/n=128 的 pr 0.9336/0.9453 失配形态」

## 背景（自包含）
CANN 算子 `eigh`（对称矩阵特征分解），源码 `/home/wzh/go/cannjudge/eigh/submit/code/`。
CPU 仿真 harness：`bash work/dstedc/sim/run.sh <n> <batch> <uplo> <seed>`，
构建产物在 `$OUT`（默认 `/tmp/dstedc_sim_build`），输出 `sim_out.txt`；
对拍脚本：`PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py <sim_out.txt>`
（判据与平台同族：`np.isclose(rtol=5e-3, atol=5e-3)`，mismatch ratio ≤ 1e-4 为 PASS；
输出每 batch 的 `pr_V`、`反号列`、`λ_relmax`）。

## 已知事实
- 平台成绩（当前 R12 版）：`n=64` 两条 **pr=0.9336 / 0.9453**；`n=128`... 待确认；
  其余 n=16/15/25/50 全 =1.0；n=200/256 恒 0（被守卫 return）。
- **本地 n=64 (batch=16, seed=101) 是 16/16 PASS** ⇒ 平台失配本地**没能复现**。
- 我刚做了 n=150 实验（临时放宽守卫），发现其失败形态是：`mism=289/22500`、
  **反号列=2/150**、`pr_w=1.000000`（特征值满分）—— 即"多列散乱反号"。
  **这个形态很可能与平台 n=64 的 0.9336 同源。**

## 你的任务（只做本地扫描，不要提交平台）
**目标：找出哪个 (n, batch, uplo, seed) 组合能在本地复现出「pr_V ≈ 0.93~0.95、pr_w=1.0」的形态。**

1. 固定 harness，扫这些维度：
   - `n` ∈ {50, 64, 100, 128}（都在 UB/GM 可跑范围）
   - `batch` ∈ {1, 2, 3, 4, 8, 16}
   - `uplo` ∈ {0, 1}
   - `seed` ∈ {0, 1, 3, 7, 17, 42, 101, 2024, 12345}
   （组合很多，**用脚本批量跑并只汇总失败行**，不要逐个手跑。）
2. 统计每个组合的：PASS batch 数 / 总 batch 数、典型 `pr_V`、`反号列`。
3. **重点找 pr_V 落在 [0.90, 0.99] 且 pr_w=1.0 的组合**（这是与平台匹配的签名）。
4. 若找到：把该组合固定下来，作为后续调试的**本地复现基准**（写进报告）。
5. 若全扫完都找不到：明确报告"平台 n=64 失配本地不可复现"，并列出你扫过的全部组合。

## 交付
`work/nightly/cc-tasks/t2-REPORT.md`，含：
- 扫描脚本路径 + 完整结果表（只列 FAIL 行 + 汇总统计）
- 若找到复现基准：`n/batch/uplo/seed` + 该配置的完整 `check_sim` 输出
- 你的判断：平台的 n=64 失配最可能对应本地哪类配置？为什么？

## 硬约束
- **禁止修改 `submit/code/` 任何文件**（当前是 R12 成功版 md5 `6c4ccf36…`，已在平台提交并计分）。
  只读它、用它跑仿真（harness 依赖它的源码）。
- 禁止改 `versions/`、`docs/`、`CHANGELOG.md`。
- 扫描脚本写进 `work/nightly/cc-tasks/`，不要散落 /tmp。
- 报告用简体中文。
