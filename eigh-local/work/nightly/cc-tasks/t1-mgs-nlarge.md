# 任务：验证 MGS 后处理是否覆盖 n>128（决定 33.3 分潜力的关键实验）

## 背景（自包含）
CANN 算子 `eigh`（对称矩阵特征分解），源码在 `/home/wzh/go/cannjudge/eigh/submit/code/`。
平台 12 个 testcase，其中 **n=256 与 n=200 各两条恒为 0 分**，因为 kernel 里有规模守卫
（`linalg_eigh.cpp` 约 L2586）把 n>128 直接 `return`。

**最近的第 12 轮修复**（已平台验证成功、提分）：新增了三个函数
`EighAbsF()` / `EighKahanNormSq()` / `PostMGSAndNormalizeCols()`，
并在两条路径各加了一行调用：**约 L2720（条件 25<n≤50）** 与 **约 L2757（条件 50<n≤128）**。
这个后处理做「簇内 MGS 列正交化 + 条件重归一化」，本地把 n=128 的失配从 464 清零。

## 核心问题（本轮要回答的唯一问题）
**`PostMGSAndNormalizeCols` 的调用条件是否覆盖 n>128？**
- 如果**不覆盖**，那么 n>128 的数值缺陷（已定位为 `M1DDlaed1` 的 deflation 分支 bug，
  表现为"当 deflate 掉一个根时末列损坏"）在 n=200 时**是否依然存在**？
- 换言之：**若把 MGS 也覆盖到 n=200，数值能否恢复？**

这决定了「把 n>128 从 UB 路径迁到 GM 分段模型」这件事**有没有收益**：
- 若 MGS 能修好 n=200 的数值 ⇒ 迁移有 33.3 分的潜力（值得投入）
- 若不能 ⇒ 迁移只换来 0 分（不值得）

## 你要做的（严格按序）
1. **读代码**：`grep -n "PostMGSAndNormalizeCols" submit/code/op_kernel/linalg_eigh.cpp`
   确认调用点与**调用条件**（是 `else if (n <= 128)` 之类吗？n>128 走哪个分支？）。
   把相关的 10~20 行原文贴进报告。
2. **做实验（只在临时副本上改，禁止动 submit/code）**：
   - 复制整个 `submit/code/` 到 `/tmp/exp-nlarge/`（或 `work/nightly/cc-tasks/exp-nlarge/`）；
   - 在**副本**里：把 MGS 的调用条件放宽到覆盖 n=200（例如改成 `else if (n <= 256)` 之类，
     并在 n>128 分支也调用 MGS）；
   - 用仓库的 CPU 仿真 harness 跑 n=200：
     `cd /home/wzh/go/cannjudge/eigh && bash work/dstedc/sim/run.sh 200 2 0 101`（用法见 run.sh 头部注释；
     `[n] [batch] [uplo] [seed] [outfile]`）
     ⚠️ 注意：`run.sh` 编译的是 `submit/code/` 里的源码，若你的副本不在该路径，
     需要自己调 INC 或先把副本放回（**放回前先备份原文件，实验后必须还原**）。
     更安全的做法：用 `OUT=` 指定独立构建目录，并复制一份 run.sh 改 INC 指向副本。
   - 记录：改前（原 MGS 条件）与改后（放宽条件）在 n=200 上的 **pr_V / pr_w / 失配数** 对比。
3. **如果 n>128 被守卫 return**，你可能需要同时临时放宽守卫才能让 n=200 真正跑起来
   （**仅在副本里**）。注意：守卫放宽后 UB 可能溢出 —— 若本地仿真报 UB 越界，如实记录该错误
   并把结论写成「本地无法验证 n=200 数值」，不要强行绕过。
4. **报告（写到 `work/nightly/cc-tasks/t1-REPORT.md`）**：
   - MGS 的调用条件（原文引用 + 你的判断：是否覆盖 n>128）
   - 实验数据表（改前/改后 × n=200 的 pr_V/pr_w/失配）
   - **明确结论**：MGS 能否修好 n=200 的数值？迁移到 GM 模型是否有收益？
   - 你遇到的所有阻塞或不确定性

## 硬约束
- **禁止修改 `/home/wzh/go/cannjudge/eigh/submit/code/` 下的任何文件**（那是线上提交区）。
  只在副本上实验。若你因 harness 限制必须临时改动，**必须先备份、实验后立即还原**，并在报告里说明。
- 禁止改 `versions/`、`docs/`、`CHANGELOG.md`。
- 报告用简体中文。
