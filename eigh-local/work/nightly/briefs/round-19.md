# 夜间迭代任务书 · 第 19 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]，均分 73.32%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## 本轮方向（planner 已定，批评者已过）
- 方向: 严格锁定 n≤128 精度修复，绝对禁止触碰 n>128 规模守卫、Host tiling、workspace 切片公式及 UB 驻留模型。具体修改細节到函数与变量级：
1. 调用点纠偏与栅栏配对：在 kernel 的 `M1DBacktransform` 执行完毕后、`DataCopyPad` 将 `Qout` 搬出至 GM 之前（约 L2741 附近），必须先插入 `PipeBarrier<PIPE_ALL>()`（或 `SetFlag<HardEvent::V_S>` + `WaitFlag<HardEvent::V_S>`），确保 Vector 单元对 UB 中 `Qout` 的写入完全落盘，再调用 `PostMGSAndNormalizeCols(Qout, n, stride)`。完成后必须插入 `SetFlag<HardEvent::S_MTE3>(eventId)` 与 `WaitFlag<HardEvent::S_MTE3>(eventId)`（或 `PipeBarrier<PIPE_ALL>()`），再执行 `DataCopyPad(gmQ, Qout, copyParams)`。
2. 存储步长（Stride）对齐陷阱纠正（核心修复点）：n=15 和 n=50 为非 8 倍数（FP32 下 32B 对齐要求 stride = ` aligned_n = ((n + 7) & ~7)`，即 n=15 时 stride=16，n=50 时 stride=56）。在 `PostMGSAndNormalizeCols` 及 `M1DBacktransform` 内部标量寻址时，**严禁使用 `r * n + c` 或 `c * n + r`**！必须传入实际对齐步长 `ldq`（若按行存，第 `r` 行第 `c` 列偏移为 `r * ldq + c`；若按列存，第 `j` 列首地址为 `j * ldq`）。修复非对齐规模下跨行/列读写错位导致的末列损坏（直接对应 14/15 和 49/50 的 1 列坏点）。
3. `PostMGSAndNormalizeCols` 标量重正交化强化：在 UB 原位基于 `LocalTensor<float> Qout` 获取 `__ubuf__ float* q_ptr = (__ubuf__ float*)Qout.GetPhyAddr()`，不额外申請任何 UB Tensor（保证 UB 余量 100% 不变）：
   - 对列 `j = 0 ... n-1`：先计算自身范数平方 `norm_sq = sum_{i=0}^{n-1} q[i,j]^2` 及与前序各列 `k < j` 的内积 `dot = sum_{i=0}^{n-1} q[i,k] * q[i,j]`。
   - 触发条件：若 `fabsf(norm_sq - 1.0f) > 1e-6f` 或存在 `k < j` 使得 `fabsf(dot) > 1e-6f`，对该列执行**两遍（Two-pass）经典/修正 Gram-Schmidt 投影**（防止单遍 MGS 在病态特征向量下正交性残差超标）：对 `pass = 0, 1`，遍历 `k = 0 ... j-1`，计算 `s = sum_{i=0}^{n-1} q[i,k] * q[i,j]`，更新 `q[i,j] -= s * q[i,k]`（建议内积累加使用编译器内置高精度或 Kahan 求和防 `-ffast-math` 结合律优化破坏）。
   - 退化零列保护与重归一化：重算 `norm_sq = sum_{i=0}^{n-1} q[i,j]^2`。若 `norm_sq < 1e-20f`（M1DBacktransform 遇到重根或下溢导致的近零列），构造标准基向量 `e_m` 并对前 `j` 列做 MGS 投影以恢复正交基；否则计算 `inv_norm = 1.0f / sqrtf(norm_sq)`，更新 `q[i,j] *= inv_norm`。
4. `DataCopyPad` 尾部脏数据屏蔽：确保 `DataCopyParams` 中 `blockLen = n * sizeof(float)`（字节数精确为 `4*n` 而非 `4*ldq`），防止 UB 中 padding 区域的未初始化 NaN/Inf 污染 GM。
- 目标文件: op_kernel/linalg_eigh.cpp（或实际包含 M1DBacktransform、PostMGSAndNormalizeCols 及 L2741 DataCopyPad(Qout) 的 kernel 实现文件；严禁修改 host 侧 tiling 文件）
- 预期: 1) n=15（tc1/tc7）坏点列修复，通过率从 14/15 升至 15/15（pr=1.0）；
2) n=50（tc4/tc10）坏点列修复，通过率从 49/50 升至 50/50（pr=1.0）；
3) 本地 n=128 batch=16 末列范数异常（1.066/1.399）消除，回归至 1.0±1e-6；
4) n=16/n=64 保持 pr=1.0 不退化；
5) 平台 12 个测试点中 n≤128 的 8 个测试点全部达到 pr=1.0，n>128 的 4 个测试点行为零变化。
- 验收标准: 本地机器验收命令与判据：
1) 静态代码审计（确保未破红线且已加同步）：
   `git diff op_host/` 必须为空；检查 `linalg_eigh.cpp` 中 `n > 128` 守卫条件未被修改；确认 `PostMGSAndNormalizeCols` 前后存在 `PipeBarrier<PIPE_ALL>()` 或 `V_S`/`S_MTE3` 同步指令。
2) 编译算子：
   `bash build.sh --op linalg_eigh`
3) 精度与正交性逐项复跑验证：
   - `python3 check_sim.py --op eigh --n 15 --batch 1 --cases 2 --seed 0`（判据：输出的 `precision_ratio` 必须 == 1.0000）
   - `python3 check_sim.py --op eigh --n 50 --batch 3 --cases 2 --seed 0`（判据：输出的 `precision_ratio` 必须 == 1.0000）
   - `python3 check_sim.py --op eigh --n 16 --batch 1 --cases 2 --seed 0`（判据：`precision_ratio` == 1.0000）
   - `python3 check_sim.py --op eigh --n 64 --batch 1 --cases 2 --seed 0`（判据：`precision_ratio` == 1.0000）
   - `python3 check_sim.py --op eigh --n 128 --batch 16 --cases 1 --seed 0`（判据：`precision_ratio` == 1.0000，且打印正交残差 $\max |Q^T Q - I|_\infty < 10^{-5}$，末列范数 $\in [1-10^{-6}, 1+10^{-6}]$，无 1.066/1.399）
   - `python3 check_sim.py --op eigh --n 200 --batch 1 --cases 1 --seed 0`（判据：确认触发规模守卫安全退出，无 Core Dump 或挂死）。
- 风险: 1) 异步流水踩踏风险：AscendC 中标量单元（Scalar）直接通过指针读写 `LocalTensor` 时，硬件不会自动追踪流水依赖。若漏加 `V_S` 和 `S_MTE3` 同步（或 `PipeBarrier<PIPE_ALL>()`），会导致 `PostMGSAndNormalizeCols` 读到 `M1DBacktransform` 未写完的旧数据，或 `DataCopyPad` 搬出标量未写完的半成品，引发偶发精度抖动。通过强制插入 `PipeBarrier<PIPE_ALL>()` 可彻底规避。
2) 步长（Stride）不匹配风险：若 `Qout` 在 `M1DBacktransform` 中按 `aligned_n`（32B 对齐）排布，而 `PostMGSAndNormalizeCols` 内部仍按紧凑 `n` 寻址，则在 n=15/50 时不仅修不好精度，还会把第 1~n-1 列全部破坏。编码前必须先核对 `M1DBacktransform` 写入 `Qout` 时的行/列步长变量名并保持完全一致。
3) 性能开销风险：标量两遍 MGS 仅在检测到列内积或范数偏差 > 1e-6 时才对该列触发，正常列仅耗费 $O(n^2)$ 检出开销；即便在 n=128 触发末列修正，标量计算量约 $4 \times 128^2 \approx 6.5\times 10^4$ 次 FP32 操作，耗时仅百微秒级，绝不会触发超时。

## 审核约束（Gemini 4 审核者给出，必须遵守）
严禁将 `Q`（`tQ`）的行/列步长改为 `aligned_n = ((n + 7) & ~7)`，因为当前 kernel 中 `pipe.InitBuffer(tQ, n * n * sizeof(float))` 仅按紧凑 `n * n` 分配且 `(void)stride;` 已弃用步长，按 `ldq` 寻址会在 `n=15/50` 时直接造成 UB 缓冲区越界踩踏后续 `tw`/`tM1` 内存; 若需调用 `PostMGSAndNormalizeCols`，其步长参数必须严格等于 `M1DBacktransform` 写入 `Q` 时的实际步长 `n`，且前后必须使用 `PipeBarrier<PIPE_ALL>()` 闭合流水; 标量 MGS 仅允许对满足同一特征值简并簇（如 `fabsf(W[j] - W[k]) < 1e-4f`）的子空间或仅做单列重归一化，严禁无条件对不同特征值的前序全列做 $O(n^3)$ 投影以免破坏特征方程残差 $||AQ - Q\Lambda||$ 及引发超时   ← 审核裁决: REJECT / gemini REJECT: 方案核心假设与当前代码事实严重冲突：`tQ` 缓冲区实际仅分配了 `n * n * sizeof(float)` 紧凑空间而非 `n * ldq`，强行按 32B 对齐步长 `ldq`（如 n=50 时 56）寻址将导致严重的 UB 越界内存踩踏，且跨特征值全列 MGS 投影会破坏特征向量方向并引入 $O(n^3)$ 标量超时风险。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - **性能估算错误**：标量 MGS 检测/修正对所有 `j` 累加是 `O(n^3)`，非方案所称 `O(n^2)`；n=128 batch16 每核多矩阵时标量开销可能达数十 ms，超时风险高。
- **验收不可信**：已破解“平台失配非本地算法缺陷，本地全绿但平台 tc4 1.99%”，方案仅靠本地 `check_sim.py` 无法证明平台 tc4/tc10 修复，预期平台 8 点全 1.0 无依据。
- **DataCopyPad 修复不完整**：只改 `blockLen`，未明确 `srcStride=(ldq-n)*4`、`dstStri
- claude-haiku-5-5: UNKNOWN 
- glm-5.3-flash: REJECT **具体缺陷：**

1. **验收环境错配（致命）**：已破解事实明确 “平台失配非本地算法缺陷（本地全绿但平台 tc4 1.99%）”。方案的全部验收命令都在本地 `check_sim.py` 上跑且本地已基本通过——即验收判据 `pr==1.0` 在修复前大概率就部分成立或与平台失败无关，验收无法证明平台 tc1/tc4 恢复。方案没有提出任何平台侧复跑/对齐手段就宣布 pr 0.93→1.0。

2. **未验证的根因假设**：“stride `r*n+c` vs `r*ldq` 错位” 直接被当作 n=15/50 末列唯一根因，但没有先做定位实
- gpt-6-luna: REJECT - **不值得按现方案直接执行。** 两遍 MGS 会改写特征向量；若列对应不同特征值，投影可能破坏特征方程残差。方案只验正交性/范数，未要求复验特征残差。
- 零列恢复若任意选标准基向量，投影后仍可能为零，导致归一化失败；须选残差范数足够大的基向量并处理失败。
- 复杂度估算错误：逐列计算与所有前列内积的检测本身就是 \(O(n^3)\)，不是 \(O(n^2)\)；“仅百微秒”无依据。

应先核实实际布局与根因，再加入特征残差及退化列验收。

VERDICT=REJECT

## 红线说明（消除歧义）
- **允许**：写本迭代自己的目录（`work/nightly/rounds/round-N-pre/` 快照、`briefs/`、`logs/`、`state/`）。
- **禁止**：改 `versions/`、`docs/`、`CHANGELOG.md`（工程资产），以及**为了让本地跑绿而修改测试脚本/资产**。

## 你要做的事（严格按序，每步先验证再下一步）
1. 先读 `/home/wzh/go/cannjudge/eigh/submit/code/op_kernel/linalg_eigh.cpp` 和 `submit/code/op_host/linalg_eigh.cpp`，
   理解当前分段逻辑（n≤25 dsteqr / 25<n≤50 dstedc-UB / 50<n≤128 dstedc-GM / n>128 return）。
2. 按上面的方向改代码。**只做这一个方向**，不要顺带重构。
3. 改完先跑本地语法验收: `bash /home/wzh/go/cannjudge/eigh/submit/check_build.sh`（必须 exit 0）。
4. 再跑本地仿真验证: `/home/wzh/go/cannjudge/pyvenv/bin/python /home/wzh/go/cannjudge/eigh/work/nightly/verify.py gate`
   （必须全绿）。若涉及大 n，额外跑一次对应形状（见 verify.py sim 用法）。
5. 若本地验收不过，回退你的改动（`git checkout` 或手动还原）并报告失败原因。

## 红线
- **不要**修改 `submit/code` 以外的任何文件（不要动 versions/ docs/ CHANGELOG.md）。
- **不要**提交到平台（提交由主控脚本做）。
- 每次改动前先备份到 `work/nightly/rounds/round-19-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。