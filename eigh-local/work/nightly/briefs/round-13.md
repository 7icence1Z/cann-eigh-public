# 夜间迭代任务书 · 第 13 轮

你在修复一个 CANN 算子（eigh 对称特征值分解）以通过平台 12/12 测试点。
工作目录: /home/wzh/go/cannjudge/eigh

## 背景（当前状态）
- 平台成绩: 12 个 testcase 逐位 pr = [1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]，均分 73.32%
- 目标: 12/12 全 pr=1.0
- 全 0 分的测试点: tc2/tc8 (n=256 batch=4)、tc5/tc11 (n=200 batch=2)
  原因: 当前 kernel 在 n>128 处有「保护 return」，这些形状被直接跳过。

## 本轮方向（planner 已定，批评者已过）
- 方向: 严格锁定 n≤128 精度修复，绝对禁止触碰 n>128 的规模守卫上界（如 `if (n > 128) return;`）、workspace 切片布局及 A/Q 的 UB 驻留模型。具体修改细化到函数与变量级：
1. **强化 `PostMGSAndNormalizeCols(LocalTensor<float>& Q, int32_t n, ...)` 的异常列重正交化**：
   - 在遍历列 `j` (0 <= j < n) 时，先计算当前列范数平方 `normSq` 与前序最大点积 `maxAbsDot = max_{k<j} |Q[:,k]^T Q[:,j]|`。
   - **严格设定干净列守卫阈值**：仅当 `|normSq - 1.0f| > 1e-5f || maxAbsDot > 1e-6f` 时进入写分支（确保已有满分 case 干净列 0 写入、逐位不变）。
   - **升级为两遍 MGS（Two-Pass Modified Gram-Schmidt）**：在异常分支内，循环 `for (int pass = 0; pass < 2; ++pass)`，内层遍历 `for (int k = 0; k < j; ++k)`：每次实时重算 `float dot = DotCol(Q, k, j, n)`（若用 Vector 指令 `Mul`+`ReduceSum`，必须在 `SetFlag<HardEvent::V_S>(event_id)` / `WaitFlag<HardEvent::V_S>(event_id)` 同步后用 `GetValue(0)` 提取标量，严禁复用上一遍的 dot），随后执行 `AxpyCol(Q, j, k, -dot, n)`（即 `Q[:,j] -= dot * Q[:,k]`，注意 `PipeBarrier<PIPE_V>()` 防 RAW 冒险）。
   - **重算范数与安全归一化**：两遍消去后重新计算 `normSq = DotCol(Q, j, j, n)`；若 `normSq < 1e-24f`（严重秩亏/零列坍缩），回退为单位基向量 `e_j` 再做一遍 MGS；否则计算 `invNorm = 1.0f / sqrtf(normSq)` 并更新 `Q[:,j] *= invNorm`。
   - **防编译器优化与精度陷阱**：标量累加或补偿计算需加 `volatile float` 或确保使用 FP32 累加，防止 `-ffast-math` 重排破坏正交性；若 `n` 非 8 对齐（如 n=15, 50），Vector 操作或 `ReduceSum` 必须严格通过 `SetVectorMask` 屏蔽或清零 tail padding 元素（`n` 到 `align_up(n, 8)` 区间），严禁脏数据污染内积。
2. **补齐 `M1DSolve` 路径后处理**：
   - 在 `M1DSolve` 末尾 `M1DBacktransform` 完成且 `PipeBarrier<PIPE_V>()` 同步后、写回 GM（`DataCopy` / `DataCopyPad`）之前，显式调用 `PostMGSAndNormalizeCols(Qout, n, ...)`，复用现有 UB 临时 buffer（不新增 `TBuf` 分配，不改变 UB 水位）。
   - 保持现有每核 workspace 切片公式 `f(n,batch)=align_up(batch_per_core*(24n²+40n+64),512)` 不变，Host tiling 零改动。
- 目标文件: 含 `PostMGSAndNormalizeCols`、`M1DBacktransform` 与 `M1DSolve` 的 kernel 实现文件（如 `linalg_eigh_kernel.cpp` 或对应的 `.h` 内联实现）
- 预期: 修复分治/回溯路径中简并特征值或末列累积误差导致的正交性丢失与范数偏离（如本地 n=128 batch=16 末列范数从 1.066/1.399 恢复至 1.0±1e-6），使 tc1/tc4/tc7/tc10 的 pr 全部推向 1.0；同时 n=64 等已有满分用例（tc6）因干净列守卫不触发写操作而保持二进制逐位一致。
- 验收标准: 本地依次执行：
1. `python3 check_sim.py --n 128 --batch 16 --seed 0 --tol 1e-6`
2. `python3 check_sim.py --n 64 --batch 16 --seed 0 --tol 1e-6`
3. `python3 check_sim.py --n 50 --batch 30 --seed 0 --tol 1e-6`
4. `python3 check_sim.py --n 16 --batch 16 --seed 0 --tol 1e-6`
5. `python3 check_sim.py --n 15 --batch 16 --seed 0 --tol 1e-6`
判据：所有上述命令输出 `pr == 1.0`；正交性误差 `max_{i<j} |Q[:,i]^T Q[:,j]| < 1e-6`；列范数误差 `max_j |‖Q[:,j]‖_2 - 1.0| < 1e-6`；重建误差 `‖A*Q - Q*diag(W)‖_F / ‖A‖_F < 1e-5`；且 n=64 正常列输出与修改前 dump 结果 `md5sum` 逐位一致。
- 风险: 1. 非对齐规模（n=15, 50）若列跨度（stride）与 Vector Mask 尾块未严格对齐清理，会导致 `ReduceSum` 混入 padding 垃圾值，引发越界或范数算错；2. Vector 与 Scalar 混用提取 `dot` 时若遗漏 `V_S` / `S_V` 同步事件配对，会在真实昇腾 NPU 硬件上因流水线竞争读到旧值（本地 CPU 孪生调试无法暴露此问题，这极可能是 n=50 本地全绿但平台失配的根因）；3. 守卫阈值若设得过紧（如 `< 1e-7f`）会误伤原本已通过的列，破坏已有满分 case。

## 审核约束（Gemini 4 审核者给出，必须遵守）
1. 严禁在未修复存量代码（`M1DSolve`/`M1DBacktransform` 及 batch 循环 `evS2`/`ev3S`）的 `V_S`/`S_V`/`V_MTE3` 硬件流水线同步漏洞前盲目追加 `PostMGSAndNormalizeCols`; 2. 若需使用 Vector 指令（`Mul`/`ReduceSum`）处理 UB 中的 `LocalTensor<float> Q`（分配大小为紧凑的 `n*n*sizeof(float)`），列跨度 `n` 非 8 对齐（如 n=15, 50）时严禁对列首地址直接发起 32B 非对齐 Vector 访存，否则真机触发硬件异常或踩踏相邻列; 3. 守卫阈值 `|normSq - 1.0f| > 1e-5f` 必须收紧至 `< 1e-6f` 以消除与验收判据 `|‖Q[:,j]‖_2 - 1.0| < 1e-6` 的逻辑自相矛盾，且严禁在 `n > 50`（`m1Floats = 8`）分支违规复用容量仅 32B 的 `tM1` 作为向量临时缓冲。   ← 审核裁决: REJECT / gemini REJECT: 方案犯了“在 CPU 仿真已全绿的本地算子逻辑上堆砌后处理，去修真机硬件同步竞态/多核踩踏导致的平台失配”的致命方向错误，且紧凑布局 `Q(n*n)` 在非 8 对齐规模下无法直接做列向 Vector 运算、守卫阈值 `1e-5` 与验收标准 `1e-6` 自相矛盾。

## 已知反对意见（P3 批评者建议，advisory；执行时自行权衡，不强制采纳）
- deepseek-v4.1-flash: REJECT - 致命：方案明确不改 `n>128` 守卫，而 tc2/8(n256)、tc5/11(n200) 正被该守卫 `return` 成全 0；整体 PR 被封顶，夜间迭代收益有限。
- 平台失配未解：tc4 平台 1.99% 而本地全绿，方案只猜 `V_S/S_V` 并改后处理，验收却全用本地 `check_sim`，无法证明真机修复。
- 性能风险：异常列两遍 MGS 每遍实时 `DotCol`，复杂度约 O(n³) 且反复 Vector/Scalar 同步，可能拖慢/超时，未给时间预算。
- 验收不足：只覆盖 n≤128 与 n=64 md5，不能保证
- claude-haiku-5-5: REJECT **主要缺陷**

1. **根因不匹配**：已破解事实说明平台失配不是本地算法缺陷，而方案的修复是本地算法层面的正交化。方案自己的风险 2 也承认本地 CPU 无法暴露硬件同步问题，因此本地全绿无法证明平台 tc4 会提升。
2. **验收不能证明目标**：五条本地命令全部在 CPU 孪生上运行，expected 中“推向 1.0”的平台 pr 没有任何验证手段。
3. **自相矛盾**：文中称本地 n=128 末列范数为 1.066/1.399，但同时宣称本地 tc4 等已全绿，两者不能同时成立。
4. **漏掉最大增益**：tc2/8、tc5/11
- glm-5.3-flash: UNKNOWN **方案缺陷：**

- **根因错位（致命）**：已破解事实明示“平台失配非本地算法缺陷（本地全绿）"。方案主体却是本地精度修复（两遍MGS），且验收全在 check_sim（正是本地已绿的判据）——验收通过无法证明 tc1/4/7/10 平台 pr→1.0。风险2自认 V_S/S_V 同步竞态极可能是真因，却只约束**新增代码**，不审计**存量**同步配对，等于没修根因，大概率白耗一次提交（上限50/天）。
- **阈值自相矛盾**：守卫触发线 |normSq−1|>1e-5 宽于验收要求的范数误差<1e-6，误差落在 (1e-6,1e-5] 的列
- gpt-6-luna: REJECT - **守卫与验收矛盾**：`|normSq−1|≤1e-5` 时不修正，但这允许列范数误差约 `5e-6`，无法保证验收要求的 `<1e-6`；点积守卫也同样允许误差恰达 `1e-6`。
- **后处理可能破坏特征对**：MGS 会改动列向量，归一化也会改变向量；除非对应特征值简并或改动足够小，否则可能恶化 `A*Q−Q*diag(W)`。方案没有给出对此的保证。
- 已知平台失配并非本地算法缺陷，单靠本地验收全绿不足以证明此方案能修复根因。

**不值得按当前方案直接执行**；至少先修正守卫与验收标准，并在真机验证重建误差。

VERDICT=REJ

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
- 每次改动前先备份到 `work/nightly/rounds/round-13-pre/`。
- 报告格式: ①改了什么（文件+行号）②本地验收结果（命令+输出摘要）③是否成功 ④若失败，原因。

## 报告
完成后用一段话总结上面 4 点，不要贴大段代码。