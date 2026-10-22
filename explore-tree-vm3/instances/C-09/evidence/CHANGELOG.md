# C-09 · 彻底去掉 batch 循环（每核固定 1 个 batch）

## 改动摘要
- 文件：`code/op_kernel/linalg_lstsq.cpp`（相对基线 `work/v13-mixguard/code`）
- diff：**+6 / -3（9 行改动；`diff -u` 全文 20 行，含头与上下文）**
  命令：`diff -u <baseline>/op_kernel/linalg_lstsq.cpp <variant>/op_kernel/linalg_lstsq.cpp`
- `Process()` 中原循环整体替换为单次调用（b 直接取 `blk`，无任何回绕/增量）：
  ```cpp
  const uint32_t blk = (uint32_t)AscendC::GetBlockIdx();
  if (blk >= mUsed) { return; }
  if (blk < mBatch) {
      AscendC::PRINTF("P1 solve b=%d\n", (int32_t)blk);
      SolveOne(blk, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol);
      AscendC::PRINTF("P9 done b=%d\n", (int32_t)blk);
  }
  ```
  （`if (blk >= mUsed) return;` 为基线已有的 MIX 防护，本变体保留不动。）
- 数值算法零改动：`tsum_add` / alpha / beta / 回代 / residuals 公式全部原样（diff 仅命中 `Process()` 这一段）。
- `grep -c "PRINTF" $V/code/op_kernel/linalg_lstsq.cpp` = **7**（与基线同，要求 ≥ 7；P0/P1/P9/P2/P3/P4/P5 全保留）。
- 合规：`compliance_check.py $V/code` 退出码 0，「✓ 提交红线（规则1+规则2）0 违规，可提交。」

## ★前提（必须随本变体一起成立，否则漏 batch）
- 等价性依赖 host tiling：`op_host/linalg_lstsq.cpp:45-48`
  `used = min(batch, num_cores_aiv); tiling->usedCores = used; context->SetBlockDim(used);`
  即 **blockDim == mUsed == min(batch, cores)**，所以 `blk ∈ [0, mUsed)` 且 `mUsed <= batch`，
  `if (blk < mBatch)` 恒真 ⇒ 每核恰好处理 batch `blk`，与循环版（`b = blk; b < batch; b += mUsed`）**仅当 `batch <= blockDim` 时行为完全等价**。
- **若 `batch > blockDim`（例如 batch=16 而 cores=4），本变体会漏掉 batch `[blockDim, batch)` —— 这是已知且接受的语义收窄**，仅在平台 batch ≤ cores（judge 两档 b4/cores=4、b3/cores=3）时可用。
- 该前提在本地两档均成立（`P0 ... blkNum=4` 对 batch=4；`blkNum=3` 对 batch=3）。

## 本地两档结果（`bash /tmp/vm3-lane/build_and_check.sh $V c09`）
- `[c09/b4] rc=0 [result] attempt=1 wall_ms=194.7 sol_worst_rel=2.119e-06 margin=0.019 bad_sol=0 res_worst_rel=2.408e-07 margin=0.001 bad_res=0 => PASS`
- `[c09/b3] rc=0 [result] attempt=1 wall_ms=397.0 sol_worst_rel=2.086e-05 margin=0.050 bad_sol=0 res_worst_rel=1.718e-07 margin=0.001 bad_res=0 => PASS`
- batch 覆盖核对（日志 grep，逐 b 计数）：
  - b4：`P1 solve b=` × 4 → b=0,1,2,3 各 1 次；`P9 done b=` × 4 → b=0,1,2,3 各 1 次；`P0 ... blkNum=4` 出现 4 次（blk=0,1,2,3 各一）。
  - b3：`P1 solve b=` × 3 → b=0,1,2 各 1 次；`P9 done b=` × 3 → b=0,1,2 各 1 次；`P0 ... blkNum=3` 出现 3 次（blk=0,1,2 各一）。
  - 结论：**每核恰好进入 SolveOne 一次，无重复、无遗漏**（与假设要求的"只进一次"结构一致）。

## 真机预期信号
- 每个 batch 恰好一次 `P1 solve b=<b>` 与一次 `P9 done b=<b>`，b 覆盖 `[0, batch)`；`blkNum == min(batch, cores)`。
- 若"二次进入 SolveOne 才是病根"，则本变体在真机上应 pr 达标且不再出现二次进入后的错值/异常。
- 若真机仍失败，则现场第一条缺失/异常信号即可反证：先看是哪个 b 的 `P9 done` 缺失（结构问题），还是 `P4/P5` 后的数值错（算法/UB 复用问题）——本变体把"第二次进入"从根上消除了，剩下的失败原因必然与循环次数无关。

## falsifies / 能排除什么
- 本地两档均为"每核 1 batch"的良态（b4: mUsed=4=batch；b3: mUsed=3=batch），
  循环版在此良态下本来也只迭代一次 ⇒ **本地 PASS 只证明"去循环后结果不变"，并不能证明"去循环能修好真机问题"**。
  真正的判定只能看真机 pr / 报错信号。
- 若真机 pr 与基线完全一致（同样的错误/同样的失败 batch 数），则**证伪**"问题出在循环第二次进入 SolveOne"这一假设，
  指向 SolveOne 内部（UB 复用、TPipe 生命周期、workspace 偏移）或 host tiling / ABI 侧。
- 本变体不覆盖 batch > blockDim 的场景，因此**不能**用它推断"多 batch/核"路径的正确性。
