# C-04 · batch 循环改成 while 计数形态

## 改动摘要
- 文件：`code/op_kernel/linalg_lstsq.cpp`（基线 `$SRC/work/v13-mixguard/code`）
- diff：**+8 / -4（12 行改动，其中 2 行为解释性注释，实质 6 行）**
  命令：`diff -u <baseline>/op_kernel/linalg_lstsq.cpp <variant>/op_kernel/linalg_lstsq.cpp`（原始输出见 `evidence/c04-kernel.diff`）
- 唯一 hunk 内容（L90 的 `if (blk >= mUsed) return;` 原样保留）：

```diff
         if (blk >= mUsed) {
             return;
         }
-        for (uint32_t b = blk; b < mBatch; b += mUsed) {
-            AscendC::PRINTF("P1 solve b=%d\n", (int32_t)b);
-            SolveOne(b, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol);
-            AscendC::PRINTF("P9 done b=%d\n", (int32_t)b);
+        uint32_t bCur = blk;
+        while (bCur < mBatch) {
+            AscendC::PRINTF("P1 solve b=%d\n", (int32_t)bCur);
+            SolveOne(bCur, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol);
+            AscendC::PRINTF("P9 done b=%d\n", (int32_t)bCur);
+            bCur += mUsed;
         }
```
- 语义等价性：初值 `bCur = blk`、条件 `bCur < mBatch`、体尾 `bCur += mUsed` 与 for 头三段一一对应；
  循环体语句顺序（P1 → SolveOne → P9）不变，所以 PRINTF 的调用次数/顺序逐条等价。
- 数值算法零改动：`tsum_add` / alpha / beta / 回代 / residuals 公式全部原样（diff 仅上述一个 hunk 即可证明）。
- `grep -c "PRINTF" $V/code/op_kernel/linalg_lstsq.cpp` = **7**（基线 7；要求 ≥ 7，未删任何 PRINTF）。
- `grep -n "blk >= mUsed"` → **L90 保留**。
- 合规：`compliance_check.py $V/code` 退出码 **0**，「提交红线（规则1+规则2）0 违规」（见 `evidence/c04-compliance.log`）。

## 本地两档结果（`bash /tmp/vm3-lane/build_and_check.sh $V c04`）
- `[c04/b4] rc=0 [result] attempt=1 wall_ms=195.1  sol_worst_rel=2.119e-06 margin=0.019 bad_sol=0  res_worst_rel=2.408e-07 margin=0.001 bad_res=0  => PASS`
- `[c04/b3] rc=0 [result] attempt=1 wall_ms=396.6  sol_worst_rel=2.086e-05 margin=0.050 bad_sol=0  res_worst_rel=1.718e-07 margin=0.001 bad_res=0  => PASS`
- batch 覆盖核对：b4 档 `P1 solve` × 4 / `P9 done` × 4（b=3,0,2,1 各一次，乱序=多核并发）；
  b3 档 `P1 solve` × 3 / `P9 done` × 3（b=2,1,0）。无重复、无遗漏、P1/P9 严格成对。
- 数值与基线（v13-mixguard）逐位一致：`sol_worst_rel` 2.119e-06 / 2.086e-05 与 `res_worst_rel` 2.408e-07 / 1.718e-07 完全相同。

## 真机预期信号
- 每 batch 恰好一次 `P1 solve b=` 与一次 `P9 done b=`，b 覆盖 `[0, batch)` 且 P1/P9 成对。
- 假设成立（while 形态规避了 for+运行时步长的代码生成缺陷）时：平台 pr 达到基线水平，
  且 batch > mUsed（单核需多轮迭代）场景不再出现「只算首个 batch / 第二轮起算错 / 507035」。
- 若缺陷仍在：预期复现与基线相同的失败信号（pr 劣化或 Runtime Error / VECTOR_CORE_EXCEPTION 507035）。

## falsifies / 能排除什么
- **本地两档都是「每核恰好 1 个 batch」**（b4: mUsed=4=batch；b3: mUsed=3=batch）⇒ while 循环体在本地只执行 **1 次**，
  因此本地 PASS 只证明「单次迭代的结果与基线逐位相同」，**并未执行 `bCur += mUsed` 后的第二/第三轮迭代**。
- 若真机 pr 与基线完全不变：可排除「for 头里 `b += mUsed`（运行时步长）这一代码形态本身导致缺陷」这一具体假设
  （即在语义等价前提下换循环形态无收益），但不能排除 `mUsed < batch` 多轮迭代路径上的其他问题
  （如 UB 缓冲复用、DMA event 跨迭代未同步），因为本地未覆盖该路径。
- 若真机 pr 改善：说明缺陷确与循环形态相关，需进一步用 batch / mUsed > 1 的档位定位到具体迭代。
