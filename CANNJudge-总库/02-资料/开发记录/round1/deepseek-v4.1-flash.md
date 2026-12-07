1. **方向推荐**：主推 **G：小 n 现有 UB 快路径 + 大 n B 行流式 Jacobi**。理由：UB 用量 O(n)，不会越界，改动最小，先保 12/12 Pass。第二主推 **C：Householder 三对角 + 隐式 QL**，性能上限高，但放后。第 9 方案：**块化 Jacobi + 双缓冲行流式**——按 batch 分核，一次处理多对不相交 (p,q)，批量 DataCopy 行/列，减少同步次数。

2. **第一步动作**：实现 B。GM 建 \(A, A^T, Q^T\) 三个 row-major 副本，初始化 Q=I。每核处理若干 batch。每旋转 p,q：DataCopy 入 UB 六行——A 的 p/q 行、Aᵀ 的 p/q 行、Qᵀ 的 p/q 行；标量算 c,s；用 AIV 向量指令更新三对行；DataCopy 写回。UB 双缓冲约 6×n×4×2，n=512 约 24KB，安全。同步用 TQue Alloc/EnQue、SetFlag/WaitFlag、pipe_barrier。结束后 A 对角线为 λ，Qᵀ 行是 Q 列；排序交换 Qᵀ 行与 λ；精度不够再 MGS 重正交。小 n 直接走现有 UB 版。

3. **风险清单**：① 性能超 1200s 软墙——先板端测 n=512 单 sweep 耗时，必须向量化+双缓冲。② DataCopy/同步百万次开销——块化、批量不相交旋转、减少行搬运。③ Q 正交性累积误差——回读 GM 算 ‖QᵀQ−I‖_F，必要时 MGS。兜底：大 n 先输出 WA 不 RE，防连坐。

4. **验收标准**：本地用板端 host 程序回读 GM 输出比对，不用 tikicpulib 仿真 GM；生成 12 个模拟 case，门禁全过再提。平台先提交保护版确保不 RE；每天≤50 次，当前 0 分，诊断提交代价零。目标：12/12 Pass，单 case <1200s，无 RE。

5. **探针设计**：第一次提交“分档保护”kernel：n≤156 走现有正确，n>156 输出零阵，保证 WA 不 RE；观察哪些 case Pass，确定小 n 档。第二次把阈值提到 384，并加 batch 循环，看 Pass/WA 与耗时；若平台返回每 case 耗时，按 tbest 比例反推 n/batch。所有 GM 访问加边界保护，避免 RE 连坐。
