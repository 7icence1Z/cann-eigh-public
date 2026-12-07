# 任务书 · codex · 技术选型（eigh 首版算法与工程方案裁定）

先完整阅读 `/home/wzh/go/cannjudge/eigh/TASK-BRIEF.md`（共享上下文），再读
`/mnt/c/Users/汪子恒/Desktop/cannjudge-项目/P0b-调研/R2-fleet-eigh算法实现.md` 与
`/mnt/c/Users/汪子恒/Desktop/cannjudge-项目/P0b-调研/_原始材料/aclsolverCheevj_task_doc.md`。

## 你的唯一交付物
`/home/wzh/go/cannjudge/eigh/docs/技术选型-v1.md`（唯一写区 = 该文件）

## 必须回答的问题（每条给出**裁定 + 理由 + 定量依据**）

1. **算法裁定**：Jacobi（two-sided, round-robin）vs Householder 三对角 + 隐式 QL vs two-stage。针对判分口径（正交性 ‖QᵀQ−I‖_F ≤1e-4 + 重构误差 ≤1e-4·‖A‖_F，不比对特征向量元素）给出首版裁定与二阶段路线。给出 float32 下正交性误差的量级估算。
2. **精度策略**：
   - 收敛判据（offdiag 范数 / max offdiag，内部 tol 取多少才能对 1e-4 门槛留 10× 余量）
   - 旋转参数数值稳定式（τ, t, c, s 的防溢出/防下溢写法，给出公式与边界处理）
   - 特征值排序算法（在 Ascend C Vector 上怎么做：双调排序/冒泡/向量化）+ Q 列同步置换
   - 最大 sweep 数（结合官方 Cheevj ≤100 与 cuSOLVER 默认 100 / 样例 15）
3. **分核与 Tiling 方案**（给出**可直接写进 kernel 的常量与公式**）：
   - MIX AIC 1:2：VEC 做旋转+Q 累积、CUBE 做 V·Q GEMM 的具体切分
   - `strideN = ceil(n,128)`、`srcN = lda`、`aN = ceil(n,8)`、`numBlocks = GetCoreNumAic()`
   - UB 驻留行数（⚠️ 官方设计写 192KB、另一来源 910B UB=256KB——给出两个方案并标注待实测）
   - TbufPool 划分数（4 行 + 2 tmp）
   - batch ≤64 与 n≤512 的两档处理策略
4. **访存优化四板斧**的落地顺序（一次 DataCopy 多行多做旋转 / DataCopyPad 非对齐 / 双缓冲 / 多核均分），并估算每项收益量级。
5. **性能目标与验收**：官方 Cheevj 目标 0.8×A100（n=512 时 A100 21.13ms）→ 折算到本题（batch≤64）的可接受首版耗时量级。
6. **风险清单**：Top 5 技术风险 + 止损办法。

## 硬要求
- 报告 ≥200 行，含公式与伪码块；所有参数给"取值 + 出处 + 是否待实测"
- 给出**首版实现的函数级结构**（op_host tiling 函数签名、kernel 主循环结构），供 Claude Code 骨架直接落地
- 末尾写 `## 交接说明`
