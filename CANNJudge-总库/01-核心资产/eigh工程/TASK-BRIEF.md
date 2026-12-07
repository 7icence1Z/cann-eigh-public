# CANNJudge eigh 攻坚 · 共享任务上下文（所有执行体必读）

> 生成：2026-10-10 · 指挥官：Reasonix（主 Agent）· 队伍：U-Illll 的队伍（GitCode: U-Illll）
> 预赛截止 **2026-11-06 12:00**（北京时间）· 决赛 11-15 广州

## 0. 总目标（本轮 30-60 分钟冲刺的任务面）

**为 eigh 算子产出：① 调研报告 ② 技术选型报告 ③ 工程框架骨架（可 CPU 域编译） ④ CPU 参考实现与泛化用例集。**
本轮不是最终交付，是"把 P1 生成阶段的底座一次性铺好"，让后续迭代有真东西可改。

## 1. 赛事与赛题（必须严格遵守的约束）

- 赛事：昇腾AI行业创新大赛——2026电力行业算子专场（CANNJudge 平台评测）
- 技术栈：**CANN 社区版 9.0.0 + Ascend 910B（dav-2201）+ Ascend C 语言**
- 主攻题：**eigh（实对称矩阵谱分解）**——全站 40 队尝试仅 5 队 Pass，是最大窗口；"做对"即护城河
- 提交：每天 ≤50 次；**最新提交计榜**（编译错误也会覆盖，提交前必须本地验证）
- 禁止：调用完整对称特征分解实现（含任何 `/aclnn` 分解类接口）、CPU 回退、只输出部分特征对

### 1.1 eigh 精确接口契约（题面原文要点）

- 输入：`A` 形状 `[*, n, n]`，float32；`n ∈ [1,512]`；batch ∈ [1,64]
- 属性：`UPLO ∈ {'L','U'}`，默认 `'L'`
- 输出：`eigenvalues` `[*, n]` float32 **非降序**；`eigenvectors` `[*, n, n]` float32，**特征向量按列存放**
- **UPLO 补全规则**（关键，不是逐元素读全矩阵）：
  - `UPLO='L'`：`A_eff = tril(A) + tril(A,-1)ᵀ`
  - `UPLO='U'`：`A_eff = triu(A) + triu(A,1)ᵀ`
  - 未选中的三角**可以是任意垃圾大值，不得读取/平均化**
- 特征值互不相同（最小间隔 ≥ 1e-4·‖A_eff‖₂）→ 无需处理重根
- **判分判据**：特征值逐元素 `atol ≤ 1e-4`、`rtol ≤ 1e-4`；特征向量**不逐元素比较**（有整列变号自由度），改为：
  - 正交性 `‖QᵀQ − I‖_F ≤ 1e-4`
  - 重构误差 `‖A_eff − Q·diag(λ)·Qᵀ‖_F ≤ 1e-4·‖A_eff‖_F`
- 12 个 testcase，精度全过才计分（0/1 门禁），分数为性能函数

### 1.2 已确定的战术决策（不要推翻，除非有硬证据）

- 首版算法 = **Jacobi 旋转法（two-sided，round-robin 配对）**——判分看正交性+重构误差，Jacobi 每步精确正交变换最稳；工程 bug 面最小
- 对齐官方 `aclsolverCheevj`（Hermitian 版，实对称是其特例）设计：**MIX AIC 1:2——VEC 做旋转+Q 累积 / CUBE 做 V·Q GEMM**
- 二阶段（性能）才考虑 Householder 三对角+隐式 QL——**首版不做**
- 合规红线：全部数值步骤自研，可借用最基础原语（matmul 等）

## 2. 环境与坐标（本机实测）

| 项 | 值 |
|---|---|
| 工作目录（本轮唯一写区） | `/home/wzh/go/cannjudge/eigh/` |
| CANN 9.0.0 安装 | `/home/wzh/go/ascend`（全组件+simulator+CPU 调试库；Ubuntu 已装成功） |
| 环境激活 | `source /home/wzh/go/ascend/cann/set_env.sh` |
| 编译器 | bisheng（clang 15.0.5）；`msopgen` / `cannsim` / `ccec` 在场 |
| python | 系统 `python3` 3.14.4；备用 `/home/wzh/go/python313/bin/python3.13`（已软链 python3.13） |
| CPU 域编译 | `cmake -B build -DCMAKE_ASC_RUN_MODE=cpu -DCMAKE_ASC_ARCHITECTURES=dav-2201` |
| 910B 云算力 | 赛事邮件申请中；备选 CANNLab / hidevlab 100h / 启智 |
| 官方任务书（Cheevj） | `/mnt/c/Users/汪子恒/Desktop/cannjudge-项目/P0b-调研/_原始材料/aclsolverCheevj_task_doc.md` |
| 目标卡 v1 | `/mnt/c/Users/汪子恒/Desktop/cannjudge-项目/P0b-目标卡/目标卡-v1-草案.md` |
| 已有调研报告 | `/mnt/c/Users/汪子恒/Desktop/cannjudge-项目/P0b-调研/R1~R5*.md` |
| P0a 简报 | `/mnt/c/Users/汪子恒/Desktop/cannjudge-项目/P0a-调研/0*.md` |

> **必读**：动手前先读上面 4 个坐标里的相关文件（尤其 R1生态/R2算法 与 官方 Cheevj 任务书）。
> 网络：可访问外网，但 Google/Bing 对华为站点索引差；GitCode 偶发限流。

## 3. 分工与写区（严禁越界写别人的目录）

| 执行体 | 任务 | 唯一写区 |
|---|---|---|
| **dsh** | 调研：Ascend C 工程范式 + 无 NPU 开发验证链 + 可复用资产 | `docs/调研-AscendC工程范式.md` |
| **codex** | 技术选型：算法裁定 + 精度/排序策略 + 分核 tiling + 性能路径 | `docs/技术选型-v1.md` |
| **Claude Code** | 工程框架骨架（可 CPU 域编译） | `src/**` |
| **pi** | CPU 参考实现 + 泛化用例生成 + 数值自检 | `ref/**` |
| **Reasonix（主）** | 契约、集成、审阅、关键骨架补齐 | `README.md` + 集成 |

## 4. 交付纪律（所有执行体）

1. **先读后写**：先读 §2 坐标里的资料，再动手；禁止臆测 API/路径/文件结构
2. **可持续**：每份产出必须能被下一个执行体直接消费（引用文件用绝对路径）
3. **实证**：任何"跑通了/验证了"必须有命令 + 输出证据；跑不通就如实写"未验证 + 卡点"
4. **不越界**：只写自己写区；需要别处信息就写入自己的报告里作为"请求"
5. **落盘即完成**：产出写进指定文件，最后在文件末尾加 `## 交接说明`（给主 Agent：完成了什么/未完成什么/下一步）
6. **禁止**：把密钥/Cookie 原文写进报告；调用需要授权的接口
