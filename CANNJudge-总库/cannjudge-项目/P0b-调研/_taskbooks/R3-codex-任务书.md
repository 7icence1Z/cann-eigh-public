# 调研任务书 R3（执行体：codex / gpt-6-luna）

你是调研执行体。请完成以下调查，并写出报告文件。用中文写作。

## 背景（自包含）

CANNJudge「昇腾AI行业创新大赛——2026电力行业算子专场」比赛：技术栈 CANN 9.0.0 + Ascend 910B，用 Ascend C 语言从零编写自定义算子（禁止调用现成分解实现、禁止 CPU 回退）。我队主攻 eigh（实对称矩阵谱分解），并计划完成其余线性代数题的合格版：pinv（截断 SVD 伪逆）、lstsq（最小二乘）、solve（线性求解）、det（LU 行列式）。

题目详情（本地 JSON，可读）：/mnt/c/Users/汪子恒/Desktop/cannjudge-recon/data/prob_6ab0ff0ab0477ec41e34ea53.json（eigh）等同目录下 prob_*.json（10 题全量）。

## 任务：这 5 个数学算子的"算法实现级"参考项目调查

对 eigh / det / pinv / lstsq / solve 各找 2-4 个**具体可借鉴的实现项目**（GitHub/官方源码链接优先），并说明可借鉴点：

1. eigh（重点）：
   - LAPACK syev/dsteqr 的源码结构与算法分步（Householder 三对角化 + 隐式 QL/QR）
   - Eigen 的 SelfAdjointEigenSolver（三对角化路线）
   - cuSOLVER 的 syevj（Jacobi 路线）与 syevd（分治路线）——nvidiagithub 的 cuSOLVER 文档链接
   - MAGMA 的对称特征值实现
   - 重点：**并行/分块/批量（batch）工程细节**、收敛与 deflation 控制、精度保持技巧
2. det：LU 分解参考（LAPACK getrf 源码结构、Eigen PartialPivLU、部分主元策略）
3. pinv：SVD 伪逆（LAPACK gesdd/gesvd 结构、Eigen BDCSVD/JacobiSVD 的路由策略、阈值截断细节）
4. lstsq：QR 最小二乘（LAPACK gels、Eigen ColPivHouseholderQR、Householder QR 分块）
5. solve：LU/QR 线性求解（LAPACK getrs、Eigen LU/QR 分解）

特别要求：
- 优先收集**面向 SIMD/多核/加速器**的实现或文档（不是纯标量 CPU 代码）——如 GPU 实现的分块策略说明、批量小矩阵的实现（n<=512、batch<=64 场景）
- 每项标注：名称 + 链接 + 一句话内容 + 可借鉴点 + 可信度标签（官方实现/知名开源/论文）

## 产出

报告写到：/mnt/c/Users/汪子恒/Desktop/cannjudge-项目/P0b-调研/R3-codex-数学五连参考.md

结构：每算子一节（参考项目清单）；最后写「综述：对 Ascend C 实现的映射建议」——哪些算法结构适合移植到 UB 分块/SIMD 架构、哪些策略不适用及原因。

## 约束

- 只读调查：不安装软件、不改系统、不碰用户其他目录；如需查看代码仓库用浅克隆（--depth 1）放 /tmp，或只读网页
- 网络：优先直连；失败可试代理 http://127.0.0.1:7890
- 时间预算：90 分钟内完成；报告写完即止
