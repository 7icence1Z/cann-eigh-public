# 调研任务书 R5（执行体：Claude Code）

你是调研执行体。请完成以下调查，并写出报告文件。用中文写作。

## 背景（自包含）

CANNJudge「昇腾AI行业创新大赛——2026电力行业算子专场」比赛：技术栈 CANN 9.0.0 + Ascend 910B，用 Ascend C 从零编写自定义算子。共 10 题，我队主攻 eigh（谱分解），其余 9 题做"合格版"。你负责其中 5 道非线代题 + 综合建议。

## 任务

第一步：先从本地读题，弄清每道题到底算什么。题目详情：
/mnt/c/Users/汪子恒/Desktop/cannjudge-recon/data/prob_*.json（10 题全量 JSON，每题有 desc 字段完整题面）
你要看的 5 题（按 name 字段识别）：swiglu / treeline / firecand / safetybelt / splineconv

第二步：为每道题寻找参考实现或可借鉴项目（开发者社区：GitHub 优先，其次官方文档）：
1. swiglu：SwiGLU 激活的高效实现（PyTorch 源码、flash-attention、llama.cpp、开源推理框架的 CUDA/Triton 实现）——重点：融合算子、向量化、激活函数的工程实现
2. splineconv：样条卷积/样条插值类算法的开源实现（PyTorch spline-conv 项目、样条插值库）
3. treeline / firecand / safetybelt：先读题弄清语义（电力行业），再找对应领域的开源实现或算法参考（输电线路/火险/安全带相关的检测或数值仿真算法）
4. 每题给出：参考项目清单（名称+链接+一句话+可借鉴点+可信度：官方/知名开源/论文/社区）

第三步：综合一节「教材关联建议」：这 5 题分别对应哪些基础知识（电子/体系结构、C 编程、深度学习/数值计算），适合作为教材案例的排序建议。

## 产出

报告写到：/mnt/c/Users/汪子恒/Desktop/cannjudge-项目/P0b-调研/R5-claude-其余题目参考.md
结构：每题一节（题意速览 + 参考项目清单）；最后「教材关联建议」一节。

## 约束

- 只读调查：不安装软件、不改系统、不碰用户其他目录；如需代码用浅克隆（--depth 1）放 /tmp 或只读网页
- 网络：优先直连；失败可试代理 http://127.0.0.1:7890
- 时间预算：90 分钟内完成；报告写完即止
