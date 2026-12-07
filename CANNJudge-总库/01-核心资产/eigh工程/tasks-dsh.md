# 任务书 · dsh · 调研（Ascend C 工程范式 + 无 NPU 开发验证链）

先完整阅读 `/home/wzh/go/cannjudge/eigh/TASK-BRIEF.md`（共享上下文，含赛题契约/环境坐标/纪律）。

## 你的唯一交付物
`/home/wzh/go/cannjudge/eigh/docs/调研-AscendC工程范式.md`（唯一写区 = 该文件）

## 调研问题（逐条给出**具体证据**，不要泛泛而谈）

1. **标准 Ascend C 算子工程结构**：以 cann-ops-competitions 的 `03_university/submission_example` 与 aclblas 社区任务交付物（`op_api/ op_host/ op_kernel/ tests/ examples/ docs/design.md`）为准，给出**每个目录/文件的职责 + 最小可编译 CMakeLists 要点**。落到 eigh 时应有哪几个文件、各自放什么。
2. **CPU 域孪生调试（Twin Debug）完整实操链**：从零到"能跑一个自研 kernel 并打印结果"的每一步命令（cmake 变量、run 脚本、gdb、printf），以及**已知限制**（SIMT 不支持、BuiltIn 关键字置空、部分 acl 接口打桩）。请在本机 `/home/wzh/go/ascend` 已装 CANN 9.0.0 的环境里**实际尝试跑通**（哪怕是官方最小样例），记录真实命令与输出。
3. **可复用资产清单**（给出 repo + 路径 + 能抄什么/不能抄什么）：
   - `xingtwo/cann-2132-swiglu`（同赛事 swiglu 完整工程 + golden + 离线预检）
   - `Ethon-bit/CANN-BatchMatmulMaxSum`（标准工程骨架 op_host/op_kernel/op_api）
   - `mikoto0418/cann-add-rms-norm-bias`（一键拉 CANNBot 45 skill 的 setup_env.sh）
   - CANNJudge 官方提交 skill `cann-learning-hub/skills/cannjudge-submit`
   - `mojohugo/cannjudge-local-oj`（本地 OJ：编译-计时-profiler 自动化）
4. **eigh 落地的工程要点**：n=512 float32 矩阵 = 1MB，超单核 UB；DataCopy 32B 对齐约束；TbufPool 划分；多核按 n/2 旋转对均分；DataCopyPad 处理非对齐行宽。给出**具体参数建议与出处**。
5. **无 910B 的性能验证途径**：CANNLab / hidevlab 100h / 启智 的接入方式与额度；本机 CPU 域能验证什么、不能验证什么。

## 硬要求
- 报告 ≥250 行，含**可复制的命令块**与**文件树**；每条结论标注来源（URL 或本地路径:行号）
- 第 2 条必须给出"实测命令 + 真实输出摘要"（成功写成功，失败写错误原文 + 卡点分析）
- 末尾写 `## 交接说明`
