# aclsolverCheevj 算子开发任务书（官方原文）

> 来源：gitcode.com/cann/cann-ops-competitions `04_tasks/01_community-task-2026/docs/202605/aclsolverCheevj_task_doc.md`
> 获取：2026-10-08 夜（raw 直链抓取，全文）；本文件为官方原文落盘（复核用）

## 基础信息

- **技术标签**：算子开发
- **适配硬件**：Atlas A2 训练系列产品
- **开源仓地址**：https://gitcode.com/cann/ops-solver
- **CANN 版本**：算子开源仓指定版本
- **开发语言**：Ascend C

## 任务概述

参考 cuSOLVER 库中的 `cusolverDnCheevj` 接口（https://docs.nvidia.com/cuda/cusolver/index.html#cuSOLVER-function-cheevj），在昇腾 NPU 上基于 Ascend C 编程语言实现功能一致的算子，完成算子设计、开发、测试全流程工作，验收通过后将算子提交至昇腾算子开源仓。

## 算子定义

### 接口定义

```c
void aclsolverCheevj(
    const char *jobz,          // 'N': 仅计算特征值, 'V': 计算特征值和特征向量
    const char *uplo,          // 'U': 上三角, 'L': 下三角
    int n,                     // 矩阵 A 的阶数
    cuComplex *a,              // Hermitian矩阵 A
    int lda,                   // 矩阵 A 的前导维度
    float *w,                  // 特征值数组，按升序排列
    cuComplex *work,           // 工作空间数组
    int lwork,                 // 工作空间大小
    float *rwork,              // 实数工作空间数组
    int *info,                 // 输出信息：0=成功, >0=未收敛, <0=参数错误
    const syevjInfo_t params   // Jacobi算法参数配置（容忍度、最大扫描次数等）
)
```

### 功能描述

使用 Jacobi 方法计算 Hermitian 矩阵 A 的特征值和（可选）特征向量：`A * V = V * diag(w)`，其中 w 为按升序排列的特征值数组，V 的列为对应的特征向量。

### 数据类型

- 输入矩阵：单精度复数浮点数（complex64，即 cuComplex）
- 特征值：单精度浮点数（float32）
- 特征向量：单精度复数浮点数（complex64）
- 数据格式：列主序（Column-Major）

## 核心开发要求及验收标准

### 功能实现要求

1. 与 cuSOLVER `cusolverDnCheevj` 核心功能完全对齐，支持单精度复数数据类型。
2. 必须支持仅计算特征值（jobz='N'）和计算特征值及特征向量（jobz='V'）两种模式。
3. 必须支持上下三角模式（uplo='U'/'L'）。
4. 特征值必须按升序排列。
5. 必须实现算子泛化功能，满足各类合法输入场景的计算需求，验收阶段将采用泛化数据进行验收。

### 测试标准

测试用例覆盖**常规场景、边界场景**等所有功能场景；自验证报告完整、可复现，所有测试用例执行通过。

### 性能要求

算子整体性能需与 0.8 倍 GPU（A100）持平：

| N | jobz | uplo | GPU A100耗时(ms) | GPU A100 GFLOPS |
|---|------|------|-------------------|-----------------|
| 512 | V | U | 21.130 | 16.9 |
| 1024 | V | U | 87.717 | 32.6 |
| 2048 | V | L | 483.208 | 47.4 |
| 1024 | N | U | 8.293 | 172.6 |

### 精度要求

参考 https://gitcode.com/cann/ops-solver/tree/master/test/cgetri 编写测试用例，使得 Ascend C 算子结果和 python 实现结果一致。

### 文档规范要求

1. 算子设计文档按模板填写（[design_template.md](https://gitcode.com/cann/cann-competitions/blob/master/04_tasks/01_community-task-2026/resources/design_template.md)），内容完整、格式规范，且必须通过评审；
2. 自验证报告覆盖所有功能场景，含测试用例执行日志/截图、整体测试通过截图、性能数据截图；
3. README 文档内容完整、规范。

## 验收规则与流程

### 提交验收申请（三类交付件）

1. 昇腾开源算子仓 fork 的个人代码仓链接（算子工程代码、README、多组 aclnn 调用测试代码）；
2. 算子自验证报告；
3. 华为评审通过的算子设计文档（按模板填写）。

### 验收结果反馈

验收以提交申请时代码为准，72 小时内反馈。

### PR 申请合入

验收通过后在昇腾算子开源仓提交 PR，合入 https://gitcode.com/cann/ops-solver/tree/master/experimental。

## 参考资料

1. 文档类：Ascend C 算子开发文档 / 算子开发接口文档（hiascend.com）
2. 课程类：Ascend C 在线课程 / cuSOLVER Cheevj 参考（NVIDIA 文档）
3. 代码样例：https://gitcode.com/cann/ops-solver/tree/master/experimental

## 环境获取

1. 开源仓提供 100 小时免费时长（及时关闭，耗前保存备份）
2. hidevlab notebook 算力：https://hidevlab.huawei.com/online-develop-intro?from=hiascend
3. 额外资源联系昇腾小助手

## 特别注意事项

1. 严格遵循 Ascend C 编程规范；
2. 交付件提前完成自验证；
3. 开发前阅读【社区任务】流程及注意事项 https://gitcode.com/org/cann/discussions/39

---
*（落盘复核结论：与 R4 转述一致——算法=Jacobi、复数 complex64、列主序、性能表数值无误、泛化验收明确。R4 所述"round-robin / MIX AIC 1:2 / strideN 参数"等内容属"设计文档"范畴——需从后续设计文档原文（或 CSDN 镜像）进一步核对，本任务书未含这些细节。）*
