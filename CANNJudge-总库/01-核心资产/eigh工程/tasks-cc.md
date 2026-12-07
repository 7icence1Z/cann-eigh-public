# 任务书 · Claude Code · eigh 工程骨架（CPU 域可编译）

请先阅读 `/home/wzh/go/cannjudge/eigh/TASK-BRIEF.md`（共享上下文，含 eigh 的精确接口约定）。

## 可写目录
`/home/wzh/go/cannjudge/eigh/src/`（只写这个目录）

## 目标
为该赛题建立一份 Ascend C 自定义算子工程骨架，目录结构建议：

```
src/
├── CMakeLists.txt              # 支持 -DCMAKE_ASC_RUN_MODE=cpu|npu
├── README.md                   # 构建/运行说明
├── op_host/
│   ├── eigh.cpp                # 算子原型注册：输入 A（含 UPLO 属性）→ 输出 eigenvalues, eigenvectors
│   ├── eigh_tiling.h           # tiling 结构体
│   └── eigh_tiling.cpp         # tiling 计算
├── op_kernel/
│   ├── eigh_kernel.cpp         # Ascend C kernel：Jacobi 主循环框架
│   └── eigh_tiling.h
├── op_api/
│   ├── aclnn_eigh.h
│   └── aclnn_eigh.cpp
├── tests/
│   └── test_eigh.py            # 与 scipy.linalg.eigh 对拍的测试脚手架
└── examples/
    └── run_cpu.sh              # CPU 域孪生调试运行脚本草案
```

## 实现要求

1. **UPLO 补全语义**（按 TASK-BRIEF 的公式实现）：`UPLO='L'` 时 `A_eff = tril(A) + tril(A,-1)ᵀ`；未被选中的那一侧三角不参与计算（可含 1e30 量级的填充值），在注释里标注清楚。
2. **kernel 骨架**：Jacobi 迭代要有真实的分块/循环框架与函数分解（如 `LoadTile / ComputeRotation / ApplyRotation / AccumulateQ`）。旋转数学用标准稳定公式：
   `τ=(a_qq−a_pp)/(2·a_pq)`，`t=sign(τ)/(|τ|+√(1+τ²))`，`c=1/√(1+t²)`，`s=t·c`。
   细粒度 Vector API 调用处可留 TODO，但注释要写明该调用什么。
3. **tiling 常量**：`strideN=ceil(n,128)`、`aN=ceil(n,8)`、`numBlocks=GetCoreNumAic()`。UB 容量用宏 `EIGH_UB_SIZE`，默认 `192*1024`，并注释"待实测（192 与 256KB 两说）"。
4. **构建**：目标是
   `cmake -B build -DCMAKE_ASC_RUN_MODE=cpu -DCMAKE_ASC_ARCHITECTURES=dav-2201 && cmake --build build`
   能够通过。若因环境限制无法通过，退而求其次：结构完整 + 编译命令写清 + 记录首个编译错误的原文。
5. **实现方式**：全部数值步骤自研（不调用 CANN 内置的分解类算子接口，也不做 CPU 回退）。
6. **模板对齐**：若本机能访问 `gitcode.com/cann/cann-ops-competitions` 的 `03_university/submission_example`，以其结构为准；否则按上面的结构并在 README 说明。

## 完成标准
- 实际创建 `src/` 下全部文件
- 运行一次构建尝试，把命令与输出写入 `src/README.md` 的"构建验证"一节
- `src/README.md` 末尾写 `## 交接说明`（完成情况 / 遗留 / 下一步）
