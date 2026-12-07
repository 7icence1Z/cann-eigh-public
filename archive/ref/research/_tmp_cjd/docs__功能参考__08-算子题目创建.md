# 算子题目创建

本文档介绍如何在 CANNJudge 平台上创建算子题目，包括配置参数、编写 JSON 定义文件、编写 Python 参考实现、编写 Markdown 说明文档、上传至平台的完整流程，以及各模板生成的文件详解和完整示例。

> **适用人群**：需要在平台上出题的管理员（站点管理员、小组管理员、赛事管理员）。

---

## 一、概述

在 CANNJudge 平台上创建算子题目，需要完成以下步骤：

1. 配置算子运行参数（CANN 版本、模板、迭代次数等）
2. 编写算子 JSON 定义文件
3. 编写算子参考实现（Python）
4. 编写算子说明文档（Markdown）
5. 上传至平台

### 1.1 配置项说明

创建算子题目时，需配置以下参数：

| 配置项 | 字段名 | 说明 | 可选值 |
|--------|--------|------|--------|
| CANN 版本 | `cann_version` | 算子编译和运行使用的 CANN 版本 | `8.5.0`、`9.0.0`、`9.1.0` |
| 算子模板 | `template_type` | 参赛者代码工程模板（详见 1.2） | `custom_template`、`gitcode_template_noopapi`、`gitcode_template_opapi`、`npu_kernel_dev`、`npu_kirin_op`、`hccl` |
| 迭代次数 | `iterations` | judge 运行算子的重复次数，取平均耗时作为性能数据 | 1-20 的整数，默认 5；仅 CANN ≥ 9.0 且非 HCCL/麒麟模板显示 |
| 性能基线 | `use_baseline` | 是否使用基线性能数据对比性能 | `true` / `false`，默认 `false` |
| 排行榜取分 | `ranking_submission_mode` | 排行榜取最新提交还是最优提交 | `latest` 最新提交（默认）/ `best` 最优提交，**创建后不可修改** |
| 难度等级 | `difficulty` | 题目难度等级，用于展示和难度加权计分 | 1-5 的整数，默认 1 |
| 计分方式 | `score_mode` | 测试点计分方式 | 按部分测试点（默认）/ 全量测试（全通过才得分） |
| 标签 | `tags` | 题目标签，逗号分隔 | 用于分类和检索 |
| CANNLab | `enable_cannlab` | 是否为该题目启用 CANNLab 云上开发环境（beta） | `true` / `false`，默认 `false` |
| 核函数模式 | `kernel_pattern` | 核函数模板模式（仅 `npu_kernel_dev`） | `vector`、`cube`、`fused`、`elementwise`、`minimal`、`matrix` |
| 混合比例 | `mix_ratio` | 混合比例（仅 `fused` 模式） | `1,0`、`0,1`、`1,1`、`1,2` |

**配置约束：**

- CANN 版本 < 9.0 时，`gitcode_template_opapi` 不可用
- `gitcode_template_opapi` 以外的模板不支持 JSON 中定义 `op_api` 字段
- HCCL 模板的 CANN 版本固定为 `9.1.0`
- SOC 版本（默认 `kirin9030`）与 DDK 版本（默认 `6.0.1.0`）仅 `npu_kirin_op` 模板需要配置

**性能基线说明：**

- `use_baseline=false`：后台会运行内置的 aclnn 实现作为基线，与参赛者算子耗时对比
- `use_baseline=true`：使用 JSON 中手动填写的基线性能数据（在 testcase 的 `baseline` 字段中指定，单位 μs），不再运行内置 aclnn

### 1.2 算子模板选择

| 模板名称 | 适用 CANN 版本 | 是否含 op_api | 特点 |
|----------|---------------|--------------|------|
| `custom_template` | 8.x / 9.x | 否 | 精简模板，手动编写 tiling.h / host.cpp / kernel.cpp |
| `gitcode_template_noopapi` | ≥ 9.0 | 否 | 完整工程模板，自动生成 op_host/op_kernel 全套代码 |
| `gitcode_template_opapi` | ≥ 9.0 | 是 | 完整工程模板，支持自定义 aclnn 接口（op_api），op_api_name 可与 op_name 不一致 |
| `npu_kernel_dev` | 9.0 | 否 | 算子核函数工程（beta），直接编写核函数，支持 kernel_pattern 和 mix_ratio |
| `npu_kirin_op` | — | 否 | 麒麟算子工程，支持 SOC 版本（Kirin 9030）与 DDK 版本（6.0.1.0）配置 |
| `hccl` | 仅 9.1.0 | 否 | HCCL 集合通信算子模板，需上传模板工程 ZIP |

**选择建议：**

- **简单算子/快速验证**：选择 `custom_template`，文件少，上手快
- **匹配开源仓算子工程**：选择 `gitcode_template_noopapi`，自动生成完整工程，与 CANN 开源仓结构一致
- **需要自定义 aclnn 接口**：选择 `gitcode_template_opapi`，可在 JSON 中定义 `op_api` 字段自定义参数顺序
- **核函数开发**：选择 `npu_kernel_dev`，直接编写 `.asc` 核函数代码，支持底层控制
- **麒麟平台算子**：选择 `npu_kirin_op`
- **HCCL 集合通信算子**：选择 `hccl`（CANN 9.1.0）
- **CANN 8.x 算子**：选择 `custom_template`

### 1.3 出题建议：难度梯度设计

| 难度 | 推荐模板 | 算子类型示例 |
|------|---------|------------|
| 入门 | `custom_template` | Add、Mul 等 element-wise 算子 |
| 中等 | `custom_template` | ReduceSum、Softmax 等 reduction 算子 |
| 进阶 | `gitcode_template_noopapi` | MatMul、Attention 等复杂算子 |
| 挑战 | `gitcode_template_opapi` | 多输出、自定义接口的算子 |

## 二、算子 JSON 定义文件

JSON 文件是算子的核心定义，描述了算子的输入输出规格、属性参数和测试用例。

### 2.1 JSON 结构

```json
{
    "op": {
        "name": "OpName",
        "impl": "FileName:impl",
        "input_desc": [...],
        "output_desc": [...],
        "attr_desc": [...]
    },
    "op_api": {
        "name": "OpName",
        "file_name": "op_name",
        "param_desc": [
            {"name": "x", "param_type": "input", ...},
            {"name": "attr", "param_type": "attr", ...},
            {"name": "y", "param_type": "output", ...}
        ]
    },
    "cpu_cases": [],
    "npu_cases": [...]
}
```

### 2.2 op 字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| `name` | string | 算子名称，PascalCase 格式（如 `ChunkScaledDotKkt`） |
| `impl` | string | 参考实现，格式为 `Python文件名:函数名`（如 `chunk_scaled_dot_kkt:impl`） |
| `input_desc` | array | 输入张量描述列表 |
| `output_desc` | array | 输出张量描述列表 |
| `attr_desc` | array | 属性参数描述列表 |

### 2.3 input_desc / output_desc 字段

```json
{
    "name": "x",
    "type": "required",
    "datatype": ["float32", "float16"]
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `name` | string | 张量名称 |
| `type` | string | `required`（必选）、`optional`（可选）、`dynamic`（动态） |
| `datatype` | array | 支持的数据类型列表 |

### 2.4 attr_desc 字段

```json
{
    "name": "num_classes",
    "type": "optional",
    "datatype": "int",
    "default_value": -1
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `name` | string | 属性名称 |
| `type` | string | `required` 或 `optional` |
| `datatype` | string | `int`、`float`、`string`、`list_int`、`list_float` 等 |
| `default_value` | any | 默认值（可选字段） |

### 2.5 npu_cases 字段

每个测试用例包含 `input`、`output`、`attr`：

```json
{
    "input": [
        {"datatype": "float32", "shape": [128], "range": [0, 1]},
        {"datatype": "int32", "value": [1, 2, 3], "shape": [3]},
        []
    ],
    "output": [
        {"datatype": "float32", "shape": [128]}
    ],
    "attr": [
        {"name": "scale", "value": 1.5}
    ]
}
```

**输入张量字段：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `datatype` | string | 该 case 的数据类型（必须是 `input_desc.datatype` 之一） |
| `shape` | array | 张量形状 |
| `range` | array | 随机生成范围 `[low, high]`，与 `value` 二选一 |
| `value` | array | 显式指定数据值，与 `range` 二选一 |

**关键规则：**

- `datatype`、`shape`、`range`、`value` 建议在同一行写完，保持格式紧凑易读
- **int32/int64 输入如果有语义约束**，必须用 `value` 显式指定合法值，不能用 `range` 随机生成。常见场景：
  - 索引类输入（如类别索引必须在 `[0, num_classes)` 范围内）
  - 有序类输入（如递增序列 `cu_seqlens`）
  - 有特定含义的输入（如 TopK 的 k 值必须 > 0 且 <= shape[dim]）
- **标量输入（is_scalar=true）的 `value` 必须是单个数字**，不能是列表（如 `"value": 5` 而非 `"value": [5]`）
- 可选输入未提供时用 `[]` 表示
- 输入和输出的 dtype 组合必须与算子原型定义一致（如 int64 输入不能配 int32 输出）

**测试用例设计建议：**

| 设计原则 | 说明 |
|---------|------|
| **覆盖不同数据类型** | 至少覆盖 float32 和 float16，进阶可加 bfloat16 |
| **覆盖不同 shape** | 从小维度（如 [128]）到大维度（如 [4, 256]） |
| **边界条件** | 包含边界值和极端情况 |
| **int32/int64 用 value** | 有语义约束的整数输入必须用 `value` 显式指定，不能用 `range` 随机生成 |
| **可选输入** | 部分 case 提供可选输入，部分 case 传 `[]` 不提供 |
| **URL bin 文件** | 可在 case 中添加 `url` 字段指向外部 `.bin` 文件，评测机会自动下载。适用于大体积测试数据 |

### 2.6 精度字段

| 字段 | 含义 | 判定逻辑 |
|------|------|---------|
| `rtol` | 相对误差容限 | `np.isclose(output, gt, rtol, atol)` |
| `atol` | 绝对误差容限 | 同上 |
| `tol` | 错误率容限 | 若 `error_count > total_count * tol` 则判 Wrong Answer |

**各数据类型默认精度：**

| 数据类型 | 默认 rtol | 默认 atol | 默认 tol |
|---------|----------|----------|---------|
| float32 | 1e-4 | 1e-4 | 1e-4 |
| float16 | 1e-3 | 1e-3 | 1e-3 |
| bfloat16 | 1e-3 | 1e-3 | 1e-3 |
| int32/int64 | 0 | 0 | 0（精确匹配） |

> output 中不指定 `rtol`/`atol`/`tol` 时使用上述默认值。当默认精度不满足需求时（如 bf16 算子精度较差），需在 output 中显式指定更大的容限。

### 2.7 cpu_cases 字段

`cpu_cases` 与 `npu_cases` 格式相同，用于 CPU 调试场景：

```json
"cpu_cases": [
    {
        "input": [...],
        "output": [...],
        "attr": [...]
    }
]
```

- 当前版本 `cpu_cases` 通常为空数组 `[]`
- 后续将扩展支持 CPU 调试模式，参赛者可在无 NPU 环境下使用 CPU case 验证算子逻辑正确性
- CPU case 的输入输出格式与 NPU case 完全一致

### 2.8 op_api 字段（仅 gitcode_template_opapi）

当使用 `gitcode_template_opapi` 模板时，需要定义 `op_api` 字段来自定义 aclnn 接口。

**核心概念：**

- `op_api` 定义了 aclnn 接口的参数列表，其输入/属性/输出的**名称、类型、顺序都可以与 `op` 不一致**
- `op_api` 的 `param_desc` 数组按顺序定义了 aclnn 函数的每个参数，每个参数通过 `param_type` 标记是 `input`、`attr` 还是 `output`
- **如果定义了 `op_api`，则 `npu_cases` 的 input/output/attr 必须按 `op_api` 的定义书写**（而非 `op`），因为系统校验时优先使用 `op_api`

**op_api 结构：**

```json
{
    "op_api": {
        "name": "OpName",
        "file_name": "op_name",
        "param_desc": [
            {"name": "x", "param_type": "input", "type": "required", "datatype": ["float32"]},
            {"name": "k", "param_type": "input", "type": "required", "datatype": ["int32"], "is_scalar": true},
            {"name": "dim", "param_type": "attr", "type": "optional", "datatype": "int", "default_value": -1},
            {"name": "values", "param_type": "output", "type": "required", "datatype": ["float32"]},
            {"name": "indices", "param_type": "output", "type": "required", "datatype": ["int32"]}
        ]
    }
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `name` | string | aclnn 接口标识，PascalCase，不含 `aclnn` 前缀（如 `TopK`），**决定生成的函数命名**：`aclnnTopK`、`aclnnTopKGetWorkspaceSize` |
| `file_name` | string | 接口文件名，snake_case（如 `top_k`），**决定生成的文件命名**：L0 接口 `top_k.h`/`top_k.cpp`，L2 aclnn 接口 `aclnn_top_k.h`/`aclnn_top_k.cpp` |
| `param_desc` | array | 参数描述列表，**按 aclnn 函数的参数顺序排列** |

**param_desc 每项字段：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `name` | string | 参数名称 |
| `param_type` | string | `input`、`attr` 或 `output` |
| `type` | string | `required`、`optional` 等（input/output 适用） |
| `datatype` | string/array | 数据类型（input/output 为数组，attr 为字符串） |
| `default_value` | any | 默认值（可选，attr 适用） |
| `is_scalar` | bool | 是否为标量（可选，input/output 适用） |

> **注意**：`op_api` 没有 `param_types` 字段，参数类型由 `param_desc` 中每项的 `param_type` 字段决定。

---

## 三、参考实现 Python 文件

Python 文件提供算子的 CPU 参考实现，用于生成测试数据的 ground truth。

### 3.1 工作机制

- **输入**：后台根据 JSON 中 `npu_cases` 的 `range` 或 `value` 生成 numpy 数组，写入 `.bin` 文件，再以 **numpy ndarray** 作为参数传入 `impl` 函数
- **输出**：`impl` 函数返回 numpy ndarray，后台将其写入 `.bin` 文件作为 ground truth
- **整个数据流都是 numpy**，Python 文件只需处理 numpy 输入出即可

### 3.2 基本格式

```python
import numpy as np

def impl(x, y, scale=1.0):
    """算子参考实现
    
    参数名和顺序必须与 JSON 的 input_desc + attr_desc 一致
    可选输入传 None，可选属性使用默认值
    """
    return (x + y) * scale
```

### 3.3 bf16 处理

PyTorch 的 bfloat16 不能直接与 numpy 互转，需通过 float32 中转：

```python
# numpy bf16 → torch bf16
torch.from_numpy(arr.astype(np.float32)).to(torch.bfloat16)

# torch bf16 → numpy
tensor.to(torch.float32).numpy()
```

### 3.4 可选输入处理

```python
def impl(x, weights=None, num_classes=3):
    if weights is not None and isinstance(weights, (list, np.ndarray)) and len(weights) == 0:
        weights = None
    # ... 计算逻辑
```

---

## 四、算子说明文档（Markdown）

Markdown 文件描述算子的功能、规格和使用方式，会展示在题目详情页。

### 4.1 推荐结构

```markdown
## 算子说明

### 算子功能
描述算子的数学含义和用途

### 输入输出规格

| 张量 | 形状 | 数据类型 | 含义 |
|------|------|---------|------|
| x | [N] | float32/float16 | 输入张量 |
| y | [N] | float32/float16 | 输出张量 |

### 属性参数

| 参数 | 类型 | 默认值 | 含义 |
|------|------|--------|------|
| scale | float | 1.0 | 缩放系数 |

### 功能示例
提供具体的计算示例

### 任务要求
针对不同 Data type 和不同 shape 维度，设计算子逻辑，保证算子精度正确
充分发挥系统带宽能力和并行计算能力，算子性能更优
```

---

## 五、op.name 命名约束

`op.name` 必须满足以下 round-trip 测试：

```
camel2snake(op.name) → to_camel_case(结果) → 必须等于 op.name
```

即经过 `PascalCase → snake_case → PascalCase` 转换后不能丢失信息。**连续大写字母**（如 `KKT`）会被转为 `k_k_t`，再转回时变为 `KKt`，信息丢失。

**安全示例：** `ChunkScaledDotKkt`（每个大写字母后跟小写字母）
**不安全示例：** `OpABC`（连续大写 ABC 会丢失信息）

---

## 六、上传文件清单

创建算子题目时，需要上传以下文件：

| 文件 | 格式 | 必需 | 说明 |
|------|------|------|------|
| 算子 JSON 定义 | `.json` | 是 | 算子输入输出规格、属性、测试用例 |
| 参考实现 | `.py` | 是 | CPU 参考实现，生成 ground truth（HCCL 模板不需要） |
| 模板工程 | `.zip` | 仅 HCCL | HCCL 模板工程包，与 .json 一起上传 |
| 算子说明文档 | `.md` | 是 | 题目描述，展示在详情页 |

**文件命名规则：**

- JSON 文件名与 `op.name` 对应（如 `ChunkScaledDotKkt.json`）
- Python 文件名与 `op.impl` 中的文件名部分一致（如 `chunk_scaled_dot_kkt.py`）
- Markdown 文件名建议与算子名对应（如 `ChunkScaledDotKkt算子.md`）

**编辑已有题目的文件规则：**

- `.py` 与 `.json` 必须同时上传或都不上传
- 修改工程类型、CANN/SOC/DDK 版本时必须同时上传两份文件
- 首次启用 baseline 时必须上传两份文件
- HCCL 题目：不接受 `.py`；修改时 `.json` 与 `.zip` 必须同时上传或都不传；切换到 HCCL 或修改 CANN 版本时必须上传

**创建新版本：**

- 入口：题目管理 → "创建新版本"，版本号默认 `v{当前版本号+1}`（可自定义版本标签）
- 必须上传题目文件；**非题单赛事必须设置题目开始/结束时间**
- 新版本创建后，题目排行榜会出现版本下拉框，可分别查看各版本的排名
- 用于替换有问题的题目同时保留历史版本数据

---

## 七、完整示例

### 7.1 custom_template 示例 — Add 算子

逐元素加法：`z = x + y`，最简单的算子，适合快速验证。

**Add.json：**

```json
{
    "op": {
        "name": "Add",
        "impl": "add:impl",
        "input_desc": [
            {"name": "x", "type": "required", "datatype": ["float32", "float16"]},
            {"name": "y", "type": "required", "datatype": ["float32", "float16"]}
        ],
        "output_desc": [
            {"name": "z", "type": "required", "datatype": ["float32", "float16"]}
        ],
        "attr_desc": []
    },
    "cpu_cases": [],
    "npu_cases": [
        {
            "input": [
                {"datatype": "float32", "shape": [128], "range": [-1, 1]},
                {"datatype": "float32", "shape": [128], "range": [-1, 1]}
            ],
            "output": [
                {"datatype": "float32", "shape": [128]}
            ],
            "attr": [],
            "baseline": 15.2
        },
        {
            "input": [
                {"datatype": "float16", "shape": [1024], "range": [-1, 1]},
                {"datatype": "float16", "shape": [1024], "range": [-1, 1]}
            ],
            "output": [
                {"datatype": "float16", "shape": [1024]}
            ],
            "attr": [],
            "baseline": 18.7
        },
        {
            "input": [
                {"datatype": "float32", "shape": [4, 256], "range": [0, 10]},
                {"datatype": "float32", "shape": [4, 256], "range": [0, 10]}
            ],
            "output": [
                {"datatype": "float32", "shape": [4, 256]}
            ],
            "attr": [],
            "baseline": 42.3
        }
    ]
}
```

**add.py：**

```python
import numpy as np

def impl(x, y):
    return x + y
```

**要点：**
- 两个 required 输入，无属性，结构最简
- 浮点输入用 `range` 随机生成
- output 未指定 `rtol`/`atol`/`tol`，使用默认值（float32: rtol=1e-4, atol=1e-4, tol=1e-4; float16: rtol=1e-3, atol=1e-3, tol=1e-3）

---

### 7.2 gitcode_template_noopapi 示例 — WeightedSoftmax 算子

带权重的 Softmax：`y = weights * softmax(x, dim)`，覆盖可选输入、多种数据类型、属性参数、显式指定精度。

**WeightedSoftmax.json：**

```json
{
    "op": {
        "name": "WeightedSoftmax",
        "impl": "weighted_softmax:impl",
        "input_desc": [
            {"name": "x", "type": "required", "datatype": ["float32", "float16", "bfloat16"]},
            {"name": "weights", "type": "optional", "datatype": ["float32", "float16", "bfloat16"]}
        ],
        "output_desc": [
            {"name": "y", "type": "required", "datatype": ["float32", "float16", "bfloat16"]}
        ],
        "attr_desc": [
            {"name": "dim", "type": "optional", "datatype": "int", "default_value": -1}
        ]
    },
    "cpu_cases": [],
    "npu_cases": [
        {
            "input": [
                {"datatype": "float32", "shape": [4, 128], "range": [-5, 5]},
                []
            ],
            "output": [
                {"datatype": "float32", "shape": [4, 128]}
            ],
            "attr": [
                {"name": "dim", "value": -1}
            ]
        },
        {
            "input": [
                {"datatype": "float32", "shape": [2, 64], "range": [-5, 5]},
                {"datatype": "float32", "shape": [2, 64], "range": [0.5, 2.0]}
            ],
            "output": [
                {"datatype": "float32", "shape": [2, 64]}
            ],
            "attr": [
                {"name": "dim", "value": -1}
            ]
        },
        {
            "input": [
                {"datatype": "float16", "shape": [8, 256], "range": [-3, 3]},
                []
            ],
            "output": [
                {"datatype": "float16", "shape": [8, 256], "rtol": 2e-3, "atol": 2e-3}
            ],
            "attr": [
                {"name": "dim", "value": 1}
            ]
        },
        {
            "input": [
                {"datatype": "bfloat16", "shape": [2, 4, 32], "range": [-3, 3]},
                {"datatype": "bfloat16", "shape": [2, 4, 32], "range": [0.5, 1.5]}
            ],
            "output": [
                {"datatype": "bfloat16", "shape": [2, 4, 32], "rtol": 1e-2, "atol": 1e-2, "tol": 1e-2}
            ],
            "attr": [
                {"name": "dim", "value": -1}
            ]
        }
    ]
}
```

**weighted_softmax.py：**

```python
import numpy as np

def np_to_bfloat16(arr):
    f32 = arr.astype(np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16_bits = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    return (bf16_bits.astype(np.uint32) << 16).view(np.float32)

def impl(x, weights=None, dim=-1):
    # 保存原始 dtype，bf16/fp16 需先转 float32 计算，最后转回原 dtype
    orig_dtype = x.dtype
    is_bf16 = (x.dtype.name == 'bfloat16' or 'bf16' in str(x.dtype))

    if is_bf16 or x.dtype == np.float16:
        x = x.astype(np.float32)

    # 计算 softmax
    x_max = np.max(x, axis=dim, keepdims=True)
    exp_x = np.exp(x - x_max)
    sum_exp = np.sum(exp_x, axis=dim, keepdims=True)
    result = exp_x / sum_exp

    # 乘以权重（可选）
    if weights is not None and isinstance(weights, (list, np.ndarray)) and len(weights) > 0:
        if 'bf16' in str(weights.dtype):
            weights = weights.astype(np.float32)
        elif weights.dtype == np.float16:
            weights = weights.astype(np.float32)
        result = result * weights

    # 转回原始 dtype（gen_data 校验要求输出 dtype 与 JSON output_desc 一致）
    if is_bf16:
        from ml_dtypes import bfloat16
        result = result.astype(bfloat16)
    elif orig_dtype == np.float16:
        result = result.astype(np.float16)

    return result
```

**要点：**
- **可选输入** `weights`：case 1 和 case 3 传 `[]` 表示不提供，case 2 和 case 4 提供权重
- **三种浮点类型**：float32、float16、bfloat16
- **属性参数** `dim`：int 类型，默认值 -1
- **显式指定精度**：case 3 的 output 设置 `rtol=2e-3, atol=2e-3`；case 4 设置 `rtol=1e-2, atol=1e-2, tol=1e-2`
- **bf16 处理**：Python 中 bfloat16 需通过 float32 中转计算
- 可选输入在 Python 中需判断 `None` 和空数组

---

### 7.3 gitcode_template_opapi 示例 — TopK 算子

TopK 算子返回最大的 k 个值和索引，**输出有两个 tensor（values + indices）且参数顺序与默认不同**，需要自定义 `op_api`。

**TopK.json：**

```json
{
    "op": {
        "name": "TopK",
        "impl": "topk:impl",
        "input_desc": [
            {"name": "x", "type": "required", "datatype": ["float32", "float16"]},
            {"name": "k", "type": "required", "datatype": ["int32","int16"], "is_scalar": true}
        ],
        "output_desc": [
            {"name": "values", "type": "required", "datatype": ["float32", "float16"]},
            {"name": "indices", "type": "required", "datatype": ["int32","int16"]}
        ],
        "attr_desc": [
            {"name": "dim", "type": "optional", "datatype": "int", "default_value": -1},
            {"name": "largest", "type": "optional", "datatype": "bool", "default_value": true},
            {"name": "sorted", "type": "optional", "datatype": "bool", "default_value": true}
        ]
    },
    "op_api": {
        "name": "TopK",
        "file_name": "top_k",
        "param_desc": [
            {"name": "x", "param_type": "input", "type": "required", "datatype": ["float32", "float16"]},
            {"name": "k", "param_type": "input", "type": "required", "datatype": ["int32","int16"], "is_scalar": true},
            {"name": "dim", "param_type": "attr", "type": "optional", "datatype": "int", "default_value": -1},
            {"name": "largest", "param_type": "attr", "type": "optional", "datatype": "bool", "default_value": true},
            {"name": "sorted", "param_type": "attr", "type": "optional", "datatype": "bool", "default_value": true},
            {"name": "values", "param_type": "output", "type": "required", "datatype": ["float32", "float16"]},
            {"name": "indices", "param_type": "output", "type": "required", "datatype": ["int32","int16"]}
        ]
    },
    "cpu_cases": [],
    "npu_cases": [
        {
            "input": [
                {"datatype": "float32", "shape": [128], "range": [-10, 10]},
                {"datatype": "int32", "value": 5, "shape": []}
            ],
            "output": [
                {"datatype": "float32", "shape": [5]},
                {"datatype": "int32", "shape": [5]}
            ],
            "attr": [
                {"name": "dim", "value": -1},
                {"name": "largest", "value": true},
                {"name": "sorted", "value": true}
            ]
        },
        {
            "input": [
                {"datatype": "float16", "shape": [4, 64], "range": [-5, 5]},
                {"datatype": "int16", "value": 10, "shape": []}
            ],
            "output": [
                {"datatype": "float16", "shape": [4, 10]},
                {"datatype": "int16", "shape": [4, 10]}
            ],
            "attr": [
                {"name": "dim", "value": -1},
                {"name": "largest", "value": true},
                {"name": "sorted", "value": false}
            ]
        },
        {
            "input": [
                {"datatype": "float32", "shape": [2, 3, 50], "range": [0, 100]},
                {"datatype": "int32", "value": 3, "shape": []}
            ],
            "output": [
                {"datatype": "float32", "shape": [2, 3, 3]},
                {"datatype": "int32", "shape": [2, 3, 3]}
            ],
            "attr": [
                {"name": "dim", "value": -1},
                {"name": "largest", "value": false},
                {"name": "sorted", "value": true}
            ]
        }
    ]
}
```

**topk.py：**

```python
import numpy as np

def impl(x, k, dim=-1, largest=True, sorted=True):
    idx_dtype = np.int32
    if isinstance(k, np.ndarray):
        idx_dtype = k.dtype
        k = int(k.flat[0])
    elif isinstance(k, list):
        k = int(np.array(k).flat[0])
    else:
        k = int(k)

    neg = -x if largest else x

    part_indices = np.argpartition(neg, kth=k-1, axis=dim)
    part_values = np.take_along_axis(neg, part_indices, axis=dim)

    topk_values = np.take(part_values, indices=range(k), axis=dim)
    topk_indices = np.take(part_indices, indices=range(k), axis=dim)

    if sorted:
        sort_order = np.argsort(topk_values, axis=dim)
        topk_values = np.take_along_axis(topk_values, sort_order, axis=dim)
        topk_indices = np.take_along_axis(topk_indices, sort_order, axis=dim)

    if largest:
        topk_values = -topk_values

    return topk_values, topk_indices.astype(idx_dtype)
```

**要点：**
- **op_api 自定义参数顺序**：`param_desc` 按顺序定义了 aclnn 函数的每个参数，参数顺序为 `(x, k, dim, largest, sorted, values, indices)`，而非默认的 `(inputs..., attrs..., outputs...)`
- **标量输入** `k`：`is_scalar: true`，在 JSON 中用 `"value": 5, "shape": []` 表示（标量的 `value` 必须是单个数字，不能是列表）
- **两个输出**：`values`（浮点）和 `indices`（int32），Python 参考实现返回 tuple
- **bool 属性**：`largest` 和 `sorted`，类型为 `"bool"`，值为 `true`/`false`
- **int32 输入用 value**：k 是标量且有语义约束（必须 > 0 且 <= shape[dim]），必须用 `value` 显式指定
- **indices 输出为 int32**：精确匹配（rtol=0, atol=0），无需额外指定精度

---

## 相关文档

- [03-答题与开发](03-答题与开发.md) — 答题界面、工程目录结构
- [07-赛事与题单管理](07-赛事与题单管理.md) — 创建赛事/题单、添加题目
- [场景化指南 - 组织者指南](../场景化指南/CANNJudge组织者指南.md) — 赛事组织全流程
- [场景化指南 - 高校教师指南](../场景化指南/CANNJudge高校教师指南.md) — 高校场景完整指南

