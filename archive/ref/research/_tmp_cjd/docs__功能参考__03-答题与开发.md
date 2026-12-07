# 答题与开发

本文档介绍 CANNJudge 平台的答题界面、工程目录结构、开发流程和草稿保存等功能。

---

## 一、进入答题页面

- 点击题目详情页的 **"开始答题"** 按钮
- 或直接访问 `https://cannjudge.cn/problem/{problemId}/editor`
- 赛事或题目未开始/已结束时，"开始答题"按钮为禁用状态，并提示原因（赛事尚未开始/赛事已结束/题目尚未开始/题目已结束）

> **理论题试卷**（`theory_question`）不走代码编辑器，点击"开始答题"后进入在线答题页，作答流程详见 [12-理论题](12-理论题.md)。

---

## 二、答题界面说明

答题页面分为三个区域：

| 区域 | 说明 |
|------|------|
| 左侧：题目内容 | 算子描述、规格、示例 |
| 中间：工程目录 | 按目录树展示所有模板文件，点击切换编辑 |
| 右侧：代码编辑器 | 在线代码编辑器（Monaco），编辑当前选中文件，支持行号显示、复制代码 |

**文件标签页**：支持多文件同时打开，点击标签切换；文件较多时可折叠目录树；同名文件（不同目录）的标签会带父目录前缀区分。

**查看历史提交代码**：从提交记录进入答题页时（URL 带 `?submissionId=`），编辑器会叠加展示该次提交的文件内容，可查看、修改后再次提交。

---

## 三、工程目录结构

根据算子工程类型不同，目录结构有所区别。

### 3.1 custom_template

最精简的模板，参赛者需手动编写核心文件。

```
op_kernel/
  ├── {op_name}_tiling.h        ← Tiling 数据结构定义
  ├── tiling_key_{op_name}.h    ← Tiling Key 模板参数定义
  ├── {op_name}.cpp             ← Kernel 实现
op_host/
  ├── {op_name}.cpp             ← Host 侧（Tiling计算 + 算子原型定义）
CMakeLists.txt                  ← 顶层编译配置
op_kernel/CMakeLists.txt        ← Kernel 编译配置
op_host/CMakeLists.txt          ← Host 编译配置
```

**文件详细说明：**

| 文件 | 说明 | 参赛者主要编辑 |
|------|------|--------------|
| `op_kernel/{op_name}_tiling.h` | 定义 TilingData 结构体，包含从 Host 传递到 Kernel 的参数（如 totalLength、tileNum 等） | 是 |
| `op_kernel/tiling_key_{op_name}.h` | 定义 TilingKey 模板参数，用于 Kernel 侧按数据类型分支编译 | 否（自动生成） |
| `op_kernel/{op_name}.cpp` | Kernel 核心实现，包含 Init 和 Process 函数，使用 Ascend C API 编写设备侧计算逻辑 | **是（核心）** |
| `op_host/{op_name}.cpp` | Host 侧实现，包含 Tiling 计算（根据输入形状计算切分方案）和算子原型注册（定义输入输出数据类型支持） | **是（核心）** |

**编译方式：** `bash build.sh`

### 3.2 gitcode_template_noopapi

完整工程模板，自动生成全套代码框架，参赛者在框架内填充实现。

```
op_kernel/
  ├── {op_name}_tiling_data.h   ← Tiling 数据结构定义
  ├── {op_name}_tiling_key.h    ← Tiling Key 定义
  ├── {op_name}.h               ← Kernel 类声明
  ├── {op_name}.cpp             ← Kernel 实现
  └── CMakeLists.txt
op_host/
  ├── {op_name}_def.cpp         ← 算子原型定义（输入输出、数据类型）
  ├── {op_name}_infershape.cpp  ← 形状推导
  ├── {op_name}_tiling.cpp      ← Tiling 计算
  └── CMakeLists.txt
examples/
  ├── test_aclnn_{op_name}.cpp  ← 示例测试代码
  ├── run.sh                    ← 示例运行脚本
  └── CMakeLists.txt
tests/ut/
  ├── op_host/                  ← Host 单元测试
  ├── op_kernel/                ← Kernel 单元测试
  ├── run.sh                    ← UT 运行脚本
  └── CMakeLists.txt
build.sh                        ← 编译脚本
CMakeLists.txt                  ← 顶层编译配置
```

**文件详细说明：**

| 文件 | 说明 | 参赛者主要编辑 |
|------|------|--------------|
| `op_kernel/{op_name}_tiling_data.h` | TilingData 结构体定义，Host→Kernel 参数传递 | 是 |
| `op_kernel/{op_name}_tiling_key.h` | TilingKey 模板参数，按数据类型分支 | 否（自动生成） |
| `op_kernel/{op_name}.h` | Kernel 类声明，定义输入输出 Buffer | 是 |
| `op_kernel/{op_name}.cpp` | **Kernel 核心实现**，Init/Process 函数，Ascend C 计算逻辑 | **是（核心）** |
| `op_host/{op_name}_def.cpp` | 算子原型注册，定义支持的输入输出数据类型组合 | 否（自动生成） |
| `op_host/{op_name}_infershape.cpp` | 输出形状推导逻辑 | 否（自动生成） |
| `op_host/{op_name}_tiling.cpp` | **Tiling 计算**，根据输入形状计算切分方案并填充 TilingData | **是（核心）** |
| `examples/test_aclnn_{op_name}.cpp` | 示例代码，展示如何调用 aclnn 接口 | 否（参考用） |
| `tests/ut/op_kernel/{op_name}_data/gen_data.py` | UT 数据生成脚本，调用参考实现生成测试数据 | 否（自动生成） |
| `build.sh` | 一键编译脚本，生成 RUN 包 | 否（后台控制） |

**编译方式：** `bash build.sh`，生成 `custom_opp_*.run` 安装包

### 3.3 gitcode_template_opapi

与 `gitcode_template_noopapi` 结构类似，额外生成 `op_api/` 目录并支持自定义 aclnn 接口参数顺序。

**区别：**

- JSON 中需要定义 `op_api` 字段
- 额外生成 `op_api/` 目录，包含 L0 和 L2 aclnn 接口文件
- `op_api/` 下的文件根据 `op_api` 定义生成，参数顺序可自定义
- **支持 `op_api_name` 与 `op_name` 不一致**：`op_api_name` 可独立编辑，aclnn 头文件会正确打包到 run 包
- 额外生成 `tests/ut/op_api/` 单元测试
- 适用于算子接口参数顺序与默认（inputs → attrs → outputs）不同的场景

**生成的文件与 3.2 相同**，额外增加：

```
op_api/
  ├── {file_name}.h               ← 算子 L0 接口声明
  ├── {file_name}.cpp             ← 算子 L0 接口实现
  ├── aclnn_{file_name}.h         ← aclnn L2 接口声明
  ├── aclnn_{file_name}.cpp       ← aclnn L2 接口实现
  └── CMakeLists.txt
tests/ut/op_api/                  ← API 单元测试
```

其中 `{file_name}` 由 `op_api.file_name` 决定（如 `file_name: "top_k"` → `top_k.h`、`aclnn_top_k.h`），接口参数顺序按 `op_api.param_desc` 定义生成。

### 3.4 npu_kernel_dev（核函数工程）

算子核函数工程模板（beta），直接编写核函数代码，适用于需要底层控制的场景。

```
op_kernel/
  ├── {op_name}.asc               ← 核函数实现（主要编辑）
  ├── judge.asc                   ← 评测脚本（不可修改）
  ├── main.asc                    ← 主入口（不可修改）
  ├── data_utils.h                ← 数据工具头文件（不可修改）
  └── CMakeLists.txt
```

**文件详细说明：**

| 文件 | 说明 | 参赛者主要编辑 |
|------|------|--------------|
| `op_kernel/{op_name}.asc` | 核函数实现，使用 Ascend C 核函数 API 编写 | **是（核心）** |
| `op_kernel/judge.asc` | 评测脚本 | 否（不可修改） |
| `op_kernel/main.asc` | 主入口 | 否（不可修改） |
| `op_kernel/data_utils.h` | 数据工具 | 否（不可修改） |

**配置项：**

| 字段 | 说明 | 可选值 |
|------|------|--------|
| `kernel_pattern` | 核函数模式 | `vector`、`cube`、`fused`、`elementwise`、`minimal`、`matrix` |
| `mix_ratio` | 混合比例（仅 `fused` 模式显示） | `1,0`、`0,1`、`1,1`、`1,2` |
| `chip_type` | 芯片类型 | `910B`（固定） |

> **限制**：`npu_kernel_dev` 模板仅支持 CANN 9.0.0，芯片固定为 910B。根目录允许创建 `.asc` 和 `.h` 文件。

### 3.5 通用说明

> 你只需编辑 `.cpp` 和 `.h` 文件，`CMakeLists.txt` 和 `build.sh` 等由后台控制，不可修改。
>
> 麒麟算子工程（`npu_kirin_op`）与 HCCL 工程的目录结构由模板决定，进入答题界面后以实际展示的文件树为准。

---

## 四、新建与删除文件

参赛者可在答题界面中自行新建和删除文件，灵活组织代码结构。

### 4.1 可新建文件的目录

| 目录 | 允许的文件类型 | 说明 |
|------|--------------|------|
| `op_host` | `.h`、`.cpp` | Host 侧代码 |
| `op_kernel` | `.h`、`.cpp` | Kernel 侧代码 |
| `op_api` | `.h`、`.cpp` | API 层代码（仅 opapi 模板） |
| 根目录（`npu_kernel_dev`） | `.asc`、`.h` | 核函数工程根目录 |

### 4.2 限制规则

- 文件名仅允许字母、数字、下划线、点、连字符，且以字母/数字/下划线开头，长度 1-128
- 最多新建 **20 个**自定义文件
- 受保护文件不可覆盖或删除：`judge.asc`、`data_utils.h`、`main.asc`（核函数模板）
- `CMakeLists.txt`、`build.sh` 等编译配置文件不可新建或修改

### 4.3 操作方式

- **新建文件**：点击目录旁的"+"按钮，输入文件名
- **删除文件**：点击文件旁的"×"按钮，确认后删除（仅可删除自己新建的文件）

---

## 五、云上开发环境（CANNLab，beta）

部分题目开启了 CANNLab 云开发（题目详情页显示 **CANNLab** 入口，理论题无此入口）：

| 功能 | 说明 |
|------|------|
| 我的环境 | 展示你的云端开发环境实例（环境名与状态），面板展开期间每 3 秒自动刷新 |
| 新建环境 | 创建一个新的云上开发环境 |
| 开机 / 关机 | 对实例执行开关机，需二次确认；"开机中/关机中"状态不可操作 |
| 连接 | **WebIDE**：浏览器新标签页直接打开；**VS Code**：通过本地协议拉起本地 VS Code 连接 |

- **前置条件**：已绑定 GitCode 账号；未绑定或授权失效时会引导前往 [个人设置](01-账号管理.md) 绑定或重新授权
- 连接前平台会自动为该题目准备环境（下载题目工程），无需手动同步代码

---

## 六、下载空工程

- 点击 **"下载空工程"** 按钮，下载完整工程包到本地
- 可在本地环境编译调试后再将代码粘贴回在线编辑器提交
- 适合需要本地调试环境的复杂算子

---

## 七、草稿自动保存

- 编辑器内容每 1.2 秒自动保存至浏览器本地存储
- 下次进入同一题目的答题页面时自动恢复草稿
- 也可按 `Ctrl+S` 手动保存草稿

---

## 八、未加入小组时的提交提示

在小组赛事中提交代码时，若用户未加入该小组：

- **允许自由加入的小组**：弹出确认对话框"您不在该小组中，是否加入？"，确认后自动加入小组并提示重新提交
- **不允许自由加入的小组**：提示"该小组不支持自由加入，请联系管理员将您添加至小组"

---

## 九、编码注意事项

| 注意事项 | 说明 |
|---------|------|
| **不要重命名算子** | `op.name` 是赛题约束，修改会导致编译或运行失败 |
| **不要修改 CMakeLists.txt / build.sh** | 编译和运行命令由后台控制 |
| **注意数据类型对齐** | 输入输出的数据类型必须与算子原型定义一致 |
| **注意内存对齐** | Ascend C 中 DataCopy 等操作有对齐要求（通常 32 字节） |
| **bf16 数据处理** | PyTorch 的 bfloat16 不能直接与 numpy 互转，需通过 float32 中转 |
| **int32/int64 输入** | 如果有约束条件，必须用 `value` 显式指定合法值，不能用 `range` 随机生成 |

---

## 十、合法调试方式

- 使用 CANN 提供的 `DumpTensor`、`DUMP_` 等调试宏（仅本地调试有效，线上环境不生效）
- 下载空工程到本地，在本地 NPU 环境编译调试
- 通过提交后返回的 Pass/Wrong Answer 状态判断正确性

---

## 相关文档

- [01-账号管理](01-账号管理.md) — 注册、登录、个人设置
- [02-浏览与导航](02-浏览与导航.md) — 首页、题目列表、赛事列表、小组列表
- [04-提交与评测](04-提交与评测.md) — 提交流程、评测状态、代码限制
- [08-算子题目创建](08-算子题目创建.md) — JSON 定义、Python 实现、模板详解
- [场景化指南 - 开发者指南](../场景化指南/CANNJudge开发者指南.md) — 完整开发流程
