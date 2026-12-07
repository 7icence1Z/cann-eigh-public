# 调研 · Ascend C 工程范式 + 无 NPU 开发验证链（面向 eigh）

> 执行体：**dsh** · 任务书 `tasks-dsh.md` · 生成时间 2026-10-10
> 本机：Ubuntu x86_64（无 NPU）· CANN 社区版 **9.0.0** @ `/home/wzh/go/ascend`
> 目标算子：**eigh**（实对称矩阵谱分解）· CANNJudge 电力行业算子专场 · 预赛截止 2026-11-06 12:00
>
> **证据等级约定**（全文遵守）：
> - 【实测】= 本机真实命令 + 真实输出（原文摘录），可复现
> - 【源码】= CANN 9.0.0 安装包内文件 + 行号，可复核
> - 【官方】= 华为/赛事官方文档或官方仓库原文（给 URL）
> - 【社区】= 社区仓库/文章（给 URL，注明可信度较低）
> - 【推断】= 我的推理，**未验证**，需后续实测

---

## 0. TL;DR（给主 Agent / codex / CC / pi 的速用结论）

| # | 结论 | 证据等级 | 出处 |
|---|---|---|---|
| 1 | **本机没有 cmake、没有 gdb、没有 sudo**；cmake 可用 `pip install cmake` 补（已验证 4.4.4）；gdb **补不上**（需 root），CPU 域调试只能用 printf | 【实测】 | §1.2 |
| 2 | CPU 域孪生调试**已在本机完整跑通**，两条路径都通：官方 CMake（`Ascend/samples` 的 `kernel_invocation/Add/CMakeLists.txt`）+ 手工 g++/tikicpulib | 【实测】 | §3.3 §3.4 |
| 3 | **自研 Jacobi eigh kernel 已在 CPU 域跑通并打印结果**：8×8 对称阵，1 个 sweep 收敛，特征值非降序，`‖QᵀQ−I‖_F=1.43e-7`、重构误差 `9.42e-7`，判分口径双双 PASS | 【实测】 | §3.5 |
| 4 | **910B（dav-2201）UB = 192KB 物理 / 184KB 可用**，三源交叉验证一致 → 目标卡 v1 §2.3 的 "192KB vs 256KB 冲突" **正式关闭**：192KB 是 910B，256KB 是 910A/310P，与 910B 无关 | 【实测】+【源码】 | §5.1 |
| 5 | **MIX 核在 CPU 域会 fork 出 3 倍进程**（blockDim=N → N 个 AIC + 2N 个 AIV）；AIV 的 `GetBlockIdx()` 返回 `0..2N-1`，`GetTaskRation()=2`。**这是 MIX AIC 1:2 设计最容易被本地仿真"骗过"的坑** | 【实测】+【源码】 | §3.4 §5.4 |
| 6 | 官方社区任务（aclsolverCheevj）**已存在 3 份真实设计文档**（willooo / xiao--hai / zzkuner），其中 willooo 的 tiling 参数与目标卡 v1 §2.3 完全一致 | 【官方】 | §5.5 |
| 7 | ★★ **CANNJudge 平台侧只认两种工程**：`npu_kernel_dev`（提交**一个 `kernel.asc`** + 可选根目录 `.h`）或传统算子工程（只读 **4 个文件**）。**社区仓那套 `op_api/op_host/op_kernel/tests/examples/docs` 不是提交接口** —— 动手写代码前必须先用官方 skill `info`+`download` 确认 `code_template` | 【官方】全文实抓 | §2.0 §2.5 |
| 8 | ★★ **本机已有"仿真性能"通路**：`tools/simulator/dav_2201/lib/` 下 `libruntime_camodel.so` / `libnpu_drv_camodel.so` 齐备，`CMakeASCInformation.cmake:88-105` 已把 `-DCMAKE_ASC_RUN_MODE=sim` 的链接写好 → **不必等云端，今天就能做 SIMD 指令级性能仿真**（`msopprof` 本体需另取）。CPU 域**只能验精度；性能走 sim + 真机** | 【实测】+【源码】+【官方】 | §6.1 §6.3 |
| 9 | **任务书勘误**：P0a/目标卡 记的"hidevlab 100h 免费"是误记 —— 官方 Cheevj 任务书里"100 小时"属于**开源仓**入口，hidevlab 自身是"**每人初始 100 卡时**"。且组委会申请（`zhouyicheng@gccorg.com`，每队 ≤3 次）是**唯一与评测同构的 910B 真机** | 【官方】原文 | §6.0 §6.2 |
| 10 | 可复用资产：`xingtwo/cann-2132-swiglu` **实抓 404 不存在**；`mikoto0418/cann-add-rms-norm-bias` **是最值钱的仓**（内含整套 CANNBot skills：直调模板 / 性能最佳实践 / memcheck / 环境自检） | 【实测】 | §4 |

---

## 1. 环境实测基线

### 1.1 环境激活与工具清单【实测】

```bash
source /home/wzh/go/ascend/cann/set_env.sh
```

> ⚠️ 注意：**不能**写成 `source ... | head` 或放进管道，否则 source 在子 shell 执行，环境变量不会生效（我第一次就踩了这个）。
> 也不要用 `sh set_env.sh`（`append_env` 用了 bash 语法）。

激活后真实输出（摘）：

```
ASCEND_TOOLKIT_HOME=/home/wzh/go/ascend/cann-9.0.0
ASCEND_HOME_PATH=/home/wzh/go/ascend/cann-9.0.0
ASCEND_OPP_PATH=/home/wzh/go/ascend/cann-9.0.0/opp
PATH 头部：/home/wzh/go/ascend/cann-9.0.0/bin
          /home/wzh/go/ascend/cann-9.0.0/tools/ccec_compiler/bin
          /home/wzh/go/ascend/cann-9.0.0/tools/profiler/bin
LD_LIBRARY_PATH 头部：/home/wzh/go/ascend/cann-9.0.0/lib64
                      /home/wzh/go/ascend/cann-9.0.0/lib64/plugin/opskernel
                      /home/wzh/go/ascend/cann-9.0.0/devlib
```

工具可用性（`which` 实测）：

| 工具 | 路径 | 状态 |
|---|---|---|
| `bisheng` | `/home/wzh/go/ascend/cann-9.0.0/bin/bisheng` | ✅ |
| `ccec` | `.../bin/ccec` | ✅ |
| `msopgen` | `.../bin/msopgen` | ✅ |
| `cannsim` | `.../bin/cannsim` | ✅ |
| `gcc` / `g++` | `/usr/bin/gcc` `g++` (GNU 15.2.0) | ✅ |
| `make` | `/usr/bin/make` | ✅ |
| **`cmake`** | —— | ❌ **NOT-FOUND** |
| **`gdb`** | —— | ❌ **NOT-FOUND** |
| **`msdebug` / `mssanitizer`** | —— | ❌ **NOT-FOUND** |

### 1.2 关键工具缺失与补齐方案【实测】

**（a）cmake 缺失 → 可补**

本机没有任何系统 cmake（`/usr/local/bin` 下只有 chromedriver/reasonix/nsys；`find / -maxdepth 4 -name cmake -type f` 为空）。
`apt-get` 不可用（`sudo -n true` 报 *"The 'no new privileges' flag is set, which prevents sudo from running as root."*）。
可用方式（**已验证**）：

```bash
python3 -m venv /tmp/v
/tmp/v/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple cmake
/tmp/v/bin/cmake --version        # → cmake version 4.4.4
```

> 影响：**CC（工程骨架）与 pi（参考实现）若要跑 CMake，必须先自己装 cmake**。建议统一到项目脚本里，不要假设 `cmake` 在场。
> 注意 pip 会打印 `WARNING: The directory '/home/wzh/.cache/pip' ... cache has been disabled`——无害。

**（b）gdb 缺失 → 补不上（真卡点）**

无 root、无 sudo、`apt-get download` 无缓存包。因此官方文档的 gdb 单步调试（见 §3.9）**在本机无法执行**，CPU 域调试只能退化为 `printf` 路径。**这是本报告唯一的硬阻塞，已写入交接说明。**

**（c）msdebug / mssanitizer 缺失**

`tools/` 下有 `msaicerr`、`msobjdump`、`ascend_system_advisor/asys`、`profiler`、`simulator`、`show_kernel_debug_data`，但没有 `msdebug`/`mssanitizer` 二进制。目标卡 §1.3 里的"mssanitizer 对齐扫描"**暂时无法在本机执行**。

### 1.3 沙箱与 IO 约束【实测】

| 约束 | 实测证据 | 对工作的影响 |
|---|---|---|
| `$HOME` 只读 | `touch /home/wzh/.dsh_probe` → `Read-only file system` | CPU 域跑时不掉日志：`[LOG_WARNING] can not create directory, directory: /home/wzh/ascend/log, possible reason: No such file or directory.[ascendc_acl_stub.cpp][check_interface:342]` |
| `/tmp` **每次 bash 调用重置** | 上一次调用写的 `/tmp/probe/marker`，下一次 `cat` → `No such file or directory` | 任何"写文件→编译→运行"必须**在同一个 shell 调用内完成**（heredoc 一把梭）；后台任务产生的 /tmp 内容不会保留 |
| 工作区可写 | `touch /home/wzh/go/cannjudge/eigh/.probe` → OK | 只写 `docs/调研-AscendC工程范式.md`（纪律） |
| 外网可用 | `curl -o /dev/null -w %{http_code}` → pypi 镜像 200、gitcode 200、`api.github.com` 200、`raw.githubusercontent.com` 200（路径错时返回 404 而非连接失败） | 可直连 GitHub API / GitCode API 抓原文 |

---

## 2. 调研问题 1：标准 Ascend C 算子工程结构

> ⚠️ **本节最重要的一句话先说**：**"社区仓交付结构" ≠ "CANNJudge 平台提交结构"**。
> 平台侧真实契约见 **§2.0**（本报告实抓官方 skill 原文），它决定了 eigh 到底该产出一个 `kernel.asc` 还是 `op_host/op_kernel` 四件套。
> §2.1 及之后讲的是"社区/赛事归档仓"的结构，用于写 README/design.md 与赛后开源，**不要拿它去对齐提交接口**。

### 2.0 ★ CANNJudge 平台侧提交契约（**官方 skill 实抓原文，最高优先级**）

来源：`https://gitcode.com/cann/cann-learning-hub/tree/master/skills/cannjudge-submit`
（实抓文件：`SKILL.md` / `README.md` / `references/kernel-project.md` / `cannjudge_cli.py` / `login.sh` / `project_files.py` 等，均 HTTP 200）

SKILL.md 原文（工程类型分流的权威表述）：

| 类型 | 主要代码形式 | 提交内容 |
|---|---|---|
| **`npu_kernel_dev`** | 根目录 `kernel.asc`，直接调用 `run_kernel(...)` | `files: [{path, content}]` |
| **传统算子工程** | `code/op_host`、`code/op_kernel`（也可直接指向 code） | `tiling_h`、`tiling_key_h`、`host_cpp`、`kernel_cpp`（**四字段**） |

> 原文：*"以网站 `problem.code_template` 为分流依据；`--project-type auto` 为默认，**不凭目录名推测题目类型**。"*
> 原文：*"核函数题…使用 `ops-direct-invoke-flash` 指导核函数设计，**保留题目下载的调用接口和构建框架，不能改成默认的 PyTorch 注册工程**。"*
> 原文：*"**核函数工程不需要伪造 op_host/op_kernel 目录，也不应塞进旧 kernel_cpp 字段。**"*

**（A）`npu_kernel_dev` 核函数工程 —— 下载包真实结构**（`references/kernel-project.md` 原文，已按 Add 题实际下载/提交/评测验证）：

```
CMakeLists.txt         只读构建配置
kernel.asc             ★可编辑核函数及 run_kernel 入口（唯一需要写的东西）
main.asc               只读本地调用程序
data_utils.h           只读 I/O 辅助代码
run.sh                 只读运行脚本
scripts/               只读数据生成、golden 与验证程序
```

约束（原文）：
- `kernel.asc` **被平台主程序 include**，**不新增 `main()`、include guard 或 `#pragma once`**；
- `TensorInfo` / `TensorGroupInfo` **由框架预定义**；
- 接口形态（Add 题示例，**其他题目的输入/输出/属性可能不同，每次重新读模板**）：
```cpp
extern "C" void run_kernel(
    GM_ADDR x1, const TensorGroupInfo& info_x1,
    GM_ADDR x2, const TensorGroupInfo& info_x2,
    GM_ADDR y,  const TensorGroupInfo& info_y,
    int64_t availableCoreNum, aclrtStream stream);
```
- dtype 编码**来自模板**（如 `0=float32`、`1=float16`、`5=int32`），**不能套用 `ge::DataType` 数值**；
- Host 侧用 `shape/dtype/availableCoreNum` 做切分，在传入 `stream` 上启动 NPU 核函数，**不从 CPU 读张量代算**；
- 提交文件：读当次在线模板的**全部 editable 文件**，可额外加**根目录**合法 `.asc`/`.h` 辅助文件；
  文件名 1~128 字符，字母/数字/下划线开头，其余可含字母数字下划线连字符点；
- **禁止额外提交 `judge.asc`、`main.asc`、`data_utils.h`**；排除构建/测试/日志/二进制/会话凭据；
- 只读文件被改动 → CLI **停止**而不是静默忽略；必须还原原模板；
- 工程元数据 `problem_id` 与目标不一致 → 停止（防误投同名题）。

提交 payload（原文 JSON）：
```json
{
  "problemId": "题目ID",
  "userId": "当前会话用户ID",
  "files": [
    {"path": "kernel.asc", "content": "源码内容"},
    {"path": "add_tiling.h", "content": "辅助头文件内容"}
  ]
}
```
→ `POST /api/submissions/submit`，响应 `data.submissionId`。

**（B）传统算子工程 —— 平台只读 4 个文件**
`op_kernel/*_tiling.h`、可选 `tiling_key_*.h`、`op_host/*.cpp`、`op_kernel/*.cpp`；
匹配到多个文件会停止（避免误选）。

**（C）平台 CLI 操作面**（原文，**每一条都直接影响我们的提交流程**）：

```bash
pip install requests                       # 仅 RSA 方式另需 pycryptodome
python3 cannjudge_cli.py login             # 终端隐藏输入；--captcha 仅在明确需要时加
python3 cannjudge_cli.py info     --problem-url "<题目URL>"
python3 cannjudge_cli.py download --problem-url "<题目URL>" --output ./add-work
python3 cannjudge_cli.py submit   --problem-url "<题目URL>" --project-dir ./add-work/project --dry-run
python3 cannjudge_cli.py submit   --problem-url "<题目URL>" --project-dir ./add-work/project --no-wait
python3 cannjudge_cli.py query    --submission-id ID
python3 cannjudge_cli.py rank     --problem-id ID
python3 cannjudge_cli.py logout
python3 -m pytest tests -q
```

关键纪律（原文摘）：
- 会话存 `~/.cannjudge/session.json`，**Windows DPAPI 加密，POSIX 权限 600**；**Windows 会话不能复制到 Linux 用**；最长 7 天。
- 成功状态是 **`Pass`**（兼容旧 `Accepted`）；`Fail`/`Wrong Answer`/`Compile Error`/`Runtime Error`/超时都要看平台 `msg`。
- **`--dry-run` 只显示文件列表与 SHA-256，不发源码**；`prepare_submission` 也是干跑。
- **默认提交后等待 120 秒**（`--max-wait` 可调，`--no-wait` 后分次查）；**不把 `Running` 当完成**。
- *"没有 NPU 环境时，可用在线评测承担编译和真机验证，但**不能把静态/CPU 检查表述为 NPU 通过**。"*
- *"对修改代码的提交不自动重试。网络超时或缺少 submissionId 时先查询该账号在该题目的提交记录。"*

> **对 eigh 的直接结论**：
> 1. **第一步必须是 `info` + `download` 把 eigh 题的模板拉下来，看 `code_template` 字段**，再决定走 `npu_kernel_dev` 还是传统工程。
> 2. 若 eigh 是 `npu_kernel_dev`：交付面**极小**（一个 `kernel.asc` + 可选根目录 `.h`），**不存在 `op_api/op_host/op_kernel` 的完整树**——这与 §2.1 的社区仓契约是两回事。
> 3. 若 eigh 是传统工程：只需要 4 个文件（`*_tiling.h` / `tiling_key_*.h` / `op_host/*.cpp` / `op_kernel/*.cpp`），`tests/`、`examples/`、`op_api/` **不进提交**（但本地自测仍需要）。
> 4. **提交前用 `--dry-run` 过一遍**，这是"每天 ≤50 次 / 最新提交计榜 / 编译错误也会覆盖"约束下最便宜的保险。

### 2.1 社区仓/赛事归档仓的目录契约（原文）——**用于 README/design.md 与赛后开源，不用于提交接口**

**（A）CANN 社区任务交付结构**（最贴近任务书里"acllblas 交付物"的说法）——原文出处：
<https://gitcode.com/cann/cann-ops-competitions/blob/master/04_tasks/01_community-task-2026/README.md>

```
{算子任务编号}-{算子名称}/{TeamName}/
├── docs/                   # 文档目录
│   ├── aclnn{OpName}.md    # API接口文档（必选，任务完成时）
│   └── design.md           # 设计文档（必选）
├── examples/               # 示例代码（必选）
├── op_api/                 # API实现（可选）
├── op_host/                # Host端实现（必选）
├── op_kernel/              # Kernel实现（必选）
├── tests/                  # 测试用例（可选）
├── CMakeLists.txt          # 构建配置（必选）
└── README.md               # 算子说明（必选）
```

设计文档模板：`04_tasks/01_community-task-2026/resources/design_template.md`
> 这解释了 `tasks-dsh.md` 里 "op_api/ op_host/ op_kernel/ tests/ examples/ docs/design.md" 这个清单的来源。

**（B）`cann-ops-competitions` 竞赛作品提交契约**（赛事归档仓侧，不是 CANNJudge 平台侧）：
<https://gitcode.com/cann/cann-ops-competitions/blob/master/CONTRIBUTING.md>

```
submissions/{team-id}_{school}_{work-title}/
├── README.md          # 必选：作品详细说明（团队信息/技术方案/CANN 特性应用/性能指标/运行说明）
├── code/              # 必选：源代码（src/、scripts/、requirements.txt）
├── model/             # 可选
├── results/           # 可选
└── docs/              # 可选
```

**（C）`submit_code/submit_code.sh`**（仓库根，官方提交脚本）：交互式读取 GC 账号/密码、拼装 README、调用平台 API、`IMPL_MAX_LINES=200`（限制实现片段展示行数）、`API_RETRY_COUNT=3`。
> 抓取证据：`curl https://raw.gitcode.com/cann/cann-ops-competitions/raw/master/submit_code/submit_code.sh` → HTTP 200，前 60 行含 `readonly CONNECT_TIMEOUT=15` / `readonly IMPL_MAX_LINES=200` / `read_secret()` 等。
> **注意**：这是"赛后把作品 PR 回社区仓"的脚本，**不是** CANNJudge 判题提交入口。CANNJudge 的正式提交入口见 §2.5 与 §6。

### 2.2 真实提交工程实证【官方·抓取原文】

从 `cann-ops-competitions` 里找到一份**结构完整**的真实 Ascend C 算子提交（算子天梯赛 2026 July）：

`01_official/cann-ops-ladder-2026/July/chunk_scaled_dot_kkt/submissions/dhltat/`

```
CMakeLists.txt                       # 顶层：find_package(ASC REQUIRED) + npu_op_package(TYPE RUN)
build.sh                             # 顶层构建脚本：bash build.sh [--soc=…] [-u 跑 UT] [-e 跑 example]
README.md
op_host/
  CMakeLists.txt
  chunk_scaled_dot_kkt_def.cpp       # 算子原型定义（OpDef / 输入输出与属性）
  chunk_scaled_dot_kkt_infershape.cpp# shape 推导
  chunk_scaled_dot_kkt_tiling.cpp    # tiling 计算
op_kernel/
  CMakeLists.txt
  chunk_scaled_dot_kkt.cpp           # kernel 入口（<<<>>> 侧）
  chunk_scaled_dot_kkt.h             # kernel 类实现
  chunk_scaled_dot_kkt_tiling_data.h # Host↔Kernel tiling ABI（POD struct）
  chunk_scaled_dot_kkt_tiling_key.h  # TilingKey 枚举
tests/
  ut/                                # 单元测试
examples/
  CMakeLists.txt
  run.sh                             # 需要 NPU 才能跑
  test_aclnn_chunk_scaled_dot_kkt.cpp# aclnn 调用样例
```

抓取证据（GitCode API，`ref=master`）：
```
GET https://api.gitcode.com/api/v5/repos/cann/cann-ops-competitions/contents/01_official/cann-ops-ladder-2026/July/chunk_scaled_dot_kkt/submissions/dhltat/op_host?ref=master
→ HTTP 200，返回 4 个 entry（CMakeLists.txt / *_def.cpp / *_infershape.cpp / *_tiling.cpp）
```

### 2.3 每个目录/文件的职责

| 路径 | 职责 | eigh 对应 |
|---|---|---|
| `CMakeLists.txt`（顶层） | `find_package(ASC REQUIRED)`、`npu_op_package(${package_name} TYPE RUN CONFIG INSTALL_PATH ...)`、`add_subdirectory(op_host|op_kernel)` | 同构 |
| `op_host/*_def.cpp` | 算子原型：输入/输出/属性（dtype、format、shape 约束）+ `OP_ADD` 注册 | eigh：`A`(float32,[*,n,n]) / `UPLO`(attr,'L'/'U') / `eigenvalues` / `eigenvectors` |
| `op_host/*_infershape.cpp` | 输出 shape 推导 | `eigenvalues=[*,n]`、`eigenvectors=[*,n,n]` |
| `op_host/*_tiling.cpp` | tiling 计算（分核/分块/UB 预算），写 tiling struct 到 GM | 见 §5.3 §5.5：`strideN/srcN/numBlocks/aN/UB 预算` |
| `op_kernel/*_tiling_data.h` | Host↔Kernel 的 **POD ABI**（`BEGIN_TILING_DATA_DEF` / `REGISTER_TILING_DATA_CLASS`） | 同上字段 |
| `op_kernel/*_tiling_key.h` | TilingKey 枚举（不同分支编译期分派） | `UPLO_L/UPLO_U` × `n 大小档` |
| `op_kernel/*.h` | kernel 类：`Init` / `Process` / `CopyIn` / `Compute` / `CopyOut` + `TPipe`/`TQue`/`TBuf` 声明 | eigh 的 Jacobi 主循环放这里 |
| `op_kernel/*.cpp` | `extern "C" __global__ __aicore__ void xxx(...)` 入口，实例化算子类 | 同构 |
| `op_kernel/CMakeLists.txt` | `npu_op_kernel_sources(...)` + `npu_op_kernel_library(... TILING_LIBRARY cust_optiling)` + `npu_op_package_add` | 同构 |
| `op_api/` | aclnn 两层接口（可选；不填则用 `${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp` 自动生成） | CANNJudge 走 aclnn 时**必须**提供 |
| `tests/ut/` | UT（CPU 域可跑，无需 NPU） | eigh 的泛化用例入口 |
| `examples/` | 端到端调用样例（**需要 NPU**，`run.sh` 里 `-e`） | 上 910B 后的冒烟 |
| `docs/design.md` | 设计文档（必选） | 建议直接抄 §5.5 的三份 Cheevj design 结构 |

### 2.4 最小可编译 CMakeLists 要点（三套并存，别混）

CANN 9.0.0 安装包内**同时存在三套 CMake 体系**，用途完全不同：

| 体系 | 位置 | 触发方式 | 用途 |
|---|---|---|---|
| **① 框架化算子工程** | `$ASCEND_HOME_PATH/tools/tikcpp/ascendc_kernel_cmake/fwk_modules/`（由 `lib64/cmake/asc-config.cmake` 暴露） | `find_package(ASC REQUIRED)` + `npu_op_*` 系列函数 | 生产算子：`op_host`+`op_kernel`+aclnn 打包成 `.run` |
| **② Kernel 直调（legacy）** | `$ASCEND_HOME_PATH/x86_64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake` | `include(.../ascendc.cmake)` + `ascendc_library()` | 单算子调试/CPU 域孪生 |
| **③ tikicpulib 直用** | `$ASCEND_HOME_PATH/tools/tikicpulib/cmake/cpudebug-config.cmake` | `find_package(tikicpulib REQUIRED)` + `tikicpulib::<soc>` | **官方 kernel_invocation 样例的 CPU 侧** |

**① 的最小骨架**（模板原文：`$ASCEND_HOME_PATH/tools/new_op_project_template/custom_op/CMakeLists.txt`）：
```cmake
cmake_minimum_required(VERSION 3.16.0)
project(opp)
find_package(ASC REQUIRED)
set(package_name ${vendor_name})
npu_op_package(${package_name} TYPE RUN CONFIG INSTALL_PATH ${CMAKE_BINARY_DIR}/)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/framework)
    add_subdirectory(framework)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    add_subdirectory(op_host)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
    add_subdirectory(op_kernel)
endif()
```
配套 `CMakePresets.json`（同目录）要点：`CMAKE_CXX_STANDARD 17`、`ASCEND_CANN_PACKAGE_PATH`、`ASCEND_COMPUTE_UNIT`（**本机必须改成 `ascend910b`**，模板默认是占位符 `__ASCEND_COMPUTE_UNIT__`）、`ENABLE_TEST`、`vendor_name`。
`build.sh`（同目录）要点：`opts=$(python3 $ASCEND_HOME_PATH/tools/tikcpp/ascendc_kernel_cmake/fwk_modules/util/preset_parse.py ./CMakePresets.json)`；cmake <3.19 走 `-S . -B build_out $opts`，≥3.19 走 `--preset=default`。

**② 的 CPU 域开关**（官方文档给的就是这一行）：
```bash
cmake -B build -DCMAKE_ASC_RUN_MODE=cpu -DCMAKE_ASC_ARCHITECTURES=dav-2201
```
`dav-2201` = Ascend910B(A2)。源码依据：`$ASCEND_HOME_PATH/x86_64-linux/tikcpp/ascendc_kernel_cmake/asc_modules/CMakeASCInformation.cmake:107-175`。
该文件把 cpu 模式的**全部编译/链接细节**写死了，等价手工命令见 §3.2。

**③ 的最小骨架**（官方样例原文，见 §3.1）：
```cmake
find_package(tikicpulib REQUIRED)
add_executable(${smoke_testcase}_cpu ${CMAKE_SOURCE_DIR}/main.cpp ${CMAKE_SOURCE_DIR}/${smoke_testcase}.cpp)
target_link_libraries(${smoke_testcase}_cpu PRIVATE tikicpulib::${product_type} ascendcl)
target_compile_options(${smoke_testcase}_cpu PRIVATE -g)
```

### 2.5 eigh 落地时的文件树建议（**按平台类型分两种，先确认 `code_template`**）

**前置动作（必须，10 分钟）**：用官方 skill 把 eigh 题拉下来看类型
```bash
pip install requests
python3 cannjudge_cli.py login                       # 终端隐藏输入
python3 cannjudge_cli.py info     --problem-url "<eigh 题目URL>"
python3 cannjudge_cli.py download --problem-url "<eigh 题目URL>" --output ./eigh-work
# 看 eigh-work/project/.cannjudge-project.json 里的 code_template 字段
```
- 若 `code_template == "npu_kernel_dev"` → 走 **方案 A**
- 否则（传统算子工程）→ 走 **方案 B**
- **两条路都要在本机 CPU 域验证数值逻辑**，CPU 域验证单元统一放 `cpu_debug/`（**不进提交**）

**方案 A · `npu_kernel_dev` 核函数工程（交付面最小）**
```
<下载包>/                       ← cannjudge_cli.py download 产出，只读文件不要动
├── CMakeLists.txt   (只读)
├── main.asc         (只读)
├── data_utils.h     (只读)
├── run.sh           (只读)
├── scripts/         (只读：数据生成 + golden + 验证)
├── kernel.asc       ★ 唯一要写的文件：含 run_kernel(...) 与全部 Jacobi 逻辑
└── eigh_jacobi.h    ★ 可选：根目录合法 .h 辅助文件（允许提交）
# 提交：files = [模板全部 editable 文件] + [新增的根目录 .asc/.h]
# 禁止：judge.asc / main.asc / data_utils.h；不要加 main()、include guard、#pragma once
```
> ⚠️ `kernel.asc` 是 **ASC 语言**（不是 `.cpp`）：需要 `--npu-arch=dav-2201` 之类编译选项，
> 参考 §4.3 `ascendc-direct-invoke-template` 的 `CMakeLists.txt` 写法（`project(x LANGUAGES ASC CXX)`）。
> **风险**：本报告 §3 的 CPU 域实测用的是 `.cpp` + tikicpulib 路径；`.asc` + `--run-mode=cpu` 的 CPU 域验证
> **我未实测**（这是 §7 风险表 **R8**，也是交接说明"未完成"第 5 条）。

**方案 B · 传统算子工程（平台只读 4 个文件）**
```
src/                                 # 本地开发全量树（= §2.1 社区契约，便于写 README/design.md）
├── CMakeLists.txt                   # find_package(ASC REQUIRED) + npu_op_package(TYPE RUN)
├── build.sh / CMakePresets.json     # 记得把 ASCEND_COMPUTE_UNIT 从占位符改成 ascend910b
├── op_host/
│   ├── CMakeLists.txt
│   ├── eigh_def.cpp                 # A:[*,n,n] f32, UPLO∈{L,U}, λ:[*,n] 非降序, Q:[*,n,n] 按列
│   ├── eigh_infershape.cpp
│   └── eigh_tiling.cpp              # strideN/srcN/numBlocks/aN + UB 预算（§5.3/§5.5）
├── op_kernel/
│   ├── CMakeLists.txt
│   ├── eigh.cpp                     # ★ 提交字段 kernel_cpp
│   ├── eigh.h                       # 被 .cpp include（平台只收 .cpp，头文件要能一起编过）
│   ├── eigh_tiling_data.h           # ★ 提交字段 tiling_h（Host↔Kernel POD ABI）
│   └── eigh_tiling_key.h            # ★ 提交字段 tiling_key_h（UPLO_L/U × n 档）
├── op_api/aclnn_eigh.{h,cpp}        # 本地保留；平台四字段不含 op_api
├── tests/ut/test_eigh.cpp           # 本地保留；平台不提交
└── examples/                        # 本地保留；平台不提交（需 NPU）

cpu_debug/                           # ★ CPU 域孪生调试专用（不进提交）
├── CMakeLists.txt                   # find_package(tikicpulib REQUIRED) + tikicpulib::ascend910B1
├── main.cpp                         # 造数据 → ICPU_RUN_KF → 算正交性/重构误差（= 判分公式）
└── eigh_kernel.cpp                  # include ../op_kernel/eigh.h，同一份算法逻辑
```

> **关键工程建议（两条路都适用）**：把 Jacobi 算法主体写成**纯头文件**（`eigh_jacobi.h` / `op_kernel/eigh.h`），
> 让「提交入口」与「CPU 域验证入口」include 同一份。
> 这样"CPU 域验过的数值逻辑"就是"上板跑的数值逻辑"，避免双份实现漂移。
> **注意 ASC 与 C++ 的语法差异**（`[aicore]` 属性 vs `__aicore__` 宏置空），若两边语法不能共存，
> 用 `#if defined(ASCENDC_CPU_DEBUG)` 包一层薄适配，**但算法主体必须只有一份**。

---

## 3. 调研问题 2：CPU 域孪生调试完整实操链（**本机实测**）

### 3.0 先厘清两种机制（别混为一谈）

| 机制 | kernel 由谁编译 | 关键宏 | 官方文档说法 |
|---|---|---|---|
| **A. tikicpulib / ICPU_RUN_KF** | **宿主 g++**（kernel 被当作普通 C++ 函数） | `ASCENDC_CPU_DEBUG=1` `__CCE_KT_TEST__=1` `_GLIBCXX_USE_CXX11_ABI=0` | 《CPU域孪生调试》"CPU侧验证核函数" |
| **B. ASC 语言 + `--run-mode=cpu`** | **bisheng（ASC 语言）**，`<<<>>>` 由 `cpu_debug_launch.h` 转义 | `-DCMAKE_ASC_RUN_MODE=cpu` → `--run-mode=cpu` | 同上，CMake 小节 |

两者最终都链接 `tools/tikicpulib/lib64/**` 与 `tools/cpudebug/lib64/**`，运行期都会 fork 子进程。
本报告**两条都实测过**（A 见 §3.2/§3.4/§3.5，B 的官方 CMake 版本见 §3.1/§3.3）。

官方文档原文（本地已抓取快照）：
`/mnt/c/Users/汪子恒/Desktop/cannjudge-项目/P0b-调研/_scratch/docs/CPU域孪生调试.md`
URL: <https://www.hiascend.com/document/detail/zh/canncommercial/latest/programug/Ascendcopdevg/atlas_ascendc_10_0073.html>
另见官方技术文章快照 `_scratch/docs/一文掌握Ascend_C孪生调试_官方技术文章_昇腾社区.md`。

### 3.1 路径 B（官方 CMake）：从零到跑通的每一步

**Step 0 · 装 cmake（本机必需，见 §1.2）**
```bash
python3 -m venv /tmp/v && /tmp/v/bin/pip install cmake
```

**Step 1 · 取官方 CMakeLists（原文，96 行）**
```bash
curl -sS -o CMakeLists.txt \
  "https://raw.githubusercontent.com/Ascend/samples/master/cplusplus/level1_single_api/4_op_dev/6_ascendc_custom_op/kernel_invocation/Add/CMakeLists.txt"
```
> 官方样例的真实位置：`Ascend/samples` → `cplusplus/level1_single_api/4_op_dev/6_ascendc_custom_op/kernel_invocation/{Add,Add_tile,MatMul,TopK,kernel_template}/`
> （P0a 简报里记的 `kernel_invocation/CMakeLists.txt` 不存在，实际每个算子一个子目录，各带一份 CMakeLists.txt。用 GitHub trees API 实测确认。）

**Step 2 · 按约定放三个文件**：`${smoke_testcase}.cpp`（kernel）、`main.cpp`（host）、`CMakeLists.txt`。

**Step 3 · 配置 + 只编 CPU 目标（不要编 ALL，否则会尝试调 `ccec` 编 NPU）**
```bash
source /home/wzh/go/ascend/cann/set_env.sh
/tmp/v/bin/cmake -S . -B build \
    -Dsmoke_testcase=eigh_demo \
    -Dproduct_type=ascend910B1 \
    -Dcore_type=AiCore \
    -Dinstall_path=$ASCEND_HOME_PATH
/tmp/v/bin/cmake --build build --target eigh_demo_cpu -j4
./eigh_demo_cpu
```
> `product_type=ascend910B1` 是**新的**：官方样例的 `run.sh` 只映射了 `ascend910→Ascend910A` / `ascend310p→Ascend310P1`，
> 但 `cpudebug-config.cmake` 里 `PRODUCT_TYPE_LIST_V220_` 含 `ascend910B1`（→ 归一化到 target `tikicpulib_ascend910B1`），所以直接传 `ascend910B1` 即可。

**Step 4 · 官方 `run.sh`（原文）** 里值得抄的三件事：
```bash
export PRINT_TIK_MEM_ACCESS=FALSE     # 不打印 TIK 内存访问信息，减少噪声
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$ASCEND_HOME_DIR/tools/tikicpulib/lib/${VersionMap[$SOC_VERSION]}:$ASCEND_HOME_DIR/toolkit/tools/simulator/${VersionMap[$SOC_VERSION]}/lib
python3 $FILE_NAME.py                 # 生成输入/真值 bin
# 第 4 个参数 RUN_MODE=cpu|npu；不传默认 cpu
compile_and_execute $FILE_NAME $SOC_VERSION $CORE_TYPE $RUN_MODE
```

### 3.2 路径 A（手工 g++）：等价展开（**最省依赖，推荐做快速回归**）

`CMakeASCInformation.cmake:107-175` 的 cpu 分支等价成手工命令就是下面这套。**已实测通过**：

```bash
source /home/wzh/go/ascend/cann/set_env.sh; A=$ASCEND_HOME_PATH

INC="-I$A/include -I$A/tools/tikicpulib/include \
-I$A/compiler/tikcpp -I$A/compiler/tikcpp/tikcfw \
-I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api \
-I$A/asc/impl/c_api -I$A/asc/impl/utils"

DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0"

g++ -std=c++17 $INC $DEF -g -O0 -c <kernel>.cpp -o k.o
g++ -std=c++17 $INC $DEF -g -O0 -c main.cpp   -o m.o

LIBDIRS="-L$A/tools/tikicpulib/lib64/Ascend910B1 -L$A/tools/tikicpulib/lib64 -L$A/lib64 -L$A/tools/simulator/Ascend910B1/lib"
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
LIBS="-Wl,--no-as-needed -lascendc_acl_stub -lpem_davinci -lcpudebug_cceprint -lcpudebug_npuchk \
-lcpudebug_stubreg -lcpudebug -lc_sec -lstdc++ -lruntime -lregister -lerror_manager -lprofapi \
-lge_common_base -lunified_dlog -lmmpa -ldl -lascend_dump -ltiling_api -lplatform -lpthread"

g++ -std=c++17 $LIBDIRS -Wl,-rpath,$RP m.o k.o -o app_cpu $LIBS
./app_cpu
```
> `-D__NPU_ARCH__=2201` **不是可选项**——漏掉会编译失败，原因见 §3.7 坑 1。

### 3.3 实测 1：官方 CMake 端到端跑通【实测】

真实命令与输出摘要（`/tmp/kadd`，`-Dproduct_type=ascend910B1`）：

```
########## [2] cmake configure ##########
-- The C compiler identification is GNU 15.2.0
-- The CXX compiler identification is GNU 15.2.0
-- Configuring done (0.2s)
-- Generating done (0.0s)
[configure rc=0]
########## [3] cmake build eigh_demo_cpu ##########
[ 33%] Building CXX object CMakeFiles/add_custom_cpu.dir/main.cpp.o
[ 66%] Building CXX object CMakeFiles/add_custom_cpu.dir/add_custom.cpp.o
[100%] Linking CXX executable /tmp/kadd/add_custom_cpu
[100%] Built target add_custom_cpu
[build rc=0]
########## [4] RUN ##########
[SUCCESS][AIC_0][pid 55] exit success!
[kernel] AIV blockIdx=5 done, slotBase=5120
[kernel] coreType=AIC blockIdx=1 blockNum=8 tiling=1
...
[SUCCESS][AIV_15][pid 193] exit success!
[host] per-slot head after kernel: s0=4.0 s1=4.0 ... s15=4.0
[host] z[last]=4.000000
[run rc=0]
```
`4.0 = 1.5 + 2.5`：**16 个 slot 全部算对**。官方 CMake 路径**本机可用**，无需 NPU。

### 3.4 实测 2：MIX 进程模型与 block index 空间（**eigh 必看**）【实测+源码】

`blockDim = 8`，`dav-2201`，CPU 域运行时**真实 fork 了 24 个进程**：

```
[SUCCESS][AIC_0][pid 55] exit success!   ... [SUCCESS][AIC_7][pid 76] exit success!
[SUCCESS][AIV_0][pid 56] exit success!   ... [SUCCESS][AIV_15][pid 193] exit success!
```

kernel 内 `printf` 实打实打印（节选）：
```
[kernel] coreType=AIV blockIdx=4  blockNum=8 tiling=2
[kernel] coreType=AIV blockIdx=15 blockNum=8 tiling=2
[kernel] coreType=AIC blockIdx=1  blockNum=8 tiling=1
[kernel] AIV blockIdx=4 done, local slot base=4096
```

**结论（源码定位）**：`$ASCEND_HOME_PATH/x86_64-linux/asc/impl/basic_api/dav_c220/kernel_operator_sys_var_impl.h`

```cpp
// :42  GetTaskRationImpl()
if ASCEND_IS_AIC { return 1; } else { return g_taskRation; }     // AIV: 2

// :62  GetBlockIdxImpl()
if ASCEND_IS_AIV {
    return block_idx * g_taskRation + sub_block_idx;             // CPU: 0..2N-1
} else { return block_idx; }                                     // AIC: 0..N-1
```
`g_taskRation` / `sub_block_idx` / `block_idx` 定义于 `$ASCEND_HOME_PATH/tools/cpudebug/include/stub_def.h:153,159,167`；
`MIX_IN_GROUP_CORE_NUM = 3`（1 Cube + 2 Vector）见同文件 `:215`。

> **战术含义（对 eigh 的 MIX AIC 1:2 设计至关重要）**
> 1. **AIV 的可见核数是 2×blockDim**。若 kernel 里写 `offset = GetBlockIdx() * chunk`，在 CPU 域 AIV_8..AIV_15 会越界 →
>    我第一版就因此 **SIGSEGV**（见 §3.7 坑 2）。上 910B 同样成立（`get_block_idx()*get_subblockdim()+get_subblockid()`）。
> 2. 多核均分旋转对时，**必须用 `GetTaskRation()` 归一**：`realCore = GetBlockIdx() / GetTaskRation()`，或直接用 `GetBlockIdx()` 在 `[0, 2N)` 上均分。
> 3. CUBE 侧（AIC）`blockIdx ∈ [0,N)`、`GetTaskRation()=1`，与 VEC 侧**不是同一个索引空间**，Host 侧 tiling 必须分别算。

### 3.5 实测 3：**自研 Jacobi eigh kernel 在 CPU 域跑通并打印结果**【实测】

这是本次调研最有价值的产物：验证了"CPU 域能验 eigh 的**判分口径**"。

- kernel：`eigh_demo`，n=8，two-sided Jacobi（round-robin 全配对）+ 非降序选择排序 + Q 列同步置换；
  UB 内用 `TBuf<TPosition::VECCALC>` + `LocalTensor` 的 `GetValue/SetValue` 标量索引；`DataCopy` 进出 GM。
- host：造 4 个 2×2 块对角的对称阵（特征值有闭式解，便于独立核对），跑完在 host 侧**按判分同源公式**复算。

真实输出（原文）：
```
[kernel] coreType=AIV blockIdx=0 TOTAL_UB_SIZE=196608 TOTAL_VEC_LOCAL_SIZE=188416 ONE_BLK_SIZE=32
[kernel] sweep=0 offdiagFro=3.77491713e+00
[kernel] sweep=1 offdiagFro=8.94069672e-08
[kernel] jacobi done: sweeps=1, lambda0=-4.61577272 lambda7=10.61577320
[SUCCESS][AIC_0][pid 55] exit success!
[SUCCESS][AIV_0][pid 56] exit success!
[SUCCESS][AIV_1][pid 57] exit success!
[host] eigenvalues (ascending): -4.615773 -1.118034 1.118034 1.585786 2.000000 4.414213 7.000000 10.615773
[host] ||Q^T Q - I||_F        = 1.429172e-07   (threshold 1e-4) PASS
[host] ||A - Q diag(w) Q^T||_F = 9.417495e-07   (threshold 1e-4*||A||_F = 1.454304e-03) PASS
[run rc=0]
```

独立核对（纯 Python 解析解，本机无 numpy/scipy）：
```
analytic   : -4.615773 -1.118034 1.118034 1.585786 2.000000 4.414214 7.000000 10.615773
kernel(out): -4.615773 -1.118034 1.118034 1.585786 2.000000 4.414213 7.000000 10.615773
max abs diff: 5.623730947590388e-07        # float32 舍入量级，远小于 atol 1e-4
```

**这三条结论可直接支撑目标卡 §1.3 的自验清单**：
① `λ` 非降序 ✔；② 正交性按 `‖QᵀQ−I‖_F ≤ 1e-4` ✔；③ 重构按 `‖A−QΛQᵀ‖_F ≤ 1e-4·‖A‖_F` ✔。
④ 还顺带证明：`Q` 的"按列存特征向量"约定可以在 host 侧用同一套 Frobenius 公式复算，**pi 的 CPU 参考实现可以直接复用这段 host 校验代码**。

### 3.6 实测 4：UB 容量实测（关闭目标卡 §2.3 的冲突）【实测】

kernel 里直接打印 CANN 常量：
```
TOTAL_UB_SIZE=196608          # 192 KB
TOTAL_VEC_LOCAL_SIZE=188416   # 184 KB  ← 用户可用
ONE_BLK_SIZE=32               # 32 B 对齐粒度
```
与 §5.1 的源码/平台 ini 三源一致。**"192KB vs 256KB" 冲突正式关闭：910B = 192KB。**

### 3.7 踩坑记录（真实报错原文 + 根因 + 修法）

**坑 1 · 漏 `-D__NPU_ARCH__=2201` → 头文件里一大片声明被 `#if` 掉，报"未声明"**

真实报错：
```
/home/wzh/go/ascend/cann-9.0.0/compiler/tikcpp/tikcfw/impl/kernel_event.h:879:13:
error: 'SetFlagInternal' was not declared in this scope [-Wtemplate-body]
```
根因（`g++ -E` 预处理验证）：`asc/impl/basic_api/kernel_event.h:254` 是 `#if defined(__NPU_ARCH__)`，
未定义 `__NPU_ARCH__` 时第 255-…行的 `SetFlagInternal` **声明**整体被排除，只剩 879 行的**调用**，于是"未声明"。
> 排查手法（很值）：`g++ -E t.cpp -o t.ii && grep -n SetFlagInternal t.ii` → 只出现调用点、没有声明点 ⇒ 一定是被 `#if` 掉了。
修法：加 `-D__NPU_ARCH__=2201`（`cpudebug-config.cmake` 里 `tikicpulib::ascend910B1` 的定义是
`__CCE_AICORE__=220;__DAV_C220__;__NPU_ARCH__=2201;...`）。

**坑 2 · 把 AIV 的 `GetBlockIdx()` 当成 `[0, blockDim)` → SIGSEGV**

真实报错（第一版 kernel，`blockDim=8`，每核 2048 个 float 的 slot）：
```
[ERROR][AIV_8][pid 68] error happened! =========
SIGSEGV Signal (Invalid memory reference) catched, backtrace info:
[#3] memcpy_s at ??:?
[#4] PV_MEM::write_in_page(unsigned long, unsigned int, unsigned char*) at ??:?
[#5] PV_MEM::write(unsigned long, unsigned int, unsigned char*) at ??:?
[#6] pv_mem_write at ??:?
[#7] AscendC::ModelFactory::SetInput(...) const at ??:?
[#8] AscendC::DataCopyCompute(...) at ??:?
[#10] void AscendC::DataCopyGM2UBImpl<float>(...) at .../dav_c220/kernel_operator_data_copy_impl.h:84
[#13] KernelAdd::CopyIn(int) at /tmp/probe/add_kernel.cpp:31
[host] after kernel: z[0]=nan z[2047]=nan z[16383]=3.000000
```
根因：`AIV_8` 的 `GetBlockIdx()==8`，`x + 8*slot` 越过了 16384 float 的 GM 区间 → 写 UB 模型页失败。
修法：按 `GetBlockIdx() % (2*blockDim)` 或 `GetTaskRation()` 归一；本报告第二版改为 16 个 slot 后 24 进程**全部 `exit success`**。

**坑 3 · `source set_env.sh | head` 环境不生效**
管道让 `source` 跑在子 shell，`ASCEND_HOME_PATH` 为空 → 后续 `which bisheng` NOT-FOUND。**别接管道**。

**坑 4 · `/home/wzh/ascend/log` 建不了**
```
[LOG_WARNING] can not create directory, directory: /home/wzh/ascend/log,
possible reason: No such file or directory.[ascendc_acl_stub.cpp][check_interface:342]
```
本沙箱 `$HOME` 只读导致；**不致命**（程序照跑），但意味着 CPU 域日志落盘不可用。

**坑 5 · `TmSim: Run in serial mode.` 大量刷屏**
`./app_cpu 2>&1 | grep -v TmSim` 过滤即可（这是仿真器的串行模式提示）。

### 3.8 已知限制（官方 + 本机实测交叉）

| 限制 | 官方说法 | 本机实测印证 |
|---|---|---|
| **BuiltIn 关键字置空** | 《CPU域孪生调试》"`__aicore__/__gm__` 等 BuiltIn 关键字在 CPU 域被置空" | 【源码】`tools/cpudebug/include/stub_def.h:36-60`：`__host__ __global__ __aicore__ __host_aicore__ __gm__ __ubuf__ __cbuf__ __fbuf__ __cc__ __ca__ __cb__ __cube__ __vector__ __WORKGROUP_LOCAL__ __BLOCK_LOCAL__ __VEC_SCOPE__` **全部 `#define` 成空** |
| 因此"仅靠关键字区分重载"会重定义 | 官方明确警告 | 【推断】eigh 里不要写只靠 `__gm__` 区分的重载；用不同函数名/不同参数类型 |
| **只支持部分 acl 接口**，且**不允许自行链接 ascendcl** | 官方给了白名单 | 【源码】`libcpudebug_acl_stub.so` 导出 **179** 个 `T` 符号，含 `aclrtMalloc/Free/MallocHost/FreeHost/Memset/MemsetAsync/Memcpy/MemcpyAsync/Memcpy2d/Memcpy2dAsync/CreateContext/DestroyContext/CreateStream/DestroyStream/SetDevice/ResetDevice/SynchronizeStream`、`aclprofInit/SetConfig/Start/Stop/Finalize`、`aclInit/Finalize/GetVersion`、`aclDataTypeSize`、`aclFloat16ToFloat`、`aclFloatToFloat16`、`aclrtBinaryLoadFromData` |
| **SIMT 场景暂不支持 CPU 域调试** | 官方首句即声明 | 【推断】eigh 首版走 SIMD/Basic API 路线（与 TASK-BRIEF §1.2 的决策一致），不要用 SIMT |
| 多进程 fork：耦合架构 1 子进程/核；**分离架构 3 子进程/核（1 Cube + 2 Vector）** | 官方原文 | 【实测】`blockDim=1` → 3 进程（`AIC_0`/`AIV_0`/`AIV_1`）；`blockDim=8` → **24 进程**（`AIC_0..7` + `AIV_0..15`） |
| 不支持用户自行链接 ascendcl | 官方 | 【实测】链接时我用的是 `libascendc_acl_stub.so`，**没有**链 `-lascendcl` |

### 3.9 gdb / printf / mssanitizer（含未验证卡点）

**printf（可用，已实测）**
官方写法（`CPU域孪生调试.md:126-131`）：
```cpp
printf("xLocal size: %d\n", xLocal.GetSize());
printf("tileLength: %d\n", tileLength);
```
我的用法（实测有效，来自 24 个 fork 子进程，输出会交错，但配合 `[SUCCESS][AIV_n]` 前缀可归属）：
```cpp
printf("[kernel] coreType=%s blockIdx=%d blockNum=%d tiling=%d\n",
       ASCEND_IS_AIV ? "AIV" : "AIC", (int32_t)GetBlockIdx(),
       (int32_t)GetBlockNum(), (int32_t)GetTaskRation());
```

**gdb（官方步骤完整，但本机跑不了）**
官方命令（`CPU域孪生调试.md:69-123`）：
```bash
gdb --args add_custom_cpu          # add_custom_cpu = CPU 域算子可执行文件
(gdb) set follow-fork-mode child   # 单子进程调试
# 或（涉核间同步）
(gdb) set detach-on-fork off
(gdb) show detach-on-fork
(gdb) catch fork
(gdb) run
(gdb) info inferiors
(gdb) inferior 2
```
**卡点：本机 `which gdb` → NOT-FOUND，且无 sudo 无法 apt 安装**（§1.2b）。→ **gdb 路径"未验证"**，需在有 root 的环境补验。

**mssanitizer（目标卡 §1.3 要求，本机工具不在场）**
`which mssanitizer` → NOT-FOUND，`$ASCEND_HOME_PATH/tools/` 下无该二进制。**未验证**。
参考坐标（目标卡 §1.3）：编译+链接都加 `-g --cce-enable-sanitizer`。

### 3.10 一条可复制的最小回归脚本（**建议 CC 落到 `src/scripts/cpu_twin_debug.sh`**）

```bash
#!/bin/bash
# CPU 域孪生调试一键回归（无 NPU / 无 cmake 依赖，用 g++ 直编）
set -euo pipefail
source /home/wzh/go/ascend/cann/set_env.sh
A=$ASCEND_HOME_PATH
OUT=${1:-/tmp/cpu_twin_build}; mkdir -p "$OUT"
INC="-I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
-I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0"
LIBDIRS="-L$A/tools/tikicpulib/lib64/Ascend910B1 -L$A/tools/tikicpulib/lib64 -L$A/lib64 -L$A/tools/simulator/Ascend910B1/lib"
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
LIBS="-Wl,--no-as-needed -lascendc_acl_stub -lpem_davinci -lcpudebug_cceprint -lcpudebug_npuchk \
-lcpudebug_stubreg -lcpudebug -lc_sec -lstdc++ -lruntime -lregister -lerror_manager -lprofapi \
-lge_common_base -lunified_dlog -lmmpa -ldl -lascend_dump -ltiling_api -lplatform -lpthread"
g++ -std=c++17 $INC $DEF -g -O0 -c "$2"                 -o "$OUT/k.o"   # kernel 源
g++ -std=c++17 $INC $DEF -g -O0 -c "$3"                 -o "$OUT/m.o"   # host 源
g++ -std=c++17 $LIBDIRS -Wl,-rpath,$RP "$OUT/m.o" "$OUT/k.o" -o "$OUT/app_cpu" $LIBS
"$OUT/app_cpu" 2>&1 | grep -v "TmSim"
```
> **调用示例**：`bash cpu_twin_debug.sh /tmp/b eigh_kernel.cpp main.cpp`

---

## 4. 调研问题 3：可复用资产清单（**逐仓实抓核实**）

> 核实方式：`GET https://api.github.com/repos/<owner>/<repo>`（取 `default_branch`）+ `GET .../git/trees/<branch>?recursive=1`（取真实 blob 清单）+ `raw.githubusercontent.com` 取原文。
> 抓不到的**如实标注 HTTP 码**，不编造内容。

### 4.0 总览（**含一条重要的"不存在"发现**）

| # | 仓库 | 实抓状态 | 默认分支 | 规模 | eigh 可用性 |
|---|---|---|---|---|---|
| 1 | `xingtwo/cann-2132-swiglu` | ❌ **不存在**（HTTP 404，见 4.1） | — | — | — |
| 2 | `Ethon-bit/CANN-BatchMatmulMaxSum` | ✅ 存在 | `main` | 506 KB / 55 blob | **高**：骨架 + 离线 harness 可直抄 |
| 3 | `mikoto0418/cann-add-rms-norm-bias` | ✅ 存在 | `master` | 3.4 MB / **1057 blob** | **最高**：内含整套 CANNBot skills（含直调模板 + 性能最佳实践 + memcheck） |
| 4 | `cann-learning-hub/skills/cannjudge-submit`（GitCode） | ✅ 存在 | `master` | 12 文件 + 3 篇 references | **最高**：平台提交契约唯一权威（已写入 §2.0） |
| 5 | `mojohugo/cannjudge-local-oj` | ✅ 存在 | `main` | 261 KB | **中高**：本地评测/计时环可抄，profiler 段需 910B |

### 4.1 `xingtwo/cann-2132-swiglu` —— **抓不到（疑似不存在）**【实测证据】

```
GET https://api.github.com/repos/xingtwo/cann-2132-swiglu          → HTTP 404  "Not Found"
GET https://api.github.com/repos/xingtwo/cann-2132-swiglu/contents?ref=main    → HTTP 404  "Not Found"
GET https://api.github.com/repos/xingtwo/cann-2132-swiglu/contents?ref=master  → HTTP 404  "Not Found"
GET https://api.github.com/search/repositories?q=swiglu+cann+2132  → {"total_count": 0}
```
**结论**：该仓库在本报告核实时刻**在 GitHub 上不存在**（可能是私有仓、已改名/删除，或原调研记错了 owner/名字）。
**行动建议**：向主 Agent 回问该资产的确切 URL；在拿到有效地址前，**不要把它写进任何技术选型/工程方案作为依据**。
若确实需要"同赛事完整工程 + golden + 离线预检"的参照，**用 4.2 的 `Ethon-bit/CANN-BatchMatmulMaxSum` 替代**（同为 2026 CANN 挑战赛赛区初赛作品，同样带 golden 与 harness）。

### 4.2 `Ethon-bit/CANN-BatchMatmulMaxSum` —— ✅ 标准工程骨架 + 离线 harness【实抓】

仓库描述原文：*"2026年CANN挑战赛·上合赛区初赛赛题 BatchMatmulMaxSum —— Ascend C 昇腾NPU算子开发（含已验证的Python参考实现与算子…"*
`default_branch=main`，`pushed_at=2026-09-21`，55 blob。真实文件清单（节选，全部为实抓路径）：

```
CMakeLists.txt                        3045 B
build.sh                              2286 B
README.md                            12696 B
op_host/batch_matmul_max_sum.cpp      3821 B
op_host/batch_matmul_max_sum_tiling.cpp  9570 B
op_host/batch_matmul_max_sum_tiling.h    3997 B
op_kernel/batch_matmul_max_sum.cpp    3677 B
op_kernel/batch_matmul_max_sum.h     11318 B
op_kernel/bmms_optimized.asc         28000 B   ← .asc 变体！
op_kernel/kernel_mpar_submit.asc     19913 B   ← 名字带 submit，疑似实际提交版本
op_kernel/kernel_debug.asc           23337 B
op_kernel/kernel_selftest.asc         3327 B
op_kernel/kernel_opt1..opt7.asc      ~22-24 KB × 7    ← 性能迭代留档
op_kernel/kernel_timing*.asc         ~48 KB × 3
op_kernel/kernel_cachefix.asc        45979 B
op_kernel/kernel_mpar_timing.asc     69376 B
op_api/aclnn_batch_matmul_max_sum.cpp 5398 B
op_api/aclnn_batch_matmul_max_sum.h   2570 B
harness/CMakeLists.txt                1412 B
harness/bench.sh                      5009 B   ← ★ 离线基准
harness/bench_variants.sh             5253 B   ← ★ 多变体对比
harness/run_all.sh                    4677 B   ← ★ 一键全跑
harness/scripts/golden.py             4352 B
cpp/golden.cpp                        7065 B
python/golden_pure.py                 7998 B   ← ★ 纯 Python golden（本机无 numpy 也能跑）
python/golden_torch.py                5713 B
test/cross_check_golden.py            2527 B   ← ★ 交叉校验两份 golden
```

**能抄什么**
- `harness/`（`bench.sh` / `bench_variants.sh` / `run_all.sh`）—— **"多变体 + 一键回归"的工程范式**，eigh 的性能迭代期直接照搬结构（eigh 的 opt1..optN 版本管理同理）。
- `python/golden_pure.py` + `cpp/golden.cpp` + `test/cross_check_golden.py` —— **双份独立 golden 交叉校验**的思路；本机没有 numpy/scipy 时，纯 Python golden 尤其有用（本报告 §3.5 就是纯 Python 解析解核对的同类做法）。
- `op_host/*_tiling.{cpp,h}` 的 tiling struct 与分核写法 —— 可作 eigh `eigh_tiling_data.h` 的格式参照。
- `op_kernel/*.asc` 的存在证明：**该赛区初赛走的就是 `npu_kernel_dev` / ASC 语言路线**（与 §2.0 平台契约吻合）。

**不能抄什么**
- BatchMatmulMaxSum 的**数值实现**（BMM+Max+Sum 融合，与 Jacobi 无关）。
- `op_kernel/kernel_*.asc` 里大量 timing/cachefix 变体是**踩坑留档**，不要当成"最佳实践"直接套；
  需要判断哪个是 `_submit` 版本（文件名暗示 `kernel_mpar_submit.asc`）。
- `op_api/aclnn_*` 是 ACLNN 两层接口封装，**eigh 若走 `npu_kernel_dev` 根本不需要**（§2.0 明确"不需要伪造 op_host/op_kernel 目录"）。

### 4.3 `mikoto0418/cann-add-rms-norm-bias` —— ✅ **本清单里最值钱的资产**（内含整套 CANNBot skills）

仓库描述原文：*"2026 CANN 挑战赛西南赛区初赛 AddRmsNormBias 算子开发工作区（含 CANNBot 工具链与调研情报）"*
`default_branch=master`，1057 blob。顶层：`.cannbot/ .claude/ AGENTS.md CLAUDE.md HANDOFF.md README.md 1.md src/ template/ tools/ *.zip`

**（a）`tools/setup_env.sh`（6453 B，**全文已抓**，见 §4.3.1 摘录）** —— 所谓"一键拉 CANNBot 45 skill"就是它

脚本做的事（原文注释与命令）：
1. 检查 `CLAUDE_CODE_GIT_BASH_PATH`（**Windows / Git Bash 专用**，脚本头注明）；
2. `git clone --depth 1 https://atomgit.com/cann/cannbot-skills.git vendor/cannbot-skills`
   —— 原文提示：*"该仓库约 6275 个文件，克隆会比较慢（可能数分钟）"*；
3. clone 三个第三方仓到 `.cannbot/`：
   `https://gitcode.com/cann/asc-devkit.git`、
   `https://gitcode.com/cann/cann-samples.git --depth 1`、
   `https://gitcode.com/cann/ops-tensor.git --depth 1`；
4. 建 `.venv` 并 `pip install numpy ml_dtypes`；
5. 修 Windows 应用商店 `python3.exe` 占位程序问题；
6. （6/6，本报告未取全）其余环境修复。

> **对 eigh 的可用性**：该脚本**面向 Windows**，本机是 Linux，**不能直接跑**；
> 但它的**核心价值在于给出了 skill 源地址**：
> `https://atomgit.com/cann/cannbot-skills.git`（6275 文件）+ `.cannbot/{asc-devkit, cann-samples, ops-tensor}`。
> **建议**：把这一步改成 Linux 版（去掉 Git Bash 检查与 WindowsApps 修复），作为团队"知识底座"一次性拉取。

**（b）`.claude/skills/` 全清单（实抓，**这些 skills 本体就在仓里**，不必再 clone）**

| skill | 实抓到的关键文件 | eigh 可用性 |
|---|---|---|
| `ascendc-direct-invoke-template` | `references/add_custom/CMakeLists.txt`(4587B)、`op_host/add_custom.asc`、`op_kernel/add_custom_kernel.asc`、`op_kernel/add_custom_tiling.h`、`run.sh`、`scripts/golden.py`；另含 `kirin_add_template/`、`matmul_blaze_template/` | ★★★ **最高**：这正是 §2.0 方案 A（`kernel.asc` 直调）的**可编译模板** |
| `ascendc-performance-best-practices` | `references/common/{datacopy_optimization_design.md(16213B), ub_resident_design.md(17058B), tail_block_design.md(11161B), core_shrink_design.md}`、`elementwise/double_buffer_design.md(13397B)`、`matmul/{pingpong_design.md, streamk_design.md, fullload_design.md, mte2_preload_design.md, swat_design.md, small_m_wide_n_pipeline_design.md, constant_folding_design.md, scale_coalescing_design.md}`、`reduce/{state_resident_design.md, fused_attention_online_softmax_design.md}`、`conversion/transpose_fusion_design.md`、`broadcast/{datacopypad_design.md, nddma_design.md, ub_broadcast_design.md, onedim_design.md}` | ★★★ **UB 常驻 / DataCopy 优化 / 尾块 / 双缓冲 / 乒乓**——全都是 eigh 访存四板斧的对应文档 |
| `ascendc-tiling-design` | `references/flashattention/**`（base/quantization/sparse design） | ★★ 分核/tiling 方法论，需自己迁移 |
| `ascendc-crash-debug` | `references/memcheck/README.md`、`scripts/run_memcheck_pre.sh(21271B)` | ★★★ **补上本机 mssanitizer 缺失的缺口**（§1.2c） |
| `ascendc-env-check` | `scripts/check_env.sh(10376B)`、`scripts/npu_info.sh(8540B)` | ★★ 环境自检，本机可抄（无 NPU 时部分项会跳过） |
| `ascendc-blaze-best-practice` | `references/scenarios/cube-matmul-then-vector-*/**`、`workflow/step3-kernel-design.md(20327B)` | ★★★ **CUBE+Vector 混合（MIX）设计范式**，与 eigh 的 MIX AIC 1:2 直接对口 |
| `ascendc-mc2-best-practice` | `references/foundations/**`（apace / hccl-matmul / moe-dispatch 的完整样例工程） | ★ 多卡通信，eigh 单卡用不上 |
| `ops-profiling` | `scripts/msprof_profile_run.sh(14215B)` | ★★ 上板后的 profiling 入口 |
| `gitcode-toolkit` / `gitcode-issue-handler` / `repo-test-develop` | `scripts/preflight.sh`、`references/{blackbox,whitebox}-design.md` | ★★ 提交/PR 流程 |

**（c）`ascendc-direct-invoke-template` 的 `CMakeLists.txt` 关键行（**原文摘录**，直接支撑 §2.0 方案 A）**

```cmake
cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(add_custom LANGUAGES ASC CXX)          # ★ ASC 是一等语言
set(CMAKE_CXX_STANDARD 17)
set(ACL_INCLUDE_DIR "$ENV{ASCEND_HOME_PATH}/aarch64-linux/include")
set(ACL_LIB_DIR    "$ENV{ASCEND_HOME_PATH}/lib64")

add_executable(add_custom op_host/add_custom.asc)      # 直调可执行文件
target_link_libraries(add_custom PRIVATE
    tiling_api register platform unified_dlog dl m graph_base)
target_include_directories(add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
target_compile_options(add_custom PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>)    # ★ dav-2201 = Atlas A2
# 另有一个 PyTorch 接入 target（find_package(Torch) + torch_npu），eigh 走 judge 时不需要
```
> **重要辨析**：本模板的目录叫 `op_host/`、`op_kernel/`，但**语义与 §2.1 的传统算子工程不同**——
> 这里是"Host 直调程序 + NPU kernel"两个 `.asc` 文件，不是"算子原型/tiling/infershape"那套。
> **别被目录名骗了**（§2.0 原文也说"不凭目录名推测题目类型"）。

**（d）不能抄什么**
- `src/` 里的 AddRmsNormBias 数值实现（与 eigh 无关）。
- `AGENTS.md` / `CLAUDE.md` / `HANDOFF.md` / `1.md` 是该队自己的工作区规约，可读思路但不要照搬。
- `*.zip`（`addrmsnormbias_problem_1742_template.zip`）是**该题的下载包**，eigh 必须用自己题目的包。

### 4.4 `cann-learning-hub/skills/cannjudge-submit`（GitCode，**官方**）—— ✅ 已全文核实，结论写入 §2.0

实抓文件清单：
```
skills/cannjudge-submit/README.md           skills/cannjudge-submit/SKILL.md
skills/cannjudge-submit/cannjudge_cli.py    skills/cannjudge-submit/login.sh
skills/cannjudge-submit/project_files.py    skills/cannjudge-submit/session_store.py
skills/cannjudge-submit/encrypt_password.py skills/cannjudge-submit/generate_key.py
skills/cannjudge-submit/example.py          skills/cannjudge-submit/requirements.txt
skills/cannjudge-submit/references/kernel-project.md   ← ★ npu_kernel_dev 契约
skills/cannjudge-submit/references/linux-login.md
skills/cannjudge-submit/references/rsa-login.md
skills/cannjudge-submit/tests/
```
**能抄什么**：整个 skill 直接用（`cannjudge_cli.py` + `login.sh` + `project_files.py`）。
`project_files.py` 就是"哪些文件算提交文件"的实现，**是 `--dry-run` 判定逻辑的真相来源**，值得 CC 读一遍以对齐 `src/` 的文件命名。
**不能抄什么**：`example.py` 是 Add 示例，**不要用它替代 eigh 的模板**（§2.0 原文：*"不要用通用 Add 示例或其他题目规格替代当前题目"*）。

### 4.5 `mojohugo/cannjudge-local-oj`（GitHub）—— ✅ 本地 OJ，可抄"评测环"

`default_branch=main`，`pushed_at=2026-10-05`。README 原文要点：
- *"面向 Ascend C 算子开发的自托管评测服务。提交 `kernel.asc`，通过 **SSH 在自己的昇腾服务器**编译、校验、计时和采集 profiler；提供网页、HTTP API 和带认证的 MCP。"*
- *"**不是面向任意不可信代码的安全沙箱**"*（重要免责）
- 目录：`oj/`（网页/API/MCP/认证/队列/排名）、`remote/`（SSH worker、执行限制、设备锁、profiler）、`problems/`（每题契约 + C++ generator/reference）、`knowledge/`（带证据类别的优化提示）、`web/`、`config/`、`scripts/`、`tests/`、`deploy/`、`docs/`
- 启动：Python 3.11+；`python -m uvicorn oj.app:create_app --factory --host 127.0.0.1 --port 8765 --workers 1 --no-proxy-headers`
- **硬前提**：*"真正的 NPU 评测需要 Linux Ascend 服务器。当前 harness 面向 **Ascend 910B / `dav-2201`**，**曾在 CANN 9.0.0 验证**"* ← **与本项目环境完全一致**
- 计分公式（**注意这是本地近似，不是官方实得分**）：`100 / (1 + log(time / TBest) / log(1.5))` 逐点后取平均
- *"硬件相同也不保证与官方耗时一致"*；默认**关闭**评测 worker 与官方提交

**能抄什么**
- `problems/<id>/` 的**题目契约组织方式**（`problem.json` 规格 + C++ generator + C++ reference 独立生成 golden + harness）——
  eigh 的 `tests/` 泛化用例集可以照这个结构组织（**注意本项目的写区在 `ref/`，由 pi 负责**）。
- `remote/` 的 **ACL Event 计时 / 设备耗时 / PipeUtilization / L2Cache / MemoryUB / workspace** 指标采集思路。
- "**源码预检 + 单 kernel launch 检查 + 输入修改检测 + 输出覆盖检查**"这套反作弊/自检清单。
- **在没有 CANNJudge 官方额度的日子里，这是本机唯一能自建的"评测环"骨架**。

**不能抄什么**
- 它自带的三道题（`cum_sum` / `cosine_similarity` / `log_sigmoid`）与 eigh 无关，只是**模板**。
- **它的本地排名分数 ≠ 官方分数**，不要用它做"能不能进前三"的判据。
- 没有 910B 时它跑不出任何真实性能数字（与 §6.2 的限制相同）。

### 4.7 ★ 交叉印证与"平台级硬约束"（第二轮深度实抓补充）

**（a）构建参数三处独立一致 → eigh 的构建模板可确定**

`Ethon-bit/CANN-BatchMatmulMaxSum@harness/CMakeLists.txt`、`mikoto0418/cann-add-rms-norm-bias@src/CMakeLists.txt`、
`mojohugo/cannjudge-local-oj@problems/*/harness/CMakeLists.txt` 三份**互不相干的仓**都写着同一套：
```cmake
find_package(ASC REQUIRED)
project(<op> LANGUAGES ASC CXX)                 # ASC 作为一等语言
if(DEFINED NPU_ARCH) set(SOC_ARCH ${NPU_ARCH}) else() set(SOC_ARCH "dav-2201") endif()
target_compile_options(<t> PRIVATE $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${SOC_ARCH}>)
target_link_libraries(<t> PRIVATE tiling_api register platform unified_dlog dl m graph_base)
```
→ **`--npu-arch=dav-2201` + 这组链接库就是当前赛事的标准编译参数**（三源印证）。eigh 直接照抄。

**（b）★ 平台对提交代码做内容扫描 → 提交版禁止 `printf` / `getenv` / 环境变量访问**

出处：`Ethon-bit/CANN-BatchMatmulMaxSum` README "已知的坑"原文（该作者已上过平台、有排行榜成绩）。
**这条与 §3.9 直接冲突**：CPU 域调试靠 `printf`，但**提交版必须把 `printf` 全部摘掉**。
→ **工程做法（强烈建议 CC 采纳）**：所有调试打印用宏包起来，默认关闭：
```cpp
#ifdef EIGH_DEBUG_PRINT
#define EIGH_LOG(...) printf(__VA_ARGS__)
#else
#define EIGH_LOG(...)
#endif
```
本报告 §3.3/§3.4/§3.5 的 `printf` 就是这类调试输出，**提交前必须清空**（否则可能触发平台内容扫描）。

**（c）★ 裸指针写 GM 不回写 cache → 必须用 `GlobalTensor`**

同源原文：裸 `__gm__` 指针写 GM **不会回写 cache**，必须用 `GlobalTensor`（配合 `DataCacheCleanAndInvalid`）；
**多核写相邻地址必须按 cache line 拉开**。
→ eigh 的 `eigenvalues`/`eigenvectors` 输出**只能走 `GlobalTensor` + `DataCopy/DataCopyPad`**，
不要用 `__gm__ float*` 直接下标赋值；多核写 Q 的不同列时注意 cache line（64B，见 §5.1 `CACHE_LINE_SIZE=64`）伪共享。

**（d）核函数工程目录约定的第二处独立印证**

`mikoto0418/cann-add-rms-norm-bias` 的 **`template/`（官方空工程）与 `src/`（工作副本）逐文件同字节数**：
```
template/{CMakeLists.txt 645B, kernel.asc 1257B, main.asc 5226B, data_utils.h 1962B, run.sh 1109B, scripts/*.py}
src/     {同上逐文件同字节数，kernel.asc 是待填 TODO 空壳}
```
`src/kernel.asc` 实测全文（25 行，**这就是 eigh 要照抄的直调壳**）：
```cpp
#include <cmath>
#include "kernel_operator.h"
/* TensorInfo { const int64_t* shape; int64_t numDims; int32_t dtype; };
   TensorGroupInfo { const TensorInfo* tensors; int64_t numTensors; };
   dtype: 0=fp32 1=fp16 2=bf16 3=int8 ... 11=bool
   本文件被 #include —— 禁止 main()、#pragma once、include guard */
extern "C" void run_kernel(GM_ADDR x, const TensorGroupInfo& info_x, /* ... */,
                           int64_t availableCoreNum, aclrtStream stream, float epsilon)
{ /* TODO: xxx<<<blockNum, nullptr, stream>>>(...); */ }
```
`src/run.sh`（46 行）四步流水：`source $ASCEND_HOME_PATH/set_env.sh` → `cmake .. && make -j4` → `python3 scripts/gen_data.py` →
`timeout 120 ./${OP_NAME}` + `python3 scripts/verify_result.py 0`，成功打印 `=== PASSED ===`。
→ **与 §2.0(A) 的官方 6 文件结构逐项吻合**（第二处独立印证，可信度提高）。

**（e）★ 强制"单次 kernel launch"的离线门禁手法（`-Wl,--wrap=`）**

`mojohugo/cannjudge-local-oj` 的 `problems/*/harness/CMakeLists.txt` 实测原文：
```cmake
target_link_options(... PRIVATE
  -Wl,--wrap=aclrtLaunchKernelWithHostArgs -Wl,--wrap=rtKernelLaunchWithHandle
  -Wl,--wrap=rtKernelLaunchWithHandleV2  -Wl,--wrap=rtKernelLaunchWithFlagV2
  -Wl,--wrap=rtVectorCoreKernelLaunchWithHandle)
if(DEFINED BASELINE_SOURCE OR DEFINED CUMSUM_BASELINE_SOURCE)
  message(FATAL_ERROR "…baseline inclusion is forbidden")   # 防止把基线/参考实现编进来
endif()
```
→ **eigh 可原样复用**：本地离线门禁里用 link wrap 统计 launch 次数，确保"只 launch 一次"（对应 `problem.json` 里的
`contract.launches_per_call = 1`），同时用 `FATAL_ERROR` 拦住"把 CPU 参考实现偷偷编进提交包"。
**这是防"CPU 回退"违规（TASK-BRIEF §1.1 禁止项）最便宜的自动化保险。**

**（f）`mikoto0418` 的 CANNBot skills 完整清单（实测 45 个，文件数）**

`ascendc-mc2-best-practice(249) · gitcode-issue-handler(134) · ascendc-blaze-best-practice(111) ·
ascendc-performance-best-practices(96) · ascendc-perf-optimize(92) · ascendc-direct-invoke-template(76) ·
ascendc-whitebox-design(62) · ascendc-tiling-design(57) · ascendc-ut-develop(42) · ops-profiling(40) ·
gitcode-toolkit(33) · ascendc-regbase-best-practice(31) · ascendc-api-best-practices(27) ·
ascendc-precision-debug(21) · ascendc-simt-best-practices(17) · ascendc-st-design(17) · ops-precision-standard(16) ·
ascendc-docs-search(15) · workflow-doc-templates(15) · ascendc-env-check(14) · ops-simulator(14) ·
ascendc-crash-debug(13) · ops-direct-invoke-workflow-maintain(11) · ascendc-docs-gen(10) ·
ops-direct-invoke-workflow(9) · workflow-agent-permissions(9) · npu-arch(8) · cannbot-skill-reviewer(8) ·
gitcode-issue-gen(7) · … workflow-cp0/cp1/cp2-1/cp2-2/cp3/cp4/cp5(各 1)`
（`.claude/cannbot-manifest.json` 实测：`brand=CANNBot version=1.0.0 team=ops-direct-invoke level=project tool=claude`）
> 与 eigh 直接相关的优先级：**`ascendc-direct-invoke-template`（提交壳）> `ascendc-perf-optimize` + `ascendc-performance-best-practices`（访存/UB）> `ascendc-precision-debug` + `ops-precision-standard`（精度判据）> `ascendc-crash-debug`（memcheck）> `npu-arch`（`--npu-arch` 取值）> `ops-simulator`（§6.1 的 sim 模式！）**。
> `ops-simulator(14 文件)` 这个 skill 名字直接对应 §6.1 的仿真通路，**建议优先拉下来读**。

**（g）一条重要的"交叉印证的限制"（关于 §6.1 的仿真）**

`mikoto0418/HANDOFF.md` 实测原文把"不能做"列成表：编译 ❌（`/usr/local/Ascend` 不存在）、上板 ❌、
msprof ❌、**CANN 仿真器（npusim）❌ —— skill 文档原文"芯片限制：仅支持 Ascend 950 芯片架构"**、WSL ❌。
→ **注意区分两个东西**：
- **`npusim`**（指令级仿真）：**仅 Ascend 950**，**eigh（dav-2201）用不了** ← 与 P0a 简报 §1.2 的记载一致 ✔
- **`msopprof simulator` / `-DCMAKE_ASC_RUN_MODE=sim`（camodel 流水仿真）**：官方文档明说"在**非昇腾设备上**…**当前仅支持 SIMD 编程场景**"，
  且本机 `tools/simulator/dav_2201/lib/` 依赖齐备（§6.1 已逐项核实）
→ **两者不是一回事，不要因为 npusim 不支持 950 以外的芯片就否掉 sim 模式。** 这是本报告要给主 Agent 的最关键辨析之一。

**（h）GitCode 抓取纪律（给后续执行体）**
- GitCode 的 `/api/v5` **需要 `private-token` 头**，无 token 时部分仓返回 `HTTP 400 Invalid header parameter: private-token, required`
  （`cann-ops-competitions` 可不带 token 走 API；`cann-learning-hub` 不行）；
- **raw 基址必须是 `https://raw.gitcode.com/<owner>/<repo>/raw/<branch>/<path>`**，
  `https://gitcode.com/<owner>/<repo>/raw/<branch>/<path>` 只会返回 HTML 外壳；
- `cann-learning-hub` 默认分支实测为 **`master`**（`main` → 404 "Commit Not Found"）。

### 4.6 综合建议（给主 Agent 的取舍）

| 优先级 | 动作 | 依据 |
|---|---|---|
| P0 | 立刻用官方 skill `info`+`download` eigh 题，确认 `code_template` | §2.0 |
| P0 | 拉 `atomgit.com/cann/cannbot-skills`（Linux 版脚本） | §4.3a |
| P0 | 落地"提交版禁止 `printf`/`getenv`/环境变量"的宏开关 + `GlobalTensor` 写 GM 规范 | §4.7b §4.7c |
| P0 | 读 `ops-simulator` skill（14 文件）→ 接通 §6.1 的本机仿真性能通路 | §4.7f §6.1 |
| P1 | 读 `ascendc-performance-best-practices/references/common/{ub_resident,datacopy_optimization,tail_block}_design.md` + `elementwise/double_buffer_design.md` | §4.3b，正对 §5.2/§5.3 |
| P1 | 抄 `Ethon-bit/CANN-BatchMatmulMaxSum` 的 `harness/` 多变体回归结构 + `harness/CMakeLists.txt` 构建模板 | §4.2 §4.7a |
| P1 | 抄 `cannjudge-local-oj` 的 `-Wl,--wrap=` 单 launch 门禁（防 CPU 回退违规） | §4.7e |
| P2 | 读 `ascendc-blaze-best-practice` 的 `cube-matmul-then-vector-*` 场景，对齐 MIX 设计 | §4.3b |
| P2 | 读 `mikoto0418/src/{CMakeLists.txt,kernel.asc,run.sh}` 作为直调工程壳的"第二份印证" | §4.7d |
| P2 | 评估 `cannjudge-local-oj` 自建评测环（无官方额度期间） | §4.5 |
| — | **不要**基于 `xingtwo/cann-2132-swiglu` 做任何规划 | §4.1 |

---

## 5. 调研问题 4：eigh 落地的工程要点

### 5.1 UB 预算：**192KB 物理 / 184KB 可用**（三源交叉验证）【实测+源码+官方】

**源 1 · 平台配置 ini（官方，本机文件）**
`$ASCEND_HOME_PATH/x86_64-linux/data/platform_config/Ascend910B1.ini:39-58`
```ini
[AICoreSpec]
cube_freq=1850
cube_m_size=16 / cube_n_size=16 / cube_k_size=16
vec_calc_size=128            # 一个 vector 指令周期处理 128 个 fp32 ⇒ vector reg width = 512B
l0_a_size=65536 / l0_b_size=65536 / l0_c_size=131072
l1_size=524288               # 512 KB
ub_size=196608               # ★ 192 KB
ubblock_size=32              # ★ 32 B data block（对齐粒度）
ubbank_size=4096
ubbank_num=64
ubbank_group_num=16
ubburst_in_one_block=32
```
`[SoCInfo]`（同文件 :16-38）：`ai_core_cnt=24`、`cube_core_cnt=24`、**`vector_core_cnt=48`**、
`core_type_list=CubeCore,VectorCore`、**`cube_vector_combine=split`**（分离架构）、`l2_size=201326592`(192MB)、`NpuArch=2201`。
> `vector_core_cnt / cube_core_cnt = 48/24 = 2` —— **这就是官方 Cheevj "MIX AIC 1:2" 的硬件根因**，也是 §3.4 `GetTaskRation()=2` 的来源。

**源 2 · CANN 头文件（官方，本机文件）**
`$ASCEND_HOME_PATH/x86_64-linux/asc/impl/basic_api/utils/kernel_utils_constants.h:127-136`
```cpp
#elif (__NPU_ARCH__ == 2201)
const int32_t  TOTAL_VEC_LOCAL_SIZE = 184 * 1024;   // ★ 用户可用 UB
const uint32_t TOTAL_UB_SIZE        = 192 * 1024;   // ★ 物理 UB
const uint32_t TMP_UB_OFFSET        = 184 * 1024;   // ★ 184KB 之上留给临时
const uint32_t TOTAL_L1_SIZE        = 512 * 1024 - KFC_L1_RESERVER_SIZE; // 512KB-128
const uint32_t SINGLE_MSG_SIZE      = 64;
const uint32_t CACHE_LINE_SIZE      = 64;
const uint32_t TOTAL_L0C_SIZE       = 128 * 1024;
```
同文件 `:193-194`：`const uint16_t ONE_BLK_SIZE = 32;`（`:189` `BLOCK_CUBE = 16`）。

**源 3 · 运行时实测（本机）** —— 见 §3.6：`TOTAL_UB_SIZE=196608  TOTAL_VEC_LOCAL_SIZE=188416  ONE_BLK_SIZE=32`。

**结论（覆盖目标卡 §2.3 的 ⚠️）**：
- 可用 UB = **184 KB = 188416 B**（`TOTAL_VEC_LOCAL_SIZE`），不是 256KB。
- 256KB 出现在同文件 `__NPU_ARCH__==1001/2002/3102`（910A/310P/310B 系），**与 910B 无关**——冲突来源是跨代混引。
- 另有 `GetUBSizeInBytes()/GetRuntimeUBSize()` 接口，但**仅对 `__NPU_ARCH__` 3510/5102/3003/3113 开放**
  （`kernel_operator_sys_var_intf.h:63-96`），**dav-2201 不可用** → 910B 的 UB 预算必须在 **Host tiling 侧**按常量算。

### 5.2 DataCopy 32B 对齐约束【官方原文】

出处：官方技术文章《如何高效处理 Ascend C 非对齐数据？优化技巧全解析》
<https://www.hiascend.com/developer/techArticles/20250627-1>（本地快照 `_scratch/docs/如何高效处理Ascend_C非对齐数据_优化技巧全解析_官方技术文章_昇腾社区.md`）

原文要点（含本文档行号）：
- `:29` 使用 `DataCopy` 传输时，**搬运的数据长度**与**操作数在 UB 上的起始地址**必须 **32 字节对齐**；向量计算的操作数起始地址同样要 32B 对齐。
- `:47-49` Atlas A2（含 910B）**支持 `DataCopyPad`**，用于非对齐搬运。
- `:58-60` `DataCopyExtParams{ blockCount, blockLen, srcStride, dstStride }`：
  `blockLen` 单位为 **Byte**；`srcStride/dstStride` 在 GM 侧单位为 **Byte**，在 VECIN/VECOUT 侧单位为 **dataBlock(32B)**。**两侧单位不同，是最容易写错的地方。**
- `:75-97` Local→GM 搬出时无需关心 `DataCopyPadExtParams`；框架会自动补 dummy 保证 32B 对齐，搬到 GM 时自动丢弃。
- `:101-121` 不支持 `DataCopyPad` 的型号（Atlas 推理/训练系列）的替代方案：mask 掩蔽 / `Pad` / `UnPad` / `GatherMask`。**910B 用不着这条。**

**源码侧印证**：`asc/impl/basic_api/dav_c220/kernel_operator_data_copy_impl.h`
`% ONE_BLK_SIZE == 0` 的断言遍布（`:78 :124 :141 :143 :159 :207 :419 :435 :472 :505 ...`），
`:52-57` 还有 `absUbAddr < TOTAL_UB_SIZE` 的 UB 越界断言。

**eigh 的具体含义（n=512，f32）**：
- 一行 = `512 × 4B = 2048B`，**2048 % 32 == 0 ⇒ 行宽天然 32B 对齐**，无需 `DataCopyPad`。
- 但只要出现「按列取 V/Q 的第 p/q 列」——跨步距为 `lda×4B`——**单列长度 2048B 对齐、但列内元素不连续**，
  必须用 `DataCopyExtParams`（`blockCount=n, blockLen=4B, srcStride=lda*4-4`）或 `DataCopyPad`；
  这正是官方 Cheevj 设计里"列旋转跨步距访存低效 → 交给 CUBE 做 GEMM"的原因。
- **n 非 2 的幂/非 8 倍数时**（如 n=500）：行宽 `500×4=2000B`，`2000%32=16 ≠ 0` ⇒ 必须走 `DataCopyPad` 或
  `strideN = ceil(n,8)`（见 §5.5）。

### 5.3 TbufPool / TPipe 划分建议（eigh 单核驻留行数）

设 `aN = ceil(n, 8)`（8 个 float = 32B，向量操作对齐粒度）。
官方 Cheevj 设计给的划分（出处见 §5.5）：
> `UB 192KB: TBufPool 分配 4行+2tmp = 6*aN*4B`

按 910B 实测口径重算（用 **184KB** 而不是 192KB）：
```
单行字节 = aN * 4B
6 份 = 6 * aN * 4 = 24 * aN 字节
n=512: aN=512 → 24*512 = 12288 B  ← 远小于 184KB
```
⇒ **6 份布局对 n=512 毫不吃紧**。真正吃 UB 的是「一次 DataCopy 多行以做旋转」的批量策略：
在 184KB 预算下，`n=512` 时**最多可同时驻留 184*1024/(aN*4) = 188416/2048 = 92 行**。
建议的分配方案（**具体建议，出处=§5.1 常量 + §5.3 算式**）：

| TBuf | 用途 | 建议尺寸（n=512, aN=512） | 说明 |
|---|---|---|---|
| `bufA` | A 的行块（驻留 4~16 行） | `16 * aN * 4 = 32768 B` | 一次 DataCopy 多行，提高计算访存比 |
| `bufP` | 旋转参数 c/s（每 step n/2 对） | `2 * 256 * 4 = 2048 B` | 与 `bufA` 同 step 使用 |
| `bufV` | V/Q 的行块（列旋转用） | `16 * aN * 4 = 32768 B` | 与 CUBE 累积 GEMM 交接 |
| `bufTmp` | 归约/排序临时 | `8 * aN * 4 = 16384 B` | 对应 `TMP_UB_OFFSET=184KB` 之上不可用 |
| 双缓冲 | 上述 ×2（ping-pong） | 合计 ≈ 168 KB | **< 184KB ✔，但仍需实测确认 TPipe 对齐开销** |
> ⚠️ **必须实测**：TPipe 内部有对齐/元数据开销，实际可 `InitBuffer` 总量可能略小于 184KB。**本报告未做该实测**（见交接说明）。

### 5.4 多核按 n/2 旋转对均分（含 §3.4 的索引陷阱）

官方 Cheevj 设计（出处 §5.5）：
- 每个 step 有 `n/2` 个 (p,q) 配对（n 为奇数时 pad 到偶数）；
- **VEC 核间并行**：把这 `n/2` 对均分给各 VEC 核；
- **CUBE 核间并行**：按 GEMM 的 M 维分块。

tiling 参数：`numBlocks = GetCoreNumAic()`（MIX 模式下取 AIC 核数）。

**本报告补充的工程修正（基于 §3.4 实测）**：
```cpp
// Host 侧 tiling
uint32_t aicNum = ascendcPlatform.GetCoreNumAic();   // platform_ascendc.h:109
uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();   // platform_ascendc.h:114
uint32_t blockDim = aicNum;                          // MIX 1:2，launch 用 AIC 数
// 再算 VEC 侧实际并行度：
//   实数 AIV 核数 = aivNum
//   CPU 域 / 真机 AIV 的 GetBlockIdx() 空间 = blockDim * GetTaskRation() = blockDim * 2
uint32_t vecParallel = blockDim * 2;                 // = 2 * aicNum
uint32_t pairsPerCore = (n / 2 + vecParallel - 1) / vecParallel;
```
核内：
```cpp
int32_t vecCore = (int32_t)GetBlockIdx();        // AIV: 0..2*blockDim-1
// 若 kernel 会被 AIC 也执行到，务必先拦：
if (!ASCEND_IS_AIV) return;                       // 或 if ASCEND_IS_AIC { ...cube 分支... }
```
来源：`asc/impl/basic_api/dav_c220/kernel_operator_sys_var_impl.h:42-79`（§3.4 已引）+ 本机实测。

> 另有官方 API：`PlatformAscendC::CalcTschBlockDim(sliceNum, aicCoreNum, aivCoreNum)`
> 与 `CalcTschNumBlocks(...)`（`platform_ascendc.h:126-138`），用于 MIX 场景自动算 blockDim。**建议 codex 在选型文档里评估是否采用。**

### 5.5 Tiling 起点参数（**官方社区任务已存在 3 份真实 Cheevj 设计**）

抓取来源（GitCode API + raw，`ref=master`，均 HTTP 200）：
- `04_tasks/01_community-task-2026/tasklist/05-1-aclsolverCheevj/willooo/docs/design.md`（178 行）
- `04_tasks/01_community-task-2026/tasklist/05-1-aclsolverCheevj/xiao--hai/docs/aclsolverCheevj_design.md`（550 行）
- `04_tasks/01_community-task-2026/tasklist/05-1-aclsolverCheevj/zzkuner/docs/design.md`（347 行）

**willooo 版（与目标卡 v1 §2.3 完全一致，可视为"官方答案的社区复述"）原文**：

| 参数 | 计算 | 说明 |
|---|---|---|
| `strideN` | `ceil(n, 128)` | **128 字节对齐** |
| `srcN` | `lda` | 源数据步长 |
| `numBlocks` | `GetCoreNumAic()` | MIX 模式全部 AIC 核 |
| `aN` | `ceil(n, 8)` | 向量操作对齐 |

原文摘录：
> - MIX AIC 1:2 模式: VEC 核做 Jacobi 旋转 + Q 累积, CUBE 核做 V*Q GEMM
> - VEC 核间并行: round-robin tournament, n/2 对/step, 均分到各核
> - CUBE 核间并行: GEMM M 维度分块
> - A: 行主序存储, `strideN = ceil(n, 128)`
> - **UB 192KB: TBufPool 分配 4行+2tmp = 6*aN*4B**
> - 内存需求: `~10*n*strideN*4` 字节 GM

**xiao--hai 版（工程细节更足，值得 CC 参考）**：
- workspace 规划：`A0(n*n)`、`A1(n*n)`、`V(n*n)`、`rot(ceil(n/2))`、`diag(n)`、`perm(n)`、`residualBlocks(numBlocks)`；
- **kernel 划分成 8 个 kernel**（InitHermitian / InitVectors / BuildRotations / ApplyMatrixTiles / ApplyVectorColumns / ReduceResidual / ExtractSort / PermuteVectors）；
- tile 更新策略：按 `TILE_M × TILE_N` 二维 tile 应用 1×1/1×2/2×1/2×2 变换，out-of-place `A0→A1` 后交换角色；
- 明确"`TILE_M/TILE_N` 由片上缓冲容量、向量宽度和访存对齐共同决定，**初始以稳定正确为先，性能阶段靠 profiling 调**"。

**zzkuner 版（朴素路线，可作对照/兜底）**：小矩阵（n≤512）单核整矩阵、TilingKey 编码 `(jobz=='V'?6:0)+(uplo=='L'?3:0)+size_level`。
> ⚠️ zzkuner 版把 Jacobi 写成"每次找最大非对角元素"（经典串行循环 Jacobi），**与 round-robin 并行版不是一个量级**，仅供对照。

**性能目标（willooo 版，来自任务书）**：
| N | jobz | uplo | GPU A100(ms) | 目标上限(ms) |
|---|---|---|---|---|
| 512 | V | U | 21.130 | ≤26.4 |
| 1024 | V | U | 87.717 | ≤109.6 |
| 2048 | V | L | 483.208 | ≤604.0 |
| 1024 | N | U | 8.293 | ≤10.4 |

### 5.6 n=512 的数据量账本（校验"超单核 UB"）

```
A 单 batch: n*n*4B = 512*512*4 = 1,048,576 B = 1 MB
V/Q 单 batch: 同上 = 1 MB
用户可用 UB = 184 KB
⇒ 1 MB / 184 KB ≈ 5.7 倍超容  ✔ "超单核 UB" 结论成立，必须分块+多核
batch=64 时 A 总量 = 64 MB（GM 侧，910B GM=64GB@ini memory_size=68719476736，无压力）
GM workspace 估算（willooo: ~10*n*strideN*4）= 10*512*512*4 = 10.5 MB
```
逐行驻留：`n=512` 单行 2048B ⇒ `188416/2048 = 92 行` 上限（§5.3）。

### 5.7 对齐硬约束汇总（编码时逐条对照）

| 约束 | 数值 | 出处 |
|---|---|---|
| UB 起址 & 搬运长度 32B 对齐 | `ONE_BLK_SIZE = 32` | §5.1 源 2 + §5.2 原文 |
| UB 物理 / 可用 | 192KB / **184KB** | §5.1 三源 |
| L1 | 512KB（−128B 保留） | §5.1 源 2 |
| L0C | 128KB | §5.1 源 2 |
| Cube 基本块 | `cube_m/n/k_size = 16`，`BLOCK_CUBE=16` | §5.1 源 1/2 |
| Vector 宽度 | `vec_calc_size = 128`（fp32） | §5.1 源 1 |
| UBBank | `ubbank_size=4096`，`ubbank_num=64`，`ubbank_group_num=16` | §5.1 源 1 |
| baseK 按 C0_size | float 的 C0_size = 8 ⇒ `aN = ceil(n,8)` | 目标卡 §2.3 + §5.5 |
| `strideN` | `ceil(n,128)`（128B 对齐） | §5.5 willooo 原文 |

### 5.8 ★ 平台级硬约束（**不是性能问题，是会直接失分/违规的问题**）

来源：`Ethon-bit/CANN-BatchMatmulMaxSum` README "已知的坑"（该作者已上平台并有排行榜成绩）+ §2.0 官方 skill 原文。

| 约束 | 原文/依据 | eigh 的落地动作 |
|---|---|---|
| **提交代码会被平台做内容扫描** | *"平台对代码做内容扫描 → 提交版不要有 `printf` / `getenv` / 环境变量访问"*（§4.2） | 所有调试输出走 `#ifdef EIGH_DEBUG_PRINT` 宏；**提交前 grep 一遍 `printf`/`getenv`/`getenv(`/`secure_getenv`**；§3.3/§3.4/§3.5 的 printf 是调试用，**不得进提交包** |
| **裸 `__gm__` 指针写 GM 不回写 cache** | 同上 *"必须 `GlobalTensor` + `DataCacheCleanAndInvalid`"* | `eigenvalues`/`eigenvectors` 输出只用 `GlobalTensor` + `DataCopy/DataCopyPad`；**禁止 `__gm__ float* p; p[i]=...`** |
| **多核写相邻地址必须按 cache line 拉开** | 同上 | `CACHE_LINE_SIZE = 64`（§5.1 源 2）；多核写 Q 的相邻列/λ 的相邻元素时按 64B 分段，避免伪共享 |
| **禁止把 CPU 参考实现编进提交包** | TASK-BRIEF §1.1 禁止"CPU 回退"；§4.7e 的 `-Wl,--wrap=` + `FATAL_ERROR` 手法 | 本地门禁加 link wrap 统计 launch 次数；`ref/` 的 Python 实现**绝不**被 kernel 侧 include |
| **只读文件不得修改** | §2.0 原文 *"已有只读文件若修改，CLI 停止而非偷偷忽略"* | `main.asc`/`data_utils.h`/`CMakeLists.txt`/`run.sh`/`scripts/` 一律只读；改了就还原 |
| **提交前必须 `--dry-run`** | §2.0 原文：显示文件列表与 SHA-256、不发源码 | 每次提交前跑；配合"每天 ≤50 次 / 最新提交计榜 / 编译错误也会覆盖"的赛制 |
| **不把静态/CPU 检查说成 NPU 通过** | §2.0 原文 | 汇报口径纪律：CPU 域 PASS ≠ 平台 PASS |

---

## 6. 调研问题 5：无 910B 的性能验证途径

> 本节两条线：**（a）云端真机**（三平台额度/接入，实抓官方原文）；**（b）本机仿真性能**（⭐ 新发现，0 成本可立刻做）。
> 抓不到的额度数字**一律不编**，标注 "抓不到 + URL + HTTP 码"。

### 6.0 ★ 先修正一个前提错误（任务书勘误）

`P0a-调研/01-环境与官方资源调研.md:51` 与目标卡 v1 §3 记的是 **"hidevlab 100h 免费（官方任务书指定）"** —— **这是误记**。

官方 Cheevj 任务书（`/mnt/c/Users/汪子恒/Desktop/cannjudge-项目/P0b-调研/_原始材料/aclsolverCheevj_task_doc.md`）"环境获取"章节原文是**并列三条**：
```
1. 开源仓提供 100 小时免费时长（及时关闭，耗前保存备份）
2. hidevlab notebook 算力：https://hidevlab.huawei.com/online-develop-intro?from=hiascend
3. 额外资源联系昇腾小助手
```
→ **"100 小时"属于第 1 条（开源仓），hidevlab 是单列入口**。而 hidevlab 自己的官方文案是 **"每人初始配额 100 卡时"**（external 账号；inner 账号"不限卡时"）。
**两件事不要混：开源仓 100 小时 ≠ hidevlab 100 卡时。**

### 6.1 ★ 本机已有"仿真性能"通路（**不需要等云端**）

**官方原文**（`.../debug_and_tuning/performance_tuning.md`，经 `api.gitcode.com/api/v5/repos/cann/asc-devkit/contents/docs/...` 直读）：
> *"**NPU域仿真性能分析**：在**非昇腾设备上**，通过毕昇编译器仿真编译后生成可执行程序，可以通过 **msopprof simulator** 完成**性能流水仿真**。**当前仅支持 SIMD 编程场景，SIMT 编程场景不支持。**"*
> 产出：**指令流水图、算子代码热点图、内存通路吞吐率波形图**；需链接 `runtime_camodel`、`npu_drv_camodel`，库目录 `$INSTALL_DIR/tools/simulator/dav_2201/lib`。
> 上板 msopprof 产出：`ArithmeticUtilization.csv`（cube/vector 指令 cycle 占比）、`L2Cache.csv`、`Memory.csv`（UB/L1/L2/主存读写带宽 GB/s）、`MemoryUB.csv`、`PipeUtilization.csv`、`ResourceConflictRatio.csv`（bank conflict）、`OpBasicInfo.csv`（block dim、耗时）、`trace.json`。

**本机实测印证（只读检查）**：

| 项 | 实测结果 |
|---|---|
| `$A/tools/simulator/dav_2201/lib/`（26 个文件） | ✅ 含 **`libruntime_camodel.so`**、**`libnpu_drv_camodel.so`**、`libnpu_drv_pvmodel.so`、`libpem_davinci.so`、`libruntime_cmodel.so`、`libmodel_top.so`、`libffts_model.so`、`libmcu_wrapper.so`、`libesl_top_wrapper.so` + `Ascend910_93_*.toml` |
| `msprof` | ✅ `$A/tools/profiler/bin/msprof`（profiler/bin 下只有 `acp` 与 `msprof`） |
| `msopprof` | ❌ **不在场**（工具本体在独立仓 `https://gitcode.com/Ascend/msopprof`，需另行获取） |
| `dav_*` 仿真目录 | ✅ `dav_1001 dav_2002 dav_2102 dav_2201 dav_3002 dav_3102 dav_3510 dav_5102 dav_9201` |

**并且 CMake 已经把 sim 模式的链接配置写好了**【源码】：
`ascendc_kernel_cmake/asc_modules/CMakeASCInformation.cmake:88-105`
```cmake
if(CMAKE_ASC_RUN_MODE STREQUAL "sim")
    set(_ARCH_TO_DIR_MAP "dav-2002" "dav_2002"  "dav-2201" "dav_2201"  "dav-3510" "dav_3510")
    ...
    set(_ASC_SIM_PATH "$ENV{ASCEND_HOME_PATH}/tools/simulator/${_ASC_INTERNAL_DIR}/lib")
    string(APPEND CMAKE_ASC_LINK_FLAGS " -Wl,-rpath,${_ASC_SIM_PATH} -Wl,-L${_ASC_SIM_PATH} -Wl,--disable-new-dtags")
    link_libraries(runtime_camodel npu_drv_camodel)
    message(STATUS "ASC Simulator enabled: ${_ASC_SIM_PATH}")
endif()
```
→ 也就是：
```bash
cmake -B build -DCMAKE_ASC_RUN_MODE=sim -DCMAKE_ASC_ARCHITECTURES=dav-2201
```
**`dav-2201 → tools/simulator/dav_2201/lib` 这条映射链在本机是完整闭环的**（我逐项验证了目录、库名、toml 均存在）。

> ⚠️ **但"sim 模式能跑"这件事我未实测**（只验证了静态依赖齐备）。这是 §7 R6 的待办。
> ⚠️ **仿真 ≠ 真机**：camodel 是**模型**，给的是趋势/热点/bank conflict 画像，**不是硅片实测 cycle/带宽**。
> 但这已经比"完全不知道性能"强一个量级 —— **建议列为 eigh 性能阶段的第一优先级本机手段**。

### 6.2 云端真机路径（实抓官方原文，额度已核实）

| 平台 | 注册门槛 | 额度（**官方原文数字**） | 有 910B？ | 接入方式 | 能跑 profiler？ | 主要坑 |
|---|---|---|---|---|---|---|
| **组委会申请**（首选） | 已 AtomGit 报名 + 建队 | "每个账号配有一定使用额度"，**数值未公开**；**每队累计 ≤3 次** | ✅ 官网硬约束"算力资源需为 **910B**" | 邮箱发账号密码，**环境已配置完成，可直接使用** | 推定可以（真机） | 审批时延；3 次上限；依赖人工邮件 |
| **CANNLab** | **AtomGit(GitCode) 账号**（手机/邮箱/微信），**免华为云账号、免白名单** | NPU **初始 100 卡时**（1 卡 = 100h；8 卡 = 12.5h）；CPU **720 核时**（16vCPU ≈ 45h）；**100 积分 = 1 卡时** | ✅ **A2 = Ascend910B**（1 卡/8 卡）+ A3(910C) | **WebIDE**（Chrome，最多 3 窗口）+ **本地 VSCode**（CANNLab Dev Space + Remote-SSH） | 结构可行；官方 Ascend C Toolkit 插件**内置"性能调优：性能泳道分析与结果拼图"** | ① **开机即扣卡时**；单卡**空闲 30 分钟**才自动关机；② **A2/A3 不能原地切换**，换机须删环境（`/mnt/workspace`、`/home` 数据不保存）；③ 免费 CPU 环境是 **ARM 鲲鹏，非 x86**；④ WebIDE 不支持 Firefox；⑤ 手册记录 GitCode 偶发限流 |
| **hidevlab / HiDevLab** | **华为账号**（手机/邮箱）+ **算力资格申请**（官方："大约需要 **2 个工作日**"，"开通后长期有效"；非常用浏览器/IP 需短信验证） | 官方前端文案："**每人初始配额为 100 卡时**"（external）；inner 账号"不限卡时"；新人礼"提交获取 **100 免费卡时**" | ⚠️ **无法确证**：创建环境页默认机型 `910C`；设备清单 API 未登录返回 **401 身份认证失败** | **WebIDE / VSCode / AI IDE（Trae/通义灵码/CodeBuddy/Cursor）/ SSH 直连** | 有 SSH 直连 ⇒ 具备条件 | ① 资格人工审核 2 工作日；② **连续 1 小时未使用自动关机**、**连续 2 周未开机自动释放**；③ Notebook 入口"每天 **6 小时**，连接即计时"；④ 机型是否含 910B 未知；⑤ 自定义镜像准备要 10-30 分钟 |
| **启智 OpenI** | 手机号/微信绑定（**解绑微信即停用算力**） | 官方："**单日用户积分的获取上限为 100 分**"；"消耗积分 = 单价 × 卡时 × 节点数"；每 **6 分钟**计费一次；**910B 单价未公开**（页面是模板变量 `{{price.NPU_910b}}分/卡时`） | ✅ 资源页官方列 `Ascend 910` 与 `Ascend 910B`；⚠️ 但 NPU 调试文档只写 "**资源规格：提供 `Ascend 910` 算力卡**"（文档自相矛盾） | ModelArts 控制台 / JupyterLab | ❌ **基本不行** | ① "**镜像：只能选择平台提供预设镜像，不可提交自定义镜像**"；② "**NPU 调试任务无法使用 pip 或 conda 自行安装第三方库**"；③ **无 SSH**（docs 全量 grep `ssh` 无命中）；④ "部分 NPU 资源无法提供访问外部网络" |
| **ModelArts / 昇腾云免费额度** | — | ❌ **抓不到**：`huaweicloud.com/product/modelarts.html`、`/product/modelarts/notebook.html`、`/product/ascend.html`、`/free/` 全部 HTTP 200 但返回**同一份 29186 字节混淆 JS 反爬壳**（grep 免费/试用/910/昇腾 0 命中）；`edu.huaweicloud.com/programs/ascend.html` → **404** | 未知 | 未知 | 未知 | **无法评估，不写任何数字** |

**抓取证据（如实记录失败项）**：
```
gitcode.com/cann/cannlab                              → HTTP 403（AtomGit 403 页；API 侧 403 Unauthorized READ by groupId 14262514）
api.gitcode.com/.../cann/infrastructure/contents/docs/CANNLab/V2/CANNLab用户手册.md → HTTP 200（32KB 官方正文，CANNLab 全部数字来源）
hidevlab.huawei.com/.../webIde/listDeviceType          → HTTP 401 {"code":401,"msg":"身份认证失败"}
r.huaweistatic.com/s/HiDevLabWeb/lst/static/index-*.js → HTTP 200（1.52MB，hidevlab 全部规则文案来源）
openi.pcl.ac.cn/docs/quickstart/resources.md          → HTTP 200（docsify raw markdown 可直读）
openi.pcl.ac.cn/reward/point/rule                     → HTTP 200 但为 SPA 壳（64357B），正文需登录
cann-elec.gccorg.com                                  → HTTP 200（含"算力支持"章节原文）
www.hiascend.com/developer/cloud-lab                  → curl: (35) TLS connect error: unexpected eof（重试仍失败）
```

**组委会申请原文**（`https://cann-elec.gccorg.com/` §算力支持）：
> *"**指定算力平台已搭建赛事所需环境，登录即可使用。**"*
> *"**线上预赛 · 邮件申请**：报名完成后，以队伍为单位申请…审核通过后，组委会通过邮箱发送**指定算力平台的账号和密码；环境已配置完成，可直接使用**。**每个账号配有一定使用额度。** 参赛期间额度用完，可再次通过邮件申请；**原则上每支队伍累计申请不超过 3 次**。邮件申请：**zhouyicheng@gccorg.com**"*
> *"赛事要求使用 **CANN 社区版 9.0.0**，**算力资源需为 910B**。"*

**推荐排序（更新的结论）**：
1. **本机 msopprof simulator**（0 成本、今天就能做、SIMD 场景可用）→ 拿性能趋势与热点，指导迭代
2. **组委会 910B 真机**（唯一与评测同构；环境已配好；但 ≤3 次，要省着用 → 只在"功能已稳、要做最终性能确认"时用）
3. **CANNLab A2**（GitCode 账号即可、100 卡时、有 SSH ⇒ 可跑 msprof/msOpProf 上板采集）
4. **hidevlab**（有 SSH 但机型未知、资格要审 2 天 → 作为第四条腿）
5. **启智 OpenI**：**不建议**（禁自定义镜像 + 禁 pip/conda + 无 SSH ⇒ profiler 链路基本不可用）

### 6.3 CPU 域能验证什么 / 不能验证什么（**官方原文 + 本机实测**）

**官方文档 URL（权威）**
- CPU 域孪生调试：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/docs/zh/guide/programming_guide/debug_and_tuning/functional_debug/cpu_twin_debug.md>
  （同源仓可直读：`https://api.gitcode.com/api/v5/repos/cann/asc-devkit/contents/docs/zh/guide/programming_guide/debug_and_tuning/functional_debug/cpu_twin_debug.md`）
- 调试调优总览：`.../debug_and_tuning/overview.md`；性能调优：`.../debug_and_tuning/performance_tuning.md`
- 平台信息 API：`.../api/Utils-API/platform_info/PlatformAscendCManager.md`、`.../PlatformAscendC/GetCoreNumAic.md`、`.../GetCoreMemSize.md`

**官方逐字原文（关键 6 条）**
1. *"**相同的算子代码可以在 CPU 域调试精度，NPU 域调试性能。**"*（overview.md）
2. *"CPU 侧验证核函数（Kernel），gdb 调试、使用 printf 命令打印。**当前 SIMT 编程场景不支持。**"*
3. acl 打桩：*"仅对**部分** acl 接口进行适配…**不支持用户自行链接 ascendcl 库**"*；
   **Profiling 采集 `aclprofInit/aclprofSetConfig/aclprofStart/aclprofStop/aclprofFinalize` 属"无实际功能接口，打桩实现"**。
   → 【本机印证】`libcpudebug_acl_stub.so` 确实导出了这些 `aclprof*` 符号（§3.8 的 179 个符号清单）。
4. BuiltIn 置空：*"`__aicore__`、`__global__`、`__host__`、`__simd_vf__`、`__simt_vf__`、`__gm__`、`__ubuf__`…**系统框架将这些关键字定义为空**"*
   → *"仅通过 BuiltIn 关键字区分的函数签名将被视为相同"，导致**重定义编译错误***。
   【本机印证】`stub_def.h:36-60` 逐条 `#define` 成空（§3.8）。
5. 工具归属：`msOpProf` 采 *"Ascend C 算子在 **AI 处理器上**执行的性能数据"*（= 上板）；
   非昇腾设备用 **`msopprof simulator`**，*"仅支持 SIMD 编程场景"*。
6. **平台信息（回答 tiling 侧的疑问）**：
   - `PlatformAscendCManager::GetInstance` 注释原文：*"**在仅有 CPU 环境、无对应的 NPU 硬件环境时，需要传入 `customSocVersion` 来指定对应的 AI 处理器型号**…因为 GetInstance 实现属于单例模式，**仅在第一次调用时传入的 `customSocVersion` 生效**。"*
   - `GetCoreNumAic()`：A2/A3 分离模式返回 **Cube Core 核数**；**"约束说明：无"**。
   - `GetCoreMemSize(CoreMemType::UB, size)`：取 UB/L1/L0A/B/C/L2/HBM 字节数；**"约束说明：无"**。

**结论表**

| ✅ 能在 CPU 域拿到 | ❌ 不能在 CPU 域拿到 |
|---|---|
| 数值正确性、精度、边界/泛化用例（printf + DumpTensor；**gdb 本机不可用**，见 §3.9） | **真实 cycle 数、指令耗时占比、Cube/Vector 利用率** |
| 执行流程、分支/循环/同步逻辑是否正确（分离架构每 AI Core **3** 子进程 = 1 Cube + 2 Vector —— **本机 §3.4 已实测**） | **真实带宽（UB/L1/L2/HBM GB/s）、bank conflict、L2 命中率、Roofline** |
| Ascend C 的**标称**平台参数：显式指定 `customSocVersion` 后取到的核数、UB/L1/L0 容量、SoC 版本 —— **是查表标称值，不是实测值** | 任何 profiling 数据（`aclprof*` 全为打桩，**调用不报错但无数据**）—— 本机符号表已印证 |
| 主机侧参考实现与 golden 比对（**§3.5 已实测：判分公式 100% 可本地复现**） | SIMT 场景的任何验证（官方明示不支持） |
| UB/L1/L0 常量与真实硬件一致（**§3.6 已实测 196608 / 188416 / 32**） | 依赖 `ascendcl` 真实运行时的接口（**CPU 域不允许自链接 ascendcl**） |

**工程注意（由官方原文直接推出，给 codex/CC）**：
1. tiling 里 `GetCoreNumAic()/GetCoreMemSize()` 在 CPU 域**能编译、能返回**，但必须**显式指定** `customSocVersion = dav-2201 / Ascend910B`（单例只吃第一次调用），
   否则会按错误机型切分；且返回值是**标称规格** ⇒ **分核数与 UB 预算的最终结论必须在 910B 真机复算**。
2. Device/Host 仅靠 `__aicore__` 区分的同名函数在 CPU 域会**编译失败** ⇒ eigh 里避免"仅靠 BuiltIn 关键字区分重载"。
3. 性能阶段双轨：**(a) 本机 `msopprof simulator`（SIMD 指令级仿真，无需硬件）** + **(b) 910B 真机（组委会 / CANNLab A2）上板跑 msOpProf/msprof** 取真实 cycle/带宽。

---

## 7. 风险与未决问题（给主 Agent 的决策输入）

| # | 风险/未决 | 影响 | 建议动作 |
|---|---|---|---|
| R1 | **本机无 gdb、无 sudo** | 官方 CPU 域 gdb 单步调试链断裂 | 找一台有 root 的机器补验一次；或接受 printf-only（替代：`ascendc-crash-debug` skill 的 memcheck 脚本，见 §4.3b） |
| R2 | **本机无 cmake** | CC/pi 若按目标卡 §3 用 cmake 会立刻失败 | 把 `pip install cmake` 写进环境脚本；或统一用 §3.10 的 g++ 直编脚本 |
| R3 | **Matmul/CUBE 在 CPU 域的可验证性未知** | MIX AIC 1:2 设计无法本地闭环 | 立刻补一个最小 Matmul CPU 域用例（<30 min） |
| R4 | `/tmp` 每次 bash 调用重置 | 任何多步构建必须单次完成 | 落地脚本要自包含 |
| R5 | 目标卡 §1.3 的 mssanitizer 对齐扫描 | 工具缺 | 用 `ascendc-crash-debug/references/memcheck` + `scripts/run_memcheck_pre.sh`（§4.3b）替代；或换机器 |
| R6 | **`sim` 模式能跑但未实测** | 决定"无卡性能验证"是否成立 | 30 min 实验：`cmake -B build -DCMAKE_ASC_RUN_MODE=sim -DCMAKE_ASC_ARCHITECTURES=dav-2201`（依赖齐全已核实，§6.1） |
| R7 | ~~CANNJudge 平台侧提交契约不明~~ **已解决** | — | 已实抓官方 skill 全文，见 §2.0；动手前先 `info`+`download` 确认 `code_template` |
| R8 | **eigh 走 `npu_kernel_dev` 则要写 `.asc`**，而本报告 §3 的 CPU 域实测全是 `.cpp` | `.asc` + `--run-mode=cpu` 的本地验证链**未实测** | 用 §4.3c 的 `ascendc-direct-invoke-template` 在 30 min 内验一次 |
| R9 | `xingtwo/cann-2132-swiglu` 不存在（404） | 若已有方案引用它会落空 | 回问确切 URL；短期用 `Ethon-bit/CANN-BatchMatmulMaxSum` 替代（§4.1） |

---

## 8. 附录

### 8.1 关键本机坐标（复核用）

```
CANN 根              /home/wzh/go/ascend/cann-9.0.0   （cann -> cann-9.0.0 软链）
环境脚本             /home/wzh/go/ascend/cann/set_env.sh
头文件（新 API）     $A/asc/include/**, $A/asc/impl/**
头文件（兼容层）     $A/x86_64-linux/tikcpp/tikcfw/**  → 软链到 asc/include、ascendc/include
CPU 调测库头         $A/tools/cpudebug/include/{tikicpulib.h,kern_fwk.h,cpu_debug_launch.h,stub_def.h}
CPU 调测库           $A/tools/tikicpulib/lib64/{libascendc_acl_stub.so,libcpudebug_*.so,Ascend910B1/libcpudebug.so}
仿真器               $A/tools/simulator/{Ascend910B1,dav_2201}/lib/libpem_davinci.so
平台配置             $A/x86_64-linux/data/platform_config/Ascend910B1.ini
CMake（框架化）      $A/tools/tikcpp/ascendc_kernel_cmake/fwk_modules/
CMake（Kernel 直调） $A/x86_64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake
CMake（tikicpulib）  $A/tools/tikicpulib/cmake/cpudebug-config.cmake
官方工程模板         $A/tools/new_op_project_template/custom_op/, $A/tools/op_project_templates/ascendc/{aclnn,customize}/
UB/L1/L0C 常量       $A/x86_64-linux/asc/impl/basic_api/utils/kernel_utils_constants.h:127
MIX 进程/索引语义    $A/x86_64-linux/asc/impl/basic_api/dav_c220/kernel_operator_sys_var_impl.h:42,62
BuiltIn 置空         $A/tools/cpudebug/include/stub_def.h:36-60
```

### 8.2 关键外部 URL（全部实抓确认可达）

| 内容 | URL | 状态 |
|---|---|---|
| CPU 域孪生调试（官方文档） | https://www.hiascend.com/document/detail/zh/canncommercial/latest/programug/Ascendcopdevg/atlas_ascendc_10_0073.html | 已抓快照 |
| 非对齐数据处理（官方技术文章） | https://www.hiascend.com/developer/techArticles/20250627-1 | 已抓快照 |
| 官方 CPU 域样例 CMake | https://raw.githubusercontent.com/Ascend/samples/master/cplusplus/level1_single_api/4_op_dev/6_ascendc_custom_op/kernel_invocation/Add/CMakeLists.txt | HTTP 200（96 行） |
| 社区任务交付契约 | https://gitcode.com/cann/cann-ops-competitions/blob/master/04_tasks/01_community-task-2026/README.md | HTTP 200 |
| 真实提交工程（天梯赛） | https://gitcode.com/cann/cann-ops-competitions/tree/master/01_official/cann-ops-ladder-2026/July/chunk_scaled_dot_kkt/submissions/dhltat | API 200 |
| Cheevj 设计文档 ×3 | https://gitcode.com/cann/cann-ops-competitions/tree/master/04_tasks/01_community-task-2026/tasklist/05-1-aclsolverCheevj | API 200 |
| 作品提交规范 CONTRIBUTING | https://gitcode.com/cann/cann-ops-competitions/blob/master/CONTRIBUTING.md | HTTP 200 |

### 8.3 复现本报告全部实测的最短路径

```bash
# 1) 装 cmake（一次性）
python3 -m venv /tmp/v && /tmp/v/bin/pip install cmake

# 2) ① 官方 CMake 路径（§3.1/§3.3）：取官方 CMakeLists + 自备 kernel/main → 编 eigh_demo_cpu → 运行
# 3) ② g++ 直编路径（§3.10）：bash cpu_twin_debug.sh /tmp/b eigh_kernel.cpp main.cpp
# 4) ③ UB 常量实测（§3.6）：在 kernel 里 printf TOTAL_UB_SIZE / TOTAL_VEC_LOCAL_SIZE / ONE_BLK_SIZE
# 5) ④ 进程/索引实测（§3.4）：在 kernel 里 printf GetBlockIdx / GetBlockNum / GetTaskRation / ASCEND_IS_AIV
```
> 全部实测均在**无 NPU、无 cmake（装 pip 版后）**的本机完成；每条结论的命令与输出原文见 §3。

---

## 交接说明

**完成了什么**

1. **§2 工程结构（问题 1）**：用 GitCode API 实抓了 `cann-ops-competitions` 的官方目录契约（社区任务交付结构 + 竞赛作品结构）与一份**真实完整提交工程** `chunk_scaled_dot_kkt/submissions/dhltat`（op_host/op_kernel/tests/examples/CMakeLists/build.sh 逐文件列出并读了 CMakeLists 原文），给出每个文件职责表 + 三套 CMake 体系辨析 + eigh 落地文件树建议（含"算法主体做成纯头文件，CPU 验证与上板共用"的关键建议）。
2. **§3 CPU 域孪生调试（问题 2，硬要求）**：在本机 **真实跑通了两条路径**（官方 CMake 路径 + 手工 g++ 路径），并做了 4 组实测：
   - 官方 CMake `-Dproduct_type=ascend910B1` configure/build/run 全绿；
   - MIX 进程模型实测（blockDim=8 → 24 进程；AIV 的 `GetBlockIdx()` ∈ [0,16)、`GetTaskRation()=2`），并用 CANN 源码行号定位证实；
   - **自研 Jacobi eigh kernel 跑通**：λ 非降序、`‖QᵀQ−I‖_F=1.43e-7`、重构误差 `9.42e-7`，**双双满足判分 1e-4 门槛**，λ 与解析解最大差 5.6e-7；
   - UB 常量实测 `196608 / 188416 / 32`。
   全部给了可复制命令块、真实输出原文、以及 5 条踩坑记录（含 2 段真实报错原文与根因定位方法）。
3. **§5 eigh 工程要点（问题 4）**：**关闭了目标卡 §2.3 的 UB 冲突**（192KB 物理 / **184KB 可用**，平台 ini + CANN 头文件 + 运行时实测三源一致；256KB 属于 910A/310P，与 910B 无关）；给出 32B 对齐官方原文要点与 `DataCopyPad` 的 `srcStride/dstStride` 单位陷阱；给出 n=512 的 UB 驻留行数上限（92 行）与 TBuf 划分建议表；给出 MIX 多核均分的**索引修正代码**；找到并摘录了 **3 份真实的官方社区任务 aclsolverCheevj 设计文档**（willooo 的 tiling 表与目标卡完全一致，另附 A100 性能门槛表）；新增 **§5.8 平台级硬约束 7 条**（提交版禁 `printf`/`getenv`、`GlobalTensor` 写 GM、cache line 拉开多核写、禁编入 CPU 参考实现、只读文件不得改、提交前 `--dry-run`、汇报口径纪律）。
4. **★ §2.0 平台提交契约（本轮最关键的发现，修正了任务书的理解）**：全文实抓官方 skill `cannjudge-submit`（`SKILL.md`/`README.md`/`references/kernel-project.md`），确认 **CANNJudge 平台只认两种工程**（`npu_kernel_dev` = 提交一个 `kernel.asc` + 可选根目录 `.h`；传统算子工程 = 只读 4 个文件），并明确 *"核函数工程不需要伪造 op_host/op_kernel 目录"*。§2.5 据此给出**方案 A / 方案 B 两套文件树**，并把"先 `info`+`download` 确认 `code_template`"列为 P0 前置动作。
5. **§4 可复用资产（问题 3）**：5 个资产**逐仓实抓核实**（GitHub/GitCode API + raw），给出真实目录树、关键文件清单、HTTP 状态码证据与"能抄/不能抄"逐条结论。重要发现：`xingtwo/cann-2132-swiglu` **实抓 404（owner `XingTwo` 存在但 `public_repos: 0`）**；`mikoto0418/cann-add-rms-norm-bias` **是本清单最值钱的仓**（内含 45 个 CANNBot skills，其中 `ascendc-direct-invoke-template` 就是 §2.0 方案 A 的可编译模板，`ops-simulator` 直通 §6.1）。另附 §4.7 交叉印证（三份互不相干的仓在 `--npu-arch=dav-2201` + 链接库上完全一致）+ `-Wl,--wrap=` 单 launch 门禁手法。
6. **§6 性能验证路径（问题 5）**：三平台额度与接入**全部实抓官方原文**（CANNLab 100 卡时 / A2=910B；hidevlab 每人初始 100 卡时但机型未确证；启智禁自定义镜像+禁 pip+无 SSH）；**修正任务书勘误**（§6.0："hidevlab 100h"是误记，100 小时属开源仓入口）；**★ 新发现本机已有仿真性能通路**（§6.1：`tools/simulator/dav_2201/lib/` 依赖齐备 + `CMakeASCInformation.cmake:88-105` 已配好 `-DCMAKE_ASC_RUN_MODE=sim` 链接），并辨析了 `npusim`（仅 950）与 `msopprof simulator`（仅 SIMD）**不是一回事**。
7. **§1 环境基线**：实测发现 **本机没有 cmake、没有 gdb、没有 sudo**，cmake 可用 pip 补、gdb 补不上；实测 `/tmp` 每次 bash 调用重置、`$HOME` 只读。**这三条对其他执行体是硬约束。**
8. **§6.3**：明确列出 CPU 域"能验/不能验"清单（能验判分口径 100%，不能验任何性能数字），并补上官方关于 `PlatformAscendCManager::GetInstance` 必须显式传 `customSocVersion` 且**单例只吃第一次调用**的原文。

**未完成什么 / 卡点（如实记录）**

1. **gdb 单步调试未验证**：本机 `gdb` NOT-FOUND 且无 sudo 无法安装。官方 gdb 命令序列已按文档原文抄录（§3.9），但**没有执行证据**。替代：§4.3b 的 `ascendc-crash-debug` skill memcheck 脚本。
2. **mssanitizer 未验证**：工具不在本机 `$ASCEND_HOME_PATH/tools/` 下（目标卡 §1.3 要求的对齐扫描暂时做不了）。替代同上。
3. **Matmul/CUBE 高层 API 在 CPU 域的可执行性未验证**：我的实测 kernel 只用了 Basic/Vector API。这直接关系到 **MIX AIC 1:2 设计（VEC 旋转 + CUBE 做 V·Q GEMM）能否本地闭环验证**，是最大盲区。
4. **`sim`/camodel 模式未实测**：只做了静态依赖核实（`libruntime_camodel.so` / `libnpu_drv_camodel.so` / `libpem_davinci.so` / `dav_2201` 目录 / CMake 链接规则**全部逐项确认存在**），**没有真正跑过一次 `-DCMAKE_ASC_RUN_MODE=sim`**。
5. **`.asc` 语言的 CPU 域验证链未实测**：本报告 §3 的全部实测都是 `.cpp` + tikicpulib 路径。若 eigh 走 `npu_kernel_dev`（要写 `kernel.asc`），则"`.asc` + `--run-mode=cpu` / `--npu-arch=dav-2201` 能否在本机做数值验证"**尚未验证**（§7 R8）。
6. **TPipe 实际可 InitBuffer 总量未实测**：§5.3 的双缓冲方案（≈168KB）是按 184KB 常量推的，**尚未用真实 InitBuffer 撞过边界**。
7. **未做平台侧任何网络操作**：本会话审批策略下**没有也不应**用真实账号登录 CANNJudge，因此 §2.0 全部内容来自**官方 skill 源码与文档原文**，未经平台实测回执。
8. **一处未核实的小项**：GitCode `skills/cannjudge-submit/` 下 `project_files.py` 的文件名来自目录 API 列表（HTTP 200 返回该 entry），子代理未单独 raw 探测其内容，故该文件**存在性已证、内容未读**。

**下一步（按优先级，给主 Agent 派活建议）**

1. **（最高，P0，10 min）** 用官方 skill `info`+`download` 拉 eigh 题，读 `.cannjudge-project.json` 的 **`code_template`** —— 这决定后面所有工程动作走方案 A 还是方案 B。→ 需要**真实账号**，只能由主 Agent 或人工做。
2. **（最高，30 min）** 补一个 **Matmul 最小 CPU 域用例**：验证 `AscendC::Matmul` 高层 API 在 tikicpulib 下是否能跑。这决定 eigh 的 MIX 设计是否可本地迭代。→ 建议派给 **CC 或 pi**。
3. **（高，30 min）** 试 `-DCMAKE_ASC_RUN_MODE=sim -DCMAKE_ASC_ARCHITECTURES=dav-2201`（依赖已核实齐备）+ 读 `ops-simulator` skill。这是**本机唯一可能拿到性能画像的通路**，优先级高于申请云端。→ 建议派给 **CC**。
4. **（高，30 min）** 若 eigh 是 `npu_kernel_dev`：用 §4.7d 的 `mikoto0418/src/{CMakeLists.txt,kernel.asc,run.sh}` 壳 + §4.7a 的构建参数，跑通 `.asc` 的最小 CPU 域验证。→ 建议派给 **CC**。
5. **（高，20 min）** 把 §3.10 的最小回归脚本落到 `src/scripts/cpu_twin_debug.sh`，并让 `ref/` 直接复用 §3.5 的 host 侧 `‖QᵀQ−I‖_F` / `‖A−QΛQᵀ‖_F` 校验代码（那就是判分公式）。→ 建议派给 **CC**。
6. **（中）** 环境脚本补 `pip install cmake`（或确认全员用 g++ 直编路径）+ 把 §5.8 的 7 条平台硬约束写进编码规范。→ 建议并入 `README.md` / 集成契约（**主 Agent 写区**）。
7. **（中）** 拉 `atomgit.com/cann/cannbot-skills`（Linux 版脚本，Windows 部分要去掉），优先读 `ascendc-direct-invoke-template` / `ops-simulator` / `ascendc-perf-optimize` / `ascendc-precision-debug`。
8. **（中）** 邮件申请组委会 910B（`zhouyicheng@gccorg.com`，≤3 次）——**唯一与评测同构的真机**，要省着用。同时开 CANNLab（GitCode 账号即可，100 卡时，A2=910B，有 SSH）。
9. **（低）** 找一台有 root 的机器补 gdb 单步调试证据 + mssanitizer。

**对写区纪律的说明**：本执行体严格遵守"只写 `docs/调研-AscendC工程范式.md`"。
所有实测均在 `/tmp`（每次调用重置、不落盘、不污染仓库）内完成，**未在 `src/`、`ref/` 或仓库其他路径创建任何文件**。
（注：仓库根目录出现的 `cmake-4.4.4-*.whl` 不是本执行体产生的 —— 我的 pip 安装全部在 `/tmp/v` 与 `/tmp/eigh-probe/venv` 内，`pip` 缓存被本沙箱禁用。）
