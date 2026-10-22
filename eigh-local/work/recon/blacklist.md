# 合规红线 · 禁用接口黑名单（C 部分）

> 执行体：**W6** · 2026-10-10 · 写域 `work/recon/**`
> 目的：给 **W1（kernel_ub）/ W2（kernel_block）/ W3（host）** 一份**可 grep 自检**的禁用清单，
> 避免在提交代码里"无意中"踩到题面三条红线。
> **每条都带出处**（本机绝对路径 + 行号，或题面/quota 来源）。⚠️ 表示未独立验证。

`A=/home/wzh/go/ascend/cann-9.0.0`

---

## 0. 三条红线（原文出处）

### 0.1 我方的转述（`TASK-BRIEF.md` §1）
> 禁止：调用完整对称特征分解实现（含任何 `/aclnn` 分解类接口）、CPU 回退、只输出部分特征对

出处：`/home/wzh/go/cannjudge/eigh/TASK-BRIEF.md:16`（以及 `README.md`「设计契约」第 5 条）

### 0.2 官方 skill 对"CPU 回退"的**官方措辞**（更有约束力，可直接引用）
`/home/wzh/go/cannjudge/eigh/tools/cannjudge-submit/references/kernel-project.md`（原文）：
> Host 使用 shape/dtype/availableCoreNum 做切分，在传入 stream 上启动实际NPU核函数；**不从CPU读取张量数据代算**。

→ **"不从 CPU 读取张量数据代算"就是"CPU 回退"的可执行定义。** 归约成三条禁令：
- ❌ host 侧（`TilingFunc`/`InferShape`/任何 `optiling`/`ge` 代码）**读 A 的数据**做数值计算；
- ❌ kernel 里通过任何机制把计算**转交给 ARM CPU**（AI CPU / Host CPU 引擎）；
- ❌ 用 CPU 库（numpy/scipy/Eigen…）算完再写回。

### 0.3 官方 skill 对「禁用额外文件」的措辞（顺带）
`tools/cannjudge-submit/SKILL.md`：
> 禁止额外提交 judge.asc、main.asc、data_utils.h；排除构建、测试、日志、二进制和会话凭据。
> 已有只读文件若修改，CLI停止而非偷偷忽略
→ **W1/W2/W3 只许改 4 个可编辑文件**（见 `docs/题目模板-官方原件解析.md` §4 的迁移清单）。

---

## 1. 黑名单 A —— 「完整对称特征分解」接口

### 1.1 ★ 本机实测结论：**这台机器上根本不存在这类接口**（所以"误用"的风险主要在**你自己不要写**）

实测命令与结果（本次实跑）：
```bash
# (1) 枚举一切以 Eigh/Syev/Svd/... 结尾的 aclnn 接口名
grep -rEio "aclnn[A-Za-z]*(Eigh|Eig|Syev|Syevd|Syevj|Syevx|Svd|Gesvd|Gesdd|Linalg[A-Za-z]*|Potrf|Getrf|Geqrf|Orgqr|Orghr|Stein|Steqr|Schur|Cholesky|Qr)" \
     $A/x86_64-linux/include/ $A/x86_64-linux/lib64/ $A/python/site-packages/ $A/opp/ $A/tools/
# → 零命中
```
```bash
# (2) 扫所有 .so 的导出符号
for f in $A/x86_64-linux/lib64/*.so; do nm -D --defined-only "$f" | grep -Ei "eigh|syev|gesvd|gesdd|potrf|getrf|geqrf"; done
# → 只命中 lib_caffe_parser.so / libacl_mdl.so / libaicore_utils.so / libaihac_codegen.so / libaoe_runner.so
#   里的 *Weight* / *PadHeightAndWidth* 等含 "eigh"/"idth" 子串的**无关**符号（假阳性）
```
```bash
# (3) 本 install 里 aclnn 接口的总清单
nm -D --defined-only $A/x86_64-linux/lib64/libopapi_oam.so | grep aclnn
# → 只有 24 个，全部是 OAM 检测算子：aclnnDetectFlashAttentionScore{,Grad}{,V2}、
#   aclnnDetectFlashAttentionVarLenScore{,V2}、aclnnDetectFlashAttentionUnpaddingScoreGrad{,V2}、
#   aclnnDetectMatMulNd、aclnnHbmStressTestPi、aclnnPrecisionCompareV2、aclnnStressDetectVoltage
nm -D --defined-only $A/x86_64-linux/lib64/libnnopbase.so | grep aclnn | awk '{print $3}'
# → 42 个，全部是 aclnnOpInfoRecord::*（日志/ini 解析工具类）+ aclnnInit/aclnnFinalize/aclnnReselectStaticKernel
```

**根因**：本 install 是**裁剪版 toolkit**（只有 OAM 算子）——
`$A/opp/built-in/op_impl/ai_core/tbe/impl/` 下**只有 `ops_oam/`**；
`$A/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/` 下**只有 `aic-ascend910b-ops-info-oam.json`**，
实测该 JSON 的顶层 key 只有 3 个：`DetectFlashAttentionScore`、`DetectFlashAttentionScoreGrad`、`DetectMatMul`。

### 1.2 但**仍然必须**列入黑名单的接口名（一旦你 `#include` 或 `GetLibApi` 调它就违规）

这些名字**本机不存在**，但**在完整 CANN / 910B 评测环境里可能存在**，且**题面点名禁止**：

| 接口族 | 语义 | 为什么禁止 |
|---|---|---|
| `aclnnLinalgEigh` / `aclnnEigh` | 实对称特征分解（题面同名） | **就是题目本身** |
| `aclnnLinalgSyevd` / `aclnnSyevd` / `aclnnLinalgSyevj` / `aclnnSyevj` / `aclnnSyev` | LAPACK 风格 `syev*`（Cheevj 的实对称版） | 完整特征分解 |
| `aclnnLinalgSvd` / `aclnnSvd` / `aclnnGesvd` / `aclnnGesdd` | SVD | 可由 SVD 直接得 eigh（`A = UΣVᵀ`，对称时 `U=V`）→ **等价作弊** |
| `aclnnLinalgSchur` / `aclnnSchur` | Schur 分解 | Schur + 对角化 = 特征分解 |
| `aclnnLinalgQr` / `aclnnGeqrf` / `aclnnOrgqr` | QR | 单用不违规（见 §4 灰名单），**但 `eig(QR 迭代)` 组合违规** |
| `aclnnLinalgCholesky` / `aclnnPotrf` | Cholesky | 单用不违规（见 §4） |
| `aclnnLinalgLu` / `aclnnGetrf` | LU | 同上 |
| `aclnn` 下任何 `*Linalg*` 前缀 | 线性代数域 | **题面原文「含任何 `/aclnn` 分解类接口」→ 一律回避** |

**→ 可执行的判定规则（给 W1/W2/W3）：**
> **提交的 4 个文件里，出现字符串 `/aclnn`、`aclnn` 后跟任何非本算子名字，即视为违规。**
> 例外：**官方模板自带的** `op_host/CMakeLists.txt:16-18` 的
> `npu_op_library(cust_opapi ACLNN ${autogen_aclnn_src})` —— 那是**为「我们自己的 LinalgEigh」生成 aclnn 封装**，
> 不是调用别人的分解接口。**CMake 原样不改**（架构契约 §1），所以这一处不算违规。

### 1.3 ⚠️ 边界说明（**必须诚实标注**）
我**没有**在真机/完整 CANN 上枚举 aclnn 接口清单。§1.2 的表是**题面语义推导 + 通用 LAPACK 命名知识**，
**不是本机实测**。若 W1/W2 在真机上看到实际存在的接口名，**以真机为准**。

---

## 2. 黑名单 B —— CPU 回退（★ **本机确实存在多个开关，这是最容易踩的红线**）

### 2.1 ⛔ `OpDef::HostCPU()` —— **字面意义上的 host CPU 执行引擎**

出处：`$A/x86_64-linux/include/register/op_def.h:521`
```cpp
  OpHostCPUDef &HostCPU(void);
```
`OpHostCPUDef` 类定义（同文件 **310-341**）：
```cpp
class OpHostCPUDefImpl;
class OpHostCPUDef {
public:
  OpHostCPUDef();
  OpHostCPUDef(const OpHostCPUDef &hostcpu_def);
  ~OpHostCPUDef();
  OpHostCPUDef &operator=(const OpHostCPUDef &hostcpu_def);
  OpHostCPUDef &Engine(const char *value);
  OpHostCPUDef &FlagPartial(bool flag);
  OpHostCPUDef &ComputeCost(const char *value);
  OpHostCPUDef &FlagAsync(bool flag);
  OpHostCPUDef &OpKernelLib(const char *value);
  OpHostCPUDef &KernelSo(const char *value);
  OpHostCPUDef &FunctionName(const char *value);
  OpHostCPUDef &UserDefined(bool flag);

  OpHostCPUDef &ExtendCfgInfo(const char *key, const char *value);
  ...
};
```
**为什么这是红线**：`KernelSo("libfoo.so")` + `FunctionName("my_eigh")` 可以**把你的算子指向主机上一个任意 .so 里的函数**
→ 那是**教科书式的 CPU 回退**。

**自检**：提交文件里 grep `HostCPU` → **必须 0 命中**。
（官方模板 `official-template/op_host/linalg_eigh.cpp:66-68` 用的是 `this->AICore()`，**正确** ✅）

### 2.2 ⛔ `OpDef::AICPU()` —— 把计算交给芯片上的 ARM 核（AI CPU）

出处：`$A/x86_64-linux/include/register/op_def.h:520`
```cpp
  OpAICPUDef &AICPU(void);
```
`OpAICPUDef`（同文件 **277-308**）与 `OpHostCPUDef` 方法集**完全相同**（`Engine/FlagPartial/ComputeCost/FlagAsync/OpKernelLib/KernelSo/FunctionName/UserDefined/ExtendCfgInfo`）。

**为什么这是红线**：AI CPU 是 **ARM 核**，不是 AIV。
"Host 使用 shape/dtype/availableCoreNum 做切分…**不从CPU读取张量数据代算**" ——
把整个 Jacobi 放进 AI CPU kernel 就是**换了实现位置的 CPU 回退**。

**自检**：grep `AICPU` / `AiCpu` / `OpAICPUDef` → **必须 0 命中**。

### 2.3 ⛔ `OpDef::EnableFallBack()` —— **名字就叫 "FallBack"**

出处：`$A/x86_64-linux/include/register/op_def.h:524`
```cpp
  OpDef &EnableFallBack(void);
```
配套的私有接口：同文件 **594** `bool IsEnableFallBack(void);`
以及一批 `friend class AclnnFallBackGenerator;`（**224 / 373 / 413 / 458 / 487 / 527**）+
`$A/x86_64-linux/include/register/op_def_factory.h:28 friend class AclnnFallBackGenerator;`
→ 说明 `EnableFallBack` 的语义是**「本算子没有实现时，回退到同名 aclnn 接口」**。
**对 eigh 而言这等于「回退到平台的 eigh」= 直接调用题目本身 → 双重违规**（红线 A + 红线 B）。

**自检**：grep `EnableFallBack` / `FallBack` → **必须 0 命中**。

### 2.4 ⛔ `gert::TilingPlacement::TILING_ON_AICPU`

出处：`$A/x86_64-linux/include/register/op_impl_registry.h:46-50`
```cpp
namespace gert {
enum TilingPlacement {
  TILING_ON_HOST = 0,
  TILING_ON_AICPU = 1,
};
```
配套：同文件 **119-121**
```cpp
  OpImplRegisterV2 &TilingInputsDataDependency(std::initializer_list<int32_t> inputs);
  OpImplRegisterV2 &TilingInputsDataDependency(std::initializer_list<int32_t> inputs,
                    std::initializer_list<TilingPlacement> placements);
```
**解读**：`TILING_ON_HOST=0` 是默认（tiling 在 host 跑，**输入数据不可见**，安全 ✅）。
`TILING_ON_AICPU=1` + `TilingInputsDataDependency({0}, {TILING_ON_AICPU})` =
**注册「tiling 需要读第 0 个输入的实际数据」并在 AI CPU 上跑 tiling** ——
**这是把 A 的数据拉到 CPU 侧做数值计算的合法化通道，必须回避。**
（官方模板**没有**用这一对 API，✅。）

**自检**：grep `TILING_ON_AICPU` / `TilingInputsDataDependency` → **必须 0 命中**。

### 2.5 ⛔ `gert::OpImplRegisterV2::OpExecuteFunc` / `HostInputs`（aclnn 侧的 host 执行钩子）

出处：`$A/x86_64-linux/include/register/op_impl_registry.h:67-71, 116-118`
```cpp
  // aclnn接口的原型，入参含义：
  // OpExecuteContext：保存算子的Input，Output，Attr信息
  using OpExecFunc = UINT32 (*)(OpExecuteContext *);
  using OpExecPrepareFunc = UINT32 (*)(OpExecutePrepareContext *);
  using OpExecLaunchFunc = UINT32 (*)(OpExecuteLaunchContext *);
  ...
  OpImplRegisterV2 &OpExecuteFunc(OpExecFunc op_execute_func);
  OpImplRegisterV2 &Op2StageExecuteFuncs(OpExecPrepareFunc prepare_func, OpExecLaunchFunc launch_func);
  OpImplRegisterV2 &HostInputs(std::initializer_list<int32_t> inputs);
```
**解读**：`HostInputs({0})` 声明"第 0 个输入需要被拷到 host"，`OpExecuteFunc` 提供 host 侧执行体。
**这就是 host CPU 代算的正规通道**（比 `HostCPU()` 更"新"）。
⚠️ **注意区分**：`Op2StageExecuteFuncs` 的 `OpExecLaunchFunc` 是**「在 host 上 launch NPU kernel」**，
本身是**合法的**（官方 skill 说的 "在传入 stream 上启动实际NPU核函数" 就是这个）。
**判据**：只要 `OpExecFunc` 里**不读张量数据**、只做 launch，就不违规。
→ **建议 W1/W2/W3 原型阶段一律不用这一族**（用官方模板的 `SetTiling` 路径足够）。

### 2.6 ⛔ Python / CPU 数学库 —— **本机已确认可用的"现成作弊工具"**

实测（本机真实执行）：
```bash
/home/wzh/go/cannjudge/pyvenv/bin/python -c "import numpy, scipy; print(numpy.__version__, scipy.__version__)"
# → numpy 2.5.3 / scipy 1.18.1
```
存在的禁用函数（实测可 import）：

| 库 | 函数 | 一句话 |
|---|---|---|
| `numpy.linalg` | **`eigh`** | 与题面同名 → 直接违规 |
| `numpy.linalg` | `eigvalsh` | 只出特征值 → 也违规（且它只算一半） |
| `numpy.linalg` | `eig` / `eigvals` | 一般特征分解 |
| `numpy.linalg` | `svd` / `svdvals` | 可由 SVD 造 eigh |
| `numpy.linalg` | `qr` / `cholesky` / `slogdet` | 见 §4 灰名单 |
| `scipy.linalg` | **`eigh`** / `eigh_tridiagonal` | 直接违规（`scipy/linalg/_decomp.py`） |
| `scipy.linalg` | `eig` / `eigvals` / `eig_banded` / `eigh_tridiagonal` | 违规 |
| `scipy.linalg` | `svd` / `svdvals`（`_decomp_svd.py`） | 违规 |
| `scipy.linalg` | `schur` / `rsf2csf`（`_decomp_schur.py`） | 违规 |
| `scipy.linalg` | `qr`（`_decomp_qr.py`）/ `cholesky` / `lu` / `ldl` | 灰名单（§4） |

（`scipy.linalg.eigh` 的实现文件实测为
`/home/wzh/go/cannjudge/pyvenv/lib/python3.13/site-packages/scipy/linalg/_decomp.py` ——
**用它是把 LAPACK 的 `syevd` 拿来跑，与"自研数值步骤"的承诺直接冲突**。）

**⚠️ 关键区分 —— 什么算"用"，什么不算：**
| 场景 | 判定 |
|---|---|
| **W4 的 CPU 仿真 harness**（`work/cpu_sim/**`）里用 numpy 做 **golden 对拍** | ✅ **允许**（那是验证，不是实现；且 W4 不产出提交面） |
| **`ref/jacobi_ref.py`** 用 numpy/scipy 做**参考真值**并**自研 Jacobi** | ✅ 允许（它自研了 Jacobi，只是拿 numpy 做线性代数基础设施） |
| ⚠️ `ref/jacobi_ref.py` 假如直接调 `numpy.linalg.eigh` 出真值当"参考" | 灰区 —— **本轮已核实该文件是自研 Jacobi**（`ref/jacobi_ref.py` 13597 B，`ref/README.md` 说明），**未逐行读全文，标记 ⚠️** |
| **提交的 4 个文件**（`op_host/linalg_eigh.cpp`、`op_kernel/linalg_eigh.cpp`、两个 `.h`）出现任何 Python | ❌ **不可能也不允许**（平台只收 C++） |
| 任何 **代码生成**：提交前用 Python 算出 `Q`/`λ` 再硬编码进 `.cpp` | ❌ **违规**（等价 CPU 代算，且用例随机必失败） |

**→ 真正的风险点不在"提交文件里有 Python"，而在两处**：
1. **host 侧 `TilingFunc` 里读张量数据**（`const gert::Tensor *tensor_A = context->GetRequiredInputTensor(0);`
   官方模板 **第 16-20 行**就有这行！—— **它只读 `GetDataType()` / `GetShapeSize()` / `GetSize()`，不读数据** ✅。
   **W3 扩展时禁止对 `tensor_A` 调任何取值接口**（如 `GetData()` / `GetShape()` 之外的数据访问）。
2. **kernel 侧**：kernel 里没有 Python，但有 §2.1-2.5 的引擎级开关。

### 2.7 ⛔ CPU 仿真 / 模拟器 —— **边界：可以当验证，不可以当实现**

| 机制 | 本机位置 | 判定 |
|---|---|---|
| `tikicpulib`（ASCENDC_CPU_DEBUG） | `$A/tools/cpudebug/`（`tools/tikicpulib` → 符号链接） | ✅ **允许作为验证**（W4 的 harness）；<br>❌ 提交面无此宏，**天然不可能**混入 |
| `cannsim` / `$A/x86_64-linux/simulator/` | 功能仿真器 | ✅ 允许作验证 |
| `ASCENDC_CPU_DEBUG=1` 宏 | 编译期开关 | ✅ 验证用；官方 kernel 里 `#if ASCENDC_CPU_DEBUG` 只包断言/检查（如 `kernel_operator_vec_transpose_intf_impl.h:67-71`），**是官方的正常用法** |

⚠️ **注意**：`LinalgEigh` 提交面里**不要**出现 `AscendC::` 之外的 CPU 计算头（`<cmath>`/`<vector>`/`<algorithm>` 是**可以**的，
它们是标量运算的基础设施，题面禁的是"完整特征分解实现"和"CPU 回退"，**不是禁止 `sqrtf`**）。
**边界判据**：**你在 host 或 kernel 里自己一步步写 Jacobi 旋转 → 合法；调用任何第三方的 eigh/syev/svd → 违规。**

---

## 3. 黑名单 C —— 「只输出部分特征对」

### 3.1 语义红线
题面要求：`eigenvalues [*, n]` **全部 n 个**（非降序）+ `eigenvectors [*, n, n]` **全部 n 列**。
**不许**：只算前 k 个、只填一部分、把未收敛的列留 0、按 `batch` 只处理一部分。

### 3.2 本机可枚举的「部分输出」相关开关

| API | 出处 | 风险 |
|---|---|---|
| `OpAICPUDef::FlagPartial(bool)` | `$A/x86_64-linux/include/register/op_def.h:285` | ⛔ 名称即"部分"，**禁** |
| `OpHostCPUDef::FlagPartial(bool)` | 同文件 **318** | ⛔ 禁 |
| `OpParamDef::OutputShapeDependOnCompute()` | 同文件 **218** | ⚠️ 让输出 shape 由计算决定 → 可能产出 `[*, k]` 而非 `[*, n]` → **禁**（eigh 的 InferShape 是**纯 shape 推导**：`[*,n,n] → [*,n] / [*,n,n]`） |
| `gert::OpImplRegisterV2::OutputShapeDependOnCompute(outputs)` | `$A/x86_64-linux/include/register/op_impl_registry.h:122` | ⚠️ 同上 |
| `gert::OpImplRegisterV2::NullableOutputs(outputs)` | 同文件 **129** | ⚠️ 声明输出可为空 → **禁** |
| `OpAICoreDef::LaunchWithZeroEleOutputTensors(bool)` | `$A/x86_64-linux/include/register/op_def.h:447` | ⚠️ 空输出也能启动 → **禁**（掩盖"没写输出"的 bug） |
| `OpParamDef::InitValue(...)`（4 个重载） | 同文件 **215-217** | ⚠️ 给输出填初值 → 若 kernel 没写满，**判分器可能读到初值而非报错** → **禁**（掩盖 bug） |

**自检**：grep `FlagPartial` / `NullableOutputs` / `OutputShapeDependOnCompute` / `InitValue` / `LaunchWithZeroEleOutputTensors`
→ **必须 0 命中**。

### 3.3 ⚠️ 真正最大的"部分输出"风险不是 API，而是**逻辑**

| 风险点 | 具体表现 | 自检 |
|---|---|---|
| **batch 尾部** | `batchPerCore = ceil(batch/aivCores)`，最后一核的 `[k*bpc, min(batch,(k+1)*bpc))` 算错 → 尾部矩阵没算 | 打印每个核实际处理的 batch 区间，总和必须 == `batch` |
| **`n` 边界** | `ubMode` 切换点（`n=128` vs `129`）漏判 → 该批没输出 | §9 的 n 扫描点必须跨 128/129 |
| **收敛提前退出** | `maxSweeps` 内没收敛就跳出且**不标记**，输出近似值 | 报告里必须给出每个用例的 `sweeps` 与最终 `off_diag` |
| **MGS 跳过** | 架构契约 §6 明确：跳过 MGS 的变体**必须在报告中标注为不达标** | 见 §4 |
| **UPLO 方向搞反** | `'L'` 当 `'U'` 处理 → 读垃圾三角 → 结果全错但"看起来有输出" | `ref/cases/*garbage*.npz` 用例（`n003_b01_L_random_garbage.npz`）必须 PASS |

---

## 4. 灰名单（**允许，但有条件**）—— 免得 W1/W2 过度自我审查

| 项 | 判定 | 依据 |
|---|---|---|
| **自己写 Jacobi 旋转 / MGS / 排序** | ✅ **必须**（这正是题目） | `TASK-BRIEF.md:36`「全部数值步骤自研，可借用最基础原语（matmul 等）」 |
| `AscendC::Matmul`（CUBE 做 `V·Q` GEMM） | ✅ 允许（**最基础原语**） | 同上；`docs/架构契约-官方原型.md` §1.2 已裁定 MIX AIC 1:2 是后续性能阶段 |
| `AscendC::Sort32` / `MrgSort` / `TopK`（**基础原语**） | ✅ 允许 | 它们是**排序原语**，不是"特征分解实现"。⚠️ 但 **`TopK` 只出 k 个 → 不能用来做 eigh 的全排序**（会变成"部分输出"） |
| `AscendC::Transpose` / `ConfusionTranspose` / `TransDataTo5HD` / `Gather` | ✅ 允许 | 数据搬运原语 |
| `Sqrt` / `Rsqrt` / `Abs` / `ReduceSum` / `Muls` / `Adds` / `Duplicate` | ✅ 允许 | 向量原语 |
| `DataCopy` / `DataCopyPad` / `SetAtomicAdd` | ✅ 允许 | 搬运原语（`SetAtomicAdd` 本设计**不需要**，见 `api_reference.md` §2.21） |
| host 侧 `platform.GetCoreNumAiv()` / `GetCoreMemSize(UB)` / `GetCoreMemBw(HBM)` | ✅ 允许 | 只读平台**配置**，不读张量数据 |
| host 侧 `tensor_A->GetDataType()` / `GetShapeSize()` / `GetSize()` | ✅ 允许 | 官方模板 `official-template/op_host/linalg_eigh.cpp:17-20` **就是这么用的** |
| host 侧对 `tensor_A` 做**任何数值读**（`GetData()`、转 `float*` 后遍历） | ❌ **禁止** | = "从 CPU 读取张量数据代算" |
| host 侧 `attrs->GetStr(0)` 读 `UPLO` | ✅ 允许 | 属性（标量字符串），不是张量数据 |
| MGS 重正交（自研） | ✅ **必需** | `docs/架构契约-官方原型.md` §6（n≥100 不 MGS 必 FAIL） |
| **CholQR2 重正交**（`G=QᵀQ` → Cholesky → `Q←Q L^{-T}`，2 遍） | ✅ **合规**（但见下方警告） | `ref/jacobi_ref.py:76-105` 的 docstring 原文自证：「只含 GEMM/Cholesky/三角逆，**不含任何特征分解**，合规」 |
| ~~跳过 MGS 换速度~~ | ⚠️ **必须在报告中标注"不达标"** | 同 §6 末句 |

⚠️ **关于 CholQR2 的两点提醒（给 W1/W2）**
1. **合规性没问题** —— 它只用 `QᵀQ`（GEMM）、Cholesky、三角逆，**没有**任何特征分解。
   （§1.2 把 `aclnnPotrf` 列进黑名单表是**为了保守**；这里请以"是否含特征分解"为判据，
   Cholesky 属于"最基础原语"。）
2. **但它和 MGS 不是同一个算法**，数值表现差 7~8 个数量级（实测见 `README.md` 发现 3）。
   若 W1 按契约实现 MGS、而 `ref` 用 CholQR2，**两侧 `orth` 指标不可直接对比**。
   且 CholQR2 需要 **CUBE GEMM + 三角解**，与「原型纯 AIV」的分核裁定冲突 ——
   **W1 建议照契约用 MGS（纯 VEC，无 CUBE）**。

---

## 5. ★ 提交前自检清单（W1/W2/W3 直接照做）

对提交的 4 个文件（`op_kernel/linalg_eigh.cpp`、`op_kernel/linalg_eigh_tiling.h`、
`op_kernel/tiling_key_linalg_eigh.h`、`op_host/linalg_eigh.cpp`）跑：

```bash
D=/path/to/submit           # 你的 4 文件目录
echo "=== 红线 A: aclnn 分解接口（应为空） ==="
grep -nE "aclnn|/aclnn" $D/*.cpp $D/*.h | grep -v "npu_op_library(cust_opapi ACLNN" || echo "OK(空)"
echo "=== 红线 B: CPU 回退（应为空） ==="
grep -nE "HostCPU|OpHostCPUDef|AICPU\(|OpAICPUDef|EnableFallBack|FallBack|TILING_ON_AICPU|TilingInputsDataDependency|HostInputs|OpExecuteFunc" $D/*.cpp $D/*.h || echo "OK(空)"
echo "=== 红线 C: 部分输出（应为空） ==="
grep -nE "FlagPartial|NullableOutputs|OutputShapeDependOnCompute|LaunchWithZeroEleOutputTensors|InitValue\(" $D/*.cpp $D/*.h || echo "OK(空)"
echo "=== 只读平台配置（合法） vs 读张量数据（违规） ==="
grep -nE "GetRequiredInputTensor|GetOptionalInputTensor|GetInputTensor|GetData\(|->GetData" $D/op_host/*.cpp || echo "OK(无)"
echo "=== 确认只有一个引擎注册：AICore() ==="
grep -nE "this->(AICore|AICPU|HostCPU|MC2)\(\)" $D/op_host/*.cpp
echo "=== 确认 MGS 在位（架构契约 §6） ==="
grep -niE "mgs|gram|reorth|orth" $D/op_kernel/*.cpp || echo "!!! 警告: 未找到 MGS 相关代码"
echo "=== 确认 UPLO 有 nullptr 兜底（W3 必须补） ==="
grep -nE "attr_UPLO|GetStr\(0\)" $D/op_host/*.cpp
```

**预期输出**：
- 红线 A：只有 CMake 那一处 `ACLNN`（若你把 CMake 也放进 grep 范围）；**4 个源码文件里 0 命中**
- 红线 B：**0 命中**
- 红线 C：**0 命中**
- 引擎注册：**只有一行 `this->AICore()`**
- MGS：**有命中**
- `GetStr(0)`：有命中 + **必须紧跟 `nullptr` 判空**

---

## 6. 未解问题

| # | 问题 | 现状 | 下一步 |
|---|---|---|---|
| C-U1 | 真机/完整 CANN 上 `aclnn` 分解类接口的**实际名字清单** | ⚠️ §1.3 声明未实测；本机裁剪版无此类接口 | 真机 `nm -D` 扫 `libopapi.so`，或查官方 aclnn 文档 |
| C-U2 | `EnableFallBack()` 的**确切语义**（是否真的回退到同名 aclnn） | ⚠️ 由 `AclnnFallBackGenerator` 命名 + `IsEnableFallBack()` 推断，**未见文档** | 官方 op_def 文档 |
| C-U3 | `Op2StageExecuteFuncs` 里 `OpExecLaunchFunc` 是否被平台允许 | ⚠️ 判断为"合法但原型不需要" | 官方样例中的用法 |
| C-U4 | 平台评测是否**静态扫描**源码（还是只看运行行为） | ⚠️ **未知**。若是运行行为判定，则"用了但没用上"可能不判违规；**但不应赌** | 官方 skill/平台说明 |
| C-U5 | `UPLO` 属性未传时 `attrs->GetStr(0)` 是否返回 `nullptr`（→ 需兜底） | ⚠️ 未验证 | W3 在平台提交后观察 |

**✅ 已关闭：C-U6（`ref/jacobi_ref.py` 是否偷用 `scipy.linalg.eigh`）**

🅲 实测 `grep -nE "linalg|eigh|scipy|eig\(" ref/jacobi_ref.py`：
```
1:  """jacobi_ref.py -- 纯 numpy 的实对称矩阵 eigh 参考实现（two-sided Jacobi）。
18: 仅依赖 numpy；scipy 只出现在 golden 对照函数 eigenvalue_error_vs_golden 中，
26:     from scipy.linalg import eigh as _scipy_eigh  # 仅 golden 对照用
109: def jacobi_eigh(A, uplo: str = "L", tol: float = 1e-6, max_sweeps: int = 100, ...
294:     wg = _scipy_eigh(flat_a[i], check_finite=False, eigvals_only=True)  # 升序
```
**判定：✅ 合规。** `scipy.linalg.eigh` 只出现在 `eigenvalue_error_vs_golden()`（`:276-294`）这个
**独立对照函数**里；主路径是自研 `jacobi_eigh()`（`:109`）。`np.linalg` 的使用只有
`cholesky`(:98) / `inv`(:104) / `norm`(:261,270,271) —— 都是"基础原语"，符合
`TASK-BRIEF.md:36`「全部数值步骤自研，可借用最基础原语」。
⚠️ **但 `src/tests/test_eigh.py:6 from scipy.linalg import eigh as golden` 同理** ——
它是**测试脚手架**（该文件头 `:2` 自称"CPU，非提交件"），**不在提交面**，✅ 合规。

---

## 交接说明

**给 W1 / W2（kernel 侧）**
- **§2.1-2.5 的 5 个引擎开关**是你可能无意中用到的 —— 但它们都在 `op_host/`，所以**kernel 侧天然安全**；
  **kernel 侧唯一红线是"不要 include 任何第三方分解实现"**（本机不存在，所以只需要"别自己引"）。
- **§3.3 的 5 条逻辑风险**才是你真正的失分点（batch 尾部 / n 边界 / 提前退出 / MGS / UPLO 方向）。
- **§4 灰名单**明确告诉你：`Matmul`、`Sort32`、`Gather`、`Transpose(ConfusionTranspose)` **都是允许的**，放心用。
- **§5 自检清单**：跑一遍再交。

**给 W3（host 侧）**
- ⚠️ **`official-template/op_host/linalg_eigh.cpp` 第 16 行就有 `GetRequiredInputTensor(0)`** ——
  它是**允许的**（只读 dtype/shape/size）。**但你扩展 `InferShape` / `TilingFunc` 时，
  绝不要对 `tensor_A` 调任何取数据的接口**（`GetData()` 等）→ 那是红线 B。
- ⚠️ **`UPLO` 的 `nullptr` 兜底必须补**（§B4.2 / C-U5）。
- **`this->AICore()` 保持不动**，不要加 `AICPU()` / `HostCPU()` / `EnableFallBack()`。

**给验证角色（W6 的 `work/verify/**` 或后续）**
- ✅ **C-U6 已由本任务关闭**（`ref/jacobi_ref.py` 合规；`scipy.linalg.eigh` 仅在独立的 golden 对照函数里）。
  证据见 §6 末段。**无需再复查。**
- ⚠️ 剩余需真机/平台确认的：**C-U1**（真机 aclnn 分解接口清单）、**C-U4**（是否静态扫描）、**C-U5**（`UPLO` 兜底）。
