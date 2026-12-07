# W571x — A2(arch 2201) 上「分块 + cube」官方 Kernel 模板核实报告

> **任务性质**：纯检索 + 文档，未实现/修改/编译任何 kernel 源码，未上板。
> **核实对象**：`"A2（arch 2201）上，官方没有一个能编译的『分块 + cube』kernel 模板。"`
> **证据基准**：`cann/ops-solver` @ gitcode, `master` 分支，2026-11-03 拉取（shallow clone，541 文件）。
> **标注约定**：【官方源码】= 仓库源码可直接引用（附路径:行号）；【官方文档】= 仓内 md；【第三方】= 非华为官方；【推断】= 由源码逻辑推出但未直接执行验证；【未证实】= 查不到或无法确证。

---

## §0 结论摘要（直接回答"能不能证伪那句话"）

1. **那句话被证伪了**——但必须拆成两层，否则会误导工程决策。
2. **【官方源码】A2 上确实存在可编译的「分块 + cube」kernel 模板**：`src/spotrf/spotrf_kernel.cpp` 是 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)`（:523）+ `MatmulCustom_01<float>` cube GEMM（:248）+ `__DAV_C220_VEC__`/`__DAV_C220_CUBE__` 双核分支（:511-515）+ 分块对角步进（:395-437），且该目录**没有 `arch35/`**，因此对 A2 必然参与编译。
3. 同级的 `src/cpotrf/`（复数 Cholesky）、`src/sgetrf/real_lu_blocked_kernel.cpp`（分块 LU，`KERNEL_TYPE_AIC_ONLY` cube GEMM，:1123/:1128/:1567）同样是 **A2 可编的分块 + cube**。
4. **那句话里"对的部分"**：我们真正要抄的 **QR / Householder-WY 反射器族**（`sgeqrf`、`sorgqr`、`sormqr`、`xlarft`、`sgels`）确实**仅有 arch35**，A2 上一个 `.cpp` 都没有 → 这部分"编不了"成立。
5. 结论应改写为：**"A2 有分块+cube 的 *Cholesky/LU* 模板（可抄），但没有分块+cube 的 *QR/WY* 模板（不可抄）。"**
6. **附带发现（会改变当前认知基线）**：父代理所说的"本地只读镜像 = ops-solver 完整克隆"**不成立**——该镜像是 2026/04 上线版快照，只有 7 个算子且无 `cholesky/spotrf/sgeqrf` 任何痕迹，见 §1.0。本报告全部结论改以 gitcode `master` 为准。

---

## §1 `spotrf` 之谜：矛盾是怎么产生的

### 1.0 先纠正证据基线：本地镜像不是完整克隆

【官方源码 / 本地实测】`D:\cann2026\CANNJudge-总库\01-核心资产\官方参考-cheevj\`：

| 项 | 实测值 |
|---|---|
| 文件总数 | 183 |
| `src/` 算子目录 | 仅 7 个：`cgetrf` `cgetri` `cgetri_batched` `cheevj` `cmatinv_batched` `sgetrf` `sgetri` |
| `src/cholesky/` | **不存在** |
| `src/spotrf/` | **不存在** |
| `docs/zh/spotrf.md` | **不存在**（`docs/zh/` 只有 7 个 md） |
| `README.md` | "Latest News: [2026/04] ops-solver项目上线"；配套 CANN 9.0.0 |

→ 该镜像是**2026/04 上线时点的 7 算子快照**，不是完整克隆。因此"`src/cholesky/` 只有 `arch35/`"这条证据**不可能来自该镜像**（该镜像连 `cholesky` 目录都没有），它来自别处（疑似网页浏览）。

【官方源码 / gitcode master】当前 `master` 有 **28 个算子目录**：
`ccgels cgeqrf cgetrf cgetri cgetri_batched cgetrs cheevj cholesky cmatinv_batched cpotrf cpotrf_batched cpotri cpotrs cpotrs_batched cungqr cunmqr sgels sgeqrf sgetrf sgetri sgetri_batched sgetrs smatinv_batched sorgqr sormqr spotrf utils xlarft`

> **对父代理的建议**：后续凡涉及 ops-solver 的结论，不要再以该本地镜像为准；它是 7 算子旧快照。

### 1.1 矛盾的真正来源：`spotrf` 有**两套接口**，各有独立产品支持表

【官方文档】`docs/zh/spotrf.md`（master）开头就是一张"两套接口"对照表：

| 接口 | 产品 | 参数与内存约定 |
|:---|:---|:---|
| Ascend 950 接口 | Ascend 950PR | `aclsolverFillMode_t`、32 位维数、**8 个参数**、含 Device workspace；返回 `aclsolverStatus_t` |
| A2/A3 接口 | Atlas A2/A3 | `char uplo`、64 位 `m,n`、**7 个参数**、不含 workspace；**沿用 Host 矩阵输入**；返回 `aclError` |

文档并明确："950 接口保留 **C 链接**符号；A2/A3 接口保留已有 **C++ 链接**符号。"

于是该 md 里**有两张产品支持表**：

- 「Ascend 950 接口 / 产品支持情况」：`Atlas A2 … ×`、`Ascend 950PR √`、`Ascend 950DT √`，并写 `n <= 4096`、编译命令 `bash build.sh --soc=ascend950 --ops=cholesky --run`、实现位于 `src/cholesky/arch35/`。
- 「A2/A3 接口 / 产品支持情况」：`Atlas A2 … √`、`Atlas A3 … √`、`Ascend 950PR/950DT ×`，并写 `n ∈ [1, 8192]`、`lda >= n 且 lda <= 16384`、"使用内核调用符 `<<<>>>` 调用核函数"、示例 `test/spotrf/spotrf_test.cpp`。

**父代理看到的两条"矛盾"其实分别取自这两张不同的表，指向两个不同实现，二者同时为真。**

### 1.2 两套实现的物理位置（这就是"目录只有 arch35"的真相）

【官方源码】两套实现分居两个目录：

| | 950 接口 | A2/A3 接口 |
|---|---|---|
| 设备源码 | `src/cholesky/arch35/`（`cholesky_cube.cpp` `cholesky_vector.cpp` `cholesky_simt.cpp`） | `src/spotrf/`（**无 arch35 子目录**） |
| host/ABI | `src/cholesky/arch35/cholesky_host.cpp` + `src/cholesky/cholesky_unsupported.cpp` | `src/spotrf/spotrf_host.cpp` |
| kernel 头 | — | `src/spotrf/kernel/gemm.hpp` `src/spotrf/kernel/potrf.hpp` |
| 测试 | `test/cholesky/` | `test/spotrf/`（另有 `test/cpotrf/`） |

【官方源码】两个头文件声明确实并存且签名不同（C++ 重载 + 链接方式不同，故不冲突）：

```cpp
// include/cann_ops_solver.h:434  —— 950 接口（extern "C"，返回 aclsolverStatus_t，8 参数）
aclsolverStatus_t aclsolverSpotrf(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, float *A, int lda,
                                  float *Workspace, int Lwork, int *devInfo);

// include/cann_ops_solver.h:912  —— A2/A3 接口（C++ 链接，返回 aclError，7 参数）
aclError aclsolverSpotrf(aclsolverHandle_t handle, const char uplo, const int64_t m, const int64_t n, float* A,
                         const int64_t lda, int32_t* info);
```

【官方源码】`src/spotrf/spotrf_host.cpp:314` 定义的就是 7 参数 A2 版：

```cpp
aclError aclsolverSpotrf(aclsolverHandle_t handle, const char uplo, const int64_t m, const int64_t n, float *A,
                         const int64_t lda, int32_t *info)
```

且该文件**全文没有 `extern "C"`**（实测仅 `using namespace` 与匿名 `namespace`，见 :34-58），与文档"A2/A3 接口保留 C++ 链接符号"完全一致 → **两个同名函数靠重载共存，不产生符号冲突**。

【官方源码】`src/cholesky/cholesky_unsupported.cpp` 负责在**非 950** 构建里提供 950 接口的"架构不匹配"桩：

```cpp
aclsolverStatus_t Unsupported(aclsolverHandle_t handle)
{
    return handle ? ACLSOLVER_STATUS_ARCH_MISMATCH : ACLSOLVER_STATUS_HANDLE_IS_NULLPTR;
}
// ... aclsolverSpotrf / Spotri / Spotrs / SpotrfBatched ... 全部 return Unsupported(handle)
// 注释原文：Non-950 builds keep the public ABI without accessing device data or outputs.
```

### 1.3 构建系统如何决定编哪一套

【官方源码】`CMakeLists.txt`（仓根）：

```cmake
:23  # SOC_VERSION -> NPU_ARCH 映射（ascend910b->dav-2201, ascend950->dav-3510）
:25    set(NPU_ARCH "dav-2201")     # ascend910b*
:27    set(NPU_ARCH "dav-2201")     # ascend910_93*
:29    set(NPU_ARCH "dav-3510")     # ascend950*
:58  set(ARCH_SPECIFIC_DIRS arch35 arch20 CACHE INTERNAL "Architecture specific directories")
:82  list(FILTER ALL_SOLVER_SRC_FILES EXCLUDE REGEX "/cholesky/cholesky_unsupported.cpp$")   # 仅 ascend950 分支内
:142   include(.../cmake/third_party/catlass-fetch.cmake)                                   # 仅 ascend950 分支内
```

`SPOTRF` 相关的关键点：
- `src/cholesky/cholesky_unsupported.cpp` 的排除**只在 `if(SOC_VERSION_LOWER MATCHES "^ascend950")` 内**（:82 处于该守卫内）→ **A2 构建会编它**（提供 ARCH_MISMATCH 桩）。
- `src/spotrf/*.cpp` 无 arch 目录，命中 `src/CMakeLists.txt` 的通用 glob（:`:24-31`），→ **A2 构建会编它**。

【官方源码】`test/` 下的构建/运行脚本没有独立 device target，统一由 `build.sh` 的 `--soc` 决定：

```bash
build.sh:43   SUPPORT_COMPUTE_UNIT_SHORT=("ascend910_93" "ascend910b" "ascend950" "ascend310p")
build.sh:139  SOC_VERSION="ascend910b"        # 未指定时默认
build.sh:93   # 目标芯片；未指定时默认 ascend910b，与实际机型不符会编出错误目标包
build.sh:97   # --ops 仅筛选测试项目；库和 run 包仍包含当前 SOC 的全部算子源码。
```

`test/spotrf/CMakeLists.txt` 只做 `add_executable(spotrf_test spotrf_test.cpp)` + 链 `${OPS_SOLVER}` 与 `libascendcl.so`，**不写死任何 device target**；`test/CMakeLists.txt` 亦仅 `add_subdirectory(${TEST_NAME})`。

### 1.4 结论：A2 上**能不能真的调到它**

**能，且是真的在设备上用 cube 算。**

| 问题 | 答案 | 依据 |
|---|---|---|
| A2 上 `spotrf` 存在吗 | **存在**，是 `src/spotrf/`（非 arch35） | 【官方源码】目录实测 + `src/CMakeLists.txt:24-31` |
| A2 能编进库吗 | **能**，A2 构建包含它 | 【官方源码】`CMakeLists.txt:82` 守卫 + 通用 glob |
| A2 能调到吗 | **能**，走 7 参数 `aclError aclsolverSpotrf(...)` | 【官方源码】`include/cann_ops_solver.h:912`、`src/spotrf/spotrf_host.cpp:314` |
| 它是那条"`n∈[1,8192]`、`<<<>>>`"吗 | **是** | 【官方源码】`spotrf_host.cpp:322` 校验 `n <= 8192 && lda <= 16384`；`spotrf_kernel.cpp:531` `spotrf_kernel<<<numBlocks, nullptr, stream>>>(...)` |
| 它在 A2 上做什么 | **分块 Cholesky + cube GEMM 尾块更新** | 见 §1.5 |
| 官方文档支持吗 | **支持**：`test/spotrf/README.md`「支持的产品」= Atlas A3 + **Atlas A2** | 【官方文档】 |

> 因此"`docs/zh/spotrf.md` 写 A2 √"没有错，"`src/cholesky/` 只有 arch35"也没有错——**它们描述的是同一个算子的两个不同接口**。

### 1.5 A2 版 `spotrf` 到底是不是"分块 + cube"（逐条落实）

【官方源码】`src/spotrf/spotrf_kernel.cpp`：

| 特征 | 证据 |
|---|---|
| **MIX kernel** | `:523 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);` |
| **A2 双核分支** | `:511-515` `#ifdef __DAV_C220_VEC__` → `CustomLltVector(...)`；`#elif __DAV_C220_CUBE__` → `CustomLltCube(...)` |
| **cube GEMM** | `:21 using namespace matmul;`；`:248 MatmulCustom_01<float> opmm;`；`:333-336 opmm.Process(offsetA, offsetB, offsetC, panel_size, p * 128, panel_size)` |
| **分块** | `:367-374 CustomLltStepCount(blockN, strideN)` 返回 `strideN/blockN`；`:423-432` 按 `blockN` 步进逐块 `choleskySolver.Process(offset, offset, blockN, N - offset, 1)` |
| **分块宽度** | host `:341-342 int blockN = 32; int blockM = 32;`；GEMM 分块 `:343 int blocksize = 128;` |
| **三角更新调度** | `:448 int curblockM = (i & -i) * blockN;`（二进制倍增式块宽，随 i 翻倍） |
| **cube 累加** | `:484/:488 SetAtomicAdd<float>();`，`:474 SetAtomicNone();` |
| **跨核同步（A2 合法模式）** | vector→cube：`:427 CrossCoreSetFlag<0x2, PIPE_MTE3>(cube_wait_vec)`；cube→vector：`:453 CrossCoreSetFlag<0x2, PIPE_FIX>(vec_wait_cube)`；全 AIV 屏障：`:417 CrossCoreSetFlag<0x0, PIPE_MTE3>(vec_wait_vec) + CrossCoreWaitFlag(vec_wait_vec)` |
| **flag id 定义** | `:24-27 vec_wait_cube 0x1 / vec_wait_vec 0x2 / cube_wait_vec 0x3 / cube_wait_cube 0x4` |
| **host 预生成 GEMM 工作描述符** | `spotrf_host.cpp:159 GenerateGemmWork(n, blockNum, ...)` → 上传 `offset1/2/3/Idx` 四张表；cube 侧 `:278-306 GemmWorkGenerate/WorkStep` 按表取 tile |
| **动态 AIC 数** | `spotrf_host.cpp:337 GetAiCoreNumOrZero()` |

【官方源码】`src/spotrf/kernel/potrf.hpp`：`class LLCustom`（:24），`TILE_LENGTH = 8192`（:33），用 `DataCopyParams` 以 `uint16_t` 承载行/块计数（:120-123、:170-173）——与文档"kernel 以 uint16_t 字节计数承载行间隙"一致。

> **判定：`src/spotrf/` 是货真价实的「分块 + cube」A2 设备实现。**

---

## §2 全仓架构分支表

### 2.1 构建系统的三条判据

【官方源码】A2 会被编到的源码 = **非 `arch35/` 且非 `arch20/` 的 `.cpp`**。因为：

1. `CMakeLists.txt:58` `ARCH_SPECIFIC_DIRS = arch35 arch20`；
2. `src/CMakeLists.txt:24-31` 通用 glob 把路径含 `/{arch35|arch20}/` 的 `.cpp` 标记 `is_arch_specific=TRUE` 并**丢弃**；
3. `src/CMakeLists.txt:40` 只把 `SOC_ARCH_DIRS` 里的 arch 目录再 glob 回来；而 `CMakeLists.txt:39-52 get_soc_arch_dirs()` 中：

```cmake
if(soc_lower MATCHES "^ascend950")     list(APPEND dirs "arch35")
elseif(soc_lower MATCHES "^ascend310p") list(APPEND dirs "arch20")
endif()
# 其他 SOC 可以根据需要添加      ← ascend910b/910_93 落空，SOC_ARCH_DIRS 为空
```

→ **ascend910b（A2/2201）的 `SOC_ARCH_DIRS` 是空列表**，任何 arch 目录源码都不参与编译。**这就是"A2 编不了 arch35"的机制性根因。**

4. 复杂 QR 族另有一条"降级为 ABI 桩"的路径（`src/utils/cmake/complex_qr.cmake`）：

```cmake
:9   if("arch35" IN_LIST SOC_ARCH_DIRS)      # 950：编 arch35 共享源码
:24  else()                                   # A2：不编 arch35，改编 *_unsupported.cpp（CXX 语言）
:27-31  set(COMPLEX_QR_UNSUPPORTED_SOURCES  cgeqrf/cungqr/cunmqr/ccgels 的 _unsupported.cpp)
:33     set_source_files_properties(... PROPERTIES LANGUAGE CXX)
```

（`*_unsupported.cpp` 先被 `src/CMakeLists.txt:48` 从通用集合剔除，再由本文件按 SOC 精确放回，避免重复符号。）

### 2.2 逐算子 A2 编译清单（模拟上述 glob 规则，实测）

图例：**A2=cube?** 指该算子在 A2 编译单元内是否出现 cube/matmul 设备代码。

| 算子 | A2 编译的 `.cpp`（实测） | 仅 arch35（A2 不编） | A2 有设备实现？ | A2 是否含 cube「分块」 |
|---|---|---|---|---|
| **spotrf** | `spotrf_host.cpp` `spotrf_kernel.cpp` | —（无 arch 目录） | ✅ | ✅ **MIX_AIC_1_2 + cube GEMM + 分块** |
| **cpotrf** | `cpotrf_host.cpp` `cpotrf_kernel.cpp` | `cholesky_factor/kernels/native/panel/schur.cpp` `cpotrf.cpp` | ✅ | ✅ **复数版，`__DAV_C220` 分支** |
| **sgetrf** | `real_lu_blocked_kernel.cpp` `sgetrf_host.cpp` `sgetrf_kernel.cpp` | — | ✅ | ✅ **AIC_ONLY cube GEMM + AIV 分块 LU** |
| **sgetri** | `real_lu_blocked_inverse_kernel.cpp` `sgetri_host.cpp` `sgetri_kernel.cpp` | — | ✅ | 间接（调上面的 LU） |
| **cgetrf** | `cgetrf_distributed_kernel.cpp` `cgetrf_host.cpp` `cgetrf_kernel.cpp` | — | ✅ | 复数 LU（`utils/kernel/c32|c64`） |
| **cgetri** | `cgetri_blocked_kernel.cpp` `cgetri_host.cpp` `cgetri_kernel.cpp` | — | ✅ | 间接 |
| **cgetrs / sgetrs** | `*_host.cpp` `*_kernel.cpp` | — | ✅ | trsm（`__DAV_C220` 分支） |
| **cheevj** | 全部 7 个 `.cpp`（host/kernel/panel/sturm/vector/backtransform/finalize） | — | ✅ | ✅ **MIX_AIC_1_2 + cube her2k，详见 §3** |
| **cmatinv_batched / smatinv_batched** | `*_host.cpp` `*_kernel.cpp` | — | ✅ | 间接 |
| **cgetri_batched / sgetri_batched** | 仅 `*_host.cpp` | — | ⚠️ 仅 host | ❌ |
| **cgeqrf** | `cgeqrf_host.cpp` `cgeqrf_kernel.cpp` + `cgeqrf_unsupported.cpp`(CXX) | `cgeqrf_host.cpp` `cgeqrf_kernel.cpp` `cgeqrf_panel_kernel.cpp` `complex_qr_factor_uncached_kernel.cpp` | ⚠️ 见 §6 | ⚠️ 待核 |
| **cungqr / cunmqr / ccgels** | 仅 `*_unsupported.cpp`(CXX 桩) | 全部设备源 | ❌ 桩 | ❌ |
| **sgels** | 无 | `sgels_host.cpp` `sgels_kernel.cpp` | ❌ | ❌ |
| **sgeqrf** | **无** | `sgeqrf_host.cpp` `sgeqrf_kernel.cpp` | ❌ | ❌ |
| **sorgqr** | **无** | `sorgqr_host.cpp` `sorgqr_kernel.cpp` | ❌ | ❌ |
| **sormqr** | **无** | `sormqr_host.cpp` `sormqr_kernel.cpp` | ❌ | ❌ |
| **xlarft** | **无** | `xlarft_host.cpp` `xlarft_kernel.cpp` | ❌ | ❌ |
| **cholesky**（950 批量族） | 仅 `cholesky_unsupported.cpp`(桩) | `cholesky_cube.cpp` `cholesky_host.cpp` `cholesky_simt.cpp` `cholesky_vector.cpp` | ❌ 桩→ARCH_MISMATCH | ❌ |
| **cpotrf_batched / cpotri / cpotrs / cpotrs_batched** | 无 | 各自 `arch35/*.cpp` | ❌ | ❌ |

### 2.3 架构宏分布（全仓计数，`src/` + `include/`）

【官方源码】用 `Select-String` 统计：

| 宏 | 出现次数 | 含义 |
|---|---|---|
| `__DAV_C220_VEC__` | 111 | **A2 向量核**（2201） |
| `__DAV_C220_CUBE__` | 41 | **A2 cube 核**（2201） |
| `__DAV_C310_*`（合计） | 106 | 950（3510） |
| `3510` | 157 | 950 |
| `KERNEL_TYPE_AIV_ONLY` | 75 | 纯向量核 |
| `KERNEL_TYPE_MIX_AIC_1_2` | 12 | **AIC:AIV = 1:2 混合核** |
| `KERNEL_TYPE_AIC_ONLY` | 11 | 纯 cube 核 |
| `arch35`（路径/字面量） | 39 | 950 目录 |
| `__DAV_C220__`（无后缀） / `DAV_2201` / `dav-2201` | 0 / 0 / 0 | 注意：仓内**不用**这几种写法 |
| `ASCEND_ARCH` / `arch20` | 0 / 0 | 未使用 |

**含 `__DAV_C220` 分支的 46 个文件**（= A2 有真实双核分支的代码）：
- `src/spotrf/spotrf_kernel.cpp`、`src/cpotrf/cpotrf_kernel.cpp`、`src/cgetrs/*`、`src/sgetrs/*`
- `src/cgeqrf/cgeqrf_kernel.cpp`、`src/cgeqrf/kernel/pad.hpp`
- `src/cheevj/` 下 24 个文件（kernel/panel/sturm/vector/backtransform/finalize + `kernel/*.hpp|*.inc`）
- `src/utils/kernel/c32/*`（`lu_custom` `trsm*` `trsm_upper_custom`）、`src/utils/kernel/c64/*`（`cast` `getri_custom` `lu_custom` `pad` `trsm*`）

> **要点**：A2 的架构分派**不靠 `arch35/` 目录**，而靠 **`__DAV_C220_VEC__` / `__DAV_C220_CUBE__` 编译宏 + `KERNEL_TASK_TYPE_*` 任务类型**。`arch35/` 目录只是 950 的"整文件级"隔离手段。**当初只查了目录结构，就必然漏掉 spotrf/cpotrf/sgetrf/cheevj 这一整类 A2 cube 实现**——这是原判断出错的方法论根因。

---

## §3 `cheevj` A2 设备实现解剖（我们唯一的 A2 设备端特征分解参考）

### 3.1 总体形态：MIX kernel + cube her2k + 向量面板 + BLAS-2 反变换

【官方源码】`src/cheevj/cheevj_kernel.cpp:133-160`：

```cpp
__global__ __aicore__ void cheevj_kernel(GM_ADDR sync, GM_ADDR a, GM_ADDR w, GM_ADDR info, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);      // :136  ← 混合核
    ...
#ifdef __DAV_C220_CUBE__
    if (isDiagonal || n <= Cheevj::CHEEVJ_DEVICE_MAX_N) return;   // :146  小 n 直接返回
    RunLargeCubeJacobi(workspace, n, jobz, maxSweeps);            // :151  cube 承担
    return;
#else
    ...
    Cheevj::CheevjDeviceKernel op;
    op.Process(a, w, info, workspace, n, lda, jobz, uplo, isDiagonal, maxSweeps);   // :158  向量承担
#endif
}
```

→ **与 `spotrf` 完全同构的 A2 双核写法**：`__DAV_C220_CUBE__` 走 cube，`#else` 走 AIC/VEC 通用路径。
`CHEEVJ_DEVICE_MAX_N = 32`（`src/cheevj/kernel/jacobi.hpp:38`）——即 cube Jacobi 路径要求 `n > 32`。

其余 kernel 的任务类型（【官方源码】）：

| kernel | 文件:行 | 任务类型 |
|---|---|---|
| `cheevj_kernel` | `cheevj_kernel.cpp:136` | **MIX_AIC_1_2** |
| `cheevj_fixed_prepare_kernel` | `cheevj_kernel.cpp:193` | AIV_ONLY |
| （第 4 号 kernel） | `cheevj_kernel.cpp:256` | **AIC_ONLY** |
| `cheevj_panel_kernel` | `cheevj_panel_kernel.cpp:40` | AIV_ONLY |
| `cheevj_sturm_kernel` | `cheevj_sturm_kernel.cpp:28` | AIV_ONLY |
| `cheevj_vector_kernel` | `cheevj_vector_kernel.cpp:29` | AIV_ONLY |
| `cheevj_fixed_backtransform_kernel` | `cheevj_backtransform_kernel.cpp:37` | **AIV_ONLY** |
| `cheevj_finalize_kernel` | `cheevj_finalize_kernel.cpp:36` | AIV_ONLY |

### 3.2 cube 用在哪些环节

【官方源码】

- **三对角化尾块更新 = her2k，走 cube**：`src/cheevj/kernel/cheevj_her2k.hpp:21 #include "../../utils/kernel/c64/gemm.hpp"`；`:60 CMatmulCustom<float> mm;`；注释（:38）"Keeping this staging explicit lets the implementation measure the **four-real-GEMM** body independently"——复数 her2k 展开为 **4 个实 GEMM**。
- **面板 GEMM = cube**：`src/cheevj/kernel/cheevj_panel_update.hpp:61 CMatmulCustom<float> opmm;`；`:56 CheevjRunComplexGemmCube(...)`。
- **反变换 = 纯向量（BLAS-2），不用 cube**：`cheevj_backtransform_kernel.cpp` 中 `Matmul|mm\.|gemm|Gemm` 命中数 = **0**；任务类型 `AIV_ONLY`（:37）。→ **反变换是 BLAS-2 风格（逐个反射器作用于向量块），不是 GEMM。**
- 三对角求解 = `cheevj_sturm_kernel`（Sturm 计数）+ `cheevj_vector_kernel`（特征向量）+ `cheevj_fixed_*`，均 AIV_ONLY。

### 3.3 同步模式（A2 合法）

【官方源码】全部用 **模式 `0x2`（AIC ↔ 全部 AIV）** 与 **模式 `0x0`（AIV 全体屏障）**，与 `ref/research/ascendc_multicore.md:25`（"A2 上只有模式 2"）一致：

| 方向 | 语句 | 位置 |
|---|---|---|
| 向量 → cube（数据就绪） | `CrossCoreSetFlag<0x2, PIPE_MTE3>(packReadyFlag)` | `cheevj_panel_update.hpp:406` |
| cube → 向量（GEMM 完成） | `CrossCoreSetFlag<0x2, PIPE_FIX>(gemmDoneFlag)` | `cheevj_panel_update.hpp:420` |
| 向量等 cube | `CrossCoreWaitFlag(gemmDoneFlag)` | `cheevj_panel_update.hpp:413` / `:427` |
| cube 等向量 | `CrossCoreWaitFlag(packReadyFlag)` | `cheevj_stage_block_panel_impl_part2.inc:26` |
| 全 AIV 屏障 | `CrossCoreSetFlag<0x0, PIPE_MTE3>(0x2)` + `CrossCoreWaitFlag(0x2)` | `cheevj_workspace.hpp:75-76` |
| 两级乒乓 | `CHEEVJ_STAGE_PANEL_GEMM_DONE_FLAG = 0xB` / `..._PONG = 0xD` | `cheevj_stage_block_jacobi16.hpp:56,58` |

> 注意 `PIPE_MTE3` 用于"数据就绪"、`PIPE_FIX` 用于"GEMM 完成"——**方向与流水线绑定是刻意选择**，是我们应当照抄的细节。

### 3.4 关键量一览（父代理点名要的都在这里）

【官方源码】`src/cheevj/cheevj_host.cpp:60-79`：

| 名称 | 值 | 位置 |
|---|---|---|
| `BASE_BLOCK_ELENUM` | 16 | `cheevj_host.cpp:60` |
| `COL_ALIGNED_ELENUM` | 128 | `:61` |
| **`CHEEVJ_BLOCK_SIZE`** | **32** | `:62` |
| **`CHEEVJ_TILE_M`** | **512** | `:63` |
| `CHEEVJ_WORKSPACE_PLANES_N` | 6 | `:64` |
| `CHEEVJ_WORKSPACE_PLANES_V` | 10 | `:65` |
| **`CHEEVJ_MAX_SWEEPS`** | **32** | `:66` |
| `CHEEVJ_FIXED_N512/N1024/N2048` | 512 / 1024 / 2048 | `:67-69` |
| **`CHEEVJ_FIXED_PANEL_WIDTH`** | **32** | `:70` |
| `CHEEVJ_FIXED_PANEL_SIZE` | 16 | `:71` |
| `CHEEVJ_FIXED_PANEL_PARTICIPANTS` | **33** | `:72` |
| **`ORTHOGONALITY_PROBE_COUNT`** | **16** | `:79` |
| `HOST_OMP_PARALLEL_MIN_N` | 256 | `:75` |
| `HOST_OMP_THREAD_NUM` | 16 | `:77` |
| 主机雅可比 `relativeTolerance` / `maxSweeps` | 1e-12 / 80 | `:706-707` |
| 主机最大迭代 | 96 | `:826` |

`src/cheevj/cheevj_kernel.cpp:171-180`（设备侧形状档）：

| 名称 | 值 |
|---|---|
| `kN512PanelSize` / `kDefaultPanelSize` / `kN2048PanelSize` | **4 / 8 / 16** |
| `kPrepareBlocks` | 32 |
| **`kCubeBlocks`** | **16** |
| `kEpilogueBlocks` | 48 |
| `kTridiagBlocks` | **33** |

反变换/收尾块数：`kBacktransformBlocks = 32`（`cheevj_backtransform_kernel.cpp:29`）、`kFinalizeBlocks = 32`（`cheevj_finalize_kernel.cpp:29`）。

**`wideScaleThreshold`**：`src/cheevj/cheevj_host.cpp:1868` `constexpr float wideScaleThreshold = 1.0e6f;`；`:1869-1870` 用 `MaximumInputMagnitude(...)` 取输入幅值，`wideInputScale = inputMagnitude > wideScaleThreshold`，随后交给 `TryWideScaleInput(...)`（:1884）决定是否走"宽动态范围"专用路径。

**`tileq`**：**仓内无此标识符**（全 `src/cheevj` 搜索无命中）。最接近的"tile/面板宽度"量是 `CHEEVJ_TILE_M = 512`、`CHEEVJ_BLOCK_SIZE = 32`、`CHEEVJ_FIXED_PANEL_WIDTH = 32`。→ 见 §6。

### 3.5 `RunPaddedFixed` 的触发条件（**对 n=256 影响最大**）

【官方源码】`src/cheevj/cheevj_host.cpp:1856-1901` 的分派顺序：

```
1. TryStructuredInput                                   (:1862)
2. TrySmallHostInput(..., wideInputScale, ...)           (:1871)
3. BuildGenericWorkspaceConfig                          (:1878)
4. TryWideScaleInput(..., wideInputScale, ...)          (:1884)
5. if (n >= 130 && !IsFixedShape(n) && paddedN != 0)
       return RunPaddedFixed(a, lda, n, paddedN, ...)    (:1891-1894)
6. return RunPackedOrGeneric(...)                        (:1901)
```

其中 `IsFixedShape(n)` = `n == 512 || 1024 || 2048`（`cheevj_kernel.cpp:182`）；`NextFixedShape(n)`（`cheevj_host.cpp:165-179`）返回 512/1024/2048 中**不小于 n 的最小档**，`n >= 2048` 返回 0。

→ **`RunPaddedFixed` 触发条件 = `130 <= n < 2048` 且 `n ∉ {512,1024,2048}`。**

**对我们 n=256 的直接后果（【官方源码】推出，【推断】未上板）**：
- `n = 256` 满足 `130 ≤ 256 < 2048` 且非固定形状 → `paddedN = 512` → 走 **`RunPaddedFixed`，即"补齐到 512 + 跑 512 档固定形状流水线"**。
- 也就是说，**官方 `cheevj` 处理 n=256 时是按 n=512 的规模算的**（面板 `kN512PanelSize = 4`），存在约 4× 的冗余计算。

**更关键的旁证**（`cheevj_host.cpp:1896-1901` 原注释）：

> "注意：当前分发顺序下 `RunPackedOrGeneric` 内部的 `RunGenericDevice`（通用形状设备内核，`cheevj_kernel.cpp` 整条链路）**对任何输入均不可达**——n<=129 或 n>2048 已被 `TryPackedSpecialCases` 以主机求解处理，512/1024/2048 被 `TryFixedShape` 处理，[130,2048] 非固定形状在上方 `RunPaddedFixed` 返回。该链路保留作为后续启用 generic 内核的既有实现…（issue #138）"

→ **A2 上真正在跑的官方特征分解，是"固定 512/1024/2048 形状 kernel 集 + 主机兜底"，而 `cheevj_kernel.cpp` 那条通用设备链路当前是死代码。** 这对我们判断"官方是否给了可复用的通用 n=256 设备实现"极为重要：**没有**。

---

## §4 次优替代清单

### 4.1 `ops-solver` 内 A2 可用的 MIX / cube 设备代码（全部为官方）

【官方源码】按"我们能否照抄结构"排序：

| 候选 | A2 可用 | 形态 | 对我们的价值 |
|---|---|---|---|
| **`src/cheevj/`** | ✅ | MIX_AIC_1_2 + cube her2k（4 实 GEMM）+ 向量面板 + BLAS-2 反变换 + 两级乒乓 | ⭐⭐⭐⭐⭐ **最贴近我们路线**（分块 Householder 三对角化），是唯一 A2 的"分块 Householder + cube"参考 |
| **`src/spotrf/`** | ✅ | MIX_AIC_1_2 + cube GEMM 尾块更新 + `blockN=32` 面板 + host 预生成 GEMM offset 表 | ⭐⭐⭐⭐ **A2 分块+cube 的最干净最小骨架**（534 行内核 + 197 行面板），适合照抄脚手架 |
| **`src/cpotrf/`** | ✅ | 同构，复数版 + `kernel/merge.hpp` | ⭐⭐⭐ 复数/实数的对照 |
| **`src/sgetrf/real_lu_blocked_kernel.cpp`** | ✅ | **AIC_ONLY** cube GEMM（`MatmulImpl`）与 AIV_ONLY 分块 LU 分核编排；用 `matmul_tiling::MatmulApiTiling` 在线取 tiling（:1450-1462） | ⭐⭐⭐⭐ **"AIC 与 AIV 分开两个 kernel、host 交替 launch"的编排范式**，比 MIX 更适合复杂依赖 |
| `src/cheevj/kernel/cheevj_her2k.hpp` | ✅ | 复数 her2k = 4 实 GEMM 的展开模板 | ⭐⭐⭐⭐ 若我们要做秩-2 更新可直接借公式 |
| `src/sgeqrf/kernel/{householder,larfb_plan,geqrf_mix,mix_common}.hpp` | ❌（头文件可读） | 分块 Householder + WY + MIX | ⭐⭐⭐ 只能**读设计**，A2 编不了 |
| `src/cholesky/arch35/cholesky_cube.cpp`（CATLASS） | ❌ | `Catlass::Gemm::MmadPingpong<Ascend950,...>` | ⭐⭐ 950 专用 |

### 4.2 CATLASS 在 910B 上到底"能不能用"

【官方源码】三条事实：

1. **A2 构建路径从不引入 CATLASS**：`CMakeLists.txt:142 include(.../catlass-fetch.cmake)` 位于 `if(SOC_VERSION_LOWER MATCHES "^ascend950")` 分支内；且 `cmake/third_party/catlass-fetch.cmake:37` **硬编码** `target_compile_definitions(ops_solver_catlass_headers INTERFACE CATLASS_ARCH=3510)`（3510 = 950）。
2. **但存在一个"可选、任意 SOC"的入口**：`CMakeLists.txt` 的 `CATLASS_HOME` 段（QR 系列用）会做
   `string(REPLACE "dav-" "" CATLASS_ARCH "${NPU_ARCH}")` → A2 时得 `CATLASS_ARCH=2201`，
   并注释："CATLASS 的头文件靠**编译宏** `CATLASS_ARCH` 选 arch 实现…缺这个宏时 `tile_copy.hpp` 里的 `CopyGmToL1` 等模板一个都不会被定义"。
   → 说明 **CATLASS 头文件内部有按 `CATLASS_ARCH` 分档的 arch 分支，存在 2201 这一档**。
3. 用 CATLASS 的算子只有 arch35 里那批（`cholesky_cube.cpp`、`cpotrf/arch35/cholesky_schur.cpp` 用 `Catlass::Arch::Ascend950`、`MmadPingpong`、`GemmIdentityBlockSwizzle`），全部 A2 不编。

**结论（对父代理"已知结论"的修正）**：
> "CATLASS 在 910B 上不可用" 的准确含义是 — **不是"CATLASS 编不了 2201"**，而是 **(a) ops-solver 的官方 A2 构建根本不 fetch/不 link CATLASS；(b) 唯一用到 CATLASS 的算子都是 arch35 专属，A2 不编**。
> 至于"CATLASS 自身在 2201 上是否有完整可用的 kernel 模板"→ **【未证实】**：`CATLASS_ARCH=2201` 只是构建系统允许这样传宏，仓库内没有任何 A2 实际使用案例；950 侧用的是 `Catlass::Arch::Ascend950` 这类**显式 arch 类型**，无法从 ops-solver 仓内证明 2201 档等价可用。需单独核 catlass 仓（见 §6）。

### 4.3 第三方公开实现

【第三方 / 本地实测】`D:\cann2026\ref\cann-ops-competitions\04_tasks\01_community-task-2026\tasklist\`（社区任务提交仓，含大量赛队实现）中，与"分块分解 + cube"相关的任务目录**全部带 950/A2A3 后缀**：

- Cholesky 族：`09-Cholesky`、`Cholesky-950`、`09-aclsolverCholesky-950`、`09-73-aclsolverSpotrf-batch-950`、`09-aclsolverCpotrf-Cholesky`、`09-单精度复数Cholesky分解、求解和批量接口(950)`、`9月社区任务-单精度实数Cholesky分解、求解和批量接口(950)`
- QR 族：`10-3-aclsolverSgeqrf-leastsq-950`、`10-4-aclsolverCgeqrf-leastsq-950`、`10-aclsolverCgeqrfCungqrCunmqrCCgels-950`
- LU 族：`10-1-aclsolverSgetrf-batch-950`、`10-2-aclsolverCgetrf-batch-950`

**搜索范围内没有发现任何"面向 A2/910b 的分块 Cholesky/QR/LU + cube"第三方实现**；这些提交均是 950 目标。→ 第 4 项"gitcode/GitHub 第三方 A2 分块+cube 实现"：**查不到**。

---

## §5 对我们方案的工程含义（能不能抄、抄哪一段）

### 5.1 结论：能抄，而且抄的对象变了

原判断"结构可抄、代码不可抄"**只对 QR 族成立**。修正后的资源判断：

| 我们要的东西 | 官方 A2 有没有 | 抄什么 |
|---|---|---|
| A2 合法的 **MIX_AIC_1_2 + cube** 内核骨架 | ✅ `spotrf` / `cheevj` | 直接照抄：`#ifdef __DAV_C220_VEC__ / #elif __DAV_C220_CUBE__` 双路径 + `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)` |
| A2 合法的 **AIC↔AIV 同步** | ✅ 两者都有 | `CrossCoreSetFlag<0x2, PIPE_MTE3>`（向量→cube，数据就绪）/ `CrossCoreSetFlag<0x2, PIPE_FIX>`（cube→向量，GEMM 完成）/ `CrossCoreSetFlag<0x0, PIPE_MTE3>`（全 AIV 屏障） |
| **分块 Householder 三对角化** 的 A2 范式 | ✅ **`cheevj`** | 面板宽度 32 的 stage-block 流水、her2k 用 cube、面板用向量、两级乒乓 flag（0xB/0xD） |
| 秩-2 更新（her2k→syr2k）在 A2 上怎么用 cube | ✅ `cheevj/kernel/cheevj_her2k.hpp` | 复数 her2k = **4 个实 GEMM**；实数 syr2k 只需 2 个 GEMM，结构可裁剪 |
| **WY 块反射器（`xlarft`/`larfb`）的 cube 实现** | ❌ 只有 950 | **必须自己写**——这是真正的空白点 |
| 分块 QR / 正交化回代（`sgeqrf`/`sorgqr`/`sormqr`） | ❌ 只有 950 | 只能读 `sgeqrf/kernel/{householder,larfb_plan,geqrf_mix}.hpp` 的设计，代码不可编 |

### 5.2 建议的照抄策略（具体到文件与行段）

1. **脚手架直接照抄 `src/spotrf/spotrf_kernel.cpp:496-534`** ——`custom_llt()` 的 `alignsize=128/strideN` 对齐、`#ifdef __DAV_C220_VEC__` 双分派、`spotrf_kernel<<<numBlocks, nullptr, stream>>>` 启动、`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)`。这是 A2 上**最短的可工作 MIX+cube 模板**。
2. **同步骨架照抄 `src/spotrf/spotrf_kernel.cpp:417-434 + 449-459`**：
   - 面板算完：`CrossCoreSetFlag<0x0, PIPE_MTE3>(vec_wait_vec); CrossCoreWaitFlag(vec_wait_vec);`（全 AIV 对齐）
   - 然后放 cube：`CrossCoreSetFlag<0x2, PIPE_MTE3>(cube_wait_vec)`，再 `CrossCoreWaitFlag(vec_wait_cube)`；cube 侧 `CrossCoreWaitFlag(cube_wait_vec)` → 算 → `CrossCoreSetFlag<0x2, PIPE_FIX>(vec_wait_cube)`。
   - **注意 `PIPE_MTE3`/`PIPE_FIX` 的分工，别写反。**
3. **GEMM 任务派发照抄 `spotrf_host.cpp:159-191 GenerateGemmWork` + `spotrf_kernel.cpp:278-306 GemmWorkGenerate/WorkStep`**：host 预生成 `(aOffset,bOffset,cOffset,Idx)` 四张表，cube 侧按 `(startIdx+i) % blockNum == blockIdx` 认领——**这是 A2 上做"多 cube 核负载均衡"最省事的现成方案**，比自己算 tiling 简单得多。
4. **分块三对角化的阶段调度照抄 `src/cheevj/kernel/cheevj_stage_block_*` 系列 + `cheevj_stage_block_jacobi16.hpp:56-58` 的乒乓 flag**；面板宽度从 `CHEEVJ_BLOCK_SIZE = 32` / `CHEEVJ_FIXED_PANEL_WIDTH = 32` 起步（与我们原计划的 b=32 一致 ✅）。
5. **不要抄** `src/cholesky/arch35/*`（CATLASS/Ascend950 硬编码）与 `src/sgeqrf/arch35/*`（A2 不编）。

### 5.3 一个必须重新评估的点：n=256 不要走 cheevj 的路

【官方源码】§3.5 已证：`cheevj` 对 `n=256` 会 **pad 到 512 跑固定流水线**（约 4× 冗余），因为"通用形状设备内核当前不可达（issue #138）"。

→ **这反过来支持我们自研 n=256 专核的决策**：官方在 A2 上对 n=256 既没有专用设备 kernel，也没有可用的通用设备 kernel；`cheevj` 只是"n=256 当成 n=512 算"的兜底。我们的 n=256 专核（20 AIC / 40 AIV、b=32）有明确的性能空档可打。

---

## §6 未证实清单（诚实边界）

| # | 事项 | 状态 | 说明 |
|---|---|---|---|
| 1 | `tileq` 这个标识符 | **查不到** | 全 `src/cheevj` 无命中。最接近：`CHEEVJ_TILE_M=512`、`CHEEVJ_BLOCK_SIZE=32`、`CHEEVJ_FIXED_PANEL_WIDTH=32`。可能是父代理记忆中的别名或来自其他文档 |
| 2 | `spotrf`/`cheevj` 是否**真的**在 A2 板子上跑通 | **未证实（本地无法编译/无法上板）** | 本报告全部是**源码 + 构建规则**层面的静态证明（"可编译、会参与编译、接口可达"），不含任何实测运行证据 |
| 3 | `cgeqrf` 在 A2 上是**真实现**还是**桩** | **未证实** | `src/cgeqrf/` 同时存在非 arch 的 `cgeqrf_host.cpp:101 aclError aclsolverCgeqrf(...)`（真实实现）与 `cgeqrf_unsupported.cpp:25 extern "C" aclsolverStatus_t aclsolverCgeqrf(...)`（桩）。二者靠 C/C++ 链接 + 返回类型区分（同 `spotrf` 套路），但我**未逐行确认 A2 上哪条会被链接命中**，也未确认 `arch35/cgeqrf_host.cpp` 与 `cgeqrf/cgeqrf_host.cpp` 同名文件在 950 构建下是否冲突 |
| 4 | CATLASS 在 `CATLASS_ARCH=2201` 下是否**功能完整** | **未证实** | 仅证明构建系统*允许*传这个宏；仓内无任何 A2 使用案例。需单独核 `cann/catlass` 仓的 2201 分支覆盖度 |
| 5 | 第三方 A2 分块+cube 实现 | **查不到** | 仅在本地 `cann-ops-competitions` 快照内检索；未穷尽 gitcode/GitHub 全网。GitHub 上无 `Ascend/asc-devkit` |
| 6 | `cheevj` 对 n=256 的实际耗时/精度 | **未证实** | pad 到 512 的 4× 冗余是源码推出，未实测 |
| 7 | 本地镜像 `官方参考-cheevj` 与 master 的差异面 | **未穷尽** | 只确认它缺 `cholesky/spotrf/sgeqrf/...` 等 21 个算子目录；未 diff 同名的 7 个算子是否也有版本差异 |

---

## 附录：证据来源与检索方法

| 项 | 内容 |
|---|---|
| 主证据 | `cann/ops-solver` @ gitcode `master`，2026-11-03，`git clone --depth 1` 至 `$env:TEMP\ops_solver_clone`（541 文件，只读用于 grep，未提交、未修改任何仓内文件） |
| 网页补充 | `https://raw.gitcode.com/cann/ops-solver/raw/master/<path>`（`docs/zh/spotrf.md` 等，HTTP 200） |
| 失败的工具 | gitcode tree API `.../git/trees/master?recursive=1` 持续返回 **429 Too Many Requests**（5 次退避重试均失败）→ 改用 shallow clone，效果更好 |
| 本地镜像 | `D:\cann2026\CANNJudge-总库\01-核心资产\官方参考-cheevj\`（183 文件，**7 算子旧快照**，非完整克隆，见 §1.0） |
| 未做的事 | 未编译、未上板、未修改 kernel 源码；未使用 Adobe Acrobat/pypdf（本任务无 PDF 依赖） |

**复现关键命令**

```powershell
# 全仓 A2 编译集（模拟 src/CMakeLists.txt 的 arch 过滤）
Get-ChildItem "$d\src\<op>" -Recurse -File -Filter *.cpp |
  Where-Object { $_.FullName -notmatch '\\arch(35|20)\\' }

# A2 双核分支定位
Get-ChildItem "$d\src","$d\include" -Recurse -File -Include *.cpp,*.hpp,*.h,*.inc |
  Select-String -Pattern '__DAV_C220' -List
```
