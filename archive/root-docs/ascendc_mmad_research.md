# Ascend C（CANN 910/910B）底层矩阵乘 `Mmad` 流程：API 与同步规则核查报告

> 调研时间：2026-11-01
> 目标：让团队能**手写一个最小可编译的 f32 64×64×64 CUDA-like kernel**（Ascend C SIMD/ISASI 层）。

---

## 0. 先读这一段：来源可信度声明（必读）

你给的两个 hiascend.com 链接：

- `.../CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/cube_compute_ISASI/overview/matrix_computation_flow.md`
- `.../CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute/Mmad.md`

**这两个 URL 返回 HTTP 200 但 body 为空**（前端 SPA 渲染，服务端不返回 markdown 正文；`/zh/` 变体、`r.jina.ai` 代理同样拿不到正文）。所以**本报告无法逐字引用 CANN 社区版 910 文档**。

本报告的实际来源是华为官方的**同源文档自动构建镜像**：

> `https://asc.gitcode.com/` —— 站点页脚自述："本站内容由 [asc-devkit](https://gitcode.com/cann/asc-devkit/) 仓 master 分支自动编译生成，属于持续开发版本，可能存在缺陷，仅供预览与参考。如需稳定及商用资料，请查阅官方昇腾社区。"
> 版本 **master**，提交 `abd95a80c23b`，构建于 2026/11/01 13:44。

**这意味着三点，请在落地时自行复核：**

1. 该镜像文档的接口名、结构体字段、约束说明与 CANN 8.x / 910B 的官方文档**高度一致**（同一套 `Mmad`/`LoadData`/`Fixpipe`/`MmadParams`/`LoadData2DParams`），但它是 950 时代在持续演进的版本，个别新增（如 `LoadData2dTransposeParamsV2`、`__mix__(1,2)`、`FixpipeParamsArch3510`）在 910B 上**不存在**。
2. 每页都有"产品支持情况"清单，逐项列出 *Atlas A2 系列产品*（= **910B**）与 *Atlas 训练系列产品*（= **910 第一代**）。本报告只引用**这两列显式写明**的结论，凡是两列都没写的，标 `[未证实]`。
3. 报告内所有数字/签名/枚举值均标注来源 URL；凡是**推导**出来的（例如把文档里的 half 示例换成 f32 的循环次数）一律标 `[推断]`；凡是我没找到证据一律标 `[未证实]`，**没有编造任何函数签名**。

**产品对应关系**（见 [basic_architecture](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.html)）：

| 文档里的叫法 | 实际芯片 | AI Core 工作模式 | NPU 架构版本 |
|---|---|---|---|
| Atlas 训练系列产品 | Ascend 910（第一代） | **耦合模式** | 2002 系 |
| Atlas A2 系列产品 | **Ascend 910B** | **分离模式**（AIC:AIV = 1:2） | **2201** |
| Atlas A3 系列产品 | Ascend 910C 等 | 分离模式 | 2201 |
| Ascend 950PR&950DT | 950 | 分离模式 | 3510 |

> 原文："Ascend C编程中，不同产品的工作模式如下：Atlas推理系列产品：耦合模式；**Atlas训练系列产品：耦合模式**；**Atlas A2系列产品：分离模式**；Atlas A3系列产品：分离模式；Ascend 950PR&950DT系列产品：分离模式；Atlas 200I/500 A2推理产品：耦合模式。"

**这是一条贯穿全篇的红线：910 和 910B 在同步能力上是两台不同的机器。** 910 是耦合模式（一个 Scalar 调度 Cube+Vector），910B 是分离模式（Cube Core 和 Vector Core 各有独立 Scalar，靠 GM 通信）。

---

## ① 数据流与确切签名

### 1.1 标准四步数据流（doc 原文）

来源：[Cube矩阵计算编程](https://asc.gitcode.com/guide/programming_guide/programming_model/ai_core_simd_programming/cpp_tensor_programming/cube_matrix_computation.html)

> "Cube矩阵计算的基本步骤为：数据搬入 → 数据加载 → 计算 → 数据搬出。当我们描述一个常见的Cube矩阵计算时，需要执行以下四个步骤：
> 1. 通过DMA将数据从GM搬入到 `Local Memory(L1 Buffer)`
> 2. 通过数据加载将L1 Buffer搬入到 `L0A Buffer & L0B Buffer`
> 3. 进行矩阵计算，计算结果存储在 `L0C Buffer` 中
> 4. 通过DMA将数据从 `L0C Buffer` 搬出到GM"

对应的 API 链（910B / NPU 架构 2201）：

| 步 | 流水 | 数据通路 | API（910B 可用） | 头文件 |
|---|---|---|---|---|
| 1 | `PIPE_MTE2` | GM → L1 (`A1`/`B1`) | `DataCopy(dst, src, const Nd2NzParams&)`（带 ND→NZ 随路转换） | `basic_api/kernel_operator_data_copy_intf.h` |
| 2 | `PIPE_MTE1` | L1 → L0A (`A2`) / L0B (`B2`) | `LoadData(dst, src, const LoadData2DParams&)` | `basic_api/kernel_operator_mm_intf.h` |
| 3 | `PIPE_M` | L0C (`CO1`) = L0A × L0B | `Mmad(dst, fm, filter, mmadParams)` | `basic_api/kernel_operator_mm_intf.h` |
| 4 | `PIPE_FIX` | L0C → GM | **`Fixpipe(dst, src, const FixpipeParamsV220&)`** | `basic_api/kernel_operator_fixpipe_intf.h`、`basic_api/kernel_operator_data_copy_intf.h` |

**回答"L0C→GM 到底是 DataCopy 还是 Fixpipe"**：

> 来源：[Fixpipe（L0C到GM数据搬运）](https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_store/Fixpipe_L0CToGM.html)
> 原文："**矩阵计算的结果存放在L0C Buffer，Fixpipe接口用于将结果搬运至Global Memory（GM）中**，并且在搬运过程中支持随路格式转换等操作。"

**结论：`Fixpipe` 是 L0C→GM 的正规通路（唯一能做 NZ→ND 随路转换的）。** `DataCopy(GlobalTensor, LocalTensor, const DataCopyCO12DstParams&)` 是另一条低阶通路（L0C→GM 的裸 DataCopy），但文档明确把 `Fixpipe` 定位为"为了方便用户使用，减少学习理解成本，针对用户经常使用的场景组合，提供了矩阵搬出的组合接口Fixpipe，接口内包含了设置寄存器与数据搬运能力"。**新代码用 `Fixpipe`。**

### 1.2 `Mmad`

来源：[Mmad](https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute/Mmad.html)

头文件：`"basic_api/kernel_operator_mm_intf.h"`

```cpp
// 不传入bias
template <typename T, typename U, typename S>
__aicore__ inline void Mmad(const LocalTensor<T>& dst, const LocalTensor<U>& fm,
                            const LocalTensor<S>& filter, const MmadParams& mmadParams);

// 传入bias
template <typename T, typename U, typename S>
__aicore__ inline void Mmad(const LocalTensor<T>& dst, const LocalTensor<U>& fm,
                            const LocalTensor<S>& filter, const LocalTensor<S>& bias,
                            const MmadParams& mmadParams);
```

> 注：镜像页 HTML 里模板参数被去掉了尖括号显示成 `const LocalTensor&`；上表的 `<T,U,S>` 是该 API 的标准形态，**参数个数/顺序/名称是逐字确认的**，`<T,U,S>` 这一处标 `[推断，仅模板参数名]`。

数学式：`C = A × B + C`

**表3 参数说明**（原文逐字）：

| 参数 | 输入/输出 | 含义（原文摘录） |
|---|---|---|
| `dst` | 输出 | 结果矩阵C，`LocalTensor`，物理位置 **L0C Buffer（`TPosition: CO1`）**。**起始地址需要按照 1024 字节对齐**。 |
| `fm` | 输入 | 左矩阵A，物理位置 **L0A Buffer（`TPosition: A2`）**。**起始地址需要按照 512 字节对齐**。 |
| `filter` | 输入 | 右矩阵B，物理位置 **L0B Buffer（`TPosition: B2`）**。**起始地址需要按照 512 字节对齐**。 |
| `bias` | 输入 | Bias矩阵，物理位置 **BT Buffer（`TPosition: C2`）**。**起始地址需要按照 64 字节对齐**。 |
| `mmadParams` | 输入 | `MmadParams`，定义在 `${INSTALL_DIR}/asc/include/basic_api/kernel_struct_mm.h` |

**表2 A/B/C 矩阵语义（Atlas A2 / A3 —— 也就是 910B）**（原文逐字）：

| 逻辑 | 物理位置 | 维度 | 数据格式 |
|---|---|---|---|
| A | L0A Buffer | `M x K` | **Zz** |
| B | L0B Buffer | `K x N` | **Zn** |
| C | L0C Buffer | `M x N`（可用 1×N 的 Bias 初始化） | **Nz** |

> 对照（950）：A 用 `Nz`、B 用 `Zn`、C 用 `Nz`。**910B 的 A 是 Zz，950 的 A 是 Nz —— 不要照抄 950 的样例。**

**表4 `MmadParams` 字段**（原文逐字，A2 相关部分）：

| 字段 | 含义 |
|---|---|
| `m` | 左矩阵 Height，`m∈[0, 4095]`，默认 0 |
| `n` | 右矩阵 Width，`n∈[0, 4095]`，默认 0 |
| `k` | 左矩阵 Width、右矩阵 Height，`k∈[0, 4095]`，默认 0 |
| `cmatrixInitVal` | 是否开启 C 矩阵默认初始化清零。**默认 `true`**。`true`：C 初始化为 0；`false`：不做默认操作，由 `cmatrixSource` 决定初始值 |
| `cmatrixSource` | C 初始值是否来源于 BT Buffer。**默认 `false`**。`false`：不初始化 L0C；`true`：用 BT Buffer(`C2`) 的数据初始化 L0C。**Atlas A2 支持 true/false**（Atlas 训练系列只支持 false）。注意：**带 Bias 输入的接口配置该参数无效**，会根据 bias 位置判断 |
| `isBias` | **已废弃**，新代码不要用。需要累加初始矩阵请用带 Bias 的接口 |
| `disableGemv` | M=1 时是否关闭 GEMV 模式。`false`：开启 GEMV；`true`：关闭 |
| `unitFlag` | 控制 L0C 内存占用。`0`：不启用；前 n-1 条指令设 `2`（维持占用），最后一条设 `3`（解除占用）。启用后 Mmad 计算量建议与 Fixpipe 搬出量一致，否则可能执行异常（可用 `SetFixPipeConfig()` 重置 L0C 状态） |
| `kDirectionAlign` | **float 专用**。`true`：K 方向对齐到 `ceil(K/16)*16`；`false`：对齐到 `ceil(K/8)*8`。**A 矩阵非转置时无需开启；A 矩阵转置时需要开启** |
| `fmOffset` / `enSsparse` / `enWinogradA` / `enWinogradB` | 稀疏/Winograd/offset 等特性开关（本次 64×64×64 用不到，语义在镜像页被截断，`[未证实]` 完整含义） |

来源补充：[K方向对齐约束](https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute_key_features/k_direction_alignment_constraint.html)

> "当设置 `mmadParams.kDirectionAlign = true` 时，L0A Buffer/L0B Buffer 中的矩阵会将 K 方向对齐到 `ceil(K/16)*16`……当设置 `mmadParams.kDirectionAlign = false` 时……对齐到 `ceil(K/8)*8`……1. A矩阵非转置的场景，无需开启 kDirectionAlign。2. A矩阵转置的场景，需要开启 kDirectionAlign。"

**对 64×64×64 f32：K=64，8 和 16 都能整除，`kDirectionAlign` 设 false 即可。**

### 1.3 `LoadData`（2D 矩阵搬运）

来源：[LoadData（2D矩阵搬运）](https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_load/LoadData_2D.html)

头文件：`"basic_api/kernel_operator_mm_intf.h"`

```cpp
template <typename T>
__aicore__ inline void LoadData(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                                const LoadData2DParams& loadDataParams);
template <typename T>
__aicore__ inline void LoadData(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                const LoadData2DParams& loadDataParams);
```

支持通路（原文）："支持GM->L0A Buffer、GM->L0B Buffer、L1 Buffer->L0A Buffer、L1 Buffer->L0B Buffer。**特别针对Ascend 950PR&950DT系列产品：仅支持L1 Buffer->L0A Buffer、L1 Buffer->L0B Buffer。**"

分形粒度（原文逐字）：

> "- 对于b8数据类型，每个数据分形在L0A Buffer中为一个 **16×32** 的矩阵，在L0B Buffer中为一个 **32×16** 的矩阵。
> - 对于b16数据类型，每个数据分形为一个 **16×16** 的矩阵。
> - 对于**b32**数据类型，每个数据分形在L0A Buffer中为一个 **16×8** 的矩阵，在L0B Buffer中为一个 **8×16** 的矩阵。"

**`LoadData2DParams` 完整字段**（表2 原文逐字）：

| 字段 | 含义 |
|---|---|
| `startIndex` | 分形矩阵ID，搬运起始位置是源操作数的第几个分形（0 = 第1个）。`[0, 65535]`。**单位：512字节**。默认 0 |
| `repeatTimes` | 迭代次数，每个迭代处理 512 字节。`[0, 255]`。**注：`repeatTimes=0` 表示不执行搬运，接口视为 NOP** |
| `srcStride` | 相邻迭代间，源操作数前一个分形与后一个分形起始地址的间隔。**单位：512字节**。`[0, 65535]`。默认 0。**注：`srcStride=0` 表示各迭代重复取同一个分形** |
| `sid` | 用户无需关注，设 0 即可（"预留的扩展参数，当前因后续架构升级，该参数已废弃"） |
| `dstGap` | 相邻迭代间，目的操作数前一个分形结束地址与后一个分形起始地址的间隔。**单位：512字节**。`[0, 65535]`，默认 0。**`dstGap=0` 表示相邻 repeat 目的地址连续** |
| `ifTranspose` | 是否对每个分形矩阵转置，默认 false。**注：只有 L1→L0A 和 L1→L0B 通路才能开启转置，开启转置时源/目的操作数仅支持 b16 数据类型** |
| `addrMode` | 多次迭代时源分形索引递增(0)/递减(1)。`0`：`下次 index = startIndex + srcStride * repeatTimes`；`1`：`下次 index = startIndex - srcStride * repeatTimes`。**注：目前仅 GM->L1 Buffer 通路支持配置，保持默认 0 即可** |

**重要：`ifTranspose` 在 b32/f32 上不可用**（只支持 b16）。所以 f32 若要"转置着搬"，必须换 `LoadDataWithTranspose`。

### 1.4 `LoadDataWithTranspose`（你问的 `LoadData2dTranspose`）

来源：[LoadDataWithTranspose](https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_load/LoadDataWithTranspose.html)

> **Ascend C 里没有叫 `LoadData2dTranspose` 的接口**；对应物是 `LoadDataWithTranspose`，参数结构体叫 `LoadData2dTransposeParams`。

```cpp
template <typename T>
__aicore__ inline void LoadDataWithTranspose(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                                             const LoadData2dTransposeParams& loadDataParams);
```
- 头文件 `"basic_api/kernel_operator_mm_intf.h"`；`dst` 起始地址 **512B 对齐**，`src`（L1）**32B 对齐**。
- 通路：**仅** L1→L0A、L1→L0B。
- **Atlas A2 支持；Atlas 训练系列产品：不支持。**
- b32 特例（原文）："LoadDataWithTranspose在B32场景下，源操作数2个连续的16*8分形将被合并为1个16*16的方块矩阵，然后再基于该方块矩阵做转置，因此要求……L1 Buffer上的矩阵满足Nz排布（当且仅当Row==16）或Zn排布（当且仅当Col==16）。"

**本例（A不转置、B以 Bᵀ 形式存放）都不需要转置接口**，见 1.6 的路径选择表。

### 1.5 `DataCopy` GM→L1（ND2NZ 随路转换）与 `Nd2NzParams`

来源：[DataCopy（GMToL1随路转换-ND2NZ搬运）](https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_load/DataCopy_GMToL1_ND2NZ.html)

```cpp
template <typename T>
__aicore__ inline void DataCopy(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                const Nd2NzParams& intriParams);
```
- 头文件 `"basic_api/kernel_operator_data_copy_intf.h"`；`dst`（L1）**32B 对齐**，`src`（GM）**1B 对齐**。
- **Atlas A2 支持；Atlas 训练系列产品：不支持**（910 上没有这条随路 ND2NZ）。
- 数据类型（A2/A3）：`b4(int4b_t)、int8_t、uint8_t、int16_t、uint16_t、int32_t、uint32_t、half、bfloat16_t、float` —— **f32 OK**。

**`Nd2NzParams` 字段**（表3 原文逐字）：

| 字段 | 含义 |
|---|---|
| `ndNum` | 源矩阵中 ND 矩阵的数量，`[0, 4095]`。**`ndNum=0` → NOP** |
| `nValue` | 源矩阵中 ND 矩阵的**行数**，`[0, 16384]`。`0` → NOP |
| `dValue` | 源矩阵中 ND 矩阵的**列数**，`[0, 65535]`。当 `dValue * sizeof(T)` 不满足 32B 对齐时，目的矩阵中补 0 对齐到 32B。`0` → NOP |
| `srcNdMatrixStride` | 源相邻 ND 矩阵起始地址偏移，`[0, 65535]`，**单位：元素个数**。`ndNum=1` 时置 0 |
| `srcDValue` | **源矩阵一行中包含的元素个数**，`[1, 65535]`，单位：元素个数 |
| `dstNzC0Stride` | ND→NZ 后，目的 NZ 矩阵中**相邻 Z 矩阵起始地址的偏移**，`[1, 16384]`，**单位：C0_SIZE（32字节）** |
| `dstNzNStride` | 目的矩阵中 NZ 矩阵**相邻行起始地址的偏移**，`[1, 16384]`，单位：C0_SIZE（32字节） |
| `dstNzMatrixStride` | 目的矩阵中相邻 NZ 矩阵起始地址偏移，`[0, 16384]`，单位：元素个数。`ndNum=1` 时置 0 |

文档给的 half 版示例（原文逐字）：

```cpp
AscendC::Nd2NzParams nd2nzA1Params;
nd2nzA1Params.ndNum = 1;
nd2nzA1Params.nValue = m;                                   // ND矩阵的行数
nd2nzA1Params.dValue = k;                                   // ND矩阵的列数
nd2nzA1Params.srcNdMatrixStride = 0;                        // 只传输1个ND矩阵，无效
nd2nzA1Params.srcDValue = k;                                // 源矩阵一行中包含的元素个数
nd2nzA1Params.dstNzC0Stride = CeilAlign(m, fractalShape[0]); // 取A矩阵在L1 Buffer上高度方向对齐后的长度
nd2nzA1Params.dstNzNStride = 1;
nd2nzA1Params.dstNzMatrixStride = 0;
AscendC::DataCopy(a1Local, aGM, nd2nzA1Params);
```

### 1.6 路径选择表（官方表5，Atlas A2/A3，L1→L0A/L0B 该用哪个指令）

来源：[矩阵计算输入搬运约束](https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_load/cube_compute_input_move_constraint.html) 表5

| 场景 | b4 | b8 | b16 | **b32（=f32）** |
|---|---|---|---|---|
| A 不转置（L0A 不需使能转置） | conv LoadData | 2D LoadData / conv | 2D LoadData / conv | **2D LoadData / conv** |
| A 转置（L0A 需使能转置） | 不支持 | LoadDataWithTranspose | 2D LoadData / LDWT / conv | **LoadDataWithTranspose**（或 conv LoadData） |
| B 不转置（L0B 需使能转置） | LDWT | LDWT | 2D LoadData / LDWT | **LoadDataWithTranspose**（或 conv LoadData） |
| **B 转置（L0B 不需使能转置）** | - | 2D LoadData | 2D LoadData | **2D LoadData** |

> 结论：**f32 64×64×64 走 "A 不转置 + B 以转置形式（Bᵀ）存放" 这条路，两条都用普通 `LoadData` 2D，不需要任何转置接口。** 这也是官方 `mmad` 样例 scenario 2/3 采用的组合。

### 1.7 `Fixpipe`（L0C→GM）

来源：[Fixpipe（L0C到GM数据搬运）](https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_store/Fixpipe_L0CToGM.html)

```cpp
template <typename T, typename U, const FixpipeConfig& config = CFG_ROW_MAJOR>
__aicore__ inline void Fixpipe(const GlobalTensor<T>& dst, const LocalTensor<U>& src,
                               const FixpipeParamsV220& intriParams);
```
（还有开启随路 tensor 量化、多一个 `cbufWorkspace` 的重载。）

- 头文件 `"basic_api/kernel_operator_fixpipe_intf.h、basic_api/kernel_operator_data_copy_intf.h"`。
- **产品支持**：`Atlas A3系列产品：仅支持包含FixpipeParamsV220参数的接口`；**`Atlas A2系列产品：仅支持包含FixpipeParamsV220参数的接口`**；**`Atlas训练系列产品：不支持`**（910 没有 Fixpipe 这个 C++ 接口！）。
- `FixpipeConfig` 原文：

```cpp
struct FixpipeConfig { CO2Layout format; bool isToUB; };
enum class CO2Layout : uint8_t { NZ = 0, ROW_MAJOR, COLUMN_MAJOR };
constexpr FixpipeConfig CFG_NZ = {CO2Layout::NZ};
constexpr FixpipeConfig CFG_ROW_MAJOR = {CO2Layout::ROW_MAJOR};
constexpr FixpipeConfig CFG_COLUMN_MAJOR = {CO2Layout::COLUMN_MAJOR};
```
`CFG_ROW_MAJOR`（默认）= 开启 NZ2ND，输出 ND 格式 —— **你要的就是这个**。

官方 half→float 示例（原文逐字，2201 分支）：

```cpp
AscendC::GlobalTensor cGM;
cGM.SetGlobalBuffer((__gm__ outputType *)c);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
AscendC::FixpipeParamsV220 fixpipeParams;
fixpipeParams.ndNum = 1;
fixpipeParams.srcNdStride = 0;
fixpipeParams.dstNdStride = 0;
#endif
fixpipeParams.mSize = baseM;
fixpipeParams.srcStride = CeilAlign(baseM, CUBE_BLOCK);
fixpipeParams.nSize = baseN;
fixpipeParams.dstStride = baseN;
AscendC::Fixpipe(cGM, c, fixpipeParams);
```

> ⚠️ `FixpipeParamsV220` 只有上述 6 个字段在文档示例中出现过；**完整字段表在镜像页被截断，`[未证实]`**。上面的 6 个字段足以完成本例。

### 1.8 `DataCopy` L0C→GM（备选通路）

来源：[DataCopy（L0C到GM数据搬运）](https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_store/DataCopy_L0CToGM.html)

```cpp
template <typename T, typename U>
__aicore__ inline void DataCopy(const GlobalTensor<T>& dst, const LocalTensor<U>& src,
                                const DataCopyCO12DstParams& intriParams);
```
- `src`（L0C）起始地址 **64B 对齐**。
- `DataCopyCO12DstParams` 已确认字段：`sid`（设 0）、`nSize` `[0,4095]`（须 16 的倍数，0=NOP）、`mSize` `[0,65535]`（NZ2ND 时 `[0,8192]`，0=NOP）、`dstStride`、`srcStride`。
- 它是"低阶裸搬"，**不能做 NZ2ND 以外的随路转换**。新代码优先 `Fixpipe`。

### 1.9 `TPosition` 枚举（原文逐字）

来源：[TPosition](https://asc.gitcode.com/api/SIMD-API/basic_api/aux_data_structures/TPosition.html)

```cpp
enum class TPosition : uint8_t {
    GM, A1, A2, B1, B2, C1, C2, CO1, CO2,
    VECIN, VECOUT, VECCALC, LCM = VECCALC,
    SPM, SHM = SPM, TSCM, C2PIPE2GM, C2PIPE2LOCAL, MAX,
};
```

| 枚举 | 物理位置 |
|---|---|
| `A1` / `B1` | L1 Buffer（左/右矩阵） |
| `A2` | **L0A Buffer** |
| `B2` | **L0B Buffer** |
| `C1` | L1 Buffer 或 UB（Bias） |
| `C2` | **BiasTable Buffer**（A2/A3；950 可为 L0C） |
| `CO1` | **L0C Buffer** |
| `CO2` | **Global Memory**（A2/A3）或 UB |
| `C2PIPE2GM` | Fixpipe Buffer |
| `VECIN` / `VECOUT` / `VECCALC` | UB |

---

## ② buffer 分配、910B 容量、以及 f32 到底要不要转 f16/bf16

### 2.1 910B（Atlas A2，NPU 架构 2201）片上容量

来源：[架构规格 npu_arch_2201](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html)

| 存储 | 容量 | 起始地址对齐 |
|---|---|---|
| UB | 192 KB（`ASC_UB_SIZE = 192*1024-256`） | 32 B |
| **L1** | **512 KB**（`ASC_L1_SIZE = 512*1024-256`） | 32 B |
| **L0A** | **64 KB**（`ASC_L0A_SIZE = 64*1024`） | **512 B** |
| **L0B** | **64 KB**（`ASC_L0B_SIZE = 64*1024`） | **512 B** |
| **L0C** | **128 KB**（`ASC_L0C_SIZE = 128*1024`） | 64 B |
| BiasTable | 1 KB（`ASC_BT_SIZE`） | 64 B |
| Fixpipe Buffer | 2 KB | 64 B |

同一页明确：**AIC : AIV = 1 : 2**（分离模式），每个核加载自己的代码，**AIV 与 AIC 通过 Global Memory 通信**。

### 2.2 64×64×64 f32 的字节账（`[推断]`，按 1.3/2.1 的定义逐项算出）

C0 = 32B / 4B = **8**；分形 = 16×8 = 128 元素 = **512 B**。

| 缓冲 | 布局 | 分形数 | 容量 |
|---|---|---|---|
| L1 (A1) | NZ | `ceil(64/16) × ceil(64/8)` = 4 × 8 = 32 | **16 KB** |
| L1 (B1) | NZ(Bᵀ) | 4 × 8 = 32 | **16 KB** |
| L0A (A2) | Zz | 4 × 8 = 32 | **16 KB** |
| L0B (B2) | Zn | `ceil(64/8) × ceil(64/16)` = 8 × 4 = 32 | **16 KB** |
| L0C (CO1) | Nz（16×16 = 1024 B/分形） | `ceil(64/16) × ceil(64/16)` = 4 × 4 = 16 | **16 KB** |

**全部装得下**：L1 用了 32 KB / 512 KB（6%），L0A 16/64 KB，L0B 16/64 KB，L0C 16/128 KB。**这个尺寸完全不需要切块（tiling），一次搬完算完。**

### 2.3 f32 能不能直接算？—— 能，但 910 和 910B 不同

**这是本次调研最关键的一条结论。**

**910B（Atlas A2）：f32 原生直通，不需要转 f16/bf16。**

证据链（三条独立证据互相印证）：

1. `Mmad` 表7 数据类型组合（Atlas A2/A3）包含 **`float / float / float`**（A/B/C 全 f32）。
2. `LoadData`（2D）数据类型（Atlas A2）："`b32（int32_t、uint32_t、float）`"，通路含 L1→L0A、L1→L0B。
3. `DataCopy` GM→L1 ND2NZ 数据类型（Atlas A2）："…… `half、bfloat16_t、float`"。
4. 官方 `mmad` 样例 scenario 3 就是 **float 输入 / float 输出**（`[M,N,K]=[30,40,70]`），README 明确写："场景3 float输入，float输出，A转置，B转置，传入biasTensor，kDirectionAlign值设为true"。

> 所以：**910B 上 f32 64×64×64 直接 `Mmad` 即可。**

**`SetHF32Mode` 是可选的精度/吞吐开关，不是前置条件。**

来源：[SetHF32Mode](https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute_aux_config/SetHF32Mode.html)
- `SetHF32Mode(HF32Mode mode)`，取值 `HF32Mode::ENABLE` / `HF32Mode::DISABLE`。
- **Atlas 训练系列产品：不支持**；Atlas A2/A3/950：支持。
- `ENABLE` = 乘法前把 FP32 舍入成 HF32（19 bit 尾数）以换取吞吐；`DISABLE` = 走常规 FP32 矩阵乘。
- 对 64×64×64 的验证性 kernel，**建议先 `DISABLE` 或干脆不调用**，保证和 CPU 参考结果对得上。

**910（Atlas 训练系列，第一代）：f32 直通不可用。**
- `LoadData`（2D）在 Atlas 训练系列上**不支持 float**（只到 b16）。
- `Fixpipe`、`DataCopy(GM→L1 ND2NZ)`、`CrossCoreSetFlag`、`SetHF32Mode` 在 Atlas 训练系列上**全部不支持**。
- → 910 上必须**在 GM 侧或 UB 侧把 f32 转成 half/bf16**，且 L0C→GM 要用 `DataCopy(DataCopyCO12DstParams)` 而不是 `Fixpipe`（`[推断]`，因为 910 的 L0C→GM 通路没有 Fixpipe 这个 C++ 接口，只能用底层 DataCopy；具体 API 名 `[未证实]`）。

> **行动建议**：明确你们的目标机型。**如果是 910B，本报告第 ⑥ 节的代码路径就是正确的。如果是第一代 910，整个 L0C→GM 和 GM→L1 的接口都要换，不能用本报告骨架。**

### 2.4 `TPipe::InitBuffer` 的确切签名（含一处常见误用纠正）

来源：[InitBuffer](https://asc.gitcode.com/api/SIMD-API/basic_api/resource_management/TPipe/InitBuffer.html)

```cpp
// 给队列（TQue，可双缓冲）分配
template <class T>
__aicore__ inline bool InitBuffer(T& que, uint8_t num, uint32_t len);

// 给单块缓冲（TBuf<pos>）分配
template <TPosition bufPos>
__aicore__ inline bool InitBuffer(TBuf<bufPos>& buf, uint32_t len);
```
- 头文件 `"basic_api/kernel_tpipe.h"`。
- `num`：队列深度。`1` = 不做 double buffer；`2` = 开 double buffer（流水并行）。
- `len` 会**自动向上对齐到 32 B**。
- **约束**：`InitBuffer` 分配的总 buffer 数 **不能超过 64 个**；**不能与 L1/L0A/L0B/L0C/BiasTable 静态数组混用**。

> ⚠️ **纠正你问题里的写法**：`TPipe::InitBuffer(queue, TPosition::A1, byteSize)` **这个三参数形式不存在**。`TPosition` 是**队列/缓冲的模板参数**，不是 `InitBuffer` 的入参：
> ```cpp
> AscendC::TQue<AscendC::TPosition::A1, 1> qA1;   // 位置在模板里
> pipe.InitBuffer(qA1, 1, 16384);                  // (que, num, len)
>
> AscendC::TBuf<AscendC::TPosition::A2> bA2;       // 或者用 TBuf
> pipe.InitBuffer(bA2, 16384);                     // (buf, len)
> ```

---

## ③ 同步规则：核内 `SetFlag/WaitFlag` 与跨核 `CrossCoreSetFlag/CrossCoreWaitFlag`

### 3.1 核内同步 `SetFlag/WaitFlag`

来源：[SetFlag/WaitFlag（ISASI）](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/SetFlag_WaitFlag_ISASI.html)

```cpp
template <HardEvent event>
__aicore__ inline void SetFlag(int32_t eventID);
template <HardEvent event>
__aicore__ inline void WaitFlag(int32_t eventID);
```
- 头文件 `"basic_api/kernel_operator_block_sync_intf.h"`。
- 命名规则 = `<源流水>_<目的流水>`。语义：`SetFlag<X_Y>(id)` 表示"X 流水在此之前的指令都执行完了，置位 id"；`WaitFlag<X_Y>(id)` 表示"Y 流水在此之后的指令必须等 id 被置位后才发"。
- **必须严格配对**：同一个 `HardEvent` 模板参数 + 同一个 `eventID`。**配不上/多配/少配 → 超时挂死。**
- `eventID` 范围：**Atlas A2 / A3 / 950 / Atlas推理系列 = 0~7**；**Atlas 训练系列 = 0~3**。建议用 0~5，`6` 保留，**`7` 被 TPipe 自动同步占用**。
- **同一个 `eventID` 在同一个 pipe 上重复 `SetFlag` 是未定义行为** —— 文档原文的反例就是连发两次 `SetFlag<HardEvent::M_MTE1>(0)` 再 `PipeBarrier<PIPE_ALL>()` 导致卡死。

**AIC（= Cube 核，arch 2201）合法的事件对表**（原文逐字，来源：[核内同步概览](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/intra_core_sync_overview.html)）：

```
M_MTE1, M_MTE2, M_FIX,
MTE1_M, MTE1_MTE2, MTE1_MTE3, MTE1_FIX,
MTE2_M, MTE2_MTE1, MTE2_MTE3,
MTE3_MTE1, MTE3_MTE2,
FIX_M, FIX_MTE1
```
外加单流水屏障：`PipeBarrier<PIPE_M>()`、`PipeBarrier<PIPE_MTE1>()`、`PipeBarrier<PIPE_MTE2>()`、`PipeBarrier<PIPE_MTE3>()`、`PipeBarrier<PIPE_FIX>()`。

> ⚠️ **对你问题清单的三点纠正**：
> 1. **`FIX_MTE2` 不在 AIC 合法事件表里**。表里 `MTE2→FIX` 和 `FIX→MTE2` 两个方向的说明都是"暂无应用场景"。所以 **`FIX_MTE2` 在 910B 上不可用，标 `[未证实]`，不要写进代码。**
> 2. **`MTE2_FIX` 同理不可用**（表里有 `MTE1_FIX`，没有 `MTE2_FIX`）。
> 3. 你要的 `MTE2_MTE1`、`MTE1_M`、`M_FIX`、`M_MTE1` **都存在且合法** ✅。

**本例真正需要的 4 对**：

| 依赖 | 事件 |
|---|---|
| GM→L1 (MTE2) 完成后，才能 L1→L0A/L0B (MTE1) | `SetFlag<HardEvent::MTE2_MTE1>(0)` / `WaitFlag<HardEvent::MTE2_MTE1>(0)` |
| L1→L0A/L0B (MTE1) 完成后，才能 Mmad (M) | `SetFlag<HardEvent::MTE1_M>(0)` / `WaitFlag<HardEvent::MTE1_M>(0)` |
| Mmad (M) 完成后，才能 Fixpipe (FIX) | `SetFlag<HardEvent::M_FIX>(0)` / `WaitFlag<HardEvent::M_FIX>(0)` |
| Fixpipe (FIX) 完成后，才能复用 L0C / 下一轮 (M) | `SetFlag<HardEvent::FIX_M>(0)` / `WaitFlag<HardEvent::FIX_M>(0)` |

### 3.2 "到底要不要手写同步"——TPipe-TQue 自动同步的覆盖面

来源：[核内同步关键特性说明](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/key_features.html)

> 原文："自动插入同步的范围是 **SIMD-API 的核内同步（包含单流水同步和多流水同步）**。部分接口间的同步由硬件保证……TPipe-TQue 框架编程范式和开启 cce-auto-sync 编译选项都能自动插入同步……"
> 但同一页也明确：**"Cube 计算单元中，毕昇编译器不支持自动插入任何类型的同步。"** —— 即 `cce-auto-sync` 对 Cube 代码无效，**Cube 侧同步必须自己写或靠 TQue 的 EnQue/DeQue**。

TPipe-TQue 范式下 AIC 的自动同步矩阵（arch 2201，表2）：

| 源流水＼目的流水 | PIPE_S | PIPE_M | PIPE_MTE1 | PIPE_MTE2 | PIPE_MTE3 | PIPE_FIX |
|---|---|---|---|---|---|---|
| PIPE_S | - | - | - | - | - | - |
| PIPE_M | - | - | **支持** | - | - | **支持** |
| PIPE_MTE1 | - | **支持** | - | **支持** | **支持** | **支持** |
| PIPE_MTE2 | - | **支持** | **支持** | - | **支持** | **-** |
| PIPE_MTE3 | - | **支持** | **支持** | **支持** | - | - |
| PIPE_FIX | - | **支持** | **支持** | - | **-** | - |

> 用它做结论：
> - `MTE2→MTE1` ✅ 自动、`MTE1→M` ✅ 自动、`M→FIX` ✅ 自动、`FIX→M` ✅ 自动 —— **用 TQue + EnQue/DeQue 的话，本例这 4 对同步框架全包了**。
> - **`MTE2→FIX` ❌ 不自动、`FIX→MTE3` ❌ 不自动** —— 如果你的数据流是"Fixpipe 出 GM 后立刻 DataCopy 读回来"，这对**必须手写**。
>
> **最短路径建议**：如果不想碰同步，就用 `TQue<TPosition::A1/A2/B1/B2/CO1, 1>` + `AllocTensor/EnQue/DeQue/FreeTensor`，让框架插。想完全掌控就用 3.1 的手写 4 对。

### 3.3 跨核同步 `CrossCoreSetFlag` / `CrossCoreWaitFlag`

来源：
[CrossCoreSetFlag(ISASI)](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/CrossCoreSetFlag_ISASI.html)、
[CrossCoreWaitFlag(ISASI)](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/CrossCoreWaitFlag_ISASI.html)

```cpp
template <uint8_t modeId, pipe_t pipe>
__aicore__ inline void CrossCoreSetFlag(uint16_t flagId);

template <uint8_t modeId = 0, pipe_t pipe = PIPE_S>
__aicore__ inline void CrossCoreWaitFlag(uint16_t flagId);
```

**关键模板语义**（原文逐字）：

> "CrossCoreSetFlag 的模板参数 `modeId` 和 `pipe` **均没有默认值**，其取值用于配置硬件指令，调用接口时**必须显式传入**。与本接口不同，CrossCoreWaitFlag 的两个模板参数均具有默认值，且在不同产品和同步模式下的生效情况不同，因此**两个接口对模板参数的传入要求并不相同**。"

| 模板参数 | 语义 |
|---|---|
| `modeId` | 同步模式。**A2/A3 支持模式 0、1、2**（950 额外支持模式 4）。 |
| `pipe`（SetFlag） | "标识在哪条流水的前序指令完成后，CrossCoreSetFlag 才向调度模块发送通知"。**支持 `PIPE_V`/`PIPE_M`/`PIPE_MTE1`/`PIPE_MTE2`/`PIPE_MTE3`/`PIPE_FIX`；不支持 `PIPE_S` 和 `PIPE_ALL`。** |
| `pipe`（WaitFlag） | 在 A2/A3 的模式 0/1/2 下**不生效**（阻塞全部流水），建议沿用默认 `PIPE_S`；为可读性建议显式传入与 SetFlag 相同的 modeId。 |

**四种模式**（原文逐字）：

> - **模式0**：AI Core 核间的同步控制。对于 AIC 场景，同步所有的 AIC 核……对于 AIV 场景，同步所有的 AIV 核……
> - **模式1**：AI Core 内部，**AIV 核之间**的同步控制。
> - **模式2**：AI Core 内部，**AIC 与所有 AIV** 之间的同步控制。在 AIC 核执行 CrossCoreSetFlag 之后，两个 AIV 上 CrossCoreWaitFlag 后续的指令才会继续执行；两个 AIV 都执行 CrossCoreSetFlag 后，AIC 上 CrossCoreWaitFlag 后续的指令才能执行。
> - 模式4：AI Core 内部，AIC 与**单个** AIV 之间的同步（仅 950）。

**`flagId` 合法范围**（原文逐字）：

> "- 核间同步的模式为模式0、1、2时，支持的取值范围为 **0-15**。
> - ……每个 AIC 和每个 AIV 都各自有 16 个 flagId……如果 flagId 的值超出该范围，则截取低 4bit（例如，flagId=17 时，截取后为 1）。
> - 每个 flagId 都对应一个计数器……**每一个计数器计数范围为 0-15。如果调用 CrossCoreSetFlag 的次数超过 15 次，计数器的值超出该范围，则会异常报错，中断流程。**"

**`modeId` / `pipe` 与核函数类型、执行空间限定符的配套关系**（表3 原文逐字）：

| 模式 | 支持的函数执行空间限定符 | 支持的 Kernel 类型 |
|---|---|---|
| 0 | `__mix__(0,1)`、`__mix__(1,0)`、`__mix__(1,1)`、**`__mix__(1,2)`** | `KERNEL_TYPE_MIX_AIV_1_0`、`KERNEL_TYPE_MIX_AIC_1_0`、`KERNEL_TYPE_MIX_AIC_1_1`、**`KERNEL_TYPE_MIX_AIC_1_2`** |
| 1 | `__mix__(1,1)`、**`__mix__(1,2)`** | `KERNEL_TYPE_MIX_AIC_1_1`、**`KERNEL_TYPE_MIX_AIC_1_2`** |
| 2 | `__mix__(1,1)`、**`__mix__(1,2)`** | `KERNEL_TYPE_MIX_AIC_1_1`、**`KERNEL_TYPE_MIX_AIC_1_2`** |
| 4 | `__mix__(1,2)` | `KERNEL_TYPE_MIX_AIC_1_2` |

> **硬约束（这条最容易踩）**：原文 "由于当核函数（Kernel）类型为 `KERNEL_TYPE_AIC_ONLY` 或 `KERNEL_TYPE_AIV_ONLY` 时，**硬件不会开启调度模块**，也就无法正常进行核间同步。" —— **AIC_ONLY 核函数里写 CrossCore 系列接口，行为是未定义的。**

**910 上有没有？没有。**
`CrossCoreSetFlag` 产品支持："Atlas A2系列产品：支持 / **Atlas训练系列产品：不支持**"。`CrossCoreWaitFlag` 同。**第一代 910 是耦合模式，根本没有跨核同步这个概念。**

### 3.4 "AIV 等待 AIC" 的最小片段（模式 2）

来源：模式 2 语义见上；样例组织方式见 [跨核同步关键特性](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/key_features.html) 中的 `if (ASCEND_IS_AIC) { ... }` 写法。

```cpp
// 前提：KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)  （或等价的 __mix__(1,2)）
//       => 每核组 = 1 个 AIC + 2 个 AIV，且硬件开了调度模块

constexpr uint16_t FLAG_CUBE_DONE = 0;   // 自己选的 flagId，必须避开 SyncAll/Matmul 占用的
                                          // （2201 上与 SyncAll 混用时避开 11/12/13/14）

if (ASCEND_IS_AIC) {
    // ... GM->L1, L1->L0A/L0B, Mmad, Fixpipe ...
    // PIPE_FIX 之前的指令全部完成后上报：本 AIC 的 cube 部分已做完
    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(FLAG_CUBE_DONE);
}

if (ASCEND_IS_AIV) {
    // 阻塞本 AIV 后续指令下发，直到 AIC 上报
    AscendC::CrossCoreWaitFlag<2>(FLAG_CUBE_DONE);
    // ... 这里开始做 vector 后处理 ...
}
```

> ⚠️ 注意模式 2 是**双向**的："两个 AIV 都执行 CrossCoreSetFlag 后，AIC 上 CrossCoreWaitFlag 后续的指令才能执行"。如果你只在 AIC 侧 SetFlag、AIV 侧 WaitFlag，**AIC 侧就不要再写 `CrossCoreWaitFlag<2>`**，否则它会一直等两个 AIV 的 SetFlag 而挂死。**要么成对双向，要么单向只走一边。**

### 3.5 跨核同步**是不是必须的**？—— 取决于你的 kernel 类型

- **只算 cube（本例）**：把核函数声明成**只在 AIC 上跑**（`__cube__` / `KERNEL_TYPE_AIC_ONLY`），**完全不需要任何 CrossCore 同步**。这是最小骨架推荐的做法。
- **cube + vector 融合（`KERNEL_TYPE_MIX_AIC_1_2`）**：**必须**自己做跨核同步（或者用 Matmul 高阶 API 帮你做），因为 AIC 和 AIV 是两个独立 Scalar 核，只通过 GM 通信，硬件不会自动对齐两边进度。
- **第一代 910**：耦合模式，没有 CrossCore 接口，也就"不需要"——因为本来就在同一个核里。

---

## ④ 任务类型与调度：AIC 是怎么被拉起来的

### 4.1 `KERNEL_TYPE_MIX_AIC_1_2` 的确切语义

来源：[set_Kernel_type](https://asc.gitcode.com/api/SIMD-API/basic_api/Kernel-Tiling/set_Kernel_type.html)

- 头文件 `"utils/base/sys_macros.h"`；宏：`KERNEL_TASK_TYPE_DEFAULT(value)`、`KERNEL_TASK_TYPE(key, value)`。
- **`KERNEL_TYPE_MIX_AIC_1_2` 原文**："设置核函数（Kernel）的类型为 MIX AIC:AIV 1:2，**算子执行时会同时启动 AI Core 上的 Cube 核和 Vector 核**，比如用户在 host 侧设置 `numBlocks` 为 10，则**会启动 10 个 Cube 核和 20 个 Vector 核**。"
- **Atlas A2/A3/950 支持；Atlas 训练系列产品：不支持。**

### 4.2 AIC 与 AIV 的 block 索引映射（1:2）

来源：[GetBlockIdx](https://asc.gitcode.com/api/SIMD-API/basic_api/tool_interface/system_resources_and_variables/GetBlockIdx.html)

```cpp
__aicore__ inline int64_t GetBlockIdx()   // 头文件 "basic_api/kernel_operator_sys_var_intf.h"
```
返回值说明（原文逐字）：

> "- 仅启动AIC或AIV的场景，索引的范围为 `[0, numBlocks)`。numBlocks 由用户使用 `<<<>>>` 调用时配置，可以通过 GetBlockNum 获取。
> - 同时启动AIC与AIV的场景，在AIC、AIV上索引的取值范围不同，取值范围可以通过 `GetTaskRatio() * numBlocks` 计算得到，在当前支持的配置下：
>   - **当AIC与AIV比例为1:2时，AIC上取值范围为 `[0, numBlocks)`，AIV上取值范围为 `[0, 2 * numBlocks)`**；
>   - 当AIC与AIV比例为1:1时，AIC上取值范围为 `[0, numBlocks)`，AIV上取值范围为 `[0, numBlocks)`。"

来源：[GetTaskRatio](https://asc.gitcode.com/api/SIMD-API/basic_api/tool_interface/system_resources_and_variables/GetTaskRatio.html)

```cpp
__aicore__ inline int64_t GetTaskRatio()
```
> 分离模式下，获取任务启动的 Cube Core（AIC）或 Vector Core（AIV）数量与逻辑 AI Core 数量的比例。在 AIC 上调用返回 AIC 比例；在 AIV 上返回 AIV 比例。**耦合模式固定返回 1。** **Atlas 训练系列产品：不支持。**

表1 返回值列表（原文）：

| Kernel 类型 | `AIV_ONLY` | `AIC_ONLY` | `MIX_AIC_1_2` | `MIX_AIC_1_1` | `MIX_AIC_1_0` | `MIX_AIV_1_0` |
|---|---|---|---|---|---|---|
| AIV | 1 | - | **2** | 1 | - | 1 |
| AIC | - | 1 | **1** | 1 | 1 | - |

> **所以 1:2 下 AIV0 和 AIV1 属于 AIC0 这"一个 AI Core"，但它们的 `GetBlockIdx()` 分别是 `2*i` 和 `2*i+1`（`[0, 2*numBlocks)` 区间），AIC 是 `i`。文档没有给出"AIV 索引 → 所属 AIC 索引"的官方换算公式，`[未证实]`；若要关联，实践上按 `aiv_blockIdx / 2 == aic_blockIdx` 处理（`[推断]`）。**

### 4.3 `ASCEND_IS_AIC` 块是否一定执行？有没有"遇到 cube 指令才唤醒 AIC"的机制？

**结论：没有"唤醒"机制；AIC 有自己独立的 Scalar 调度单元，能独立取指执行，所以 `if (ASCEND_IS_AIC)` 块在 AIC 上是正常执行的普通代码。**

依据（原文）：

> [basic_architecture](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.html)："**分离模式**：AI Core 的一种工作模式，矩阵计算单元、矢量计算单元**各自对应独立的 Scalar 调度单元**，分离部署在 Cube Core 和 Vector Core 上。将 Cube Core 和 Vector Core 按照一定比例（1：N）进行组合，这样的组合视为一个 AI Core，AI Core 的核数以 Cube Core 为准。"
> 同页："**Cube Core**：矩阵计算核……由 **Scalar 调度单元**、矩阵计算单元、搬运单元等组成，不包括矢量计算单元。"
> 同页："**AIC**：在 AI Core 分离模式下，一组 Cube Core 和 Vector Core 组合中的 Cube Core。"

也就是说 AIC 本身是一个**完整的、带 Scalar 的核**，`GetTaskRatio` / `GetBlockIdx` 都在 AIC 上能正常返回（4.2 的表明确给了 AIC 的返回值），这本身就证明 AIC 在执行通用标量代码。

> **"AIC 只有在遇到 cube 指令时才被唤醒"——在 asc-devkit 文档中找不到任何支持这一说法的文字，标 `[未证实]`。** 与之相反的间接证据：`CrossCoreSetFlag` 约束里说 AIC_ONLY/AIV_ONLY 时"硬件不会开启调度模块"，说明调度模块是独立于 cube 指令的硬件单元。

### 4.4 核数怎么设？`SetBlockDim` 存在吗？

- **已验证**：`numBlocks` "由用户使用 `<<<>>>` 调用时配置"（原文，GetBlockIdx 返回值说明）。所以直调场景就是 `kernel<<<blockDim, l2ctrl, stream>>>(...)` 的第一个参数。
- **`AscendC::SetBlockDim` 这个 SIMD-API 接口在本套文档中没有找到**，标 `[未证实]`。框架（TilingContext）路径下的核数配置不在 SIMD-API 章节里，同样 `[未证实]`。
- **注意区分**：`KERNEL_TASK_TYPE_DEFAULT(...)` 只设**核函数类型**（AIC/AIV 配比），**不设核数**。两者是两件事。

### 4.5 给最小 kernel 的选型建议

| 你要做的事 | 选型 | 是否需要跨核同步 |
|---|---|---|
| **只做 64×64×64 f32 矩阵乘**（本次目标） | **`__global__ __cube__` + AIC-only** | **不需要** ✅ |
| cube 出结果后还要 vector 后处理（ReLU/量化） | `__mix__(1,2)` + `KERNEL_TYPE_MIX_AIC_1_2` | 需要（模式 2） |

> 官方 `fixpipe_l0c2gm` 与 `mmad` 样例都是 `__global__ __cube__` 的纯 cube kernel，直接可跑，**没有任何跨核同步代码**。这是最省事的起点。

---

## ⑤ 已知挂死原因清单（按嫌疑度排序）

> 前 7 条来自**官方文档的显式约束/反例**，第 8~10 条来自社区实战。每条都给了来源。

| # | 原因 | 表现 | 来源 |
|---|---|---|---|
| **1** | **`SetFlag`/`WaitFlag` 不严格配对**（`HardEvent` 或 `eventID` 不一致、只 Set 不 Wait、只在某些分支里 Wait） | kernel 超时挂死，NPU 卡住 | [SetFlag/WaitFlag](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/SetFlag_WaitFlag_ISASI.html)："需要保证配对使用……否则会出现超时" |
| **2** | **同一 pipe + 同一 `eventID` 重复 `SetFlag`**（典型：循环里首尾各来一次，或 `MTE1_M` 用了两次 0） | 未定义行为 → `PipeBarrier<PIPE_ALL>()` 卡死 | 同上页，官方反例逐字给出 |
| **3** | **用了不存在的事件对**（例如凭直觉写 `FIX_MTE2`、`MTE2_FIX`） | 编译过、运行未定义/挂死 | [核内同步概览](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/intra_core_sync_overview.html) AIC 合法表里没有这两个方向（"暂无应用场景"） |
| **4** | **`CrossCoreSetFlag` / `CrossCoreWaitFlag` 不成对**，或模式 2 只做半边 | 死锁 | [CrossCoreSetFlag](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/CrossCoreSetFlag_ISASI.html)："用户需要确保配套使用 CrossCoreSetFlag 和 CrossCoreWaitFlag，**否则会出现未定义行为**" |
| **5** | **在 `AIC_ONLY` / `AIV_ONLY` 核函数里用 CrossCore 接口** | 同步永不生效 → 挂死 | 同上："由于当核函数（Kernel）类型为 KERNEL_TYPE_AIC_ONLY 或 KERNEL_TYPE_AIV_ONLY 时，**硬件不会开启调度模块**，也就无法正常进行核间同步" |
| **6** | **多流并发 + 核间同步 + 未开 batchmode**（≥2 条流、≥2 个算子、核数总和超物理核、≥2 个用核间同步） | 死锁（部分核被别的流抢占，永远不来 SetFlag） | [CrossCoreSetFlag 约束](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/CrossCoreSetFlag_ISASI.html) / [SyncAll 约束](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/SyncAll.html)，两页都逐字描述了该死锁场景；解法：`__schedmode__(mode)` 或 `TilingContext::SetScheduleMode` 开 batchmode |
| **7** | **`numBlocks` 设得比物理核数还大** | 框架多轮调度时插入异常同步 → kernel 卡死 | [SyncAll 约束](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/SyncAll.html)："算子调用时指定的逻辑AI Core核数 numBlocks **必须保证不大于实际运行该算子的AI处理器核数**，否则框架进行多轮调度时会插入异常同步，导致核函数（Kernel）"卡死"现象" |
| **8** | **`SyncAll` 软同步的 `gmWorkspace` 没初始化为 0 / 大小不足 `GetBlockNum()*32` 字节**；`ubWorkspace` 不足 `GetBlockNum()*32` | 同步永不返回 | [SyncAll](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/SyncAll.html) 约束说明 |
| **9** | **`flagId` 冲突**（与 `SyncAll` / `Matmul` 内部占用的 flagId 撞车） | 计数器被错误共享 → "阻塞无法解除而使程序卡死，或同步提前完成导致结果错" | [核间同步flagId占用说明](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/key_features.html)：2201 上 `SyncAll(isAIVOnly=false)` 占 **11/12/13**，`SyncAll(isAIVOnly=true)` 占 **14**，`Matmul` 占 `[0, 2N-1]`、SuperKernel 场景占 **15** |
| **10** | **`CrossCoreSetFlag` 调用次数 > 15** | "计数器的值超出该范围，则会**异常报错，中断流程**" | [CrossCoreSetFlag](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/CrossCoreSetFlag_ISASI.html) |
| **11** | **`SetFlag` / `WaitFlag` 顺序错乱**（循环里 set 顺序 0,5 但 wait 顺序 5,0） | 910B 实测卡死 | 社区：[《昇腾Ascendc matmul算子入门开发——一个同步问题的定位》](https://hwcomputing.csdn.net/69dce22d0a2f6a37c59f578a.html)（910B 真机，低阶 API 手写 matmul）："情况一中，算上首配对，setFlag顺序是 0 5，waitFlag顺序是 5 0。**set和wait顺序不一致，导致卡死**。" |
| **12** | **漏了 `M_MTE1` 同步**（Mmad 写完 L0C 前就重新 LoadData 覆盖 L0A/L0B） | 910B 实测：非对齐 shape 报错、精度错 | 同上文："(128,65)@(65,256) 的 case 出现报错，(128,128)@(128,256) 的 case 出现精度问题"，"**插入 m_mte1 的同步后正常**"；定位手段是"打流水图看同步是否配对" |
| **13** | **一个核连续发出的 `CrossCoreSetFlag` 顺序不保证** | 依赖顺序的逻辑偶发错 | 官方："一个核连续发出的 CrossCoreSetFlag，**硬件不保证执行顺序**。例如 AIV 依次发射 `CrossCoreSetFlag<0, PIPE_V>(0)`，`CrossCoreSetFlag<0, PIPE_V>(1)`，实际的执行顺序可能是 flagId=1 的先执行" |
| **14** | **`Mmad` 输入含 NaN** | 执行报错 | [Mmad 约束](https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute/Mmad.html)："Mmad指令应**避免NaN输入**，否则可能会产生执行报错" |
| **15** | **`unitFlag` 开了但 Mmad 算的量 ≠ Fixpipe 搬出的量** | 执行异常 | 同上："若 Mmad 计算了大块数据（128×128），但 Fixpipe 只搬出了其中一部分（64×64），则可能会导致执行异常" |

**排查手段（来自社区那篇的实战流程，值得抄）**：
1. 在出问题的位置前后插 `AscendC::printf`，二分定位到哪条指令之后开始卡；
2. 逐个插候选同步（先试 `M_MTE1`、再 `MTE1_M`、再 `M_FIX`），看插哪个之后正常；
3. **打流水图（profiling）看 SetFlag/WaitFlag 是否配对**；
4. 检查首尾配对（循环外的"首配对"和"尾配对"数量和 eventID 是否一一对应）。

---

## ⑥ 最小可编译骨架（f32 64×64×64，910B）

### 6.0 说明与风险标注

- 整体结构**逐字对齐**官方样例 [fixpipe_l0c2gm.asc](https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/03_basic_api/03_matrix_compute/fixpipe_l0c2gm)（`__global__ __cube__` + `LocalTensor(TPosition, addr, len)` + `SetFlag(EVENT_ID0)/WaitFlag(EVENT_ID0)` + `Nd2NzParams`/`LoadData2DParams`/`MmadParams`/`FixpipeParamsV220`），接口名与签名全部来自本报告 ① 节引用的 API 页。
- **`[推断]` 标记的是参数取值**（把文档里的 half/[30,40,70] 示例换算成 f32/64×64×64），不是接口名。
- 编译目标：`-DCMAKE_ASC_ARCHITECTURES=dav-2201`（dav-2201 = Atlas A2/A3）。

### 6.1 kernel 代码

```cpp
#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t M = 64;
constexpr uint32_t N = 64;
constexpr uint32_t K = 64;

constexpr uint32_t CUBE_BLOCK = 16;
constexpr uint32_t C0 = 32 / sizeof(float);          // f32: C0 = 8
constexpr uint32_t FRACTAL_ELEMS = CUBE_BLOCK * C0;  // 16*8 = 128 元素 = 512B   [推断]

// 对齐后的元素个数（L1/L0A/L0B 用 NZ/Zz/Zn，都是 16 × C0 分形）
constexpr uint32_t A_ELEMS = CeilAlign(M, CUBE_BLOCK) * CeilAlign(K, C0);  // 64*64 = 4096
constexpr uint32_t B_ELEMS = CeilAlign(N, CUBE_BLOCK) * CeilAlign(K, C0);  // 64*64 = 4096（Bᵀ 视角）
constexpr uint32_t C_ELEMS = CeilAlign(M, CUBE_BLOCK) * CeilAlign(N, CUBE_BLOCK); // 64*64 = 4096

constexpr uint64_t ADDR_0 = 0;

__aicore__ inline uint32_t CeilAlign(uint32_t n, uint32_t a)
{
    return (n + a - 1) / a * a;
}

extern "C" __global__ __cube__ void mmad64_f32(GM_ADDR a, GM_ADDR b, GM_ADDR c)
{
    GlobalTensor<float> aGM, bGM, cGM;
    aGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    bGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    cGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));

    // ---- L1: A 和 B 各占 16KB ----
    LocalTensor<float> a1(TPosition::A1, ADDR_0,          A_ELEMS);
    LocalTensor<float> b1(TPosition::B1, ADDR_0,          B_ELEMS);   // 注意：A1/B1 是不同 buffer，addr 各自从 0 起算 [推断]
    // ---- L0A / L0B: 各 16KB ----
    LocalTensor<float> a2(TPosition::A2, ADDR_0,          A_ELEMS);   // 起始地址必须 512B 对齐
    LocalTensor<float> b2(TPosition::B2, ADDR_0,          B_ELEMS);   // 起始地址必须 512B 对齐
    // ---- L0C: 16KB，起始地址必须 1024B 对齐 ----
    LocalTensor<float> co1(TPosition::CO1, ADDR_0,        C_ELEMS);

    // ============ 1) GM(ND) -> L1(NZ)   PIPE_MTE2  ============
    Nd2NzParams ndA;
    ndA.ndNum = 1;
    ndA.nValue = M;                       // A 的行数 = 64
    ndA.dValue = K;                       // A 的列数 = 64
    ndA.srcNdMatrixStride = 0;
    ndA.srcDValue = K;                    // A 在 GM 里一行 64 个元素
    ndA.dstNzC0Stride = CeilAlign(M, CUBE_BLOCK);   // = 64
    ndA.dstNzNStride = 1;
    ndA.dstNzMatrixStride = 0;
    DataCopy(a1, aGM, ndA);

    Nd2NzParams ndB;
    ndB.ndNum = 1;
    ndB.nValue = N;                       // 把 Bᵀ 当作 N×K 的 ND 矩阵来搬  [推断]
    ndB.dValue = K;
    ndB.srcNdMatrixStride = 0;
    ndB.srcDValue = N;                    // B 在 GM 里一行 N=64 个元素（B 是 K×N 行主序）
    ndB.dstNzC0Stride = CeilAlign(N, CUBE_BLOCK);   // = 64
    ndB.dstNzNStride = 1;
    ndB.dstNzMatrixStride = 0;
    DataCopy(b1, bGM, ndB);

    // MTE2 完成后 MTE1 才能动 L1
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

    // ============ 2) L1(NZ/Zn) -> L0A(Zz) / L0B(Zn)   PIPE_MTE1  ============
    // --- A: NZ -> Zz，沿 M 方向 4 个 16 行块，每块沿 K 方向 8 个分形 ---
    {
        LoadData2DParams pA;
        pA.startIndex = 0;
        pA.repeatTimes = K / C0;          // 64/8 = 8 个 512B 分形
        pA.srcStride   = 1;               // 源分形连续
        pA.dstGap      = 0;               // 目的分形连续
        pA.ifTranspose = false;           // f32 不允许开转置（只支持 b16）
        pA.addrMode    = 0;
        constexpr uint32_t stepElems = (K / C0) * FRACTAL_ELEMS;   // 8*128 = 1024 元素
        for (uint32_t i = 0; i < M / CUBE_BLOCK; ++i) {            // 4 次
            LoadData(a2[i * stepElems], a1[i * stepElems], pA);
        }
    }

    // --- B: Zn -> Zn，沿 K 方向 8 个 C0 块，每块沿 N 方向 4 个 16 列分形 ---
    {
        LoadData2DParams pB;
        pB.startIndex = 0;
        pB.repeatTimes = N / CUBE_BLOCK;  // 64/16 = 4 个分形
        pB.srcStride   = 1;
        pB.dstGap      = 0;
        pB.ifTranspose = false;
        pB.addrMode    = 0;
        constexpr uint32_t stepElems = (N / CUBE_BLOCK) * FRACTAL_ELEMS;  // 4*128 = 512 元素
        for (uint32_t j = 0; j < K / C0; ++j) {                           // 8 次
            LoadData(b2[j * stepElems], b1[j * stepElems], pB);
        }
    }

    // MTE1 完成后 M 才能读 L0A/L0B
    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

    // ============ 3) Mmad   PIPE_M  ============
    MmadParams mm;
    mm.m = M;
    mm.n = N;
    mm.k = K;
    mm.cmatrixInitVal  = true;    // C 清 0
    mm.cmatrixSource   = false;   // 不从 BT 初始化
    mm.isBias          = false;   // 已废弃字段，显式置 false
    mm.disableGemv     = true;
    mm.kDirectionAlign = false;   // A 不转置；K=64 对 8/16 都整除
    Mmad(co1, a2, b2, mm);

    // M 完成后 FIX 才能读 L0C
    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

    // ============ 4) L0C(Nz) -> GM(ND)   PIPE_FIX  ============
    FixpipeParamsV220 fp;
    fp.ndNum       = 1;
    fp.srcNdStride = 0;
    fp.dstNdStride = 0;
    fp.mSize       = M;
    fp.srcStride   = CeilAlign(M, CUBE_BLOCK);   // 文档写法：CeilAlign(baseM, CUBE_BLOCK)
    fp.nSize       = N;
    fp.dstStride   = N;
    Fixpipe(cGM, co1, fp);   // 默认 config = CFG_ROW_MAJOR，即开启 NZ2ND

    // FIX 完成后 L0C 才能被下一轮复用（本例只有一轮，但保留以示意配对）
    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
}
```

### 6.2 host 侧

```cpp
// 参照 fixpipe_l0c2gm.asc 的直调方式
mmad64_f32<<<1, nullptr, stream>>>(aDevice, bDevice, cDevice);
aclrtSynchronizeStream(stream);
```
> `<<<>>>` 里第一个参数就是 `numBlocks`（原文："numBlocks 由用户使用 `<<<>>>` 调用时配置"）。64×64 单块，用 1 个核即可。

### 6.3 骨架里每段的来源标注

| 代码段 | 状态 |
|---|---|
| `#include "kernel_operator.h"`、`LocalTensor<T>(TPosition, addr, len)`、`GlobalTensor::SetGlobalBuffer`、`SetFlag(EVENT_ID0)/WaitFlag(EVENT_ID0)` | **逐字取自真实样例** `fixpipe_l0c2gm.asc` |
| `__global__ __cube__`、`<<<1, nullptr, stream>>>`、`aclrtSynchronizeStream` | **逐字取自真实样例** |
| `Nd2NzParams` 8 个字段名 + 赋值思路（`dstNzC0Stride = CeilAlign(<行数>, 16)`、`dstNzNStride = 1`、`dstNzMatrixStride = 0`） | **字段名与示例值逐字来自文档**；`nValue/dValue/srcDValue` 的 f32 取值 `[推断]`；**B 用 `nValue=N, dValue=K, srcDValue=N` 得到 Bᵀ/Zn 布局是 `[推断]`**（依据 `srcDValue` 语义 + Zn 分形定义 + 官方表5 "B转置 → 2D LoadData"） |
| `LoadData2DParams` 全部字段名 + 取值范围 | **逐字来自文档** |
| `repeatTimes/stepElems` 的具体数值 | **`[推断]`**，按 [load2d.py 伪代码](https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/03_basic_api/03_matrix_compute/load_data_l12l0/scripts/load2d.py)（`fractal_shape=[16, 32//dtype_size]`、`fractal_size=16*C0`、`dst_tmp_addr=(dstGap+1)*fractal_size*i`）+ 文档 b16 示例结构换算。**务必对照该样例核对** |
| `MmadParams` 字段名 + 语义 + 默认值 | **逐字来自文档表4**；`disableGemv = true` 是**我的选择**（M≠1 时无影响） |
| `Mmad(co1, a2, b2, mm)` 参数顺序 | **逐字来自文档签名** |
| `FixpipeParamsV220` 6 个字段 + `Fixpipe(cGM, co1, fp)` | **逐字来自文档示例**；`fp.mSize = M` 对应文档 `fixpipeParams.mSize = baseM` |
| `ifTranspose = false` | 文档硬约束：**转置只支持 b16**，f32 必须 false |
| `FIX_M` 首尾配对 | 官方反例强调重复 SetFlag 同 eventID 是 UB；本例每次 `SetFlag/WaitFlag` 都紧邻成对，**每个 eventID 只 Set 一次**，满足约束 |

### 6.4 两个必须先验证的点（建议第一步就做）

1. **B 的 Nd2Nz 参数**：先用官方 [mmad 样例](https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/03_basic_api/03_matrix_compute/mmad) 的 `SCENARIO_NUM=3`（float）跑通，然后把它里面的 `CopyInX2GM2L1` 原样抄过来，不要照抄我 6.1 的 `[推断]` 值。
2. **`LoadData` 的循环结构**：用官方 [load_data_l12l0 样例](https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/03_basic_api/03_matrix_compute/load_data_l12l0) 的 `load2d.py` 逐行对齐。

> 如果追求"能跑就行"，最省事的是**直接把官方 `mmad` 样例的 `scenarioNum=3`（float/float）改成 M=N=K=64**，`baseM=64, baseN=64, baseK=64`，其余不动。它已验证可编译可跑（`test pass!`）。

### 6.5 如果改用 TPipe-TQue 范式（省掉手写核内同步）

```cpp
TPipe pipe;
TQue<TPosition::A1, 1> qA1;  TQue<TPosition::B1, 1> qB1;
TQue<TPosition::A2, 1> qA2;  TQue<TPosition::B2, 1> qB2;
TQue<TPosition::CO1, 1> qC;
pipe.InitBuffer(qA1, 1, A_ELEMS * sizeof(float));   // 16KB
pipe.InitBuffer(qB1, 1, B_ELEMS * sizeof(float));
pipe.InitBuffer(qA2, 1, A_ELEMS * sizeof(float));
pipe.InitBuffer(qB2, 1, B_ELEMS * sizeof(float));
pipe.InitBuffer(qC,  1, C_ELEMS * sizeof(float));
// 之后用 AllocTensor / EnQue / DeQue / FreeTensor，框架自动插 MTE2_MTE1 / MTE1_M / M_FIX / FIX_M
// 约束：总 buffer 数 ≤ 64；不能与 L1/L0A/L0B/L0C/BiasTable 静态数组混用
```
> 说明：`InitBuffer` 的 `(num, len)` 语义与自动同步矩阵见 2.4 / 3.2。**注意 `TQue<TPosition::A1,...>` 这类 cube 队列在某些 CANN 版本上受限**，若编译不过就退回 6.1 的 `LocalTensor(pos, addr, len)` 直连写法（这条路源码级已验证）。

---

## ⑦ 来源清单（URL + 关键原文摘录）

| # | 主题 | URL | 关键原文 |
|---|---|---|---|
| 1 | Mmad 签名/参数/表4 | https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute/Mmad.html | "dst……起始地址需要按照1024字节对齐"；"fm……L0A Buffer（TPosition: A2）……512字节对齐"；A 用 `Zz`、B 用 `Zn`、C 用 `Nz`（A2/A3） |
| 2 | 四步数据流 | https://asc.gitcode.com/guide/programming_guide/programming_model/ai_core_simd_programming/cpp_tensor_programming/cube_matrix_computation.html | "基本步骤为：数据搬入 → 数据加载 → 计算 → 数据搬出"；f32 分形 16×8；A(A2)=Zz / B=Zn / C=L0C |
| 3 | LoadData 2D + LoadData2DParams | https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_load/LoadData_2D.html | "对于b32数据类型，每个数据分形在L0A Buffer中为一个16×8的矩阵，在L0B Buffer中为一个8×16的矩阵"；`repeatTimes=0` 视为 NOP；转置仅 b16 |
| 4 | LoadDataWithTranspose | https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_load/LoadDataWithTranspose.html | 原型 `LoadDataWithTranspose(dst, src, LoadData2dTransposeParams)`；Atlas A2 支持、**Atlas 训练系列不支持** |
| 5 | GM→L1 ND2NZ + Nd2NzParams | https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_load/DataCopy_GMToL1_ND2NZ.html | 8 个字段逐字；A2 支持 float；**Atlas 训练系列不支持** |
| 6 | 搬运指令选择表（表5） | https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_load/cube_compute_input_move_constraint.html | "B转置（L1 Buffer->L0B Buffer不需要使能转置）……b32：LoadData（2D矩阵搬运）"；"512Byte 分形"带宽约束 |
| 7 | Fixpipe L0C→GM | https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_store/Fixpipe_L0CToGM.html | "矩阵计算的结果存放在L0C Buffer，Fixpipe接口用于将结果搬运至Global Memory"；**A2 仅支持 FixpipeParamsV220**；`CFG_ROW_MAJOR` 开启 NZ2ND；示例逐字 |
| 8 | DataCopy L0C→GM | https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_store/DataCopy_L0CToGM.html | `DataCopyCO12DstParams{sid,nSize,mSize,dstStride,srcStride}`；L0C src 64B 对齐 |
| 9 | SetFlag/WaitFlag | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/SetFlag_WaitFlag_ISASI.html | 必须严格配对否则超时；eventID A2=0~7 / Atlas训练=0~3；7 被 TPipe 占用；重复 SetFlag 同 pipe+id = UB |
| 10 | 核内同步合法事件表 | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/intra_core_sync_overview.html | AIC 合法对：`M_MTE1/M_MTE2/M_FIX/MTE1_M/MTE1_MTE2/MTE1_MTE3/MTE1_FIX/MTE2_M/MTE2_MTE1/MTE2_MTE3/MTE3_MTE1/MTE3_MTE2/FIX_M/FIX_MTE1` |
| 11 | 自动同步覆盖面 | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/intra_core_sync/key_features.html | "**Cube计算单元中，毕昇编译器不支持自动插入任何类型的同步**"；AIC 自动同步矩阵表2 |
| 12 | CrossCoreSetFlag | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/CrossCoreSetFlag_ISASI.html | modeId/pipe 无默认值必须显式传；flagId 0-15；模式0/1/2；AIC_ONLY/AIV_ONLY 时"硬件不会开启调度模块"；多流 batchmode 死锁；计数器上限 15 |
| 13 | CrossCoreWaitFlag | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/CrossCoreWaitFlag_ISASI.html | `template <uint8_t modeId = 0, pipe_t pipe = PIPE_S>`；A2/A3 上 pipe 不生效，阻塞全部流水 |
| 14 | flagId 占用表 | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/key_features.html | 2201：`SyncAll(false)` 占 11/12/13、`SyncAll(true)` 占 14、`Matmul` 占 `[0,2N-1]`、SuperKernel 占 15 |
| 15 | SyncAll | https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/SyncAll.html | 软/硬同步原型；**numBlocks 不得大于物理核数，否则"卡死"**；gmWorkspace ≥ numBlocks*32B 且初值 0 |
| 16 | Kernel 类型 | https://asc.gitcode.com/api/SIMD-API/basic_api/Kernel-Tiling/set_Kernel_type.html | "MIX AIC:AIV 1:2……会同时启动 AI Core 上的 Cube 核和 Vector 核……numBlocks 为 10，则会启动 10 个 Cube 核和 20 个 Vector 核"；**Atlas 训练系列不支持** |
| 17 | GetBlockIdx | https://asc.gitcode.com/api/SIMD-API/basic_api/tool_interface/system_resources_and_variables/GetBlockIdx.html | "1:2 时 AIC 上取值范围为 [0, numBlocks)，AIV 上取值范围为 [0, 2*numBlocks)"；`numBlocks` 由 `<<<>>>` 配置 |
| 18 | GetTaskRatio | https://asc.gitcode.com/api/SIMD-API/basic_api/tool_interface/system_resources_and_variables/GetTaskRatio.html | 表1：`MIX_AIC_1_2` 下 AIV→2、AIC→1；耦合模式固定返回 1；**Atlas 训练系列不支持** |
| 19 | AI Core 工作模式 | https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.html | 分离模式 = Cube/Vector 各自独立 Scalar；Atlas 训练系列=耦合、A2=分离；AIC/AIV 定义 |
| 20 | 910B 容量与对齐 | https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html | L1 512KB、L0A/L0B 64KB、L0C 128KB、UB 192KB、BT 1KB；L0A/L0B 512B 对齐、L0C 64B、L1 32B；AIC:AIV=1:2 |
| 21 | InitBuffer | https://asc.gitcode.com/api/SIMD-API/basic_api/resource_management/TPipe/InitBuffer.html | `InitBuffer(que, num, len)` / `InitBuffer(TBuf<pos>&, len)`；len 自动 32B 对齐；总 buffer ≤64；不能与静态数组混用 |
| 22 | TPosition | https://asc.gitcode.com/api/SIMD-API/basic_api/aux_data_structures/TPosition.html | 枚举逐字；A2→L0A、B2→L0B、C2→BiasTable、CO1→L0C、CO2→GM |
| 23 | TPipe-TQue 范式 + TPosition 语义 | https://asc.gitcode.com/guide/programming_guide/programming_model/ai_core_simd_programming/tpipe_tque_programming/tpipe_tque_paradigm.html | A1/B1=L1、A2=L0A、B2=L0B、C1=L1或UB、C2=BT、CO1=L0C、CO2=GM或UB |
| 24 | K 方向对齐 | https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute_key_features/k_direction_alignment_constraint.html | float 下 `kDirectionAlign=true`→`ceil(K/16)*16`，`false`→`ceil(K/8)*8`；"A矩阵非转置的场景，无需开启" |
| 25 | HF32 | https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute_aux_config/SetHF32Mode.html | `SetHF32Mode(HF32Mode::ENABLE/DISABLE)`；**Atlas 训练系列不支持** |
| 26 | SetAtomicAdd | https://asc.gitcode.com/api/SIMD-API/basic_api/atomic_operations/SetAtomicAdd.html | `SetAtomicAdd<T>()`；A2 支持 UB/L0C/L1→GM，dtype 含 float；**Atlas训练系列只支持 float + UB→GM**；用完调 `DisableDmaAtomic()` |
| 27 | 官方 Mmad 样例说明 | https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/03_basic_api/03_matrix_compute/mmad/README.md | "场景3 float输入，float输出，A转置，B转置……kDirectionAlign值设为true"；4 种场景表；`dav-2201` 编译 |
| 28 | 官方 Mmad 样例源码 | https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/03_basic_api/03_matrix_compute/mmad/mmad.asc | 真实 kernel 结构 |
| 29 | 官方 Fixpipe 样例源码 | https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/03_basic_api/03_matrix_compute/fixpipe_l0c2gm/fixpipe_l0c2gm.asc | `__global__ __cube__` + `LocalTensor(TPosition,...)` + `SetFlag(EVENT_ID0)/WaitFlag(EVENT_ID0)` + Nd2Nz/LoadData/Mmad/Fixpipe 全套 |
| 30 | LoadData 伪代码 | https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/03_basic_api/03_matrix_compute/load_data_l12l0/scripts/load2d.py | `fractal_shape=[16, 32//dtype_size]`；`dst_tmp_addr=(dstGap+1)*fractal_size*i`；`src_tmp_addr=startIndex*fractal_size + srcStride*fractal_size*i` |
| 31 | 社区：910B 同步问题定位 | https://hwcomputing.csdn.net/69dce22d0a2f6a37c59f578a.html | "set和wait顺序不一致，导致卡死"；"插入m_mte1的同步后正常"；"打流水图看同步是否配对" |
| 32 | 950 时代的 C API（**不要混用**） | https://asc.gitcode.com/api/SIMD-API/c_api/cube_compute/asc_mmad.html | `asc_mmad(...)` 是另一代接口，没有 `MmadParams`；与本文的 C++ `Mmad` 不是同一个东西 |

---

## 附：一页速查

```
GM(ND) --DataCopy+Nd2NzParams--> L1 NZ --LoadData(LoadData2DParams)--> L0A Zz / L0B Zn
       --Mmad(MmadParams)--> L0C Nz --Fixpipe(FixpipeParamsV220, CFG_ROW_MAJOR)--> GM(ND)
```

| 项 | 值（910B / Atlas A2 / arch 2201） |
|---|---|
| L0A/L0B/L0C 容量 | 64KB / 64KB / 128KB |
| f32 分形 | L0A 16×8、L0B 8×16、L0C 16×16，均 512B（L0C 分形 1024B） |
| 地址对齐 | L0A/L0B `fm`/`filter` 512B；L0C `dst` **1024B**；L1 32B；Bias 64B |
| 核内同步 eventID | 0~7（7 被 TPipe 占），建议 0~5 |
| 必备 4 对事件 | `MTE2_MTE1` → `MTE1_M` → `M_FIX` → `FIX_M` |
| **不存在**的事件 | `FIX_MTE2`、`MTE2_FIX`（AIC 合法表无此两项） |
| 跨核 flagId | 模式 0/1/2 = **0~15**，计数器上限 15 次 |
| 跨核是否需要 | 纯 cube kernel **不需要**；`MIX_AIC_1_2` 融合算子**必须** |
| f32 能否直算 | **910B 能**（Mmad 表7 有 `float/float/float`）；**910 不能**（必须转 half） |
| 64×64×64 f32 占用 | L1 32KB / L0A 16KB / L0B 16KB / L0C 16KB —— 无需 tiling |
