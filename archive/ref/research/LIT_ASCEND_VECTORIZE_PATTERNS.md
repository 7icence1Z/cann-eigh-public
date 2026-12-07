# 昇腾 A2（2201）标量循环 → 向量指令：接口面、限制与实测数据

> 检索日期：2026-11-04。目标平台：**Atlas A2 / 910B，NPU 架构版本 `2201`**。
> 全部签名以 `asc.gitcode.com`（由 `cann/asc-devkit` 仓 master 分支自动编译生成，构建于 2026/11/03，commit `d231812b`）为**官方原文**依据。
> `hiascend.com` 是 JS 空壳，`web_fetch` 返回空 body，故其条目只作为**旁证**（搜索结果摘要级别），不作签名依据。
> 本文件只写**能查到原文**的东西；查不到的统一进 §8。

---

## §0 七行摘要

1. **把标量循环改向量，昇腾上的工具面是 `DataCopy`/`DataCopyPad`（搬移）+ `Muls`/`Adds`/`Axpy`（算术）+ `Compare`+`Select`（分支）+ `Gather`/`GatherMask`/`Copy`-mask（置换/压缩）+ `ReduceDataBlock`/`ReduceRepeat`（归约）五族；最大的坑是 `Scatter` 在 A2 上根本不支持、`ReduceSum` 是软件仿真接口（官方明说"性能可能不及硬件指令"）、以及 A2 上 `dataBlockStride` 一旦让一个 repeat 内 8 个 DataBlock 落进同一个 bank group，单条指令从 1 拍拉长到 8 拍（8× 惩罚）。**
2. **一条向量指令 = 1 个 repeat = 8 个 DataBlock = 256 Byte**。float32 即 **64 个元素/repeat**；half 即 128 个；`repeatTime` 硬上限 **255**（"由于硬件限制"）。
3. **单位是本次检索最大的坑**：`DataCopyParams.blockLen` 单位是 **DataBlock(32B)**；`DataCopyExtParams.blockLen` 单位是 **字节(1B)**；`DataCopyExtParams.srcStride` 在 GM 侧是**字节**、`dstStride` 是 **DataBlock**；`blkStride`/`repStride` 一律是 **DataBlock**；`Gather.srcOffset` 是**字节**。同一个概念三种单位，混用必错。
4. **A2 上 `PaddingMode::Compact` 不支持**（仅 Ascend 950PR/950DT），`Normal` 模式"每次数据搬运都会补齐至 32 字节对齐"——官方原文，与我们的已知一致。
5. **归约的 cycle 数是官方的、不是我们反推的**：`asc.gitcode.com` 性能优化章节白纸黑字给出 **二分累加方案 172 cycle vs `ReduceRepeat` 单指令 242 cycle**（float，shape=30000，`GetSystemCycle` 采集）。同一章还给出 **`ReduceDataBlock`+`ReduceRepeat` = 8.44us < 两次 `ReduceRepeat` 13us**（256 float，循环 100 次）——**这正好是我们的 n=256 情形，1.54× 的免费收益**。
6. **`CumSum` 不在 SIMD 基础 API 里**（只在 Math Library 高阶 API）；**没有 `Log`，只有 `Ln`**；**没有 `WholeReduceSum`**（那是 CANN 9.1.0 之前的旧名，已重命名为 `ReduceRepeat<SUM>`）。
7. **诚实边界**：`DataCopyPad` vs `DataCopy` 的 cycle 差、`Gather`/`GatherMask`/`Scatter` 的任何性能数据、`GetValue`/`SetValue` 的 cycle 数、GM 标量访问的 32B 扇区放大倍数、以及"标量 vs 向量快 N 倍"的官方倍数——**这五类全部查不到**（§8）。

---

## §1 搬移类：`DataCopy` 家族完整签名

### 1.1 `DataCopyPad`（GM → UB 非对齐搬运）——A2 支持

来源：[DataCopyPad（GMToUB非对齐数据搬运）](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_GMToUB.html)

```cpp
// 不支持配置搬运模式 mode（A2 走这条）
template <typename T>
__aicore__ inline void DataCopyPad(const LocalTensor<T>& dst,
                                   const GlobalTensor<T>& src,
                                   const DataCopyExtParams& dataCopyParams,
                                   const DataCopyPadExtParams<T>& padParams)

// 支持配置 mode（仅 Ascend 950PR&950DT，A2 上不存在这个重载）
template <typename T, PaddingMode mode = PaddingMode::Normal>
__aicore__ inline void DataCopyPad(const LocalTensor<T>& dst,
                                   const GlobalTensor<T>& src,
                                   const DataCopyExtParams& dataCopyParams,
                                   const DataCopyPadExtParams<T>& padParams)
```

头文件：`"basic_api/kernel_operator_data_copy_intf.h"`
结构体定义位置：`${INSTALL_DIR}/asc/include/basic_api/kernel_struct_data_copy.h`

**产品支持（官方原文）**：Atlas A2 = 支持（不含 mode 原型）；Ascend 950PR/950DT = 支持（含 mode 原型）；Atlas 训练系列 = **不支持**。

#### `DataCopyExtParams` —— **A2 用"表4"，注意与 950 的"表3"不同**

A2/A3/200I-500 适用（**这是我们要用的那张表**）：

| 字段 | 类型 | 范围 | **单位** |
|---|---|---|---|
| `blockCount` | `uint16_t` | **[0, 4095]**，默认 1 | 个（数据块个数） |
| `blockLen` | `uint32_t` | [0, ] | **1 Byte**（必须 `sizeof(T)` 整数倍） |
| `srcStride` | `uint32_t` | [0, ] | 源逻辑位置为 GM 时 = **1 Byte** |
| `dstStride` | `uint32_t` | [0, ] | **dataBlock（32 B）** |
| `rsv` | — | 须设 0 | — |

Ascend 950PR/950DT 适用（**不要照抄到 A2**）：`blockCount` ∈ [0, **65535**]、`srcStride` 为 **`int64_t`** ∈ [-blockLen, ]（**支持负 stride**，负值表示重复搬同一块）、`dstStride` ∈ [0, 65535]。

> ⚠️ **两个型号的 `blockCount` 上限不同：A2 = 4095，950 = 65535。`srcStride` 在 A2 上无符号、不能为负 ⇒ A2 上无法用负 stride 做"重复搬运同一数据块"。**

#### `DataCopyPadExtParams<T>`

| 字段 | 含义 |
|---|---|
| `isPad` | `true`：用 `paddingValue`；`false`：不调用 `SetPadValue` 时，硬件自动在**每个数据块右侧**填充 dummy 至 32B 对齐（Compact 模式下只在**最后一个**数据块右侧填） |
| `leftPadding` | 左侧补几个**元素**（不是字节）；**left+right 所占字节数均不能超过 32 B** |
| `rightPadding` | 右侧补几个**元素**；同上限 |
| `paddingValue` | 填充值，类型同 `T`；**`T` 为 64 位时只能设 0** |

#### `PaddingMode` —— 官方定义原文

```cpp
enum class PaddingMode : uint8_t {
  Normal  = 0,  // 默认模式，与原有数据搬运格式保持一致，每次数据搬运都会补齐至32字节对齐
  Compact,      // 紧凑模式，允许单次搬运不对齐，统一在整块数据末尾补齐至32字节对齐
};
```

**⇒ "Normal 模式是不是每块单独补齐到 32 B？" 是。官方原文：`每次数据搬运都会补齐至32字节对齐`（对应"每个数据块各补一次"），并且示例里 blockLen=48、rightPadding=16、blockCount=3 ⇒ 目的操作数总长度 = **192 B = 3×64**（每块单独补到 64B）；而 Compact 同样配置下总长 = **160 B**（只在最后补一次）。**

**A2 上 `Compact` 的行为（关键）**：含 mode 模板参数的函数原型在 A2 上**整体不支持**，因此 A2 **无法**通过该重载拿到 Compact。官方另有一句针对 950 的约束"若 PaddingMode 为 Compact 模式，则参数 `dstStride`、`leftPadding`、`rightPadding` 无效"——A2 不适用。这与"我们已知 `Compact` 在 A2 上不支持"**完全一致，已被官方原文证实**。

#### A2 约束（原文摘）
- 位于 GM 的源地址必须 **1 字节对齐**；位于 UB 的目的地址必须 **32 字节对齐**。
- `blockCount`、`blockLen` 任一为 0 ⇒ **NOP（空操作）**（A2/A3/950 均生效）。
- `blockLen` 必须是 `sizeof(T)` 的整数倍。
- A2 支持的数据类型：`int8_t/uint8_t/int16_t/uint16_t/half/bfloat16_t/int32_t/uint32_t/float/int64_t/uint64_t/double`。

#### 官方调用示例（可直接改成我们的逐行搬移）

```cpp
// 场景2：blockCount=32, blockLen=59*sizeof(float), srcStride=0, dstStride=0
AscendC::DataCopyExtParams copyParams{srcRows, srcCols * sizeof(float), 0, 0, 0};
AscendC::DataCopyPadExtParams<T> padParams;
padParams.isPad = true;
padParams.leftPadding  = 0;
padParams.rightPadding = dstCols - srcCols;
AscendC::DataCopyPad(srcLocal, srcGlobal, copyParams, padParams);
```

### 1.2 `DataCopy`（UB → UB 高维切分）——`DataCopyParams` 的**四个字段全是 DataBlock 单位**

来源：[DataCopy（UB -> UB高维切分数据搬运）](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopy_UBToUB_highdim_split.html)

```cpp
template <typename T>
__aicore__ inline void DataCopy(const LocalTensor<T>& dst,
                                const LocalTensor<T>& src,
                                const DataCopyParams& repeatParams)
```

| 字段 | 类型 | 范围 | **单位** |
|---|---|---|---|
| `blockCount` | `uint16_t` | [0, 4095] | 个 |
| `blockLen` | `uint16_t` | [0, 65535] | **DataBlock（32 B）** |
| `srcGap` | `uint16_t` | [0, 65535] | **DataBlock（32 B）** |
| `dstGap` | `uint16_t` | [0, 65535] | **DataBlock（32 B）** |

约束：UB 地址必须 32 B 对齐；`blockCount`/`blockLen` 任一为 0 ⇒ NOP（A2 生效）。
A2 数据类型：`int8_t...double`（含 float/half）。

> ⚠️ **`DataCopyParams` 用的是 `srcGap`/`dstGap`，`DataCopyExtParams` 用的是 `srcStride`/`dstStride`。不是同一个字段名，单位也不同。**
> 另：CANN 8.0 英文文档（[Common Data Movement-DataCopy](https://hiascend.com/document/detail/en/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_0102.html)）给出的 `DataCopyParams` 是 `uint16_t blockCount/blockLen/srcStride/dstStride`，`blockCount ∈ [1,4095]` —— 字段名在不同版本/接口下会在 `Gap` 与 `Stride` 之间摇摆，**以当前接口页为准**。

### 1.3 `Copy`（UB → UB **掩码式**高维搬运）——A2 支持，被严重低估

来源：[Copy（UB -> UB掩码式高维数据搬运）](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/Copy_UBToUB_mask_highdim_split.html)

```cpp
template <typename T, bool isSetMask = true>
__aicore__ inline void Copy(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                            const uint64_t mask[], const uint8_t repeatTime,
                            const CopyRepeatParams& repeatParams)   // mask 逐 bit

template <typename T, bool isSetMask = true>
__aicore__ inline void Copy(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                            const uint64_t mask, const uint8_t repeatTime,
                            const CopyRepeatParams& repeatParams)   // mask 连续
```

`CopyRepeatParams`（**注意与 §1.2 的 `DataCopyParams` 字段名完全不同**）：

| 字段 | 类型 | 范围 | 单位 |
|---|---|---|---|
| `dstStride` | `uint16_t` | [0, 65535] | DataBlock(32B) — **同一迭代内**相邻 DataBlock 步长 |
| `srcStride` | `uint16_t` | [0, 65535] | DataBlock(32B) |
| `dstRepeatSize` | `uint16_t` | [0, 4095] | DataBlock(32B) — **相邻迭代间**相同 DataBlock 步长 |
| `srcRepeatSize` | `uint16_t` | [0, 4095] | DataBlock(32B) |

A2 数据类型：`int16_t/uint16_t/half/bfloat16_t/int32_t/uint32_t/float`。

**这条路能做的事**：mask 逐 bit 选择"一个 repeat 内哪些元素被搬"，且**被选中的元素在 dst 侧紧密压缩**（官方示例：从 `[18,64]` 里搬 `[18,8]`，`mask=8, repeatTime=18, {dstStride=1, srcStride=1, dstRepeatSize=1, srcRepeatSize=8}`）。这是 A2 上**唯一**能做到"按条件压缩成连续段"的搬移原语（`GatherMask` 是计算侧的同类）。

**Copy 的 Counter 模式与通用 Counter 模式语义不同（官方特别提示）**：
- 通用 Counter 模式：mask = **整个矢量计算**参与计算的元素个数，迭代次数不生效。
- **Copy 高维切分的 Counter 模式：mask = 每次 Repeat 中处理的元素个数，迭代次数生效。**

### 1.4 单位速查（本次最该贴在显示器上的一张表）

| 参数 | 单位 | 出处 |
|---|---|---|
| `DataCopyParams.blockLen` | **DataBlock(32 B)** | §1.2 |
| `DataCopyParams.srcGap/dstGap` | **DataBlock(32 B)** | §1.2 |
| `DataCopyExtParams.blockLen` | **Byte(1 B)** | §1.1 |
| `DataCopyExtParams.srcStride`（GM 侧） | **Byte(1 B)** | §1.1 |
| `DataCopyExtParams.dstStride` | **DataBlock(32 B)** | §1.1 |
| `CopyRepeatParams.dstStride/srcStride` | **DataBlock(32 B)** | §1.3 |
| `CopyRepeatParams.dstRepeatSize/srcRepeatSize` | **DataBlock(32 B)** | §1.3 |
| `Gather.srcOffset` / `srcBaseOffset` | **Byte(1 B)** | §2.1 |
| `Gather.dstRepStride` | **DataBlock(32 B)** | §2.1 |
| `blkStride`（`dataBlockStride`） | **DataBlock(32 B)** | §5 |
| `repStride`（`repeatStride`） | **DataBlock(32 B)** | §5 |
| `leftPadding`/`rightPadding` | **元素个数** | §1.1 |

数据搬运的通用对齐约束（[总体约束说明](https://asc.gitcode.com/api/SIMD-API/basic_api/data_move_guide/overview/overall_constraints.html)）：

> "**DataBlock（32字节）是搬运操作的基本寻址粒度**，大部分搬运接口的 `blockLen` 参数均以 DataBlock 为单位计算。"

| 存储单元 | 对齐要求 |
|---|---|
| Global Memory | **1 字节**对齐 |
| UB | **32 字节**对齐 |
| L1 Buffer | 32 字节对齐 |
| L0A/L0B | 512 字节对齐 |
| L0C | 64 字节对齐 |

---

## §2 任意置换类：`Gather` / `Gatherb` / `GatherMask` / `Scatter`

目录结构（[离散与聚合](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/scatter_gather/scatter_gather.html)）只有三个成员：`Gather`、`Gatherb(ISASI)`、`Scatter(ISASI)`。**没有第四个。**

### 2.1 `Gather` —— A2 **支持**，能做 `dst[c] = src[p(c)]`

来源：[Gather](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/scatter_gather/Gather.html)

```cpp
// tensor 前 n 个数据计算
template <typename T>
__aicore__ inline void Gather(const LocalTensor<T>& dst,
                              const LocalTensor<T>& src,
                              const LocalTensor<uint32_t>& srcOffset,
                              const uint32_t srcBaseOffset,
                              const uint32_t count)

// tensor 高维切分：mask 逐 bit
template <typename T>
__aicore__ inline void Gather(const LocalTensor<T>& dst,
                              const LocalTensor<T>& src,
                              const LocalTensor<uint32_t>& srcOffset,
                              const uint32_t srcBaseOffset,
                              const uint64_t mask[],
                              const uint8_t repeatTime,
                              const uint16_t dstRepStride)

// tensor 高维切分：mask 连续
template <typename T>
__aicore__ inline void Gather(const LocalTensor<T>& dst,
                              const LocalTensor<T>& src,
                              const LocalTensor<uint32_t>& srcOffset,
                              const uint32_t srcBaseOffset,
                              const uint64_t mask,
                              const uint8_t repeatTime,
                              const uint16_t dstRepStride)
```

头文件：`"basic_api/kernel_operator_vec_gather_intf.h"`

**官方伪代码（这就是 `dst[c] = src[p(c)]` 的证明）**：

```python
def Gather(dst, src, srcOffset, srcBaseOffset, count):
    inputType = np.dtype("uint16")
    for i in range(count):
        dst[i] = src[(srcBaseOffset + srcOffset[i]) // inputType.itemsize]
```

**⇒ 是，`Gather` 就是任意置换（gather 形式）。偏移表给的是"字节偏移"，除以 `sizeof(T)` 得到元素下标。**

| 参数 | 说明 |
|---|---|
| `dst` | LocalTensor，TPosition ∈ VECIN/VECCALC/VECOUT，起始地址 **32 B 对齐** |
| `src` | 同上，**与 dst 同类型**；**不支持 src 与 dst 同地址** |
| `srcOffset` | `LocalTensor<uint32_t>`，**单位字节**；相对 `srcBaseOffset`；起始地址 32 B 对齐 |
| `srcBaseOffset` | 单位**字节**；必须按元素位宽对齐 |
| `dstRepStride` | 相邻迭代地址步长，单位 **DataBlock(32 B)** |
| `repeatTime` | **[0, 255]** |

**偏移表必须放 UB 吗？——是。** `srcOffset` 的类型是 `LocalTensor<uint32_t>`，TPosition 只能是 `VECIN/VECCALC/VECOUT`，即 **UB 内的张量**，不是标量、不是寄存器、不是 GM 指针。

**A2 载量（关键）**：
- 针对 A2/A3（及 Atlas 推理 AI Core）：**每次迭代完成 8 个 DataBlock 的数据收集**。float32 ⇒ **64 个元素/repeat**；`repeatTime ≤ 255` ⇒ **单条 `Gather` 最多 64×255 = 16320 个 float**。
- 160B 类 8 位操作数才是一次迭代 4 个 DataBlock（那是 950/200I-500，A2 不适用）。

**A2 偏移范围**：`不能超出 uint32_t 的范围`（**不是** 950/200I 的 `2^16-1 / 2^17-1` 窄限制 ⇒ **A2 上偏移表不需要 16 位精度妥协**）。
精度边界：偏移值需**按 `src` 元素类型位宽对齐**（float 必须 4 字节对齐），否则"程序没有崩溃报错，但数据发生错位"；偏移后不得超过 UB 大小。

**A2 数据类型**：`int16_t/uint16_t/half/bfloat16_t/int32_t/uint32_t/float`（**无 int8/uint8**，无 64 位）。
**`count`/`repeatTime` = 0 ⇒ NOP**（A2 官方明确）。

### 2.2 `GatherMask` —— A2 **支持**；它是**按位掩码压缩**，不是任意置换

来源：[GatherMask](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/compare_and_select/GatherMask.html)

```cpp
// 用户自定义模式（掩码来自 Tensor）
template <typename T, typename U, GatherMaskMode mode = defaultGatherMaskMode>
__aicore__ inline void GatherMask(const LocalTensor<T>& dst,
                                  const LocalTensor<T>& src0,
                                  const LocalTensor<U>& src1Pattern,
                                  const bool reduceMode,
                                  const uint32_t mask,
                                  const GatherMaskParams& gatherMaskParams,
                                  uint64_t& rsvdCnt)

// 内置固定模式（掩码来自 uint8_t 常量 1..7）
template <typename T, GatherMaskMode mode = defaultGatherMaskMode>
__aicore__ inline void GatherMask(const LocalTensor<T>& dst,
                                  const LocalTensor<T>& src0,
                                  const uint8_t src1Pattern,
                                  const bool reduceMode,
                                  const uint32_t mask,
                                  const GatherMaskParams& gatherMaskParams,
                                  uint64_t& rsvdCnt)
```

`GatherMaskParams`：`src0BlockStride`、`repeatTimes`、`src0RepeatStride`、`src1RepeatStride`（**全部单位 DataBlock**）。

**它到底能做什么**：以掩码位为 1/0 决定"选/不选"，把选中的元素**按原顺序压缩**写入 dst，并通过**输出参数 `rsvdCnt`** 回报筛后保留的元素个数。

**能不能表达任意置换？——不能（本质区别）。**
- `GatherMask`/`Copy`-mask：**保序压缩**（relative order preserved）+ 输出长度可变（`rsvdCnt`）。它回答的是"**留下哪些**"。
- `Gather`：**按偏移表重排**（顺序可任意打乱，长度固定）。它回答的是"**第 i 个位置取谁**"。
- 要表达任意置换，必须用 `Gather`。

内置固定模式取值（`src1Pattern ∈ [1,7]`，**A2 支持 1-7 全部**）：
```
1: 0101…0101  每个repeat取偶数索引元素
2: 1010…1010  每个repeat取奇数索引元素
3: 0001…0001  每四个元素取第 1 个
4: 0010…0010  每四个元素取第 2 个
5: 0100…0100  每四个元素取第 3 个
6: 1000…1000  每四个元素取第 4 个
7: 1111…1111  全取
```

`reduceMode`：`false` = Normal（每次 repeat 处理 **256 Bytes**，`mask` 无效建议设 0）；`true` = Counter（`mask` ∈ [1, 2^32−1]）。
**A2 只支持 Counter 配置方式一**（"每次 repeat 操作 mask 个元素，总量 = `repeatTimes × mask`"）；配置方式二（"总量 = mask"）**A2 不支持**。
A2 数据类型组合：`int16/uint16/half/bfloat16 ↔ uint16`、`int32/uint32/float ↔ uint32`。

### 2.3 `Scatter` —— **A2 不支持（已官方确认我们的怀疑）**

来源：[Scatter(ISASI)](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/scatter_gather/Scatter_ISASI.html)

产品支持情况原文：
> Ascend 950PR&950DT系列产品：**支持**
> Atlas A3系列产品：**不支持**
> **Atlas A2系列产品：不支持**
> Atlas 200I/500 A2推理产品：支持
> Atlas推理系列产品AI Core：支持
> Atlas训练系列产品：不支持

并且官方直接给了绕行指引：
> "该API不支持Atlas A2系列产品、Atlas A3系列产品，如果需要在上述AI处理器实现数据离散功能，建议参考 [Scatter兼容样例](https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/06_compatibility_guide/scatter) 进行适配。"

**⇒ 我们的怀疑成立：A2 上没有 `Scatter` 指令。** 而 `Scatter` 的语义（`dstOffset` 有重复值 ⇒ "行为是不可预期的"）也说明它本来就不是给"任意 scatter"用的。
（签名供参考，A2 不可用：）
```cpp
template <typename T>
__aicore__ inline void Scatter(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                               const LocalTensor<uint32_t>& dstOffset, const uint32_t dstBaseAddr,
                               const uint32_t count)
```

### 2.4 这三者有没有公开性能数据？

**查不到。** 已用 `keenable` 分别检索"Gather 性能 cycle 耗时 对比"、"ns/repeat"、"cycle/repeat"等，命中的全是：
- 官方 API 页（只有功能与约束，**无一个 cycle / ns / us 数字**）；
- CSDN 镜像/解析文章（转述签名，**无实测数据**）；
- 第三方镜像仓（[laojiahuo2003/ascend-agent 的 Gather.md](https://github.com/laojiahuo2003/ascend-agent/blob/main/data_vendor/ascendc-kernelgen-data/dataset/dataset/doc_data_9.1.0/ascendc_api_910_md/SIMD-API/%E5%9F%BA%E7%A1%80API/Memory%E7%9F%A2%E9%87%8F%E8%AE%A1%E7%AE%97/%E7%A6%BB%E6%95%A3%E4%B8%8E%E8%81%9A%E5%90%88/Gather.md)，同为文档复制，无数据）。

**结论：`Gather`/`GatherMask`/`Scatter` 三个接口的 ns/repeat、cycle/repeat 在官方与第三方都查不到。** 与 `ReduceRepeat`（有 172/242 官方 cycle）形成鲜明对比——**这就是为什么 §6 里归约能算、置换不能算。**

---

## §3 比较/选择类（替代 `if` 分支）

### 3.1 `Compare` —— 产出**按 bit 压缩的 uint8 张量**

来源：[Compare](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/compare_and_select/Compare.html)

```cpp
// 整个 Tensor 参与计算（运算符重载，最简洁）
dst = src0 < src1;   dst = src0 > src1;   dst = src0 <= src1;
dst = src0 >= src1;  dst = src0 == src1;  dst = src0 != src1;

// Tensor 前 n 个数据计算
template <typename T, typename U>
__aicore__ inline void Compare(const LocalTensor<U>& dst, const LocalTensor<T>& src0,
                               const LocalTensor<T>& src1, CMPMODE cmpMode, uint32_t count)

// Tensor 高维切分：mask 逐 bit
template <typename T, typename U, bool isSetMask = true>
__aicore__ inline void Compare(const LocalTensor<U>& dst, const LocalTensor<T>& src0,
                               const LocalTensor<T>& src1, CMPMODE cmpMode,
                               const uint64_t mask[], uint8_t repeatTime,
                               const BinaryRepeatParams& repeatParams)

// Tensor 高维切分：mask 连续
template <typename T, typename U, bool isSetMask = true>
__aicore__ inline void Compare(const LocalTensor<U>& dst, const LocalTensor<T>& src0,
                               const LocalTensor<T>& src1, CMPMODE cmpMode,
                               const uint64_t mask, uint8_t repeatTime,
                               const BinaryRepeatParams& repeatParams)
```

头文件：`"basic_api/kernel_operator_vec_cmpsel_intf.h"`
`CMPMODE`：`LT / GT / GE / EQ / NE / LE`

**`Compare` 产出什么？—— 官方原文**：
> "`dst` 用于存储比较结果，将 `dst` 中 **`uint8_t` 类型的数据按照 bit 位展开**，由左至右依次表征对应位置的 `src0` 和 `src1` 的比较结果，如果比较后的结果为真，则对应比特位为 1，否则为 0。"
> "`dst` 按照**小端顺序**排序成二进制结果。"

**⇒ 一位一个元素，打包进 `uint8_t`。`U` 只能是 `int8_t`/`uint8_t`。**

**位宽问题（修正我们原先的猜测）**：
- **掩码寄存器是 128 bit，不是 2048 bit**（[掩码](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/SIMD_compute/mask.html)原文："`mask` 存储在一个 **128bit** 的寄存器中…最多可以控制 128 个元素"）。
- 一条 repeat **处理 256 B 数据**；float32 即 64 元素 ⇒ **只用到掩码低 64 位**；half 即 128 元素 ⇒ 用满 128 位。
- **但 `Compare` 的输出张量是"1 bit/元素"打包后写回 UB**：64 个 float 的比较结果只占 **8 字节**（64 bit）。这与"256 B 掩码"无关——那 256 B 是**被比较的数据**，不是掩码。

**A2 数据类型（关键限制）**：
- `T`：**`half`（所有 CMPMODE 都支持）、`float`（所有 CMPMODE 都支持）、`int32_t`（只支持 `CMPMODE::EQ`）**。
- `U`：`int8_t`、`uint8_t`。
- **A2 上 `mask`/`mask[]` 是保留参数，设置无效**（`Compare` 页"mask/mask[]参数说明"原文："针对 Atlas A2 系列产品，保留参数，设置无效"）。

**A2 特有一条硬约束（会咬人）**：
> "使用 tensor 前 n 个数据参与计算的接口，设置 `count` 时，需要保证 **`count` 个元素所占空间 256 字节对齐**。未对齐部分元素不参与计算，仅完整对齐块有效。"（A2/A3）

⇒ **`count` 必须是 64 的倍数（float32）**，否则尾部被静默丢弃。这与我们 n=256 是 4×64=256 元素 ⇒ 恰好 4 个完整 256B 块，**天然对齐，安全**。

### 3.2 `Select` —— 两种数据源、三种模式

来源：[Select](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/compare_and_select/Select.html)

```cpp
// tensor 前 n 个数据计算：模式1（tensor ⊕ scalar）
template <typename T, typename U>
__aicore__ inline void Select(const LocalTensor<T>& dst, const LocalTensor<U>& selMask,
                              const LocalTensor<T>& src0, T src1,
                              SELMODE selMode, uint32_t count)

// tensor 前 n 个数据计算：模式0 / 模式2（tensor ⊕ tensor）
template <typename T, typename U>
__aicore__ inline void Select(const LocalTensor<T>& dst, const LocalTensor<U>& selMask,
                              const LocalTensor<T>& src0, const LocalTensor<T>& src1,
                              SELMODE selMode, uint32_t count)

// tensor 高维切分：mask 逐 bit（以模式0/2 为例）
template <typename T, typename U, bool isSetMask = true>
__aicore__ inline void Select(const LocalTensor<T>& dst, const LocalTensor<U>& selMask,
                              const LocalTensor<T>& src0, const LocalTensor<T>& src1,
                              SELMODE selMode, const uint64_t mask[],
                              uint8_t repeatTime, const BinaryRepeatParams& repeatParams)

// tensor 高维切分：mask 连续（以模式0/2 为例）
template <typename T, typename U, bool isSetMask = true>
__aicore__ inline void Select(const LocalTensor<T>& dst, const LocalTensor<U>& selMask,
                              const LocalTensor<T>& src0, const LocalTensor<T>& src1,
                              SELMODE selMode, const uint64_t mask,
                              uint8_t repeatTime, const BinaryRepeatParams& repeatParams)
```

**选择规则（官方原文）**：
> "当 `selMask` 的比特位是 **1** 时，从 **`src0`** 中选取；比特位是 **0** 时从 **`src1`** 选取。"

**三种模式**：

```cpp
enum class SELMODE : uint8_t {
  VSEL_CMPMASK_SPR = 0,        // 模式0：两个 tensor；selMask 有效位数 = 256/sizeof(T)，多轮迭代用同一 selMask
  VSEL_TENSOR_SCALAR_MODE,     // 模式1：1 tensor + 1 scalar；每轮迭代用 256/sizeof(T) 位，多轮**连续消耗** selMask
  VSEL_TENSOR_TENSOR_MODE,     // 模式2：两个 tensor；每轮迭代用 256/sizeof(T) 位，多轮**连续消耗** selMask
};
```

**A2 支持模式 0、1、2 全部**（官方："Atlas A2 系列产品，支持模式 0、1、2"）。
`T`：**A2 上 `Select` 只支持 `half` / `float`**。`U`：`uint8_t/uint16_t/uint32_t/uint64_t`。

**A2 上一个必须知道的 UB 占用**：
> "针对如下型号，对于**模式 1 和模式 2**，使用时需要预留 **8KB 的 UB 空间**，作为接口的临时数据存放区：Atlas A3 / **Atlas A2** / Atlas 推理 AI Core"

⇒ **模式0（吃 `Compare` 写出的掩码寄存器）不占这 8 KB；模式1/2 各占 8 KB。** 我们 UB 预算紧张（n=256 单核场景），这条直接决定选哪个模式。

### 3.3 能不能用 `Compare + Select` 替代 `if (x >= 0) y = ±1`？

**能，而且官方给的正是这个组合。** 依据：
- `Compare` 输出**体积为 1 bit/元素**的掩码张量（`uint8_t` 承载），它就是 `selMask` 的天然来源（`U` 支持 `uint8_t`，与 `Compare` 的 `U` 一致）。
- `Select` 的模式 1 是 **tensor ⊕ scalar**：`Select(dst, selMask, src0, 1.0f, VSEL_TENSOR_SCALAR_MODE, count)`。
- 官方 `Select` 示例里就有"**src1 传标量 0**"的写法：
  ```cpp
  AscendC::Select(dstLocal, maskLocal, src0Local, static_cast<float>(0),
                  AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, dataSize);
  ```
- 官方 `Compare` 示例明确演示了"整个 tensor 参与计算"的运算符重载写法 `dstLocal = src0Local < src1Local;`，且该路径要求 `src0`/`src1` **256 字节对齐**。

**⇒ `y = (x >= 0) ? +1 : -1` 的向量写法（两段，官方接口可组合）**：
```cpp
// 1) 造掩码：x >= 0  → 1 bit/元素
AscendC::Compare(maskLocal, xLocal, zeroLocal, AscendC::CMPMODE::GE, count); // 或 maskLocal = xLocal >= zeroLocal;
// 2) 选择：位=1 取 +1（src0），位=0 取 -1（src1）
AscendC::Select(yLocal, maskLocal, posOneLocal, negOneLocal,
                AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
// 或模式1：src1 只能是标量，所以 ±1 二选一需两次 Select / 或用 Select 模式2 两个 tensor
```
> ⚠️ **模式1 的 `src1` 是标量 `T`，两个分支值（+1 与 −1）不能同时为标量** ⇒ 要一次搞定 `±1` 必须用**模式2（两个 tensor）**或"先用 `Compare` 造 ±1 再用 `Muls`"。官方**没有**直接给出 `±1` 的现成示例，这条是**由签名与 `selMask` 语义推得的组合**，属§8 未证实项。

### 3.4 cycle 成本

- 官方明确给出 **4 种 mask 型接口各花 1 cycle**（这是我们的已知；官方文档在 `mask.html` 中说"Vector 计算单元**每拍**从每个 bank group 读/写一行"，可解释"1 cycle"的物理来源，但**没有逐接口的 cycle 表**）。
- 官方**唯一**明确的两两比值是：**"`ReduceRepeat` 等归约指令的延迟时间约为 `Add` 指令的 2-5 倍"**（见 §4）。**`Compare`/`Select` 各自的 cycle 数，官方与第三方均查不到。**

---

## §4 归约/扫描类

### 4.1 接口清单（[归约计算概述](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/reduction_compute/Introduction.html)）

| 接口 | 功能 | 输出长度 |
|---|---|---|
| `ReduceDataBlock` | 每个 DataBlock 内求和/最大/最小 | 1 element / DataBlock |
| `ReduceRepeat` | 每个 repeat 内求和/最大/最小（最值可带索引） | 求和：1/ repeat；最值：1 (+1 index) / repeat |
| `ReducePairElem` | 相邻两元素求和 | 1 element / pair |
| `ReduceSum` | **所有**输入求和 | 1 element |
| `ReduceMax` / `ReduceMin` | 全体最值（可带索引） | 1 element (+index) |
| `GetReduceRepeatSumSpr(ISASI)` | 取 `ReduceSum` 的结果 | 1 element |
| `GetReduceRepeatMaxMinSpr(ISASI)` | 取 `ReduceRepeat<MAX/MIN>` 的每 repeat 最值+索引 | 1 + 1 |

**没有 `WholeReduceSum`，没有 `PairReduce`（叫 `ReducePairElem`），没有 `RepeatReduce`（叫 `ReduceRepeat`）。**
第三方佐证命名沿革（[hwcomputing/CSDN：WholeReduceSum 高阶 API 详解](https://hwcomputing.csdn.net/aa0bcf648977663a5de1949.html)）：
> "CANN 9.1.0 起归约基础 API 重命名，**`WholeReduceSum`→`ReduceRepeat<SUM>`、`BlockReduceSum`→`ReduceDataBlock<SUM>`**，老版本仍用旧名。"

### 4.2 `ReduceSum` 签名（A2：half/float）

来源：[ReduceSum](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/reduction_compute/ReduceSum.html)

```cpp
// 前 n 个数据
template <typename T, bool isSetMask = true>
__aicore__ inline void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                                 const LocalTensor<T>& sharedTmpBuffer, const int32_t count)

// 高维切分：mask 逐 bit
template <typename T>
__aicore__ inline void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                                 const LocalTensor<T>& sharedTmpBuffer, const uint64_t mask[],
                                 const int32_t repeatTime, const int32_t srcRepStride)

// 高维切分：mask 连续
template <typename T>
__aicore__ inline void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                                 const LocalTensor<T>& sharedTmpBuffer, const int32_t mask,
                                 const int32_t repeatTime, const int32_t srcRepStride)
```

头文件：`"basic_api/kernel_operator_vec_reduce_intf.h"`
`repeatTime`：**"可以支持更大的取值范围，保证不超过 `int32_t` 的最大值即可"**（不受 255 限制！与普通矢量指令不同）。

**累加方式（A2）——与我们观察到的 pairwise tree 完全对上**：
> "**方式一：同一 repeat 内采用二叉树累加，不同 repeat 的结果按顺序累加。**
> 方式二：同一 repeat 内二叉树累加，不同 repeat 结果也按二叉树累加。
> 方式三：不同 repeat 间通过向量加法合并为一个 repeat，repeat 内二叉树累加。"
> "Atlas A2：**`tensor 前 n 个数据计算接口`采用方式一**，`tensor 高维切分计算接口`采用方式二。"

**官方对 `ReduceSum` 性能的定性（很重要，直接支持"别用 ReduceSum"）**：
> "该接口内部**通过软件仿真实现**，性能可能不及硬件指令实现的 `ReduceDataBlock` 和 `ReduceRepeat` 接口，**不推荐对性能敏感的场景使用**。"

### 4.3 **官方 cycle 数（这是本次最硬的收获）**

来源：[选择低延迟指令，优化归约操作性能](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/low_latency_instruction.html)（官方性能优化最佳实践，【优先级】高）

> "根据**单指令性能测试数据**（开发者可以自行测试）分析，**`ReduceRepeat` 等归约指令的延迟时间约为 `Add` 指令的 2-5 倍**。"

> "由于 `ReduceSum` 接口是由多种指令组合实现，通常来说，数据量较大、循环次数较多的场景，**二分累加方案性能 > `ReduceRepeat` 单指令操作性能 > `ReduceSum` 接口性能**。"

**【性能数据】表A —— 输入 shape=30000，float，单位 cycle，用 `GetSystemCycle` 采集：**

| 二分累加方案 | `ReduceRepeat` 单指令操作 |
|---|---|
| **172** | **242** |

⇒ **我们先前"反推"的 172 / 242 是官方原值，不是推算。`ReduceSum` 接口本身比 242 更慢（官方定性，无具体数）。**

**【性能数据】表B —— 输入 shape=256，float（循环 100 次的时间总和）：**

| 两次 `ReduceRepeat` | 三次 `ReduceDataBlock` | **一次 `ReduceDataBlock` + 一次 `ReduceRepeat`** |
|---|---|---|
| **13 us** | **13.94 us** | **8.44 us** |

> 官方结论原文："通过分析单指令性能数据可知：**一次 `ReduceDataBlock` 操作加一次 `ReduceRepeat` 操作性能优于两次 `ReduceRepeat`，同时也优于三次 `ReduceDataBlock` 的方案。**"

**⇒ 对我们直接可用：n=256 的归约，从"两次 `ReduceRepeat`（13.00 us/100次）"换成"一次 `ReduceDataBlock` + 一次 `ReduceRepeat`（8.44 us/100次）" = 1.54× 提速，**官方实测**，零算法改动。**
配套的选型规则（[概述](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/reduction_compute/Introduction.html)）：
- `ReduceDataBlock` 优势场景：`float` 类型（比 `ReduceRepeat` 更高理论并行度）；`half` 且数据 ≤ 一个 DataBlock。
- `ReduceRepeat` 优势场景：需要**最值索引**；`half` 且数据 > 一个 DataBlock。
- `ReducePairElem`：`half` 时理论并行度最高，用于"数据量大、需多次 `ReduceDataBlock`/`ReduceRepeat`"时做**初步归约**。
- 官方给的现成手法："当数据长度为 2K 时，可以先进行一次 `ReduceRepeat` 归约得到长度为 16（32 字节），再进行一次 `ReduceDataBlock`。此时一次 `ReduceRepeat` + 一次 `ReduceDataBlock` 耗时比两次 `ReduceRepeat` 短。"

老版 API 的同向结论（旁证，[hiascend CANN 8.0 Best Practices](https://hiascend.com/document/detail/en/canncommercial/800/opdevg/ascendcbestP/atlas_ascendc_best_practices_10_0031.html)）：
> "using `WholeReduceSum` improves the accumulation efficiency, but leads to **slower single-instruction execution speed** than `BlockReduceSum`."

### 4.4 `CumSum`（前缀和）存在吗？—— 存在，但**不在 SIMD 基础 API**

- 在 `memory_vector_compute/` 的 17 个子目录（`Vector_logical_arch / SIMD_compute / basic_arithmetic / logical_compute / composite_compute / compare_and_select / type_conversion / type_conversion_aux_config / reduction_compute / reduction_compute_aux_config / data_layout_conversion / data_padding / sort_and_merge_ISASI / scatter_gather / mask_operations / data_rearrange_ISASI / data_move / data_move_aux_config`）中，**没有任何 CumSum 条目**（[Memory矢量计算索引](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/memory_vector_compute.html)、[归约计算索引](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/reduction_compute/reduction_compute.html)）。
- `CumSum` 只作为 **Math Library 高阶 API** 存在：[CumSum（CANN 8.0 commercial，EN）](https://hiascend.com/document/detail/en/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_0605.html)、配套的 [GetCumSumMaxMinTmpSize](https://hiascend.com/document/detail/en/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_0606.html)。
  - 语义（官方摘要）：沿第一轴处理，第一行不变，后续行累加；`([[0,1,2],[3,4,5]]) → ([[0,1,2],[3,5,7]])`。
  - **需要 workspace / `sharedTmpBuffer` 临时空间**，且 tiling 侧要调 `GetCumSumMaxMinTmpSize` 预留。
- **⇒ 把"散落的选择"变"连续段"，A2 上可用的原语不是 `CumSum`，而是 §2.2 的 `GatherMask`（输出 `rsvdCnt` 计数）或 §1.3 的 `Copy`-mask（掩码压缩）。** `CumSum` 要走高阶 API，会带来额外 tmp buffer 与调度开销。

### 4.5 `Sqrt` / `Rsqrt` / `Reciprocal` / `Div` / `Exp` / `Ln`

索引：[基础算术](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/basic_arithmetic/basic_arithmetic.html) —— 成员为
`Exp, Ln, Abs, Reciprocal, Sqrt, Rsqrt, Relu, Neg, Add, Sub, Mul, Div, Max, Min, BilinearInterpolation, Prelu, Mull, Adds, Adds(灵活标量位置), Muls, Muls(灵活标量位置), Maxs, Maxs(灵活标量位置), Mins, Mins(灵活标量位置), Subs, Divs, LeakyRelu`
**⇒ 没有 `Log`（只有 `Ln`，自然对数），没有 `Log10`/`Pow`/`Exp2`。**

#### `Sqrt`（单目，`"basic_api/kernel_operator_vec_unary_intf.h"`）
来源：[Sqrt](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/basic_arithmetic/Sqrt.html)
```cpp
template <typename T>
__aicore__ inline void Sqrt(const LocalTensor<T>& dst, const LocalTensor<T>& src, const int32_t& count)

template <typename T, bool isSetMask = true>
__aicore__ inline void Sqrt(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                            uint64_t mask, const uint8_t repeatTime,
                            const UnaryRepeatParams& repeatParams)          // mask 连续
template <typename T, bool isSetMask = true>
__aicore__ inline void Sqrt(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                            uint64_t mask[], const uint8_t repeatTime,
                            const UnaryRepeatParams& repeatParams)          // mask 逐 bit
```
- **A2 支持（不含 config 的原型）**；含 `SqrtConfig` 的原型**仅 950PR/950DT，A2 不支持**。
- `T`：**仅 `half`、`float`**。
- 精度：`INTRINSIC` 默认算法，`--cce-ftz`（默认 **true**）控制 subnormal ⇒ **A2 默认 FTZ = true，subnormal 结果被清零**。
- **❗数值红线（官方原文）**："**如果 `src` 中的数值为非正数，可能会产生未知结果。**"
  ⇒ 我们 secular 方程里若对可能为负的量直接 `Sqrt`，A2 上是**未定义行为**，不是 NaN。必须先用 `Maxs`（`dst = max(src, 0)`）夹一下，或改用 `Rsqrt`+取倒数并自行处理符号。

#### `Div`（双目，`"basic_api/kernel_operator_vec_binary_intf.h"`）
来源：[Div](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/basic_arithmetic/Div.html)
```cpp
dst = src0 / src1;                       // 整个 tensor（运算符重载，最简洁）

template <typename T>                    // 不传 config（A2 走这条）
__aicore__ inline void Div(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                           const LocalTensor<T>& src1, const int32_t& count)

template <typename T, bool isSetMask = true>
__aicore__ inline void Div(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                           const LocalTensor<T>& src1, uint64_t mask,
                           const uint8_t repeatTime, const BinaryRepeatParams& repeatParams)
```
- `T`（A2）：**仅 `half`、`float`**。
- **`Div` 对 ±0 / subnormal 的行为**：含 `DivConfig` 的原型**仅 950PR/950DT，A2 不支持**，因此 A2 上**无法选择算法**，只能是 `DivAlgo::INTRINSIC` 等价行为：
  > "`DivAlgo::INTRINSIC`：默认算法，最大精度误差为 **1ulp**。对于 half、float 类型，**Subnormal 处理受编译选项 `--cce-ftz` 控制（默认值为 true）**。"
  ⇒ **A2 默认 `--cce-ftz=true` ⇒ FTZ 模式：结果为 subnormal 时直接清零。** 若我们依赖 subnormal 表达割线迭代里的小步长，会被静默清 0。
- **除数恰为 ±0 时的输出，官方文档未给明文（只给了 FTZ 与 1ulp），见 §8。**

#### `Rsqrt` / `Reciprocal` / `Exp` / `Ln`
- 均在同目录、同一"单目"签名族（`kernel_operator_vec_unary_intf.h`），`count` 型 + mask 连续型 + mask 逐 bit 型三件套，与 `Sqrt` 完全同构。**本次未逐页抓取 `Rsqrt.html` / `Reciprocal.html` / `Exp.html` / `Ln.html` 的正文，故不对其精度数字做断言**（见 §8）。
- `Adds` / `Muls` 的完整签名（官方原文，用于 §7"逐元素算术"）见 [掩码·接口通用参数说明](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/SIMD_compute/mask.html)：
```cpp
template <typename T, bool isSetMask = true>
__aicore__ inline void Adds(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                            const T& scalarValue, const int32_t& count)
template <typename T, bool isSetMask = true>
__aicore__ inline void Adds(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                            const T& scalarValue, uint64_t mask,
                            const uint8_t repeatTime, const UnaryRepeatParams& repeatParams)
template <typename T, bool isSetMask = true>
__aicore__ inline void Adds(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                            const T& scalarValue, uint64_t mask[],
                            const uint8_t repeatTime, const UnaryRepeatParams& repeatParams)
```
- `Axpy`（`dst = scalar*src0 + src1`，即 `dst = a*x + b` 的一步写法）在 `composite_compute` 目录下，本次未抓正文 ⇒ 见 §8。

---

## §5 循环结构（最容易被忽略的一节）

来源：[高维切分](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/SIMD_compute/high_dim_split.html)、[掩码](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/SIMD_compute/mask.html)

### 5.1 一条向量指令处理多少元素？

> "Vector 计算单元**每个迭代会从 UB 中取出 8 个 DataBlock**（每个 DataBlock 数据块内部地址连续，长度为 **32 Byte**）进行计算，并写入对应的 8 个 DataBlock 中。"

- **1 repeat = 8 × 32 B = 256 B**（这条在文档中反复出现："每次读取连续的 256 Bytes 数据进行计算"）。
- float32：**64 个元素 / repeat**。half：128 个。int8：256 个。
- `repeatTime = 2` ⇒ `2 × 8 × 32 B = 512 B`；"如果数据类型为 half，则计算了 **256** 个元素"。
- ⇒ **"`RepeatTimes × 64`" 只对 float32 成立；通用式是 `repeat × 256 B / sizeof(T)`。**

### 5.2 `RepeatTimes` 上限

> "**由于硬件限制，`repeatTime` 不能超过 255。**"

- 普通矢量指令 / 高维切分：`repeatTime ∈ [0, 255]`。
- `Gather`/`Scatter`：`repeatTime ∈ [0, 255]`。
- **例外**：`ReduceSum.repeatTime` 可超 255 —— "与高维切分中不同的是，`repeatTime` 可以支持更大的取值范围，保证不超过 `int32_t` 的最大值即可"。
- ⇒ **单条普通向量指令一次最多覆盖 `255 × 256 B = 65280 B`（float = 16320 个元素）。超过就必须外层 `for`。**

### 5.3 `blkStride` / `repStride` 的语义与单位

| 名称（通用） | 各接口里的别名 | 语义 | **单位** |
|---|---|---|---|
| `dataBlockStride` | 单目：`dstBlkStride`/`srcBlkStride`；双目：`dstBlkStride`/`src0BlkStride`/`src1BlkStride` | **单次迭代内**不同 DataBlock 之间的地址步长 | **DataBlock(32 B)** |
| `repeatStride` | `dstRepStride`/`srcRepStride` 等 | **相邻迭代间**相同 DataBlock 的地址步长 | **DataBlock(32 B)** |

官方取值语义：
- `dataBlockStride = 1` ⇒ 同一迭代内 8 个 DataBlock 连续处理。
- `dataBlockStride > 1` ⇒ 同一迭代内 DataBlock 之间出现间隔。
- **`dstBlkStride` 不支持设为 0**（"若设置成 0 可能产生未定义行为"）。
- **`srcBlkStride = 0` ⇒ 源操作数始终复用第一个 DataBlock**（这是"广播一个块"的免费手法）。
- `repeatStride = 8` ⇒ 相邻迭代紧接（连续计算）；`> 8` ⇒ 迭代间出现间隔；**`= 0` ⇒ 对首个 8 DataBlock 反复读取计算**（广播）；`0 < repStride < 8` ⇒ 迭代间**部分数据被重复读取和计算**。

### 5.4 官方"把标量循环改写成 Repeat"的教程

**有，而且是"高优先级"条目。** 最直接的一篇：

[高效的使用搬运API](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/efficient_transfer_api.html) —— 官方原文：
> "在使用搬运 API 时，应该尽可能地通过配置搬运控制参数实现连续搬运或者固定间隔搬运，**避免使用 for 循环，二者效率差距极大**。如下图示例，图片的每一行为 16 KB，需要从每一行中搬运前 2 KB，针对这种场景，**使用 for 循环遍历每行，每次仅能搬运 2 KB**。若直接配置 `DataCopyParams` 参数（包含 `srcStride`/`dstStride`/`blockLen`/`blockCount`），则可以达到一次搬完的效果，**每次搬运 32 KB**。"

官方【反例】/【正例】正是"逐行 for 循环" vs "一次 `DataCopyParams`"：
```cpp
// 【反例】16 次 for，每次 2 KB
for (int i = 0; i < imgHeight; i++) {
    DataCopy(tensorIn[i * copyWidth], tensorGM[i * imgWidth], copyWidth);
}
// 【正例】一次搬完 32 KB
DataCopyParams copyParams;
copyParams.blockCount = imgHeight;                  // 16
copyParams.blockLen   = copyWidth / 8;              // 单位 DataBlock(32B)，每块 8 个 float
copyParams.srcStride  = (imgWidth - copyWidth) / 8; // 单位 DataBlock
copyParams.dstStride  = 0;                          // 连续写
DataCopy(tensorGM, tensorIn, copyParams);
```
> **这就是我们 `w607:7513-7539` 那个范本在官方文档里的原型：`blockCount`（行数）+ `blockLen`（行内宽度，DataBlock 计）+ 双侧 stride（行跨距，DataBlock 计）。三方完全对齐。**

另一篇官方技术文章（昇腾社区）：
[Ascend C算子性能优化实用技巧03——搬运优化](https://hiascend.com/developer/techArticles/20240906-1)：
> "使用搬运API时，应该尽可能地使用API的 `srcStride`/`dstStride`/`blockLen`/`blockCount` 等参数实现连续搬运或者固定间隔搬运，而不是使用 for 循环，**二者效率差距极大**。"

### 5.5 `asc.gitcode.com` 官方教程的"性能优化最佳实践"章节 —— **逐条列出**

章节根：[SIMD算子性能优化](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/simd_operator_optimization.html)
总览表：[优化建议总览表](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/optimization_summary.html)

**表1 性能优化建议总览表（原文条目，逐条抄录）**

| 分类 | 优化建议（条目） |
|---|---|
| **Tiling策略** | ① 核间负载均衡 |
| **头尾开销优化** | ② 设置合适的核数和算子核函数（Kernel）类型 ③ 限制 TilingData 结构大小 ④ 避免 TPipe 在对象内创建和初始化 ⑤ 核函数（Kernel）内删除 Workspace 相关冗余操作 ⑥ 设置 DCI 编译选项来减少算子尾开销 |
| **流水编排** | ⑦ 开启 Double Buffer ⑧ 启用 Iterate 或 IterateAll 异步接口避免 AIC/AIV 同步依赖 |
| **内存访问** | ⑨ **尽量一次搬运较大的数据块** ⑩ **GM 地址尽量 512B 对齐** ⑪ **高效的使用搬运API** ⑫ **非对齐场景减少无效数据的搬运** ⑬ **非连续搬运场景减少搬运次数** ⑭ **避免同地址访问** ⑮ 设置合理的 L2 CacheMode ⑯ 算子与高阶API共享临时 Buffer ⑰ 纯搬运类算子 VECIN 和 VECOUT 建议复用 ⑱ 通过缩减 Tensor ShapeInfo 维度，优化栈空间 ⑲ **避免 UB 的 bank 冲突**（分 2201 与 3510 两版） ⑳ L2 Cache 切分 |
| **矢量计算** | ㉑ 通过 UB 融合实现连续 vector 计算 ㉒ Vector 算子灵活运用 Counter 模式 ㉓ 选择低延迟指令，优化归约操作性能 ㉔ **VF 性能优化** → ㉔a VF 循环优化 / ㉔b 指令双发优化 / ㉔c 连续非对齐场景优化 / ㉔d VF 融合优化 ㉕ 基于全局掩码复用的计算性能优化 |
| **矩阵计算** | ㉖ 使用 hifloat8_t 实现 Matmul 性能优化 ㉗ 通过 BT Buffer 实现高效的 bias 计算 ㉘ 通过 FP Buffer 存放量化参数实现高效随路量化 ㉙ 通过 L0C Buffer 数据暂存实现高效的矩阵乘结果累加 ㉚ 较小矩阵长驻 L1 Buffer，仅分次搬运较大矩阵 ㉛ Matmul 开启 AtomicAdd 选项 |

> 对我们 n=256 单核、82% 时间在 D&C 的场景，**真正相关的只有 ⑨ ⑪ ⑫ ⑬ ⑲ ㉒ ㉓ ㉕** 八条（㉔ VF 系列仅 950 系列适用）。① ② ⑦ ⑧ ㉖–㉛ 与"加核/矩阵乘"有关，**在单核且无 matmul 的路径上无收益**。

### 5.6 **A2（架构 2201）UB bank 冲突 —— 这条能解释"逐元素循环为什么慢"**

来源：[避免bank冲突（NPU架构版本2201）](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html)（【优先级】高；适用 **Atlas A3 / Atlas A2**）

官方结构原文：
> "UB 总大小为 **192K**，划分为 **48 个 bank**。每个 bank 由 **128 行**组成，每行长度为 **32B**。这 48 个 bank 进一步组织为 **16 个 bank group**，每个 bank group 包含 **3 个 bank**（例如 bank15、bank31 和 bank47 组成一个 bank group）。"
> "**Vector 计算单元每拍（一个指令周期）能够从每个 bank group 中读取或写入一行数据。** 如果同一个 API 中的多个操作试图同时访问同一个 bank 或 bank group，Vector 计算单元无法在同一个周期内处理所有请求，导致这些请求排队等待。"

**8× 惩罚的官方数字（表2 写写冲突 / 表4 读读冲突，`blk_stride` 是变量）**：

| `dst`/`src` 起始 | `blk_stride` | 结论 |
|---|---|---|
| `0x1FE00` | **16** | 8 个 DataBlock 全在同一 bank group ⇒ **全部冲突，8 拍完成一个 Repeat** |
| `0x1FE00` | **8** | block0 与 block2 同组 ⇒ 部分冲突，**4 拍完成一个 Repeat** |
| 常规 | 1（默认） | 无冲突 ⇒ **1 拍** |

**⇒ 这是本次检索对"标量/含跨距循环慢"最有解释力的一条**：**同样的 256 B 搬运，仅因 8 个 DataBlock 的落址，单条指令可能是 1 拍，也可能是 8 拍——8× 差距，与数据量无关。** 我们 `w607` 范本用"双侧行跨距"，行距若不是 8 或 16 的对手数，就正好踩在这里。

官方两种化解手法：
1. **优化计算逻辑**：把"跳读，连续写"改成"**连续读，跳写**"（transpose 例：`srcBlkStride=16, dstBlkStride=1` → 改为 `srcBlkStride=1, dstBlkStride=8`，循环从 16 次降到 8 次）。
2. **优化地址分配**：**多申请 256 B（一行 UB）+ 把步长从 144 改成 145**，让 8 个 DataBlock 分散到不同 bank group，"单条 Copy 从一拍拉长为八拍" → "在**一拍内完成**"。
   官方代码：
   ```cpp
   AscendC::LocalTensor<half> nz(AscendC::TPosition::VECOUT, 2*144*128*sizeof(half), 145*128); // 多申请256字节
   AscendC::CopyRepeatParams copyParams;
   copyParams.dstStride = 145;   // 原 144，+1 即错开 bank group
   copyParams.srcStride = 1;
   ```
3. 观测手段：官方点名 "**通过 msOpProf 工具可以进行资源冲突占比的相关性能数据采集**"。

---

## §6 实测数据（含"查不到"的诚实清单）

### 6.1 官方"标量 vs 向量"对比数据

| 命题 | 官方数据 | 出处 |
|---|---|---|
| 归约：`ReduceRepeat` vs `ReduceSum` | `ReduceSum` "性能可能不及"硬件指令；大数据场景 二分累加 > `ReduceRepeat` > `ReduceSum`（**定性**） | [归约概述](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/reduction_compute/Introduction.html)、[low_latency](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/low_latency_instruction.html) |
| 归约指令 vs `Add` 指令 | **归约指令延迟 ≈ `Add` 的 2–5 倍** | 同上 |
| 二分累加 vs `ReduceRepeat`（30000 float） | **172 cycle vs 242 cycle** | 同上 |
| 256 float 三种归约方案 | **13 us / 13.94 us / 8.44 us**（100 次循环总和） | 同上 |
| for 循环搬 vs 参数化搬 | **每次 2 KB（16 次）vs 每次 32 KB（1 次）**；"二者效率差距极大" | [efficient_transfer_api](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/efficient_transfer_api.html) |
| 单次搬移量与带宽 | 官方图给出 UB→GM、GM→UB 两条"实际占用带宽 vs 单次搬运数据量"曲线；正文："**单次搬运数据长度 16 KB 以上时，通常能较好地发挥出带宽的最佳性能**" | [尽量一次搬运较大的数据块](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/transfer_larger_data_blocks.html) |
| 跨距/bank 冲突 | **同一 repeat 内 8 个 DataBlock 同 bank group ⇒ 8 拍；错开 ⇒ 1 拍（8×）** | [bank冲突 2201](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html) |

**⚠️ 注意：以上全是"接口 vs 接口"或"搬移方式 vs 搬移方式"的对比。官方没有任何一条把"标量逐元素 for 循环"与"向量指令"放在同一张表里给出倍数。**

### 6.2 `GetValue` / `SetValue`（UB 标量访问）的 cycle 数

**查不到。** 我们的反推值 **21 cycles @ 1.78 GHz ≈ 11.8 ns** 在官方与第三方**均无任何对应数字**——既没有 21，也没有 11.8 ns，也没有任何 "UB 标量访问 = N cycles" 的表。
已检索：`GetValue SetValue Scalar 标量 读写 UB 慢 cycle 性能 建议`（keenable）、以及 `asc.gitcode.com` 搬运/矢量的全部 performance 页。命中的只有"逐条核对 API 使用"式的社区清单（不含量化数据），与 `Reading/Writing Data by the Scalar Unit`（下文）这类**原理页（无 cycle）**。

### 6.3 GM 标量访问（`__gm__ float*` 直接下标）的 cycle 数

**查不到具体 cycle。** 但找到两条**机理层面**的官方/准官方线索：
1. `Scalar Unit` 的存储可达性（[CANN 8.5 Programming Guide: Reading/Writing Data by the Scalar Unit](https://hiascend.com/document/detail/en/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_00031.html)，摘要级）：
   > "The Scalar Unit in the AI Core performs scalar computation and controls the program flow… the Scalar Unit supports read and write operations **only on the global memory and Unified Buffer**, but does not support the access to other [buffers]."
2. **标量读写 GM 会经 DCache**，由此带来核间一致性代价（[gm_by_dcache 样例解析](https://blog.csdn.net/gitblog_00815/article/details/163385871)，第三方）：
   > "Scalar 单元对 Global Memory（GM）的普通读写并不直接落到 GM，而是先经过每个 AI Core 内部的 Data Cache（DCache），由此产生核间 Cache 一致性问题。"

⇒ **机理上可确认"GM 标量访问 = 过 DCache + 可能的 32 B 扇区拉取"，但官方未给 cycle 数。**

### 6.4 32 B 扇区放大（每次 4 B 读拉 32 B）官方有说明吗？

**查不到对"标量 4 B 读 → 32 B 扇区"的直接表述。**
但**同构的、有官方原文明文的邻接事实**：
- "**DataBlock（32 字节）是搬运操作的基本寻址粒度**"（[总体约束](https://asc.gitcode.com/api/SIMD-API/basic_api/data_move_guide/overview/overall_constraints.html)）。
- 普通 `DataCopy` 以 32 B 为最小搬运粒度，非 32 B 对齐的数据"无法直接高效搬运"（第三方解析 [CSDN：DataCopyPad 实战](https://blog.csdn.net/gitblog_00234/article/details/162690365]）："从源码注释看，`DataCopy` 以 32 字节为单位，而 `DataCopyPad` 以 1 字节为单位"）。
- GM 地址对齐建议做到 **512 B**（官方条目 ⑩）。
⇒ **"32 B 是基本粒度"是官方的；"标量 4 B 读被放大成 32 B 事务"这一步官方没有写死，属推断，进 §8。**

### 6.5 "标量访问比向量访问慢 N 倍"的公开表述

**查不到。** 已用 `昇腾 标量 逐元素 循环 访问 GM 慢 向量化 加速比 倍 优化 案例` 检索（keenable），命中的是通用 HPC/CPU 向量化教材（如《现代CPU上的性能分析与优化》9-4 向量化）、NumPy 科普、以及昇腾生态的泛论文章，**没有一条给出"昇腾上标量比向量慢 N 倍"的官方或可复现第三方数字**。

**唯一可用的官方等价替代**：`efficient_transfer_api` 的 **2 KB vs 32 KB / "效率差距极大"**，以及 bank 冲突的 **8 拍 vs 1 拍**。这两条都是**同一语句内的量化对比**，可以作为我们论证的支点，但**不能冒充成"标量 vs 向量"的倍数**。

---

## §7 八种形态 → 接口对照表

> 前提：A2（2201），数据已在 UB（或可用 `DataCopyPad` 搬入），float32，`n=256` ⇒ 单条 repeat 覆盖 64 元素 ⇒ **4 个 repeat 覆盖整行**（`repeatTime=4`，`repStride=8`）。

| # | 形态 | 该用什么 | 官方签名（简化） | 关键限制（A2） | 性能数据 |
|---|---|---|---|---|---|
| 1 | **逐元素 copy（同布局）** `dst[i]=src[i]` | `DataCopy(dst,src,count)`（连续）/`DataCopy`+`DataCopyParams` | `DataCopy(dst, src, count)`；或 `DataCopy(dst,src,repeatParams)` | UB→UB 地址须 **32 B 对齐**；`blockLen` 单位 **DataBlock**；`blockCount` ≤ 4095 | 无逐接口 cycle；搬移侧有"≥16 KB 才达峰带宽"（§6.1） |
| 2 | **逐元素 copy（换行距）** `dst[r*p2+c]=src[r*p1+c]` | **`DataCopyPad`（GM↔UB）** 或 **`DataCopy`+`DataCopyParams`（UB↔UB）** | GM→UB：`DataCopyPad(dst,src,DataCopyExtParams{blockCount,blockLen(B),srcStride(B),dstStride(DB),rsv},padParams)`；UB→UB：`DataCopy(dst,src,DataCopyParams{blockCount,blockLen(DB),srcGap(DB),dstGap(DB)})` | **单位混用**（§1.4）；A2 无负 stride；`blockLen` 须 `sizeof(T)` 整倍；**注意 bank 冲突：行距取 8/16 的对手数会 8× 变慢** | ✅ **官方：for 循环 2 KB/次 vs 参数化 32 KB/次，"效率差距极大"**；✅ bank 冲突 8 拍 vs 1 拍 |
| 3 | **逐元素带索引（任意置换）** `dst[c]=src[p[c]]` | **`Gather`**（唯一能表达任意置换的）；若只是"保序筛选"用 `GatherMask` 或 `Copy`-mask | `Gather(dst, src, srcOffset, srcBaseOffset, count)` | `srcOffset` 必须是 **UB 内 `LocalTensor<uint32_t>`**，**单位字节**；**src/dst 不得同址**；A2 每 repeat **8 DataBlock = 64 float**；`repeatTime ≤ 255`；A2 偏移范围 = 整个 `uint32_t`，但须按元素位宽对齐 | ❌ **查不到（官方+第三方均无）** |
| 4 | **逐元素算术** `dst[i]=a*src[i]+b` | `Muls`（a）+ `Adds`（b），两步；或 `Axpy`（`dst=a*src0+src1`，一步） | `Muls(dst,src,a,count)`、`Adds(dst,src,b,count)`（见 §4.5）；`Axpy` 在 `composite_compute`，**本次未抓正文** | 均支持 `count` 型 / mask 连续 / mask 逐 bit；A2 默认 `--cce-ftz=true`（subnormal 清 0） | 无逐接口 cycle；**归约指令 ≈ Add 的 2–5 倍** ⇒ 反证 `Add/Adds/Muls` 属最便宜一档 |
| 5 | **逐元素条件** `dst[i]=(src[i]>=0)?1:-1` | **`Compare` → `Select`（模式 2）** | `Compare(mask, x, zero, CMPMODE::GE, count)` 然后 `Select(dst, mask, posOne, negOne, SELMODE::VSEL_TENSOR_TENSOR_MODE, count)` | `Compare` 的 `T` 在 A2 **仅 half/float**（int32 只能 EQ）；`count` 占空间须 **256 B 对齐**（float ⇒ 64 的倍数，n=256 安全）；**`Select` 模式1/2 各占 8 KB UB**，模式0 不占 | ❌ `Compare`/`Select` 的 cycle **查不到**；仅知 mask 型接口 4 种各 1 cycle（我们的已知） |
| 6 | **整行写** `dst[r*n+c]=v`（固定 r） | **`Duplicate`**（整行填 v）或 `Adds(dst_r, dst_r, 0, n)` | `Duplicate(dst, v, count)`（同类单目/填充接口，见 [数据填充](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_padding/data_padding.html) 目录）；`Adds` 签名见 §4.5 | 行内 `n=256` ⇒ `repeatTime=4`（64/repeat）完全对齐，无尾块；UB 32 B 对齐 | 无；属最便宜一档 |
| 7 | **整列写** `dst[r*n+c]=v`（固定 c） | **没有"整列写"指令**。三选一：<br>① `blkStride=n/8` 分组写（每 repeat 只写 1 个 DataBlock 的一个位置，效率极差）<br>② 先转置成"整行"再 `Duplicate`（转置本身走 §2 的 `Gather`/`Copy`）<br>③ 改数据结构（列主序） | ① 用 `UnaryRepeatParams{dstBlkStride=n/8, ...}` + `mask=1`；② 转置 + `Duplicate` | **①会必然触发 bank 冲突**：`n/8=32` 时 8 个 DataBlock 全落同组 ⇒ **8 拍（官方表2 的 16 情形同构）**；`dstBlkStride=0` **禁止** | ✅ bank 冲突 8 拍 vs 1 拍（§5.6）；整列写无独立数据 |
| 8 | **累加归约** `s += src[i]` | **`ReduceDataBlock` + `ReduceRepeat` 组合**（**不要用 `ReduceSum`**） | 见 [ReduceDataBlock](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/reduction_compute/ReduceDataBlock.html) / [ReduceRepeat](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/reduction_compute/ReduceRepeat.html)；`ReduceSum(dst,src,sharedTmpBuffer,count)` | `ReduceSum` **软件仿真**，官方"不推荐对性能敏感场景使用"；`ReduceDataBlock` 需先降到一个 DataBlock；`dst` 起始地址对齐见 `ReduceRepeat` 表3 | ✅ **官方：256 float 循环 100 次 = 8.44 us（DataBlock+Repeat）vs 13.00 us（两次 Repeat）⇒ 1.54×**；✅ 30000 float：172 vs 242 cycle |

**三点补充判断（跨形态）**

1. **形态 1/2/6 是"纯搬移/纯填充"，有官方量化支点（2 KB→32 KB、8 拍→1 拍）；形态 3/5 是"索引/条件"，接口存在但完全没有公开性能数据。** 因此 §7 里**可以承诺收益的只有 1/2/6/8**，3/5 只能承诺"从 `5 447 388` 次 GM 标量访问降到 O(几次指令调用)"这个**纯计数级收益**，不能承诺倍数。
2. **形态 7（整列写）是唯一"接口不存在"的形态**——必须改写成"转置 + 整行"或改数据布局。我们 `M1DDlaed3`/`M1DDlaed0` 里若有整列访问，这是**结构性**问题而非接口选择问题。
3. **形态 3（`dst[c]=src[p[c]]`）在 A2 上只能用 `Gather`；`Scatter` 不可用（§2.3 官方确认）。** 若我们的置换在数学上是"求逆置换"（`p` 是排列，`dst[p[c]]=src[c]` 形式），则**必须改写方向**成 gather 形式，或走官方点名的 [Scatter 兼容样例](https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/06_compatibility_guide/scatter)。

---

## §8 未证实清单（查不到 / 未抓正文 / 属推断）

**A. 明确"查不到"（已检索，官方与第三方均无）**

1. `DataCopyPad` vs `DataCopy` 的 **cycle 数或性能差**。官方只有"DataCopy 以 32 B 为粒度、DataCopyPad 以 1 B 为粒度"的粒度差，**无 cycle 对比**。
2. `Gather` / `Gatherb` / `GatherMask` / `Scatter` 的**任何** ns/repeat、cycle/repeat 数据（§2.4）。
3. `GetValue` / `SetValue`（UB 标量访问）的 **cycle 数**。我们的 **21 cycles @ 1.78 GHz ≈ 11.8 ns 纯属反推，无任何来源核实**。
4. GM 标量访问（`__gm__ float*` 直接下标）的 **cycle 数**。
5. **"32 B 扇区放大"**（4 B 读拉 32 B）的官方明文。官方只写到"32 B 是基本寻址/搬运粒度"，未写"标量访问会被放大到 32 B 事务"。
6. **"标量访问比向量访问慢 N 倍"**的任何官方或可复现第三方倍数。
7. `Compare` 与 `Select` 各自的 **cycle 成本**。
8. `Div` 在**除数恰为 ±0** 时的输出规范（官方只给 `1 ulp` 精度与 `--cce-ftz` 的 subnormal 行为，**无 ±0 表格**）。

**B. 本次未抓正文（接口存在，但签名/精度未逐字核对，勿在别处引用为"已核实"）**

9. `Rsqrt` / `Reciprocal` / `Exp` / `Ln` 的正文页（精度、`algo` 枚举、subnormal 表格）。签名族与 `Sqrt` 同构可推断，但**未逐页核实**。
10. `Axpy`（`composite_compute`）的签名与 `dst=a*src0+src1` 是否一步完成。
11. `Duplicate`（`data_padding`）的完整签名与取值范围。
12. `ReduceDataBlock` / `ReduceRepeat` / `ReducePairElem` 的完整函数原型（只用到了 `low_latency_instruction` 里的调用片段与 `ReduceSum` 页的交叉引用）。
13. `Gatherb(ISASI)` 与 `DataCopy(GM→UB 高维切分/ND2NZ/NDDMA)` 的签名（`data_move` 索引列出但未抓正文）。
14. `SetPadValue` / `SetVectorMask` / `SetMaskNorm` / `SetMaskCount` 的完整签名。
15. `Copy`(UB→UB 连续) 与 `Copy`(UB→UB 掩码式) 的性能差异。

**C. 属推断（有官方构件，但组合方式官方没写）**

16. **`Compare` + `Select` 生成 `±1`**：官方分别给出了 `Compare`（输出 bit 掩码）、`Select`（模式1 的标量 `src1`、模式2 的双 tensor）和"`Select` 传标量 0"的示例，但**没有现成的 `±1` 例子**。"模式2 才能一次出 `±1`"是我们的推断。
17. **`y = (x>=0) ? +1 : -1` 的 cost = `Compare`(1) + `Select`(1)**：仅依据"4 种 mask 型接口各 1 cycle"的外推，**无官方双指令组合实测**。
18. **形态 5 在 n=256 下的实际加速比**：`Compare`+`Select` 有接口、有约束、无数据，**倍数不可承诺**。
19. **"每矩阵 1 核、nSub≡1、屏障数 0"场景下把 §7 形态 1/2/6 落地后的收益上限**：本文只提供接口与官方 measured 数据，**未做任何折算**——需要实测。
20. `hiascend.com` 上多条命中（如 `atlas_ascendc_10_0034.html` 非对齐场景、`atlas_ascendc_10_0031.html` Scalar 读写、`atlas_ascendc_api_07_0102.html`）**因站点为 JS 空壳未能取到正文**，本文对其只作摘要级引用。若需正文，须走 `asc.gitcode.com` 对应镜像页或 `gitcode.com/cann/asc-devkit` 的 `docs/zh/` 原始 markdown。

---

## §9 来源表

> 官方 = 华为/`cann/asc-devkit` 仓自动生成站点或 `hiascend.com` 官方文档/官方技术文章；第三方 = 社区博客、镜像仓、教材。

| # | URL | 年份 | 官方/第三方 | 它支持了哪个签名或数字 |
|---|---|---|---|---|
| 1 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_GMToUB.html | 2026（构建 2026/11/03） | 官方 | `DataCopyPad` 三个重载全文；`DataCopyExtParams` A2/950 两张表；`DataCopyPadExtParams` 四字段；`PaddingMode{Normal,Compact}` 定义；"Normal 每次搬运都补齐至 32B"；Compact 仅 950；A2 数据类型与 NOP 约束 |
| 2 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopy_UBToUB_highdim_split.html | 2026 | 官方 | `DataCopy(dst,src,DataCopyParams)`；`blockCount/blockLen/srcGap/dstGap` 全 uint16、单位 **DataBlock**；范围 [0,4095]/[0,65535] |
| 3 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/data_move.html | 2026 | 官方 | 数据搬运 12 个接口的完整成员清单（含 `Copy` 掩码式、ND2NZ、NDDMA） |
| 4 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/Copy_UBToUB_mask_highdim_split.html | 2026 | 官方 | `Copy` 掩码式签名；`CopyRepeatParams{dstStride,srcStride,dstRepeatSize,srcRepeatSize}`；Copy 的 Counter 模式与通用不同；`[18,64]→[18,8]` 压缩示例 |
| 5 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/memory_vector_compute.html | 2026 | 官方 | Memory 矢量计算 17 个子目录清单（证明无 `CumSum`、无 `WholeReduceSum`） |
| 6 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/SIMD_compute/high_dim_split.html | 2026 | 官方 | "每个迭代取 8 个 DataBlock、每个 32 Byte"；"**repeatTime 不能超过 255**（硬件限制）"；`dataBlockStride`/`repeatStride` 语义与单位；`dstBlkStride≠0`、`srcBlkStride=0` 复用首块 |
| 7 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/SIMD_compute/mask.html | 2026 | 官方 | "**mask 存储在一个 128bit 的寄存器**"；Normal/Counter 两模式；mask∈[0,128]/[0,64]/[0,32] 随位宽；`Adds` 三件套完整签名原文；`MASK_PLACEHOLDER` |
| 8 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/scatter_gather/scatter_gather.html | 2026 | 官方 | 「离散与聚合」只有 Gather / Gatherb / Scatter 三个成员 |
| 9 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/scatter_gather/Gather.html | 2026 | 官方 | `Gather` 三个重载；官方 `dst[i]=src[(base+offset[i])//itemsize]` 伪代码；`srcOffset` **单位字节且为 UB 内 LocalTensor**；A2 每 repeat **8 DataBlock**；`repeatTime∈[0,255]`；A2 偏移=uint32 全域；不支持 src/dst 同址 |
| 10 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/scatter_gather/Scatter_ISASI.html | 2026 | 官方 | **"Atlas A2 系列产品：不支持"**（原文）；"建议参考 Scatter 兼容样例进行适配"；`Scatter` 签名与 `dstOffset` 不得重复 |
| 11 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/compare_and_select/compare_and_select.html | 2026 | 官方 | 「比较与选择」成员：Compare/Compare(存寄存器)/Compares/Compares(灵活标量)/GetCmpMask/SetCmpMask/Select/Select(灵活标量)/**GatherMask** |
| 12 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/compare_and_select/Compare.html | 2026 | 官方 | `Compare` 四形态签名；"`dst` 中 `uint8_t` 数据**按 bit 位展开**"；小端；A2 `T`=half/float(+int32 仅 EQ)、`U`=int8/uint8；A2 **mask 参数设置无效**；**A2 `count` 须 256 B 对齐** |
| 13 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/compare_and_select/Select.html | 2026 | 官方 | `Select` 六重载；`SELMODE` 三模式枚举；"位=1 取 src0、位=0 取 src1"；A2 支持模式 0/1/2；**A2 模式1/2 各占 8 KB UB**；`T` 在 A2 仅 half/float |
| 14 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/compare_and_select/GatherMask.html | 2026 | 官方 | `GatherMask` 两重载 + `GatherMaskParams` 四字段；内置模式 1–7 位型（A2 全支持）；A2 仅 Counter **配置方式一**；`rsvdCnt` 输出；**保序压缩语义** |
| 15 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/reduction_compute/reduction_compute.html | 2026 | 官方 | 归约 7 个成员（ReduceDataBlock/ReduceRepeat/ReducePairElem/ReduceMax/ReduceMin/ReduceSum + 两个 Get*Spr） |
| 16 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/reduction_compute/Introduction.html | 2026 | 官方 | 归约接口→输出长度对照表；**"ReduceSum / ReduceMax / ReduceMin 内部通过软件仿真实现，性能可能不及 ReduceDataBlock/ReduceRepeat，不推荐性能敏感场景"**；每个接口的推荐场景与数据类型 |
| 17 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/reduction_compute/ReduceSum.html | 2026 | 官方 | `ReduceSum` 三形态签名 + `sharedTmpBuffer`；**repeatTime 不受 255 限制（≤int32_t max）**；A2 前 n 个用方式一（repeat 内二叉树、repeat 间顺序）；`sharedTmpBuffer` 空间公式 |
| 18 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/basic_arithmetic/basic_arithmetic.html | 2026 | 官方 | 基础算术 29 个成员清单（**有 `Ln` 无 `Log`**；有 `Muls/Adds/Maxs/Mins/Subs/Divs`） |
| 19 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/basic_arithmetic/Sqrt.html | 2026 | 官方 | `Sqrt` 四形态签名（`kernel_operator_vec_unary_intf.h`）；A2 支持无 config 版；`T` 仅 half/float；**"如果 src 中的数值为非正数，可能会产生未知结果"**；`--cce-ftz` 默认 true |
| 20 | https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/basic_arithmetic/Div.html | 2026 | 官方 | `Div` 签名；A2 仅无 config 版；`DivAlgo` 六枚举（**仅 950**）；`INTRINSIC` 1 ulp、"subnormal 受 `--cce-ftz` 控制（默认 true）" |
| 21 | https://asc.gitcode.com/api/SIMD-API/basic_api/data_move_guide/overview/overall_constraints.html | 2026 | 官方 | **"DataBlock（32字节）是搬运操作的基本寻址粒度"**；GM 1 B / UB 32 B / L1 32 B / L0A-L0B 512 B / L0C 64 B 对齐表；重叠目的地址需 `PipeBarrier` |
| 22 | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/simd_operator_optimization.html | 2026 | 官方 | 性能优化 6 大分类 + 全部子条目清单（§5.5 的树） |
| 23 | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/optimization_summary.html | 2026 | 官方 | **「优化建议总览表」原文 31 条**（§5.5 逐条抄录） |
| 24 | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/vector_compute/low_latency_instruction.html | 2026 | 官方 | **★ 172 cycle（二分累加）vs 242 cycle（ReduceRepeat）**，30000 float，`GetSystemCycle`；**13 / 13.94 / 8.44 us**（256 float，×100）；**"归约指令延迟约为 Add 的 2-5 倍"**；"二分累加 > ReduceRepeat > ReduceSum"；官方正例代码 |
| 25 | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/efficient_transfer_api.html | 2026 | 官方 | **"避免使用 for 循环，二者效率差距极大"**；for 循环 2 KB/次（16 次）vs `DataCopyParams` 32 KB/次；正/反例完整代码 |
| 26 | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/transfer_larger_data_blocks.html | 2026 | 官方 | "**单次搬运数据长度 16 KB 以上时，通常能较好地发挥出带宽的最佳性能**"；UB→GM / GM→UB 两张带宽-数据量曲线 |
| 27 | https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html | 2026 | 官方 | **★ 架构 2201**：UB 192K = **48 bank × 128 行 × 32 B**，**16 bank group × 3 bank**，"每拍每 group 读写一行"；**blk_stride=16/8 ⇒ 8 拍/4 拍（vs 1 拍）**；"连续读跳写"改写；"+256 B、步长 144→145"消除冲突；msOpProf 采集 |
| 28 | https://hiascend.com/developer/techArticles/20240906-1 | 2024 | 官方（社区技术文章） | "应该尽可能地使用 `srcStride`/`dstStride`/`blockLen`/`blockCount`… 而不是使用 for 循环，**二者效率差距极大**" |
| 29 | https://hiascend.com/developer/techArticles/20250627-1 | 2025 | 官方（社区技术文章） | `DataCopyExtParams` 字段中文释义：`blockLen` 单位 **Byte**；`srcStride` 在 GM = Byte、在 VECIN/VECOUT = dataBlock(32B)；`dstStride` 单位 dataBlock |
| 30 | https://hiascend.com/document/detail/en/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_0102.html | 2026 | 官方 | CANN 8.0 英文 `DataCopyParams{uint16_t blockCount, blockLen, srcStride, dstStride}`，`blockCount ∈ [1,4095]`（与 §1.2 的 `Gap` 命名对照） |
| 31 | https://hiascend.com/document/detail/en/canncommercial/800/opdevg/ascendcbestP/atlas_ascendc_best_practices_10_0031.html | 2026 | 官方 | "using `WholeReduceSum` … leads to **slower single-instruction execution speed** than `BlockReduceSum`"（旧名 API 的同向结论） |
| 32 | https://hiascend.com/document/detail/en/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_0605.html | 2026 | 官方 | `CumSum` 是 **Math Library 高阶 API**（不在 SIMD 基础 API）；沿第一轴累加语义；需 `sharedTmpBuffer` |
| 33 | https://hiascend.com/document/detail/en/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_0606.html | 2026 | 官方 | `GetCumSumMaxMinTmpSize`：CumSum 的 tmp 空间需 host 侧预留 |
| 34 | https://hiascend.com/document/detail/en/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_00031.html | 2026 | 官方（摘要级） | Scalar Unit "supports read and write operations **only on the global memory and Unified Buffer**" |
| 35 | https://hwcomputing.csdn.net/6aa0bcf648977663a5de1949.html | 2026 | 第三方 | **"CANN 9.1.0 起 `WholeReduceSum`→`ReduceRepeat<SUM>`、`BlockReduceSum`→`ReduceDataBlock<SUM>`"**；ReduceRepeat 内部二叉树、half 中间结果 65504 饱和 |
| 36 | https://blog.csdn.net/gitblog_00815/article/details/163385871 | 2026 | 第三方 | Scalar 读写 GM **经 DCache**，产生核间一致性问题（`gm_by_dcache` 样例） |
| 37 | https://blog.csdn.net/gitblog_00234/article/details/162690365 | 2026 | 第三方 | "`DataCopy` 以 32 字节为单位，`DataCopyPad` 以 1 字节为单位（见 dav_3510 实现）" |
| 38 | https://github.com/laojiahuo2003/ascend-agent/blob/main/data_vendor/ascendc-kernelgen-data/dataset/dataset/doc_data_9.1.0/ascendc_api_910_md/SIMD-API/基础API/Memory矢量计算/离散与聚合/Gather.md | 2026 | 第三方（文档镜像） | `Gather` 签名镜像（与 #9 一致，交叉验证；镜像内亦**无性能数据**） |
| 39 | https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/03_basic_api/01_memory_vector_compute/gather | 2026 | 官方（样例仓） | `Gather`/`GatherMask` 官方样例（场景一/二/三） |
| 40 | https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/06_compatibility_guide/scatter | 2026 | 官方（样例仓） | **A2 上 `Scatter` 的官方兼容替代样例**（Scatter 不支持时的适配路径） |
| 41 | https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/03_basic_api/01_memory_vector_compute/reduce | 2026 | 官方（样例仓） | `ReduceCustom`：二分累加方案完整可编译样例（对应 #24 的 172 cycle） |
| 42 | https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_nd2nz | 2026 | 官方（样例仓） | bank 冲突"地址分配"优化完整样例（对应 #27 的 144→145） |

**来源计数：42 条（官方 33 条、第三方 9 条），覆盖 2024–2026 年。**

---

## 附：可直接落地的三条（本文档的净结论）

1. **归约（形态 8）**：把"两次 `ReduceRepeat`"换成"一次 `ReduceDataBlock` + 一次 `ReduceRepeat`"。官方实测 256 float **13.00 us → 8.44 us（1.54×）**，纯接口替换、零算法改动。**同时把 `ReduceSum` 从热点路径上彻底剔除**（软件仿真，官方明说不推荐）。
2. **搬移（形态 2）**：行距搬运一律参数化（`blockCount`+`blockLen`+双侧 stride），**不要写 `for`**（官方："效率差距极大"，2 KB/次 vs 32 KB/次）；并且**必须检查 `blkStride` 是否让 8 个 DataBlock 落进同一 bank group**——踩中就是 **8 拍 vs 1 拍**。`w607:7513-7539` 的写法在官方 `efficient_transfer_api` 里有逐字对应的正例，说明它选对了；风险点只在 stride 的 8/16 对手数上。
3. **置换（形态 3）与条件（形态 5）**：接口只有 `Gather` / `GatherMask` / `Copy`-mask / `Compare`+`Select`，**`Scatter` 在 A2 上不存在**；这四条**没有任何公开性能数据**，所以只能承诺"把 `5 447 388` 次 GM 标量访问压成 O(指令数)"这一**纯计数级**收益，**倍数必须自己实测**（用 `GetSystemCycle`，与官方 #24 同法）。
