# Ascend C Vector API 权威核实表（CANN 9.0.0 · Ascend 910B / dav-c220 / `__NPU_ARCH__==2201`）

> 执行体：**W6** · 2026-10-10 · 写域 `work/recon/**`
> 目的：给 W1（UB 全驻 kernel）/ W2（GM 分块 kernel）提供**逐条、带出处**的 API 真实签名，
> **禁止凭记忆断言** —— 本文件每条结论都给出 **绝对路径 + 行号**，签名一律**原文粘贴**。
>
> **证据等级标记**
> - 🅰 **头文件实读**（最权威）：`grep -n` / `sed -n` 直接读 CANN 9.0.0 安装内的头文件
> - 🅱 **安装内配置文件实读**：`platform_config/*.ini`（华为随 CANN 一起发布）
> - 🅲 **编译器实测**：本机实测命令 + 输出
> - 🆃 **第三方/网络**：外部 URL（本文件标注 URL）
> - ⚠️ **未验证**：明确标出，不装懂

---

## 0. 环境坐标与「逻辑路径 ↔ 物理路径」

```bash
A=/home/wzh/go/ascend/cann-9.0.0          # ASCEND_HOME_PATH（source /home/wzh/go/ascend/cann/set_env.sh）
```

**Ascend C kernel 的 include 根 = `$A/x86_64-linux/tikcpp/tikcfw/`**（由 CANN 自己的 CMake 指定，
`$A/x86_64-linux/tikcpp/ascendc_kernel_cmake/asc_modules/FindASC.cmake:16`：
`target_include_directories(... ${ASCEND_CANN_PACKAGE_LINUX_PATH}/tikcpp/tikcfw/)`）🅰

该目录**全是符号链接**，真实文件在 `$A/x86_64-linux/asc/include/`：🅰（`readlink -f` 实测）

| 逻辑路径（`#include` 用） | 物理真实路径（本文件给行号用） |
|---|---|
| `tikcfw/kernel_operator.h` | `$A/x86_64-linux/asc/include/kernel_operator.h` |
| `tikcfw/interface/<X>_intf.h` | `$A/x86_64-linux/asc/include/basic_api/<X>_intf.h` |
| `tikcfw/impl/...` | `$A/x86_64-linux/asc/impl/basic_api/...` |
| `tikcfw/lib/...` | `$A/x86_64-linux/asc/include/adv_api/...` |

`kernel_operator.h` 全文（🅰 `$A/x86_64-linux/asc/include/kernel_operator.h:21-26`）只做 4 个 include：

```cpp
#include "kernel_tpipe.h"
#include "kernel_tensor.h"
#include "kernel_type.h"
#include "kernel_operator_intf.h"
```

`kernel_operator_intf.h` → `kernel_vec_intf.h`，后者（🅰 `.../basic_api/kernel_vec_intf.h:32-60`）把
**所有 vector intf 头**都拉进来：`kernel_operator_data_copy_intf.h` / `..._vec_binary_intf.h` /
`..._vec_binary_scalar_intf.h` / `..._vec_duplicate_intf.h` / `..._vec_reduce_intf.h` /
`..._vec_transpose_intf.h` / `..._vec_gather_intf.h` / `..._vec_cmpsel_intf.h` / `..._vec_unary_intf.h` /
`..._set_atomic_intf.h` / `..._sys_var_intf.h` …
→ **结论：只要 `#include "kernel_operator.h"`，下表 §2 里所有 basic_api 符号都可直接用，无需额外 include。**
**唯一的例外是 `Broadcast`（在 adv_api，见 §2.17）。**

### 0.1 本机实测：910B 的 `__NPU_ARCH__` 到底等于几 🅲

```bash
BC=$A/tools/bisheng_compiler/bin
printf '__NPU_ARCH__|__CCE_AICORE__|__DAV_C220__|__DAV_C220_VEC__|__DAV_C220_CUBE__|__DAV_VEC__\n' > /tmp/p2.cce
$BC/bisheng -E -xcce --cce-aicore-arch=dav-c220-vec  /tmp/p2.cce
$BC/bisheng -E -xcce --cce-aicore-arch=dav-c220-cube /tmp/p2.cce
```
实测输出（**本机真实执行，非记忆**）：
```
dav-c220-vec  → 2201|220|__DAV_C220__|1|__DAV_C220_CUBE__|1
dav-c220-cube → 2201|220|__DAV_C220__|__DAV_C220_VEC__|1|__DAV_VEC__|__ASCENDC__
dav-c100      → 1001            （对照：910A 系）
```
- **`910B ⟹ __NPU_ARCH__ == 2201`**（与 `soc_spec.h:30 DAV_2201 = 2201`、`Ascend910B1.ini:14 NpuArch=2201` 三方一致）
- **所有 `#if (__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 5102)` 的分支在 910B 上【一律不成立】** → 走 `#else`。
  这条对 W1/W2 **极其重要**，见 §4。

---

## 1. 结论先行（对 W1/W2 最要紧的 7 条）

1. **`Transpose(dst, src)`（无参 16×16 版）在 910B 上 fp32 一定错** —— c220 实现把指针强转成
   `uint16_t*` 调 `vtranspose`（16-bit 专用），外层还有 `ASCENDC_ASSERT(int16_t/uint16_t/half)`。🅰
   **但 `TransDataTo5HD` 与 `Transpose(..., TRANSPOSE_ND2ND_ONLY, tiling)` 的 fp32 是可用且官方支持的**
   （走 `scatter_vnchwconv_b32` / `vnchwconv` intrinsic）—— **详见 §2.20 的三路辨析**。
   Q 的列置换首选 `Gather`。
2. **`GetUBSizeInBytes()` 在 910B 上不存在** —— 它的 `#if` 守卫只放行 `5102/3003/3113/3510`，**不含 2201**。
   → kernel 里**拿不到 UB 容量**，必须由 host tiling 侧算好塞进 tiling 结构体。🅰
3. **`Broadcast` 不在 basic_api，在 adv_api**（`pad/broadcast.h`），需要额外 `#include`，且是
   `template <T, dim, axis, isReuseSource>` 的 numpy-broadcasting 语义，**对 Jacobi 的列广播不好用**。
   列广播的正解是 `Duplicate`（把标量铺满）或 `Adds/Muls`（`__inout_pipe__(S)` 标量直通）。🅰
4. **`DataCopy` 的 Level-2 形态 `DataCopy(dst, src, count)` 是最省事的 GM↔UB 拷**；
   但 fp32 下 `count*4` 必须 32B 对齐（`ONE_BLK_SIZE=32`），**`n` 不是 8 的倍数时行拷贝会错位** →
   非对齐场景 **必须用 `DataCopyPad` + `DataCopyExtParams`**。🅰
5. **`ReduceSum` 需要一块 `sharedTmpBuffer` LocalTensor**（不是可选的！），签名里是必填第三参。🅰
6. **`GetTensorC` 是 `Matmul` 的成员函数**（`adv_api/matmul/matmul.h`），不是自由函数；
   且要求 `MM_CFG.enableGetTensorC == true`。W1/W2 若不用 Matmul 就与它无关。🅰
7. **`Max/Min`（张量×张量）与 `Maxs/Mins`（张量×标量）是两个不同符号**，分别在
   `kernel_operator_vec_binary_intf.h` 与 `kernel_operator_vec_binary_scalar_intf.h`。🅰

---

## 2. 逐条核实表（30 项，签名原文粘贴）

> 所有路径均以 `A=/home/wzh/go/ascend/cann-9.0.0` 为根；
> `B=$A/x86_64-linux/asc/include/basic_api`，`IM=$A/x86_64-linux/asc/impl/basic_api`。
> 行号 = **物理文件**中的行号（`awk 'NR>=..'` 实读）。

### 2.1 `Add` — 逐元素加 🅰

| 项 | 内容 |
|---|---|
| 头文件 | `$A/x86_64-linux/asc/include/basic_api/kernel_operator_vec_binary_intf.h` |
| 行号 | **57-59**（Level 0，mask 数组）/ **62-64**（Level 0，mask 计数）/ **75-76**（Level 2） |
| 适用 | Jacobi 列更新 `a_kp' = c·a_kp − s·a_kq` 里没有裸 `Add` 的位置；MGS 里 A 列修正可用 |

Level 0（原文）：
```cpp
template <typename T, bool isSetMask = true>
__aicore__ inline void Add(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                           const LocalTensor<T>& src1, uint64_t mask[], const uint8_t repeatTime,
                           const BinaryRepeatParams& repeatParams);

template <typename T, bool isSetMask = true>
__aicore__ inline void Add(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                           const LocalTensor<T>& src1, uint64_t mask, const uint8_t repeatTime,
                           const BinaryRepeatParams& repeatParams);
```
Level 2（原文）：
```cpp
template <typename T>
__aicore__ inline void Add(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                           const LocalTensor<T>& src1, const int32_t& count);
```
备注：`mask[]` 是**位掩码**（bit mode），`mask` 是**元素计数**（count mode，每个 repeat 最多 64 个 fp32）。
`#pragma begin_pipe(V)` 包裹整个 namespace（`intf.h:36`），即这些 API 属于 V（vector）流水。

### 2.2 `Sub` — 逐元素减 🅰

| 项 | 内容 |
|---|---|
| 头文件 | 同 2.1 |
| 行号 | **97-99** / **102-104** / **115-116** |
```cpp
template <typename T, bool isSetMask = true>
__aicore__ inline void Sub(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                           const LocalTensor<T>& src1, uint64_t mask[], const uint8_t repeatTime,
                           const BinaryRepeatParams& repeatParams);
template <typename T>
__aicore__ inline void Sub(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                           const LocalTensor<T>& src1, const int32_t& count);
```

### 2.3 `Mul` — 逐元素乘 🅰

| 项 | 内容 |
|---|---|
| 头文件 | 同 2.1 |
| 行号 | **137-139** / **142-144** / **155-156** |
```cpp
template <typename T, bool isSetMask = true>
__aicore__ inline void Mul(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                           const LocalTensor<T>& src1, uint64_t mask[], const uint8_t repeatTime,
                           const BinaryRepeatParams& repeatParams);
template <typename T>
__aicore__ inline void Mul(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                           const LocalTensor<T>& src1, const int32_t& count);
```
**Jacobi 用法**：`Mul(tmp, A_kp, c_tensor)` 再 `Add` 上 `−s·A_kq` —— 但更省的是 **`Muls`+`Adds` 组合**
（见 2.4/2.5），因为 `c`、`s` 是**标量**，`AXPY` 语义最好用 `Axpy`（本表未列，`..._vec_binary_intf.h` 有 `Axpy`）。

### 2.4 `Muls` — 张量 × 标量 🅰 ⭐（Jacobi 主力）

| 项 | 内容 |
|---|---|
| 头文件 | `$A/x86_64-linux/asc/include/basic_api/kernel_operator_vec_binary_scalar_intf.h` |
| 行号 | **162-164**（`T` 版本）/ **166-169**（`U` 版本，SFINAE 限定 `PrimT<T>==U`）/ **163** 另见 Level 0 |
```cpp
template <typename T, bool isSetMask = true>
__aicore__ inline void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src, const T& scalarValue,
    const int32_t& count);

template <typename T, typename U, bool isSetMask = true,
    typename Std::enable_if<Std::is_same<PrimT<T>, U>::value, bool>::type = true>
__aicore__ inline void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src, const U& scalarValue,
    const int32_t& count);
```
Level 0 形态（行 **145-151**，mask + repeat）：
```cpp
template <typename T, bool isSetMask = true>
__aicore__ inline void Muls(const U& dst, const S& src0, const V& src1, uint64_t mask[],
    const uint8_t repeatTime, const BinaryRepeatParams& repeatParams);
```
**关键**：`910B` 上 `scalarValue` 是**真正的标量寄存器**（走 S 流水），
不存在「广播成向量」的开销 —— **这正是 Jacobi 每步用 `c`/`s` 更新整列的最优路径**。

### 2.5 `Adds` — 张量 + 标量 🅰 ⭐

| 项 | 内容 |
|---|---|
| 头文件 | 同 2.4 |
| 行号 | **91-93** / **95-98** / Level 0 **74-80** / Level 2 count 形态 **104** |
```cpp
template <typename T, bool isSetMask = true>
__aicore__ inline void Adds(const LocalTensor<T>& dst, const LocalTensor<T>& src, const T& scalarValue,
    const int32_t& count);

template <typename T, typename U, bool isSetMask = true,
    typename Std::enable_if<Std::is_same<PrimT<T>, U>::value, bool>::type = true>
__aicore__ inline void Adds(const LocalTensor<T>& dst, const LocalTensor<T>& src, const U& scalarValue,
    const int32_t& count);
```
注释原文（行 85）：`@brief dst = src[i] + sacalar`（原文拼写如此）。

### 2.6 `Duplicate` — 标量铺满张量 🅰 ⭐（初始化 Q←I、清 off-diag）

| 项 | 内容 |
|---|---|
| 头文件 | `$A/x86_64-linux/asc/include/basic_api/kernel_operator_vec_duplicate_intf.h` |
| 行号 | **47-48**（mask 计数）/ **51-52**（mask 数组）/ **62**（Level 2）/ **73-74**（`dst=src[0]`，**仅 3510/5102**） |
```cpp
template <typename T, bool isSetMask = true>
__aicore__ inline void Duplicate(const LocalTensor<T>& dst, const T& scalarValue, uint64_t mask,
    const uint8_t repeatTime, const uint16_t dstBlockStride, const uint8_t dstRepeatStride);

template <typename T>
__aicore__ inline void Duplicate(const LocalTensor<T>& dst, const T& scalarValue, const int32_t& count);
```
约束：`dstBlockStride` 是 **uint16_t**（0-8 块），`dstRepeatStride` 是 **uint8_t**（单位=block，即 32B）。
**清 Q←I**：先 `Duplicate(Q, 0.0f, count=n*n)` 再 `SetValue` 对角线（或 `Duplicate` + `Adds` 掩码）。

### 2.7 `Sqrt` — 开方 🅰

| 项 | 内容 |
|---|---|
| 头文件 | `$A/x86_64-linux/asc/include/basic_api/kernel_operator_vec_unary_intf.h` |
| 行号 | 910B 走 **`#else` 分支**：Level 0 **313-315**（mask[]）/ **316-318**（mask）；Level 2 **332-333** |
```cpp
template <typename T, bool isSetMask = true>
__aicore__ inline void Sqrt(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint64_t mask[],
    const uint8_t repeatTime, const UnaryRepeatParams& repeatParams);
template <typename T, bool isSetMask = true>
__aicore__ inline void Sqrt(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint64_t mask,
    const uint8_t repeatTime, const UnaryRepeatParams& repeatParams);
template <typename T>
__aicore__ inline void Sqrt(const LocalTensor<T>& dst, const LocalTensor<T>& src, const int32_t& count);
```
**注意**：910B 分支**没有** `const SqrtConfig& config` 模板参（那是 3510/5102 才有的，行 306-311）。
910B 的 `vsqrt` intrinsic 支持 `float16,float32`（`Ascend910B1.ini:114 30=Intrinsic_vsqrt|float16,float32`）🅱
→ **`Sqrt` 可用于 `c = 1/sqrt(1+t²)`**。若只要 `1/sqrt(x)`，`Rsqrt`（行 286/289）更快。

### 2.8 `Abs` — 绝对值 🅰 ⭐（Jacobi 判收敛：`|a_pq|`）

| 项 | 内容 |
|---|---|
| 头文件 | 同 2.7 |
| 行号 | Level 0 **173-175** / **176-178**；Level 2 **187-188**；复数版 **198-199**（**仅 3510/5102**） |
```cpp
template <typename T, bool isSetMask = true>
__aicore__ inline void Abs(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint64_t mask[],
    const uint8_t repeatTime, const UnaryRepeatParams& repeatParams);
template <typename T>
__aicore__ inline void Abs(const LocalTensor<T>& dst, const LocalTensor<T>& src, const int32_t& count);
```

### 2.9 `Max` — 张量×张量取大 🅰

| 项 | 内容 |
|---|---|
| 头文件 | `.../basic_api/kernel_operator_vec_binary_intf.h` |
| 行号 | **276-278** / **281-283** / Level 2 **294-295** |
```cpp
template <typename T, bool isSetMask = true>
__aicore__ inline void Max(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                           const LocalTensor<T>& src1, uint64_t mask[], const uint8_t repeatTime,
                           const BinaryRepeatParams& repeatParams);
template <typename T>
__aicore__ inline void Max(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                           const LocalTensor<T>& src1, const int32_t& count);
```
**标量版叫 `Maxs`**（`..._vec_binary_scalar_intf.h:195-246`，Level 2 在 **246**）——
**不是重载**，是两个符号，写错编不过。CPU 侧 intrinsic 编号 `7=Intrinsic_vmax`🅱、`114=Intrinsic_vmaxs`🅱。

### 2.10 `Min` — 张量×张量取小 🅰

| 项 | 内容 |
|---|---|
| 头文件 | 同 2.9 |
| 行号 | **316-318** / **321-323** / Level 2 **334-335** |
```cpp
template <typename T>
__aicore__ inline void Min(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                           const LocalTensor<T>& src1, const int32_t& count);
```
标量版 `Mins`：`..._vec_binary_scalar_intf.h:266-317`（Level 2 在 **317**）。

### 2.11 `ReduceSum` — 归约求和 🅰 ⭐（off-diag 范数、MGS 内积）

| 项 | 内容 |
|---|---|
| 头文件 | `$A/x86_64-linux/asc/include/basic_api/kernel_operator_vec_reduce_intf.h` |
| 行号 | Level 0（mask 计数）**251-253**；Level 0（mask 数组）**263-265**；**Level 2（count）301-303** |
```cpp
template <typename T>
__aicore__ inline void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const LocalTensor<T>& sharedTmpBuffer, const int32_t mask, const int32_t repeatTime, const int32_t srcRepStride);

template <typename T>
__aicore__ inline void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const LocalTensor<T>& sharedTmpBuffer, const uint64_t mask[], const int32_t repeatTime, const int32_t srcRepStride);

template <typename T, bool isSetMask = true>
__aicore__ inline void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const LocalTensor<T>& sharedTmpBuffer, const int32_t count);
```
⚠️ **`sharedTmpBuffer` 是必填参数**，不是可选。官方注释（行 246）：`@param [in] sharedTmpBuffer LocalTensor to store the intermediate results`。
→ W1/W2 规划 UB 预算时**必须给 `ReduceSum` 留 tmp buffer**（每个 dtype 一份，不能用别的 tensor 别名复用，除非确定生命周期不重叠）。

**同族（同头文件）**：
| 符号 | 行号 | 用途 |
|---|---|---|
| `PairReduceSum(dst,src,sharedTmpBuffer,...)` | **95** / **115** | 相邻两个元素求和 |
| `RepeatReduceSum(dst,src,sharedTmpBuffer,...)` | **121** / **126** | 每个 repeat 内求和 |
| `WholeReduceSum(dst,src,mask,dstRepStride,srcBlkStride,srcRepStride)` | 910B 走 **`#else` 149-152**（mask[]）/ **193-196**（mask 计数） | 每 repeat 出一条结果，**不占 tmp buffer** |
| `ReduceMax/ReduceMin` | **256-258 / 260-262 / 277-278 / 290-291** | 带 `calIndex` |
```cpp
template <typename T, bool isSetMask = true>
__aicore__ inline void WholeReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const uint64_t mask[], const int32_t repeatTime, const int32_t dstRepStride, const int32_t srcBlkStride,
    const int32_t srcRepStride);
template <typename T, bool isSetMask = true>
__aicore__ inline void WholeReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const int32_t mask, const int32_t repeatTime, const int32_t dstRepStride, const int32_t srcBlkStride,
    const int32_t srcRepStride);
```
⚠️ 910B 的 `WholeReduceSum` **没有** `typename U = T` 模板参（那是 3510/5102/3003/3113 分支，行 144-147）。

**★ 补充：`adv_api` 的 pattern 驱动 `ReduceSum`（MGS/按行按列归约时更好用）** 🅰
`$A/x86_64-linux/asc/include/adv_api/reduce/reduce.h:216-217`：
```cpp
template <class T, class pattern, bool isReuseSource = false>
__aicore__ inline void ReduceSum(const LocalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor,
    const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t srcShape[], bool srcInnerPad)
```
`pattern` 取值 = `AscendC::Pattern::Reduce::{R, RA, AR, ARA, ARAR, ARARA, ARARAR, ARARARA, ARARARAR, ARARARARA, RAR, RARA, RARAR, RARARA, RARARAR, RARARARA}`
（`$A/x86_64-linux/asc/include/adv_api/reduce/reduce_common.h:29-44`，
注释原文：「**R means reduce axis, A means non-reduce axis**，each A/R represents a dimension」）🅰
**`ReduceSum<float, Pattern::Reduce::RA>(...)` = 沿最后一维归约**（n×n 矩阵按行求和）；
`AR` = 沿第一维（按列）。**对 MGS 的「列内积/列范数」比裸 `ReduceSum` 更省心**（但也多一层模板）。
同目录还有 `sum.h`（`Sum<T, reduceDim=-1>`）/ `mean.h` / `reduce_xor_sum.h`，及各自 `*_tiling.h`。

### 2.12 `DataCopy` — GM↔UB 搬运 🅰 ⭐

| 项 | 内容 |
|---|---|
| 头文件 | `$A/x86_64-linux/asc/include/basic_api/kernel_operator_data_copy_intf.h` |
| 行号 | Level 2（count）：**224-226**（GM→UB）/ **235-237**（UB→GM）/ **246-248**（UB↔UB）；<br>Level 0（2D `DataCopyParams`）：**126-128**（UB→GM）/ **140-142**（UB→UB）<br>Level 0（GM→UB + `DataCopyParams`）见 `__inout_pipe__(MTE2)` 重载族 |
```cpp
template <typename T>
__aicore__ inline __inout_pipe__(MTE2) void DataCopy(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                                     const uint32_t count);
template <typename T>
__aicore__ inline __inout_pipe__(MTE3) void DataCopy(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
                                                     const uint32_t count);
template <typename T>
__aicore__ inline void DataCopy(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
                                const DataCopyParams& repeatParams);
template <typename T>
__aicore__ inline void DataCopy(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                                const uint32_t count);
```
**约束**：`count` 单位为**元素**；底层是 32B block 搬运，
`count * sizeof(T) % 32 != 0`（fp32 即 `count % 8 != 0`）时**尾块行为不可依赖** → 用 `DataCopyPad`。
`DataCopyParams` 的 `blockLen` 单位是 **block（32B）**，`srcStride/dstStride` 也是 block（见 §3.1）。

**可用性核对（910B）**：`Ascend910B1.ini:152-158` 🅱 列出的搬运 intrinsic：
`Intrinsic_data_move_out2l1 / out2l0a / out2l0b / l12l0a / l12l0b / l12out / l12bt /
transpose_l12l0a / transpose_l12l0b` —— 覆盖 GM/HBM↔UB 的全路径。

### 2.13 `DataCopyPad` — 带 padding 的搬运 🅰 ⭐（**n 非 8 倍数时唯一正确解**）

| 项 | 内容 |
|---|---|
| 头文件 | 同 2.12 |
| 行号 | 910B 走 **`#else`**：**369-373**（GM→UB，`DataCopyParams`）/ **375-378**（UB→GM）<br>扩展参版：**393-397**（GM→UB，`DataCopyExtParams`）/ **415-418**（UB→GM）<br>TensorTrait 版：**402-407**；UB↔UB：**381-383** / **421-423** |
```cpp
template <typename T>
__aicore__ inline __inout_pipe__(MTE2) void DataCopyPad(const LocalTensor<T>& dst,
                                                        const GlobalTensor<T>& src,
                                                        const DataCopyParams& dataCopyParams,
                                                        const DataCopyPadParams& padParams);

template <typename T>
__aicore__ inline __inout_pipe__(MTE3) void DataCopyPad(const GlobalTensor<T>& dst,
                                                        const LocalTensor<T>& src,
                                                        const DataCopyParams& dataCopyParams);

template <typename T>
__aicore__ inline __inout_pipe__(MTE2) void DataCopyPad(const LocalTensor<T>& dst,
                                                        const GlobalTensor<T>& src,
                                                        const DataCopyExtParams& dataCopyParams,
                                                        const DataCopyPadExtParams<T>& padParams);

template <typename T>
__aicore__ inline __inout_pipe__(MTE3) void DataCopyPad(const GlobalTensor<T>& dst,
                                                        const LocalTensor<T>& src,
                                                        const DataCopyExtParams& dataCopyParams);

template <typename T>
__aicore__ inline void DataCopyPad(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                                        const DataCopyParams& dataCopyParams, const Nd2NzParams& nd2nzParams);
```
补充：`SetPadValue`（行 **425-426**）：
```cpp
template <typename T, TPosition pos = TPosition::MAX>
__aicore__ inline void SetPadValue(T paddingValue);
```
**910B 专属可用性**：`Ascend910B1.ini:125 123=Intrinsic_data_move_pad|uint8,int8,uint16,int16,float16,int32,float32,uint32,bfloat16` 🅱
→ **fp32 的 `data_move_pad` 在 910B 上存在**，`DataCopyPad` 可用。✅

### 2.14 `SetValue` / `GetValue` — UB 张量标量读写 🅰

| 项 | 内容 |
|---|---|
| 头文件 | `$A/x86_64-linux/asc/include/basic_api/kernel_tensor.h` |
| 行号 | `LocalTensor` 类定义 **133**；`GetValue` **159**；`SetValue` **162-163**；<br>`GlobalTensor` 类 **234**，`GetValue` **246/249**，`SetValue` **252** |
```cpp
template <typename T> class LocalTensor : public BaseLocalTensor<T>, public BaseTensorTraitTensor<T> {
  ...
    __aicore__ inline __inout_pipe__(S) PrimType GetValue(const uint32_t index) const;
    template <typename S> __aicore__ inline __inout_pipe__(S)
        void SetValue(const uint32_t index, const S value) const;
  ...
    __aicore__ inline uint32_t GetSize() const;      // 行 177
    __aicore__ inline void SetSize(const uint32_t size);  // 行 176
};
```
- `__inout_pipe__(S)` = **标量流水**。`GetValue` 用在 V 流水的循环里会插入 S↔V 同步，
  **不要在热循环里逐元素 `GetValue`**（`a_pq`、`c`、`s` 这类单点读取可以，整列循环不行）。
- `GetValue` 有 `#if ASCENDC_CPU_DEBUG` 双形态（行 145 CPU 侧 / 159 设备侧），**CPU 仿真下签名一致但实现不同**。
- `operator()`（行 160）返回 `__ubuf__ PrimType&`，等价于 `GetValue/SetValue` 的原址引用。

### 2.15 `GetTensorC` — Matmul 取结果 🅰

| 项 | 内容 |
|---|---|
| 头文件 | `$A/x86_64-linux/asc/include/adv_api/matmul/matmul.h`（声明）；实现 `.../adv_api/matmul/matmul_client.h` |
| 行号 | `matmul.h` **297**（→`LocalTensor`）/ **307**（→`GlobalTensor`）/ **318**（→GM + co2Local） |
```cpp
    __aicore__ inline void GetTensorC(const LocalTensor<DstT>& co2Local, uint8_t enAtomic = 0,
        bool enSequentialWrite = false);
    __aicore__ inline void GetTensorC(const GlobalTensor<DstT>& gm, uint8_t enAtomic = 0,
        bool enSequentialWrite = false);
    __aicore__ inline void GetTensorC(const GlobalTensor<DstT> &gm, const LocalTensor<DstT> &co2Local,
        uint8_t enAtomic = 0, bool enSequentialWrite = false);
```
**关键约束**（`matmul_client.h:1132-1133` 原文）：
```cpp
        static_assert(ToMatmulConfig(MM_CFG).enableGetTensorC,
            "GetTensorC is not support when enableGetTensorC is disabled");
```
→ 必须用带 `enableGetTensorC = true` 的 `MatmulConfig`；且 `enableMixDualMaster` 打开时**直接 assert 挂掉**（`matmul_client.h:1131`）。
**对 W1/W2 的意义**：原型阶段（纯 AIV、不做 AIC/Cube）**用不到 `GetTensorC`** —— 它是给 MIX AIC 1:2 的
性能阶段（CUBE 做 V·Q GEMM）预留的。W1/W2 **不要为了它引入 Matmul**。

### 2.16 `Broadcast` — numpy 广播 🅰 ⚠️（**不在 basic_api**）

| 项 | 内容 |
|---|---|
| 头文件 | **`$A/x86_64-linux/asc/include/adv_api/pad/broadcast.h`**（逻辑路径 `tikcfw/lib/pad/broadcast.h`） |
| 行号 | `dim/axis` 版 **42-47**（带 tmp buffer）/ **57-62**（无 tmp buffer）；`constRank` 版 **91-97**（**仅 3510/5102/3003/3113**） |
| include | `#include "pad/broadcast.h"`（**不在 `kernel_operator.h` 的传递闭包内**，必须显式包含） |
```cpp
template <typename T, int32_t dim, int32_t axis, bool isReuseSource = false>
__aicore__ inline void Broadcast(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal,
    const uint32_t dstShape[dim], const uint32_t srcShape[dim], LocalTensor<uint8_t>& sharedTmpBuffer)
{
    BroadCast<T, dim, axis, isReuseSource>(dstLocal, srcLocal, dstShape, srcShape, sharedTmpBuffer);
}

template <typename T, int32_t dim, int32_t axis, bool isReuseSource = false>
__aicore__ inline void Broadcast(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal,
    const uint32_t dstShape[dim], const uint32_t srcShape[dim])
{
    BroadCast<T, dim, axis, isReuseSource>(dstLocal, srcLocal, dstShape, srcShape);
}
```
守卫（行 **28-29**）原文：
```cpp
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201 || __NPU_ARCH__ == 2002 || __NPU_ARCH__ == 3510 || __NPU_ARCH__ == 5102 || \
    __NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113)
```
→ **910B（2201）在放行列表内**，可用 ✅。但语义是「把低维张量按 numpy 规则扩到 `dstShape`」，
**对 Jacobi「把 1×n 行向量加到 n×n 矩阵的每一行」不是最直接的**；
该场景更贴的是 `Adds/Muls`（标量）或 `Add(dst, A, rowTmp, BinaryRepeatParams{dstRepStride=1,...})` 手工设 stride。

### 2.17 `Select` — 按掩码选择 🅰

| 项 | 内容 |
|---|---|
| 头文件 | `$A/x86_64-linux/asc/include/basic_api/kernel_operator_vec_cmpsel_intf.h` |
| 行号 | `mask[]` **176-179**；`mask` **182-185**；`SELMODE` 模板版 **187-189**；单 src 版 **191-193**；Level 2 **207 / 230 / 236 / 252** |
```cpp
template <typename T, typename U, bool isSetMask = true>
__aicore__ inline void Select(const LocalTensor<T>& dst, const LocalTensor<U>& selMask,
    const LocalTensor<T>& src0, const LocalTensor<T>& src1, SELMODE selMode, uint64_t mask[],
    uint8_t repeatTime, const BinaryRepeatParams& repeatParams);

template <typename T, SELMODE selMode>
__aicore__ inline void Select(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
    const LocalTensor<T>& src1, uint8_t repeatTime, const BinaryRepeatParams& repeatParams);

template <typename T, typename U>
__aicore__ inline void Select(const LocalTensor<T>& dst, const LocalTensor<U>& selMask,
    const LocalTensor<T>& src0, uint8_t repeatTime, const BinaryRepeatParams& repeatParams);
```
`SELMODE`（`kernel_type.h`）：`SELMODE::VSEL_CMPMASK_SPR` / `VSEL_TENSOR_SCALAR_MODE` / `VSEL_TENSOR_TENSOR_MODE`。
**Jacobi 用途**：UPLO 补全时「选中的三角保留、另一三角取转置」可以走 `Select`，
但更省的是 `DataCopy` 时按行 stride 跳过 —— 见 §3.4。

### 2.18 `Compare` — 逐元素比较，出 bit mask 🅰

| 项 | 内容 |
|---|---|
| 头文件 | 同 2.17 |
| 行号 | `mask[]` **56-59**；`mask` **61-64**；无 dst 版（写内部 CMPMASK 寄存器）**66-69 / 71-74**；Level 2 **85-87** |
```cpp
template <typename T, typename U, bool isSetMask = true>
__aicore__ inline void Compare(const LocalTensor<U>& dst, const LocalTensor<T>& src0,
    const LocalTensor<T>& src1, CMPMODE cmpMode, const uint64_t mask[], uint8_t repeatTime,
    const BinaryRepeatParams& repeatParams);

template <typename T, typename U>
__aicore__ inline void Compare(const LocalTensor<U>& dst, const LocalTensor<T>& src0,
    const LocalTensor<T>& src1, CMPMODE cmpMode, uint32_t count);
```
配套（行 **90 / 93**）：
```cpp
template <typename T> __aicore__ inline void GetCmpMask(const LocalTensor<T>& dst);
template <typename T> __aicore__ inline void SetCmpMask(const LocalTensor<T>& src);
```
**关键陷阱**：`dst` 的类型 `U` **不是** 元素类型 —— 比较结果是 **bit mask**，
`U` 一般是 `uint8_t`。**不要把 `Compare` 的 dst 当成 float 张量去读**。
`CMPMODE`：`LT/GT/GE/LE/EQ/NE`（`kernel_type.h`）；910B intrinsic 编号 43-50 🅱 含 `vcmpv_eq/gt/ge/lt/le`。

### 2.19 `Gather` — 按偏移取元素 🅰 ⭐（列置换 / 排序后重排 Q 的列）

| 项 | 内容 |
|---|---|
| 头文件 | `$A/x86_64-linux/asc/include/basic_api/kernel_operator_vec_gather_intf.h` |
| 行号 | `Gatherb`（**按 block 粒度**）**46-48**；`Gather` Level 0 mask **61-64**；mask[] **77-80**；**Level 2 91-93** |
```cpp
template <typename T>
__aicore__ inline void Gather(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const LocalTensor<uint32_t>& srcOffset, const uint32_t srcBaseAddr, const uint64_t mask,
    const uint8_t repeatTime, const uint16_t dstRepStride);

template <typename T>
__aicore__ inline void Gather(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const LocalTensor<uint32_t>& srcOffset, const uint32_t srcBaseAddr, const uint64_t mask[],
    const uint8_t repeatTime, const uint16_t dstRepStride);

template <typename T>
__aicore__ inline void Gather(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const LocalTensor<uint32_t>& srcOffset, const uint32_t srcBaseAddr, const uint32_t count);
```
**910B 可用性**：`Ascend910B1.ini:117 117=Intrinsic_vgather|int16,uint16,float16,float32,int32,uint32` 🅱 ✅
**约束**：
- Level 0 的 `srcOffset` 单位是 **元素**；`srcBaseAddr` 是**基地址**（不是字节！文档注释写 "base address of src"）。
- `dstRepStride` 单位 block；`Gatherb` 是 **32B block 粒度**，取元素必用普通 `Gather`。
- **Jacobi 收尾的「非降序排序 + Q 列同步置换」用 `Gather` 最直接**：
  `Gather(Wsorted, W, idxTensor, 0, n)` + `Gather(Qperm, Q, idxTensor2, 0, n*n)`（索引按列展开）。
  但**逐元素 gather 的带宽是 4B/元素**，n² 次 —— 对 n=512（262144 元素）单次约 1MB/核，可接受。
- 备选 `GatherMask`（`..._vec_gather_mask_intf.h:35 / 40`，mask 驱动）。

### 2.20 转置家族 🅰 ⚠️ **三条路径的命运完全不同（本条已修正一次，见文末"修正记录"）**

三个同名/近名 API 在 910B 上的可用性**截然不同**，必须分清楚：

#### (a) `Transpose(dst, src)` —— 16×16 UB 转置 ⛔ **910B 上 fp32 一定错**

| 项 | 内容 |
|---|---|
| 声明头 | `$A/x86_64-linux/asc/include/basic_api/kernel_operator_vec_transpose_intf.h` 行 **44** |
| 断言位置 | `$A/x86_64-linux/asc/impl/basic_api/kernel_operator_vec_transpose_intf_impl.h` 行 **59-66** |
| **真因（底层）** | `$A/x86_64-linux/asc/impl/basic_api/dav_c220/kernel_operator_vec_transpose_impl.h:269, 273-278` |
```cpp
// intf_impl.h:64-66
    ASCENDC_ASSERT((SupportType<PrimT<T>, int16_t, uint16_t, half>()),
        {KERNEL_LOG(KERNEL_ERROR, "Failed to check dtype in Transpose, current api support dtype combination is "
        "src and dst both: int16_t, uint16_t, half");});
```
**决定性证据 —— c220 实现直接把指针强转成 `uint16_t*`**（原文 269/273-278）：
```cpp
    vtranspose((__ubuf__ uint16_t*)dst, (__ubuf__ uint16_t*)src);
...
template <typename T> __aicore__ inline void TransposeImpl(__ubuf__ T* dst, __ubuf__ T* src)
{
    if ASCEND_IS_AIV {
        TransposeIntrinsicsImpl((__ubuf__ uint16_t*)dst, (__ubuf__ uint16_t*)src);
    }
}
```
→ `vtranspose` 是**16-bit 专用**指令；交叉证据 `Ascend910B1.ini:148 67=Intrinsic_vtranspose|uint16,int16,float16` 🅱 **无 float32**。
**即使断言被绕过（Release 编译下 `ASCENDC_ASSERT` 可能不生效），fp32 也会被当成 uint16 对处理 → 结果全错且不报错。**
**⛔ 结论：`Transpose<float>(dst, src)` 在 910B 上禁止使用。**

#### (b) `TransDataTo5HD` —— 16 路 5HD 批量转置 ✅ **910B 上 fp32 可用！**（**对本条做修正**）

| 项 | 内容 |
|---|---|
| 声明头 | `kernel_operator_vec_transpose_intf.h` 行 **60-62**（`LocalTensor` 数组）/ **64-66**（裸地址数组）/ **72-74**（`uint64_t` 张量版） |
| 实现头 | `$A/x86_64-linux/asc/impl/basic_api/kernel_operator_vec_transpose_intf_impl.h` 行 **89-107** |
| **c220 底层** | `$A/.../dav_c220/kernel_operator_vec_transpose_impl.h` 行 **30/37/44/111/119/127**（`scatter_vnchwconv_b32`）/ **51/58/65/135/143/151**（`_b16`）/ **74-83/160-169**（`_b8`） |
```cpp
template <typename T>
__aicore__ inline __check_sync_alias__ void TransDataTo5HD(const LocalTensor<T> (&dstList)[NCHW_CONV_ADDR_LIST_SIZE],
    const LocalTensor<T> (&srcList)[NCHW_CONV_ADDR_LIST_SIZE], const TransDataTo5HDParams& nchwconvParams)
{
#if ASCENDC_CPU_DEBUG
    if (!CheckFunTransDataTo5HD(dstList, srcList, nchwconvParams, "TransDataTo5HD")) { ... }
#endif
    __ubuf__ PrimT<T>* dstAddrList[NCHW_CONV_ADDR_LIST_SIZE];
    __ubuf__ PrimT<T>* srcAddrList[NCHW_CONV_ADDR_LIST_SIZE];
    for (int32_t i = 0; i < NCHW_CONV_ADDR_LIST_SIZE; i++) {
        dstAddrList[i] = (__ubuf__ PrimT<T>*)dstList[i].GetPhyAddr();
        srcAddrList[i] = (__ubuf__ PrimT<T>*)srcList[i].GetPhyAddr();
    }
    TransDataTo5HDImpl(dstAddrList, srcAddrList, nchwconvParams);
}
```
**关键**：`TransDataTo5HD` 的函数体 **没有任何 dtype 断言**；c220 的 `TransDataTo5HDImpl` 按 `sizeof(T)` 分派到
`scatter_vnchwconv_b32`（4 字节 = fp32/int32/uint32）—— 交叉证据
`Ascend910B1.ini:104 104=Intrinsic_vnchwconv|int16,uint16,int8,uint8,float16,int32,uint32,float32` 🅱 **含 float32**。
（我早先误把 `impl.h:145-149` 的断言算到 `TransDataTo5HD` 头上 —— 那一处实际在
`Transpose(dst, src, sharedTmpBuffer, TransposeParamsExt)` 重载内、且被 `#if (3510||5102)` 分支保护，
910B 走 `#else` 只要 `uint16_t`。**已修正**。）

`TransDataTo5HDParams` 🅰（`$A/x86_64-linux/asc/include/basic_api/kernel_struct_transpose.h:65-82`）：
```cpp
struct TransDataTo5HDParams {
    constexpr __aicore__ TransDataTo5HDParams() = default;
    constexpr __aicore__ TransDataTo5HDParams(const bool dstHighHalfIn, const bool srcHighHalfIn,
        const uint8_t repeatTimesIn, const uint16_t dstRepStrideIn, const uint16_t srcRepStrideIn)
        : dstHighHalf(dstHighHalfIn), srcHighHalf(srcHighHalfIn), repeatTimes(repeatTimesIn),
          dstRepStride(dstRepStrideIn), srcRepStride(srcRepStrideIn) {}

    bool dstHighHalf = false;
    bool srcHighHalf = false;
    uint8_t repeatTimes = 1;
    uint16_t dstRepStride = 0;   // in 32B blocks
    uint16_t srcRepStride = 0;
};
```
`NCHW_CONV_ADDR_LIST_SIZE = 16`（一次最多 16 个地址）。**fp32 下每 16 个 float 只覆盖 8 个逻辑元素**，
所以地址列表要**成对构造**（见下方 (c) 的官方代码）。

#### (c) ★ `AscendC::Transpose(dst, src, tmpBuffer, TransposeType::TRANSPOSE_ND2ND_ONLY, tiling)` ✅ **910B 上 fp32 可用**（**新增发现**）

| 项 | 内容 |
|---|---|
| 头文件 | `$A/x86_64-linux/asc/include/adv_api/transpose/confusion_transpose.h` 行 **46-51**（带 tmp）/ **64-73**（自动 `PopStackBuffer`） |
| 架构守卫 | `confusion_transpose.h:29-30` → `2201 \|\| 2002 \|\| 3510 \|\| 5102 \|\| 3003 \|\| 3113` **含 910B ✅** |
| 910B 实现路径 | `$A/.../impl/adv_api/detail/transpose/confusion_transpose/confusion_transpose_common_impl.h:107-158`（`#else` 分支）→ `TRANSPOSE_ND2ND_ONLY` 在 **155-157** |
| **fp32 实证** | `$A/.../confusion_transpose/confusion_transpose_base_impl.h:446-477` |
```cpp
// common_impl.h:155-157 —— scene 7：{shape:[H, W], format:"ND"} --> {shape:[W, H], format:"ND"}
    else if (transposeType == TransposeType::TRANSPOSE_ND2ND_ONLY) {
        ConfusionTransposeOnly(dstTensor, srcTensor, reinterpret_cast<ConfusionTransposeOnlyTiling&>(tiling));
    }
```
```cpp
// base_impl.h:446-477 —— ★ 显式处理 sizeof(T)==sizeof(float)
template <typename T>
__aicore__ inline void ConfusionTransposeOnlyCompute(
    const LocalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor, ConfusionTransposeOnlyTiling& tiling)
{
    uint64_t dstLocalList[NCHW_CONV_ADDR_LIST_SIZE];
    uint64_t srcLocalList[NCHW_CONV_ADDR_LIST_SIZE];
    TransDataTo5HDParams transDataParams;
    transDataParams.repeatTimes = tiling.repeat;
    transDataParams.dstRepStride = transDataParams.repeatTimes > 1 ? tiling.stride : 0;
    transDataParams.srcRepStride = transDataParams.repeatTimes > 1 ? 1 : 0;
    for (int32_t i = 0; i < tiling.highBlock; i++) {
        if constexpr (sizeof(T) == sizeof(half)) {
            for (int32_t m = 0; m < NCHW_CONV_ADDR_LIST_SIZE; m++) {
                dstLocalList[m] = (uint64_t)dstTensor[i * BLOCK_CUBE + tiling.height * m].GetPhyAddr();
            }
            for (int32_t n = 0; n < NCHW_CONV_ADDR_LIST_SIZE; n++) {
                srcLocalList[n] = (uint64_t)srcTensor[i * tiling.width * BLOCK_CUBE + tiling.width * n].GetPhyAddr();
            }
            TransDataTo5HD<T>(dstLocalList, srcLocalList, transDataParams);
        } else if constexpr (sizeof(T) == sizeof(float)) {          // ★★★ float 分支
            for (int32_t m = 0; m < NCHW_CONV_ADDR_LIST_SIZE; m = m + 2) {
                dstLocalList[m] = (uint64_t)dstTensor[i * BLOCK_CUBE + tiling.height * (m / 2)].GetPhyAddr();
                dstLocalList[m + 1] =
                    (uint64_t)dstTensor[i * BLOCK_CUBE + tiling.height * (m / 2) + tiling.blockSize].GetPhyAddr();
            }
            for (int32_t n = 0; n < NCHW_CONV_ADDR_LIST_SIZE; n++) {
                srcLocalList[n] = (uint64_t)srcTensor[i * tiling.width * BLOCK_CUBE + tiling.width * n].GetPhyAddr();
            }
            TransDataTo5HD<T>(dstLocalList, srcLocalList, transDataParams);
        }
    }
}
```
**代价**：需要 host 侧产出 `ConfusionTransposeTiling`（`optiling::ConfusionTransposeTiling`，
`$A/x86_64-linux/asc/include/adv_api/transpose/confusion_transpose_tilingdata.h:21-40`，
是 **18 个 `uint32_t param0..param17` 的黑盒结构**）。

**★ 但 host 侧的生成路径是齐的（可直接照做）** ——
`$A/x86_64-linux/asc/include/adv_api/transpose/confusion_transpose_tiling.h` 🅰：
```cpp
// :67-68 —— 先问 tmp buffer 的上下界
void GetConfusionTransposeMaxMinTmpSize(const ge::Shape& srcShape, const uint32_t typeSize,
    const uint32_t transposeTypeIn, uint32_t& maxValue, uint32_t& minValue);

// :73-91 —— 注释原文：stackBufferSize in uint of Byte；
//            "stackBufferSize should be greater than min tmpSize from GetTransposeMaxMinTmpSize"
void GetConfusionTransposeTilingInfo(const ge::Shape& srcShape, const uint32_t stackBufferSize, const uint32_t typeSize,
    const uint32_t transposeTypeIn, optiling::ConfusionTransposeTiling& tiling);          // :84-85

void GetConfusionTransposeOnlyTilingInfo(const ge::Shape& srcShape, const uint32_t stackBufferSize,
    const uint32_t typeSize, optiling::ConfusionTransposeTiling& tiling);                 // :90-91 ★ ND2ND 专用
// 另有 AscendC::tiling:: 命名空间的同名重载（:93-100）
```
**→ 落地配方（W3 host + W1/W2 kernel 两行对接）**：
```cpp
// host（op_host/linalg_eigh.cpp 的 TilingFunc 内）
uint32_t maxTmp = 0, minTmp = 0;
AscendC::GetConfusionTransposeMaxMinTmpSize(ge::Shape({n, n}), sizeof(float),
                                           (uint32_t)TransposeType::TRANSPOSE_ND2ND_ONLY, maxTmp, minTmp);
// 按 minTmp（字节）在 UB 预算里划一块 tmp，并把它的字节数传给下一行
AscendC::GetConfusionTransposeOnlyTilingInfo(ge::Shape({n, n}), /*stackBufferSize=*/tmpBytes,
                                             sizeof(float), tiling->transposeTiling);
// kernel
AscendC::Transpose(dst, src, tmpBuf, TransposeType::TRANSPOSE_ND2ND_ONLY, tilingData.transposeTiling);
```
⚠️ 前提：`tiling` 结构体里要能塞下 `ConfusionTransposeTiling`（18×uint32 = 72 B）——
`LinalgEighTilingData` 目前**没有**这个字段（架构契约 §3.1），**要加就得走"追加字段"的流程（且需 W3 与指挥官确认）**。
⚠️ `GetConfusionTransposeOnlyTilingInfo` 对 `n` 非 16 对齐时的行为**未验证**（`api_reference.md` §6 U9 / `samples_survey.md` B-U6）。

#### (d) 其它可用的 fp32 格式变换
`DataCopy` + `Nd2NzParams`（`kernel_operator_data_copy_intf.h:92-94`）/ `Nz2NdParamsFull`（**256-258**）——
910B 有 `Intrinsic_data_move_out2l1_nd2nz|...f32...`（`Ascend910B1.ini:157`）🅱。

**→ 给 W1/W2 的决策建议（按优先级）**
1. **不要用 (a) `Transpose(dst,src)`** —— fp32 静默错误。
2. **Q 的列置换** → 用 `Gather`（§2.19，最简单、无需 tiling）。
3. **A 的对称写回** → 在**写入时就按列组织**，不要先转置。
4. 若**确实**需要真转置（例如 MGS 里的 `QᵀQ`）→
   **(c) `Transpose(..., TRANSPOSE_ND2ND_ONLY, tiling)` 是 910B 上唯一官方支持的 fp32 通用 2-D 转置**，
   但需要 host 出 tiling；否则**优先改用 `Matmul`（CUBE 天然会转置 A/B）**。

### 2.21 `SetAtomicAdd` — GM 原子累加 🅰

| 项 | 内容 |
|---|---|
| 头文件 | `$A/x86_64-linux/asc/include/basic_api/kernel_operator_set_atomic_intf.h` |
| 行号 | `SetAtomicAdd` **33-34**；`SetAtomicType` **30-31**；`DisableDmaAtomic` **36**；`SetAtomicNone` **39**（**已废弃**，注释原文「please use DisableDmaAtomic instead」）；`SetAtomicMax` **41-42**；`SetAtomicMin` **44-45** |
```cpp
template <typename T>
__aicore__ inline void SetAtomicType();

template <typename T>
__aicore__ inline void SetAtomicAdd();

__aicore__ inline void DisableDmaAtomic();

// SetAtomicNone has been updated, please use DisableDmaAtomic instead.
__aicore__ inline void SetAtomicNone();
```
**约束/语义**：设置后，**后续的 DMA（`DataCopy` UB→GM）** 对 GM 做原子加，直到 `DisableDmaAtomic()`。
**Jacobi 用法**：**本设计不需要**（分核维度 = batch，**无跨核通信**，见架构契约 §4）。
若未来 MIX AIC 拆分导致多个核写同一 GM 区域，才需要它。**误用会静默改变所有后续 DataCopy 的语义** →
建议 W1/W2 **一律不要调用**，除非明确需要。

### 2.22 `LocalTensor` — UB 张量句柄 🅰

| 项 | 内容 |
|---|---|
| 头文件 | `$A/x86_64-linux/asc/include/basic_api/kernel_tensor.h` |
| 行号 | 类定义 **133**；构造 `LocalTensor<T>(TPosition pos, uint32_t addr, uint32_t tileSize)` **171**；`LocalTensor<T>(uint32_t addr, const U& layout)` **172-173**；`LocalTensor<T>(uint32_t addr)` **174**；`GetPosition()` **175**；`SetSize/GetSize` **176/177**；`GetPhyAddr()` **157-158** |
```cpp
template <typename T> class LocalTensor : public BaseLocalTensor<T>, public BaseTensorTraitTensor<T> {
public:
    using PrimType = PrimT<T>;
    __aicore__ inline LocalTensor<T>() {};
    ...
    __aicore__ inline LocalTensor<T>(TPosition pos, uint32_t addr, uint32_t tileSize);
    template <typename U> __aicore__ inline LocalTensor<T>(uint32_t addr, const U& layout);
    __aicore__ inline LocalTensor<T>(uint32_t addr);
    __aicore__ inline int32_t GetPosition() const;
    __aicore__ inline void SetSize(const uint32_t size);
    __aicore__ inline uint32_t GetSize() const;
```
**关键**：`T` 可以是 `float` 也可以是 `TensorTrait<float>`（`PrimT<T>` 取原始类型，`kernel_tensor.h:135`）。
**写 kernel 建议**：**`LocalTensor<float>`（原始类型）**，避免 trait 层的额外模板复杂度。
⚠️ `GetLength()`（**179-181**）与 `SetAddrWithOffset`（**166-169**）**已标记 `[[deprecated]]`**，不要用。

### 2.23 `TBuf` — 裸 UB 缓冲（无同步） 🅰

| 项 | 内容 |
|---|---|
| 头文件 | `$A/x86_64-linux/asc/include/basic_api/kernel_tpipe.h` |
| 行号 | 类定义 **176**；`Get` **179-180**；`GetWithOffset` **181**；`EnQue/DeQue/AllocTensor/FreeTensor` **183-190** |
```cpp
template <TPosition pos = TPosition::LCM> class TBuf : public TQueBind<pos, pos, 0, 0> {
public:
    __aicore__ inline TBuf() = default;
    template <typename T> __aicore__ inline LocalTensor<T> Get();
    template <typename T> __aicore__ inline LocalTensor<T> Get(uint32_t len);
    template <typename T> __aicore__ inline LocalTensor<T> GetWithOffset(uint32_t size, uint32_t bufOffset);
    ...
};
```
**语义**：`TBuf` = depth 0 的 queue，**不生成同步事件**。
→ **适合 Jacobi 的 A（n² fp32）与 Q（n² fp32）常驻缓冲**：全程只有一次载入/写出，
不需要 ping-pong，用 `TBuf` 比 `TQue` 省事件且语义更清晰。
**但**：多次读写同一 `TBuf` 之间**必须自己保证同步**（或在 kernel 里靠 `PipeBarrier`/事件）。

### 2.24 `TPipe` — 缓冲管理器 🅰

| 项 | 内容 |
|---|---|
| 头文件 | 同 2.23 |
| 行号 | 类定义 **400**；`Init()` **404**；`InitBuffer(T& que, uint8_t num, uint32_t len)` **405**；`InitBuffer(TBuf<pos>& buf, uint32_t len)` **408**；`InitBufPool` **409-410**；`AllocEventID/ReleaseEventID/FetchEventID` **411-414** |
```cpp
class TPipe : public TPipeBase {
public:
    __aicore__ inline TPipe();
    __aicore__ inline ~TPipe();
    __aicore__ inline void Init();
    template <class T> __aicore__ inline bool InitBuffer(T& que, uint8_t num, uint32_t len);
    template <TPosition pos> __aicore__ inline bool InitBuffer(TBuf<pos>& buf, uint32_t len);
    ...
};
```
**注意**：`InitBuffer` 的 `len` 单位是 **字节**（不是元素）。
`GetAbsAddr`（**415-419**）已 `[[deprecated]]`。
`InitSpmBuffer / WriteSpmBuffer / ReadSpmBuffer`（**436-450**）是 **spill 到 GM workspace** 的机制
→ **对 W2 的 GM 分块模式可能有价值**（UB 装不下 A 时把中间结果溢出到 workspace），值得 W2 评估。

### 2.25 `TQue` — 带同步的乒乓队列 🅰

| 项 | 内容 |
|---|---|
| 头文件 | 同 2.23 |
| 行号 | 类定义 **162** |
```cpp
// Template Args:
// pos - position for queue, such as VECIN/VECOUT/A1...
// mask - the 0th bit is nd2nz, 1 means data trans from nd format to nz format
//        the 1st bit is nz2nd, 1 means data trans from nz format to nd format
template <TPosition pos, int32_t depth, auto mask = 0>
class TQue : public TQueBind<GetBufferLogicPos(pos, true), GetBufferLogicPos(pos, false), depth, mask> {
public:
    __aicore__ inline TQue() = default;
```
（注释原文见 `kernel_tpipe.h:157-161`）

### 2.26 `TQueBind` — 队列基类 🅰

| 项 | 内容 |
|---|---|
| 头文件 | 同 2.23 |
| 行号 | 类定义 **47**；`AllocTensor` **53-57**；`FreeTensor` **59**；`EnQue` **60-63**；`DeQue` **64-67**；`VacantInQue/HasTensorInQue/GetTensorCountInQue/HasIdleBuffer` **68-71** |
```cpp
template <TPosition src, TPosition dst, int32_t depth, auto mask = 0> class TQueBind {
public:
    __aicore__ inline TQueBind();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    template <typename T> __aicore__ inline __sync_noalias__ LocalTensor<T> AllocTensor();
#else
    template <typename T> __aicore__ inline __sync_alias__ LocalTensor<T> AllocTensor();
#endif
    template <typename T> __aicore__ inline void FreeTensor(LocalTensor<T>& tensor);
    template <typename T> __aicore__ inline bool EnQue(const LocalTensor<T>& tensor);
    template <typename T> __aicore__ inline void DeQue(LocalTensor<T>& tensor);
    template <typename T> __aicore__ inline LocalTensor<T> DeQue();
```
**910B 走 `#else`**：`AllocTensor` 带 `__sync_alias__`（不是 `__sync_noalias__`）。

### 2.27 `GetBlockIdx` — 当前核号 🅰

| 项 | 内容 |
|---|---|
| 头文件 | `$A/x86_64-linux/asc/include/basic_api/kernel_operator_sys_var_intf.h` |
| 行号 | **37** |
```cpp
__aicore__ inline int64_t GetBlockIdx();
```
**返回 `int64_t`**（不是 `uint32_t`！）。**无参数**（不是 CUDA 的 `blockIdx.x`）。

### 2.28 `GetBlockNum` — 本次启动的核数 🅰

| 项 | 内容 |
|---|---|
| 头文件 | 同 2.27 |
| 行号 | **35** |
```cpp
__aicore__ inline int64_t GetBlockNum();
```
**重要语义**：返回的是**本次 kernel 启动实际用的核数 = host 侧 `context->SetBlockDim(n)`**，
**不是**芯片的物理 AIV 总数。→ 与架构契约 §4 的 `aivCores` 一致：**两者相等**，kernel 内用
`GetBlockNum()` 即可拿到 `aivCores`，**不需要**把 `aivCores` 也塞进 tiling（但塞了也无害）。
其他 sys_var（同头文件）：`GetSubBlockIdx()` **39**、`GetTaskRatio()` **41**、
`GetDataBlockSizeInBytes()` **43-46**（返回 `ONE_BLK_SIZE`=32，**`constexpr`**）、
`GetArchVersion(uint32_t&)` **48**、`GetSubBlockNum()` **50**、`GetProgramCounter()` **52**、`Trap()` **54**、
`GetSystemCycle()` **56**。

⚠️ **`GetUBSizeInBytes()`（行 69-72）在 910B 上不可用** —— 守卫是
`#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 5102) || (__NPU_ARCH__ == 3003) || (__NPU_ARCH__ == 3113) || (__NPU_ARCH__ == 3510))`（行 **66-68**），**不含 2201**。
`GetVecLen()`（**74-77**）与 `GetRuntimeUBSize()`（**79+**）在同一守卫块内 → **同样不可用**。
**→ UB 容量只能从 host 侧 `platform.GetCoreMemSize(CoreMemType::UB, ub)` 拿，再写进 tiling。**

### 2.29 补充：`GatherMask`（表外但常用） 🅰

| 项 | 内容 |
|---|---|
| 头文件 | `$A/x86_64-linux/asc/include/basic_api/kernel_operator_vec_gather_mask_intf.h` |
| 行号 | **35**（mask[] 形态）/ **40**（mask 计数形态） |
| 用途 | 按 mask 位把元素「紧凑」到 dst —— 可用于「挑出选中三角」的紧凑化 |

### 2.30 表外重要：`Axpy` / `Brcb` 🅰

- **`Axpy`**（`..._vec_binary_intf.h`，`Ascend910B1.ini:143 28=Intrinsic_vaxpy|f16f16f16,f32f32f32,f32f16f16,float16,float32`）🅱
  → `dst = src0 * scalar + dst`，**这正是 Jacobi 列更新 `a_kp' = c·a_kp − s·a_kq` 的两步合并形态**
  （第一步 `Muls(tmp, a_kq, -s)`，第二步 `Axpy(a_kp, tmp, c)`）——**建议 W1/W2 优先评估**。
- **`Brcb`**（`$A/x86_64-linux/asc/include/basic_api/kernel_operator_vec_brcb_intf.h:43-44`）
  `void Brcb(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const uint8_t repeatTime, const BrcbRepeatParams& repeatParams);`
  → 把 8 个 b16/b32 各广播成一个 32B block。**Jacobi 里不需要**（标量走 `Muls/Adds`）。

---

## 3. 关键结构体（W1/W2 会直接用到）

### 3.1 `DataCopyParams` 🅰
`$A/x86_64-linux/asc/include/basic_api/kernel_struct_data_copy.h:48-73`
```cpp
struct DataCopyParams {
    __aicore__ DataCopyParams() {}

    __aicore__ DataCopyParams(const uint16_t count, const uint16_t len, const uint16_t srcStrideIn,
        const uint16_t dstStrideIn)
        : blockCount(count),
          blockLen(len),
          srcStride(srcStrideIn),
          dstStride(dstStrideIn)
    {}

    uint16_t blockCount = DEFAULT_DATA_COPY_NBURST;
    uint16_t blockLen = 0;
    // srcStride and dstStride will be deprecated, use srcGap and dstGap instead.
    union {
        uint16_t srcGap = 0;
        // srcStride will be deprecated, use srcGap instead
        uint16_t srcStride;
    };

    union {
        uint16_t dstGap = 0;
        // dstStride will be deprecated, use dstGap instead
        uint16_t dstStride;
    };
};
```
**单位**：`blockLen` = **block（32B）**；`srcGap/dstGap` 也是 block。fp32 下一 block = 8 个元素。
⚠️ `srcStride/dstStride` 名字**已标记将废弃**，新代码用 `srcGap/dstGap`（同一 union 成员，二进制兼容）。

### 3.2 `DataCopyExtParams` 🅰
同文件 **188-215**
```cpp
struct DataCopyExtParams {
    __aicore__ DataCopyExtParams() {}

#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 5102))
    __aicore__ DataCopyExtParams(const uint16_t count, const uint32_t len, const int64_t srcStrideIn,
        const int64_t dstStrideIn, const uint32_t rsvIn)
#else
    __aicore__ DataCopyExtParams(const uint16_t count, const uint32_t len, const uint32_t srcStrideIn,
    const uint32_t dstStrideIn, const uint32_t rsvIn)
#endif
        : blockCount(count), blockLen(len), srcStride(srcStrideIn), dstStride(dstStrideIn), rsv(rsvIn)
    {}

    uint16_t blockCount = DEFAULT_DATA_COPY_NBURST;
    uint32_t blockLen = 0;
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 5102))
    int64_t srcStride = static_cast<int64_t>(DEFAULT_DATA_COPY_STRIDE);
    int64_t dstStride = static_cast<int64_t>(DEFAULT_DATA_COPY_STRIDE);
#else
    uint32_t srcStride = DEFAULT_DATA_COPY_STRIDE;
    uint32_t dstStride = DEFAULT_DATA_COPY_STRIDE;
#endif
    uint32_t rsv = 0; // reserved information
};
```
**910B 走 `#else`**：`srcStride/dstStride` 是 **`uint32_t`**（不是 `int64_t`），
`blockLen` 单位是 **字节**（与 `DataCopyParams` 的 block 不同！）——**极易踩坑，务必注意**。

### 3.3 `DataCopyPadParams` 🅰
同文件 **171-186**
```cpp
struct DataCopyPadParams {
    __aicore__ DataCopyPadParams() {}

    __aicore__ DataCopyPadParams(const bool isPadValue, const uint8_t leftPadValue, const uint8_t rightPadValue,
        const uint64_t padValue)
        : isPad(isPadValue), leftPadding(leftPadValue), rightPadding(rightPadValue), paddingValue(padValue)
    {}

    bool isPad = false;
    uint8_t leftPadding = 0;
    uint8_t rightPadding = 0;
    uint64_t paddingValue = 0;
};
```

### 3.4 `BinaryRepeatParams` / `UnaryRepeatParams` 🅰
`kernel_struct_binary.h:40-...`（Binary）、`kernel_struct_unary.h:32-...`（Unary）
```cpp
struct BinaryRepeatParams {
    __aicore__ BinaryRepeatParams() {}
    __aicore__ BinaryRepeatParams(const uint8_t dstBlkStrideIn, const uint8_t src0BlkStrideIn,
        const uint8_t src1BlkStrideIn, const uint8_t dstRepStrideIn, const uint8_t src0RepStrideIn,
        const uint8_t src1RepStrideIn)
        : dstBlkStride(dstBlkStrideIn), src0BlkStride(src0BlkStrideIn), src1BlkStride(src1BlkStrideIn),
          dstRepStride(dstRepStrideIn), src0RepStride(src0RepStrideIn), src1RepStride(src1RepStrideIn)
    {}

    uint32_t blockNumber = DEFAULT_BLK_NUM;
    uint8_t dstBlkStride = DEFAULT_BLK_STRIDE;
    uint8_t src0BlkStride = DEFAULT_BLK_STRIDE;
    uint8_t src1BlkStride = DEFAULT_BLK_STRIDE;
    uint8_t dstRepStride = DEFAULT_REPEAT_STRIDE;
    uint8_t src0RepStride = DEFAULT_REPEAT_STRIDE;
    uint8_t src1RepStride = DEFAULT_REPEAT_STRIDE;
    bool repeatStrideMode = false;
    bool strideSizeMode = false;
};

struct UnaryRepeatParams {
    __aicore__ UnaryRepeatParams() {}
    __aicore__ UnaryRepeatParams(const uint16_t dstBlkStrideIn, const uint16_t srcBlkStrideIn,
        const uint8_t dstRepStrideIn, const uint8_t srcRepStrideIn)
        : dstBlkStride(dstBlkStrideIn), srcBlkStride(srcBlkStrideIn),
          dstRepStride(dstRepStrideIn), srcRepStride(srcRepStrideIn)
    {}

    uint32_t blockNumber = DEFAULT_BLK_NUM;
    uint16_t dstBlkStride = DEFAULT_BLK_STRIDE;
    uint16_t srcBlkStride = DEFAULT_BLK_STRIDE;
    uint8_t dstRepStride = DEFAULT_REPEAT_STRIDE;
    uint8_t srcRepStride = DEFAULT_REPEAT_STRIDE;
    bool repeatStrideMode = false;
    bool strideSizeMode = false;
    bool halfBlock = false;
};
```
**注意 `dstBlkStride` 在 Binary 里是 `uint8_t`、在 Unary 里是 `uint16_t`** —— 类型不一致，别抄错。

### 3.5 `ShapeInfo`（tensor trait 用，本设计**不需要**） 🅰
`kernel_tensor.h:49-98`。只有当 `LocalTensor<TensorTrait<float>>` 时才用得上。
**建议 W1/W2 用 `LocalTensor<float>` 原始类型**，回避这一层。

---

## 4. 910B 分支陷阱清单（`__NPU_ARCH__ == 2201`）

下表列出**在 910B 上不存在 / 走不同分支 / 会断言失败**的 API（全部 🅰 实读）：

| API / 特性 | 守卫条件 | 910B 结论 |
|---|---|---|
| `Transpose(dst,src)` fp32 | `ASCENDC_ASSERT(SupportType<int16_t,uint16_t,half>)`（`impl.h:64-66`）+ c220 实现 `(uint16_t*)` 强转（`dav_c220/...transpose_impl.h:269,273-278`） | ⛔ **静默错误 / 断言失败，禁止使用** |
| `TransDataTo5HD` fp32 | **无 dtype 断言**；c220 按 `sizeof(T)` 走 `scatter_vnchwconv_b32`（`dav_c220/...transpose_impl.h:30-127`） | ✅ **可用**（早先误判为不可用，已修正） |
| `Transpose(..., TRANSPOSE_ND2ND_ONLY, tiling)` fp32 | `confusion_transpose.h:29-30` 含 2201；fp32 分支在 `base_impl.h:465-475` | ✅ 可用，但需 host 出 `ConfusionTransposeTiling` |
| `adv_api/sort/sort.h` 的 `Sort` | `sort.h:26-30 / 46-48` → `#if NPU_ARCH ∈ {3510,5102,3003,3113}` | ⛔ **整个文件在 910B 上不编译**（见 `samples_survey.md` §B2） |
| `adv_api/sort/topk.h` 的 `TopK` | `topk.h:25-26` → `2201 \|\| 2002 \|\| 3510 \|\| 5102 \|\| 3003 \|\| 3113` | ✅ 可用（两套实现分支，910B 走 legacy 分支 `topk.h:217-318`） |
| `basic_api` 的 `Sort32` / `Sort<T,isFullSort>` / `MrgSort`（5 参）/ `GetMrgSortResult` | `proposal_intf_impl.h:442-493` 含 2201；c220 分派到 4 参 `VbitsortCal`/`Vmrgsort4Cal`（`dav_c220/...proposal_impl.h:48-63, 83-110`） | ✅ 可用，**仅 half/float** |
| `basic_api` 的 `MrgSort4` / `RpSort16` / `ProposalConcat` / `ProposalExtract` | c220 分派到 **3 参空壳**：`dav_c220/...proposal_impl.h:34-37 / 42-45 / 69-72 / 78-81` 全是 `ASCENDC_REPORT_NOT_SUPPORT` | ⛔ **c220 上 NOT SUPPORTED，禁止使用** |
| `GetUBSizeInBytes()` | `#if NPU_ARCH ∈ {5102,3003,3113,3510}`（`sys_var_intf.h:66-72`） | ⛔ **符号不存在** |
| `GetVecLen()` / `GetRuntimeUBSize()` | 同上守卫块 | ⛔ 不存在 |
| `Duplicate(dst, src, count)`（`dst=src[0]`） | `#if NPU_ARCH ∈ {3510,5102}`（`duplicate_intf.h:64-74`） | ⛔ 不存在（用 `Duplicate(dst, (float)v, count)`） |
| `Abs` 复数版 `Abs(dst, LocalTensor<U>&, count)` | `#if NPU_ARCH ∈ {3510,5102}`（`unary_intf.h:190-200`） | ⛔ 不存在 |
| `Sqrt` 的 `SqrtConfig` 模板参 | `#if NPU_ARCH ∈ {3510,5102}`（`unary_intf.h:305-311`） | ⛔ 无 config 参 |
| `WholeReduceSum` 的 `typename U = T` | `#if NPU_ARCH ∈ {3510,5102,3003,3113}`（`reduce_intf.h:143-147`） | ⛔ 无 U 参 |
| `DataCopy(Dn2NzParams)` | `#if NPU_ARCH ∈ {3510,5102}`（`data_copy_intf.h:96-114`） | ⛔ 不存在 |
| `DataCopy(MultiCopyParams)` / `NdDmaDci` / `SetLoopModePara` | `#if NPU_ARCH ∈ {3510,5102}`（`data_copy_intf.h:428-438`） | ⛔ 不存在 |
| `DataCopyPad` 的 `PaddingMode` 模板参 | `#if NPU_ARCH ∈ {3510,5102}`（`data_copy_intf.h:357-379, 409-419`） | ⛔ 无该模板参 |
| `DataCopyExtParams` 的 `int64_t srcStride`/`dstStride` | `#if NPU_ARCH ∈ {3510,5102}`（`kernel_struct_data_copy.h:191-197` 构造参、`:207-213` 成员） | 走 `#else` → **`uint32_t`** |
| `TQueBind::AllocTensor` 的 `__sync_noalias__` | `#if NPU_ARCH == 3510`（`kernel_tpipe.h:52-58`） | 换 `__sync_alias__` |
| `Broadcast` 的 `constRank` 重载 | `#if NPU_ARCH ∈ {3510,5102,3003,3113}`（`broadcast.h:64-98`） | ⛔ 仅 `dim/axis` 重载可用 |
| `GetSpr/ClearSpr` | `#if NPU_ARCH ∈ {3510,5102}`（`sys_var_intf.h:58-64`） | ⛔ 不存在 |
| `Exec`/`Axpy` 的 3510 特化 | 多处 | 走通用重载即可 |

**交叉验证（编译器 intrinsic 表，`Ascend910B1.ini` 🅱）**：
- **有** fp32：`vadd/vsub/vmul/vmax/vmin/vmuls/vadds/vmaxs/vmins/vabs/vsqrt/vrec/vrsqrt/vln/vexp/vsel/vcmp/vgather/vreduce/vcopy/vtranspose(uint16,int16,float16**无f32**)/vnchwconv(...float32)/data_move_pad(...float32)`（行 100-158）
- **无** fp32 排序类：`73=Intrinsic_vbitsort|float16`、`76=Intrinsic_vmrgsort4|float16`、
  `128=Intrinsic_vbitsort32|float16,float32`、`129=Intrinsic_vmrgsort4v2|float16,float32` 🅱
  → **`Sort32`/`MrgSort` 系在 910B 上只有 fp16 的 `vbitsort/vmrgsort4`，fp32 要走 `vbitsort32/vmrgsort4v2`**
  （⚠️ 这是 intrinsic 层面；`AscendC::Sort` 高阶 API 的 fp32 支持情况见 `samples_survey.md`）

---

## 5. 对 W1/W2 的 API 级建议（可直接照做）

1. **include**：`#include "kernel_operator.h"` 一个就够（basic_api 全覆盖）；
   只有用 `Broadcast` 才加 `#include "pad/broadcast.h"`。
2. **类型**：全程 `LocalTensor<float>` / `GlobalTensor<float>`，不要用 `TensorTrait`。
3. **缓冲**：A、Q 用 **`TBuf<TPosition::VECCALC>`**（常驻，无 ping-pong）；
   临时向量（列 tmp、reduce tmp）也用 `TBuf`，**预算里必须给 `ReduceSum` 留 `sharedTmpBuffer`**。
4. **Jacobi 列更新**（每旋转 4 次向量化操作，长度 = n 或 n-1）：
   ```
   Muls(tmp,  col_q, -s, cnt);      // tmp   = -s * a_jq
   Axpy(col_p, tmp, c, cnt);        // a_ip' = c * a_ip + tmp  （若 Axpy 不可用 → Add(col_p, col_p_c, tmp, cnt) + Muls）
   Muls(tmp2, col_p_old, s, cnt);   // tmp2  =  s * a_ip_old
   Axpy(col_q, tmp2, c, cnt);       // a_iq' = c * a_iq_old + tmp2
   ```
   **前提**：`a_ip_old` 必须先拷一份（`DataCopy` UB↔UB，**Level 2 `DataCopy(dst, src, count)`**）。
   若 UB 预算紧，可用 `MulAddDst`（`..._vec_binary_intf.h:253-255`）省一个 tmp。
5. **`a_pq` 的读取**：单点 `GetValue`（**不在循环里**），`app/aqq` 同理 → 旋转参数 `t/c/s` 在标量域算
   （`sqrtf`/`fabsf` 走标量，`Sqrt` 走向量反而更慢）。
6. **判收敛**：`Abs(tmp, A_offdiag, cnt)` + `Mul(tmp,tmp,cnt)` + `ReduceSum(v, tmp, tmpBuf, cnt)`。
   ⚠️ 别每次 sweep 都对全 n² 做（那是 O(n²) 而旋转本身 O(n)）——
   推荐**滑动更新 off-diag 范数**或用 `WholeReduceSum` 沿列。
7. **UPLO 补全**：**只读选中三角**。UB 全驻模式下：
   - `UPLO='L'`：对每行 `i`，用 `DataCopy(dst=A+i*n+i, src=GM_A+i*n+i, count=n-i)`（一行只拷 i..n-1，
     **天然跳过垃圾上三角**），然后对 `k<i` 做 `SetValue(A[k*n+i], GetValue(A[i*n+k]))` 对称补全。
     ⚠️ 逐元素 `SetValue` 是 n(n-1)/2 次标量写 → n=512 时约 130k 次，**慢但可接受**；
     若太慢，改用「整块拷下三角 + 用 mask 清零上三角 + `Add` 上转置块」的组合。
   - `UPLO='U'` 对称处理。
8. **收尾排序**：`w = diag(A)`（`Gather` 或 `DataCopy` 带 stride），
   排序在**标量/Python 侧不可用** → kernel 内用 `Sort32`/`MrgSort`（⚠️ 先确认 fp32 支持，见 `samples_survey.md`），
   或**自写**（n ≤ 512 时有更好选择：**排序网络 + `Gather` 置换** 或 **heap sort on `GetValue/SetValue`**）。
   ⭐ 架构契约 §2 说「特征值互不相同（间隔 ≥ 1e-4·‖A_eff‖₂）」→ **排序不需要 stability**，
   普通 `O(n²)` 选择排序在标量域也能过（n=512 → 130k 次比较），但**会拖慢**；优先级排在功能正确之后。
9. **不要用 `SetAtomicAdd`**（无跨核写冲突，误用有全局副作用）。
10. **不要用无参 `Transpose(dst, src)`**（fp32 上是 `uint16_t` 强转，静默出错）。需要转置/换列 → **`Gather`**；
    真需要 fp32 2-D 转置 → `Transpose(..., TRANSPOSE_ND2ND_ONLY, tiling)` 或 `Matmul`（见 §2.20）。
11. **排序**：用 `basic_api/kernel_operator_proposal_intf.h` 的 **`AscendC::Sort<float, /*isFullSort=*/true>`**
    （`:169-171`，内部串好 `Sort32 → DoFullSort → MrgSortCal → vmrgsort4`，910B ✅ 可用）。
    **⛔ 不要手写 `MrgSort4` / `RpSort16` / `ProposalConcat` / `ProposalExtract`** ——
    它们在 c220 上是 `ASCENDC_REPORT_NOT_SUPPORT` 空壳
    （`$A/x86_64-linux/asc/impl/basic_api/dav_c220/kernel_operator_proposal_impl.h:34-37, 42-45, 69-72, 78-81`）。
    **⛔ 不要 include `adv_api/sort/sort.h`**（910B 上该头文件整体不编译，见 §4）。
    **★ UB 预算**：fp32 排序记录 = **2 个 float**（值+索引）→ 缓冲要 2× 元素数（详见 `samples_survey.md` §B1.4(e)）。

---

## 6. 未解问题（需要后续验证，**不要当成已解决**）

| # | 问题 | 现状 | 建议验证方式 |
|---|---|---|---|
| U1 | `Axpy` 的确切签名（`..._vec_binary_intf.h` 里存在，本表未逐行抄） | ⚠️ 未逐条核实 | `grep -n "inline void Axpy" $A/x86_64-linux/asc/include/basic_api/kernel_operator_vec_binary_intf.h` |
| U2 | `MulAddDst` 签名 | 只看到声明起始行 **253-255** | 同上，读 240-260 行 |
| U3 | ~~`Sort32`/`MrgSort` 高阶 API 的 fp32 支持~~ | ✅ **已解决**：`adv_api/sort/sort.h` 在 910B 上**整体不编译**（arch gate 无 2201）；可用的是 `basic_api/kernel_operator_proposal_intf.h` 的 `Sort32/Sort<T,isFullSort>/MrgSort/MrgSort4`，**half/float only**；`RpSort16` 在 c220 **不支持** | 详见 `samples_survey.md` §B2 |
| U4 | `ReduceSum` 的 `sharedTmpBuffer` **最小尺寸** | 头文件未给明 | 查官方文档或 `asc/impl/.../reduce_intf_impl.h` 里的 tiling 计算 |
| U5 | `TBuf` 多次读写同一 buffer 的**同步语义**（是否需要显式 `PipeBarrier`） | ⚠️ 未验证 | CPU 仿真跑一个「写-读-写」用例看是否需 barrier |
| U6 | `GetCoreMemSize(UB)` 在 **tikicpulib CPU 仿真**下返回什么 | ⚠️ 未验证 | 写 host stub 打印；W4 的 harness 里验证 |
| U7 | `PlatformAscendC::GetCoreMemBw(HBM, bw)` 的**实际数值与单位** | 符号未在本 install 的 lib64 里导出；`platform_config/*.ini` 的 `[AICoreMemoryRates] ddr_rate=32` 单位未标 | 见 `samples_survey.md` §B3 |
| U8 | `AscendC::Sort` 是否需要 tiling 结构（`sort_tiling_intf.h` 存在暗示需要） | ⚠️ 未验证 | 读 `adv_api/sort/sort_tiling_intf.h` |
| U9 | `ReduceSum` 在 `n` 非 2 幂时的 `sharedTmpBuffer` 行为 | ⚠️ 未验证 | 仿真实测 |

---

## 6.5 修正记录（**本文件的自我纠错留痕，方便下游判断哪条可信**）

| # | 原先写法 | 修正后 | 触发修正的证据 |
|---|---|---|---|
| 1 | §2.20：「`TransDataTo5HD` 同样是 `int16/uint16/half`（同文件 145-147 断言）」→ **误判为不可用** | ✅ **fp32 可用**。`TransDataTo5HD` 函数体**无 dtype 断言**；c220 按 `sizeof(T)` 走 `scatter_vnchwconv_b32` | 🅰 `$A/.../asc/impl/basic_api/kernel_operator_vec_transpose_intf_impl.h:89-107`（无断言）<br>🅰 `$A/.../asc/impl/basic_api/dav_c220/kernel_operator_vec_transpose_impl.h:30-171`（`_b32/_b16/_b8` 分派）<br>🅱 `Ascend910B1.ini:104 104=Intrinsic_vnchwconv\|...float32` |
| 2 | 同处：把 `impl.h:145-149` 的断言算到 `TransDataTo5HD` 头上 | 该断言实际在 **`Transpose(dst, src, sharedTmpBuffer, TransposeParamsExt)`** 重载内，且被 `#if (3510\|\|5102)` 保护；910B 走 `#else` 只要 `uint16_t` | 🅰 `kernel_operator_vec_transpose_intf_impl.h:131-152` |
| 3 | §2.20 原结论：「不要指望 `Transpose` 做任何事」 | 细化为三路辨析：**(a) `Transpose(dst,src)` ⛔ 不可用**；**(b) `TransDataTo5HD` ✅ 可用**；**(c) `Transpose(..., TRANSPOSE_ND2ND_ONLY, tiling)` ✅ 可用（新发现）** | 🅰 `confusion_transpose.h:29-30`（gate 含 2201）+ `confusion_transpose_base_impl.h:465-475`（显式 fp32 分支） |
| 4 | §4 表格「`TransDataTo5HD` fp32 → ⛔ 不支持」 | 改为 ✅ 可用 | 同 #1 |
| 5 | §4 表格「`Sort32/MrgSort/MrgSort4/Sort<T,isFullSort>` 全部可用」→ **把 `MrgSort4` 也当成可用** | ✅ 细分：**`Sort32` / `Sort<T,true>` / `MrgSort`(5参) / `GetMrgSortResult` 可用**；**`MrgSort4` / `RpSort16` / `ProposalConcat` / `ProposalExtract` 在 c220 是空壳** | 🅰 `$A/.../asc/impl/basic_api/dav_c220/kernel_operator_proposal_impl.h:34-37, 42-45, 48-54, 57-63, 69-72, 78-81, 83-110`（同名重载分派到不同 intrinsic） |

**为什么留这条**：本题**禁止凭记忆断言**；我确实凭"同族断言"推断错了一次（#1/#2），
又凭"intf 有声明"误判了一次（#5，没追到 c220 分派）。
下游（W1/W2）若已按旧结论排除了 `TransDataTo5HD`、或打算手写 `MrgSort4`，**请重新评估**；
但 **(a) 无参 `Transpose` 的 `uint16_t` 强转是硬证据（c220 实现原文 + intrinsic 表双向印证），结论不变。**

---

## 交接说明

**给 W1（`work/kernel_ub/**`）**
- §2.4/2.5/2.6（`Muls/Adds/Duplicate`）是你**每个旋转的内循环**：都是 `__inout_pipe__(S)` 标量直通，最省。
- §2.7/2.8（`Sqrt/Abs`）+ §2.11（`ReduceSum`，**必须给 tmp buffer**）是收敛判据。
- §2.19（`Gather`）是排序后 Q 列置换的唯一干净路径（`Transpose` 用不了，见 §2.20）。
- §4 那张表**过一遍再写代码**，能省掉至少 3 次编译失败。

**给 W2（`work/kernel_block/**`）**
- §2.12/2.13：**`n` 不是 8 的倍数时必须 `DataCopyPad`**；注意 `DataCopyExtParams.blockLen` 单位是**字节**、
  `DataCopyParams.blockLen` 单位是 **block**（§3.1 vs §3.2）。
- §2.24 `TPipe::InitSpmBuffer/WriteSpmBuffer/ReadSpmBuffer`（`kernel_tpipe.h:436-450`）可能是你分块溢出的现成机制。
- §5.7 给了 UPLO 单三角读取的具体做法（按行截断 `DataCopy` 天然跳过垃圾三角）。

**未完成**
- `Axpy`/`MulAddDst` 的逐行签名（U1/U2）—— 不影响主路径，但会显著影响性能写法。
- `Sort` 高阶 API 的 fp32 可行性（U3）→ ✅ **已在 `samples_survey.md` §B2 解决**（结论：910B 用 `basic_api` 的 `Sort32/MrgSort`，不用 `adv_api/sort/sort.h`）。
- `GetCoreMemBw(HBM)` 的权威数值（U7）→ **本任务的 B3 部分**（见 `samples_survey.md`）。
