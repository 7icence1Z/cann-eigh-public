# 官方可借鉴样例调研（B 部分）· CANN 9.0.0 / Ascend 910B

> 执行体：**W6** · 2026-10-10 · 写域 `work/recon/**`
> 覆盖任务书 §B 的四项：**B1** 官方仓样例 / **B2** 本机 CANN 可抄代码模式 / **B3** 910B 权威硬件参数 / **B4** UPLO 与 `A_eff` 参考实现
> **每条结论都带出处**（绝对路径 + 行号，或 URL）。**未验证的一律标 ⚠️。**

`A=/home/wzh/go/ascend/cann-9.0.0`

---

## 0. 一句话结论

| 子项 | 结论 |
|---|---|
| **B1** | `cann-learning-hub` 是**平台提交 skill 的宿主**（我方已抓到 `tools/cannjudge-submit/`），**不是算子样例库**；官方算子样例仓是 **`cann/cann-samples`** 与 **`cann/ops-math`**（见 §B1） |
| **B2** | 本机 CANN **没有 `samples/` / `examples/` 目录**；唯一的「完整算子实现」是 `ops_oam/ascendc/` 的 **3 个算子、33 个文件**；另有 `asc/impl/adv_api/detail/` 的实现层可抄**模式**（见 §B2） |
| **B3** | **`platform_config/Ascend910B*.ini` 是 910B 硬件参数的权威来源**（华为随 CANN 发布）；关键值：**UB=196608 B = 192 KiB**、`vector_core_cnt=48`、`cube_freq=1850`、`l2_size=201326592`（见 §B3） |
| **B4** | CANN 9.0.0 本机**没有任何 `UPLO` 参考实现**（`grep -rn UPLO $A/x86_64-linux/include/` 零命中）；`A_eff` 补全**必须自研** |

---

## B1. 官方仓库调研

### B1.1 `gitcode.com/cann/cann-learning-hub` ⚠️（**本机证据 + 我方已抓取物**）

**本机可直接验证的证据**（不依赖网络）：我方已把该仓的 `skills/cannjudge-submit/` **全量抓下来**落在
`/home/wzh/go/cannjudge/eigh/tools/cannjudge-submit/`（13 文件）。文件清单实测：

```
README.md  SKILL.md  cannjudge_cli.py  encrypt_password.py  example.py
generate_key.py  login.sh  project_files.py  requirements.txt  session_store.py
references/{kernel-project.md, linux-login.md, rsa-login.md}
tests/
```

**它能给我们什么（已读原文）**：

1. **`SKILL.md` 的工程类型分流表**（原文，`tools/cannjudge-submit/SKILL.md`）：

   | 类型 | 主要代码形式 | 提交内容 |
   |---|---|---|
   | `npu_kernel_dev` | 根目录 `kernel.asc`，直接调用 `run_kernel(...)` | `files: [{path, content}]` |
   | 传统算子工程 | `code/op_host`、`code/op_kernel`（也可直接指向 code） | **`tiling_h, tiling_key_h, host_cpp, kernel_cpp`** |

   → **与我方 `docs/架构契约-官方原型.md` §1「提交面 = 4 个 `*.cpp/*.h`」完全一致**（第三方独立确认，非我方推断）。

2. **`references/kernel-project.md` 的硬约束**（原文）：
   > `kernel.asc` 被平台主程序包含，**不新增 main()、include guard 或 pragma once**。
   > Host 使用 shape/dtype/availableCoreNum 做切分，在传入 stream 上启动实际 NPU 核函数；**不从 CPU 读取张量数据代算**。

   → 最后半句 **就是题面「CPU 回退」禁令的官方措辞**，可直接引用进 `blacklist.md`。

3. **传统工程路径**（`kernel-project.md`）：`GET /api/problems/{id}`，`code_template == "npu_kernel_dev"` 才是核函数题；
   eigh 实测 `code_template == "custom_template"`（我方 `docs/题目契约-公开API实测.md` §2.1）→ **走传统算子工程**。

**该仓是否有 Jacobi / 特征分解 / 对称矩阵 / 排序样例？**
- **本机可确证的**：`cannjudge-submit` 这一支**完全没有**（13 个文件全是提交 CLI/skill 文档，无算子实现）。
- **网络检索部分**见 §B1.4（由 web 调研子任务补充，**以那里的 URL 为准**）。
- ⚠️ **未验证**：`cann-learning-hub` 其它子目录（非 `skills/`）是否含 eigh/排序样例 —— **本机无该仓完整副本，不做断言**。

### B1.2 官方样例仓（**本机无副本，需要网络核实的部分标 ⚠️**）

我方 `docs/调研-AscendC工程范式.md` 里已实抓过若干仓（该文件是 dsh 执行体的产出，**二手引用**，我未独立复现）：

| 仓 | 该文件记录的结论 | 我的核实状态 |
|---|---|---|
| `mikoto0418/cann-add-rms-norm-bias` | 「最值钱的仓」，内含整套 CANNBot skills（直调模板 / 性能最佳实践 / memcheck / 环境自检） | ⚠️ 二手，**我未独立抓取** |
| `atomgit.com/cann/cannbot-skills.git` | 6275 文件 + `.cannbot/{asc-devkit, cann-samples, ops-tensor}` | ⚠️ 二手 |
| `xingtwo/cann-2132-swiglu` | 实抓 404 不存在 | ⚠️ 二手 |

→ **建议**：`cannbot-skills` 的 `.cannbot/cann-samples` / `.cannbot/ops-tensor` 是最可能藏
**向量化列操作 / 归约 / 排序**样例的地方，值得单独开一个 web 调研任务。本任务内我**没有**独立验证。

### B1.3 ★ 本机确实存在的「官方算子实现」—— 这是本次最实在的可借鉴来源

`$A/opp/built-in/op_impl/ai_core/tbe/impl/ops_oam/ascendc/` —— **33 文件，3 个真算子**（`ops_oam` = OAM 检测算子）：

```
ascendc/inc/kernel_utils.h
ascendc/inc/load_store_utils.h
ascendc/inc/platform.h
ascendc/detect_mat_mul/detect_mat_mul.cpp                            ← __global__ __aicore__ 入口
ascendc/detect_mat_mul/{detect_mat_mul.h, mat_mul_*_stress_detect.h}  (8 个)
ascendc/detect_flash_attention_score/detect_flash_attention_score.cpp
ascendc/detect_flash_attention_score/detect_flash_attention_*.h       (10 个)
ascendc/detect_flash_attention_score_grad/detect_flash_attention_score_grad.cpp
ascendc/detect_flash_attention_score_grad/detect_flash_attention_score_grad_*.h (9 个)
```

**全 install 内 `grep -rl "__global__ __aicore__"` 只命中这 3 个 `.cpp` + `ascendc/inc/platform.h`。**
→ **`$A` 下没有 `samples/`、`examples/`、`demo/` 任何目录**（`find $A -maxdepth 4 -type d -name "samples" -o -name "examples"` 零命中，本次实测）。

**为什么它可借鉴（只借 API 用法）—— 4 条现成模式**：

#### 模式 1：多核切分 + 越界早退（W1/W2 直接可用）
`$A/opp/built-in/op_impl/ai_core/tbe/impl/ops_oam/ascendc/detect_mat_mul/mat_mul_kernel_stress_detect.h:702-705`
```cpp
if ASCEND_IS_AIC {
    if (GetBlockIdx() >= matmulTilingData_->matmulTiling.usedCoreNum) {
        return;
    }
```
同文件 `:729-745` 的 AIV 变体 + 尾块处理：
```cpp
if ASCEND_IS_AIV {
    using C_T = typename C_TYPE::T;
    if constexpr (sizeof(C_T) == sizeof(float)) { return; }
    // Clear gm
    innerParams_.vIndex = GetBlockIdx();
    if (innerParams_.vIndex >= (matmulTilingData_->matmulTiling.usedCoreNum * NUM_TWO)) {
        return;
    }
    uint64_t totalSize = static_cast<uint64_t>(matmulTilingData_->matmulTiling.M) *
                         static_cast<uint64_t>(matmulTilingData_->matmulTiling.N);
    uint64_t coreSize = totalSize / (matmulTilingData_->matmulTiling.usedCoreNum * NUM_TWO); // need to align
    innerParams_.coreSizeNum = coreSize;
    innerParams_.offset = innerParams_.vIndex * coreSize;
    if (innerParams_.vIndex == matmulTilingData_->matmulTiling.usedCoreNum * NUM_TWO - 1) {
        // 尾块数据量
```
→ **架构契约 §4 的 `aivCores = min(GetCoreNumAiv(), batch)` + `batchPerCore = ceil(batch/aivCores)`
建议改成这个「前 N-1 核均分、最后一核吃尾」的写法**（比 ceil 更均衡，官方在用）。

最干净的 `blockIdx` 取用范例：`.../detect_flash_attention_score_grad/detect_flash_attention_score_grad_s1s2_bn2.h:672-675`
```cpp
blockIdx = GetBlockIdx();
tilingData = ordTilingData;
usedCoreNum = tilingData->opInfo.usedCoreNum;
formerCoreNum = tilingData->opInfo.formerCoreNum;
```

#### 模式 2：`DataCopyPad` 的 2-D 拷贝 + 字节为单位（W2 必须抄对）
`.../detect_flash_attention_score_grad/detect_flash_attention_score_grad_ngs1s2_bn.h:518-556`（节选）
```cpp
    DataCopyExtParams copyParams;
    DataCopyPadExtParams<T1> copyPadParams;
    int64_t ubOffset = 0;
    int64_t gmOffset = 0;
    copyParams.blockCount = sQ;
    copyParams.blockLen = thisD * sizeof(T1);        // ★ 字节
    copyParams.dstStride = 0;
    copyParams.rsv = 0;

    copyPadParams.isPad = true;
    copyPadParams.leftPadding = 0;
    copyPadParams.rightPadding = (thisDAlign - thisD);
    copyPadParams.paddingValue = 0;
    ...
            copyParams.srcStride = (d - thisD) * sizeof(T1);   // ★ 字节
    ...
        DataCopyPad(dxInner[ubOffset], dxGmIn[gmOffset], copyParams, copyPadParams);
```
**这是把「n 不是 8 的倍数」这件事处理掉的标准做法** —— 直接对应我方 eigh 里 `n ∈ [1,512]` 任意值。
**注意 `DataCopyExtParams` 与 `DataCopyParams` 的单位差异**（前者字节、后者 32B block），
本文件 §B2.2 给了两边的实测对照。

同族紧凑写法（brace-init）：`.../detect_flash_attention_score_grad_s1s2_bn2gs1s2.h:644-647`
```cpp
DataCopyPad(dstTensor, softmaxSumGm[softMaxOffset], {1, static_cast<uint16_t>(s1Extend * 32), 0, 0},
    {false, 0, 0, 0});
```

**legacy `DataCopyParams`（block 为单位）的对照范例**：
`$A/x86_64-linux/asc/impl/adv_api/detail/transpose/transdata/transdata_impl.h:75-87`
```cpp
    uint16_t blockCount = dim1;
    uint16_t blockLen = lastDim * sizeof(T) / ONE_BLK_SIZE;     // ★ 手工除 32
    uint16_t srcGap = 0;
    uint16_t dstGap = ((dim0 - 1) * hwAlignElems + hwPadElems) * sizeof(T) / ONE_BLK_SIZE;
    ...
    DataCopyParams dataCopyParams = {blockCount, blockLen, srcGap, dstGap};
    for (uint32_t d0 = 0; d0 < dim0; d0++) {
        DataCopy(dst[d0 * hwAlignElems], src[d0 * dim1 * lastDim], dataCopyParams);
    }
    PipeBarrier<PIPE_V>();
```

#### 模式 3：UB 内二维矩阵的「行循环 + 列偏移」向量化（**这是 Jacobi 列更新的直接模板**）
`$A/x86_64-linux/asc/impl/adv_api/detail/normalization/deepnorm/deepnorm_common_impl.h:305-323`
```cpp
// use for loop for calculation B*S*H and B*S
__aicore__ inline void DeepNormVarianceByForLoop(
    const LocalTensor<float>& inputX, const LocalTensor<float>& inputMean, const DeepNormTiling& tiling,
    const DeepNormParams<float>& params, const UnaryRepeatParams& unaryParams)
{
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);                      // ★ V→S 同步（GetValue 前必须）

    SetVectorMask<float, MaskMode::COUNTER>(0, tiling.hLength); //  B*S*H - B*S  => B S H
    for (uint32_t i = 0; i < tiling.bsCurLength; i++) {
        Adds<float, false>(
            params.tempTensorB[i * tiling.hLength], inputX[i * tiling.hLength], (float)((inputMean.GetValue(i)) * (-1)),
            MASK_PLACEHOLDER, 1, unaryParams);
    }
    PipeBarrier<PIPE_V>();

    SetVectorMask<float, MaskMode::COUNTER>(0, tiling.bshCurLength);
}
```
**三个可直接搬的要点**：
1. **`SetVectorMask<float, MaskMode::COUNTER>(0, len)` 统一设掩码**，循环体内用
   `MASK_PLACEHOLDER` 占位、`repeatTime=1` —— 比每行手算 mask 干净得多。
2. **`x[i * rowLen]` 这种 `LocalTensor` 下标切片**是 UB 二维寻址的官方写法。
3. **`GetValue(i)` 之前必须 `V_S` 事件同步**（`SetFlag<HardEvent::V_S>` + `WaitFlag`）——
   否则读到的是向量流水未落地的旧值。**这条对 W1/W2 极其重要**（会表现为"结果偶尔错"）。

同族行循环：`deepnorm_common_impl.h:270-279`
```cpp
for (uint32_t i = 0; i < bsLength; i++) {
    uint32_t offset = i * hLength;
    if constexpr (mode) {
        Mul<float, false>(dst[offset], src0[offset], src1, MASK_PLACEHOLDER, 1, binaryParams);
    } else {
        Add<float, false>(dst[offset], src0[offset], src1, MASK_PLACEHOLDER, 1, binaryParams);
    }
}
PipeBarrier<PIPE_V>();
```

**★ 真·「按列」标量-掩码更新（groupnorm）**：`$A/x86_64-linux/asc/impl/adv_api/detail/normalization/groupnorm/groupnorm_common_impl.h:283-292`
```cpp
for (uint32_t i = 0; i < tiling.bsCurLength; ++i) {
    uint64_t maskMvOffset = i + loopCount * tiling.bsCurLength + mvOffset;
    uint32_t maskMod = maskMvOffset / GROUPNORM_MASK_MAX_VAL;
    uint64_t maskOffset = static_cast<uint64_t>(1) << (maskMvOffset - maskMod * GROUPNORM_MASK_MAX_VAL);
    uint64_t mask[1] = {maskOffset};
    Muls(
        outputMean[GROUPNORM_MASK_MAX_VAL * maskMod], outputMean[GROUPNORM_MASK_MAX_VAL * maskMod], tiling.factor,
        mask, 1, {1, 1, GROUPNORM_MASK_SMALLEST_VAL, GROUPNORM_MASK_SMALLEST_VAL});
    PipeBarrier<PIPE_V>();
}
```
→ **用 bit-mask 只改「一个元素」**。**Jacobi 更新对角元 `app -= t·apq` / `aqq += t·apq` 可以直接用这个套路**
（避免 `GetValue`→改→`SetValue` 的三次同步开销）。

#### 模式 4：UB 矩阵的 2-D 标量访问（`SetValue` + `i*dim2+j`）
`.../detect_flash_attention_score_grad/detect_flash_attention_score_grad_ngs1s2_bn.h:333-341`
```cpp
template <typename T1>
inline void Ngs1s2BnRightPad(const LocalTensor<T1> global, int64_t dim1, int64_t dim2, uint32_t padNum, T1 value)
{
    for (int64_t i = 0; i < dim1; i++) {
        for (int64_t j = dim2 - padNum; j < dim2; j++) {
            global.SetValue(i * dim2 + j, value);
        }
    }
}
```
→ **`LinalgEigh` 的 UPLO 补全 / 写 `Q←I` / 写对角，都可以照这个 2-D 展平索引写**。
**性能提醒**：这是**纯标量**路径，n=512 时 n²=262144 次 → 只适合"一次性的初始化/收尾"，**不要放进 sweep 内循环**。

标量读取的官方写法：`$A/x86_64-linux/asc/impl/adv_api/detail/pad/pad/pad_base_impl.h:45`、
`layernormgrad_common_impl.h:114`、`rmsnorm_common_impl.h:131`、`layernorm_common_impl.h:256`：
```cpp
scalarList[j] = srcTensor[i * BRCB_BROADCAST_NUMBER + j].GetValue(0);
...
float scalar = static_cast<float>(-1) * outputMean.GetValue(j);
```

### B1.4 检索到的「排序 / 归约」可复用实现

#### `adv_api/reduce/` 的 `WholeReduceSum` 行归约（**照这个抄降维求和**）
`$A/x86_64-linux/asc/impl/adv_api/detail/normalization/layernorm/layernorm_common_basic_impl.h:80-115`（节选）
```cpp
    uint32_t repeatTime = bsLength;
    uint32_t cursorSrc = 0;
    uint32_t wholeReduceSumHLength = (hLength > ONE_REPEAT_FLOAT_SIZE) ? ONE_REPEAT_FLOAT_SIZE : hLength;
    constexpr uint32_t rightShiftThree = 3;
    const uint32_t reduceSumSrcRepeatStride = hLength >> rightShiftThree;   // ★ hLength*4/32 = hLength/8
    while (repeatTime >= MAX_REPEAT_TIMES) {
        LocalTensor<float> srcTmp = src[cursorSrc * MAX_REPEAT_TIMES * hLength];
        LocalTensor<float> dstTmp = dst[cursorSrc * MAX_REPEAT_TIMES * hLength];
        ...
        WholeReduceSum<float>(
            dstTmp, srcTmp, wholeReduceSumHLength, MAX_REPEAT_TIMES, hLength, DEFAULT_BLK_STRIDE,
            reduceSumSrcRepeatStride);
        PipeBarrier<PIPE_V>();
        repeatTime -= MAX_REPEAT_TIMES;
        ++cursorSrc;
    }
```
**★ `srcRepStride` 单位是 32B block**（`hLength/8` for float）—— 这是最容易写错的一处。
`MAX_REPEAT_TIMES` 是分块上限（一次最多 repeat 次数）。

零散的 `RepeatReduceSum` 行循环：`$A/x86_64-linux/asc/impl/adv_api/detail/reduce/sum/sum_common_impl.h:35-47`
```cpp
    SetVectorMask<T>(0, sumParams.n);
    for (uint32_t row = 0; row < sumParams.outter; ++row) {
        RepeatReduceSum<T, false>(
            dstTensor[row], srcTensor[row * sumParams.inner], 1, MASK_PLACEHOLDER, DEFAULT_BLK_STRIDE,
            DEFAULT_BLK_STRIDE, DEFAULT_BLK_STRIDE, DEFAULT_REPEAT_STRIDE);
    }
    SetMaskNorm();
    ResetMask();
```

#### 排序：★★★ **对本设计影响最大的一条发现**

**（a）`adv_api/sort/sort.h` 在 910B 上【整体不编译】** —— 全文被 arch gate 包住：
`$A/x86_64-linux/asc/include/adv_api/sort/sort.h:26-30` 与 `:46-48` 原文
```cpp
#include "kernel_basic_intf.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 5102 || __NPU_ARCH__ == 3003 || \
    __NPU_ARCH__ == 3113)
#include "kernel_tensor.h"
#include "../../../impl/adv_api/detail/sort/sort/sort_impl.h"
#endif
...
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 5102 || __NPU_ARCH__ == 3003 || \
    __NPU_ARCH__ == 3113)
namespace AscendC {
#pragma begin_pipe(V)
```
→ **`__NPU_ARCH__ == 2201` 不在列表里 → 该头文件在 910B 上展开后是空的，`AscendC::Sort` 不存在。**
（该文件内部注释却写 `\tparam T: half/float/bfloat16_t/int16_t/uint16_t/int32_t/uint32_t` ——
**那是给 950/310P(L300/L311) 的，不要被误导**。）

**（b）910B 上真正可用的排序原语 = `basic_api/kernel_operator_proposal_intf.h`，
但 ⛔ **其中 4 个公共 API 在 c220 上是空壳（NOT SUPPORTED）****

`$A/x86_64-linux/asc/include/basic_api/kernel_operator_proposal_intf.h`（行号实测）：
```cpp
template <typename T>
__aicore__ inline void MrgSort4(const LocalTensor<T>& dst, const MrgSortSrcList<T>& src,
    const MrgSort4Info& params);                                                    // :46-48
template <typename T>
__aicore__ inline void RpSort16(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const int32_t repeatTime);                                                      // :58-60
template <typename T>
__aicore__ inline void MrgSort(const LocalTensor<T>& dst, const MrgSortSrcList<T>& src,
    const MrgSort4Info& params);                                                    // :74-76
template <typename T>
__aicore__ inline void Sort32(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
    const LocalTensor<uint32_t>& src1, const int32_t repeatTime);                   // :87-89  ★ 可用
template <typename T>
__aicore__ inline void ProposalConcat(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const int32_t repeatTime, const int32_t modeNumber);                            // :101-103
template <typename T>
__aicore__ inline void ProposalExtract(const LocalTensor<T>& dst, const LocalTensor<T>& src,
    const int32_t repeatTime, const int32_t modeNumber);                            // :114-116
template <typename T>
__aicore__ inline void Concat(LocalTensor<T> &concat, const LocalTensor<T> &src,
    const LocalTensor<T> &tmp, const int32_t repeatTime);                           // :127-129
template <typename T>
__aicore__ inline void Extract(const LocalTensor<T> &dstValue, const LocalTensor<uint32_t> &dstIndex,
    const LocalTensor<T> &sorted, const int32_t repeatTime);                        // :140-142
template <typename T>
__aicore__ inline void MrgSort(const LocalTensor<T> &dst, const MrgSortSrcList<T> &sortList,
    const uint16_t elementCountList[4], uint32_t sortedNum[4], uint16_t validBit,
    const int32_t repeatTime);                                                      // :155-157  ★ 可用
template <typename T, bool isFullSort>
__aicore__ inline void Sort(const LocalTensor<T> &dst, const LocalTensor<T> &concat,
    const LocalTensor<uint32_t> &index, LocalTensor<T> &tmp, const int32_t repeatTime);  // :169-171  ★ 可用
template <typename T>
__aicore__ inline uint32_t GetSortOffset(const uint32_t elemOffset);                // :180
template <typename T>
__aicore__ inline uint32_t GetSortLen(const uint32_t elemCount);                    // :189
__aicore__ inline __inout_pipe__(S) void GetMrgSortResult(
    uint16_t &mrgSortList1, uint16_t &mrgSortList2, uint16_t &mrgSortList3, uint16_t &mrgSortList4);  // :191
```

**★★ 910B(c220) 上的真实可用性 —— 逐一追踪到 `dav_c220` 的 intrinsic 分派**
（我的独立复核，非二手引用）🅰

`$A/x86_64-linux/asc/impl/basic_api/dav_c220/kernel_operator_proposal_impl.h` 里，
**同名重载被分派到不同的 intrinsic**：

| c220 内部函数 | 行号 | 行为 |
|---|---|---|
| `Vmrgsort4Cal(dst, addrArray, **config**)` — **3 参** | **34-37** | ⛔ `ASCENDC_REPORT_NOT_SUPPORT(false, "MrgSort4")` |
| `VbitsortCal(dst, src, **repeatParams**)` — **3 参** | **42-45** | ⛔ `ASCENDC_REPORT_NOT_SUPPORT(false, "RpSort16")` |
| `VbitsortCal(dst, src0, **src1Local**, params)` — **4 参** | **48-54** | ✅ `vbitsort(...)` |
| `Vmrgsort4Cal(dst, addrArray, **src1**, **config**)` — **4 参** | **57-63** | ✅ `vmrgsort4(...)` |
| `VconcatCal(...)` | **69-72** | ⛔ `ASCENDC_REPORT_NOT_SUPPORT(false, "ProposalConcat")` |
| `VextractCal(...)` | **78-81** | ⛔ `ASCENDC_REPORT_NOT_SUPPORT(false, "ProposalExtract")` |
| `MrgSortCal(...)` | **83-110**（`Vmrgsort4Cal` 4 参在 `:109`） | ✅ 走可用重载 |
| `GetMrgSortResultImpl(...)` | **112-128**（`get_vms4_sr()`） | ✅ |
| `FullSortInnerLoop` / `...Tail` | **130-174**（`MrgSortCal` 在 `:142, :165`） | ✅ |
| `DoFullSort(...)` | **187-227** | ✅ |

**→ 公共 API 的最终裁定（W1 请照此选型）：**

| 公共 API | 实现调用点 | **910B 可用性** |
|---|---|---|
| **`Sort32`** | `intf_impl.h:225` → 4 参 `VbitsortCal` → `vbitsort` | ✅ **可用** |
| **`Sort<T, isFullSort=true>`** | `intf_impl.h:442-493`：先 `Sort32`，再 `DoFullSort` → `MrgSortCal` → 4 参 `Vmrgsort4Cal` | ✅ **可用（全排序）★ 推荐路径** |
| **`MrgSort`（5 参 + `sortedNum[4]` + `validBit`）** | `intf_impl.h:197` → `MrgSortCal`... | ✅ 可用 |
| **`GetMrgSortResult`** | `intf_impl.h:191` → `get_vms4_sr()` | ✅ 可用 |
| **`MrgSort4(dst, src, MrgSort4Info)`** | `intf_impl.h:114` → **3 参** `Vmrgsort4Cal` | ⛔ **c220 上 NOT SUPPORTED** |
| **`RpSort16`** | `intf_impl.h:141` → **3 参** `VbitsortCal` | ⛔ **c220 上 NOT SUPPORTED** |
| **`ProposalConcat`** | `intf_impl.h:255` → `VconcatCal` | ⛔ **c220 上 NOT SUPPORTED** |
| **`ProposalExtract`** | `intf_impl.h:284` → `VextractCal` | ⛔ **c220 上 NOT SUPPORTED** |
| **`Concat` / `Extract`（公共版）** | `intf_impl.h:255 / :284` 同族 | ⛔ **推断 NOT SUPPORTED**（⚠️ 未逐行确认它们的 c220 落点，标 ⚠️） |

**⚠️ 更正**：我早先把 `MrgSort4` 列为"可用"是**错的**（只看了 intf 声明，没追到 c220 分派）。
**W1 若要排序，用 `AscendC::Sort<float, true>`（`basic_api` 那个）**，它内部已把
`Sort32 → DoFullSort → MrgSortCal → vmrgsort4` 串好，**不需要你手写 `MrgSort4`/`Concat`/`Extract`**。

**（e）value+index 的打包布局 —— ★ 这是 `Sort` 系列最反直觉的一点，必须按 2×/4× 预留 UB**

`$A/x86_64-linux/asc/impl/basic_api/kernel_operator_proposal_intf_impl.h:495-521` 🅰 原文：
```cpp
constexpr uint32_t halfSortedDataSize = 4;
constexpr uint32_t floatSortedDataSize = 2;
template <typename T>
__aicore__ inline uint32_t GetSortOffset(const uint32_t elemOffset)
{
    ...
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 2201) || (__NPU_ARCH__ == 3002) || (__NPU_ARCH__ == 3102) || \
    (__NPU_ARCH__ == 5102) || (__NPU_ARCH__ == 3003) || (__NPU_ARCH__ == 3113) || (__NPU_ARCH__ == 3510))
    if constexpr (Std::is_same<PrimType, half>::value) {
        return elemOffset * halfSortedDataSize;   // ×4
    } else {
        return elemOffset * floatSortedDataSize;  // ×2  ★ fp32
    }
#else
    return elemOffset * regionProposalDataSize;
#endif
}
```
对照 `dav_c220/...proposal_impl.h:29 constexpr uint32_t regionProposalDataSize = 8;`（**字节**）
与 `DoFullSort` 的 `dstElementCount = srcElementCount * regionProposalDataSize / sizeof(T)`
（`dav_c220/...proposal_impl.h:196`）→ 一致：**fp32 用 2 个 float / half 用 4 个 half = 8 字节一条记录**。

→ **给 W1 的 UB 预算警告**：要对 `n` 个 fp32 特征值做全排序，
**排序缓冲需 `2n` 个 float（值 + 索引位模式）**，而不是 `n` 个。
n=512 时 = 1024 float = 4 KiB（小），但**排序的 `repeatTime` 上限是 255**（`proposal_intf_impl.h:217`
`ASCENDC_CHECK_VALUE_RANGE(repeatTime, 0, 255, "Sort32")`），
而 `Sort32` 每次只处理 **32 个元素**（`dav_c220/...proposal_impl.h:27 constexpr uint32_t singleSortElementCountV220 = 32;`）——
→ **n=512 需要 16 次 `Sort32` + 后续 `MrgSort` 归并**，`isFullSort=true` 会自己处理，但**你必须按最坏情况给 tmp 缓冲**。

`MrgSort4Info` / `MrgSortSrcList` 🅰 `$A/x86_64-linux/asc/include/basic_api/kernel_struct_proposal.h:34-70`：
```cpp
struct MrgSort4Info {
    __aicore__ MrgSort4Info() {}
    __aicore__ MrgSort4Info(const uint16_t elementLengthsIn[MRG_SORT_ELEMENT_LEN], const bool ifExhaustedSuspensionIn,
        const uint16_t validBitIn, const uint16_t repeatTimesIn)
        : ifExhaustedSuspension(ifExhaustedSuspensionIn), validBit(validBitIn), repeatTimes(repeatTimesIn)
    { for (int32_t i = 0; i < MRG_SORT_ELEMENT_LEN; ++i) { elementLengths[i] = elementLengthsIn[i]; } }

    uint16_t elementLengths[MRG_SORT_ELEMENT_LEN] = { 0 };
    bool ifExhaustedSuspension = false;
    uint16_t validBit = 0;
    uint8_t repeatTimes = 1;
};

template <typename T> struct MrgSortSrcList {
    __aicore__ MrgSortSrcList(const LocalTensor<T>& src1In, const LocalTensor<T>& src2In,
        const LocalTensor<T>& src3In, const LocalTensor<T>& src4In)
    { src1 = src1In[0]; src2 = src2In[0]; src3 = src3In[0]; src4 = src4In[0]; }
    LocalTensor<T> src1; LocalTensor<T> src2; LocalTensor<T> src3; LocalTensor<T> src4;
};
```
约束（`proposal_intf_impl.h:92-96, 165-169`）：
```cpp
ASCENDC_CHECK_VALUE_RANGE(params.elementLengths[i], 0, 4095, "elementLengths", "MrgSort4");
ASCENDC_ASSERT((params.validBit == 3 || params.validBit == 7 || params.validBit == 15),
    { KERNEL_LOG(KERNEL_ERROR, "Failed to check validBit value in MrgSort4, its valid value is 3 / 7 / 15"); });
```
`MRG_SORT_ELEMENT_LEN = 4`（`$A/x86_64-linux/asc/impl/basic_api/utils/kernel_utils_constants.h:221`）；
`REGION_PROPOSAL_ELEMENT_NUM = 8`（同文件 `:431`）。
`GetMrgSortResult` 的位域解码见 `dav_c220/...proposal_impl.h:112-128`（`get_vms4_sr()`，每 16 bit 一组）。

**（f）`TopK` 在 910B 上【可用】** —— `$A/x86_64-linux/asc/include/adv_api/sort/topk.h:25-26`
```cpp
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201 || __NPU_ARCH__ == 2002 || __NPU_ARCH__ == 3510 || \
    __NPU_ARCH__ == 5102 || __NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113)
```
910B 走 legacy 分支（`topk.h:217-318`），签名（`topk.h:245-250`）：
```cpp
template <typename T, bool isInitIndex = false, bool isHasfinish = false, bool isReuseSrc = false,
    enum TopKMode topkMode = TopKMode::TOPK_NORMAL>
__aicore__ inline void TopK(const LocalTensor<T>& dstValueLocal, const LocalTensor<int32_t>& dstIndexLocal,
    const LocalTensor<T>& srcLocal, const LocalTensor<int32_t>& srcIndexLocal, const LocalTensor<bool>& finishLocal,
    const LocalTensor<uint8_t>& tmpLocal, const int32_t k, const TopkTiling& tilling, const TopKInfo& topKInfo,
    const bool isLargest = true)
```
dtype：`MERGE_SORT` 路径 `SupportType<T, half, float>`（`topk.h:116-117`）→ **fp32 可用**；
`RADIX_SELECT` 路径更宽但**不支持 `isHasfinish`**（`topk.h:98-103`）。
**代价**：需要 host 侧产出 `TopkTiling`（`$A/x86_64-linux/asc/include/adv_api/sort/topk_tilingdata.h:16-39`，
约 25 个字段）+ `TopKInfo`（`topk_utils.h:27-31`：`{outter, inner /*32B 对齐的 n*/, n}`）。
**用于 eigh 收尾排序是「杀鸡用牛刀」**（TopK 只取 k 个，而 eigh 要全排序 n 个 + 完整置换）。

**（g）没有 `argsort`** —— `grep -rni "argsort\|arg_sort" $A/x86_64-linux/asc/` **零命中**。
最接近的是 `Sort` 的 value+index 重载（`adv_api/sort/sort.h`，**但 910B 不可用**）与
`basic_api` 的 `Sort32`（value+index 打包）。

**（h）给 W1/W2 的排序建议（原型阶段）**
架构契约 §2 保证「特征值互不相同、最小间隔 `≥ 1e-4·‖A_eff‖₂`」→ **不需要稳定性**。
三条路线，按原型优先级：
1. **自写 O(n²) 选择排序 / 冒泡，纯标量 `GetValue/SetValue`**（`n=512` → ~131k 次比较）：
   **最简单、零 tiling 依赖、零 UB 预算**，缺点是慢 —— **原型阶段（先把功能做对）推荐这条**。
2. **`AscendC::Sort<float, /*isFullSort=*/true>`**（`basic_api/kernel_operator_proposal_intf.h:169-171`）：
   它内部已把 `Sort32 → DoFullSort → MrgSortCal → vmrgsort4` 串好 ✅ 910B 可用。
   **代价**：需要 `concat` / `index` / `tmp` 三块缓冲，且**输出按 2× 元素数**（fp32 记录 = 2 个 float）；
   `Sort32` 每次 32 元素、`repeatTime ≤ 255` → n=512 要 16 次 + 多轮归并。
   **⚠️ 不要手写 `MrgSort4` / `ProposalConcat` / `ProposalExtract`**（c220 上是空壳，见 (b)）。
3. ~~`adv_api/sort/sort.h` 的 `Sort`~~ —— **910B 上整个文件不编译**。

### B1.5 ★ MGS 重正交的可用原语（**这是本设计 §6「正交性硬约束」的实现关键**）

**官方有没有 Gram-Schmidt / QR / Householder？—— 没有。**
`grep -rniE "gram.?schmidt|orthogonali[sz]|householder|\bqr\b" $A/x86_64-linux/asc/ $A/tools/ $A/opp/.../ops_oam/`
→ 只命中 `$A/tools/hcc/sysroot/usr/include/{arpa/nameser_compat.h, scsi/scsi_bsg_ufs.h}`（glibc/DNS 位域里的 `qr:1`）
与 aarch64 sysroot 对应文件 —— **全部是误命中**。
（广搜 `gram` 会命中每个 license header 里的 "program"，是假阳性。）
→ **MGS 必须用 `Matmul` + `ReduceSum`/`WholeReduceSum` + `Sqrt`/`Rsqrt` + `Muls`/`Adds` 自建。**

#### ⚠️⚠️ **交叉核对发现（跨执行体风险，详见 `README.md` 发现 3）**

| 位置 | 实际算法 |
|---|---|
| `docs/架构契约-官方原型.md` §5.1 步骤 4 / §6 | **MGS**（modified Gram-Schmidt） |
| `src/op_kernel/eigh_kernel.cpp:93-95, 212-213` | **MGS**（`ReorthQ`） |
| **`ref/jacobi_ref.py:76-105`** | **CholQR2**（`G=QᵀQ` → Cholesky → `Q←Q L^{-T}`，2 遍）—— **不是 MGS** |

**实测差距**（探针脚本全文见 `README.md` §6.2，随机对称矩阵，8 sweeps）🅲：

| n | 无重正交 | CholQR2（ref） | **MGS**（契约/kernel） |
|---|---|---|---|
| 128 | 2.164e-05 | 4.120e-07 | **5.7e-15** |
| 256 | 5.132e-05 | 5.785e-07 | **1.1e-14** |
| 512 | 1.491e-04 | 8.125e-07 | — |

两者都过 1e-4，但 **MGS 好 7~8 个数量级**。**契约 §10.3 的「与 ref 对拍」会因此失真** ——
建议指挥官裁定统一（**W1 建议照契约用 MGS**：纯 VEC、无 CUBE、无三角解，与「原型纯 AIV」一致）。

**`Matmul` 的公共签名**（★ 注意：在 `matmul_intf.h` 的 **alias**，不是 `matmul.h`）🅰
`$A/x86_64-linux/asc/include/adv_api/matmul/matmul_intf.h:142-151`
```cpp
template <
    class A_TYPE, 
    class B_TYPE, 
    class C_TYPE, 
    class BIAS_TYPE = C_TYPE, 
    const auto& MM_CFG = CFG_NORM,
    class MM_CB = MatmulCallBackFunc<nullptr, nullptr, nullptr>,
    MATMUL_POLICY_DEFAULT_OF(MatmulPolicy)
>
using Matmul = MatmulImpl<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, MM_CFG, MM_CB, MATMUL_POLICY>;
```
**★ tiling 强制要求**：`MatmulImpl::Init(const TCubeTiling* __restrict cubeTiling, TPipe* tpipe = nullptr)`
（`$A/x86_64-linux/asc/include/adv_api/matmul/matmul.h:74`）**必须由 host 侧 tiling 对象产出 `TCubeTiling`**
（`$A/x86_64-linux/asc/include/adv_api/kernel_tiling.h:303+`，约 35 字段，`#pragma pack(push,8)`）。
Host 侧类：`matmul_tiling::MatmulApiTiling`（`adv_api/matmul/matmul_tiling.h:28-35`）、
`MultiCoreMatmulTiling` / `BatchMatmulTiling`（`bmm_tiling.h:34 / :192`），构造需要
`platform_ascendc::PlatformAscendC`。

**★ UB 版 Matmul 的接口（MGS 在 UB 内做 `QᵀQ` 时用）**（`matmul.h:182 / :188 / :205`）：
```cpp
__aicore__ inline void SetTensorA(const LocalTensor<SrcAT>& leftMatrix, bool isTransposeA = false) {}
__aicore__ inline void SetTensorB(const LocalTensor<SrcBT>& rightMatrix, bool isTransposeB = false) {}
__aicore__ inline void SetBias(const LocalTensor<BiasT>& inputBias) {}
```
**★ `GetTensorC` 到 UB 是 NZ 格式**（`matmul.h:296` 注释原文 "data format only supports NZ"）——
从 CUBE 拿回来的 `QᵀQ` 是 fractal 布局，**不能直接当行主序矩阵用**。
**→ 对 W1/W2 的现实建议：原型阶段 MGS 也走纯 VEC 路径**（见下方配方），
**不要为了 MGS 引入 Matmul + TCubeTiling**（那是性能阶段的事，且与"原型纯 AIV"的 §4 决策冲突）。

**纯 VEC 的 MGS 配方（用本表已核实的 API 组装）**
```
# 输入：Q (n×n, UB, 列为主序语义), 目标：Q 的列正交化
for j in 0..n-1:
    # r = Q[:, j] 已是 UB 中连续的一段（若按列存）→ 直接用
    for i in 0..j-1:
        # 内积 <q_i, q_j>
        Mul(tmp, Qcol_i, Qcol_j, n);           # : kernel_operator_vec_binary_intf.h:155-156
        ReduceSum(s, tmp, tmpBuf, n);          # : kernel_operator_vec_reduce_intf.h:301-303
        # q_j -= s * q_i
        Muls(tmp2, Qcol_i, s, n);              # : ..._vec_binary_scalar_intf.h:162-164
        Sub(Qcol_j, Qcol_j, tmp2, n);          # : ..._vec_binary_intf.h:115-116
    # 归一化
    Mul(tmp, Qcol_j, Qcol_j, n);
    ReduceSum(nrm2, tmp, tmpBuf, n);
    Rsqrt(inv, nrm2, 1);                       # : ..._vec_unary_intf.h:286/289
    Muls(Qcol_j, Qcol_j, inv, n);              # ★ 标量广播（需 V→S 同步取 inv）
```
**代价评估**：`n(n-1)/2` 次内积，每次 `O(n)` → **MGS 总工作量 ≈ n³/2，与一次 Jacobi sweep 同阶**。
对 n=512：约 6.7e7 FLOP/矩阵。**这是可接受的**（架构契约 §6 已裁定 MGS 必需）。

⚠️ **`Q` 按列存储 vs 按行存储**在这套配方里差别巨大：
若 `Q` 按**行主序**存在 UB（`Q[i*n+j]`），则"第 j 列"是 **stride = n 的不连续访问**，
`ReduceSum`/`Mul` 无法直接做 → **必须让 UB 里的 `Q` 按列主序存**（即 `Q[j*n+i]`，第 j 列连续）。
**→ 建议 W1/W2 在 UB 里就按列主序存 Q，写回 GM 时正好也是列主序，零转换成本。**
（架构契约 §2「eigenvectors `[*,n,n]`，**列**为特征向量」—— 官方要求输出就是列主序语义。）

---

## B2. `$A` 下 samples/examples/tools 的可抄代码模式

### B2.1 ★ 硬事实：`$A` 里**没有** `samples/` `examples/` 目录

```bash
find $A -maxdepth 4 -type d \( -name samples -o -name examples -o -name sample \)   # → 零命中
```
四个候选模板目录的**实际内容**（实测）：

| 目录 | 内容 | 有可抄的 kernel 代码吗 |
|---|---|---|
| `$A/tools/new_op_project_template/` | **8 个文件全是 CMake/CMakePresets/build.sh**；`op_kernel/` 只有 `CMakeLists.txt`(1209B) | ❌ **没有** |
| `$A/tools/op_project_templates/` | ~60 文件，全是 `CMakeLists.txt`/`*.cmake`/`build.sh`/Python codegen 工具 | ❌ **没有** |
| `$A/tools/ascendc_tools/` | 仅 `ascendc_npuchk_report.py`（7397B，解析 npuchk 日志的 `[Error ...]` 块） | ❌ 非 kernel |
| `$A/tools/tikicpulib/` | **是指向 `cpudebug` 的符号链接**，里面只有 cmake 包配置 + 头文件 + 预编译 `.so` | ❌ 非样例 |

`new_op_project_template/custom_op/CMakePresets.json:48-51` 记录了官方默认路径：
```json
"ASCEND_CANN_PACKAGE_PATH": { "type": "PATH", "value": "/usr/local/Ascend/cann" }
```
（本方安装是 `/home/wzh/go/ascend/cann-9.0.0` → **用 `--preset` 时必须覆盖此变量**。）

→ **唯一真正的 kernel 语料是 §B1.3 的 `opp/built-in/op_impl/ai_core/tbe/impl/ops_oam/ascendc/`（33 文件）。**

### B2.2 `tikicpulib`（CPU 仿真）的**精确编译参数**（W4 需要，我给 W6 的顺带交付）

**没有 README**（`find $A/tools/cpudebug -name "*.md"` 零命中）→ 参数只能从 CMake 包配置反推，
**而包配置是官方权威**：`$A/tools/cpudebug/cmake/targets-cpudebug.cmake:66-75`

```cmake
add_library(tikicpulib_ascend910 INTERFACE IMPORTED)
set_target_properties(tikicpulib_ascend910 PROPERTIES
  INTERFACE_COMPILE_DEFINITIONS "...$<$<STREQUAL:ascend910,ascend910B1>:__CCE_AICORE__=220;__DAV_C220__;__NPU_ARCH__=2201>;...;_GLIBCXX_USE_CXX11_ABI=0;__CCE_KT_TEST__=1;ASCENDC_CPU_DEBUG=1;ASCENDC_DEBUG=1"
  INTERFACE_COMPILE_OPTIONS "-std=c++17"
  INTERFACE_INCLUDE_DIRECTORIES ".../lib/include;.../include;.../compiler/tikcpp/tikcfw;.../compiler/tikcpp/tikcfw/impl;.../compiler/tikcpp/tikcfw/interface;.../compiler/ascendc/include/highlevel_api/lib/;.../compiler/ascendc/include/highlevel_api/impl/;.../compiler/ascendc/include/highlevel_api/lib/matmul;.../include/base"
  INTERFACE_LINK_LIBRARIES "-Wl,-Bdynamic,--no-as-needed;c_sec;...$<$<STREQUAL:ascend910,ascend910B1>:-lpem_davinci>;...;-lcpudebug;cpudebug_stubreg;cpudebug_cceprint;cpudebug_npuchk;-Wl,--as-needed"
)
```

**提炼出的最小参数集（Ascend910B1 / `__NPU_ARCH__=2201`）**：

| 项 | 值 |
|---|---|
| C++ 标准 | `-std=c++17` |
| **必需宏** | `-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -DASCENDC_DEBUG=1` |
| ABI | `-D_GLIBCXX_USE_CXX11_ABI=0` |
| **架构宏** | `-D__CCE_AICORE__=220 -D__DAV_C220__ -D__NPU_ARCH__=2201` |
| 头文件 | `-I$A/tools/cpudebug/include`（或 `tools/tikicpulib/include`）<br>`-I$A/x86_64-linux/tikcpp/tikcfw` `-I.../tikcfw/impl` `-I.../tikcfw/interface`<br>`-I$A/x86_64-linux/tikcpp/tikcfw/../../include` |
| 库 | `-L$A/tools/cpudebug/lib64 -L$A/tools/cpudebug/lib64/Ascend910B1 -L$A/x86_64-linux/lib64`<br>`-lcpudebug -lcpudebug_stubreg -lcpudebug_cceprint -lcpudebug_npuchk -lc_sec -lpem_davinci` |
| CMake 用法 | `find_package(tikicpulib REQUIRED)` + `target_link_libraries(x PRIVATE tikicpulib::Ascend910B1)`<br>（alias 定义在 `$A/tools/cpudebug/cmake/tikicpulib-config.cmake:37-44`） |

**CPU 仿真的启动宏** 🅰 `$A/tools/cpudebug/include/kern_fwk.h:191-194` 与 `:64-67`
```cpp
#define ICPU_RUN_KF(func, numBlocks, ...)                                    \
    do {                                                                     \
        AscendC::RunKernelFunctionOnCpu(func, #func, numBlocks, ##__VA_ARGS__); \
    } while (0)

#define ICPU_SET_TILING_KEY(tilingKey) \
    do {                               \
        g_tilingKey = tilingKey;       \
    } while (0)
```
`RunKernelFunctionOnCpu`（`kern_fwk.h:77-189`）内部**对每个模拟 block `fork()` 一个子进程**（:118），
并打印 `[SUCCESS][<coreName>][pid N] exit success!`。
**→ 这解释了我方 `docs/验证-CPU域端到端.md` 里观察到的"多进程输出"行为。**

CPU 域头文件的官方 include 组合（`$A/tools/cpudebug/include/tikicpulib.h:18-30`）：
```cpp
#include "kernel_fp16.h"
#include "kernel_bf16.h"
#include "kernel_vectorized.h"
#include "kernel_fp8_e5m2.h"   // ... fp8/fp4/hif8 ...
#include "stub_def.h"
#include "stub_fun.h"
#include "stub_reg.h"
#include "kern_fwk.h"
```

### B2.3 `adv_api` 目录清单（**找 API 时的索引**）

| 目录 | 关键文件（可用的高阶 API） |
|---|---|
| `adv_api/math/` | `cumsum.h`（`CumSum`，**910B 可用**，gate 含 2201）、`power.h`（`Sqrt/Rsqrt/Pow`）、`clamp.h`/`where.h`/`fma.h`/`axpy.h`/`hypot.h`、三角/指数/逻辑/位运算各族（每族带 `*_tiling.h`） |
| `adv_api/reduce/` | `reduce.h`（pattern 驱动 `ReduceSum/Max/Min/Mean/Prod/Any/All`）、`reduce_common.h`（`Pattern::Reduce::{R,RA,AR,ARA,...}`）、`sum.h`、`mean.h`、`reduce_xor_sum.h` + 各自 tiling |
| `adv_api/transpose/` | **`confusion_transpose.h`（`Transpose` 的 L2 版，**910B 可用**，见 `api_reference.md` §2.20(c)）**、`transdata.h`（`TransData`，ND↔NZ fractal 变换）、各 tiling |
| `adv_api/select/` | 只有 `selectwithbytesmask.h`（`Select`，mask 张量驱动） |
| `adv_api/index/` | 只有 `arithprogression.h`（`Arange`，生成 0..n-1 索引；**910B 可用**） |
| `adv_api/sort/` | `sort.h`（**910B 不可用！**）、`topk.h`（**可用**）、`topk_tiling.h`/`topk_tilingdata.h`/`topk_utils.h`、`sort_tiling_intf.h` |
| `adv_api/matmul/` | `matmul_intf.h`（**公共 alias**）、`matmul.h`、`matmul_client.h`、`matmul_tiling.h`、`bmm_tiling.h`、`matmul_config.h`、`constant_tiling.h` |
| `adv_api/utils/` | 只有 `init_global_memory.h`（`InitGlobalMemory`，GM 清零） |
| `adv_api/normalization/` `activation/` `quantization/` … | 与本设计无关 |

**`Arange` 对 eigh 有用**：生成 `0..n-1` 的索引张量喂给 `Gather` 做列置换。
🅰 `$A/x86_64-linux/asc/include/adv_api/index/arithprogression.h:32-49`
```cpp
/* !
 * \brief This function realizes the arithmetic sequence function. The formula is as follows:
 * dst[i+1] = dst[i] + diffValue
 *
 * \note support data type: half, float, int16_t, int32_t
 * \note Ascend910 support data type: half, float, int16_t, int32_t, int64_t
 */
template <typename T>
__aicore__ inline __in_pipe__(S) __out_pipe__(V, S) void Arange(
    const LocalTensor<T>& dst, const T firstValue, const T diffValue, const int32_t count)
```
（其 impl 用标量 `SetValue` 实现：`$A/x86_64-linux/asc/impl/adv_api/detail/index/arithprogression/arithprogression_common_impl.h:40,51`）

**`CumSum` 的签名** 🅰 `$A/x86_64-linux/asc/include/adv_api/math/cumsum.h:41-47`
```cpp
constexpr CumSumConfig defaultCumSumConfig = {true, false, true};
template <typename T, const CumSumConfig& config = defaultCumSumConfig>
__aicore__ inline void CumSum(LocalTensor<T>& dstTensor, LocalTensor<T>& lastRowTensor, const LocalTensor<T>& srcTensor,
    LocalTensor<uint8_t>& sharedTmpBuffer, const CumSumInfo& cumSumInfo)
```

### B2.4 辅助头（`ops_oam/ascendc/inc/`）
`kernel_utils.h` / `load_store_utils.h` / `platform.h` —— **可直接读的工程化工具函数**。
建议 W3（host）与 W4（CPU 仿真）各扫一遍（本次未逐行读，⚠️ 列为后续）。

---

## B3. ★ 910B 权威硬件参数（W5 的 `est_npu_ms` 建模依据）

### B3.1 首要来源：`platform_config/*.ini`（**华为随 CANN 9.0.0 发布，本机只读实读**）

路径：`$A/x86_64-linux/data/platform_config/Ascend910B{1,2,3,4,2C}.ini`

| 参数 | 910B1 | 910B2 | 910B3 | 910B4 | 910B2C | 910B（legacy 名） |
|---|---|---|---|---|---|---|
| 行号 | — | — | — | — | — | — |
| `NpuArch` | **2201** (L14) | 2201 | 2201 | 2201 | 2201 | 1001 (L11) |
| `AIC_version` | AIC-C-220 (L7) | c-220 | c-220 | c-220 | c-220 | **AIC-C-100** (L7) |
| `ai_core_cnt` | 24 (L17) | 24 | 20 | 20 | 24 | 30 (L14) |
| `cube_core_cnt` | 24 | 24 | 20 | 20 | 24 | — |
| **`vector_core_cnt`** | **48** (L19) | 48 | 40 | 40 | 48 | **0** (L15) |
| `memory_size` | 68719476736 (64 GiB) (L22) | 64 GiB | 64 GiB | 34359738368 (32 GiB) | （空） | （空） |
| **`l2_size`** | **201326592** (192 MiB) (L24) | 192 MiB | 192 MiB | 100663296 (96 MiB) | 192 MiB | 33554432 (32 MiB) |
| `cube_freq` | **1850** (L40) | 1800 | 1800 | 1500 | 1800 | 900 (L36) |
| **`ub_size`** | **196608** (192 KiB) (L55) | 196608 | 196608 | 196608 | 196608 | **262144** (L46) |
| `l1_size` | 524288 (512 KiB) (L48) | 512 KiB | 512 KiB | 512 KiB | 512 KiB | 1048576 |
| `l0_c_size` | 131072 (L47) | — | — | — | — | 262144 |
| `vec_calc_size` | **128** (L44) | 128 | 128 | 128 | 128 | 128 (L40) |
| `ubblock_size` | 32 (L56) | 32 | 32 | 32 | 32 | 32 |
| `ubbank_size` | 4096 (L57) | — | — | — | — | 4096 |
| `ubbank_num` | 64 (L58) | — | — | — | — | 64 |
| `padding_size` | 32 (L67) | — | — | — | — | 32 |
| `support_bf16` | 1 (L36) | — | — | — | — | — |
| `support_inf_nan` | 1 (L37) | — | — | — | — | — |

#### ⚠️⚠️ **最重要的一条：UB 是 192 KiB (196608 B)，不是 256 KiB**

- `Ascend910B1/2/3/4/2C.ini` **全部** `ub_size=196608`。
- `Ascend910B.ini:46` 却写 `ub_size=262144` —— 但那是一个**完全不同的 SoC 映射**
  （`AIC_version=AIC-C-100`、`NpuArch=1001`、`Arch_type=3`、`Short_SoC_version=Ascend910`，即 910A 系）。
- **裁定依据**：`$A/x86_64-linux/asc/include/tiling/platform/platform_ascendc.h:60-62` 原文
  ```cpp
  enum class SocVersion {
      ASCEND910 = 0,  // Ascend910A, Ascend910B
      ASCEND910B,    // Ascend910B1~4, Ascend910B2C, Ascend910_93 Serials
  ```
  + `$A/x86_64-linux/data/platform_config/Ascend910B1.ini:6 Short_SoC_version=Ascend910B`：
  **`AddConfig("ascend910b")` → `SocVersion::ASCEND910B` → `Ascend910B1~4/2C` 这一族 → `ub_size=196608`。**

**→ 与我方 `docs/架构契约-官方原型.md` §5.1「UB 可用 184 KB（910B，实测）」对账**：
`192 KiB − 8 KiB = 184 KiB`。
`ReservedSize` 枚举正好有 `RESERVED_SIZE_8K/16K/32K`（`platform_ascendc.h:88-92`），
`PlatformAscendC::ReserveLocalMemory(ReservedSize)`（`:146`）就是扣减机制。
**→ §5.1 的 184 KB 与"192KB 总量 − 8KB 预留"自洽 ✅（本次给这条实测值补上了官方出处）。**
⚠️ 但 **8 KB 这个默认预留值我没能在本 install 的库里找到硬证据**（符号被裁剪，见 §B3.4）——
标记为 **⚠️ 待真机/官方文档确认**。

#### `[AICoreMemoryRates]` 带宽类参数（用 **全部相同**：B1/B2/B3/B4/B2C 都一致）

`Ascend910B1.ini:69-82` 原文：
```ini
[AICoreMemoryRates]
ddr_rate=32
ddr_read_rate=32
ddr_write_rate=32
l2_rate=110
l2_read_rate=110
l2_write_rate=86
l1_to_l0_a_rate=512
l1_to_l0_b_rate=256
l1_to_ub_rate=128
l0_c_to_ub_rate=256
ub_to_l2_rate=64
ub_to_ddr_rate=64
ub_to_l1_rate=128
```
⚠️ **单位未在 ini 内标注**。**我不断言它等于 GB/s** —— 因为它看起来**不是**全芯片 HBM 带宽
（910B/Atlas A2 的公开 HBM 带宽是 ~1.6 TB/s 级）。**可能的解释**：per-die / per-AICore 归一化速率，
或某种内部代价模型单位。**→ 明确标为未解问题（见 `api_reference.md` §6 U7）。**

### B3.2 运行时查询 API（host 侧，W3/W5 用）🅰

`$A/x86_64-linux/asc/include/tiling/platform/platform_ascendc.h`（**注意不在 `$A/include/` 下，
在 `$A/x86_64-linux/asc/include/tiling/platform/`**）：

```cpp
enum class CoreMemType {                                       // :47-58
    L0_A = 0, L0_B = 1, L0_C = 2, L1 = 3, L2 = 4, UB = 5, HBM = 6, FB = 7, BT = 8, RESERVED
};

class PlatformAscendC {                                        // :94
    uint32_t GetCoreNum(void) const;                           // :104
    uint32_t GetCoreNumAic(void) const;                        // :109
    uint32_t GetCoreNumAiv(void) const;                        // :114  ★ 48 (910B1)
    uint32_t GetCoreNumVector(void) const;                     // :119
    uint32_t CalcTschBlockDim(uint32_t sliceNum, uint32_t aicCoreNum, uint32_t aivCoreNum) const;   // :127
    uint32_t CalcTschNumBlocks(uint32_t sliceNum, uint32_t aicCoreNum, uint32_t aivCoreNum) const;  // :136
    uint32_t GetLibApiWorkSpaceSize(void) const;               // :141
    void GetCoreMemSize(const CoreMemType &memType, uint64_t &size) const;    // :144  ★
    void GetCoreMemBw(const CoreMemType &memType, uint64_t &bwSize) const;    // :145  ★★ 带宽
    void ReserveLocalMemory(ReservedSize size);                // :146  ★ UB 预留
    SocVersion GetSocVersion(void) const;                      // :151
    NpuArch GetCurNpuArch(void) const;                         // :152
    uint32_t GetVecRegLen(void) const;                         // :154
};

enum class ReservedSize { RESERVED_SIZE_8K, RESERVED_SIZE_16K, RESERVED_SIZE_32K };  // :88-92
```
**`GetCoreMemBw(CoreMemType::HBM, bw)` 正是 W5 建模要的那个**（`:145`）。

**官方模板已在用其中两个**（`official-template/op_host/linalg_eigh.cpp:12-14`）：
```cpp
        int32_t num_cores_aiv = platform.GetCoreNumAiv();
        uint64_t ub_size;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
```
→ **W3 直接在这两行基础上补 `GetCoreNumAic()` 与 `GetCoreMemBw(CoreMemType::HBM, ...)` 即可。**

**`SocVersionMap(const char*)` 的映射表**（`platform_ascendc.h:189`）在库里，头文件看不到。

### B3.3 编译器 intrinsic 能力表（**判断"某条指令在 910B 上有没有"的一手依据**）🅱

`$A/x86_64-linux/data/platform_config/Ascend910B1.ini` 的 `[VectorCoreintrinsicDtypeMap]` 段（**行 205-282**）
逐条列出 910B 向量核支持的 intrinsic 与 dtype。**对 eigh 有用的抽样**（行号实测）：

| 行 | 内容 | eigh 相关性 |
|---|---|---|
| 205 | `0=Intrinsic_vrec\|float16,float32` | 倒数 |
| 206 | `1=Intrinsic_vadd\|float16,float32,int32,int16` | `Add` |
| 207 | `2=Intrinsic_vadds\|...` | `Adds` |
| 213 | `7=Intrinsic_vmax\|...` / 215 `9=Intrinsic_vmin` | `Max/Min` |
| 218 | `12=Intrinsic_vmuls\|...` | `Muls` ★ |
| 219 | `13=Intrinsic_vabs\|float16,float32` | `Abs` ★ |
| 230 | `24=Intrinsic_vconv\|...`（超长 dtype 列表，含 `f322f32r/f/c/a/z`） | 类型转换 |
| 236 | `30=Intrinsic_vsqrt\|float16,float32` | `Sqrt` ★ |
| 237 | `31=Intrinsic_vrelu\|...` | — |
| 244 | `42=Intrinsic_vsel\|float16,float32` | `Select` ★ |
| 245 | `43=Intrinsic_vcmp\|float16,float32` | `Compare` ★ |
| **248** | **`46=Intrinsic_vcmpv_eq\|float16,float32,int32`** | 比较 |
| 262 | `59=Intrinsic_sqrt\|int64,float32` | 标量 sqrt |
| 263 | `60=Intrinsic_abs\|int64,float32` | 标量 abs |
| **268** | **`67=Intrinsic_vtranspose\|uint16,int16,float16`** | ⛔ **无 fp32 → `Transpose(dst,src)` 不可用** |
| **274** | **`73=Intrinsic_vbitsort\|float16`** | 排序（fp16） |
| 277 | `76=Intrinsic_vmrgsort4\|float16` | 归并排序（fp16） |
| **305** | **`104=Intrinsic_vnchwconv\|int16,uint16,int8,uint8,float16,int32,uint32,float32`** | ✅ **有 fp32 → `TransDataTo5HD` 可用** |
| 306 | `105=Intrinsic_vcopy\|int16,uint16,float16,float32,int32,uint32` | `Copy` |
| 318 | `117=Intrinsic_vgather\|int16,uint16,float16,float32,int32,uint32` | ✅ `Gather` ★ |
| 319 | `118=Intrinsic_vmulconv\|u8f16f16,s8f16f16` | — |
| 326 | `125=Intrinsic_data_move_pad\|uint8,int8,uint16,int16,float16,int32,float32,uint32,bfloat16` | ✅ **`DataCopyPad` fp32** ★ |
| 327 | `126=Intrinsic_vreduce\|int16,uint16,float16,float32,int32,uint32` | `ReduceSum` ★ |
| 329 | **`128=Intrinsic_vbitsort32\|float16,float32`** | ✅ **fp32 32 路排序位排序** |
| 330 | **`129=Intrinsic_vmrgsort4v2\|float16,float32`** | ✅ **fp32 归并排序 v2** |
| 331 | `130=Intrinsic_vshl\|...` | — |

**交叉验证结论**（与 `api_reference.md` §2.20 / §4 一致）：
- `vtranspose` **无 fp32** → `Transpose(dst,src)` 不可用 ✅（与代码层面的 `(uint16_t*)` 强转完全吻合）
- `vnchwconv` **有 fp32** → `TransDataTo5HD` 可用 ✅（修正了我早先的误判）
- `data_move_pad` **有 fp32** → `DataCopyPad` 可用 ✅
- `vgather` **有 fp32** → `Gather` 可用 ✅
- `vbitsort32` / `vmrgsort4v2` **有 fp32** → fp32 排序硬件路径存在 ✅

（`Ascend910B.ini` 的对应段在 `[AICoreintrinsicDtypeMap]` 行 87-184，编号与 dtype 清单**不同**，
因为它描述的是 dav-c100；**W5/W1/W2 请以 `Ascend910B1.ini` 为准**。）

### B3.4 ⚠️ 未解决：`GetCoreMemBw` 的**实际数值**拿不到

- 已确认：`GetCoreMemBw` **在 `libtiling_api.a` 里是未定义符号**（`U platform_ascendc::PlatformAscendC::GetCoreMemBw(...)`），
  且 `grep -rl "GetCoreMemBw" $A/x86_64-linux/lib64/` **只命中 `libtiling_api.a`**（不含实现）。
- `libplatform.so`（375 KB，**符号被裁剪**）里能看到的只有解析器：
  `fe::PlatformInfoManager::ParseAICoreMemoryRates` / `ParseUBOfAICoreMemoryRates` /
  `ParseVectorCoreMemoryRates` / `ParseBufferOfAICoreMemoryRates`（`objdump -T` 实测），
  说明 ini 的 `[AICoreMemoryRates]` 段确实被解析，**但导出的 getter 不在本 install**。
- **结论**：**本机无法实测 `GetCoreMemBw(HBM)`**。W5 建模时**只能**：
  1. 用 `platform.GetCoreMemBw(CoreMemType::HBM, bw)` 在**真机**上取（提交到 CANNJudge 平台后可见），或
  2. 引用 §B3.1 的 `ddr_rate=32` **并明确标注单位未知**，或
  3. 用**公开的 Atlas A2 / 910B HBM 带宽**（需网络核实，见 §B3.5）。
  **三者都不能当成"实测"** —— 必须在报告里标注假设。

### B3.5 网络来源（**由 web 调研子任务补充，以那里给的 URL 为准**）
⚠️ 本文件撰写时，网络调研子任务尚未返回。**B3 的官方文档级 URL 缺口见下方 §B5 未决问题。**

---

## B4. `UPLO` 语义与 `A_eff` 补全的官方参考实现

### B4.1 本机实测：**CANN 9.0.0 里没有任何 `UPLO` 参考实现**

```bash
grep -rn "UPLO" $A/x86_64-linux/include/          # → 零命中
grep -rln "UPLO" $A/opp                           # → 零命中
find $A -iname "*linalg*" -o -iname "*eigh*" -o -iname "*syev*" -o -iname "*syevd*" -o -iname "*syevj*"
# → 只命中 $A/tools/ptoas/lib/libMLIR*Linalg*.so（MLIR 编译器的 LLVM 方言库，与本算子无关）
#   与 $A/x86_64-linux/include/ge/ge_external_weight_desc.h（无关）
```
**本 install 是一个「裁剪版 toolkit」**：`$A/opp/built-in/op_impl/ai_core/tbe/impl/` 下**只有 `ops_oam/` 一个子目录**，
`$A/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/` 下**只有 `aic-ascend910b-ops-info-oam.json`**
（实测只含 3 个 op：`DetectFlashAttentionScore` / `DetectFlashAttentionScoreGrad` / `DetectMatMul`）。
→ **`aclnnLinalgEigh` / `aclnnSyev*` 之类的官方算子实现【不在这台机器上】**，
它们属于 `op-plugin` / `ops-math` 等**独立仓**（见 §B1.2 的 ⚠️ 项）。

**→ 对 W1/W2 的直接后果**
1. `A_eff` 的补全逻辑（`L: tril(A)+tril(A,-1)ᵀ`；`U: triu(A)+triu(A,1)ᵀ`）**必须自研，没有任何官方代码可抄**。
2. 唯一可依赖的规范是**题面 + 我方 `docs/架构契约-官方原型.md` §2**（已完成双源核验）。
3. **`UPLO` 不进 `tiling_key`**（架构契约 §3.2 已裁定）—— 本机核实：`UPLO` 是 `Attr(String)`，
   而 `ASCENDC_TPL_*` 机制（`official-template/op_kernel/tiling_key_linalg_eigh.h`）只支持
   `ASCENDC_TPL_DATATYPE_DECL` 这类**编译期常量**，字符串属性无法进 tiling_key → **裁定正确 ✅**。

### B4.2 官方模板里 `UPLO` 的**取法**（可直接用）🅰
`official-template/op_host/linalg_eigh.cpp:22-23`：
```cpp
        const gert::RuntimeAttrs *attrs = context->GetAttrs();
        const char *attr_UPLO = attrs->GetStr(0);
```
**注意**：`GetStr(0)` 的 `0` 是**属性序号**（原型里只有一个 `Attr("UPLO")`，所以是 0）。
⚠️ 官方模板**没有**处理 `attr_UPLO == nullptr` 的情况（可选属性未传时）——
**W3 必须补 `nullptr → 'L'` 的默认分支**，否则可能段错误。
（`this->Attr("UPLO").AttrType(OPTIONAL).String("L")`，`official-template/op_host/linalg_eigh.cpp:64`，
声明了默认值 `"L"`，但 runtime 是否一定非空**需 W3 在平台上验证** ⚠️。）

### B4.3 我方可用的「等价参考」：`ref/jacobi_ref.py`
本项目 `ref/jacobi_ref.py`（pi 执行体产出）已实现并自测通过 UPLO 补全与 Jacobi 主循环，
**它可以充当 W1/W2 的语义对照真值**（但不是"官方实现"）：
- `ref/jacobi_ref.py`（13597 B，2026-10-10 12:11）
- `ref/cases/`（15 例，含 `n003_b01_L_random_garbage.npz` = **垃圾三角污染用例**）
- `ref/run_output_full.txt`（自测输出；记录 **n512 用例 orth=1.410e-04 FAIL** ——
  ⚠️ **本任务已定位该 FAIL 的根因：它是 `--no-reorth` 的产物，不是设计极限。**
  同一用例文件实测（探针脚本全文见 `README.md` §6.2）🅲：
  `reorth=False → orth=1.4555e-04 FAIL` / `reorth=True → orth=8.1284e-07 PASS`。
  佐证：`run_check.py:75` 会打印 `# Q 重正交: ...` 表头，而该输出文件里**没有**这一行。
  → **建议指挥官用当前代码重跑该输出文件；不要把"n512 必 FAIL"当约束**（详见 `README.md` 发现 8）。）

**→ 给 W1/W2 的 UPLO 实现要点（结合本表已核实的 API）**：
- **只读选中三角**：UB 全驻模式下，对第 `i` 行用
  `DataCopy(dst=A_ub[i*n+i], src=A_gm[i*n+i], count=n-i)`（`UPLO='L'`）——
  **按行截断天然跳过未选中的上三角**，不会读到垃圾值。
- **对称补全**：对 `k<i` 做 `A_ub.SetValue(k*n+i, A_ub.GetValue(i*n+k))` ——
  这是 §B1.3「模式 4」的 2-D 展平索引写法，**n(n-1)/2 次标量写**（n=512 → ~131k 次），
  ⚠️ **可能成为性能热点，原型可接受，性能阶段需换向量化方案**。
- **性能替代方案**（未验证，列为后续）：整块载入下三角 → `Duplicate` 清零上三角 →
  `TransDataTo5HD`/`ConfusionTranspose` 转置后 `Add` 回去。
  ⚠️ 需先确认 `ConfusionTransposeTiling` 在 host 侧的生成路径（`GetConfusionTransposeOnlyTilingInfo`，
  `$A/x86_64-linux/asc/include/adv_api/transpose/confusion_transpose_tiling.h:90 / 99`）。

---

## B5. 未决问题（**不要当成已解决**）

| # | 问题 | 现状 | 下一步 |
|---|---|---|---|
| B-U1 | `cann-learning-hub` 除 `skills/` 外的目录是否有 eigh/排序样例 | ⚠️ 网络调研未回 | web 调研子任务（§B1.5 末尾） |
| B-U2 | `cannbot-skills` 的 `.cannbot/cann-samples` / `ops-tensor` 内容 | ⚠️ 二手引用未复现 | 单独开 web 调研任务 |
| B-U3 | **910B HBM 带宽权威值**与 `ddr_rate=32` 的单位 | ⚠️ **未解**（§B3.4） | 官方文档 URL / 真机 `GetCoreMemBw` |
| B-U4 | UB 默认预留是否恰为 8 KiB（架构契约 §5.1「184 KB」的依据） | ⚠️ 枚举有 8K/16K/32K 三档，**默认值未证** | 真机打印 `GetCoreMemSize(UB)` + `ReserveLocalMemory` 前后对比 |
| B-U5 | `UPLO` 属性在 runtime 是否保证非空 | ⚠️ 未验证 | W3 在平台提交后观察 |
| B-U6 | `Transpose(..., TRANSPOSE_ND2ND_ONLY, tiling)` 对**任意 n** 的行为（n 非 16 对齐时） | ⚠️ 未验证 | CPU 仿真实测 |
| B-U7 | `ops_oam/ascendc/inc/{kernel_utils.h, load_store_utils.h, platform.h}` 是否有更多可复用工具 | ⚠️ 未逐行读 | 后续小任务 |
| B-U8 | `Sort32` 在 n=512 全排序的**具体调用序列**（Concat→Sort32→MrgSort→Extract） | ⚠️ 未写出可运行配方 | W1/W2 若选路线 2 需专门攻坚 |

---

## 交接说明

**给 W1（`work/kernel_ub/**`）**
1. **抄 §B1.3 模式 3** 的 UB 二维行循环 + `SetVectorMask` + **`V_S` 事件同步**（`GetValue` 前必做）。
2. **抄 §B1.3 模式 4** 的 `SetValue(i*dim2+j)` 做 UPLO 补全与 `Q←I`（但**只放在一次性初始化/收尾**）。
3. **对角元更新用 groupnorm 的 bit-mask `Muls`**（§B1.3 模式 3 末段）而不是 `GetValue/SetValue`。
4. **排序**：原型走 §B1.4(h) 路线 1（自写标量选择排序），**不要 include `adv_api/sort/sort.h`**。
5. **UB 里的 `Q` 按列主序存**（`Q[j*n+i]`）→ MGS 的"列"是连续段，`Mul/ReduceSum/Sub/Muls` 可直接用。

**给 W2（`work/kernel_block/**`）**
1. **抄 §B1.3 模式 2** 的 `DataCopyPad` + `DataCopyExtParams`（**字节单位！**）——
   这是 `n` 任意值时唯一正确的搬运方式。
2. **抄 §B1.3 模式 1** 的「前 N-1 核均分 + 最后一核吃尾」切分（比 `ceil` 均衡）。
3. GM 分块模式的 `Q` 也按列主序组织，避免转置。

**给 W3（`work/host/**`）**
1. 官方模板 `op_host/linalg_eigh.cpp:12-14` 已给你 `GetCoreNumAiv()` 与 `GetCoreMemSize(UB)` ——
   按 §B3.2 补 `GetCoreMemBw(CoreMemType::HBM, ...)`。
2. **`UPLO` 必须补 `nullptr → 'L'` 分支**（§B4.2）。
3. `UB = 196608 B`（§B3.1），**不是 256 KB**。

**给 W4（`work/cpu_sim/**`）**
1. §B2.2 给了 **tikicpulib 的精确编译宏与库路径**（此前没有 README，这是从 CMake 包配置反推的官方参数）。
2. `ICPU_RUN_KF` / `ICPU_SET_TILING_KEY` 的原文在 §B2.2；CPU 仿真是 **fork 多进程**模型。

**给 W5（`work/perf/**`）**
1. §B3.1 是 910B 参数的**权威表**（`platform_config/*.ini`，带行号）。
2. **`ddr_rate=32` 单位未知 → `est_npu_ms` 的带宽项必须标注假设**（§B3.4）。
3. `cube_freq=1850 MHz`（910B1）、`vec_calc_size=128`、`vector_core_cnt=48` 可用于理论建模。

**本文件未完成**
- §B3.5 网络来源（等 web 调研子任务）。
- §B5 的 B-U1/B-U2/B-U3 三项**必须**由后续任务补齐才算"有出处"。
