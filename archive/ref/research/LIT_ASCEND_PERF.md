# LIT_ASCEND_PERF · 昇腾 910B / Atlas A2 性能问题的官方文献核查（Q1–Q5）

> **文档性质**：文献检索型。**本文只写这一个文件**；未改任何 kernel 源码，未编译，未上板，未提交。
> **平台**：Ascend 910B / Atlas A2（`dav-c220`，`__NPU_ARCH__ == 2201`），40 × AIV，1.8 GHz，UB 188416 B（= 192 KB − 256 B − 8 KB，见 §3.1 官方口径）。
> **检索时间**：2026-11-03（UTC+8）。官方文档站基线：`cann/asc-devkit@d231812bdb4e`，构建于 2026/11/03 21:21:05。
>
> **来源标注约定（全文强制）**
>
> | 标记 | 含义 |
> |---|---|
> | **【官方文档】** | 华为官方文档站原文（`asc.gitcode.com` 自动构建自 asc-devkit 仓 / `hiascend.com` doc_center 源页），逐字引用，附 URL |
> | **【官方仓库】** | 官方开源仓（`gitcode.com/cann/*`、`github.com/Ascend/*`、`hw-native-sys/pto-isa`）的 md/代码原文 |
> | **【第三方博客】** | CSDN / 博客园 / 知乎等个人文章，**未经复现** |
> | **【学术论文】** | 同行评议或 arXiv 论文 |
> | **【本文推断】** | 由已引用事实做的算术或工程推演，**不是引用** |
> | **查不到** | 检索不到一手来源。**本文绝不补数字。** |
>
> 检索过程中遇到的三类硬限制，已计入 §7：`gitcode.com/<repo>/blob/...` 页面为 JS 渲染（只返回导航条，抓不到正文）；`zhuanlan.zhihu.com` 直连 403；`blog.csdn.net` 部分文章 521。

---

## §0 七行摘要

1. **Q1（最高优先级）：`DataCopyPad` 相对 `DataCopy` 的"额外固定开销"在任何官方文档里都没有 cycle/µs 数字——查不到。** 官方只给机制（A2 上 Normal 模式"每一个数据块都需要填充数据至32字节对齐"）和两条量化硬口径（单次搬运 ≥ 16 KB 才接近峰值带宽；避免 for 循环，官方原话"二者效率差距极大"）。我们实测的 4.5 µs vs 0.3 µs（15×）**无法用官方数字证实或证伪**，但方向上与"按条计 + 每块 32 B 补齐"一致。
2. **Q1 附带的一手收获**：官方给出**"全核头开销 ≈ 20–21 µs（Atlas A2）"**（空 kernel 的 `TaskDuration` 口径）。这是全部官方材料里**唯一一个可以直接拿来校准"每调用固定开销"的数量级**，也是我们 45–75 µs"混合启动税"的官方对照值。
3. **Q2：`SyncAll` 的任何公开时延数字（cycle 或 µs）——查不到。** 官方 API 页、约束说明、PTO 虚拟 ISA 手册全无。官方只有定性排序（软同步"性能较差"、A2 建议用硬同步、`CrossCoreWaitFlag` 在 2201 上阻塞全部流水），以及"头开销随核数增加而增加"的**一张图（无文字数字）**。
4. **Q3：UB 的 bank 结构官方写得很清楚，而且和我们的推断有一处硬冲突**：官方是 **48 个 bank**（每 bank 128 行 × 32 B），再组织成 **16 个 bank group × 3 个 bank**；我们记的"16 个 bank"是**组**不是 bank。粒度对上了：**Vector 每拍能从每个 bank group 读/写一行 ⇒ 16 × 32 B = 512 B/cycle**。
5. **Q4：1.8 GHz 有两处官方反推支持（`aiv_total_cycles / aiv_time = 1800.0 MHz`；`11.06 TOPS = 48 AIV × 128 op/cycle × 1.8 GHz`），但官方从不把 AIV 主频写成规格；且第三方规格表称 910B4 是 1.5 GHz ⇒ 必须在本机实测。** "9.22 TFLOPS" 不是官方白皮书数字，是 40 × 64 × 2 × 1.8 GHz 的**推导值**。
6. **Q4 的杀手级对照：官方明确一个向量迭代 = 8 个 DataBlock = 256 B，float32 即 64 个元素。** 我们"每句 31.9 cycle"意味着只跑到单 AIV 峰值的 ~1/32，官方上限（64 fp32/迭代）**否掉了"31.9 cycle 是吞吐极限"这个解读**。
7. **Q5：`msprof op` 拿不到指令级 cycle，指令级 cycle 只能在 `msopprof simulator` 的指令流水图（trace.json / MindStudio Insight）里拿；而上板 `MemoryUB.csv` 每 block 有 `aiv_total_cycles`——用它反算主频是官方示例里现成的做法。** 且仿真器里 `SYNCALL` 是 no-op ⇒ SyncAll 代价只能上板测。

---

## §1 Q1 · `DataCopyPad` vs `DataCopy` 的固定开销

### 1.1 一句话判定

| 子问题 | 判定 | 置信度 | 依据 |
|---|---|---|---|
| ① `DataCopyPad` 的额外固定开销多少 cycle/µs | **查不到（官方零数字）** | — | 逐页读了 A2 的 API 页、内存访问优化 6 页、头尾开销 6 页，无一处给每调用开销 |
| ② 官方是否说"小 size 时不要用 `DataCopyPad`" | **没有这句话**。官方说的是"单次搬运 ≥16 KB"与"别用 for 循环" | 高 | §1.3、§1.4 |
| ③ `padMode`/`leftPadding` 是否强制逐行搬运 | **官方没说"逐行"**；但 A2 的 Normal 模式语义是"**每个数据块**都补齐至 32 B"，且 **A2 不支持 Compact（合并）模式** | 高 | §1.5 |
| ④ 有没有"多条小搬运合成一条"的官方写法 | **有，而且不止一种**；对 A2 最实用的是 `DataCopy` + `DataCopyParams`（高维切分） | 高 | §1.6 |

### 1.2 官方关于 `DataCopyPad` 的机制原文（A2/2201）

出处（官方文档，2026，`asc-devkit@d231812d`）：
<https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_GMToUB.html>

> 该接口提供将数据从 Global Memory 非对齐搬运至 Unified Buffer（UB）的功能，可以根据开发者的需要自行填充数据。
>
> **当每个搬运的数据块长度（blockLen）非32字节对齐时，每一个数据块都需要填充数据至32字节对齐。**
>
> 特别地，针对 Ascend 950PR&950DT 系列产品，支持 Compact 模式，该模式支持单个数据块非32字节对齐，将所有数据块合并成一个连续数据块，在该数据块右侧填充数据至32字节对齐。

同一页的 `PaddingMode` 定义（逐字）：

> ```
> enum class PaddingMode : uint8_t {
>     Normal = 0, // 默认模式，与原有数据搬运格式保持一致，每次数据搬运都会补齐至32字节对齐
>     Compact,    // 紧凑模式，允许单次搬运不对齐，统一在整块数据末尾补齐至32字节对齐
> };
> ```

**产品支持矩阵（同一页，逐字）**：含 `mode` 模板参数的原型 —— Ascend 950PR&950DT **支持**；**Atlas A3 不支持；Atlas A2 不支持**；Atlas 200I/500 A2 推理产品不支持。

⇒ **对 910B（A2）来说，`DataCopyPad` 只有 Normal 一种模式，`PaddingMode::Compact` 这条路在本平台上不存在。** 这一条直接否掉了我们一个候选优化方案（见 §6 第 3 行）。

**官方在这一页给的全部"数量"只有**：目的地址需 32 B 对齐、源地址需 1 B 对齐、`leftPadding`/`rightPadding` 所占字节数均不能超过 32 字节。**没有任何时间/cycle 数字。**

### 1.3 官方唯一的量化门槛：16 KB

出处（官方文档，2026）：<https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/transfer_larger_data_blocks.html>
（本页【优先级】高）

> 搬运不同大小的数据块时，对带宽的利用率（有效带宽/理论带宽）不一样。根据实测经验，**单次搬运数据长度16KB以上时，通常能较好地发挥出带宽的最佳性能**。因此对于单次搬运，应考虑尽可能的搬运较大的数据块。

注意官方**只给曲线图**（`gm_ub_bw.D238Ga1G.png`、`ub_gm_bw.BxcEzh4M.png`），正文不给任何数值。本项目前一份文档 `W571x_MTE2_OVERHEAD.md` §1.2 对这两张图做过像素读取 + 最小二乘拟合，得到固定项 ≈ 0.16–0.35 µs/条、GM→UB 饱和带宽 ≈ 35.6 GB/s —— **那是我们的读图推断，不是官方数字**，本文原样继承该标注。

### 1.4 官方明确"效率差距极大"：别用 for 循环

出处（官方文档，2026，【优先级】高）：<https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/efficient_transfer_api.html>

> 在使用搬运API时，应该尽可能地通过配置搬运控制参数实现连续搬运或者固定间隔搬运，**避免使用for循环，二者效率差距极大**。如下图示例，图片的每一行为16KB，需要从每一行中搬运前2KB，针对这种场景，使用for循环遍历每行，**每次仅能搬运2KB**。若直接配置 `DataCopyParams` 参数（包含 `srcStride`/`dstStride`/`blockLen`/`blockCount`），则可以达到**一次搬完**的效果，每次搬运 **32KB**。

官方给的正例代码（逐字）：

```cpp
DataCopyParams copyParams;
copyParams.blockCount = imgHeight;
copyParams.blockLen  = copyWidth / 8;              // 单位 DataBlock(32Byte)，每个 DataBlock 内有 8 个 float
copyParams.srcStride = (imgWidth - copyWidth) / 8; // 两次搬运 src 之间的间隔，单位 DataBlock
copyParams.dstStride = 0;                          // 连续写
DataCopy(tensorGM, tensorIn, copyParams);
```

**这是官方对我们 Q1 场景（n 条 64 B 小行）最直接的回答**：n 条 64 B 若步长规则，就是 `blockCount = n`、`blockLen = 64/32 = 2`、`srcGap = (pitch − 64)/32`、`dstGap = 0` 的**一条** `DataCopy`，而不是 n 条 `DataCopyPad`。

**官方给出的参数单位（同一族 API，官方文档）**：<https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopy_GMAndUB_highdim_split.html>
`blockCount ∈ [0, 4095]`；`blockLen ∈ [0, 65535]`，**单位 DataBlock（32 B）**；`srcGap`/`dstGap` **单位 DataBlock（32 B）**，定义为"前一个数据块的**结束地址**与后一个数据块的**起始地址**之差"。产品支持：Atlas A2 **支持**。

⇒ 关键推论【本文推断】：64 B 恰好是 32 B 的整数倍，所以**用 `DataCopyPad` 搬 64 B 行并不会产生任何 padding 浪费**。也就是说，我们实测到的 4.5 µs（n 条）vs 0.3 µs（1 条整块）**不能用"padding 浪费"解释**，只能是"每条指令/每块的固定代价 × n"。若 n = 64，则 4.5 µs / 64 ≈ **70 ns/块 ≈ 126 cycle/块 @1.8 GHz**；若 n = 32，≈ 141 ns/块 ≈ 253 cycle/块。**这两个数都是本文的算术，没有官方依据，必须实测确认 n 与时钟。**

### 1.5 ③ `padMode`/`leftPadding` 是否强制逐行搬运？

- 官方文本里**没有"逐行/row by row"这个说法**。官方的粒度词是"**数据块（block）**"：`blockCount` 个块，每块 `blockLen` 字节；`leftPadding`/`rightPadding` 是"在**搬运数据左边或右边**填充数据"（≤32 B/侧）。
- 因此准确表述是：**A2 上 `DataCopyPad` 的搬运与填充粒度都是数据块**，`isPad=0/1` 只决定"填不填"，`leftPadding/rightPadding` 只决定每块两侧填多少字节，**它们不改变"块"这个粒度本身**。
- **真正"强制逐块"的是 A2 缺少 Compact 模式**：官方明说 Compact 才能"将所有数据块合并成一个连续数据块"（§1.2 原文），而 Compact 仅 950 支持。⇒ 在 910B 上，`DataCopyPad` 无法把 n 个块表达成一条连续流。
- 另有官方旁证（950 上的对比页，机制通用）：<https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/reduce_invalid_data_transfer.html> ——48 B × 3 块的例子中，Normal 模式"最终搬运了 192B，其中包含 48B 的无效数据"，Compact 模式"最终搬运了 160B，其中包含 16B 的无效数据"。**该页明确标注"该性能优化建议适用于：Ascend 950PR&950DT 系列产品"，A2 不适用。**

### 1.6 ④ "多条小搬运合成一条"的官方写法（A2 可用的 vs 不可用的）

出处（官方文档，2026，【优先级】中）：<https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_00018.html>
（同页 HTML 镜像：`reduce_non_contiguous_transfer.html`）

> 在非连续搬运场景可以使用 `DataCopyPad` 接口的 **Loop 模式**和 `DataCopy` 的**多维数据搬运接口**来减少搬运次数，优化搬运性能。
> 【总结】当数据块之间需要插入不同大小 Padding 时，使用 Loop 模式搬运代替多次的 `DataCopyPad` 能够**减少搬运指令的使用，提升性能**。
> 【总结】使用多维数据搬运在部分场景下能够减少搬运指令的条数，从而提升性能。

⚠️ **重要限定（逐字）**：该页开头声明"该性能优化建议适用于如下产品型号：**Atlas 350 加速卡**"，且正例中写"`DataCopy` 接口在 **Atlas 350 加速卡**上支持多维数据的搬运（NDDMA）"。

⇒ 对 910B（A2）可用的官方路径只有两条：
1. **`DataCopy` + `DataCopyParams`（高维切分）** —— 官方明示 A2 支持（§1.4 的产品支持表），单位 DataBlock，`blockCount ≤ 4095`。**这是我们的首选。**
2. **把单次搬运量做到 ≥ 16 KB**（§1.3 官方硬口径）。

而 **Loop 模式 / NdDma 在 A2 上的支持情况，官方文档只写了 350**，未在本页声明 A2 支持 ⇒ 记为"需单独核 `SetLoopModePara`/`NdDmaDci` 的产品支持矩阵"，见 §7。

### 1.7 Q1 小结（可直接落到设计上）

- 我们实测的 4.5 µs 若真是 n 条小搬运造成，**官方推荐的第一修正就是把它们合成一条 `DataCopy(DataCopyParams)`**；官方对"效率差距极大"是明说的（§1.4）。
- **不要指望在 A2 上用 `DataCopyPad` 的 Compact 模式**（不存在），也不要指望官方给出"小 size 别用 `DataCopyPad`"这句话（没有）。
- 若确实要搬非 32 B 倍数的行（例如 8 B、48 B），A2 上 **`DataCopyPad` 每块都要补到 32 B**，此时"补出来的无效字节"是真实带宽浪费（官方语义，§1.2），**这才是官方口径下 `DataCopyPad` 比 `DataCopy` 慢的真正来源**——而不是某个固定 API 税。

---

## §2 Q2 · 全核屏障 `SyncAll` 的真实代价

### 2.1 判定

| 子问题 | 判定 |
|---|---|
| ① 有没有公开的 `SyncAll` 时延数字（cycle/µs） | **查不到。** 官方 API 页、PTO 虚拟 ISA 手册、昇腾性能优化页全无；唯一沾到"数量级"的是一篇 CSDN 营销稿（见 §2.5，判定不可信） |
| ② 40 核 vs 20 核 vs 8 核差多少 | **查不到数字。** 官方只有"头开销随核数增加而增加"的**图**（无文字数值）。注意别把"头开销"当成"每次 SyncAll" |
| ③ 有没有比 `SyncAll` 更便宜的跨核同步 | **有，官方给了分层**：核内 `PipeBarrier/SetFlag` ≪ 点对点 `CrossCoreSetFlag/WaitFlag`（可绑 pipe、flagId 0–15）≪ 全核屏障；软 `SyncAll` 官方明说"性能较差"。**但依旧没有数字** |

### 2.2 官方 API 原文（en CANN 9.0，A2 支持软/硬双原型）

出处（官方文档，2026）：<https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0204.html>

- 适用性表：**Atlas A2 training/inference —— 软同步 √、硬同步 √**（Atlas 200I/500 A2 两者皆 ×）。
- 两种原型（逐字）：

```cpp
// 软同步
template <bool isAIVOnly = true>
__aicore__ inline void SyncAll(const GlobalTensor<int32_t>& gmWorkspace,
                               const LocalTensor<int32_t>& ubWorkspace,
                               const int32_t usedCores = 0);
// 硬同步
template <bool isAIVOnly = true, const SyncAllConfig& config = DEFAULT_SYNC_ALL_CONFIG>
__aicore__ inline void SyncAll();
```

- `isAIVOnly = true`（默认）：纯 Vector 算子全核同步，只同步 Vector 核；`false`：Cube/Vector 融合算子（且**软同步不支持 false**）。
- 同一页（本页约束段，摘其可核实要点）：**分离架构下建议用硬同步而非软同步，软同步"仅适用于纯 Vector 场景且性能较差"**；`numBlocks` 不得大于物理核数；**建议开启 batch mode**；Atlas 350 上软同步轮询需在调用间插入 Nop（推荐约 800 条 = 核数 × 200）。
  > 【注】该页正文在本次抓取中被中段截断，上述三条取自同页可见段落与官方 9.0 中文版同页；本项目 `W571_SYNC_COST.md` §1 存有该页逐字引文（同一文档基线），可交叉核对。

**→ 全页无一个时延/cycle 数字。**

### 2.3 点对点同步的官方语义（比全核屏障便宜的那条路）

出处（官方文档，2026，A2 支持模式 0/1/2）：<https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/CrossCoreSetFlag_ISASI.html>

> `CrossCoreSetFlag`：AIC/AIV 在完成本核前置位的 pipe 流水任务后，调用该接口，向调度模块上报本核任务已完成。调度模块收集所有参与核的上报信息，作为全局完成标志。
> `CrossCoreWaitFlag`：用于阻塞本核后续指令的下发（已下发指令可正常执行），直至调度模块确认所有应调用 `CrossCoreSetFlag` 的核均已上报完成。

- `pipe` 支持 `PIPE_V / PIPE_M / PIPE_MTE1 / PIPE_MTE2 / PIPE_MTE3 / PIPE_FIX`，**不支持 `PIPE_S` 与 `PIPE_ALL`**。
- 模式 0/1/2 在 **Atlas A2** 上支持（模式 4 仅 950）。
- 2201 架构页补充（官方）：<https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html>
  > `CrossCoreWaitFlag` 接口提供 pipe 模板参数，但**本架构版本的硬件指令不区分等待的流水**，因此 pipe 取值不影响实际执行效果，**`CrossCoreWaitFlag` 会阻塞全部流水的后续指令**。

⇒ 官方口径下的成本排序（定性）：**`SyncAll`（全核会合）≥ 点对点 `CrossCoreSetFlag/Wait`（且 A2 上 Wait 阻塞全流水）> 核内 `PipeBarrier`/`SetFlag`。** 没有一条数字。

### 2.4 PTO 虚拟 ISA 手册（官方仓库，2026）——也只有语义，且有一条对我们很重要的坑

出处（官方仓库 `hw-native-sys/pto-isa`）：<https://raw.githubusercontent.com/hw-native-sys/pto-isa/main/docs/isa/SYNCALL_zh.md>

- `SYNCALL` 两个模板参数：`SyncCoreType`（AIVOnly 默认 / AICOnly / Mix）× `SyncAllMode`（Hard=FFTS 硬件旗标 / Soft=GM 共享原子计数器）。
- 产品支持：**Atlas A2 支持**。
- 约束（逐字摘要）：只保证 barrier **到达**，不保证数据可见性（不刷 cache，跨核读写 GM 要自己 `dcci`/`dsb`）；Soft 模式要求所有核**同序同次**进入；**A2/A3 的 Hard AIC-only 编译成纯 cube kernel（`dav-c220-cube`）会 hang，必须按 MIX（`dav-c220`）编译**。
- **对我们的直接后果（逐字）**：
  > **CPU_SIM 中所有 `SYNCALL` 重载当前都是兼容性空操作（包括 Soft 模式），不会同步由 `LaunchKernelMultiCore` 启动的工作线程。**

⇒ **在仿真器里测 `SyncAll` 的代价是测不到的（no-op）。** 这条把 Q2 的测量方法直接钉死为"只能上板"。

### 2.5 唯一沾"数量级"的第三方说法，及为何判它不可信

【第三方博客】CSDN《CANN NEXT 系列干货：CANN 算子开发体验升级》（2026-04-23）：
标题页摘要中出现"**跨核同步也改进为 CrossCoreSetFlag / CrossCoreWaitFlag，从微秒级降到亚纳秒级，等待时间几乎可以忽略**"。
- 原文**未能抓取**（`blog.csdn.net` 返回 HTTP 521），只能拿到搜索引擎摘要。
- 判定：**不可采信**。跨核屏障的物理下界受 FFTS 消息往返 + 全核到达制约，"亚纳秒级"比一个时钟周期（0.556 ns）还小，不可能指屏障本身；大概率指"指令发射/寄存器级操作"或纯营销措辞。**不进入本文任何结论，仅登记。**

### 2.6 官方唯一可用的"核数 → 开销"关系

出处（官方文档，2026，中/英双版）：
- 中文：<https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_00012.html>
- 英文：<https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_00012.html>

> **头开销会随着使用的核数增加而增加。** 下图展示了这部分头开销随启动核数的变化情况。（图 1：头开销随启动核数的变化）
> 对于整体耗时在微秒级别且单核计算量耗时较少的算子，可以通过**减少启动核数并增加单核计算量**的方式来获得性能提升。

头开销的四个官方成因（逐字）：**核启动 / 核取址 TLB MISS / 同地址访问冲突 / 变量资源初始化**。

以及同一族英文页给出的**唯一数字**（官方，2026）：<https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_0009.html>

> Take **Atlas A2** training product / Atlas A2 inference product as an example. **The full-core header overhead is about 20–21 μs.** For operators whose latency is at the microsecond level, such as in the inference domain, the header overhead is an object worth optimizing.
> By analyzing the **on-board profiling** data (**TaskDuration data when the kernel is empty**), you can see the startup overhead of each core.

⚠️ **这是"整kernel全核头开销"，不是"每次 `SyncAll`"**。但它给了我们两个非常实用的东西：
1. **一个官方数值锚点 20–21 µs**（Atlas A2 全核）；
2. **一个官方测量方法**：空 kernel 的 `TaskDuration` = 每核启动开销。这正是 Q2/Q1 需要的单变量探针设计。

### 2.7 40/20/8 核的差值：官方图里有，文字里没有

官方那张"头开销随启动核数的变化"图（`zh-cn_image_0000002531510534.png` / `en-us_image_0000002531510534.png`）**只能看到趋势，正文不给任何刻度数值**。本次检索**未读取图像坐标**（铁律：不写除本文外的任何文件，故未下载图片）。⇒ **查不到具体数字。**

---

## §3 Q3 · UB bank conflict 与 lane packing

### 3.1 官方 bank 结构原文（这是本节最重要的一页）

出处（官方文档，2026，【优先级】高，适用于 Atlas A3/A2）：
<https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html>

逐字：

> 为了提高数据访问的效率和吞吐量，Unified Buffer（UB）采用了 bank（大小相等的内存模块）结构设计。**UB 总大小为 192K，划分为 48 个 bank。每个 bank 由 128 行组成，每行长度为 32B。这 48 个 bank 进一步组织为 16 个 bank group，每个 bank group 包含 3 个 bank**，例如 bank15、bank31 和 bank47 组成一个 bank group。
>
> 每个 bank 可以独立地进行数据的读写操作，允许多个数据请求同时进行。然而，当多个读写操作试图同时访问同一个 bank 或 bank group 时，由于硬件资源的限制，这些操作必须排队等待，会导致 bank 冲突，引起性能下降。
>
> 具体来说，**Vector 计算单元每拍（一个指令周期）能够从每个 bank group 中读取或写入一行数据。** 如果同一个 API 中的多个操作试图同时访问同一个 bank 或 bank group，Vector 计算单元无法在同一个周期内处理所有请求，导致这些请求排队等待。

**官方地址示例（逐字，图 2 说明）**：`0x10000` 在 bank16 上，`0x10020` 在 bank17 上，`0x20020` 在 bank33 上。

> 【本文推断，算术核对】48 × 128 × 32 B = 196 608 B = 192 KB ✓（与 2201 架构页 UB = 192 KB 一致）。
> 【本文推断】`0x20020` 与 `0x10020` 相差 `0x10000 = 65 536 = 2048 × 32 B`，两者 **bank_group 相同**（官方判为冲突）⇒ 组内周期在 DataBlock 计数上是 16 的整数倍。**精确的 bank 索引公式无法仅从正文反推**（需要图 1 的排布箭头），登记入 §7。

### 3.2 ① 我们推断 vs 官方原文，逐项核对

| 我们的说法 | 官方原文 | 判定 |
|---|---|---|
| 访问粒度 32 B = 1 DataBlock | "每个 bank 由 128 行组成，**每行长度为 32B**"；另见 §3.4 "每个 datablock … 长度 32Byte" | ✅ **对** |
| 16 个 **bank** 组 | "**48 个 bank** … 组织为 **16 个 bank group**，每个 bank group 包含 3 个 bank" | ⚠️ **半对半错**：组数 16 ✅，**bank 数是 48 不是 16** |
| 周期 512 B | "Vector 计算单元每拍能够从**每个 bank group** 中读取或写入**一行**" ⇒ 16 × 32 B = **512 B/拍** | ✅ **对**（且这是我们的**推导**，官方只给"每拍每组一行"这句话） |
| — | 官方还给了：**三种冲突类型**（读写/写写/读读），且"读读冲突"分双 src 与单 src 两种 | 我们没这层分类 |

### 3.3 官方"如何避免 bank conflict"章节 —— 有，且给了可量化的拍数

同一页给出 4 张表（逐字摘两条最关键）：

| 序号 | dst/src 地址 | `blk_stride` | 结论（原文） |
|---|---|---|---|
| 表2 示例1 | `0x1FE00` | **16** | "8 个 DataBlock 均在一个 bank group 下，故**全部冲突，8 拍完成一个 Repeat** 的写入" |
| 表2 示例2 | `0x1FE00` | **8** | "block0 和 block2 在一个 bank group，存在冲突，**4 拍完成一个 Repeat** 的写入" |

表4（单 src 读读冲突）给出与表2 完全对称的结论（"8 拍完成一个 Repeat 的读操作"）。

> 【本文推断，由官方两张表反推的通用规则】设一次迭代内 8 个 DataBlock 的块间距为 `s`（单位 DataBlock），则它们落在 `min(8, 16/gcd(s,16))` 个不同 bank group 上，**完成一个 Repeat 的拍数 = 8 / min(8, 16/gcd(s,16))**：
> `s = 1 → 8 组 → 1 拍`；`s = 2 → 8 组 → 1 拍`；`s = 4 → 4 组 → 2 拍`；`s = 8 → 2 组 → 4 拍`；`s = 16 → 1 组 → 8 拍`。
> 官方只验证了 `s=16 → 8 拍` 与 `s=8 → 4 拍` 两行，其余为外推。

官方还指到样例仓：<https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_ub>（"更多 UB Bank 冲突场景分析可参考 bank 冲突分析样例"）。

### 3.4 ③ 向量指令一次真的处理 64 个 fp32 吗？—— 官方：是（一个"迭代"）

出处（官方文档，2026）：<https://asc.gitcode.com/guide/programming_guide/library_api/basic_api/interface_classification/high_dim_split_api.html>

逐字：

> 矢量计算通过 Vector 计算单元完成 … Vector 计算单元**每个迭代会从 UB 中取出 8 个 datablock**（每个 datablock 数据块内部地址连续，**长度 32Byte**），进行计算，并写入对应的 8 个 datablock 中。
>
> 矢量计算 API 支持开发者通过 **repeatTime** 来配置迭代次数 … 假设 repeatTime 设置为 2，矢量计算单元会进行 2 个迭代的计算，可计算出 2 × 8（每个迭代 8 个 datablock）× 32Byte（每个 datablock 32Byte）= **512Byte** 的结果。如果数据类型为 half，则计算了 **256 个元素**。由于硬件限制，**repeatTime 不能超过 255。**
>
> 针对同一个迭代中的数据，可以通过 **mask** 参数进行掩码操作来控制实际参与计算的个数。

⇒ 严格推算【本文推断】：1 迭代 = 8 × 32 B = **256 B**；float32 = 256/4 = **64 个元素/迭代**；half = 128 个/迭代（官方明写 2 迭代 512 B = 256 个 half ✓）。
mask 位宽也印证：官方 float 掩码示例用 `mask = {6148914691236517205, 0}`（64 位逐比特，"1 表示参与计算"），即 **float32 一次迭代 64 lane**。

**结论：我们的"4 列 × 16 行 = 64 lane"在一次迭代内是官方支持的满宽度，但"一条指令"最多可含 255 个迭代。**

### 3.5 我们"列主序 `ld=16`"在官方规则下到底冲不冲突？—— 取决于怎么表达

这条是本次检索**最值得回报给算法侧**的一条：

- 若 64 lane 在 UB 里是**连续 256 B**（4 列 × 16 fp32，列主序、无空隙），则一次迭代的 8 个 DataBlock 块间距 `s = 1` ⇒ 8 个不同 bank group ⇒ **1 拍，无冲突**（按 §3.3 规则）。
- 若把"4 列 × 16 行"表达成 **8 个 DataBlock 块间距 = 16**（即每个 DataBlock 之间空 512 B），这正是官方表2 示例1 的 `blk_stride = 16` ⇒ **8 拍，8 倍慢**。
- `ld = 16`（16 个 fp32 = 64 B = **2 个 DataBlock**）对应的块间距 `s = 2` ⇒ 仍是 8 个不同组 ⇒ **1 拍**。

⇒ **只有当 `dataBlockStride` 是 16 的倍数（或 8 的倍数）时才会撞上官方的最差情形。** 若我们的 kernel 实测到"32 cycle/句"，**纯 bank conflict 最多只能解释 8 cycle**（§3.3），解释不了 32 —— 见 §4.4。

---

## §4 Q4 · 单条向量语句的真实吞吐

### 4.1 判定表

| 子问题 | 判定 |
|---|---|
| ① 910B 的 AIV 主频到底多少 | **官方从不把 AIV 主频写成规格（查不到规格页）**；但有两处**官方材料内部数字反推**都精确指向 **1800.0 MHz**；另有第三方表称 **910B4 = 1.5 GHz** ⇒ 必须本机实测 |
| ② 单 AIV 每 cycle 能发几条向量指令 | **官方无此说法**（查不到）。官方能给的只有"每拍/迭代 8 个 DataBlock = 256 B"（§3.4）⇒ 一条"1 迭代"的向量语句的理论吞吐占用 ≈ **1 cycle**（无冲突、无依赖） |
| ③ fp32 向量峰值是 9.22 TFLOPS 吗 | **不是官方白皮书数字。** 官方出现过的同类数字是 **11.06 TOPS**（对应 48 AIV）；40 AIV 的 **9.216 TFLOPS 是推导值**（40×64×2×1.8 GHz） |
| ④ 有没有微基准博客给实测吞吐 | **没有权威微基准。** 只有第三方科普"单周期 256 Bytes"与一篇论文的带宽类指标；我们的 17.7 ns/句 **无任何公开对照** |

### 4.2 ① 主频：两条官方内部数字反推，都指向 1800.0 MHz

**反推 A（最硬，官方示例表的行内自洽）**
出处（官方仓库 `Ascend/msopprof` 快速入门，2026）：<https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/quick_start/msopprof_quick_start.md>

官方给出的 `MemoryUB.csv` 示例（逐字照抄）：

| block_id | sub_block_id | aiv_time(us) | aiv_total_cycles | aiv_ub_read_bw_vector(GB/s) | aiv_ub_write_bw_vector(GB/s) |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 0 | vector0 | 7.456666 | 13422 | 1.023164 | 0.511582 |
| 1 | vector0 | 9.914444 | 17846 | 0.769523 | 0.384762 |
| 2 | vector0 | 10.001111 | 18002 | 0.762855 | 0.381427 |
| 3 | vector0 | 9.684444 | 17432 | 0.787799 | 0.393899 |
| 4 | vector0 | 9.747222 | 17545 | 0.782725 | 0.391363 |
| 5 | vector0 | 9.062222 | 16312 | 0.84189 | 0.420945 |
| 6 | vector0 | 9.293889 | 16729 | 0.820904 | 0.410452 |
| 7 | vector0 | 8.658889 | 15586 | 0.881105 | 0.440553 |

> 【本文推断，逐行算术】`aiv_total_cycles / aiv_time(µs)`：
> 13422/7.456666 = **1799.99**；17846/9.914444 = **1800.01**；18002/10.001111 = **1800.00**；17432/9.684444 = **1799.98**；
> 17545/9.747222 = **1800.00**；16312/9.062222 = **1800.00**；16729/9.293889 = **1800.00**；15586/8.658889 = **1799.99**。
> **8/8 行都给出 1800.0 MHz。** 这不是我们编的，是官方示例 CSV 里两列的自洽比例。

**反推 B（算力侧，官方文字里的 11.06 TOPS）**
出处（官方文档，2026，英文）：<https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_0009.html>

> if the theoretical peak computing power of an AI Processor for **float vectors is 11.06 TOPS**, the theoretical time required for performing a single instruction compute of **32K float elements** is 32K/11.06 TOPS = **0.003 μs**.

> 【本文推断】11.06e12 ÷ (64 lane × 2 FLOP) ÷ 48 AIV = **1800.3 MHz**。即 11.06 TOPS 恰好等于"**48 个 AIV × 64 fp32 lane × FMA(2 FLOP) × 1.8 GHz**"。
> ⚠️ 同时必须指出：**官方这段示例算术自身是松的**——它把 11.06 TOPS 当作"元素/秒"来除（32K/11.06e12 = 3 ns），而 11.06 TOPS 若按 FLOP 计，元素率只有一半（⇒ 应为 6 ns）。该页是"教学式理论值"，**不能当规格书用**。

**反推 C（第三方规格表，与我们板子最相关，也是最大风险点）**
【第三方博客】CSDN/鲲鹏昇腾开发者社区《昇腾 910B/910C/950 硬件规格速查表》（2026-09-15）：<https://hwcomputing.csdn.net/6aa8af828f401d3626604ea1.html>

> | 规格项 | Ascend910B2 | Ascend950PR PCIE | Ascend950PR Server |
> | CubeCore 核数 | **24** | 28 | 32 |
> | VectorCore 核数 | **48** | 56 | 64 |
> | 频率 (GHz) | **1.8** | 1.65 | 1.65 |
> | Cube 算力 BF16/FP16 | 353T | 378T | 432T |
> | UB | 192 KB | 248 KB | — |
>
> "910B 系列内部有裁剪：**910B3/910B4 均为 20 核**（**910B4 为 20 核@1.5GHz** / L2 96MB / Memory 32GB）… 同代 **1 AIC 配 2 AIV**（DAV_2201/DAV_3510 均验证）。"
> "**TFLOPS = M×K×N × 核数 × 频率(MHz) × 2 ÷ 10⁶**"（Cube MAC 16×16×16=4096）。

**⇒ 关键风险**：我们是 **40 AIV**（= 20 AIC × 2）⇒ 属 **910B3/B4 档**，而该表说 **910B4 是 1.5 GHz**。若真是 1.5 GHz，则：
- 我们"17.7 ns/句"= **26.6 cycle**（不是 31.9）；
- 40 AIV fp32 峰值 = 40×64×2×1.5 GHz = **7.68 TFLOPS**（不是 9.22）。

⇒ **必须在本机用 `aiv_total_cycles / aiv_time` 自测主频**（官方示例表就是现成模板，§5.2）。这是 Q4 唯一的可执行结论。

**官方架构页可交叉验证的部分**（官方文档，2026）：<https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html>
> 本架构中 AI Core 分为 AIC 和 AIV 两个独立的核 … **AIC 核与 AIV 核配比为 1：2** … Vector 计算单元的数据来自于 UB，**要求 32 字节对齐**。
> UB **192KB**（32 B 对齐），`ASC_UB_SIZE = 192*1024 - 256`；L1 512KB；L0A/L0B 64KB；L0C 128KB。
> 不同数据通路的带宽：L1→L0A（PIPE_MTE1）**256 B/cycle**；L1→L0B **128 B/cycle**。

⇒ 40 AIV 与官方"AIC:AIV = 1:2"完全自洽（20 AIC → 40 AIV）；**架构页不给核数与主频，核数须 `GetCoreNumAiv()` 取实际值**。
> 【本文推断 · 核对后**不完全吻合**，留作待查】官方给出的三档 UB 口径（逐字）：`ASC_UB_SIZE = 192 * 1024 - 256` = **196 352 B**；不开 `--cce-disable-asc-reserved-ubuf` 时用户可用 `192KB - 256B - 8KB` = **188 160 B**；开了该选项时可用 **196 352 B**。
> 我们平台记的是 **188 416 B**（= 184 KiB），**与 188 160 B 差 256 B**。⇒ 这 256 B 的差额来源未知（可能是我们记的是 `UB_SIZE` 常量而非"可用上限"，或对应另一档预留策略），**登记为待核实项**，不影响本文任何结论。

### 4.3 ③ 9.22 TFLOPS 的出处核查

- **官方白皮书/规格页：查不到**"910B fp32 向量 = 9.22 TFLOPS"这个字符串，也查不到任何官方 910B fp32 向量峰值。
- **官方唯一同类数字**是 §4.2 反推 B 的 **11.06 TOPS**（且未在该页指明芯片型号）。
- **9.216 TFLOPS = 40 AIV × 64 fp32 lane × 2 FLOP/FMA × 1.8 GHz** —— 【本文推断】，与 11.06 TOPS / 48 AIV 的比例关系（40/48 = 0.833；11.06 × 0.833 = 9.22 ✓）自洽。
- 若主频是 1.5 GHz（910B4），则为 **7.68 TFLOPS**。
- ⚠️ 第三方 910B 规格表另给 **Cube BF16/FP16 353T（910B2）**、**378.88T（910B1）**、**~270T（910B4）** —— 与向量峰值不是一回事，**不要混用**。

### 4.4 ② 单 AIV 每 cycle 发几条向量指令；我们的 17.7 ns 可信吗

**官方没有任何"每 cycle 发射几条向量指令"的说法（查不到）**，能拿到的只有三个官方事实：
1. 一迭代 = 8 DataBlock = 256 B（§3.4）；
2. 每拍每组 bank group 读/写一行 32 B ⇒ 512 B/拍上限（§3.1）；
3. 队列深度：官方 2201 页 §5"指令队列深度"有表（本次抓取中段被截断，**Vector 队列深度未取到**；本项目 `W571x_MTE2_OVERHEAD.md` §1.5 已核实 **AIV 的 MTE2/MTE3 队列深度 = 16**，AIC 侧 MTE2 = 32）。

> 【本文推断 · 最重要的一段】把 17.7 ns 换算成 cycle 并和官方上限对撞：
>
> | 假设主频 | 17.7 ns = | 64 fp32（1 迭代）的理论下限 | 缺口 |
> |---|---|---|---|
> | 1.8 GHz（0.556 ns/cycle） | **31.9 cycle** | **1 cycle** | **32×** |
> | 1.5 GHz（0.667 ns/cycle） | **26.6 cycle** | 1 cycle | 27× |
>
> ⇒ "**每条依赖向量语句 17.7 ns（31.9 cycle）**"这个数**不可能是一条"满 64 lane、无冲突、无依赖"语句的吞吐**；它只能是以下之一：
> (a) **依赖链延迟**（相邻语句 WAW/RAW，流水未重叠）；
> (b) **bank conflict**（官方最差 8 拍，**最多只能解释 8 cycle，解释不了 32**）；
> (c) 语句里其实包含**多个迭代**（例如 4 列 × 16 行 × 4 矩阵 */
> (d) 计时里混入了标量/搬运/同步（`msprof op` 上板是 block 级，见 §5）。
>
> ⇒ 结论：**这个数是"某种串行条件下的每句耗时"，不能当吞吐常数用**；要用 §5 的指令流水图把它拆开。

### 4.5 ④ 第三方"微基准"检索结果

| 来源 | 内容 | 判定 |
|---|---|---|
| 【第三方博客】CSDN《摒弃标量思维：深入 Ascend C 向量指令的 Mask 与 Repeat 机制》(2025-12-17)：<https://cann.csdn.net/69ef0b6c54b52172bc70472f.html> | "**达芬奇架构的 Vector 单元单周期可以处理 256 Bytes 的数据**。对于 float16 (2 Bytes)，一刀下去能切 128 个数" | 与官方"每迭代 8×32 B = 256 B"**一致**，但把"每迭代"改说成"每周期"——**这是它自己的断言，官方没写"每周期"**。⚠️ 引用时必须区分 |
| 【学术论文】arXiv:2505.15112《Parallel Scan on Ascend AI Accelerators》(IPDPS'25 / v2 2026-01-02)：<https://arxiv.org/abs/2505.15112> | 多核 scan 达 **memcpy 带宽的 74.9%**；单核相比纯向量实现 **5×–9.6×**；radix sort 3.3× | **不给** AIV 主频、不给单指令吞吐、不给 SyncAll 时延。可作"带宽可达性"参照 |
| 【第三方博客】the moonlight 对该论文的解读 | "**MCScan … utilizes all available Cube and Vector cores (20 Cube, 40 Vector on 910B4)**，两阶段之间用 **global synchronization barrier (SyncAll)**" | 佐证 **910B4 = 20 AIC / 40 AIV**（与我们的 40 AIV 自洽）；只说用了 SyncAll，**无代价数字** |

---

## §5 Q5 · `msprof` 性能剖析的正确用法

### 5.1 ① `msprof op` 报的时间含什么、不含什么

**官方口径（一）· 采集对象**：官方文档《获取性能数据》（CANN 8.5，2026）：
<https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/850/opdevg/Ascendcopdevg/atlas_ascendc_best_practices_10_0008.html>

> 在进行性能优化之前，需要拿到准确的性能数据 … Ascend C 提供了多种性能测试方法，包括**上板 Profiling**、**单算子性能仿真流水图**等手段。
> ```
> msprof op --output=$HOME/projects/output $HOME/projects/MyApp/out/main
> ```
> 图 1 `PipeUtilization.csv`（计算单元和搬运单元耗时占比）文件示例

**官方口径（二）· 含头开销（关键）**：官方英文页：<https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_0009.html>
> **the header overhead is the latency generated before the operator performs compute**, including the latency caused by **core startup, core addressing TLB miss, access to the same address**, and variable resource initialization … the full-core header overhead is about **20–21 μs** …
> By analyzing the on-board profiling data (**TaskDuration data when the kernel is empty**), you can see the startup overhead of each core.

⇒ **结论（可执行）**：
- `msprof op` 报的是 **device 侧 task 时间**，**含核启动/头开销**（这就是空 kernel 也有 TaskDuration 的原因），**不含 host 侧 tiling、launch、`aclrtLaunchKernel` 调用返回的耗时**——官方 optim 页把 host 侧的 tiling 描述为"Host 侧计算 Tiling 的默认函数"（TilingFunc），与 device 侧 profile 数据分属两层。
- **因此我们"1 142 µs 宽 launch 税"若被 `msprof op` 计入，它只能是 device 侧的（头开销 + 空转），不可能是 host 侧 tiling。** 这条对 `W571_SYNC_COST.md` §6.4 的悬案是决定性的：**要分辨"host 侧还是 device 侧"，`msprof op` 单算子**不够，必须用带 ACL 层采集的 `msprof`（模型/任务级）看 host-device 时间线。

### 5.2 ② 怎么拿到单条指令级的 cycle

**官方路径 A（指令级，只能仿真）**：
<https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/850/opdevg/Ascendcopdevg/atlas_ascendc_best_practices_10_0008.html>

> 算子调优工具 msProf 支持**仿真环境**下的性能数据采集和自动解析 …
> 在 Chrome 浏览器中输入 "`chrome://tracing`" 地址，并将通过 **`msprof op simulator` 生成指令流水图文件（`trace.json`）** 拖到空白处打开，键盘上输入快捷键（W：放大，S：缩小，A：左移，D：右移）可进行查看。
> **指令流水图支持 MindStudio Insight 可视化呈现** … 用户可通过分析时序图中的**指令详情、指令执行时间、指令关联代码的调用栈及指令/流水间同步连线**等信息，识别**微观指令**的时序优化点。

**官方路径 B（block 级 cycle，上板就有）**：
<https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/quick_start/msopprof_quick_start.md>
`MemoryUB.csv` 字段含 `aiv_time(us)` 与 **`aiv_total_cycles`**（§4.2 反推 A 的表）。⇒ **上板拿不到"每条指令"的 cycle，但拿得到"每 block 总 cycle"**，用它做 主频校准 + 总周期预算。

**官方路径 C（工具能力对照表）**：官方文档《性能调优》：
<https://asc.gitcode.com/guide/programming_guide/debug_and_tuning/performance_tuning.html>
> msOpProf 工具包含 **msopprof** 和 **msopprof simulator** 两种使用方式，协助用户定位**算子内存、算子代码以及算子指令**的异常 … （表 1 msopprof 和 msopprof simulator 功能说明表）

### 5.3 ③ simulator 模式 vs 真机模式的官方区别（逐字）

出处（官方仓库 `Ascend/msopprof`，2026）：<https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/quick_start/msopprof_quick_start.md>

> **上板**：可精确捕获算子运行耗时、各 Pipe 使用情况、内存带宽、Cache 行为等真实硬件特性，而这些往往是**仿真器难以高保真复现**的关键指标。
> **仿真**：在**指令流追踪、代码热点定位**等方面提供更完整、稳定的分析能力，但**对内存访问延迟、带宽瓶颈等硬件相关行为的模拟精度有限**。
> 因此，建议结合两种方式，互补优势，实现全面性能诊断。若某些场景下您没有真实硬件（NPU 卡），可以使用仿真模式进行初步的性能估算和热点分析。

命令（逐字）：
```bash
# 上板
msopprof --output=./msopprof_output_npu ./execute_add_op
# 仿真（--soc-version 可用 python3 -c "import acl; print(acl.get_soc_name())" 取）
msopprof simulator --soc-version=Ascendxxxyy --output=./msopprof_output_sim ./execute_add_op
```
产物：csv + bin；bin 用 **MindStudio Insight**（Import Data → `visualize_data.bin` → Details）看热力图/Roofline/代码热点。

> ⚠️ **对我们的硬约束（官方仓库 `pto-isa`，§2.4）**：仿真器里 `SYNCALL` 是 no-op ⇒ **SyncAll 的代价在仿真里恒为 0，只能上板测**。
> ⚠️ 另一条：官方建议仿真前在 CMakeLists 加 `-g`（`add_ops_compile_options(ALL OPTIONS -g)` / `npu_op_kernel_options(ascendc_kernels ALL OPTIONS -g)`），否则指令流水图没有源码调用栈。

### 5.4 ④ 官方"性能调优标准流程"—— 有，是一条成体系的章节链

官方文档（CANN 8.5/9.0，2026）给出的流程：

| 步骤 | 官方页 |
|---|---|
| 1. 性能分析总览 | `atlas_ascendc_best_practices_10_0007.html`（Performance Analysis / 性能分析） |
| 2. **获取**性能数据（上板 + 仿真流水图） | `..._10_0008.html`（§5.1/§5.2 已引） |
| 3. **分析**性能数据（理论值 → 找瓶颈 → 头开销） | `..._10_0009.html`（Theoretical Parameters / How to Find Bottlenecks / 头开销 20–21 µs） |
| 4. SIMD 算子性能优化（内存访问 / 向量计算 / 头尾开销 三大块） | `..._10_0010.html` → `..._10_0011.html`（头尾开销）→ `..._10_0016.html`（内存访问） |
| 5. 头尾开销优化 5 条 | `..._10_00011.html`：设置合适核数/Kernel类型、限制 TilingData 结构大小、避免 TPipe 在对象内创建初始化、删除 Workspace 冗余操作、设置 DCI 编译选项减少尾开销 |

**官方"理论值"三件套（可直接当我们的 roofline 基线，逐字/摘）**：
> 数据搬运理论时间 = 搬运量 / 理论带宽。例：AI Processor 的 **GM 峰值带宽约 1.8 TB/s**，搬 4096×4096 float = `4 × 4096 × 4096 / 1.8 TB/s = 37.28 µs`（1 TB = 10¹² B）。
> 计算理论时间 = 计算量 / 理论算力。例：float 向量理论峰值 **11.06 TOPS** ⇒ 32K 个 float 单次指令计算 = **0.003 µs**。
> **带宽利用率随单次搬运块大小变化；每次搬得少，实际性能达不到理论带宽。**
> 若 MTE2 与 MTE3 同时读写 GM，搬运流水时间 = (MTE2 搬运量 + MTE3 搬运量) / GM 带宽。

⚠️ 注意官方同时提醒：`aiv_vec_time` 口径 —— "在 SIMD 与 SIMT 混合编程场景下…**SIMT 与 SIMD 的总 VF 执行时间都记为 `aiv_vec_time`**，特别地，SIMT VF 执行期间读写 Global Memory 的时间也计入 `aic_vec_time`"（原文如此，疑为 `aiv_vec_time` 笔误）。⇒ **看 `aiv_vec_time` 时不能假设它只含纯计算。**

---

## §6 ★ 我们当前的假设 vs 官方/实测 对照表（本交付物的核心）

**读法**：`✅ 官方支持` / `⚠️ 部分对（细节错）` / `❌ 官方否掉` / `❓ 官方无记载（不可引用）`。
"实测"列中，凡本文件未上板的一律标 **[未复现]**。

| # | 我们的假设 | 官方/文献怎么说 | 判定 | 依据（URL / 年 / 类型） |
|---|---|---|---|---|
| 1 | `DataCopyPad` 搬 n 条 64 B 行 = **4.5 µs**，1 条整块 = **0.3 µs**，即固定开销按"条"计 | 官方**没有任何** `DataCopyPad` 每调用开销数字；只给"单次 ≥16 KB 才接近峰值带宽"和"避免 for 循环，二者效率差距极大" | **❓ 数字官方无记载；方向 ⚠️ 一致** | `transfer_larger_data_blocks.html`、`efficient_transfer_api.html`（2026，官方文档） |
| 2 | 64 B 行用 `DataCopyPad` 会因"补齐到 32 B"而浪费带宽 | **不成立**：64 B 已是 32 B 整数倍，官方语义下不产生 padding。A2 上真正的浪费只发生在 blockLen 非 32 B 倍数时 | **❌ 否掉（我们这条自洽性推断是错的）** | `DataCopyPad_GMToUB.html`（2026，官方文档） |
| 3 | 用 `DataCopyPad<T, PaddingMode::Compact>` 把多条 64 B 行合成一条连续搬运 | **A2 不支持** `mode` 模板参数；Compact 仅 950PR/950DT 支持；A3/A2 均"不支持" | **❌ 官方否掉（编译不过/不可用）** | 同上页"产品支持情况"（2026，官方文档） |
| 4 | `padMode`/`leftPadding` 强制"逐行"搬运 | 官方粒度词是"**数据块**"，不是"行"；Normal 语义 = "每个数据块都补齐至 32 B"；`isPad`/`leftPadding` 只控制填什么 | **⚠️ 部分对（机制对、措辞错）** | 同上页（2026，官方文档） |
| 5 | "多条小搬运合成一条"要自己手写 | 官方**已有推荐写法**：`DataCopy` + `DataCopyParams`（`blockCount/blockLen/srcGap/dstGap`，单位 DataBlock=32 B，A2 支持）；35 行页还给了 Loop/NdDma（**限 Atlas 350**） | **✅ 官方支持，且有现成写法** | `DataCopy_GMAndUB_highdim_split.html`、`..._10_00018.html`（2026，官方文档） |
| 6 | 全核固定开销（头开销）45–75 µs（MIX 三段式） | 官方：**Atlas A2 全核头开销 ≈ 20–21 µs**（空 kernel `TaskDuration` 口径）；头开销随核数增加 | **⚠️ 我们的数偏高 2–3×，需重新归因** | `..._10_0009.html`（2026，官方文档 en） |
| 7 | `SyncAll` 编译成 3 条指令，代价未知（取 0.5–5 µs，中心 2.5 µs） | 官方/ISA 手册**全无时延数字**；唯一"数量级"是 CSDN 营销稿"微秒级→亚纳秒级"（不可信） | **❓ 查不到** | `atlasascendc_api_07_0204`、`pto-isa/SYNCALL_zh.md`（2026，官方文档+官方仓库） |
| 8 | 40 核时 `SyncAll` 比 8 核贵 X 倍 | 官方只有"头开销随核数增加"的**图**，无文字数值；且"头开销"≠"每次 SyncAll" | **❓ 查不到** | `..._10_00012.html`（2026，官方文档，图 1 无刻度文字） |
| 9 | 软 `SyncAll(gm, ub, usedCores)` 只让子集参与 = 更便宜 | 官方：**分离架构下建议用硬同步**，软同步"仅适用纯 Vector 且**性能较差**"；软同步在 MIX 不支持 `isAIVOnly=false` | **⚠️ 部分对（能省"谁来等"，不一定省时间）** | `atlasascendc_api_07_0204`（2026，官方文档） |
| 10 | 跨核点对点 `<flagId, pipe>` 比全核屏障便宜 | 官方确认 `CrossCoreSetFlag/WaitFlag` 是点对点、可绑 pipe、模式 0/1/2 在 A2 支持；**但 A2 上 `CrossCoreWaitFlag` 阻塞全部流水** | **✅ 支持（且多一条官方警告）** | `CrossCoreSetFlag_ISASI.html`、`npu_arch_2201.html`（2026，官方文档） |
| 11 | UB：32 B = 1 DataBlock，**16 个 bank**，周期 512 B | 32 B/行 ✅；**48 个 bank**（128 行 × 32 B），组织成 **16 个 bank group × 3 bank**；每拍每组一行 ⇒ 512 B/拍 | **⚠️ 部分对：bank 数是 48，16 是"组"** | `avoid_bank_conflict_npu_arch_2201.html`（2026，官方文档） |
| 12 | 一次向量语句处理 64 个 fp32 | 官方：1 迭代 = 8 DataBlock × 32 B = **256 B**；float32 ⇒ **64 元素**；mask 64 bit；`repeatTime ≤ 255` | **✅ 官方支持（"一个迭代"，≠"一条指令只算一次"）** | `high_dim_split_api.html`（2026，官方文档） |
| 13 | 列主序 `ld=16` 的 4×16 lane 打包不会有问题 | 若 64 lane 连续 256 B（`s=1` 或 `s=2`）⇒ 8 个不同 bank group ⇒ **1 拍，无冲突**；若表达成 `blk_stride=16` ⇒ 官方表2示例1 的 **8 拍** | **⚠️ 取决于表达方式（同一逻辑两种写法差 8×）** | 同上 bank 页表 2（2026，官方文档）+ 本文 §3.3 外推 |
| 14 | 每条依赖向量语句 17.7 ns = **31.9 cycle @1.8 GHz** | 官方上限：64 fp32/迭代 ⇒ 理论 1 cycle；bank conflict 最差 8 拍。**31.9 cycle = 峰值的 1/32** ⇒ 不是吞吐，只能是依赖延迟/多条语句/混入其他指令 | **❌ 否掉"吞吐常数"这个解读** | `high_dim_split_api.html` + `avoid_bank_conflict...2201.html`（2026，官方文档） |
| 15 | AIV 主频 **1.8 GHz** | 官方无规格页；**两处官方内部数字反推都是 1800.0 MHz**（`aiv_total_cycles/aiv_time` 8/8 行；11.06 TOPS ÷ 48 AIV）；**第三方称 910B4 = 1.5 GHz** | **✅ 1.8 GHz 有强支持，但 ⚠️ 40 AIV 档可能是 1.5 GHz** | `msopprof_quick_start.md`（2026，官方仓库）、`..._10_0009.html`、`hwcomputing.csdn.net`（2026，第三方） |
| 16 | fp32 向量峰值 **9.22 TFLOPS** | 官方无此数字；官方只有 **11.06 TOPS（48 AIV）**。9.216 = 40×64×2×1.8 GHz（**推导值**）；若 1.5 GHz 则 **7.68** | **⚠️ 推导值，非官方数字** | `..._10_0009.html`（2026，官方文档）+ 本文算术 |
| 17 | 单 AIV 每 cycle 发几条向量指令（我们没查清） | 官方**无记载**（查不到）；2201 页 §5"指令队列深度"有表但本次抓取被截断 | **❓ 查不到（表存在，未取到）** | `npu_arch_2201.html`（2026，官方文档） |
| 18 | `msprof op` 报的是纯 device 计算时间 | 官方：device 侧 task 时间，**含头开销**（20–21 µs）、不含 host tiling/launch | **⚠️ 部分对（含头开销这一点我们漏了）** | `..._10_0009.html`（2026，官方文档 en） |
| 19 | 想拿"单条指令 cycle"用 `msprof op` | **拿不到**；指令级只在 `msopprof simulator` 的 `trace.json` / MindStudio Insight 指令流水图里；上板只有 block 级 `aiv_total_cycles` | **❌ 否掉（工具选错）** | `..._10_0008.html`、`msopprof_quick_start.md`（2026，官方） |
| 20 | 在仿真里测 `SyncAll` 代价 | **仿真器里 `SYNCALL` 是 no-op**（所有重载，含 Soft），不跨线程同步 | **❌ 否掉（方法不可行）** | `pto-isa/SYNCALL_zh.md`（2026，官方仓库） |

### 6.1 若只能改三件事（结论排序）

1. **把 n 条 64 B 行合并成一条 `DataCopy(DataCopyParams)`**（官方明示"效率差距极大"，且 A2 支持）——这是唯一有官方背书的直接改进，直接把 4.5 µs 类开销变成 0.3 µs 类开销。
2. **本机实测主频**（`aiv_total_cycles / aiv_time`）——它同时决定 17.7 ns 是 31.9 还是 26.6 cycle，以及 9.22 还是 7.68 TFLOPS。**在没测之前，所有 cycle 换算都是猜。**
3. **把"17.7 ns/句"从吞吐常数降级为待拆解量**，用 `msopprof simulator` 的指令流水图区分"依赖延迟 / bank 冲突 / 实际多迭代"。

---

## §7 查不到的清单（**绝不编造，逐条登记**）

| # | 想要的数字/文档 | 检索到什么 | 状态 |
|---|---|---|---|
| 1 | `DataCopyPad` 相对 `DataCopy` 的**每条/每块固定开销**（cycle 或 µs） | API 页、内存访问 6 页、头尾开销 6 页、I/O 优化页**全无数字**；只有 16 KB 门槛与"效率差距极大" | **查不到（官方零数字）** |
| 2 | "小 size 时不要用 `DataCopyPad`"的官方明文 | 无这句话。官方只推荐"增大单次搬运量"和"用参数代替 for 循环" | **查不到（不存在此表述）** |
| 3 | `SyncAll` 的公开时延（任何核数，cycle 或 µs） | 官方 3 页 + PTO ISA 手册 + 论文均无；仅 CSDN 营销稿"亚纳秒级"（判为不可信，原文 521 也未抓到） | **查不到，仅有第三方（不可信）推断** |
| 4 | 40 / 20 / 8 核时 `SyncAll` 或头开销的**具体数值** | 官方有图（`zh-cn_image_0000002531510534.png`）但正文无刻度；本次未读图（不写额外文件） | **查不到（图为唯一载体）** |
| 5 | UB bank 索引的**精确映射公式**（给定地址求 bank_id / group_id） | 官方只给 3 个地址例子（`0x10000→bank16`、`0x10020→bank17`、`0x20020→bank33`），正文与图 1 的箭头排布无法还原公式 | **查不到（需图 1）** |
| 6 | 910B **AIV 主频的官方规格** | 官方文档从不把主频写成规格（架构页只给容量/对齐/带宽，不给频率） | **查不到（官方不披露）**，仅有两条官方内部数字反推 + 第三方表 |
| 7 | 单 AIV **每 cycle 能发几条向量指令** / Vector 指令队列深度 | 官方 2201 页 §5"指令队列深度"有表，**本次抓取中段被截断**，未取到 Vector 行（MTE2/MTE3=16 已由前文核实） | **查不到（表存在未取到）** |
| 8 | 910B **fp32 向量峰值**的官方数字 | 官方只出现"11.06 TOPS"（未指明芯片）；无 9.22 或任何 910B 专属 fp32 向量值 | **查不到（9.22 = 我们的推导）** |
| 9 | 指令级吞吐的**第三方微基准**（ns 或 cycle/指令） | 最接近的是 CSDN 2025-12-17 的"单周期 256 Bytes"（科普断言，非微基准）；arXiv 论文只给带宽百分比 | **查不到** |
| 10 | 官方 `data_copy` 样例（DataCopy vs DataCopyPad 性能对比）的**实测数字** | 只从搜索结果拿到 README 摘要（"对比 DataCopy/DataCopyPad 在不同搬运模式下的性能表现"，输入 `[12288,12288]` 对齐 / `[12288,12287]` 非对齐）；`gitcode.com/**/blob/**` 为 JS 渲染，正文抓不到；`raw.gitcode.com` 404 | **查不到（页面渲染限制）** |
| 11 | `DataCopyPad` 的 **Loop 模式 / NdDma** 在 **A2** 上是否支持 | 官方最佳实践页（`..._10_00018.html`）明确限定"适用于 **Atlas 350 加速卡**"；A2 支持矩阵未在该页声明 | **查不到（需另查 `SetLoopModePara`/`NdDmaDci` 产品支持表）** |
| 12 | 谁在 910B 上测过"40 核全核屏障 ≈ ? µs" | 中文/英文多轮检索（bing/exa/so360/multi）均只命中官方 API 页与营销稿 | **查不到** |

**检索过程的技术性障碍（供后续复现）**：`gitcode.com/<repo>/blob/...` → 仅返回导航壳（JS 渲染）；`zhuanlan.zhihu.com` → 403（浏览器挑战页）；`blog.csdn.net` 部分文 → 521；`www.hiascend.com/document/detail/...` → JS 渲染空壳，**必须换用 `www.hiascend.com/doc_center/source/...` 镜像路径**（本文所有 hiascend 引文皆由该镜像获得）；`hiascend.com` 的 `figure/*.png` 内的数值本次未读取（不写额外文件）。

---

## 附录 A · 全部引用源（按类型分组，含年份）

### A.1 官方文档（华为，2026 构建）

| 主题 | URL | 用于 |
|---|---|---|
| NPU 架构 2201（AIC:AIV=1:2、UB 192KB、对齐、L1→L0 带宽、CrossCoreWaitFlag 阻塞全流水） | <https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html> | Q3/Q4/Q2 |
| 避免 bank 冲突（2201）★48 bank / 16 group / 8 拍 | <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html> | Q3 |
| 高维切分 API（8 DataBlock=256 B、repeatTime≤255、mask、dataBlockStride）★ | <https://asc.gitcode.com/guide/programming_guide/library_api/basic_api/interface_classification/high_dim_split_api.html> | Q3/Q4 |
| 尽量一次搬运较大数据块（16 KB 门槛）★ | <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/transfer_larger_data_blocks.html> | Q1 |
| 高效的使用搬运 API（禁 for 循环，"效率差距极大"）★ | <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/efficient_transfer_api.html> | Q1 |
| 非连续搬运减少搬运次数（Loop/NdDma，**限 Atlas 350**） | <https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_00018.html> | Q1 |
| 非对齐场景减少无效数据（Normal vs Compact，**限 950**） | <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/reduce_invalid_data_transfer.html> | Q1 |
| `DataCopyPad`（GM→UB）★A2 无 Compact、逐块补 32 B | <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopyPad_GMToUB.html> | Q1 |
| `DataCopy` 高维切分（DataCopyParams 单位/范围，A2 支持）★ | <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_move/DataCopy_GMAndUB_highdim_split.html> | Q1 |
| `CrossCoreSetFlag`（模式 0/1/2、pipe、flagId）★ | <https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/CrossCoreSetFlag_ISASI.html> | Q2 |
| `SyncAll`（API，A2 软/硬均支持，无时延）★ | <https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0204.html> | Q2 |
| 头尾开销优化（目录 5 条） | <https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_00011.html> | Q1/Q5 |
| 设置合适核数/Kernel 类型（头开销随核数增） | <https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_00012.html> | Q2 |
| Analyzing Profile Data ★20–21 µs 全核头开销 / 11.06 TOPS / 1.8 TB/s / 空 kernel TaskDuration | <https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_0009.html> | Q1/Q2/Q4/Q5 |
| 获取性能数据（`msprof op`、`msprof op simulator`、trace.json）★ | <https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/850/opdevg/Ascendcopdevg/atlas_ascendc_best_practices_10_0008.html> | Q5 |
| 性能调优（msopprof vs msopprof simulator 能力表） | <https://asc.gitcode.com/guide/programming_guide/debug_and_tuning/performance_tuning.html> | Q5 |

### A.2 官方仓库 / 官方样例（2026）

| 主题 | URL | 用于 |
|---|---|---|
| `Ascend/msopprof` 快速入门 ★★ `MemoryUB.csv` 的 `aiv_total_cycles/aiv_time = 1800.0 MHz`、上板 vs 仿真官方区别、`-g` 编译 | <https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/quick_start/msopprof_quick_start.md> | Q4/Q5 |
| `hw-native-sys/pto-isa` · SYNCALL 规格 ★Hard/Soft 语义、**CPU_SIM 中为 no-op**、A2 Hard AIC-only 会 hang | <https://raw.githubusercontent.com/hw-native-sys/pto-isa/main/docs/isa/SYNCALL_zh.md> | Q2/Q5 |
| 官方样例 `data_copy`（DataCopy vs DataCopyPad 性能对比，README 正文未抓到） | <https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/data_copy/README.md> | Q1 |
| 官方样例 `bank_conflict_ub` | <https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_ub> | Q3 |

### A.3 第三方（博客 / 社区 / 论文）—— **均未复现**

| 主题 | URL | 年 | 可信度评注 |
|---|---|---|---|
| 昇腾 910B/910C/950 硬件规格速查表（910B2=24C/48V/1.8GHz；**910B4=20核@1.5GHz**；1AIC:2AIV；算力公式） | <https://hwcomputing.csdn.net/6aa8af828f401d3626604ea1.html> | 2026-09-15 | 中高（有推导公式、与官方 2201 页多处吻合），但**非官方** |
| 向量指令 Mask 与 Repeat 机制（"单周期 256 Bytes"） | <https://cann.csdn.net/69ef0b6c54b52172bc70472f.html> | 2025-12-17 | 中（数值与官方"每迭代 256 B"吻合，但把"迭代"说成"周期"） |
| CANN NEXT 算子开发（"跨核同步从微秒级降到亚纳秒级"） | <https://blog.csdn.net/m0_71340392/article/details/160451248> | 2026-04-23 | **低（营销措辞；原文 521 未抓到）** |
| 使用 `msprof` 分析 Ascend C kernel 执行耗时 | <https://zhuanlan.zhihu.com/p/1977469153737712194> | 2025-11-27 | **未能阅读（403）**，仅登记 |
| Parallel Scan on Ascend AI Accelerators（IPDPS'25 ext.） | <https://arxiv.org/abs/2505.15112> | 2025-05 / v2 2026-01 | 高（同行评议）；但**不含**主频/单指令/SyncAll 数据 |
| 该论文解读（910B4 = 20 Cube / 40 Vector；MCScan 用 SyncAll） | <https://www.themoonlight.io/en/review/parallel-scan-on-ascend-ai-accelerators> | 2026 | 中（二手解读） |
| 华为昇腾 910B GPU 综述（npu-smi/davinci 设备面） | <https://www.cnblogs.com/fengjian2016/p/18767859> | 2025-03-12 | 中；**无主频/算力表** |
| 本项目前文（内部，非外部源） | `D:\cann2026\ref\research\W571_SYNC_COST.md`、`W571x_MTE2_OVERHEAD.md` | 2026 | 内部既有结论，本文对其逐条复核 |

---

## 附录 B · 一句话取舍

- **Q1**：官方没有"`DataCopyPad` 税"这个数；**有**的是"别 for 循环、把 n 条合成一条 `DataCopy(DataCopyParams)`"和"单次 ≥16 KB"。**A2 上没有 Compact 模式。**
- **Q2**：`SyncAll` 的公开时延**不存在**；能用的是官方定性排序 + "空 kernel TaskDuration = 20–21 µs 全核头开销"这个方法锚点。仿真里 `SYNCALL` 是 no-op。
- **Q3**：UB = **48 bank × (128 行 × 32 B)** = 16 bank group × 3 bank；**512 B/拍**；一个 float 迭代 = **64 lane**；`blk_stride=16` 是官方点名的 8 拍最差情形。
- **Q4**：**1.8 GHz 有两条官方数字反推（1800.0 MHz）**，但 40 AIV 档可能是 1.5 GHz ⇒ **先测主频**；9.22 TFLOPS 是我们的推导，不是白皮书。
- **Q5**：指令级 cycle **只在仿真**（`trace.json`/指令流水图）；上板给 block 级 `aiv_total_cycles` + 含头开销的 `TaskDuration`。

---

*本报告只写了一个文件：`D:\cann2026\ref\research\LIT_ASCEND_PERF.md`。未修改任何 kernel 源码，未提交任何任务，未下载/写入任何其他文件。*
