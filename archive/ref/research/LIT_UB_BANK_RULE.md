# LIT_UB_BANK_RULE — 昇腾 UB bank / bank group 官方规则检索与判据裁决

> 检索对象：`asc.gitcode.com`（Ascend C 官方文档站，由 `gitcode.com/cann/asc-devkit` master 自动构建）、`raw.gitcode.com`（同名仓 raw 源）、`gitcode.com/Ascend/msopprof`（官方 msOpProf 仓）、`github.com/Ascend/msopprof`（同一仓的 GitHub 镜像，用于取 commit/tag 溯源）。
> 检索时间：2026-11-04（UTC+8）。文档构建基线：`asc-devkit` master 提交 `d231812bdb4e`，**构建于 2026/11/03 21:21:05**（页面页脚原文）。
> 本文件只做"官方原文 + 复算裁决"，**不修改任何代码**；所有公式/数字均在 §9 可追到 URL。
> 图文证据与原文副本已落盘（`D:\cann2026\ref\research\_ubbank\`）：`bank_layout.png`（官方图1）、`addr_alloc.png`（官方图2）、`nd2nz_README.md`、`ub_README.md`、`pmu_formulator.h`、`msopprof_user_guide.md`、`msopprof_simulator_user_guide.md`。`ub_conflict_calculator.cpp` 与 `msopprof_performance_data.md` 为**在线全文读取**（未落盘）。

---

## §0 七行摘要

1. **「`(addr>>5)&0xF` 还是 `addr/4096`，官方说的是 `(addr>>5)&0xF`」** —— 对 2201（A2/A3）而言，组号由 `UB_ADDR[8:5]` 决定，"32 B 一块顺序循环、第 17 块回到 group0"，即 **周期 512 B**；`addr/4096` 在 2201 与 3510 两代**都被官方自己的表格反例推翻**。
2. **48 与 16 不冲突**：2201 是 `48 bank = 16 bank group × 3 bank`，官方给出**全局 bank 编号公式 `bank_number = bank_group_id + bank_id × 16`**，`bank_group_id = BG[3:0]`（bit 8:5，16 个），`bank_id = BANK[1:0]`（bit 17:16，实际用 0/1/2 三个值）。
3. **两个拍数例子的单位是"拍/Repeat"，不是"拍/元素"**："Vector 计算单元每拍（一个指令周期）能够从每个 bank group 中读取或写入一行数据"；`blk_stride` 以 **DataBlock = 32 B** 为单位；一个 Repeat 固定覆盖 **8 个 DataBlock = 256 B**。
4. **`(addr>>5)&0xF` 这条推导成立，但只能叫"bank group 号"，不能叫"bank 号"**：两者差一个 `bank_id` 维度，而拍数冲突只由 **group** 决定，所以我们的拍数判据不受影响。
5. **我们的判据 `拍数 = max(1, gcd(blkStride,16)/2)` 在 2201 上成立**，且被 **4 个官方数据点全部复现**（`16→8`、`8→4`、`144→8`、`145→1`）；但它**是 2201 专属**，3510 上正确式子是 `max(1, gcd(blkStride,8))`（官方 `144→8`、`145→1` 复现）。
6. **`ub_conflict_calculator.cpp` 是华为官方文件**（MindStudio 工程、Mulan PSL v2、`Copyright (c) 2025 Huawei`，仓 `Ascend/msopprof`，initial commit 2025-12-30，该文件最近改动 2026-03-16，仓标签 `tag_MindStudio_26.3.0.B020_001` 等），其常量 `bankGroupStartBit=5/bitLen=4` 与 `bankIdStartBit=16/bitLen=2` **逐位等于官方 `UB_ADDR` 位域定义**。
7. **两条负面证据的定性**：「同地址访问」是 **GM/L2 + MTE2/MTE3/Scalar** 层的 512 B 窗口串行，**不是** UB bank 冲突；`ResourceConflictRatio.csv` 报的是 **PMU 计数器换算的 cycle 占比（百分比）**，**不是**拍数，也**不给** bank 数。

---

## §1 官方怎么定义 UB 的 bank / bank group

### 1.1 2201（Atlas A2 / A3）——结构定义（官方原文）

出处 S1：《Ascend C 算子开发指南 › 算子实践参考 › SIMD算子性能优化 › 内存访问 › 避免UB的bank冲突 › 避免bank冲突（NPU架构版本2201）》
HTML <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html>
Markdown <https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.md>（2026，官方文档，逐字）

> 【优先级】高 … 该性能优化建议适用于如下产品型号：**Atlas A3系列产品 / Atlas A2系列产品**
>
> 【描述】… **UB总大小为192K，划分为48个bank。每个bank由128行组成，每行长度为32B。这48个bank进一步组织为16个bank group，每个bank group包含3个bank，例如bank15、bank31和bank47组成一个bank group。**
>
> **图1** bank结构示意图（**图中箭头方向表示内存排布的顺序**）
>
> 每个bank可以独立地进行数据的读写操作，允许多个数据请求同时进行。然而，当多个读写操作试图同时访问同一个bank或bank group时，由于硬件资源的限制，这些操作必须排队等待，会导致bank冲突，引起性能下降。
>
> 具体来说，**Vector计算单元每拍（一个指令周期）能够从每个bank group中读取或写入一行数据**。如果同一个API中的多个操作试图同时访问同一个bank或bank group，Vector计算单元无法在同一个周期内处理所有请求，导致这些请求排队等待。

同页"概述"版（S2）把 2201 的结构补全到"每个 bank 4 KB"：

> - 针对NPU架构版本2201：**UB总大小为192KB，包含16个bank group，每个bank group包含3个bank。每个bank大小为4KB，由128行组成，每行长度为32B。**
> - 针对NPU架构版本3510：**UB总大小为256KB，包含8个bank group，每个bank group包含2个bank。每个bank大小为16KB，由512行组成，每行长度为32B。**

> ⚠️ 注意 S1 与 S2 的措辞差别：S1 先说"48 个 bank"再分成 16 group；S2 先说"16 个 bank group"再×3。两者等价（16×3=48）。

### 1.2 ★ 官方**逐位地址编码**（这一条是整份裁决的基石）

出处 S3：《`examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_ub`》样例 README（官方样例仓，2026）
<https://raw.gitcode.com/cann/asc-devkit/raw/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_ub/README.md>
（同页 HTML：<https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_ub>）

> **UB（Unified Buffer）内存结构**
> - 在A2/A3架构上，**UB空间大小为192KB**；
> - 共有**48个bank**，组成**16个bank group**，每个bank group包含**3个bank**（`bank_id` = 0, 1, 2）；
> - 每个bank由**128行**组成（`BANK_DEPTH = 128`），每行长度为**32B**（`BANK_WIDTH = 32B`），即每个bank大小为4KB；
> - **bank全局编码规则：`bank_number = bank_group_id + bank_id * 16`**；
> - bank_number相同代表是同一个bank；bank_group_id相同代表是同一个bank group。
>
> **UB地址编码规则**
> UB的18位地址编码遵循如下规则：
> ```
> UB_ADDR[17:0] = { BANK[1:0], BANK_DEPTH[6:0], BG[3:0], BANK_WIDTH[4:0] }
> ```
>
> | 位域 | BANK[1:0] | BANK_DEPTH[6:0] | BG[3:0] | BANK_WIDTH[4:0] |
> | --- | --- | --- | --- | --- |
> | 位数 | 2 bits | 7 bits | 4 bits | 5 bits |
> | 含义 | bank_id | row_id（bank内行号） | bank_group_id（bank group编号） | offset（行内偏移） |
>
> **解码示例**：地址`0x10020` 将地址转为18位二进制，按位域划分：`01 0000000 0001 00000`
>
> | 位域 | 二进制值 | 十进制 | 含义 |
> | --- | --- | --- | --- |
> | BANK[1:0] | `01` | 1 | bank_id = 1 |
> | BANK_DEPTH[6:0] | `0000000` | 0 | row_id = 0 |
> | BG[3:0] | `0001` | 1 | bank_group_id = 1 |
> | BANK_WIDTH[4:0] | `00000` | 0 | offset = 0 |
>
> 结合上述的UB内存结构图和bank编码规则，该地址位于bank group 1内bank_id为1的bank，即**全局bank 17（`1 + 1 × 16 = 17`）**，行号为0。

**这就是官方给出的 `f(addr)`。写成闭式：**

```
2201 (Atlas A2 / A3)：
  bank_group_id(addr) = (addr >> 5) & 0xF          # BG[3:0]，16 个组，周期 16×32 B = 512 B
  bank_id(addr)       = (addr >> 16) & 0x3         # BANK[1:0]，取 0/1/2（192 KB = 0x30000 ⇒ 到 2 为止）
  row_id(addr)        = (addr >> 9) & 0x7F         # BANK_DEPTH[6:0]，128 行
  offset(addr)        = addr & 0x1F                # 行内 32 B
  bank_number(addr)   = bank_group_id(addr) + 16 * bank_id(addr)
```

### 1.3 官方图（图1 / 图2）与上述闭式**逐条对齐**（我方复算，2026-11-04）

官方图已下载并肉眼核对：`_ubbank/bank_layout.png`（S1 图1）、`_ubbank/addr_alloc.png`（S1 图2）。

- `_ubbank/bank_layout.png`：横排是 **bank group0 … bank group15**；纵向三层 bank：**bank0–15 → bank16–31 → bank32–47**；每格标 `32B` 宽、`128` 行、`4KB`。虚线箭头（"内存排布顺序"）沿层级右移。⇒ 组 = bank mod 16（`bank15/31/47` 同组，与正文一致）；32 B 行宽 ⇒ 相邻 32 B 落在相邻 group。
- `_ubbank/addr_alloc.png`：**group0 列是 bank0 / bank16 / bank32；group1 列是 bank1 / bank17 / bank33**，图上把 `0x10000` 标在 **bank16**、`0x10020` 标在 **bank17**、`0x20020` 标在 **bank33**。

用 §1.2 的闭式复算这三个地址：

| addr | `(addr>>16)&3` = bank_id | `(addr>>5)&0xF` = group | bank_number = group + 16×id | 官方图上标注 |
|---|---|---|---|---|
| `0x10000` | 1 | 0 | **16** | bank16 ✅ |
| `0x10020` | 1 | 1 | **17** | bank17 ✅ |
| `0x20020` | 2 | 1 | **33** | bank33 ✅ |

**三个官方标注值全部对上**（这也是唯一能同时满足这三点的解读方式，见 §7.2 对"`addr/4096`"的否证）。

### 1.4 3510（Ascend 950PR & 950DT）——**另一套完全不同的定义**

出处 S4：同上目录《避免bank冲突（NPU架构版本3510）》
<https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_3510.md>（2026）

> 【优先级】中 … 适用于：**Ascend 950PR&950DT系列产品**
>
> **Unified Buffer（UB）缓存总大小为256KB，包含8个bank group，每个bank group包含2个bank。每个bank大小为16KB，由512行组成，每行长度为32B，采用低位地址交织。**
>
> UB的地址编码格式：
> ```
> UB_ADDR[17:0] = {BANK_DEPTH[8:0], BANK[0], BG[2:0], BANK_WIDTH[4:0]}
> ```
>
> 3510架构使用**低位编址** …
> 同一个bank group单拍支持两次读操作，或者一次读操作和一次写操作；**不支持同一个bank group单拍完成两次写操作**。

⇒ 3510 的**组号只有 3 bit**（`BG[2:0]`，**8 个组，周期 8×32 B = 256 B**）；bank 索引不在 `BANK[0]` 这一个比特里，而是低位交织出来的 4 bit：**`bank = (addr>>5) & 0xF`（0…15，16 个）**，`BANK[0]` 只是这个索引的**最高位**（bit 8，用来区分 `bank i` 与 `bank i+8`），且 **`bank_group = bank % 8`**（S5 逐字）。这与 2201 的"组号 bit 8:5 / bank_id bit 17:16"**完全不是同一套规则**。

### 1.5 官方自己点明"两代不一样"的那句话（S2 原文）

> 假设读指令操作的地址为**0x0000（bank0）**，写指令操作的地址为 **0x10000**，在**NPU架构版本2201**中，地址**0x10000（bank16）不会发生读写冲突**，而在**NPU架构版本3510**中，这个地址 **0x10000（bank0）会引发读写冲突**。

⇒ 同一句话里 `0x10000` 既是 2201 的 bank16、又是 3510 的 bank0。**这正是"互相矛盾的官方说法"的真正来源：不是文档自相矛盾，而是两条不同代际的规则被混读。**

### 1.6 2201 自己的表 1 / 表 3 再复核（证明 `addr/4096` 不成立）

S1 原文（表1、表3）：

> **表1** 读写冲突示例
> | 序号 | src地址 | dst地址 | bank | bank group | 结论 |
> | 示例1 | 0x10020 | 0x10000 | bank_id0 != bank_id1 | bank_group_id0 != bank_group_id1 | src地址和dst地址分别属于bank16和bank17，故无冲突。|
> | 示例2 | 0x10020 | 0x10E20 | bank_id0 == bank_id1 | bank_group_id0 != bank_group_id1 | src地址和dst地址的地址都在bank17，故存在冲突。|
>
> **表3** 双src场景读读冲突示例
> | 示例1 | 0x10020 | 0x20020 | bank_id0 != bank_id1 | bank_group_id0 == bank_group_id1 | 存在冲突。|
> | 示例2 | 0x10020 | 0x10000 | bank_id0 != bank_id1 | bank_group_id0 != bank_group_id1 | 无冲突。|

复算（闭式见 §1.2）：

| 地址 | bank_id | group | bank_number | 备注 |
|---|---|---|---|---|
| `0x10000` | 1 | 0 | 16 | |
| `0x10020` | 1 | 1 | 17 | 与 `0x10000` **相差 32 B**，但**不同 bank、不同 group** |
| `0x10E20` | 1 | 1 | 17 | 与 `0x10020` **同 bank、同 group**（差 3584 B） |
| `0x20020` | 2 | 1 | 33 | 与 `0x10020` **不同 bank、同 group** |

⇒ **`0x10000` 与 `0x10020` 落在同一个 4 KB 区间内却分属 bank16 / bank17**。任何形如 `bank = addr/4096` 的映射都会把它们判成同一 bank，**与官方表 1 示例 1 直接冲突**。**这是 `addr/4096` 不成立的最硬反例，且是官方同页自证。**

---

## §2 官方那两个拍数例子的**完整原文**

### 2.1 写写冲突（S1 表2，逐字）

> **表2** 写写冲突示例
>
> | 序号 | dst地址 | blk_stride | block0_addr | block1_addr | block2_addr | ... | 结论 |
> | --- | --- | --- | --- | --- | --- | --- | --- |
> | 示例1 | 0x1FE00 | 16 | 0x1FE00 | 0x20000 | 0x20200 | ... | **8个DataBlock均在一个bank group下，故全部冲突，8拍完成一个Repeat的写入。** |
> | 示例2 | 0x1FE00 | 8 | 0x1FE00 | 0x1FF00 | 0x20000 | ... | **block0和block2在一个bank group，存在冲突，4拍完成一个Repeat的写入。** |
>
> 上文定义："Vector指令目的操作数dst对应的**8个DataBlock（block0-block7）**同时写到一个bank group时造成写写冲突"

### 2.2 读读冲突（S1 表4，逐字）

> **表4** 单src场景读读冲突示例
>
> | 序号 | src地址 | blk_stride | block0_addr | block1_addr | block2_addr | ... | 结论 |
> | --- | --- | --- | --- | --- | --- | --- | --- |
> | 示例1 | 0x1FE00 | 16 | 0x1FE00 | 0x20000 | 0x20200 | ... | **8个DataBlock均在一个bank group下，故全部冲突，8拍完成一个Repeat的读操作。** |
> | 示例2 | 0x1FE00 | 8 | 0x1FE00 | 0x1FF00 | 0x20000 | ... | **block0和block2在同一个bank group下，存在冲突，4拍完成一个Repeat。** |

### 2.3 单位核查：**"拍/Repeat"**，且 `blk_stride` 的单位是 **DataBlock = 32 B**

三条官方依据：

1. **"拍"= 一个指令周期**（S1）："Vector计算单元**每拍（一个指令周期）**能够从每个 bank group 中读取或写入**一行**数据"。结论句写的是"8 拍完成**一个 Repeat** 的写入"⇒ 分子是拍，分母是 **Repeat**。
2. **stride 单位 = 32 B**：S1 表2 中 `blk_stride=16` 时 `block1_addr = 0x20000 = 0x1FE00 + 0x200`，`0x200 = 512 B = 16 × 32 B`；`blk_stride=8` 时 `+0x100 = 256 B = 8 × 32 B` ⇒ **stride 以 32 B 计**。
3. **一次 Repeat 覆盖 8 个 DataBlock，且官方明说 stride 以 DataBlock 计**（S5 术语段逐字）："**DataBlock 是一条 NPU 矢量计算指令处理的数据单元，大小为 32 字节（half 类型下即 16 个 half）；一条矢量指令一次 Repeat 可同时处理多个 DataBlock。后文所有 stride 类参数（`dstNzNStride` / `dstNzC0Stride`）取值都以 DataBlock 为单位；行文中的"32B 块"指的就是 DataBlock。**"
   再叠加 S3 逐字："**每 8 个绿色数据块（32B）代表 src0 每次 repeat 读取的数据（256B）**"（src1/dst 同）。
   ⇒ 无论 fp16（128 elem）还是 fp32（64 elem），一次 Repeat 都是 256 B = **8 行**；`blk_stride` 的数就是**跳过几个 32 B 块**。

**复算表（我方，2026-11-04）** —— 用 §1.2 闭式逐拍枚举：

| blk_stride | 8 个 block 的 group 序列（`(addr>>5)&0xF`） | 不同 group 数 | 每拍每组 1 行 ⇒ 拍数 | 官方 |
|---|---|---|---|---|
| 16 | 0,0,0,0,0,0,0,0 | 1 | 8 | **8 拍** ✅ |
| 8 | 0,8,0,8,0,8,0,8 | 2 | 4 | **4 拍** ✅ |

（`0x1FE00>>5 = 4080`，`4080 & 0xF = 0`；`+16` 个 DataBlock = `+512 B` ⇒ group 不变。）

### 2.4 官方**有没有**完整的"stride → 拍数"对照表？

**没有单张完整表。** 官方散见于三处的数据点共 **6 个**（这是我能查到的全部，不含我们复算的）：

| # | 来源 | blkStride（DataBlock） | 官方给的拍数 | 场景 |
|---|---|---|---|---|
| 1 | S1 表2 示例1（写） | 16 | 8 拍 | 2201，一个 Repeat 的写 |
| 2 | S1 表2 示例2（写） | 8 | 4 拍 | 2201 |
| 3 | S1 表4 示例1（读） | 16 | 8 拍 | 2201 |
| 4 | S1 表4 示例2（读） | 8 | 4 拍 | 2201 |
| 5 | S5 nd2nz `case 1`（`dstNzC0Stride=144`） | 144 | **8 拍**（"从 1 拍拉长为 8 拍"、"`T_S1 = 8 × T_base`"） | 2201 |
| 6 | S5 nd2nz `case 2`（`dstNzC0Stride=145`） | 145 | **1 拍**（"`T_S2 = 1 × T_base`"） | 2201 |
| 7 | S5 nd2nz 的 **950PR/950DT（dav-3510）段** | 144 / 145 | 8 拍 / 1 拍 | **3510** |

### 2.5 官方对"为什么 144 是 8 拍、145 是 1 拍"的**原话**（S5，这是除 S1 表格外最硬的一段）

<https://raw.gitcode.com/cann/asc-devkit/raw/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_nd2nz/README.md>

**（1）2201 段（S5 逐字，已用本地副本逐字符核对，见 §9 检索说明）**

> UB 的 **16 个 bank group 各自可以并行接收写入**；**地址按 32B 一块为单位顺序循环分配：第 1 个 32B 块属于 bank group 0、第 2 个属于 bank group 1、……、第 17 个又回到 bank group 0 重新一轮**。**一拍内多个写如果都要去同一个 bank group，就只能排队**。
>
> 单条 copy 一拍要把 8 个 32B 块写到 UB，相邻两个落点之间隔 `dstNzC0Stride = 144` 个 32B 块。**144 刚好是 16 的整数倍**——每跳 144 步都会回到同一个 bank group。结果是 8 个写全部挤到 bank group 0，硬件只能依次处理，**单条 copy 从 1 拍拉长为 8 拍**，`aiv_vec_time` 显著膨胀。
>
> 把 `dstNzC0Stride` 从 144 改成 145 …… 每 145 步，相当于在 16 个 bank group 里**走完 9 整轮后又额外多迈 1 步**，落点依次进入 bank group 0、1、2、……、7，**8 个写分散到 8 个不同 bank group**，硬件可以并发处理，**单条 copy 1 拍完成**。

同页逐行给出的落点表（官方，`case 1`）：
`DataBlock 0 → 第 0 个 32B 块 → bank group 0`，`DataBlock 1 → 第 144 个 → bank group 0`，…，`DataBlock 7 → 第 1008 个 → bank group 0`（8 行全部 `◄ 同一 bank group`）；
`case 2`：`第 0/145/290/435/580/725/870/1015 个 → bank group 0/1/2/3/4/5/6/7`。

**官方自己给的理论模型（含 `T_base` 的完整式子）**：

> Atlas A2/A3 系列产品上，**单条 vcopy 每拍处理 128 个 half，主频按 1.85GHz、核数按 48 计算**。无冲突基础耗时为：
> `T_base = M × N / (128 × 1.85×10⁹ × 48) = 8192×8192 / 1.13664×10¹³ ≈ 5.904 μs`
> Case 1 … 单条向量写从 1 拍拉长到 8 拍，因此 `T_S1 = 8 × T_base ≈ 47.233 μs`；
> Case 2 … 8 个写均匀分散到不同 bank group，因此 `T_S2 = 1 × T_base ≈ 5.904 μs`。

**实测（Atlas A2/A3，48 核）**：`aiv_vec_time` **47.790 μs → 7.133 μs（提升 6.70×）**。

**（2）3510 段（S5 逐字）**

> Ascend 950PR&950DT 系列产品上，**Unified Buffer 总大小 256KB，划分为 16 个 bank（每个 bank 512 行 × 32B = 16KB）**；这 16 个 bank 进一步组织为 **8 个 bank group**，每个 bank group 包含 **2 个 bank**（**bank `i` 与 bank `i+8` 同属 bank group `i`，即 `bank group = bank % 8`**）。**Vector 计算单元每拍能从每个 bank group 中读取或写入一行数据。**
>
> **地址采用低位交织**：UB 内连续地址以 **32B 为单位在 bank0~bank15 间循环** —— 第 1 个 32B 块落到 bank0、第 2 个落到 bank1、……、第 16 个落到 bank15，**第 17 个回到 bank0 的下一行**。
>
> 按低位交织规则，**地址每跳 1 个 32B 块就换一个物理 bank（16 步走完一轮），每跳 8 步走完一轮 bank group**。一拍内多个写如果都要去同一个 bank group，就只能排队。
>
> `dstNzC0Stride = 144`：**144 = 16 × 9**，每跳 144 步不仅回到同一个 bank group，**更回到完全相同的物理 bank（bank 0）**…单条 `Reg::StoreAlign` 从 1 拍拉长为 **8 拍**。
> `dstNzC0Stride = 145`：**145 = 16 × 9 + 1**，每跳一次物理 bank 索引 +1，8 个落点依次落到 8 个相邻物理 bank；又因 `bank group = bank % 8`，这 8 个 bank 同时分属 8 个不同 bank group，**单条 StoreAlign 1 拍完成**。

**实测（950PR/950DT，64 核）**：`aiv_vec_time` **45.25 μs → 9.14 μs（提升 4.95×）**；官方并注明："Regbase 下 `LoadAlign/StoreAlign` 走 `VEC_LOAD/VEC_STORE` 子流水，**常规 MTE 类 bank-conflict 计数器看不到**"（该句在样例的编译/性能说明段）。

⇒ 官方**逐字**支持了三件事：(a) 2201 的组号**每 32 B 前进一格、每 16 格（512 B）回到原点**；(b) 一个 Repeat 的 8 个 DataBlock 若全同组 = **8 拍**，分散到 8 组 = **1 拍**；(c) 这两代规则不同（3510 是"每 8 步一轮 group、每 16 步一轮 bank"，且 144 会连**物理 bank** 都回到 bank 0）。

---

## §3 `ub_conflict_calculator.cpp` 到底是什么

### 3.1 身份：**华为官方**，不是第三方

| 判据 | 证据 |
|---|---|
| 文件头版权 | 逐字："`This file is part of the MindStudio project. Copyright (c) 2025 Huawei Technologies Co.,Ltd.` … `MindStudio is licensed under Mulan PSL v2.`" |
| 所属仓 | `Ascend/msopprof`（gitcode <https://gitcode.com/Ascend/msopprof>；GitHub 镜像 <https://github.com/Ascend/msopprof>） |
| 仓元数据（`gh api`，2026-11-04） | `license=MulanPSL-2.0`，`created_at=2026-06-18`，`pushed_at=2026-11-02`，`default_branch=master`，标签如 `tag_MindStudio_26.3.0.B020_001`、`tag_MindStudio_26.2.0.B080_001` … |
| 该文件 commit（`gh api …/commits?path=…`） | `bac21ac200 | 2025-12-30 | Initial commit`；`b79320acd9 | 2026-03-16 | [refactor]删除重复定义的结构体，从msopcom仓引入` |
| 被官方文档点名 | S1 原文："通过 **msOpProf 工具**可以进行资源冲突占比的相关性能数据采集。工具的具体使用方法和资源冲突占比文件性能数据文件说明请参考[《msOpProf用户指南》](https://gitcode.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_user_guide.md)" |

⇒ **官方**（华为 MindStudio 工程的一部分），随 CANN/MindStudio 版本发布，**不是第三方工具**。

### 3.2 常量与官方位域定义**逐位一致**（这是"常量有官方支撑"的证明）

源码路径：`csrc/op_profiling/parse/data_calculator/instr_detail_calculator/ub_conflict_calculator.cpp`
<https://raw.gitcode.com/Ascend/msopprof/raw/master/csrc/op_profiling/parse/data_calculator/instr_detail_calculator/ub_conflict_calculator.cpp>（2026，源码逐字）

| 源码常量/逻辑（逐字） | 官方位域（S3，逐字） | 是否一致 |
|---|---|---|
| `constexpr uint64_t VEC_BLOCK_SIZE = 32;` / `VEC_BLOCK_NUM = 8;` | "DataBlock … 大小为 **32 字节**"；"**8个DataBlock**（block0-block7）" | ✅ |
| `bankGroupStartBit = 5; bankGroupBitLen = 4;` ⇒ `(addr>>5)&0xF` | `BG[3:0]` = bit **8:5**，**4 bits** | ✅ |
| `bankIdStartBit = 16; bankIdBitLen = 2;` ⇒ `(addr>>16)&0x3` | `BANK[1:0]` = bit **17:16**，**2 bits** | ✅ |
| `blockAddr = i * blockStride * blockSize + addr`（`blockSize=32`） | `blk_stride` 以 DataBlock（32 B）计（§2.3） | ✅ |
| 冲突值 = `FindSameTimesMax(...)` = **同组最大重复数 − 1，上限 7** | "8 个 DataBlock 全同组 ⇒ 8 拍"；`8-1=7` | ✅ |

⇒ 我们的 `(addr>>5)&0xF` **不是自创公式**：它等于官方 `BG[3:0]` 位段，也等于 msopprof 的 `bankGroupStartBit/BitLen`。**两者独立吻合，互为佐证。**

### 3.3 "48 bank 与 16 group 怎么共存"——官方公式直接回答

官方（S3）：**`bank_number = bank_group_id + bank_id * 16`**，且 `bank_id = 0,1,2`。

```
16 个 group  ×  3 个 bank/group  =  48 个 bank
bank 号序列： group0..15 → bank0..15（bank_id=0）
              group0..15 → bank16..31（bank_id=1）
              group0..15 → bank32..47（bank_id=2）
```
- **16 是"能并行服务的端口数"**（每拍每 group 一行），**48 是"物理 bank 总数/存储体数"**。
- 冲突**只看 group**（读读/写写），只有**读写冲突**才看 bank（S1 三种场景定义、S3 三种冲突定义）。
- `bank_id` 占 2 bit 但只有 3 个有效值：因为 `192 KB = 0x30000`，`(addr>>16)` 最大到 2；`bank_id=3` 落在 192 KB–256 KB 区间，不在 UB 内（我方算术推导，与 S3 的"bank_id = 0,1,2"一致）。

---

## §4 `ResourceConflictRatio.csv` 到底报什么

### 4.1 官方定义（S6，逐字）

出处 S6：《msopprof模式性能数据 › ResourceConflictRatio（资源冲突占比）》
<https://raw.gitcode.com/Ascend/msopprof/raw/master/docs/zh/user_guide/msopprof_performance_data.md>（2026）

> **UB上的bank group、bank conflict和资源冲突在所有指令中的占比数据ResourceConflictRatio.csv**，建议减少对于同一个bank的读写冲突或bank group的读读冲突。 **bank group是指UB中的一组bank，每个bank group包含多个bank。** bank conflict是指在UB中同时访问相同bank的多个线程之间的竞争。
> 该性能优化建议适用于：**Atlas A3系列产品及Atlas A2系列产品**

字段表（同页，A2/A3 部分，逐字）：

| 字段名 | 字段解释 |
|---|---|
| `aiv_vec_total_cflt_ratio` | 代表所有Vector执行的指令被阻塞的cycle数在所有指令执行cycle数中占比。 |
| `aiv_vec_bankgroup_cflt_ratio` | 代表Vector执行的指令被**bankgroup冲突**阻塞的cycle数在所有指令执行cycle数中占比。**由于Vector指令的block stride的值设置不合理，造成bankgroup冲突。** |
| `aiv_vec_bank_cflt_ratio` | 代表Vector执行的指令被**bank冲突**阻塞的cycle数在所有指令执行cycle数中占比。**由于Vector指令操作数的读写指针地址不合理，造成bank冲突。** |
| `aiv_vec_resc_cflt_ratio` | 代表Vector执行的指令被**资源冲突**阻塞的cycle数在所有指令执行cycle数中占比。由于set/wait flag等指令给资源冲突带来阻塞。 |
| `aiv_vec_mte_cflt_ratio` | 代表Vector执行的指令被**MTE冲突**阻塞的cycle数在所有指令执行cycle数中占比。 |
| `aiv_vec_wait_ratio` | 代表Vector单元被阻塞的cycle数在所有指令执行cycle数中占比。 |
| `aic_cube_wait_ratio` / `aic_mte1_wait_ratio` / `aic_mte2_wait_ratio` / `aic_mte3_wait_ratio` 等 | 各单元被阻塞的 cycle 占比 |

### 4.2 报的是"冲突比例"还是"额外拍数"？——**比例（%），不是拍数**

两条源码级证据：

1. **`pmu_formulator.h`**（<https://github.com/Ascend/msopprof/blob/master/csrc/op_profiling/profiling/device/data_parse/pmu_formulator.h>，本地副本 `_ubbank/pmu_formulator.h`）逐字：
   ```cpp
   {"aic_vec_total_cflt_ratio",        {{100, 101, 102, 103}, {}, FuncType::SUM_RATIO}},
   {"aic_vec_bankgroup_cflt_ratio",    {{100},                  {}, FuncType::RATIO}},
   {"aic_vec_bank_cflt_ratio",         {{101},                  {}, FuncType::RATIO}},
   {"aic_vec_resc_cflt_ratio",         {{102},                  {}, FuncType::RATIO}},
   {"aic_vec_mte_cflt_ratio",          {{103},                  {}, FuncType::RATIO}},
   {"aiv_vec_bankgroup_cflt_ratio",    {{100},                  {}, FuncType::RATIO}},
   ```
   ⇒ 四个冲突指标是 **PMU 计数器 100/101/102/103**，`total = SUM_RATIO(100..103)`（**四项之和**，不是取最大、不是次数），输出类型是 **`RATIO`（占比）**。
2. **官方用词**：字段解释全部是 "**被阻塞的cycle数在所有指令执行cycle数中占比**"，文件说明是 "**在所有指令中的占比**"。

⇒ **它是"被阻塞 cycle 占全部指令 cycle 的百分比"，既不是"这次 Repeat 几拍"，也不是"多了几拍"。**

### 4.3 它是不是"分母里有多少个 bank"？

**不是，也不给。** 官方在这份文档里只有一句模糊表述："**每个 bank group 包含多个 bank**"（S6 逐字），**没有写 48 / 16 / 3 任何一个数字**。bank 数量只在 S1/S2/S3（bank 冲突专题页与样例）里出现。

⚠️ **本文必须点名的一个坑**：我曾核查到仿真器用户指南有一张"算子代码热点图列 × 产品"支持矩阵，其中有一行
> `|UB Bank冲突|支持|支持|支持|不支持|-|`

以及两处描述："提供…**Vector计算类指令在UB Bank上读和写的冲突情况**…"（`msopprof_simulator_user_guide.md`，<https://github.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_simulator_user_guide.md>）。
⇒ **"逐指令 UB bank 冲突"这个口径存在于 simulator 的热点图里，而不在 `ResourceConflictRatio.csv` 里。** 我没有取到该表四列表头的完整产品名（见 §8），因此**不能**断言"A2 支持"或"950 支持"中的任何一句。

### 4.4 与"我们的判据"的关系

- 离线判据（§7）给的是 **拍/Repeat（整数）**；
- `ResourceConflictRatio.csv` 给的是 **阻塞 cycle 占比（浮点百分比）**；
- 二者**不能互相替代**，只能互为旁证（A/B 对照法：只改 stride，看 `aiv_vec_bankgroup_cflt_ratio` 与 `aiv_vec_time` 是否同降）。
- 补充：我方仓里**没有**任何上板 `ResourceConflictRatio.csv` 原件（此前已记录于 `W571_N256_MASTER_SYNTHESIS.md` §7.45.1），因此任何"比例落在 0.3~0.75"的判读目前都**没有本仓实测支撑**。

---

## §5 「同地址访问」的层级判定：**GM/L2 + 多核，不是 UB bank**

### 5.1 完整原文（S7 逐字）

出处 S7：《Ascend C 算子开发指南 › 算子实践参考 › SIMD算子性能优化 › 内存访问 › 避免同地址访问》
HTML <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_same_address_access.html>
Markdown <https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/avoid_same_address_access.md>（2026）

> # 避免同地址访问
> 【优先级】高
> 说明 该性能优化指导适用于如下产品型号：**Ascend 950PR&950DT系列产品 / Atlas A3系列产品 / Atlas A2系列产品**
>
> 【描述】**MTE2、MTE3、Scalar等单元访问Global Memory数据时，其地址请求会按照512字节粒度对齐后进行处理。当同时访问Global Memory的数据，且地址处于连续的512字节范围内时，由于数据一致性的原因，多个请求会被串行处理，进而影响数据搬运效率。**
>
> 当前算子执行机制保证用户核函数（Kernel）入参（包括Workspace/Tiling）的地址512字节对齐，因此开发者只需要根据地址的偏移量即可判断两个地址是否会落入连续的512字节范围内。
>
> 如下图所示，AI Core内的各个核对Global Memory的数据同时发出读写请求，尽管addr0~addr5是多个不同的地址，但因为落在连续的512字节范围内，被视为同一个地址请求，此时这几个数据请求会被串行处理，数据访问效率会降低。**同地址访问的影响受同时访问的核数影响，同地址访问的核数越多时，串行导致的性能劣化越严重。**
>
> 避免同地址访问的方法主要是**调整数据访问顺序**。… 该场景使用 **48 个核**参与搬运，即 `numBlocks=48`。… 原始实现中，所有核按相同的 `mBlockIdx` 顺序访问同一输入矩阵，容易在同一时刻访问相同的GM地址段；优化实现中，每个核按 **`(mBlockIdx + blockIdx) % numBlocks`** 在块组内轮转访问顺序，降低同地址访问冲突概率。

### 5.2 层级判定

| 问 | 答 | 依据（原文词） |
|---|---|---|
| 说的对象是什么内存？ | **Global Memory**（GM），即 HBM/L2 一侧 | "MTE2、MTE3、Scalar等单元访问 **Global Memory** 数据时"；"访问 **Global Memory** 的数据" |
| 是哪个单元？ | **MTE2 / MTE3 / Scalar**（搬运与标量），**不是 Vector 单元** | 同上 |
| 粒度？ | **512 字节对齐窗口内串行** | "按照512字节粒度对齐后进行处理" |
| 变量是什么？ | **同时访问的核数**（多核抢同一段 GM） | "同地址访问的核数越多时，串行导致的性能劣化越严重" |
| 是否等于 UB bank 冲突？ | **不是同一件事** | UB bank 冲突是"Vector 计算单元每拍每 bank group 一行"（S1）；这里连 Vector 单元都不涉及 |

**⇒ 结论："同地址访问" = 多核/多单元同时命中同一 512 B GM 窗口时的串行化，属于 GM/L2 通路 + 核间效应；与 UB 内部 48 bank / 16 group 的组冲突是两套机制。**

### 5.3 为什么这条**不能**被用来推翻 A（两条证据在同一份文档体系里各管一层）

- 官方"内存访问"目录（S8，`memory_access.md` 逐字）把两者**并列**为不同条目：
  > 尽量一次搬运较大的数据块 / **GM地址尽量512B对齐** / 高效的使用搬运API / 非对齐场景减少无效数据的搬运 / 非连续搬运场景减少搬运次数 / **避免同地址访问** / 设置合理的L2 CacheMode / 算子与高阶API共享临时Buffer / **避免UB的bank冲突**（含"概述 / 2201 / 3510"三页）/ L2 Cache切分
  ⇒ `避免同地址访问` 与 `避免UB的bank冲突` 是**同级两个条目**，不是同一件事的两种说法。
- "512 B" 在两条线上**数字相同、含义不同**：同地址访问的 512 B 是 **GM 地址对齐/一致性窗口**（S7）；UB bank 的 512 B 是 **16 个 DataBlock 的组号周期**（S1/S3/S5）。**数字巧合相同是此前混淆的一个来源**，已核清：前者与 `blkStride` 无关，后者与核数无关。
- 另一条独立佐证：S8 还单列了 `GM地址尽量512B对齐`（<https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/gm_address_512b_alignment.md>，2026）："从GM向Local Memory搬运数据时，保证GM地址512B对齐可以最有效的发挥出带宽的效率…**32B对齐场景只能达到512B对齐场景的70%**" —— 这是**带宽**话题（MTE 侧），再次说明"512 B"在官方语境里主要属于 GM/MTE 通路。

### 5.4 有一个**必须分开**的 3510 例外（避免下一代误判）

3510 上还有一条**UB 内**的"地址重叠优化"（S4 逐字）："**当两条读指令的起始地址重叠时，硬件会将其优化为一条**"，且"**相同索引值的访存不发生冲突**"。这是 UB 内的"地址重叠被硬件消解"，**不是** GM 同地址访问，也**不是**我们 2201 的模型。三者在文中一律分开记。

---

## §6 代际差异（2201 vs 3510）

### 6.1 官方架构号映射（S9 逐字）

出处 S9：《SIMD BuiltIn 关键字 › 预定义宏 › `__NPU_ARCH__`》
<https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/programming_guide/language_extension/simd_builtin_keywords.md>（2026）

> `__NPU_ARCH__` 是 Device 侧 AI Core 代码中的预处理宏，用于标识 AI 处理器的架构版本。**产品型号和NPU架构版本的对应关系如下：**
> - **Ascend 950PR&950DT系列产品：3510**
> - **Atlas A3系列产品：2201**
> - **Atlas A2系列产品：2201**
> - Atlas 200I/500 A2推理产品：3002
> - Atlas推理系列产品：2002
> - Atlas训练系列产品：1001

⇒ 我们板子 **910B / Atlas A2 = 2201** ✅；`3510` = **Ascend 950PR/950DT**（不是 A2 的另一名字）。S5 的编译选项亦逐字："`CMAKE_ASC_ARCHITECTURES` | `dav-2201` | NPU架构：**dav-2201对应Atlas A2系列产品和Atlas A3系列产品**"。

### 6.2 两代 bank 规则对照（全部来自官方原文，见 §1.3 / §1.4 / §2.5）

| 维度 | **2201（A2 / A3）** | **3510（950PR / 950DT）** | 出处 |
|---|---|---|---|
| UB 容量 | **192 KB** | **256 KB** | S2/S3/S4 |
| bank 总数 | **48** | **16** | S3 / S5 |
| bank group 数 | **16** | **8** | S1/S2/S3 / S4/S5 |
| bank/组 | **3** | **2** | 同上 |
| 单 bank 大小 | **4 KB**（128 行 × 32 B） | **16 KB**（512 行 × 32 B） | 同上 |
| 编址方式 | 组号在 **bit 8:5**，bank 在 **bit 17:16**（"高位选 bank"） | **低位交织**：组在 bit 7:5，bank 在 **bit 8** | S3 / S4 |
| **group 周期** | 16 × 32 B = **512 B** | 8 × 32 B = **256 B** | 复算（§1.2/§1.4 位域） |
| 单拍每 group 能力 | 1 行（读写同论） | **2 读**，或 **1 读 + 1 写**；**不可 2 写** | S1 / S4 |
| 组号公式 | `(addr>>5) & 0xF` | `(addr>>5) & 0x7` | 位域 |
| bank 号公式 | `bank = ((addr>>5)&0xF) + 16*((addr>>16)&3)`，取值 0…47 | `bank = (addr>>5)&0xF`，取值 0…15；组 = `bank % 8` | S3 / S4 / S5 |
| 官方拍数锚点 | `144→8 拍`、`145→1 拍`、`16→8 拍`、`8→4 拍` | `144→8 拍`、`145→1 拍` | S1 / S5 |

### 6.3 "bank 规则有没有同类的代际混淆？" —— **有，而且已经发生了**

1. **同一地址两代两解**：S2 原文"`0x10000`…在 2201 中（bank16）…在 3510 中（bank0）"。任何只抄到 `0x10000 = bank16` 这一句的读者，都会得到一个**只在 2201 成立、且必须再配上 bit 位域才完整**的规则。
2. **样例把核数差异也摆在一起**（S5 逐字）："**2201 使用 `6 行切分 × 8 列切分 = 48` 个 block，3510 使用 `8 行切分 × 8 列切分 = 64` 个 block**"；同页关键参数表："`totalBlocks` | dav-2201场景 = 48 / dav-3510场景 = 64"。⇒ **"48 核 vs 64 核"是代际差异，不是配置差异**，和我们已知的"AIV 队列深度 64 是 A2、32 是 3510"属于同一类陷阱（**注意：队列深度这一条本轮未取到官方原文，见 §8**）。
3. **官方要求用 `__NPU_ARCH__` 隔离**（S10 逐字）：《跨代迁移指南 › 概述》"每一代芯片在微架构上都存在独特的硬件特性，因此**无法保证所有接口仅通过重编译就能达成完全的跨代兼容**… 若涉及特定领域的扩展特性，应在 Device 侧通过 `__NPU_ARCH__` 编译宏进行隔离"。<https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/cross_gen_migration_guide/overview.md>
4. **3510 的计数器可见性也不同**（S5 逐字）："Regbase 下 `LoadAlign/StoreAlign` 走 `VEC_LOAD/VEC_STORE` 子流水，**常规 MTE 类 bank-conflict 计数器看不到**"。

**⇒ 我方一切 bank 结论必须显式标注 "2201 / A2"；跨代照抄会直接错 4 倍（8 组 vs 16 组、256 B vs 512 B 周期）。**

---

## §7 裁决表

### 7.1 三种说法逐条裁决

| 说法 | 裁决 | 依据 | 附带条件 |
|---|---|---|---|
| **A：组号 = `(addr>>5)&0xF`，周期 512 B，48 bank / 16 group，每行 32 B** | **成立（仅 2201）** | S3 位域 `BG[3:0]=bit8:5` + `bank_number=group+16*bank_id`；S1 结构段；S5"32 B 一块顺序循环、第 17 块回到 group0"；S1 表2/表4 复算 | **"组号"≠"bank 号"**。完整 bank 号还需要 `bank_id=(addr>>16)&3`。"周期 512 B"说的是**组号**的周期，不是 bank 号周期（bank 号周期 = 3 × 64 KB） |
| **B：`0x10000` = bank 16 ⇒ `bank = addr/4096`，周期 4096 B** | **不成立（两代都不成立）** | 2201 同页表1 示例1：`0x10000`=bank16 与 `0x10020`=bank17 **相差 32 B 却换了 bank**，`addr/4096` 会把二者判成同一 bank ⇒ 自相矛盾。3510 同页表1 示例1：`0x0000` 与 `0x4000` **同 bank**，而 `0x4000/4096 = 1 ⇒ bank1` ⇒ 也矛盾 | "0x10000 = bank16"这句话**本身是真的**（官方 overview 原文），但它成立的原因是 **`bank_id` 位段在 bit 17:16**（`0x10000` ⇒ `bank_id=1, group=0` ⇒ `bank_number = 0 + 16×1 = 16`），**不是除以 4096**。**结论正确、推导错误**是这条的最大危险 |
| **A 的延伸：`bank = 32`（48 取值）** | **成立** | S3 结构段 48 bank；本文件 §1.3 三例复算 | — |
| **"48 与 16 不能共存"** | **不成立**（可共存） | `bank_number = bank_group_id + bank_id*16`（S3 逐字） | 16 = 并行端口（组），48 = 物理 bank 数 |

### 7.2 ★ 为什么 `addr/4096` 一定是错的（给出可复算的反例表）

| 地址 | 官方值（S1/S2） | `(addr>>5)&0xF` + `(addr>>16)&3` | `addr/4096` | 谁会翻车 |
|---|---|---|---|---|
| `0x0000` | bank0 | 0 + 0×16 = **0** ✅ | 0 ✅ | — |
| `0x10000` | **bank16** | 0 + 1×16 = **16** ✅ | 16 ✅ | 两者都对（**这就是 B 的唯一"证据点"**） |
| `0x10020` | **bank17**（S1 表1） | 1 + 1×16 = **17** ✅ | **16** ❌ | **B 翻车** |
| `0x20020` | **bank33**（S1 表3） | 1 + 2×16 = **33** ✅ | **32** ❌ | **B 翻车** |
| `0x1FE00` | 与 `0x20000` 同 group（S1 表2） | 0 / 0 → 同组 ✅ | 31 / 32 → 不同 bank ❌ | **B 翻车** |
| `0x4000`（3510） | 与 `0x0000` **同 bank**（S4 表1） | bank=`(0x4000>>5)&0xF = 0`、group=0 → **bank0** ✅ | **1** ❌ | **B 翻车** |
| `0x4100`（3510） | 与 `0x0000` **同 group 不同 bank**（S4 表1） | bank=`(0x4100>>5)&0xF = 8`、group=`8%8 = 0` → **bank8 / group0** ✅ | 1 ❌（与 `0x4000` 同值却不同 bank） | **B 翻车** |

⇒ **7 个官方数据点里，`addr/4096` 只对 2 个（都是 64 KB 整倍数）成立，错 5 个；`(addr>>5)&0xF`+`(addr>>16)&3` 全对。**

### 7.3 我们的离线判据 `拍数 = max(1, gcd(blkStride,16)/2)` 能不能用？

**能用（限定 2201；且必须写成"每个 Repeat 的拍数"）。** 并且它不是拟合，而是从官方结构**可证明**的：

```
前提（全部官方）：
  (P1) 组号 = (addr>>5) & 0xF，即每 32 B 前进一组、16 组循环（S3/S5）
  (P2) 一次 Repeat = 8 个 DataBlock，blk_stride 以 DataBlock 计（S1 表2/S3）
  (P3) 每拍每个 bank group 只能服务 1 行（S1）
  (P4) 组号相同 ⇒ 串行；组号不同 ⇒ 可并发（S1/S5）

推导：
  第 i 个 DataBlock 的组号 = (g0 + i·s) mod 16
  不同组数 D = 16 / gcd(s,16)                (gcd≥2 时 D≤8；gcd=1 时 D=16>8 取 8)
  拍数        = 8 / min(D, 8)
              = 8·gcd(s,16)/16 = gcd(s,16)/2   (gcd(s,16) ≥ 2)
              = 1                              (gcd(s,16) = 1)
  ⇒ 拍数 = max(1, gcd(s,16)/2)               ∎
等价于 msopprof 的口径：拍数 = 1 + FindSameTimesMax(≤7)
```

**官方 4 点验算（2201）**

| blkStride | gcd(s,16) | 本判据 | 官方 | 来源 |
|---|---|---|---|---|
| 16 | 16 | **8 拍** | 8 拍 | S1 表2/表4 |
| 8 | 8 | **4 拍** | 4 拍 | S1 表2/表4 |
| 144 | 16 | **8 拍** | 8 拍（`T_S1 = 8×T_base`） | S5 |
| 145 | 1 | **1 拍** | 1 拍（`T_S2 = 1×T_base`） | S5 |
| 1 / 2 / 3 / 5 | 1 / 2 / 1 / 1 | 1 / 1 / 1 / 1 | 无官方点（连续访问无冲突，与 S3 场景1 基线一致） | — |

**3510 上必须换式子（否则错）**：8 组 ⇒ `拍数 = max(1, gcd(s,8))`；官方两点 `144→8 拍`（gcd=8）、`145→1 拍`（gcd=1）✅ 均复现。**我们板子是 2201，用 `/2` 版本正确；一旦迁到 950 必须改。**

### 7.4 判据的**适用边界**（用官方话把话说死）

| 边界 | 说明 | 依据 |
|---|---|---|
| 只算"组冲突"（读读/写写） | **读写冲突看 bank 号**（成对 src/dst），本判据不覆盖 | S1 表1、S3 三冲突定义 |
| 只算**一个**操作数的 8 个 DataBlock | 双 src 之间、src 与 dst 之间的冲突要**另外**算 | S1 表3、S3 scenario 1–8 |
| 不含 **RepStride** 的跨 Repeat 效应 | 官方场景 7/8 专门证 `src0RepStride` 会改变冲突（`src0BlkStride=0, RepStride=1` vs `RepStride=8`：实测 3584 vs 2389 cycles） | S3 场景表 |
| 不含 3510 的 subbank / gather-scatter | 3510 才有 subbank（8 B）概念 | S4 |
| 不给绝对时间 | 只给"拍/Repeat"的相对倍数；换算成 μs 需要实测 `T_base` | S5 用 `T_base` 建模 |

### 7.5 对我们具体结论的连带影响

| 我们的结论 | 裁决 | 说明 |
|---|---|---|
| "stride≡0 (mod 16) ⇒ 8 拍、必然冲突" | **成立** | 官方 `144 ≡ 0 (mod 16)` ⇒ 8 拍（S5） |
| "把行距补到 33 DataBlock 就散开" | **成立** | `gcd(33,16)=1 ⇒ 1 拍`；官方同构手法是 `144 → 145`（+1 DataBlock，且**多申请 256 B**，S5 逐字："为NZ矩阵多申请256字节（即多申请一行UB内存空间），Copy时步长为145"） |
| "`ResourceConflictRatio.csv` 能看到 7 或 8 拍" | **不成立** | 该 CSV 只有占比（§4） |
| "官方 48 bank 与 16 group 矛盾" | **不成立** | `bank = group + 16*bank_id`（§3.3） |
| "`0x10000 = bank16` 支持 `addr/4096`" | **不成立** | §7.2 反例表 |
| "同地址访问是 UB bank 冲突的另一种说法" | **不成立** | §5（GM/MTE/多核层） |

### 7.6 ⚠️ 收益量级：官方样例把"8 拍 → 1 拍"修好后，**端到端只快了 4.9%**

这是本文最值得带回去的一条**冷水**（全部 S5 逐字/逐表）：

| 口径 | Case 1（stride=144，8 拍） | Case 2（stride=145，1 拍） | 变化 |
|---|---|---|---|
| **`aiv_vec_time`** | 47.790 μs | **7.133 μs** | **−85%（6.70×）** |
| `aiv_vec_ratio` | 0.346 | 0.054 | — |
| `aiv_mte2_time` / `aiv_mte2_ratio` | 113.856 μs / **0.825** | 115.405 μs / **0.878** | 不变（**MTE2 才是大头**） |
| **Task Duration（端到端）** | 151.42 μs | **144.00 μs** | **−4.9%** |

官方原话（逐字）："代价是每 tile 多占用 **8 × 32B = 256B** 的 UB 空间（约 0.7% 浪费），完全可接受。"
另一处（950 段）："端到端 Task Duration 已被 MTE2/MTE3 主导（`aiv_mte2_ratio` 高达 96.7%），vec 时间不在关键路径上。"

并且官方自己承认理论与实测有差距：
- A2：Case 2 实测 **7.133 μs** 比理论 **5.904 μs** 高约 **21%** —— "ping-pong 机制下 MTE2 写 ndPong 和 V 读 ndPing 落到同一 bank 引发的**读写冲突**变得可见"。
- 950：实测 **9.14 μs** vs 理论 4.965 μs —— 原因 (1) `V_STORE` stride=145 每次起始 bank +1，多轮后仍会与 `V_LOAD` 落至同一 bank；(2) vloop 双发发射槽位不理想。

**⇒ 对我们的意义**：`8 拍 → 1 拍` 只在**Vector 是关键路径**时才兑现成端到端收益。若我们 kernel 与官方样例同构（MTE2 占比高），**先把 `blkStride` 修好，但预期收益要按 `aiv_vec_ratio` 折算，不要按 8× 折算**。同时留意修正后**暴露出来的读写冲突**（官方 A2 那 21% 的缺口就是这个）。

---

## §8 未证实清单（明确"查不到"）

1. **官方从未给出 stride → 拍数的完整对照表**。全部官方数据点只有 §2.4 那 7 条（2201: 16/8/144/145；3510: 144/145）。任何"官方对照表"的说法都**站不住**。
2. **2201 页没有给出 `bank = f(addr)` 的闭式公式**——闭式只在 `bank_conflict_ub` 样例 README（S3）与 msopprof 源码里。**如果只读 S1 那一页，确实推不出完整公式**（S1 只给三个示例地址 + 结构参数）。这也是此前"两个公式互相冲突"的土壤。
3. **2201 单拍每 group 能服务"几读几写"未明说**（3510 明说"2 读或 1 读 1 写"）。我们的推导按"1 行/拍/组"处理，与官方 8 拍/4 拍/1 拍示例**全部自洽**，但"1 读 + 1 写 能否同拍"在 2201 上**无原文**。
4. **"一个 bank 内 128 行的访问顺序"**（同一 bank 内相邻行是否同拍可并行）**官方未单独表述**；本报告不需要该假设（组号已足以解释全部官方示例）。
5. **`拍` 的绝对时长（ns/cycle）**：bank 文档未给。S5 只用 `T_base` 做相对倍数。
6. **`ResourceConflictRatio.csv` 的分母细节**：官方说"在所有指令执行cycle数中占比"，但**未说明分母是否只含 Vector 指令**、也未说明 PMU 100 的具体计数定义。另：**仿真器热点图"UB Bank冲突"列的四列表头产品名**我没取全（只拿到"支持/支持/支持/不支持"这一行），故不下结论。
7. **`aiv_vec_bankgroup_cflt_ratio` 的实测值**：本仓**没有任何上板 CSV 原件**（此前已记于 `W571_N256_MASTER_SYNTHESIS.md` §7.45.1）。任何"0.3~0.75"区间判读**无本仓实测支撑**。
8. **"头开销 20~21 µs（A2 满核）"** 一句我本轮**未复核到官方 URL**（该引文与来源页 `analyze_performance_data.html` 见 `LIT_ASCEND_STMT_COST.md` §5.1，2026，本轮未重取）。它只是 §5 的旁证，**不参与任何裁决**。
9. **AIV 指令队列深度 64（A2）/ 32（3510）**：本轮**未检索到任何官方原文**（`ddg`/`searxng` 查询超时，官方文档中未定位）。§6.3 只把它当作"我方既有说法"引用，**不作为本文证据**。
10. **hiascend.com 的稳定版文档**：该站页面 `web_fetch` 返回**空正文**（本轮实测：`.../CANNCommunityEdition/910/.../overview.md` 返回 HTTP 200 但内容为空），**已按任务要求弃用**；本报告全部引用 `asc.gitcode.com`（master 预览构建）与 `raw.gitcode.com` / `gitcode.com/Ascend` / `github.com/Ascend`。**注意：master 预览版非商用稳定版**，官方页脚原文："本站内容由 asc-devkit 仓 master 分支自动编译生成，属于持续开发版本，可能存在缺陷，仅供预览与参考。如需稳定及商用资料，请查阅官方昇腾社区"。
11. **我们 kernel 里每处 `blkStride` 的实际取值**：本报告不做代码审计（任务边界：不改代码、不读 kernel 值），§7 判据可直接套用。

---

## §9 来源表（官方为主；支持了哪个结论）

> 类型说明：**官方文档** = asc.gitcode.com / asc-devkit 仓文档；**官方样例** = asc-devkit 仓 `examples/` 下的 README 与源码；**官方工具文档/源码** = `Ascend/msopprof` 仓（被官方 bank 文档点名引用）。年份按文档/仓当前基线（2026）。
>
> **引用核验方式**：S1/S2/S4/S6/S7/S8/S9/S10/S11/S12 为**在线全文读取**后引用；S3/S5 两份 README 已下载到本地（`_ubbank/ub_README.md`、`_ubbank/nd2nz_README.md`）并**逐字符串核对后再引用**（避免"凭记忆引原文"）；S14/S15 亦存为 `_ubbank/msopprof_user_guide.md`、`_ubbank/msopprof_simulator_user_guide.md`；S13 为源码原文（本地副本 `_ubbank/pmu_formulator.h`）；S16 为 API 元数据。

| # | 来源 | URL | 年份 | 类型 | 支持了哪条结论 |
|---|---|---|---|---|---|
| S1 | 《避免bank冲突（NPU架构版本2201）》 | <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html>（md: <https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.md>） | 2026（构建 2026/11/03，commit `d231812bdb4e`） | 官方文档 | 48 bank/16 group/3 bank/128 行/32 B；每拍每 group 一行；**表1/2/3/4 全部原文**；`0x10000/0x10020/0x20020` 三个 bank 标注；适用 A2/A3 |
| S2 | 《避免UB的bank冲突 › 概述》 | <https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/overview.md> | 2026 | 官方文档 | 2201（192KB/16group/3bank/4KB/128行）vs 3510（256KB/8group/2bank/16KB/512行）；**`0x10000` 两代两解**那句 |
| S3 | 样例 `bank_conflict_ub/README.md`（UB Bank冲突及地址重叠场景分析示例） | <https://raw.gitcode.com/cann/asc-devkit/raw/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_ub/README.md> | 2026 | 官方样例 | **`UB_ADDR[17:0]` 位域定义**、`bank_number = bank_group_id + bank_id*16`、`0x10020 → bank17` 解码、DataBlock=32B/8 per Repeat=256B、8 个场景的打点 cycle（2390/4167/3751/3584/2389…）、`dav-2201` |
| S4 | 《避免bank冲突（NPU架构版本3510）》 | <https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_3510.md> | 2026 | 官方文档 | 3510：256KB/8group/2bank/低位交织、`UB_ADDR[17:0]={BANK_DEPTH[8:0],BANK[0],BG[2:0],BANK_WIDTH[4:0]}`、单拍 2 读或 1 读 1 写、表1 中 `0x0000/0x4000/0x4100` 的反例 |
| S5 | 样例 `bank_conflict_nd2nz/README.md`（ND2NZ Bank 冲突调优样例） | <https://raw.gitcode.com/cann/asc-devkit/raw/master/examples/01_simd_cpp_api/05_best_practices/04_memory_access/bank_conflict_nd2nz/README.md> | 2026 | 官方样例 | **"32 B 一块顺序循环、第 17 块回到 group0"**；`144→8 拍 / 145→1 拍`、`T_S1=8×T_base`；DataBlock 术语；2201 48 blocks vs 3510 64 blocks；实测 47.790→7.133 μs、45.25→9.14 μs；Regbase 计数器可见性 |
| S6 | 《msopprof模式性能数据 › ResourceConflictRatio》 | <https://raw.gitcode.com/Ascend/msopprof/raw/master/docs/zh/user_guide/msopprof_performance_data.md> | 2026 | 官方工具文档 | CSV 语义"**占比**"、`aiv_vec_bankgroup_cflt_ratio` 等字段原文、"每个 bank group 包含多个 bank"（**不给 bank 数**） |
| S7 | 《避免同地址访问》 | <https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_same_address_access.html>（md: <https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/avoid_same_address_access.md>） | 2026 | 官方文档 | 同地址访问 = **MTE2/MTE3/Scalar 访问 Global Memory**、512 B 窗口串行、核数越多越差、`(mBlockIdx+blockIdx)%numBlocks` 轮转 |
| S8 | 《内存访问》目录页 | <https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/memory_access.md> | 2026 | 官方文档 | "避免同地址访问" 与 "避免UB的bank冲突" 是**同级独立条目**；同目录另有 "GM地址尽量512B对齐" |
| S9 | 《SIMD BuiltIn 关键字》`__NPU_ARCH__` | <https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/programming_guide/language_extension/simd_builtin_keywords.md> | 2026 | 官方文档 | **950PR&950DT=3510；A3=2201；A2=2201**（代际映射） |
| S10 | 《跨代迁移指南 › 概述》 | <https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/cross_gen_migration_guide/overview.md> | 2026 | 官方文档 | 每代微架构不同、接口不保证跨代兼容、须用 `__NPU_ARCH__` 隔离 |
| S11 | 《GM地址尽量512B对齐》 | <https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/guide/operator_practice/simd_operator_optimization/memory_access/gm_address_512b_alignment.md> | 2026 | 官方文档 | "512 B" 在 GM/MTE 侧是**带宽对齐**话题（32 B 对齐只有 512 B 的 70%）——与 UB bank 的 512 B 周期无关 |
| S12 | `ub_conflict_calculator.cpp` | <https://raw.gitcode.com/Ascend/msopprof/raw/master/csrc/op_profiling/parse/data_calculator/instr_detail_calculator/ub_conflict_calculator.cpp> | 2026（文件首提交 2025-12-30，末改 2026-03-16） | **官方工具源码** | `VEC_BLOCK_SIZE=32`、`VEC_BLOCK_NUM=8`、`bankGroupStartBit=5/bitLen=4`、`bankIdStartBit=16/bitLen=2`、`FindSameTimesMax`（上限 7）；文件头 "MindStudio project / Huawei / Mulan PSL v2" |
| S13 | `pmu_formulator.h` | <https://github.com/Ascend/msopprof/blob/master/csrc/op_profiling/profiling/device/data_parse/pmu_formulator.h> | 2026 | 官方工具源码 | 四个冲突指标 = PMU 100/101/102/103，`total = SUM_RATIO(100..103)`，类型 `RATIO`（⇒ 占比而非拍数） |
| S14 | `msopprof_user_guide.md` | <https://github.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_user_guide.md> | 2026 | 官方工具文档 | `--aic-metrics` 默认含 `ResourceConflictRatio`；`ResourceConflictRatio.csv` 一行定义 |
| S15 | `msopprof_simulator_user_guide.md` | <https://github.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_simulator_user_guide.md> | 2026 | 官方工具文档 | 仿真热点图有 "**UB Bank冲突**" 逐指令列（支持矩阵一行）；"Vector计算类指令在UB Bank上读和写的冲突情况" |
| S16 | 仓元数据 `Ascend/msopprof` | <https://github.com/Ascend/msopprof>（`gh api repos/Ascend/msopprof`） | 2026（`created 2026-06-18`，`pushed 2026-11-02`） | 官方仓 | 许可证 `MulanPSL-2.0`、标签 `tag_MindStudio_26.3.0.B020_001` 等 ⇒ 官方身份与版本 |
| S17 | 官方页脚（构建信息） | 同 S1 HTML 页脚 | 2026/11/03 21:21:05 | 官方文档 | "版本 master 提交 `d231812bdb4e`"；"本站内容由 asc-devkit 仓 master 分支自动编译生成…仅供预览" ⇒ **引用基线为预览版** |
| S18 | 本地图文证据 | `_ubbank/bank_layout.png`、`_ubbank/addr_alloc.png`（下载自 `asc.gitcode.com/assets/`） | 2026 | 官方文档配图 | 组 = bank mod 16；`0x10000` 在 bank16、`0x10020` 在 bank17、`0x20020` 在 bank33（图面直接标注） |
| S19 | hiascend.com 稳定版同页（**取不到正文**） | <https://hiascend.com/document/detail/en/CANNCommunityEdition/910/programug/Ascendcopdevg/docs/en/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/overview.md> | 2026 | 官方文档（JS 渲染，正文为空） | 仅证明"hiascend 不可抓"；**未用于任何结论** |
| S20 | 本地原文副本（核验用，非独立来源） | `_ubbank/nd2nz_README.md`（33546 B）、`_ubbank/ub_README.md`（23528 B）、`_ubbank/pmu_formulator.h`（39068 B）、`_ubbank/msopprof_user_guide.md`（71484 B）、`_ubbank/msopprof_simulator_user_guide.md`（52017 B） | 2026 | 官方文件本地镜像 | 用于逐字符串核对 §2/§3/§4 的引文；**内容来源即 S3/S5/S13/S14/S15** |

**检索动作计数（本轮）**：`web_fetch` 正文取回 **13** 次（含 1 次 hiascend 空正文、1 次 404）、`advanced_search`/`platform_search` **7** 次（bing/so360/anysearch/searxng/ddg/baidu/keenable 多次回退，其中 3 次超时或空结果）、`gh search code` **2** 次、`gh api`/REST **5** 次、官方文件下载到本地并逐字符核对 **7** 个（`nd2nz_README.md`、`ub_README.md`、`pmu_formulator.h`、`msopprof_user_guide.md`、`msopprof_simulator_user_guide.md`、2 张官方配图）、配图肉眼比对 **2** 次。合计 **≈33** 次检索/取数动作；**官方来源 19 条（S1–S18 计入，S19 取不到正文不计，S20 为本地镜像不独立计数）**，其中"官方文档/样例/工具文档/工具源码"四类均齐全。

---

## 附：给下一次的"防混淆"三条铁律

1. **看到 512 B**：先问"是 GM 对齐窗口（S7/S11）还是 UB 16×32 B 的组周期（S1/S3/S5）"。
2. **看到 bank 号**：先问"是"组号"（`>>5 &0xF`）还是"全局 bank 号"（`group + 16*((addr>>16)&3)`）"。
3. **看到拍数**：先问"是 2201 还是 3510"（`/2` 版 vs 无 `/2` 版），再问"是拍/Repeat 还是占比%"。
