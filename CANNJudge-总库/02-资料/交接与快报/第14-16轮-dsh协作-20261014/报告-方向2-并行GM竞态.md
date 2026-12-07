# 报告 · 方向②：并行 / GM workspace 分片排查

> 执行体：dsh（deepseek-v4.1-flash）｜ 工作目录 `/home/wzh/go/cannjudge/eigh`
> 依据：任务书 `work/dsh-r14/任务书.md` 方向②
> 只读分析 + 本地 CPU 仿真 + 自建探针复现，**未改 `submit/`、未提交平台**

---

## ⚠ 前置更正：任务书的 tc 映射与工程内实测记录不符（影响本方向的作用域）

任务书给的是：`[4][10]`=n=100/200 带 batch、`[1][7]`=n≈128 类、`[2][5][8][11]`=n>128。

但工程内第十一轮的实测反解是（`CHANGELOG.md:163`）：

```
tc4(50,3) = 7351/7500（失配 149，1.99%）· tc10(25,12) = 7353/7500（失配 147，1.96%）
```

即 **tc4 = (n=50, batch=3)、tc10 = (n=25, batch=12)** —— 两者 **n≤50，走的是 UB 路径，根本不经过 GM workspace**。CHANGELOG 自己也标注该形状「系从 rank1 time 反推、非实测」（`:164`），故两个口径**都不是硬事实**，但这直接决定了本方向的适用面：

| 口径 | tc4/tc10 | 是否走 GM |
|---|---|---|
| 任务书 | n=100/200 带 batch | ✅ 走 GM |
| `CHANGELOG.md:163`（实测反解） | n=50/25 带 batch | ❌ 走 UB |

**⇒ 因此本报告把结论严格限定为「`n>50` 走 GM 的用例（= tc1/tc7，若任务书映射成立则还有 tc4/tc10）」**，不宣称能解释 `n≤50` 的失配。若 `CHANGELOG.md:163` 的形状为真，则 **tc4/tc10 的 ~2% 失配与方向②完全无关，必须由方向③（算法轨迹/精度阈值）解释** —— 这一点已同步写入方向③报告。

**另**：任务书说 `[2][5][8][11]`=n>128；CHANGELOG 第十二轮则记「三组结构恒为 (Pass, 大n, 0)，第 3 点 pr=0 且 t≈102ms」，与之相容。本方向不解释这四个 0（见 §④ 不确定性第 4 条）。

---

## ① 一句话结论

**A2 的 GM workspace 分片在真机上存在「切片数申请不足」的实质缺陷：host 按 `GetCoreNumAiv()`（910B = 48）申请切片，而 AIV 的 `GetBlockIdx()` 在 910B 的 split 架构下取值域是 `[0, 2×blockDim) = [0, 96)`，kernel 直接用 `blkIdx` 索引切片 ⇒ 后 48 个执行体会寻址到 workspace 之外。更关键的是：把这条越界拦住的守卫②（`blkIdx >= blkNum`）**只在 CPU 仿真编译、真机被条件编译删掉**，因此本地仿真（且 `sim_main.cpp` 硬编码 `blockDim=1`）在结构上永远看不见这个问题。**

一句话：**「仿真绿 ≠ 真机对」，因为仿真用的 `blockDim=1` 与真机 `SetBlockDim(48)` 是两个完全不同的执行体/索引模型；A2 的守卫恰好只为仿真那一个模型而写。**

---

## ② 证据

### 2.1 索引与申请的算术不一致（静态）

**Host 侧申请切片数**（`submit/code/op_host/linalg_eigh.cpp`）：

```
L12   int32_t num_cores_aiv = platform.GetCoreNumAiv();      // 910B = 48
L46   tiling->numBlocks = static_cast<uint32_t>(num_cores_aiv);   // = 48
L48   context->SetBlockDim(num_cores_aiv);                   // blockDim = 48
L58-63  currentWorkspace[0] = num_cores_aiv * perCore;       // 只申请 48 片
```

**Kernel 侧索引**（`submit/code/op_kernel/linalg_eigh.cpp`）：

```
L2473   const int64_t blkIdx = GetBlockIdx();
L2474   const int64_t blkNum = GetBlockNum();
L2515   __gm__ float* const ws = reinterpret_cast<__gm__ float*>(workspace_)
L2516                            + static_cast<int64_t>(blkIdx) * wsSlots * 2;
L2517   const int64_t batchStride = blkNum;
L2518   const int64_t batchStart  = blkIdx;
```

⇒ 切片下标 = `blkIdx`，host 只备了 48 片。

### 2.2 `blkIdx` 的真实值域（源码 + 实测双证）

`$ASCEND_HOME_PATH/x86_64-linux/asc/impl/basic_api/dav_c220/kernel_operator_sys_var_impl.h:60-78`：

```cpp
__aicore__ inline int64_t GetBlockIdxImpl() {
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    if ASCEND_IS_AIV { return block_idx * g_taskRation + sub_block_idx; }   // CPU: 0..2B-1
    return block_idx;                                                        // AIC: 0..B-1
#else
    if ASCEND_IS_AIV { return get_block_idx() * GetTaskRationImpl() + get_subblockid(); }
    else             { return get_block_idx(); }
#endif
}
// :42  GetTaskRationImpl(): 非仿真 = get_subblockdim()
```

在 910B（`vector_core_cnt=48 / cube_core_cnt=24`，`cube_vector_combine=split`）上 `get_subblockdim()=2`，故 AIV 的 `GetBlockIdx() ∈ [0, 96)`；而 `GetBlockNum() = blockDim = 48`。本仓库自己的调研文档也已记录该结论：

- `docs/调研-AscendC工程范式.md:548` — `return block_idx * g_taskRation + sub_block_idx;  // CPU: 0..2N-1`
- `docs/调研-AscendC工程范式.md:556` — 「**AIV 的可见核数是 2×blockDim**。若 kernel 里写 `offset = GetBlockIdx() * chunk`，在 CPU 域 AIV_8..AIV_15 会越界 → 我第一版就因此 **SIGSEGV**。**上 910B 同样成立**」
- `docs/调研-AscendC工程范式.md:1051` — `vector_core_cnt / cube_core_cnt = 48/24 = 2` 即 `GetTaskRation()=2` 的来源

> **⚠ 对该文档证据强度的诚实标注（本报告新增）**：上述 §3.4 的原始证据是「**CPU 域**运行时真实 fork 了 24 个进程」+ kernel `printf` 输出（`docs/调研-AscendC工程范式.md:524-537`），即 **【实测】发生在仿真域**；
> 而「**上 910B 同样成立**」一句，在文档自己的图例中属 **【源码】推断**（`docs/调研-AscendC工程范式.md:8-12` 定义：`【实测】`=本机真实命令+真实输出；`【推断】`/【源码】=未在真机验证）。
> **⇒ `GetBlockIdx() ∈ [0,2N)` 在真机上从未被直接测量过。** 这正是 §3 探针 P2-A 要补的那一格。

### 2.3 实测：仿真桩的执行体模型（本报告自建探针）

探针 `work/dsh-r14/probe/subblock_probe.cpp`，输出见 `work/dsh-r14/probe/subblock_results.txt`：

```
### numBlocks=1
slot core rawsub blkIdx blkNum sbn sbi taskRat rawbi
4    1    0      0      1      1   0   1       0      <- AIC：sbn=1
8    2    0      0      1      2   0   2       0      <- AIV_0
9    2    1      1      1      2   1   2       0      <- AIV_1：blkIdx=1 > blkNum=1
### numBlocks=2
4    1    0      1      2      1   0   1       1
8    2    0      2      2      2   0   2       1
9    2    1      3      2      2   1   2       1
### numBlocks=4
4    1    0      3      4      1   0   1       3
8    2    0      6      4      2   0   2       3
9    2    1      7      4      2   1   2       3
```

**实测确认**：每个 block 都 fork 出 **3 个执行体**（1 AIC + 2 AIV），AIV 的 `blkIdx = 2*block_idx + sub_block_idx`，`blkNum = blockDim`，`GetSubBlockNum()`：AIC=1 / AIV=2。与 2.2 源码逐条吻合。

### 2.4 关键反例：守卫② 是「仿真专用补丁」，真机不存在

`submit/code/op_kernel/linalg_eigh.cpp:2501-2513`：

```cpp
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    // 仅 CPU 仿真：桩会额外 fork 一个 AIC 进程…
    if (n > 50 && GetSubBlockNum() <= 1)   return;      // 守卫①
    // 仿真桩可能让 blkIdx 超出 blkNum…
    if (n > 50 && blkIdx >= blkNum)        return;      // 守卫②
#endif
```

守卫② 正是唯一能挡住 `blkIdx ∈ [48,96)` 的代码，却被 `#if ASCENDC_CPU_DEBUG` 整段排除在真机构建之外。A2 的设计注释（L2496-2500）把理由写成「真机 `GetBlockIdx()` 天然唯一 ⇒ 无需判别」——**「唯一」不等于「落在 host 申请的 48 片之内」**，这是该推理的漏洞。

### 2.5 实测：仿真为何永远看不到（分片冲突探针）

探针 `work/dsh-r14/probe/collision_demo.cpp` 直接复刻 kernel 的索引方式，输出见 `work/dsh-r14/probe/collision_results.txt`：

```
=== blockDim=1, host片数=1, n=128 ===
slot core pass blkIdx blkNum sliceOffFloats OOB?
0    1    0    0      1      -1             no     <- AIC 被守卫①拦
1    2    1    0      1      0              no     <- AIV_0 通过，切片 0
2    2    0    1      1      -1             no     <- AIV_1 被守卫②拦 (1>=1)
进入 body 的切片数 = 1, 其中越界片数 = 0 (host 只申请了 1 片)

=== blockDim=2, host片数=2 ===
1    2    1    0      2      0              no
2    2    1    1      2      199936         no
4    2    0    2      2      -1             no     <- blkIdx 2>=2 被拦
5    2    0    3      2      -1             no
进入 body 的切片数 = 2, 其中越界片数 = 0
```

**结论**：在仿真桩里，守卫② 的 `blkIdx >= blkNum` 判据**恰好**把 `taskRation` 带来的下标翻倍完全抵消掉——通过的体恰好是 `[0, blockDim)`，与 host 申请的片数**严丝合缝**。所以：

- 仿真下**既不冲突也不越界**，本地回归必然全绿；
- 而真机上守卫②不存在，`[48,96)` 的体不会被拦。

**这是「CPU 仿真结构与真机结构不等价」的一个可复现的实证，而非推测。**

### 2.6 数量级

```
n=128: wsSlots = 6n²+12n+128 = 99968 槽；每片 = 99968×2×4 = 799744 B = 0.763 MiB
host 申请 48 片 = 36.61 MiB
真机实际寻址 96 片 = 73.22 MiB
⇒ 越界 36.61 MiB（占申请量 100%）
```

（注：`sim_main.cpp` 里 `GmAlloc(64 MiB)` 之所以够用，只是因为仿真 `blockDim=1` 只用 1 片。真机按 48 片申请。）

### 2.7 切片本身是否互不重叠（任务书要求逐项核对）

- **奇数 n / batch>1**：切片基址 `blkIdx × wsSlots × 2`，`wsSlots = 6n²+12n+128` 与 n 无关的奇偶性无关，切片间**严格不重叠**（等距间隔，无别名）。batch 维不与切片交织（`b` 只影响 `gA/gW/gV` 的全局偏移）。
- **`blkNum ≠ 实际核数`**：`batchStride = blkNum = GetBlockNum() = blockDim = 48`，`batchStart = blkIdx ∈ [0,96)`。当 `batch < 96` 时 `blkIdx >= batch` 的体**循环体一次都不进**（`for (b = batchStart; b < batch; ...)` 直接不成立），不写 w/V，也不碰 ws。⇒ **越界只对 `blkIdx < batch` 的体实际发生**。这解释了为什么 tc4/tc10（n=100/200 **带 batch**）的 pr 只有 ~0.98 而没崩成 0：只有前若干个越界体真正跑了起来。
- **workspace 总量 ≥ 各核切片总需求**：**不满足**（见 2.6，缺 48 片）。

> 补充：越界写落在 workspace 之后的内存。它是否引发可见错误，取决于那块内存在真机上分给了谁——可能落在其它 tensor、tiling 区或未映射区（后者会产生明显故障）。**这正是需要用探针判定的**，不能仅凭静态推断断言必然出错。

---

## ③ 真机验证需求（探针草案）

平台无 log/stdout，唯二信道是 `pr` 与 `time`（侧信道标定 `t_step = 3.64 ns/步`，证据 `versions/vA2-probe-r12-20261014/`）。以下探针均**只依赖这两个信道**，且照第14轮经验应做到 **pr 逐位不变（零判分代价）**。

### 探针 P2-A：`GetBlockIdx()` / `GetBlockNum()` / `GetSubBlockNum()` 真机取值（★ 最高优先级）

**目的**：判定 `get_subblockdim()` 在真机 AIV 上是否为 2 —— 这是整个方向②成立与否的**唯一分叉点**。

**做法**：在 `n > 128` 段（该段当前直接 `return`、pr 恒为 0，改动不影响判分）加入一段**由实测值驱动的标量依赖链**，沿用第14轮已验证的 `acc = acc*0.999999f + 1.0f` 模式：

```
K = 3e6 * ( blkIdx + 2*blkNum + 2*sbn + 8*taskRation )   // 系数取互质/幂次，便于反解
```
每个执行体算出的 `K` 不同 ⇒ 该 tc 的 `time` 是多核的合成值。为避免「求和不可反解」，**改为单变量逐位编码**（第14轮 v5 的手法，已验证可行）：

```
K = 6e6 * (1 + bit0 + 2*bit1 + 4*bit2)   每 bit 对应一个真/假命题
bit0 = (GetTaskRation() >= 2)             // 真机 AIV 是否 1:2
bit1 = (GetTaskRation() == 1)             // 若 KERNEL_TYPE_AIV_ONLY 使其为 1
bit2 = (GetBlockIdx() >= GetBlockNum())   // 本执行体是否落在 host 申请片数之外
```

**判据**：读 `n>128` 用例的 `time`，用第14轮标定式 `code = round(Δt / (6e6 × t_step) - 1)`（`t_step = 3.64 ns`）反解四位编码。
- `code = 4`（bit2=1，taskRation=2）⇒ **越界成立，方向②确认**，A2 的 GM 路径必须改。
- `code` 中 taskRation 相关位为 0 ⇒ 该假设被证伪，转方向③。

**预期 Δt**：`6e6 × 3.64 ns ≈ 21.8 ms`/bit，与第14轮 v5 完全同量级（已实测可分辨）。
**预期 Δpr**：0（该段当前 pr 恒 0，探针不改判分路径）。
**⚠ 注意**：`bit2` 依赖「判决执行体自身」——不同执行体取值可能不同，导致 `K` 在核间不一致、总时间不可反解。**必须改成「全核一致的聚合编码」**：先在 kernel 内把 `blkIdx >= blkNum` 的存在性归约成一个 0/1（例如 `if (blkIdx >= blkNum) K += 3e6;`），使**每个越界体各自多跑 3e6 步**，总增量 = `(越界体数) × 3e6 × t_step`。再与已知的 `blockDim` 联立反解越界体数。这样编码是**可加**的，不依赖单核归属。

### 探针 P2-B：写后读校验（直接验证「同片是否被两个核写」）

**目的**：不依赖任何 API 语义假设，直接观测切片是否被并发写坏。

**做法**（放在 `n>50` 的 GM 路径，`M1DSolve2` 之前）：
1. 每个体把自己那片的**头 8 个 float** 写成一个**自身可识别**的签名（例如 `blkIdx` 的 f32 位模式 `as_float(0x3F800000 | blkIdx)`），再 `AscendC::SyncAll()`（或充分延时）后回读；
2. 回读值与写入值不符 ⇒ **该片被别的执行体踩过**（竞态实证）；
3. 同时记录 `blkIdx` 是否 ≥ host 申请片数（越界实证）。

**判据**：把「不符片数」与「越界体数」各自编码进 `K`（同上，可加编码）⇒ 从 `time` 反解。
**预期 Δpr**：0（只在 `n>50` 段前插桩，不改数值路径）。
**说明**：任务书问「同一片 GM 是否会被两个核写」——**由 2.2/2.5 的算术看，`blkIdx` 在真机上是唯一的（`2*block_idx+subblockid` 一一映射），所以「同片双写」不成立；真正的问题是「写到自己不该写的片/越界区」**。P2-B 的能量在于它同时能证伪我这个结论（若真出现同片不符，则 `blkIdx` 唯一性假设也被推翻）。

### 探针 P2-C：切片越界的直接判据（最省事）

若 P2-A 的 `bit2` 已确认越界，**最小修复**是把 host 的申请量改为按 AIV 索引域上界计算：

```cpp
const size_t aivSlots = static_cast<size_t>(num_cores_aiv) * 2;   // 或 GetTaskRation() 语义等价
currentWorkspace[0] = aivSlots * perCore;
```
或把 kernel 改为 `blkIdx / GetTaskRation()` 归一到 `[0, blockDim)`。

**预期 Δpr**：**这是本方向一个重要的可证伪预测**——越界只对 `blkIdx < batch` 的体实际发生（`blkIdx >= batch` 的体不进循环）。因此：

- **tc1/tc7（n≈128，batch 小或无 batch）**：多数执行体满足 `blkIdx < batch` ⇒ **受影响面大** ⇒ 修复后 pr 应**显著上升**（当前 0.9336/0.9453）。
- **tc4/tc10（若任务书口径成立，带较大 batch）**：`blkIdx ∈ [48,96)` 中只有 `blkIdx < batch` 的那部分越界，受影响面小 ⇒ 修复后 pr **小幅上升或不升**（当前 0.9801/0.9804）。

⇒ **预测的「修复收益排序」= tc1/tc7 明显 > tc4/tc10**。观测到的失配率恰好是 **6.64%/5.47%（tc1/tc7）远大于 1.99%/1.96%（tc4/tc10）**，与该预测**方向一致**——但如上文更正所述，若 tc4/tc10 实为 n≤50，这份一致性就是巧合，不能作为证据。**故本条只作为弱旁证，须与 P2-A 的硬判定同时看。**

---

## ④ 不确定性

1. **★ 最大的不确定性：真机 `get_subblockdim()` 的取值**。若 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`（kernel L2463）使真机按 AIV-only 调度、`get_subblockdim()` 返回 1，则 `blkIdx ∈ [0,48)` 与申请量一致，**越界不成立，本方向的结论作废**。我已证伪不了这一点——**只能靠 P2-A 的真机探针判定**。这是本报告所有推论的单点依赖，必须最先验证。
2. 我**没有**真机执行权，无法确认 910B 上 `GetCoreNumAiv()` 实际返回值（推断为 48，依据 `docs/调研-AscendC工程范式.md:1049` 的 `vector_core_cnt=48`；若平台实际返回 24 则越界倍数变化但性质不变）。
3. 越界写的**后果**未经真机确认。它可能落在未映射区（→ 故障，pr=0）或别的 buffer（→ 隐性数据破坏）。我无法从静态分析判定平台的实际内存布局，**故本报告只断言「越界寻址存在」，不断言「必然导致观测到的 pr 失配」**。
4. 本方向的机制**不能解释 tc[2][5][8][11] = 0**：那四个用例是 `n>128` 走保护 `return`、输出为空所致（kernel L2491-2493），与 GM 分片无关。
5. 仿真桩与真机的差异**不止 blockDim**：还有 `ASCEND_IS_AIV` 在仿真下是运行期 `g_coreType` 比较（`sys_macros.h:67`）、真机是 `constexpr`（`:79`），意味着仿真能跑的「执行体分支」在真机可能被编译期直接消掉。任何依赖运行期 coreType 判别的写法都不可移植。
6. 探针 P2-A 的可加编码设计我**未在真机验证过**（第14轮 v3/v4/v5 证明的是「单链常数 K」可反解，多核可加编码尚属未验证假设）。若平台 `time` 是多核最大值而非总和，可加性不成立，需要改回「单核确定路径」的设计。

---

## 附：与任务书核心问题的逐条对答

| 任务书问题 | 结论 |
|---|---|
| 真机多 AIV 是否可能写冲突/顺序不一致，而 CPU 仿真看不见？ | **是——但具体机制不是「同片双写」，而是「切片下标越出 host 申请范围」**。A2 的守卫②（`blkIdx>=blkNum`）只在仿真编译，恰好抵消仿真的 `blkIdx` 翻倍，使仿真自洽；真机无此守卫，`blkIdx ∈ [0,96)` 而只申请 48 片。 |
| `GetSubBlockNum()<=1` 判据用条件编译隔离，真机 `g_taskRation`/subblock 语义若不同，同一片 GM 是否被两核写？ | **不会被两核写**（真机 `blkIdx` 一一映射），但**会被写到申请范围外**。条件编译隔离本身放大了风险：它把唯一的越界守卫从真机构建中删掉了。 |
| 切片是否严格互不重叠（奇数 n、batch>1、blkNum≠实际核数）？ | 切片基址等距 `wsSlots×2`，**互不重叠**（n 的奇偶无关）。但 `batchStart=blkIdx ∈ [0,96)` 而 `batchStride=blkNum=48` ⇒ `blkIdx>=batch` 的体不进循环，故越界只在 `blkIdx<batch` 时实际发生。 |
| host 申请的 workspace 总量 ≥ 所有核切片总需求（n=128 时 48 核 × 每核多少）？ | **不满足**。每核 `2×(6×128²+12×128+128)×4 = 799744 B`（0.763 MiB）；48 片 = 36.61 MiB，而真机索引域需 96 片 = 73.22 MiB，**缺 36.61 MiB**。 |

## 附：复现命令

```bash
cd /home/wzh/go/cannjudge/eigh
set +u; source /home/wzh/go/ascend/cann/set_env.sh; set -u
A=$ASCEND_HOME_PATH; OUT=$PWD/work/dsh-r14/probe/build; mkdir -p $OUT
INC="-I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp -I$A/compiler/tikcpp/tikcfw \
-I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface -I$A/asc/include \
-I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0 \
-DC_DT_FLOAT=0 -DC_DT_BF16=27"
LIBDIRS="-L$A/tools/tikicpulib/lib64/Ascend910B1 -L$A/tools/tikicpulib/lib64 -L$A/lib64"
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64"
LIBS="-Wl,--no-as-needed -lascendc_acl_stub -lpem_davinci -lcpudebug_cceprint -lcpudebug_npuchk \
-lcpudebug_stubreg -lcpudebug -lc_sec -lstdc++ -lruntime -lregister -lerror_manager -lprofapi \
-lge_common_base -lunified_dlog -lmmpa -ldl -lascend_dump -ltiling_api -lplatform -lpthread"

# 2.3 执行体模型
g++ -std=c++17 $INC $DEF -O2 -c work/dsh-r14/probe/subblock_probe.cpp -o $OUT/p.o
g++ -std=c++17 $INC $DEF -O2 -c work/dsh-r14/probe/subblock_main.cpp  -o $OUT/pm.o
g++ -std=c++17 $LIBDIRS -Wl,-rpath,$RP $OUT/pm.o $OUT/p.o -o $OUT/probeapp  $LIBS
$OUT/probeapp 1 ; $OUT/probeapp 2 ; $OUT/probeapp 4

# 2.5 分片冲突/越界
g++ -std=c++17 $INC $DEF -O2 -c work/dsh-r14/probe/collision_demo.cpp -o $OUT/c.o
g++ -std=c++17 $INC $DEF -O2 -c work/dsh-r14/probe/collision_main.cpp -o $OUT/cm.o
g++ -std=c++17 $LIBDIRS -Wl,-rpath,$RP $OUT/cm.o $OUT/c.o -o $OUT/collideapp $LIBS
$OUT/collideapp 1 1 128 ; $OUT/collideapp 2 2 128
```
