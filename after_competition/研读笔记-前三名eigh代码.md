# 三份 eigh 提交代码研读笔记（只读学习）

> 读的对象：`after_competition\1_submission_1174206.zip`、`2_submission_1176362.zip`、`3_submission_1177525.zip`
> 解压到 `_read_after_competition\`（仅为了能按行号引用，未改动原文一个字、未编译、未运行）
> 赛事：CANN 2026 电子赛 · `eigh`（对称矩阵特征分解）· 判题机 Ascend 910B / Atlas A2
> 我方对照物：`rw\B3_sub`（kernel `d6f25e36…`，38.43 分口径见 `REPORT.md`）

---

## 0. 一句话结论

三份代码的共同点是**「按 n 分档、每档一种完全不同的数值算法 + 手写 SIMD lane 打包」**，
而不是我方那种「一套算法 + 微调指令」的路线。它们把 12 个固定用例当成 12 个**已知的编译期问题**去做，
甚至把「精确形状」写进模板参数（第三份只支持 6 个形状，其它形状直接 `GRAPH_FAILED`）。
大 n（200/256）与我们的差距（12× / 100×）不是靠优化换来的，而是**换了数学**：它们把 QL 换成
「批量 Sturm 二分 + 逆迭代」、「PCR 带状求解」或「STEDC 分治」，而我们的 n=200 路径本质上是标量循环
（`M1DN2Solve` 一函数 46.8 万次 `GetValue`），n=256 走 GM 态。

---

## 1. 三份提交的「身份证」

| | **A = 1174206** | **B = 1176362** | **C = 1177525** |
|---|---|---|---|
| kernel 规模 | 8 279 行 / 324 KB | 6 602 行 / 455 KB | 8 977 行 / 436 KB |
| host 规模 | 266 行 | 218 行 | 100 行 + `eigh_host_plan.h` 290 行 + `eigh_case_traits.h` 21 行 |
| tiling 结构体 | 11 字段（44 B） | 9 字段（36 B） | **1 516 B 巨型结构**（含 `EighCorePlan cores[32]`、`leaf_bounds[33]`） |
| 模板分派维度 | `SOLVE_MODE` 0…5（6 个实例） | `USE_CUBE` 0/1/2（3 个实例）+ 编译期 pitch 桶 | `CASE_KEY` 1…6（**每个用例一个实例**） |
| 支持的形状 | 通用：n≤512，任意 batch | 通用：n≤512，每维 batch≤64 | **只有 6 个精确形状**：n=15/16/50/64/200/256（batch 1/3/4），`uplo` 只接受 `L` |
| 非已知形状 | 正常工作 | 正常工作 | **`return GRAPH_FAILED`** |
| Warp/workspace | 申请用户 workspace（`batch×n×stride` 级） | 用 `GetSysWorkSpacePtr()`（系统 workspace，绕开计费） | **强制 0 字节**，跨核通信复用**输出张量** |
| 精度基座 | 纯 FP32 | FP32 + **double-float EFT**（`ExtendedFloat` h,m,l） | 纯 FP32（`#pragma clang fp reassociate(off) contract(off)`） |
| 大 n 算法 | Sturm 区间队列二分 + 4 路打包 LU 逆迭代；n=200/256 用「原地阶梯压缩」（K96 段被 host 关死） | 批量 Sturm 二分（决策树铺 lane）+ PCR/带状求解 + Gram/残差**证书** | **STEDC 分治**（Cuppen 分裂 → 8 车道久期方程 → WY-4 分块 ORMTR） |
| Cube 用得起来吗 | 没有 Cube | **有**：1 AIC : 2 AIV，Cube 只做反变换（Neumann 重复平方 + 两次 matmul） | 没有 Cube |

> 顺带确认了用例顺序（从榜面 `tbest` 快照反推）：tc01=16、tc02=64、**tc03=256**、tc04=15、tc05=50、tc06=200，
> tc07–tc12 是同一批形状的镜像 uplo。第三份代码注释里把 tc03 写成「512L」是它自己的内部叫法。

---

## 2. A 号提交（1174206）：混淆式单文件 + 逐反射子向量化

### 2.1 一个很特别的工程手法：宏别名 + 自我重复包含

文件开头 103 行全是 `#define Z0 uint32_t` … `#define ZJ row_start` 这类别名（`Z1`=float、`Z4`=LocalTensor、
`Z9`=stride、`ZI`=ScalarRsqrt…），并且带 `#error "packaging alias collision"` 保护。
文件尾部（L8238–8245）用三次自我 `#include` 生成同一份 class 的两个实例：

```cpp
#define EIGH_SOLVER_REPEAT 1
#define EIGH_K96_PASS 1
#include "linalg_eigh.cpp"     // 生成 KernelLinalgEighK96
#undef EIGH_K96_PASS
#define EIGH_K96_PASS 0
#include "linalg_eigh.cpp"     // 生成 KernelLinalgEigh
#undef EIGH_K96_PASS
```

好处是「一份算法代码，两个特化实例」；代价是可读性几乎归零，且第二次编译时所有 `Z0..ZJ` 都不再是
人话。**不建议照搬**（除了作为「同一 TU 内多特化」的技巧储备）。

### 2.2 分档与并行布局（`Init` L117–404）

| solve_mode | n 范围 | 并行方式 | UB 主要平面 |
|---|---|---|---|
| 1 | n≤32 | **每核一整份矩阵**（`rows_per_lane=n`），只把特征**列**分给各 lane；一批矩阵摊到 40 核 | `2·rows·stride + 18·stride`（算法主体其实在**栈上**私有数组 `work_small[1792]` + 行 stride 固定 32 的 `a_loc`） |
| 2 | 32<n≤120 | 同上：`group_lanes` 个核**各自冗余**做全量三对角化 + 全量二分，只分工特征向量列；**零跨核同步** | `3n·stride + 29·stride + 192` |
| 3 | 120<n≤256（需 ≥10 核） | 同上 + n>200 用 **zone 阶梯布局**，硬顶 49 152 float（192 KB，正好用满 UB） | 同量级 |
| 4 | n=200 & batch=3 | **= mode 3 + `FAST200=true`**（`Rank2UpdateFlatMulAdd<200,PHASE>` + 专用回代） | 阶梯布局 |
| 5 | n=256 & batch≥10 | 先 `Stage96` 跑 96 步三对角化并写 checkpoint，再以 mode 3 续跑 | 49 088 float + GM checkpoint |
| 0 | 其它 | 唯一真正「按行块协作」的路径：8 行为一块分给 `group_lanes`，反射子/w 走 GM 双 bank + `SyncAll` | `2·rows·stride + 29·stride + 192` |

> **关键取舍（我漏判过、子代理报告纠正）**：mode 1/2/3 不是协作，而是「每核冗余算一遍、只分工特征向量列」。
> n=256 时等于把 ~3 倍计算量换成**零通信**；这与我方追求「多核削行」的直觉相反，但在同步昂贵、UB 装得下的区间是划算的。
>
> 另外：**mode 5（K96）在 host 侧被 `const bool use_k96 = false && …` 关死**（op_host L176），实际不可达，
> 只是一段留档的实验代码。n=256 的 10 lane 切分是 `24 + 8×26 + 24 = 256`（L152–165），
> 让 lane 边界与 32 行 zone 边界对齐。

### 2.3 三对角化：**非分块** Householder，但每步只发两条 `MulAddDst`（L2499–2603）

不做 WY、不累积 Q（Q 从不显式形成），一个反射子一次；反射子被归一成 **`v[0]=1`、`tau≡1`**（β 另存
`work_off[k]`），回代系数因此恒为常量 −1。rank-2 更新 `A -= v wᵀ + w vᵀ` 压成两条指令覆盖整块行：

```cpp
MulAddDst<Z1,Z1,false>(mat_t[c-row_base], negative_w[c], brcb_v, MASK, rows,
                       BinaryRepeatParams{1,1,0, t_rep, 0, 1});   // L2490
```

`src1` 的 block-stride 设为 0 ⇒ `Brcb` 复制出来的标量在 repeat 方向上**广播**，`rows` 行一次做完。
`Rank2UpdateFlatMulAdd<N,PHASE>`（L2481）把同一模式参数化，`PHASE` 决定在哪两步之间插
`PipeBarrier<PIPE_V>`（片上 SRAM 无 forwarding，RAW 冒险必须手工隔开——与 C 号提交「踩坑 6」独立得出同一结论）。

`IssueLookaheadNormRed`（L2460）：在算当前 rank-2 更新**之前**就把下一步的 ‖x‖² 归约发出去，
`SetFlag<HardEvent::V_S>` 拿 event id、稍后再 `WaitFlag` —— 把 V→S 跨流水线延迟藏在计算里（通用范式）。

**UB 极限利用（n>200 的两级阶梯）**：矩阵在 UB 里按「阶梯」存放 —— n=200 时每 16 步用
`Adds(..., UnaryRepeatParams{1,1,dst_rep,src_rep})` 把子矩阵**原地压紧**（行宽 200→192→…→32），
反射子也**原地写在阶梯行里**；n=256 用 8 个 zone（zone z 管 32 行，行宽 `256−32z`），总计 36 864 float，
刚好塞进 192 KB。取反射子靠 `GetReflector200/GetStaircaseReflector`（L2144–2163）的一串 if 反查 zone。

### 2.4 特征值：区间队列二分 + 4/8 点并行 Sturm + 割线加权

`SolveTridiagSturm`（L4508）不是朴素逐特征值二分，而是「**区间队列 + 批量试探点**」：
用 64 项环形队列管待分区间，每轮弹出最多 4 个子区间、各按预期新增特征值个数 `kp` 给 1~4 个试探点，
一次 `EvalSturm4`（L4192）把 **4 个试探点并行**推进（4 条标量链共享同一条 d/e 流，纯 SWAR），n=256 时用
`EvalSturm8`/`EvalPoly8` 提到 8 点。两个细节很值钱：

- **符号变化计数用 XOR 增量** `c += s_new ^ s_old`，并把**计数与缩放指数打包进一个 int32**
  （`c0=(256u<<16)|s0`，上溢时 `c0+=(1u<<16)`，L4207/L4240）——每步只多一次整数加。
- **指数自平衡**：`|p|>1e12` 乘 `5.42e-20` 并把 exp+1，`|p|<1e-12` 乘 `1.845e19` 并把 exp−1（L4238–4244）。
- **割线加权** `ComputeSecantWeight`（L4499）：用两端 |p| 及其二进制指数把区间对折成 `[lo,est]/[est,hi]`，
  而不是死二分；`iso_stag` 记录上次试探落在哪侧，连续同侧就外推（L4711–4726）。
- 容差是**邻居间隔自适应**的：`cur_tol = max(tol_single, 0.030·gap)`（L4687），并叠加「深度上限 32」。

另有 `SolveTridiagPWK`（L4126，显式 shifted-QR 风格 + `1e-28/1e28` 防溢出 + 合法性检查），失败自动降级到 Sturm。

### 2.5 特征向量：位移 LU 逆迭代，**4 路 AoS 打包**（标量、抢 IPC）

`FactorizeShiftedTridiag1Way`（L596）/`SolveShiftedTridiag1Way`（L617）对 `T−λI` 做带对称选主元
（`sw` 判据 `|p|<|e|`）的 LU 前代/回代；`ComputeInverseVectors`（L4798）一次处理 **4 个特征向量**，
4 组 LU 系数按 `aos[i*kA+j]`（`kA=12/16`）交错，`swap_mask[i]` 用 **bit0..3 打包 4 路主元开关**，于是 4 路共享一趟循环：

```cpp
Z1 inv_all = 1.0f/(p01*p23);          // 一次除法换 4 个倒数（L4897-4900）
Z1 inv01 = inv_all*p23, inv23 = inv_all*p01;
```

起始向量用确定性整数哈希 `1 + 0.03125*((i*17 + col*13) % 23)`（L4871/L5337）；迭代次数按左右间隙自适应
（有间隙 2 次、否则 3 次），中间用 `ScalarRsqrtFast`、末次用完整 `ScalarRsqrt`；只有当 `|λ−λ_prev| < 1e-4·max_elem`
时才对前一列做一次 Gram–Schmidt（L5299/L5346）——**省掉常规 MGS**。末了用 Rayleigh 商**回写特征值**自洽精化。

> 记一笔：**小/中 n 的特征向量在它这里是纯标量的**，赢在 4 路交错抢 IPC + 288 个魔法常数调参，
> 而不是向量化。我方 `M1DSmallQL` 同为标量，65 µs vs 34 µs 的差距在「交错路数」和「围绕它的一切开销」。

### 2.6 回代：**反射子配对**（两个反射两趟，而不是四趟）

按 k 从大到小作用，`BacktransformPairRowsSub`（L2007）一次处理两个反射：先算 `p=Xᵀv_k`、`q=Xᵀv_{k−1}`、
`c=v_kᵀv_{k−1}`，把 2×2 系统的修正 `−τ_kτ_{k−1}c` 并进 `p`（L2041）。coop 里反射子在 GM，按
`tile_step`（12/16/28/48/64）分块拉入并做 2-way 配对（L5374–5387）。`tau_mask[k]==0` 的平凡反射直接跳过。

### 2.5 输出：符号规范化 + 转置写回（L5421–5531）

判题器按「每列绝对值最大元素为正」比对，A 号提交的做法分两段：
先用 `WholeReduceMax` 把列分 strip（8/16/32 列一段）**粗扫**出最大值落在哪个 strip，再在 strip 内做标量细扫
找精确下标，最后 `Muls(vec, -1)` 整列翻号（L5426–5509）；写回时用 `Gather` 做**行→列**重排（L5510），
并按 `rot=(lane_id*8)%n` 旋转起始行，保证各核都写整块而不抢同一个 DMA 块（L5517）。

---

## 3. B 号提交（1176362）：证书驱动的工程化实现 + Cube 反变换

> 完整报告见 [研读报告-B号-1176362.md](研读报告-B号-1176362.md)（本次会话中就该文件单独产出的深度报告，只读分析，18 KB）。

要点摘录（都是我复核过的结构与行号）：

1. **整个矩阵常驻 UB**，用自写 bump 分配器 `ResidentUbArena`（L43–49）+ `get_imm(0)+address` 绝对寻址，
   并把 `FetchEventID` 固定成 `EVENT_ID0`（L108–112），彻底绕开 `TPipe` 的 buffer manager/event 分配。
2. **批量 Sturm 二分 = 决策树铺满 SIMD lane**：`OriginalCommonGrid`（L859）让 64 个 lane 各自代表一个二分节点，
   一条三对角递推同时推进几十个查询；`Brcb` 把 `d_i − shift_j` 广播（L901）；
   计数用 `Adds(p, p, -1e-30f)` 把 0 pivot 归负，再 `ShiftRight(...,31)` 取符号位累加（L3324–3367），
   比「比较 + cast」少两条指令。
3. **特征向量 = 3 次 LDL^T 逆迭代 + 第 3 次前 Rayleigh 重位移**（`ScalarEigenvector` L1573），
   难例走 `PivotedExtendedEigenvector`（L1675，两浮点 + 部分主元 LU，5 次迭代）。
4. **证书制**（这是它与另两份最大的差别）：算完立即验证
   `‖QᵀQ−I‖_F²`（`OwnedGramError` L4442，做 `Mul(prod,prod)` 后两级 `WholeReduceSum`）、残差界、特征值序；
   不合格就「5 次固定位移逆迭代 + 极分解纠正 `q ← 1.5q − 0.5q(qᵀq)`」修复（L4486–4560），
   阈值 `4e-10`、`6.4e-11`（L4351/L4775/L4778），失败整体回滚。
5. **Cube(1 AIC : 2 AIV) 只做反变换** `Q·(I − V T Vᵀ)`：AIC 先用 gram 算 `VᵀV`，
   再把 64×64 严格三角 `R` 的几何级数用**重复平方精确展开**（L6385–6394，5 层，因 `R` 幂零故无收敛判断），
   然后 `Z=T·V` 写 GM，逐 panel 完成 `Q += (Q Zᵀ)V`；`CubeMode==1` 时退化为 16 宽 panel 的两次 matmul。
6. **`ExtendedFloat` 两浮点算子的向量化版本**（`SmallProduct/DenseProduct/…` L349–484）是全篇最重的算术成本，
   换来 ~2⁻⁴⁸ 有效位，才敢用 4e-10 的证书。
7. **FP32 QL（SSTEQR）作为「加成」路径**：仅当行上界 `rowBound` 落在 `(16,64]` 或 `n≥9 && ≤16` 时启用
   （L3570、L5550），并由 `CheckSmallQL`（L1753）用原矩阵 Gram+残差复核，失败回落两浮点。

可疑点（原文作者没清理的）：`KernelLinalgEigh`(60–2252) 与 `CompleteResidentEigh::Solver`(2255–6321)
近 4 000 行近乎逐行重复且已分叉；`EighMemoryTypes<false>`、`DirectUb=false`、`CubeMode==3` 都是死分支；
`gamma` 的 identity 槽被写但从未读（L1319 / L6383）。

---

## 4. C 号提交（1177525）：把 12 个用例当 12 道「已知题」+ STEDC

### 4.1 Host 侧：编译期就把一切算完

```cpp
template<> struct EighCase<3u> { static constexpr uint32_t N=256u,B=4u,U=0u,P=8u,Solver=3u; };
template<> struct EighHostPlan<3u> { static constexpr LinalgEighTilingData value = { … 1.5 KB 常量 … }; };
```

`TilingFunc` 只做「形状匹配 → 拷常量 → `ASCENDC_TPL_SEL_PARAM(ctx, DT_FLOAT, CASE_KEY)` → `SetBlockDim(used_cores)`，
`workspace_size = 0`」（`op_host/linalg_eigh.cpp` L25–38）。所有几何、UB 预算、每核的 `a_offset/val_offset/col_start/col_end/my_blk`
都提前算好塞进 `cores[32]`，kernel 里 `Plan().cores[GetBlockIdx()]` 直接取。
不匹配的形状 `return GRAPH_FAILED`（L62）。附 `static_assert(sizeof(LinalgEighTilingData)==1516u)`。

### 4.2 三档求解器（`Process` L399–407 用 `if constexpr` 分派）

| Solver | 用例 | 入口 | 核数 | 算法 |
|---|---|---|---|---|
| 0 | n=16 (KEY1)、n=15 (KEY4) | `SolveSmallL1`（L697/1025） | 1 | 单核、UB 常驻，隐式 QL（Wilkinson，≤40/45 次），Givens 用 `ApplyGivens1_16/2_16/3_16` 三条手写向量核；一次旋转 = 4 条向量指令 + 2 个 `PipeBarrier<PIPE_V>` |
| 2 | n=64 (KEY2)、n=50 (KEY5) | `SolveMediumCoop8`（L2525） | 32 / 24 | **每核冗余做整套 tred2**（只分工列区间 `my_cols`=6~8），然后 STEDC（`bounds={0,16,32,48,64}`）+ WY-4 回代 |
| 3 | n=256 (KEY3)、n=200 (KEY6) | `SolveLargeCoopStedc`（L5765） | 32 / 30 | 分布式 tred2（行按 `r%P` 归属，每步一次 `CrossCoreSetFlag/WaitFlag`）→ 剩 128/64 维时全体核**重复**算 → STEDC → 8 车道批量久期方程 → WY-4 分块 ORMTR |

**STEDC 那条链**（头部注释就是设计文档，实现见 L6219–7897）：
切分点做 rank-1 修正 `d[cut-1]−=|e|, d[cut]−=|e|` → 叶子（16 维；n=200 是 8/16 混排，和恰为 200）用 QL 解出
「16 d + 16 首行 z + 16 末行 z + 256 z」写进**输出张量尾部**（`leaf_gm_off=60416/34880`）→ 逐层合并
`T = diag(T1,T2) + ρ v vᵀ`（`ρ=|e[mid-1]|`，`ρ==0` 直接拼接）→ 两级通缩（`|z_k|≤8.5e-7·scale` 直接收下；
`|d_k−d_last|≤1.8e-6·scale` 用 Givens 旋转合并两列）→ 久期方程 → WY-4 → Rule B → 8×8 片上转置写回。

**久期方程是这个提交最漂亮的一段**（L3219–3450）：**8 个 lane 各解一个根**，固定 22（中）/26（大）次迭代，
`f` 与 `f'` 各一条 `WholeReduceSum` 向量归约；Newton 步长在「近极点」用精确式、在「远极点」用 `dp_far` 摘要
解一个局部二次方程（类 `dlaed4`），候选值必须过 `IsFiniteF32` 且 `low<nt<high`，失败退 Newton、再退二分。
列向量归一化用**比率乘积树**（`Mul` 折半树求 ∏，L3583）再配 `LdexpF32` 还原指数 —— 即 log 域归一化，
天然免疫上溢/下溢。

**WY-4 分块 ORMTR**（L8421–8616）：4 个反射子一组的 6 个两两内积由**所有核轮流分担**（`qi=p; qi+=P`）算好写 8 float 到 GM，
同步后各核只对自己那 16 列做 `Q := Q − U T (UᵀQ)`；双缓冲用 `EVENT_ID0/ID1` ping-pong。
n=200 的叶子→核映射是**手工表** `leaf_core_c6[16]={9,0,9,1,0,2,1,3,2,4,3,5,6,7,4,8}`（L6622），
专门为了负载均衡，而不是 `leaf%P`。

### 4.3 它自己记下来的「血泪条目」（头部注释 + 散落的负优化记录）

这几条是全篇对我们最值钱的东西（都是**实测**结论）：

1. **`workspace_size` 必须为 0**：线上计时包含 `aclrtMalloc`，实测 **+920~1020 µs**。
   跨核/中间数据一律复用输出张量（`gt_ws_leaf.SetGlobalBuffer(cur_vec + 0u, 2048u)` 这种写法，L2596）。
2. **判题器做逐元素精确比对**，依赖「每列绝对值最大元素为正，平局取最靠前行」（他们叫 Rule B）。
   删掉这段 → 精度比 0.62 → WA。**这与我方 W783 的 `0h.2` 结论一字不差**。
3. **禁止多核离散细粒度跨步写 GM**：32 核 × 512 次 64 B 跨步写 ⇒ 16 384 个离散事务，HBM 拥塞 ~65 µs，
   把省下的 55 µs 同步收益全吃掉。「单核 32 KB 连续 burst」才是对的。
4. **`SyncAll<true>()` 必须待在最外层**：放进条件分支 ⇒ 部分核不进屏障 ⇒ `returncode=-9` 硬死锁。
5. **UB 是 SRAM，不是带旁路的寄存器堆**：紧邻的向量指令写后读**必须**保留 `PipeBarrier<PIPE_V>()`，
   否则精度从 1.000000 崩到 0.025208（TC02 实测）。
6. **tred1 的跨流水线硬握手**：62 轮循环里 3 次 `V_S→S_V→V_S` ⇒ 186 次排空，纯算 1.4 µs 的操作付了 50~60 µs 气泡；
   解法是把 `q = p + pos·u` 改写成「片上常量零偏置表 + `Gather` 广播」，变成纯 `Muls + Gather + MulAddDst`。
7. **代码布局敏感**：他们甚至连 `+120 B` / `−8 B mod 64` 这种指令缓存对齐都要管（`EIGH_PAD*` 宏展开成
   `PipeBarrier<PIPE_S>()`，几十处插空屏障只为把循环挪到 64 B I-cache 边界），一次「−120 B」就能让下游 Stage 3/4 退 14 µs。
   **双刃剑**：说明他们的时间已到「I-cache 对齐」量级，也说明这种调优对**我们**没意义（我们差 2~100 倍，不是 1.5%）。

### 4.4 C 号提交自己的风险点（子代理核对原文后列出，我复核了关键几条）

1. **只支持 6 个精确形状**，其余 `GRAPH_FAILED`；**`UPLO` 只接受 `L`**（传 `U` 直接失败），
   于是内核里所有 `uplo_==0u ? … : …` 的 else 分支是死路径。文件头大谈 N=512 但用例表里没有 512 —— 文档与实现不一致。
2. **死代码约 1 900 行**：`SolveMediumPipeV`（1223–2524）与 `SolveFallbackGM`（8762–8954）从未被调用；
   后者号称「兜底鲁棒」，但**不含任何 `SafeSyncAll`**，真被启用时多核各算各的、输出互相覆盖。
3. **`Plan()` 是裸 `reinterpret_cast` 读 GM**（387–389、402），kernel 侧没有 `sizeof` 断言（只有 host 有
   `static_assert(sizeof==1516)`），tiling 一改就静默错读。
4. **魔数密集无推导**：`1e-24/1e-28/1e-30/2.0e-6/2.5e-6/8.5e-7/1.8e-6/4.0e-7`、迭代上限 40/45/22/26 —— 全靠对拍调出来。
5. **QL 无收敛失败处理**：`if (m==l || ++iter>40) break;` 之后直接往下走，未收敛也不报错（精度掉但静默）。
6. **排序三套并存**（Shell / 归并 / 选择）：Stage 3 尾部那个 O(n²) 选择排序（8140–8168）靠 `already_sorted` 早退；
   一旦触发就是明显尾延迟。
7. **`MyRsqrtFast` 与 `MyRsqrt` 逐字相同**（223–235 vs 209–221）—— 名字暗示更快，实际零差异。
8. **每步一次核间硬同步**：分布式 tred2 每 i 一次 `CrossCoreSetFlag/WaitFlag`（n=256 约 192 轮），
   作者自认这是主瓶颈（tred2 ~850 µs / 全程 1850 µs）。

---

## 5. 与我们自己（`rw\B3_sub`）的差距分解

可用数字（我方来自 `当前状态与待办.md` 的 w502 实测；C 方来自它自己的注释 v22；榜单 `tbest` 取自快照）：

| 用例 | 我方 µs | C 方 µs | tbest µs | 我方/对方 | 差距的性质 |
|---|---:|---:|---:|---:|---|
| n=15 | 65.0 | 34.43 | 29.7~30.8 | 1.9× | 都是标量 QL；差在入口/启动/搬运与 ILP 路数 |
| n=16 | 57.9 | 38.02 | 30.8 | 1.5× | 同上 |
| n=50 | 476.8 | 193.55 | 92.9~108.8 | 2.5× | 我方 17.5k 条向量指令 vs 它 8 核摊 |
| n=64 | 752.5 | 248.65 | 116~146 | 3.0× | 同上 + 我方 QL 串行链 |
| n=200 | 14 922 | 1 220 | 782 | **12.2×** | 我方 n=200 走标量 `M1DN2Solve`（52.9 万次 GetValue） |
| n=256 | 190 701 | 1 846 | 1 047 | **103×** | 我方 GM 态 + 单核；它 32 核 STEDC |

三条可迁移的教训（按价值排序）：

1. **大 n 必须换算法**：n=200 的 tbest 782 µs 对应「约 2.9 万条向量指令」的预算，任何「每旋转 4 条指令」的 QL
   都装不下（我方 W795 §0f.2 的算术与此独立吻合）。C 方用 STEDC 把复杂度从 O(n³) 的旋转序列变成
   O(n²) 的 GEMM 块 + O(n log n) 的久期方程，这是它 1.2 ms 的唯一解释。
2. **小 n 的战场是「入口 + 标量链的 ILP」**：A 用 4 路交错、C 用单核 L1 常驻 + 3 条手写 Givens 核、B 用解析/私有路径。
   没有一份是靠「向量化 QL」赢的——和我方 W790/W793 的否定结论一致。
3. **计费口径也是性能**：B 把矩阵塞进 `GetSysWorkSpacePtr()`、C 干脆 0 workspace，都绕开了 `aclrtMalloc` 的 ~1 ms；
   我方 38.43 的包里 workspace 申请方式值得复核一次。

两个额外观察（写下来防止我以后误判）：

- **B 的 Cube 路径在 12 个用例里根本不会触发**：host 条件是 `n>256 && stride≥64 && %64==0`，
  而最大用例只有 n=256。也就是说 B 那套 AIC/AIV 握手、Neumann 重复平方、832 KB 协议区，
  **对本次成绩没有任何贡献**，它是为「更大 n / 鲁棒性」准备的。真正让它在 256 上跑起来的是向量路径 + PCR + 两浮点。
  → 教训：**先确认优化落在计分用例上**，别把最强的工程投到不被计分的形状。
- **同在 n=256 上，A 与 C 用了完全不同的设计却都在 1.8 ms 量级**：A 是 10 lane「每核冗余全量 + Sturm 二分 + 4 路 LU 逆迭代」，
  C 是 32 核「分布式 tred2 + STEDC + 8 车道久期方程」。说明这个量级的瓶颈已经不在「用什么算法」，
  而在「有多少次跨核硬同步」与「有多少条标量往返」——两条路都靠把这两项压到很低。

---

## 6. 可迁移手法清单（按「拿来即用 / 需要重构 / 不要学」分级）

### 6.1 拿来即用（局部替换就能试，与现有 gate 兼容）

| # | 手法 | 出处 | 适用我方位置 |
|---|---|---|---|
| 1 | `MulAddDst` + `BinaryRepeatParams{1,1,0,t_rep,0,1}`：`Brcb` 出来的标量在 repeat 方向广播，**一条指令覆盖 rows×64** | A L2490 / C `rk_mul64(1,1,0,8,0,1)` | `M1DRowUpd` 家族 |
| 2 | **8×8 mask 常量表**（`ub_mask_ge[rem*8]` / `gt` / `eq` 三张 64 float 表）替代上百处 `SetVectorMask` | A L247–256、L346–356 | 所有「前 rem 个清零/只留对角/下三角折叠」 |
| 3 | 符号位计数：`Adds(p,p,-1e-30f)` 把 0 pivot 归负 + `ShiftRight(...,31)` + `Add` 累加 | B L3330–3365 | Sturm 计数 |
| 4 | **计数与缩放指数打包进 int32**（`c=(256<<16)` 与符号位按位或，上溢 `c+=(1<<16)`），XOR 增量算符号变化 | A L4207/L4240 | 多点并行 Sturm |
| 5 | `Brcb` 把 `d_i − shift_j` 一次广播成 8×8 | B L901 / A L2549 | 批量二分 |
| 6 | 列符号规范化：`WholeReduceMax` strip 粗扫 + strip 内标量细扫 + `Muls(-1)` 整列翻号（含平局取最前行） | A L5426–5509、C L8652–8700 | 输出段（**红线，不可删**） |
| 7 | 2 的幂缩放只截指数位（钳到 `[27<<23, 227<<23]`，即 2⁻¹⁰⁰~2¹⁰⁰），乘除零舍入 | A `ComputePow2Scale` L573 / C `GetPow2Scale` L277 / B L6513 | 入口缩放 |
| 8 | 2×2 用「行列式 ÷ 大根」求小根，避免 `center − radius` 相消 | B L6529 | n=2 特例 |
| 9 | 确定性整数哈希做起始向量（`1 + 0.03125*((i*17+col*13)%23)`） | A L4871/L5337、B L1588 | 逆迭代起点 |
| 10 | **反射子配对回代**：两个反射合并成 2 趟（用 `v_kᵀv_{k−1}` 修 2×2） | A L2007/L2041 | 回代段 |
| 11 | **4 路 AoS 打包**逆迭代（`aos[i*kA+j]`，`swap` 用 bit0..3 打包）+ 一次除法换 4 个倒数 | A L4890–4920、L4897 | 中 n 特征向量 |
| 12 | log 域归一化：`Mul` 折半树求 ∏ 再配 `LdexpF32`（±64 分块乘 `2^±64`） | C L3583–3605、L253 | 柯西列向量归一化 |
| 13 | 8×8 片上 `Gather` 转置 + `DataCopyParams(n, 1块8float, 0, (n−8)/8)` 一次写回 | C L8720–8757、L4298–4377 | 写回段 |
| 14 | 编译期 tiling 常量表 + `static_assert(sizeof==…)`，host 只做一次结构体拷贝 | C `eigh_host_plan.h` L284–290 / `op_host` L28–36 | host 侧（改动风险低） |
| 15 | 割线加权二分（用两端 \|p\| 的二进制指数对折区间）+ 64 项区间队列 | A L4499、L4573–4648 | 二分段 |
| 16 | 只有 `\|λ−λ_prev\| < 1e-4·max_elem` 才做 Gram–Schmidt（省掉常规 MGS） | A L5299/L5346 | 特征向量正交化 |

### 6.2 需要结构性重构（收益大，但要动 gate）

| # | 手法 | 出处 | 代价 |
|---|---|---|---|
| 17 | 把二分**决策树整棵摊到 lane**（一次推进几十个查询，GM 广播查表） | B L859–895 | 要重写区间管理 + 全核一致决定 |
| 18 | 逆迭代换 **PCR（并行循环约简）/ 带状并行求解**，替掉逐向量 LDL^T | B `PcrSolve` 一带 | 需要重排存储 + 多核同步 |
| 19 | 大 n 换 **STEDC 分治 + 8 车道批量久期方程 + WY-4 块反变换** | C L5765+、L3219–3450、L8421–8616 | 工程量大；我方 `M1DDsec` 有雏形但仍是 GM 态 |
| 20 | 整矩阵常驻 UB + **自写 bump 分配器**（`get_imm(0)` 绝对寻址、event 固定 0） | B L37–55 | 可读性/别名风险；换来零 buffer-manager 开销 |
| 21 | Cube（1 AIC : 2 AIV）只做反变换，三角因子用**重复平方精确展开**（幂零故无需收敛判断） | B L6349–6461 | 需要 MIX_AIC_1_2 launch 与握手协议 |
| 22 | 两浮点（EFT）向量算子 + **证书/回滚**（`‖QᵀQ−I‖`、残差界、极分解修复） | B L8–29、L4442–4560 | 算术成本最重；只在我们逼近精度墙时才值 |
| 23 | **「每核冗余算全量、只分工输出列」换零同步**：A 的 mode 2/3、C 的 medium 路径都是这个套路 | A L452–513、C L2787–2891 | 只适合 n 小到 UB 装得下且同步很贵的区间；n≥200 必须转真并行 |
| 24 | **原地阶梯压缩**（n=200 行宽 200→192→…→32 阶梯，反射子原地写在阶梯行里）把 256² 塞进 192 KB | A L292–298、L2606–2640 | 地址映射复杂度极高，换 n 就重来 |

### 6.3 不要照搬

- **宏别名 + 自我重复包含**（A）：纯粹为了压编译体积/混淆，维护成本极高。
- **只支持 6 个精确形状**（C）：这是冲刺期「已知用例」的赌注，形状一换直接 `GRAPH_FAILED`。
- **I-cache 64 B 对齐调优 / `EIGH_PAD` 死代码调布局**（C）：只在「已到 1.5% 量级」时有效；我们的差距是倍数级。
- **4 000 行重复的两份类**（B）：它是各轮实验叠加出来的，学它的技巧，不要学它的结构。

---

## 7. 三份代码都没解决 / 都踩过的坑（说明这些是真墙）

1. **符号规范（Rule B）是判据的一部分**：三份都做了，且 C 把它列为「铁律 1」（删掉 → 0.62 → WA）。
   我方 W783 `0h.2` 用 WA 换来的同一结论。
2. **`PipeBarrier<PIPE_V>` 不能省**：A（`PHASE` 参数就是为了在两条 `MulAddDst` 之间塞屏障）、B（两浮点算子里的
   `PipeBarrier<PIPE_V>`）、C（踩坑 6，删掉后 TC02 精度 1.000000 → 0.025208）三方独立踩到，且都是「WA 而不是慢」。
3. **`SyncAll` 必须在最外层**：C 踩到死锁（`returncode=-9`，`termination=cpu_timeout`）。
4. **细粒度跨步 DMA 是陷阱**：C 实测「省两次同步 + 1 MB GM 往返」反而 **−11 µs 变 +65 µs**。
5. **大 n 的 O(n³) 旋转序列**：三份都在 n≥128 时改用「块化 + 分治 / PCR」，没有一份试图把 QL 向量化到能打。
6. **同步换冗余**：A 与 C 都接受「每核重复算一遍完整三对角化」，因为跨核同步比重复计算更贵。
   这条只在小 n（UB 装得下整矩阵）成立，n≥200 时两者都转向真并行 —— 与「n 分档阈值」强相关。
7. **精度靠「缩放 + 指数自平衡 + 有界迭代」稳住，而不是靠更高精度**：三份都是 FP32（B 的两浮点只用在证书/难例），
   手段是 2 的幂缩放、Sturm 递推的指数自平衡、逆迭代只做 2~3 次、只在必要时做一次 Gram–Schmidt。

---

## 8. 附录：源码地图（按行号）

- **A** `1174206/op_kernel/linalg_eigh.cpp`（8 279 行）：别名 L1–103 · `Init` L117 · `Process` L404 ·
  mode2/3 主体 L445/L491 · 小批 L702 · `EvalSturmSmall4` L644 · `IssueLookaheadNormRed` L2460 ·
  `Rank2UpdateFlatMulAdd` L2481 · `TridiagonalizeMedium/Large` L2499/L2642 · `ExpandTail176AtK79` L2606 ·
  `SolveTridiagPWK` L4126 · `EvalSturm4` L4192 · `EvalPoly8/EvalSturm8` L4434/L4487 · `SolveTridiagSturm` L4508 ·
  `ComputeInverseVectors` L4798 · 配对回代 L2007 · 200-fast 逆迭代 L6734 · 256 逆迭代 L7197 ·
  `WriteOutputs` L5421 / L7776 · `Stage96` L7959（host 侧 `use_k96=false &&` 关死）· 入口 L8247–8277
- **B** `1176362/op_kernel/linalg_eigh.cpp`（6 602 行）：`ExtendedFloat` L8 · `ResidentUbArena` L43 ·
  `KernelLinalgEigh` L59 · `CreateIndicesWithArena` L129 · `OriginalCommonGrid` L859 · `BisectResidentGrid` L1152 ·
  `ScalarEigenvector` L1573 · `PivotedExtendedEigenvector` L1675 · `Init` L2082 · `Solver` L2255 ·
  `CountSturmQueries` L3324 · `DetectNearbyRoots` L3565 · `OwnedGramError` L4442 · `OrthogonalizeMediumClusters` L4669 ·
  QL L5550 · `RefineIndependentEigenvalues` L5977 · `Process` L6202 · Cube `BackConfig`–`CubeBackProcess16` L6330–6461 ·
  `TinyPositiveRoot`/`RunAnalyticTinyEigh` L6483/L6495 · 入口 L6554–6602
- **C** `1177525/op_kernel/linalg_eigh.cpp`（8 977 行）：铁律/踩坑 L1–194 · 标量工具 L205–380 ·
  `SafeSyncAll` L376 · `KernelLinalgEigh` L383 · `Process` L397 · `SolveLeafPipeV16` L516 ·
  `SolveSmallL1` L697（n=16）/L1025（n=15）· `SolveMediumPipeV` L1223（**死代码**）· `SolveMediumCoop8` L2525 ·
  批量久期方程 L3219–3450 · `RunLargeTail64InUB` L4283 · `SolveLargeCoopStedc` L5765 · 分布式 tred2 L6150–6260 ·
  叶子/Q L6629 · 手工核表 `leaf_core_c6` L6622 · 通缩 L6802–6830 · Stage 3 排序 L8140 · WY-4 L8421–8616 ·
  Rule B L8652–8700 · 转置写回 L8720–8757 · `SolveFallbackGM` L8762（**死代码**）· 入口 L8970–8977
  · host：`op_host/linalg_eigh.cpp` L17–62、`op_host/eigh_host_plan.h`（6 个 constexpr plan + L284–290 的 static_assert）、
  `op_kernel/eigh_case_traits.h`、`op_kernel/linalg_eigh_tiling.h`（`sizeof==1516`）

---

## 9. 我这次「读代码」用到的判据（供下次复用）

1. **先看 host 的 tiling / tiling_key**：分档阈值 + 模板参数就是作者的算法地图，比从 kernel 正文逆推快一个量级。
2. **再看 `Process()`/`Init()`**：并行布局（lane/group 怎么切）、UB 预算、workspace 来源，三项决定了性能上限。
3. **然后只挑「每个分档的一条代表路径」精读**：n 最小、n 中等、n 最大各一条；其余是同一模式的分支。
4. **最后逐条抄它的注释里的「实测数字」**：三份里最有价值的信息几乎都在注释里（尤其 C 的负优化记录），
   这些是花钱买来的经验，代码本身反而可以推断。
5. **警惕两件事**：注释与实现不一致（C 的 512）、以及「对我不计分的路径」（B 的 Cube 要求 n>256）。
