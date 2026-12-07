# AscendC `linalg_eigh`（submission 1176362）内核阅读报告

> 阅读对象：`code/op_kernel/linalg_eigh.cpp`(6602 行)、`linalg_eigh_tiling.h`、`tiling_key_linalg_eigh.h`、`code/op_host/linalg_eigh.cpp`(218 行)。
> 全程只读，未编译未运行。标注「推测」处为静态阅读推断。

## 1. 总体架构

**入口与双核派发。** kernel 入口是 `template<typename DT_A,uint32_t USE_CUBE> linalg_eigh`（L6554）。`USE_CUBE` 是模板参数而非运行时值，配合 `tiling_key` L9/L11/L16 生成两个内核类型：`USE_CUBE==0` → `MIX_AIV_1_0`（纯 AIV），`USE_CUBE∈{1,2}` → `MIX_AIC_1_2`（1 Cube : 2 Vector）。

派发链（L6557-6600）：

1. `USE_CUBE==0 && n<=2` → `RunAnalyticTinyEigh`（L6495，1×1/2×2 闭式解，无 workspace、无 barrier）。
2. `vectorAlgorithm==ResidentSmall`（host L30-32，3≤n≤25）→ `RunPrivateEigh<DT_A,Pitch>`（L6477），Pitch 按 `data.stride` 在编译期分桶为 8/16/24/32（L6565-6568），实例化为 `Solver<DT_A,Pitch,0,0,true,true,false,true>`。
3. `vectorAlgorithm==ResidentMedium`（26≤n≤64 且 UB 装得下，host L61-66）→ `Solver<DT_A,64,0,0,true,true,true>`（L6573，`IndependentMedium=true`）。
4. 其余（分布式）→ `KernelLinalgEigh<DT_A,Pitch,0,0,false,true>`，`stride` 命中 64/128/256/512 走固定 pitch 特化，否则动态（L6588-6593）。
5. `USE_CUBE!=0` 时 AIC 侧跑 `CubeBackProcess16`(L6431) 或 `CubeBackProcess`(L6349)，AIV 侧跑 `KernelLinalgEigh<DT_A,0,USE_CUBE,0,false,true>`（L6598），两者仅通过 GM workspace 与 `CrossCoreSetFlag/WaitFlag` 协作，AIV 的 `Backtransform()` 直接被 `CubeBackHandshake()` 截断（L1330）。

**模板参数的实际作用。** `FixedStride` = 编译期行 pitch（决定 repeat stride `Stride()/8`，L71-78）；`CubeMode` = `USE_CUBE`，决定 `BackPanelWidth()` 是 16 还是 64（L1231）以及 AIV 是否参与 Gram 计算；`PrivateSmall` 决定反射子历史放私有 UB 还是 GM（L2085-2088、L1325-1328）；`DirectUb` 恒为 `true`（所有发起处），因此 `EighMemoryTypes<false>`（`TPipe`/`TBuf`，L50-52）整条分支是死代码；`FixedOrder` 在所有发起点都是 0，**未被使用**；`IndependentMedium`/`IsolatedSmall` 只在 `Solver` 里出现，决定"每核独占整块行区间"还是"循环均分特征向量"（L2301-2308、L6117）。

**UB 常驻与手写 arena。** `ResidentUbArena`(L43-49) 是一个 bump 分配器，`ResidentUbBuffer::Get<T>()` 用 `get_imm(0)+address` 直接算出 UB 绝对地址（L39-41）。因为 `DirectUb=true`，`ImmediateEvent` 恒返回 `EVENT_ID0`（L108-112），彻底绕开 `TPipe` 的 event-id 分配与 buffer manager：

```cpp
template<HardEvent Event> __aicore__ inline event_t ImmediateEvent(){
    if constexpr(DirectUb)return EVENT_ID0;
    else return static_cast<event_t>(GetTPipePtr()->FetchEventID(Event));
}
```

三块 arena 在 `Init`（L2082-2106）里一次切完：`smallStorage = 15·n·stride·4B`（小/中矩阵整块常驻 + 两浮点工作区）、`historyStorage = 2·n·stride·4B`（私有反射子 v 与 v 的低位）、`wideStorage`（两浮点辅助矩阵 `3N²+21N+64`）、`storage`（主 arena：`3·dense + 部分和 + 22·Stride`，`dense≈rows·Stride` 或 `Stride·laneStride`）。同块 UB 在不同阶段复用为不同语义缓冲（如 `mat` 在二分阶段被当 shift 矩阵，`pcrBand` 反变换时当反射子 tile）。host 端 L104-120 逐项重算同一组公式并要求 `(resident+wide+small+localHistory)·4 ≤ UB-16KB`，`minTeam` 按 2 的幂翻倍直到满足——这解释了 `n=512` 时 `team` 会被推到 32~64（推测值，取决于 `GetCoreMemSize(UB)`）。

**block/lane 映射。** `lane=GetBlockIdx()%physicalTeam`、`group=GetBlockIdx()/physicalTeam`、`base=lane*rows`、`count`=本核拥有的行数（L2091-2092）；`physicalTeam` 在 `GetTaskRation()==2` 时向上取偶（L2092），以适配 `1:2` 混核。特征向量按**循环**分派 `EigenIndex(r)=lane+r*team`（L91），使局部化特征向量负载均衡；`IndependentMedium` 改为连续块 `base=Order()*lane/team`（L2301、L6117）。矩阵级并行靠 `groups`：`b=step*groups+group`（L2127、L6208）。

## 2. 数值算法链

**装载与对称化。** 常驻路径 `LoadResidentTriangle`(L486-502) 用 `Gather` + 预算好的 `min/max` 索引，把紧凑的 `n×n` 上（或下）三角镜像成对称矩阵；分布式路径用 `TransDataTo5HD` 16×16 转置块把"拥有的行 + 对应列"一次搬进 UB，再用 `Compares`+`Select` 只保留 `j≤i` 一侧（L6236-6252）。

**三对角化。** 经典 Householder，两套实现：
- *常驻两浮点版* `ReduceReplicatedSmall`(L504-559)：`v = x/‖x‖ + sign(x₀)e₁`，`τ = 1/|v₁|`（利用 `vᵀv=2|v₁|` 省掉一次归约），更新 `A ← A − τ v (vᵀA)` 的两次 rank-1 全部用两浮点向量算子（`DenseProduct/DenseSum/SmallScale`）。
- *常驻 FP32 版* `ReduceReplicatedFloatSmall`(L573)：先算行绝对和上界 `rowBound`，按阈值选路径——`≤16` FP32；`(16,64]` FP32+QL；`>64 且 ≤2⁴⁸` 且 `rows≤2` 走"QP+证书"；`<1e-10` 或 `>2⁴⁸` 退回两浮点全量（L588-592、L2926-2930）。
- *分布式版* `Reduce`(L740-853)：每步所有 lane 复制同一 pivot 行（`gw` 双缓冲 `(k%2)*2*Stride()`，注释明确"快核不得覆盖慢核未读完的行"，L741-743），并行算 `w=A(rows,:)·v` 的部分和写回 GM，`SyncAll` 后用**一条** `DataCopy` 同时取回完整 `w` 和下一 pivot 行（L788），再 `w -= 0.5·β·(vᵀw)`、`A -= v wᵀ + w vᵀ`（`MulAddDst` 在 8×8 packed tile 上，L1346-1356）。当 `k` 到达 `privateFirst` 时 `GatherTail`(L727) 把剩余 64（或 96）列的尾块搬到私有缓冲并由末核串行收尾，避免每核保留完整 128 行私有矩阵。

**特征值：批量 Sturm 二分。** 区间由 Gershgorin 给出，`tolerance=1e-6·bound`（L1198-1209）。核心技巧是把**整棵二分决策树**摊到 SIMD lane 上：`OriginalCommonGrid`(L859-895) 让每 lane 负责一个不同的二分节点 `target`，一次 `p_i = d_i − shift − e_{i−1}²/p_{i−1}` 递推同时得到几十个节点的 Sturm 计数，再 `Brcb`+`DataCopyPad` 广播回 GM 让每核用整数二分查表定位自己的区间。细节很讲究：

```cpp
Adds<float,false>(p,p,-1e-30f,lanes,1,UnaryRepeatParams{1,1,8,8});
ShiftRight<uint32_t,false>(negative.ReinterpretCast<uint32_t>(),p.ReinterpretCast<uint32_t>(),31u,...);
```

用 `-1e-30` 扰动把 0 pivot 归为负，再用符号位右移得到 0/1 计数——省掉比较与 cast 指令。`BisectVector`(L897)、`BisectInertia`(L986)、`BisectResidentGrid`(L1152，32 个 shift 一批、≤16 轮) 是同一思想的三个变体。当 `count<2` 或 `ResidentFamily()` 时退回标量二分（L1214-1227）。

**特征向量：逆迭代 + 两浮点保底。** `ScalarEigenvector`(L1573-1638) 用 LDLᵀ 前代回代 3 次，第 3 次前用 Rayleigh 商重算位移；起始向量由整数 hash 常数（747796405 / 2891336453 / murmur 混合）**在 SIMD 内生成**（L1588-1601），不依赖任何额外输入张量，保证跨核确定性。`PivotedExtendedEigenvector`(L1675-1704) 是两浮点 + 部分主元 LU 版本，5 次迭代、后两次用 `RayleighExtended` 重分解，用于 `Order` 非 2 的幂、近奇异、簇等"难例"。

**去簇与正交化。** `DetectNearbyRoots`(L3565-3600) 在 `λ±0.001·spectralBound` 处各算一次 Sturm 计数，差 >1 即标记为簇；`OrthogonalizeMediumClusters`(L4669-4697) 对簇内做 2 趟 MGS 并做长度保护，仍失败则回退 `PivotedExtendedEigenvector`。

**反变换。** 向量侧 `Backtransform`(L1329-1363)：从最后一个反射子倒序施加，反射子按 ≤16 行一个 tile 双缓冲从 GM 流式读入；三条分支——8×8 packed 布局用 `MulAddDst` 在重排后的 UB tile 上做 rank-1 更新、`Stride%64==0` 用 `Brcb` 广播 + `MulAddDst`、否则逐列 `Axpy`。当 `BackPanelWidth()!=0`（即 Cube 模式）时空转，交给 `CubeBackHandshake`(L1242-1259)：AIV 把补零后的 `Q` 写 GM，`CrossCoreSetFlag<2,PIPE_MTE3>(10)`，AIC 完成后回读（L1257-1259）。

**Cube 的使用方式（重点）。** Cube 只做"反变换 Q·(I−VTVᵀ)"，不用来做三对角化或迭代：
- `CubeMode==1`（16 宽 panel）：`PrepareBackPanels`(L1262-1297) 由 **AIV** 用 `WholeReduceSum` 算 16×16 Gram 并显式做三角回代得 `T`；AIC 的 `CubeBackProcess16`(L6431-6461) 只做两次 matmul：`y = Q·Zᵀ`（K=16）与 `Q += y·V`（N=16，`IterateAll(q,1)` 原子累加）。
- `CubeMode==2`（64 宽 panel）：`gram`、`polynomial`、`projection`、`update` 四个 `MatmulImpl` 各自绑定手工 `MatmulConfig`（`BackConfig`/`NeumannConfig`，L6330-6348）。AIC 先用 `gram` 算 `VᵀV`，再由 **Neumann** 段把 64×64 严格三角矩阵 `R` 的几何级数用**重复平方精确展开**（L6385-6394）：

```cpp
for(uint32_t level=0;level<5;++level){
    polynomial.SetTensorA(rc);polynomial.SetTensorB(rc,false);polynomial.IterateAll(rn);polynomial.End();
    polynomial.SetTensorA(pc);polynomial.SetTensorB(rn,false);polynomial.IterateAll(pc,1);polynomial.End();
    auto rt=rc;rc=rn;rn=rt;
}
```

因为 `R` 幂零（`R⁶⁴=0`），5 层 `pc ← pc·(I+R^{2^j})` 就是有限项的精确和，无收敛判断（推测：等价于 `(I−R²)^{-1}` 的截断，正好落在 Householder 紧凑 WY 表示的三角因子）。随后 `update` 算 `Z = T·V` 写 GM，全体 AIC 过 `CrossCoreSetFlag<0,PIPE_FIX>(7)` 后，AIV 再逐 panel 用 AIC 的 `projection/update` 完成 `Q←Q+(Q Zᵀ)V`（L6409-6416）。AIV 与 AIC 之间是**两段同名 flag 8** 的握手（AIV 写 history → 8；AIC 算 Gram → 9；AIV 组 `T` → 8 第二段；AIC 算 Neumann/Z → 9/10），语义正确但对静态阅读很不友好。

**解析小 n。** `RunAnalyticTinyEigh`(L6495-6551)：二进制缩放（`bits &= 0x7f800000`，只保留指数，保证逐位不丢有效位，下溢时钳到 `0x00800000`）、`ExtendedFloat` 求 `radius` 后再做一次 `(s−r²)/2r` 修正、**用行列式除大根求小根**以规避 `center−radius` 的相消（L6525-6530）、特征向量取 `(C−λ)` 分量并做符号规范化。`TinyPositiveRoot`(L6483-6493) 用 `(bits>>1)+0x1fc00000` 作初值 + 6 次 Newton。

## 3. 并行与向量化

- **repeat 参数手写。** 全篇用 `BinaryRepeatParams{1,1,1,8,8,0}` / `{1,0,1,8,0,8}` 这类显式 repeat stride 把"行主序矩阵 × 标量/向量"变成单条指令覆盖 `count` 行；`Brcb`(L902-904、L1348、L6223) 把长度为 `Stride` 的向量按 8 元素块广播成 `[Stride/8][lanes]` 的矩阵，使 `d_i − shift_j` 一次 `Sub` 完成（这是批量二分的关键）。
- **Gather/GatherMask 技巧。** `Gather` 承担了三角镜像、`upper` 翻转（`offsets = -i*4`）、跨步取列、转置输出等所有"非连续访问"；索引向量由 `CreateIndicesWithArena`(L129-141) 生成——`DirectUb` 下先用标量写前 8 个，再用 `Adds` 以 8 元素块自增，避开 `CreateVecIndex` 在一次 repeat 长度上的限制。
- **归约。** `WholeReduceSum/WholeReduceMax` 直接吃 repeat 化的行（L585-586、L5719-5727）；更快的路径用 `vcadd` + `GetReduceRepeatSumSpr` 直接拿标量（L117-124、L146-152），注释指出 `WholeReduceSum` 不隐式分配 TPipe event，因此省掉一次同步。
- **同步策略。** 核内用 `Barrier()` = `PipeBarrier<PIPE_ALL>`（L92）；核间 AIV 用 `SyncAll()`（注释指出 `SyncAll` 自身带前置 `PIPE_ALL`，L784），AIV↔AIC 用 `CrossCoreSetFlag<2,PIPE_MTE3>(8/10/6)` 与 `CrossCoreWaitFlag(9/7/10)`；空的 padding core 也必须参与所有 barrier（L6309 注释）。
- **双缓冲。** pivot 行双缓冲（L743、L781、L788）、反射子 tile 双缓冲（L1337-1360）、`wideBuf` 兼作两浮点暂存。
- **两浮点 `ExtendedFloat`(L8-29)。** 无 FMA 的 EFT：`Sum/Product` 用 `4097 = 2^12+1` 做 Dekker 分裂，`QuickNorm` 只保留 hi/lo 两项，`Scale/operator*/operator/` 都只保留主项。它的用途集中在**精度会成为瓶颈的地方**：Householder 法向与反射子、`R = ‖A‖` 的 Rayleigh 商、部分主元 LU 逆迭代、原矩阵 Rayleign 重标定、2×2 闭式解。理由很实在：float32 下每步反射子只保 1e-7 相对精度，n 步累积会破坏 `QᵀQ=I`；两浮点把有效位拉到约 2⁻⁴⁸，才能通过后面 4e-10 量级的 Gram/残差证书。对应的向量算子 `SmallProduct/SmallScale/SmallSum/DenseProduct/DenseSum`(L349-484) 把 EFT 展开成整行 SIMD 的十几条 Mul/Sub/Add——这是全篇最重的算术成本。

## 4. 特殊路径与分派条件

| 路径 | 条件 | 关键实现 |
|---|---|---|
| 解析 tiny | `n<=2`（kernel L6559，host L33-41） | `RunAnalyticTinyEigh`，无 workspace/barrier，每核独占若干矩阵 |
| 私有小矩阵 | `3<=n<=25`；`stride=8/16/24/32` 编译期桶 | `Solver<DT_A,Pitch,0,0,true,true,false,true>`；`PrivateSmall=true` → 每核持整矩阵 + `privateHistory`；host 对 3..25 直接给 **0 字节 workspace**（host L183） |
| FP32 QL 加成 | 常驻且 `16<rowBound<=64`，或 `n>=9 && 1e-10<=rowBound<=16`（L3570） | LAPACK **SSTEQR** 隐式位移 QL（L5550 起），失败即回落两浮点（L3023）；结果由 `CheckSmallQL`(L1753) 用原矩阵 Gram+残差复核 |
| medium 隔离 | `26<=n<=64` 且 `(resident+wide+…)·4 ≤ UB-16KB`（host L61-62） | `Solver<DT_A,64,0,0,true,true,true>`，`IndependentMedium` → 每核连续行块、无跨核 barrier；`vectorFlags` 按形状开 `PRIVATE_SOLVE / SHARED_REDUCTION / BOUNDARY_CONSENSUS / UB_REFLECTOR_PIPELINE`（host L66-81） |
| 分布式 | 其余（`n>64`，或 medium 装不下） | `team` 核合作一个矩阵，`groups` 个矩阵并行；`n∈(128,256]` 加 96 列尾块（host L142-144）；`n%64==0` 时把 `rows` 对齐到 8（host L150-157） |
| Cube | `n>256 && stride>=64 && stride%64==0 && padded>=16`；`stride>=384` 升 2；`team` 为奇数则退回纯 vector（host L145-149） | AIC:AIV=1:2，`pairCount=physicalTeam/2` |

## 5. 精度与鲁棒性手法

- 二进制缩放 `matrixScale`（L2902-2907、L6513-6518）：只截指数，逐位不丢；缩放后 `RefineIndependentEigenvalues`(L5977-6027) 对近零特征值用**原矩阵**的两浮点 Rayleigh 商重算。
- 证书制：残差 `‖TQ−QΛ‖² ≤ 4e-10‖T‖_F²/n`（L4351）、Gram 误差 `≤4e-10`（L4778）、交换子 `≤6.4e-11‖T‖_F²`（L4775）、`TryCertifiedMediumClusterQr`(L4714-4784) 失败即整体回滚（L4780-4782）。
- 数值护栏：`SafePivot`(L1229)、`SafeExtended`(L1642)、`SmallHypot` 先归一化（L5538）、`Root` 用 reciprocal-sqrt 种 + Newton（L94-107）、2×2 用行列式换根（L6529）、`-1e-30` 扰动消零 pivot。
- 确定性：起始向量固定 hash、所有 lane 走同一算术、输出符号统一由 `CanonicalizeColumns`/`NormalizeColumnSigns`(L1986/L5697) 按"原行序首个最大绝对值分量为正"规范。
- 路径一致性协议：`PublishSmallMode/AnySmallMode`(L1707-1731) 让所有核（含空核）得到同一个"是否走 FP32 QL"的决定，否则会死锁或结果不一致。

## 6. 可学习点与可疑点

**值得学习**

1. 手写 UB arena + `get_imm(0)` 绝对寻址（L37-55、L108-112）：摆脱 `TPipe` 的 event-id 与 buffer manager，换来对 UB 布局的完全掌控与零同步开销，这是整套"常驻矩阵"设计的前提。
2. 把二分决策树铺满 SIMD lane（L859-895）：一条递推同时推进几十个查询，再用 GM 广播让每核查表定位区间——比"每核独立二分"快一个量级。
3. 符号位右移计数（L925-934）+ `Brcb` 广播 `d_i − shift_j`（L901-904）：Sturm 计数从"比较 + cast"降到两条指令。
4. 8×8 packed tile（`PackMatrix` L171-179）：把行主序的重复/转置改成重排参数问题，`MulAddDst` 一条指令覆盖 8 行。
5. Cube 侧用重复平方精确求和 Neumann 级数（L6385-6394）：把 O(m) 个反射子的乘积压成常数次 64×64 matmul，且因幂零而**无收敛判断**。
6. 两浮点向量算子（L349-484）：在只有 FP32 的向量单元上做出 ~2⁻⁴⁸ 精度的整行乘加，是全部证书能通过的根本。

**可疑 / 风险**

1. **巨型重复**：`KernelLinalgEigh`(L60-2252) 与 `CompleteResidentEigh::Solver`(L2255-6321) 近乎逐行重复（约 4000 行两份），任何 bug 都要修两遍，且两份已经出现分叉（`GatherTail` L730 vs L3110 的 `CubeMode` 判断条件不同）。
2. **死代码占比高**：`EighMemoryTypes<false>`（`TPipe` 分支）、`DirectUb=false` 的所有分支、`ReduceExtended`(L297)、以及 `ReduceReplicatedFloatSmall` 在分布式实例中（`n>25 ⇒ ResidentFamily()==false`）实际不可达（推测：host 对小 n 总走 ResidentSmall，分布式实例的 `Order>25`）。
3. **`CubeMode==3` 幽灵分支**：`Process`(L6308) 与 `DetectNearbyRoots`(L3567) 都有 `CubeMode==3` 逻辑，但 `BackPanelWidth()`(L1231) 只认 1/2，host 也只产出 0/1/2 —— `AwaitCubeGram`(L4361) 等协议分支不可达。
4. **无用的 GM 写入**：`gamma[5*64*64]` 的 identity 槽由 AIV 写入（L1319），AIC 侧 `auto identity=tensors[5*64*64]`(L6383) 取得后**从未使用**。
5. **双段同名 flag 8**（L6371/L6379 与 AIV 侧 L6277 两次 `CrossCoreSetFlag<2,PIPE_MTE3>(8)`）：语义正确但极易误读，任何一侧加减一次 set 都会变成死锁；建议改成两个 flag id。
6. **UB 预算公式双写**：host L104-120 与 kernel L2094-2106 各写一遍，没有 `static_assert` 或运行时校验，任一处改动都可能静默越界（`storageSize` 还叠加了 `8192`、`2*96*128` 两个下界，L2097-2099）。
7. **标量/VEC 往返**：大量 `SetValue/GetValue` 串行循环（L565-568、L1161-1195、L1581-1637、L5661-5671），每次都要 `SetFlag/WaitFlag<HardEvent::S_V>`；在 `n=512` 时是主要串行瓶颈（推测：Cube 路径的收益很大一部分来自绕开这些循环）。
8. **`__sync_alias__` + 手算地址**（L39-41）：编译器无法做别名分析，`pack`/`prod`/`mat` 在代码里反复被复用为不同语义（`mat` 在二分时是 shift 矩阵、`pcrBand` 在反变换时是反射子 tile），可读性极差，也容易写出静默的 WAR 冲突（作者靠 `SyncAll` 的 `PIPE_ALL` 语义兜底，见 L784 注释）。
