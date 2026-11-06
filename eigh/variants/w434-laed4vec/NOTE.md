# w434-laed4vec — 移植 W392 世俗求和向量化（真机 −7.0%；必须做 5 处偏离才上得了真机）

**提交 ID 1001302**（2026-10-29 11:19），12/12 `Pass`，`ratio = 1`，合计 **1 884 335 µs**（w432 为 2 025 353）。

## 相对 w432 的改动

把历史分支 `w392-secular-vec`（建在 w388 上、**从未上过真机**）的世俗方程求和向量化移植过来：
`M1DDlaed4` / `M1DDlaed4EvalILess` 里原来 8 个 + 2 个逐元素标量求和循环，改成 64 lane 分块求和。

新增（整块插在 `M1DDlaed4EvalILess` 之前，1109–1859）：

- `DeltaV` 平面化 UB 镜像（hi/lo 分平面）+ 常量 `kDvChunk / kSecChunk=64 / kSecPlanes=38 / kSecMinLen=16`
- `M1DDvSubConst`(1148)、`dvUpdate`(1194)、`dvInit`(1213)：DELTAB 平面镜像的批量减常数
- `M1DDsecChunk3`(1237)：296 条向量指令的 DAG，一次算 64 lane 的 `t=z/δ`、`z*t`、`t*t`、`w*(z*t)`
- `M1DDsecChunk1`(1539)、`M1DDsecReduce`(1724，6 级补偿树)、`M1DDsecBuildIndex`(1769)、
  `M1DDsecZMirror`(1777)、`M1DDsecSum3`(1794)、`M1DDsecSum1`(1838)
- `gsec`（`LocalTensor<float>*`）贯穿 `M1DDlaed1`(3127) → `M1DDlaed0`(3196) → `M1DScaleAndDlaed0`(5745) →
  `M1DSolve2Gm`(6125)；`Process`(6322–6394) 算预算并 `InitBuffer(tSec)`

## 必须做的 5 处偏离（W392 原样移植在真机会全挂）

1. **VEC 操作数 32 B 对齐**（致命）：W392 三处喂 4 B 级偏移——chunk 的 `dv.zHi + j0`（`j0=jLo=1` / `i+2`）、
   补偿树的 `m[ph+s]`（s=4/2/1）、`dvInit/dvUpdate` 的 `dv.hi + 1`。
   真机 plog 原文：`The UB address accessed by the VEC instruction is not aligned.`（errcode 0x800）。
   改法：chunk 起点向上取整到 8 的倍数、≤7 个极点先走标量 TwoFloat；树只保留 s=32/16/8 三级向量、
   末 8 lane 用**完全相同的 12 条标量算式**折叠后 return；dvInit/dvUpdate 极点 1..7 走标量。
2. `M1DDsecBuildIndex` 原来用 `Duplicate/Add(m[lid+s])`（count 1/2/4，非对齐）→ 改 64 次 `SetValue`。
3. 同步补齐：向量写→标量读 `SetFlag/WaitFlag<V_S>(EVENT_ID7)`（`GetValue` 前、树折叠前）；
   标量写→向量读 `S_V`（`M1DDvSubConst` 前、归约末尾）。EVENT_ID7 在 w432 只被 `M1DTridiagBulkF32`
   的 `S_MTE3/MTE3_S` 用过（不同管对、已配平、在 D&C 之前），EVENT_ID6 被 GEMM 的 DMA3 占着，没碰。
4. w392 的 `dvInit` 里 `SetFlag<V_S>` 连写两次只等一次（全仓独有）→ 配平成一次。
5. 未改宿主逻辑、未改 w428/w432 目录。

## 效果（真机 µs）

| 测试点 | 形状 | w432 | w434 | 变化 |
|---|---|---:|---:|---|
| tc03 | n=256 | 545 588 | **512 902** | −6.0% |
| tc06 | n=200 | 351 163 | **328 863** | −6.4% |
| tc09 | n=256 | 525 179 | **504 582** | −3.9% |
| tc12 | n=200 | 366 557 | **265 662** | −27.5% |
| tc02 / tc08 | n=64 | 51 319 / 53 786 | 61 318 / 68 923 | **+19.5% / +28%** |
| tc05 / tc11 | n=50 | 66 119 / 61 270 | 71 313 / 66 173 | +7.9% / +8.0% |

合计 2 025 353 → **1 884 335 µs（−7.0%）**。

## 精度

- λ 与 w432 **七档全部逐位相同**（max 相对偏差 0.00e+00；平台容差 1e-4）
- max|ΔV|：n=256 1.12e-07（b=4 时 1.42e-07），n≤200 为 0（判据 ≤1e-6，平台 5e-3）
- UB：n=256 余 29 280 B（15.5% usable），五档 + n=256 无 `[UB-OOB]`

## 结论与教训

1. **向量化全补偿 DAG 收益远低于预期**：`EvalILess` 占 w432 的 52.3% est，向量化后真机只省 33.7 ms
   （≈6%）。原因是 296 条向量指令**互相依赖**，延迟受限而非吞吐受限——所以真正该砍的是**补偿层数**
   （见 w437：296→28 条指令，一次拿到 −46%）。
2. **小 n 全亏**（n=64 +19.5%/+28%）⇒ 必须按规模门控（见 w436）。
3. **新增可复用硬工具** `work\w436\alignscan.py`：静态扫描所有 VEC 操作数偏移是否可证为 8 的倍数。
   基线 w432 = 1161 条指令 / 3411 个操作数 / **0 违规**；反例 w392 = **24 处违规**。
   ⇒ 该扫描必须内置进所有生成器，违规即 SystemExit。
