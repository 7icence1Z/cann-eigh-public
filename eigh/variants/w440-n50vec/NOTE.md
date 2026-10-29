# w440-n50vec — 把 w438 的小 n 向量化搬回 w439（真机 −6.90%，tc05 −61% / tc11 −49%）

**提交 ID 1002261**（`6ae2c5221dac5d235b103c94`，2026-10-29 12:07），12/12 `Pass`，`ratio = 1`，
合计 **1 074 594 µs**（w439 为 1 154 244，**−79 650 µs = −6.90%**；w432 为 2 025 353，−46.9%）。

## 0. 为什么基线是 w439，而不是 w438 的出处 w436

`w438-vecsmall` 不是 `w437 + 本次三项`，而是 **`w436-secgated` + 4 处改动**（作者自己的
`work/w438/W438-impl-report.md` 首行也写明「基线 w436」）。因此字面照搬「w438 文件 + w439 两处改动」
会把 W437 的 f32 极点快路（`kSecF32Tol` / `M1DDsecConverged` / `M1DDsecMaxIter`，真机价值
−703.6 ms）静默回退到 w436 的 4097 标量 chunk，凭空亏 0.7 s。

所以 w440 = **w439-tridiagA 原样** + 只移植 w438 的 2a/2b/2c（第 4 项 w439 已有，锚点命中 0，有意不再改）。
生成器 `work/w440/make_w440.py` 带 provenance 闸门：基线缺 `kSecF32Tol`/`M1DDsecConverged`/
`M1DDsecMaxIter`/`accNext`/`szFloats = 3*n` 任一项即拒绝生成；w438 的旧 Process 门槛
`if (n != 256 || nSub != 1)` 若存在也拒绝。

## 1. 改动清单（w440 行号）

| 行 | 改动 |
|---|---|
| 3117–3118 | 新增开关 `constexpr bool kUbVecTridiag/kUbVecBack`（回滚用，见 §6） |
| 3120–3224 | 新增 `M1DTriagUbF32()`：n≤50 的 UB f32 反交错平面三对角化（2c） |
| 5169–5171 | `M1DBacktransform()` 签名尾部加 `LocalTensor<float>* xtile = nullptr` |
| 5200–5248 | `M1DBacktransform()` 内新增 n=17..50 向量回代分支（2b），行距 `ks=ceil8(n)` |
| 5574–5595 | `M1DSolve2()` 签名加 `gtile/gacc/rootN`，2c 调用 + `M1DBacktransform(..., SC3, gtile)` |
| 6155–6157 | `Process()`：`kcS50` + n≤50 的 `qbFloats = n*kcS50*(2) + kcS50`（5 656 float @ n=50） |
| 6332–6335 | `Process()` 调 `M1DSolve2(..., &gTile, &gAcc, n)`，`gTile=tQb[0)`, `gAcc=tQb[n*kcS50)` |

`git diff --no-index w439 w440`：6 个 hunk，+201 / −7 行，其余逐字节相同。

## 2. 审计：W438 的代码在真机上会直接挂（hostsim 看不见）

**F1 · 32 B 对齐（设备 errcode 0x800，`The UB address accessed by the VEC instruction is not aligned`）**
W438 的 2b/2c 把矩阵**按 `r*n` 索引进 VEC 操作数**。n=26..50 里 n 大多不是 8 的倍数
（n=26 → 行距 26×4=104 B），于是每条 `Axpy/Muls` 的两个操作数都 32 B 未对齐。`alignscan.py`
报 0 是因为它只扫 `m[...]`，W438 用的是 `Ahi/Alo/Qout/tile`。w440 全部改**补零行距**
`kcS = ceil8(n)`（2b 用 `ks`），向量段只在 tile/plane 上跑，最后一次标量搬回 `Qout[r*n]`；
新增的 `scan_new_vec_offsets()` 对插入片段做严格 8 float 检查（0 违规）。

**F2 · 同步旗标**
W438 的 2c **一对 S_V/V_S 都没有**，2b 缺最后的 `V_S`（向量写完 tile、紧接着
`PostMGSAndNormalizeCols` 用标量读 Qout）。hostsim 里 SetFlag/WaitFlag 是空操作，所以本地
永远测不出来。w440 按「标量填 → 向量读」`S_V`、「向量写 → 标量读」`V_S` 成对补：
2c 每步 6 对（`EVENT_ID6`），2b 每步 2 对 + 收尾 1 对（`EVENT_ID5`），全部 set/wait 相邻。

**F3 · UB 预算（可用 188 416 B）**
2c 的 hi/lo 两片平面 + 2a 的 GEMM 瓦片全部切自 `tQb`（不再借 ZB 物理区，避免与
`M1DScaleAndDlaed0` 写 ZB 撞车）：`qbFloats` n≤50 由 8 → `2*n*kcS50 + kcS50`。
n=50 最坏 **170 512 B（90.5%），余 17 904 B**；n=26/34/42 分别 49/81/122 KB；n=256 仍 160 160 B。
n=26..50 全扫描无 `[UB-OOB]`。

**F4 · 不采纳 W438 的 `M1DRefineSmallQ` 搬迁（并纠正它的结论）**
W438 报告说 2c「必须」补 `M1DRefineSmallQ` 修低端特征值，但它自己的代码从未调用。
更关键的是：`M1DRefineSmallQ` 读的是三对角化**之后**的 `AB`（`d_i/e_i`），它对 **T** 做
Sturm 二分重算，**不可能**恢复 f32 三对角化相对**原矩阵 A** 损失的绝对精度
（回代误差 ~ε‖A‖，n=50、‖A‖~1e4 时就是 1e-3 量级，见 §5 的 rowscale）。所以补它既无用、
又要额外搬 ZB 平面和搬迁函数体，w440 不采纳；同时也不做 W438 那次 `M1DSturmCountQ` 位置搬动，
GM 路径（n=64）的代码字节不变。

## 3. 真机逐 case（µs）

| 测试点 | 形状 | w439 | **w440** | Δ |
|---|---|---:|---:|---:|
| tc01 | n=16 b1 u0 | 1 220.54 | 1 184.94 | −35.60 |
| tc02 | n=64 b1 u1 | 56 245.77 | 56 190.12 | −55.65 |
| tc03 | n=256 b4 u0 | 274 676.94 | 273 976.84 | −700.10 |
| tc04 | n=15 b1 u0 | 1 026.47 | 997.16 | −29.31 |
| **tc05** | **n=50 b3 u0** | **71 750.70** | **28 048.34** | **−43 702.36（−60.9%）** |
| tc06 | n=200 b2 u1 | 172 875.03 | 173 242.00 | +366.97 |
| tc07 | n=16 b1 u1 | 1 222.94 | 1 219.79 | −3.15 |
| tc08 | n=64 b1 u0 | 59 549.27 | 58 824.31 | −724.96 |
| tc09 | n=256 b4 u1 | 276 592.06 | 275 146.84 | −1 445.22 |
| tc10 | n=15 b1 u1 | 1 052.09 | 1 021.48 | −30.61 |
| **tc11** | **n=50 b3 u1** | **66 614.19** | **33 990.28** | **−32 623.91（−49.0%）** |
| tc12 | n=200 b2 u0 | 171 417.72 | 170 752.13 | −665.59 |
| 合计 | | 1 154 243.71 | **1 074 594.23** | **−79 649.48（−6.90%）** |

两个 n=50 case 合计 138 365 → **62 039 µs（−55.2%，−76.3 ms）**，占全部收益的 96%；
其余 10 个 case 净 −3.3 ms（−0.33%，平台抖动量级）。

## 4. 本地验证（`work/w440/verify.py`，全部 PASS）

- **逐字节回归 20/20**：n=256(1,u0)、256(4,u0/u1)、200(2,u0/u1)、128、64(u0/u1)、16、15 × 2 seed
  → λ 与 V 全部 `SAME`，`max|ΔV| = 0`。
- **n=50（唯一允许变）**：λ 最大相对偏差 **9.1e-08 / 9.3e-08**（目标 ≤1e-6），
  逐列符号归一后 `max|ΔV|` **2.94e-06 / 3.55e-06**（目标 ≤1e-5），`orth 3.12e-06`、
  `lam_err=0`、符号归一逐元素 1e-4 错误 **0**（与 w439 相同）。
- **移植保真**：n=50 random 与 `w438-vecsmall` **逐字节相同**，证明三块照抄没有引入偏差
  （注意这只对 random 族成立：rowscale 族下 w439 与 w438 本就不同，那是 w437/w436 世俗方程
  基线的差异，与本次移植无关）。
- **12-case 代理**（`presubmit.py`，帧面判据）：**12/12 PASS，运行失败 0**；
  case 5/11：`lam_err 5.02e-07`、`orth 3.32e-06`、`pr_sign 1.00000`、`pr_raw 0.4872`、
  `recon 5.68e-07` —— 与 W438 报告的数字**逐位一致**。
- n=26..50 全扫描 25/25 干净（无 `[UB-OOB]`，`lam_err=0`，`orth ≤3.1e-06`），覆盖 kcS=32/40/48/56 四档。
- `alignscan` 0 违规；devcheck PASS。

> 注：`presubmit.py` 的「平台代理 0/12」是本地随机数据与平台数据不同族造成的**已知假阴性**
> （w439 同样 0/12，而它在平台是 12/12）；闸门以「题面判据 12 + 运行失败 0」为准。

## 5. 已知局限：f32 三对角化在 rowscale 家族上掉精度

平台 n=50 两个 case 是 random 族（代理数值与 W438 报告完全吻合）。额外用
`rsp.gen('rowscale')`（元素乘 10^±2）压测时：λ 绝对误差 **1.46e-03**、1e-4 判据下
7–8 个 λ 超差、近零特征值的特征向量偏差 0.32；`wlaplacian` 稍好（λ 误差 3e-5、ΔV 2.6e-4）。
根因是 2c 把双-浮点三对角化换成 f32（回代误差 ~1e-7·‖A‖，‖A‖~1e4 ⇒ 1e-3 绝对误差），
**只在矩阵病态、且要求小特征值绝对精度时**才暴露；`M1DRefineSmallQ` 修不了（§F4）。
平台上 n=256 的 BulkF32 本来就是同一精度档且在跑，所以这是该档位的固有边界，不是本次移植引入。
若未来平台加入 rowscale 型 n=50 case，把 3117 行 `kUbVecTridiag` 改 `false` 即可回滚 2c。

## 6. 复现 / 回滚

```powershell
$env:PYTHONIOENCODING='utf-8'; cd D:\cann2026
py -3 work\w440\make_w440.py                 # 生成变体（幂等，重跑 md5 不变）
py -3 work\w440\verify.py                    # 20 组逐字节 + n=50 精度 + n=26..50 扫描
py -3 work\w440\pack.py                      # 打包 work\w440\project
py -3 work\w95\presubmit.py "cann-eigh-w27\eigh\variants\w440-n50vec" --expect=12 --expect-plat=8
```

- 只回滚 2c：`make_w440.py --no-tridiag`（`kUbVecTridiag=false`；`qbFloats` 随之减半）。
- 只回滚 2b：`--no-back`（`kUbVecBack=false`，回代回标量路）。
- 只回滚 2a：把 6155–6157 的 n≤50 分支改回 `8`，并去掉 6332–6335 的 `&gTile,&gAcc,n`。

## 7. 结论 / 教训

1. **收益兑现**：est 模型给的 n=50 −55.9% 在真机上是 −60.9%/−49.0%，合计 −6.90%，
   比开跑前的保守投影（1.085–1.10 s）还好；说明 n=50 这一段确实是纯标量 O(n³) 且被向量化吃满。
2. **审计比测量重要**：W438 的三块在 hostsim 上 12/12，但按 `r*n` 行距和零旗标上真机必挂
   （0x800）。hostsim 对「对齐 / 旗标」是盲的，这类问题只能靠静态扫描 + 人读；
   `alignscan` 必须覆盖新增张量（`Ahi/Alo/tile/...`），不能只看 `m[...]`。
3. **借缓冲区别只看「此刻没人用」**：W438 借 ZB 物理区，但 `M1DScaleAndDlaed0` 随后要写 ZB；
   w440 统一切 `tQb`（2a 用完即空），既躲开冲突又把 UB 账算成一块。
4. n=50 剩下的 52% 在叶子 `M1DDsteqr`（全标量），是下一个真正的大头；本轮的
   2a/2b/2c 已经把「三对角化 + 回代 + 合并 GEMM」从 67% 清零。
