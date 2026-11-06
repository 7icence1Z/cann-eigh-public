# w599-coef8 —— 系数铺开塌缩（`MulAddDst` 的 `src1BlkStride = 0`）

- 工作目录：`D:\cann2026\work\w599\`（生成器 `mk3.py`、上机补丁 `_p_v3.py`、A/B 脚本 `ab10.sh`）
- 母本：`work\w573\ns6`（`c92e2710c0c2e76cf83184c84e8ee716`，349 632 B，28.94 分）
- 上一级：`w599-stride0`（v2，`25b51937cbbb9f8c3e9d025c6f94454e`，**平台 Σ 4.3787 / 30.11 分**）
- 本变体：`op_kernel/linalg_eigh.cpp`（**md5 `2a0f623489ef70267a71c59ac1418d87`**，353 355 B，出货包 `work\w599\pkg_v3`）
- hostsim：**12/12 PASS + 12/12 逐位相同**
- 真机：**n=64 −20.9 %、n=50 −17.6 %**（相对母本 base），残差逐位相同
- 平台：**SID `6ae8e6f41dac5d235b239d27`，12/12 Pass，Σ 4.3787 → 4.6187（+0.240），榜面 31.46（rank 4）**

## 0. 一句话

> v2 已经删掉了「向量铺开」，但每行还要先 `Gather` 把系数 `coef_j` 铺成 `span` 个同值 float。
> v3 把这一层也塌掉：系数表改成**一块一个系数**（`tab8[i] = 4*(i>>3)`），
> 再用 `MulAddDst` 的 **`src1BlkStride = 0` + `src1RepStride = 1`** 让一个 repeat 内的 8 个
> DataBlock 全读同一块。**系数 Gather 从 `mc·span` lane 降到 `mc·8` lane ⇒ 操作数物化税 3 → 2 → 1。**
>
> 真机相对母本：**n=64 0.4204 → 0.3327 ms（−20.9 %）· n=50 0.2840 → 0.2340 ms（−17.6 %）**；
> 相对 v2 再快 **−10.3 % / −8.3 %**（v2→v3 的预测是 −10.6 %，n=64 命中）。四个形状残差全部逐位相同。

## 1. 改动（6 处，全部由 `mk3.py` 的锚点生成，含 base md5 断言 + roundtrip 自证）

| # | 位置 | 改动 |
|---|---|---|
| 1 | `M1DALineRbM` | `room` 的分子多减 `vst`、分母 `4*vst` → `4*vst + 8`（多出的 `mr*8` 个 float） |
| 2 | `M1DALineRbFloats` | `+ M1DALineRbM(n) * 8` |
| 3 | `M1DALineSolve` | 新开 `RB8 = RBP + rbSpan`，`PAY = RB8 + mr * 8` |
| 4 | `M1DRowBatchInit` | 多收一个 `tCoef8`；**span 布局那张表照建不动**，额外建 tab8（`mr` 条 `Duplicate(…, 8u)`，在同一个 `S_V` 之前） |
| 5 | `M1DRowUpd` | 多收一个 `tCoef8`；快路改 `Gather(mc*8)` + `MulAddDst(mask=span, repeat=mc, {1,1,0,dstStride/8,0,1})` |
| 6 | 3 个 `M1DRowUpd` 调用点 + 2 个 `M1DRowBatchInit` 调用点 | 传 `RB8` |

## 2. ★★★★★ 为什么必须「另开区域」—— 第一版 v3 就是死在这里

第一版 v3 把 `tCoef`（span 布局）**原地**改成 tab8 布局，hostsim 立刻失败
（n=15/16/50/64 全 `*** DIFFERS ***`，`lam_err 2.87`、`orth 2.07e+02`；n=200/256 因为走慢路反而逐位相同）。

**根因：`tCoef` 有三个消费者，我只数到了自己那一处。**

1. `M1DRowUpd` 的快路（本次要改的）；
2. `M1DALineSolve` 段 1 的行合批原地 `Gather`
   `AscendC::Gather(Sm[RBD], Sm[tA + k*pad + k + 2 + done], SmU[RBC], 0u, …)`，之后按 `rbo + q*pad` 行走；
3. `M1DALineInvit(..., RBR, RBC, RBV, mr)` 的逆迭代行合批。

⇒ 任何改 `tCoef` 形态的方案都**必须另开区域**，并同步 UB 账。
（`tab8` 也**不能**借 `tRep`/`RBV` 的尾部：`M1DALineInvit` 同时收 `RBR` 和 `RBV`。）

## 3. 逐 bit 相同的论据

旧路：`tCoef` 的第 `j` 行 = `span` 个 `coef_j`（`Duplicate(SmU[tCoef + j*span], 4*j, np)`），
`MulAddDst` 一次吃 `mc*span` lane，第 `j` 行第 `l` 条 lane 取到 `coef_j * vec_l`。

新路：`tab8` 的第 `j` 块 = 8 个 `coef_j`，`MulAddDst(mask=span, repeat=mc, src1BlkStride=0, src1RepStride=1)`
第 `j` 行（一次迭代）内 8 个 DataBlock 全读第 `j` 块 ⇒ 仍是 `coef_j * vec_l`。

**每条 lane 的输入完全相同、相加顺序完全相同 ⇒ 逐位相同。**
hostsim 侧 `BinaryRepeatParams` + repeat 形式 `MulAddDst` 是照官方伪代码逐字实现的，
且这套语义先由 `work\w599\micro.cpp` 隔离验证过（`MICRO_OK`，手工对拍 160 lane 全对），
现在又被真机四个形状的残差逐位相同再确认一次。

## 4. 真机 A/B（同一晚、同一编译链、5 进程 × `rpt=20`，取 `[BEST]` 最小值）

| 形状 | base MIN (ms) | **v3 MIN (ms)** | **Δ** | 样本分布 | 残差 |
|---|---|---|---|---|---|
| n=15 | 0.0631 | 0.0527 | −16.5 %* | base 0.0631–0.0641 / v3 **双峰** 0.0527,0.0531 \| 0.0608,0.0614,0.0615 | `1.150e-06 / 4.040e-07` **同** |
| n=16 | 0.0564 | 0.0558 | —* | base **双峰** 0.0564,0.0571 \| 0.0633,0.0635,0.0649 / v3 0.0558 \| 0.0624–0.0650 | `1.151e-06 / 3.113e-07` **同** |
| **n=50** | 0.2840 | **0.2340** | **−17.6 %** | base 0.2840–0.2852 / v3 0.2340–0.2350 ⇒ **完全不重叠** | `1.714e-06 / 7.746e-07` **同** |
| **n=64** | 0.4204 | **0.3327** | **−20.9 %** | base 0.4204–0.4220 / v3 0.3327–0.3350 ⇒ **完全不重叠** | `2.526e-06 / 8.255e-07` **同** |

\* **n=15/16 不可判**：两边都出现「快簇/慢簇」双峰（同一颗二进制、5 个样本里两簇差 13 %），
这是机器状态而不是代码属性。**慢簇对慢簇**看：n=15 0.0608 vs 0.0631 ⇒ −3.5 %；n=16 基本持平。
⇒ 小 n 只吃到很小的一点（符合预期：行合批区在 n≤16 的 L 里占比小，而 tab8 的建表是**一次性** `mr` 条语句）。

**v2 → v3（同法同时段，两趟各自的 MIN）**：n=64 0.3710 → 0.3327 = **−10.3 %**（预测 −10.6 %），
n=50 0.2553 → 0.2340 = **−8.3 %**。

## 5. ★ 预算改动的风险检查：`mr` 在所有判题形状上都没变

v3 给行合批区多要了 `mr*8` 个 float，改了 `M1DALineRbM` 的 `room`。
按纪律 15/19，**任何 UB 布局扰动都可能惩罚没碰的形状**，所以逐 n 验算（`work\w599\check_mr.py`）：

```
n=  15 pad= 16 vst= 16 base=  2744 mr_old= 16 mr_new= 16 room  609 ->  541  SAME
n=  16 pad= 16 vst= 16 base=  2568 mr_old= 16 mr_new= 16 room  611 ->  543  SAME
n=  50 pad= 56 vst= 64 base= 20680 mr_old= 48 mr_new= 48 room   82 ->   79  SAME
n=  64 pad= 64 vst= 64 base= 23816 mr_old= 64 mr_new= 64 room   69 ->   67  SAME
n= 200 / n=256                              mr_old=  4 mr_new=  4          SAME
n = 1..256 中只有 4 个（59 / 61 / 62 / 67）的 mr 变小（60→56、56→52、56→52、24→20）
```

**⇒ 判题 12 格是纯快路新增，UB 基址与 `mr` 一字未动；只有 4 个非判题 n 的分块变小**
（那些 n 仍然正确 —— 每行的算术与批多少行无关 —— 只是每步多切一块）。

## 6. 先例

- `src1BlkStride = 0` + `src1RepStride = 1`：厂商发货代码
  `gitee.com/ascend/ascendc-api-adv` 的 `ascend_antiquant_impl.h:369-370`
  `BinaryRepeatParams(1,1,0,repStride,repStride,1)`，作者原注释
  *"rep stride for src1 is from fore-blk to next blk, which is 1"*。
- `src0RepStride = 0`（v1/v2 用的那半）：同文件 `:149-152`，已被 v1/v2 的真机实测补上。
- 官方：Repeat stride 取值为 0 时，矢量计算单元对首个连续的 8 个 datablock 反复读取。

## 7. 复现

```
py -3 work\w599\mk3.py                     # 生成（含 base md5 断言 + roundtrip 自证）
py -3 work\w599\mkpatch3.py && py -3 work\w599\_p_v3.py <copy>   # 上机补丁 + 自测
py -3 work\w573\suite_cmp.py --variant D:\cann2026\work\w573\ns6 --variant D:\cann2026\work\w599\v3
py -3 work\w599\check_mr.py                # mr / UB 预算的前后对照
# 真机：work\w599\ab10.sh（上机 /mnt/workspace/ab10sh.py，日志 _a10.txt）
```
