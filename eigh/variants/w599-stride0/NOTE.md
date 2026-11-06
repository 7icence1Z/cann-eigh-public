# w599-stride0 —— `MulAddDst` 的 `src0RepStride = 0` 广播（**当前榜面 rank 4，30.11，已提交**）

- 工作目录：`D:\cann2026\work\w599\`
- 母本：`work\w573\ns6`（kernel md5 `c92e2710c0c2e76cf83184c84e8ee716`，349 632 B，平台 28.94 分 / Σ 4.1588）
- **已提交判题机**：SID `6ae8dc371dac5d235b112bc2`，**Pass 12/12**，Σ **4.3787**（board **30.11**，rank 4）
- 本变体文件：`op_kernel/linalg_eigh.cpp`（md5 `25b51937cbbb9f8c3e9d025c6f94454e`，351 510 B）

## 0. 一句话

> 行合批（`M1DRowUpd`）里每一行都要先 `Gather` 把向量 `vec` 铺成 `span` 份再相乘。
> 那些 `Gather` 是**纯复制**（偏移表 `tRep` 是恒等表 `tab[q] = 4*q`），所以直接改用
> `MulAddDst` 的 repeat 形式、令 **`src0RepStride = 0`**（每次迭代重读同一段向量）就把
> 这一整条 `Gather` 删掉了：操作数物化税 **T: 3 → 2**，n=64 语句数 4347 → 4161。
>
> **真机 n=64 −11.8 %、n=50 −10.5 %，逐位相同，平台 Σ +0.2199（+5.3 %）。**
> 这是整个 session 第一个正号的真机结果，也是「成本律 `work = 0.019·S + 0.000162·L`
> 在同形状 S/L 改动上可信」的第一个正面证据（预测 −11.8 %，实测 −11.5 %/−11.8 %）。

## 1. 机制

`M1DRowUpd` 原始形态（每行 2 条语句 × 2 个操作数都要物化）：

```cpp
// 一趟一次性把向量铺满 mr 块（恒等表 ⇒ 纯复制）
Gather(Sm[tVec], Sm[vecBase], SmU[tRep], 0u, mrUse * np);
for (j...) {
    Gather(Sm[tCoefD], Sm[coefBase + j*coefStride], SmU[tCoef], 0u, cl);  // 系数铺开
    MulAddDst(obj[dstBase + j*dstStride], Sm[tVec], Sm[tCoefD], cl);
}
```

改后（v2）：

```cpp
const bool repOk = ((span % 8) == 0) && (span <= 64) && (cnt > 0);
if (!repOk) { Gather(Sm[tVec], Sm[vecBase], SmU[tRep], 0u, mrUse*np); }   // 只有慢路才铺
for (j...) {
    Gather(Sm[tCoefD], Sm[coefBase + j*coefStride], SmU[tCoef], 0u, cl);
    BinaryRepeatParams rp;
    rp.dstBlkStride = 1; rp.src0BlkStride = 1; rp.src1BlkStride = 1;
    rp.dstRepStride  = dstStride / 8;
    rp.src0RepStride = 0;                    // ★ 广播：每迭代重读同一段
    rp.src1RepStride = span / 8;
    MulAddDst(obj[dstBase + j*dstStride], Sm[vecBase], Sm[tCoefD], np, mc, rp);
}
```

## 2. 为什么逐 bit 相同

1. `M1DRowBatchInit`(:3878) 建表 `tab[q] = 4*q`，而 `Gather` 的 `srcOffset` 单位是**字节**
   ⇒ `tRep` 就是**恒等表**，`tVec` 是 `[vecBase, vecBase+span)` 这 `span` 个 float 的原样副本
   （`:3890-3892` 的 `j>=1` 块是逐字自复制）。读基址 + `src0RepStride=0` 读到同一批值。
2. `tCoef`(:3880) 是 `Duplicate(tCoef + j*span, 4*j, np)` ⇒ 第 `j` 块的偏移恒为 `4*j`
   ⇒ `tCoefD` 第 `j` 行 = `coef_j` × `span`。`src1RepStride = span/8` 逐行前进 ✓。
3. `mask` 是**每次迭代**的元素数（官方例：`mask=64, repeatTime=4` ⇒ 256 元素）。
   BlkStride/RepStride 的单位是 **32 B DataBlock = 8 个 float**。
   `M1DSmPad(n)` 恒为 8 的倍数、`vst` 恒为 16 的倍数 ⇒ `span` 恒为 8 的倍数。
4. 两个调用点都满足 `dstStride == span`（段 1 是 `pad,pad`；段 5 是 `vst,rbSpan` 且 `rbSpan == vst`）。

## 3. 真机 A/B（同一会话、同一次编译链、5 进程 × `rpt=20`，取 `[BEST]` 最小值）

| 形状 | base | **v2** | Δ | 残差（与 base 逐位相同） |
|---|---|---|---|---|
| n=15 | 0.0620 | 0.0567（其余样本 ≈0.0621） | ≈−1 % | `1.150e-06 / 4.040e-07` |
| n=16 | 0.0632 | 0.0635 | +0.5 %（噪声带内） | `1.151e-06 / 3.113e-07` |
| **n=50** | 0.2830 | **0.2553** | **−9.8 %**（5 个样本与 base 完全不重叠） | `1.714e-06 / 7.746e-07` |
| **n=64** | 0.4206 | **0.3710** | **−11.8 %**（同上） | `2.526e-06 / 8.255e-07` |

v1（只放开 `span == 64`）也测过：n=64 **−11.5 %**、n=50 **−3.1 %**、n=15 未动，残差同样逐位相同
⇒ **门控放开（v1→v2）在 n=50 上另外换来 −6.7 %**（段 1 的 `span=pad=56` 也能走快路了）。

## 4. 平台（SID `6ae8dc371dac5d235b112bc2`，12/12 Pass）

| tc | n | base `6ae89219` µs | **v2 µs** | Δ |
|---|---|---|---|---|
| tc02 | 64 | 439.98 | **387.60** | **−11.9 %** |
| tc08 | 64 | 448.25 | **395.01** | **−11.9 %** |
| tc05 | 50 | 288.46 | **257.92** | **−10.6 %** |
| tc11 | 50 | 290.82 | **260.74** | **−10.3 %** |
| tc01 | **16** | 50.65 | 49.87 | −1.5 % |
| tc07 | **16** | 51.76 | 50.96 | −1.5 % |
| tc04 | **15** | 47.48 | 46.54 | −2.0 % |
| tc10 | **15** | 47.00 | 45.90 | −2.3 % |
| tc03 | 256 | 189 314.11 | 192 034.99 | 噪声（本路径不执行，位指纹相同） |
| tc09 | 256 | 186 653.00 | 188 377.66 | 噪声 |
| tc06 | 200 | 12 276.40 | 12 839.77 | 噪声 |
| tc12 | 200 | 12 591.47 | 13 220.36 | 噪声 |

**Σ 4.1588 → 4.3787（+0.2199，+5.3 %）⇒ `res.py` 口径 30.01 → 31.60，榜面 28.94 → 30.11。**

## 5. 先例与风险

- **`src0RepStride = 0` 在厂商发货代码里有先例**：`gitee.com/ascend/ascendc-api-adv`
  的 `ascend_antiquant_impl.h:149-152`（`src1RepStride = 0`, `repeatTime = K ≫ 1`）。
  官方表述：「Repeat stride 取值为 0 时，矢量计算单元会对首个连续的 8 个 datablock 进行反复读取」。
- 本条路径把「零 stride」第一次用在 **3 操作数 `MulAddDst`** 上 —— 文档与示例都没覆盖，
  **是这次真机实测把这一格补上的**（BUILD_OK + 3/3 形状逐位 + 两格 −11.9 %）。
- hostsim 侧 `tools\hostsim\kernel_operator.h` 里 `BinaryRepeatParams` 与 repeat 形式的
  `MulAddDst` 是**按官方伪代码逐字实现的**（不是空壳），所以 12/12 逐位相同是真证据。

## 6. 踩过的坑（第一版 v3 的教训，别再犯）

把系数表 `tCoef`（span 布局）**原地**改成「一块一系数」的 tab8 布局 ⇒ **段 1 立刻坏掉**
（hostsim 连特征值都错：`lam_err 2.87`）。原因是 `tCoef` 还有两个消费者：

1. `M1DALineSolve` 里 `Gather(Sm[RBD], Sm[tA + k*pad + k + 2 + done], SmU[RBC], ...)`
   之后按 `rbo + q*pad` 行走（段 1 的行合批）；
2. `M1DALineInvit(..., RBR, RBC, RBV, mr)` 的逆迭代行合批。

⇒ 任何要改 `tCoef` 形态的方案必须**另开区域**（见 v3：`RB8 = RBP + rbSpan`）并同步
`M1DALineRbM` 的 `room` 与 `M1DALineRbFloats` 的 UB 账。

## 7. 复现

```
py -3 work\w599\mk2.py                  # 生成 v2（含 base md5 断言 + roundtrip 自证）
py -3 work\w573\suite_cmp.py --variant D:\cann2026\work\w573\ns6 --variant D:\cann2026\work\w599\v2
# 真机：work\w599\ab9.sh（上机为 /mnt/workspace/ab9sh.py，日志 _a9.txt）
```
