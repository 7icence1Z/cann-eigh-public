# w607-vT —— Sturm 行循环 3 条链上 op -> 2 条：对角铺行批量化（Level-0 Add repeat=n）

> **[骨架]** 本文件由 `work\w480\note.py` 建立；下面的「说明」段需要负责的 agent 补写。
> 底座：`w607-vS`。

## 说明

<!-- TODO: 底座是哪一版、改了什么（函数/行）、为什么改、预期效果、已知风险 -->

<!-- VREC:AUTO -->

## 自动记录（勿手改，由 `work\w480\note.py` 生成）

- `linalg_eigh.cpp` md5 `-` (0 B)
- `op_host_linalg_eigh.cpp` md5 `b0339982596d39310d6feaec6c50904c` (12,500 B)
- `linalg_eigh_tiling.h` md5 `-` (0 B)
- `tiling_key_linalg_eigh.h` md5 `-` (0 B)

- 底座 `w607-vS`（无法 diff）

### 真机提交

**未提交过**（`RESULT.md` 不存在）。

<!-- /VREC:AUTO -->

---

## 作者手写：为什么改、怎么想到的、验证到什么程度（2026-11-03 09:1x，生成变体那一刻）

### 底座
`work\w607\vS`（kernel md5 `76053f50fbced80d196ea7e1db5e55cd`，365 604 B，
平台 SID `6ae9239e1dac5d235b826d50`，Σ 5.0539 / 榜面 33.76）。
本变体 kernel md5 **`58dcfc508c1def90dc5311b3d8998aef`**，367 396 B（+1 792 B）。
四个文件里只有 kernel 变了：host / tiling.h / tiling_key.h 与 vS 逐字节相同
（`b0339982…` / `9114b0be…` / `20c1527b…`）。

### 怎么发现的
`vS` 的 Sturm 行循环（`op_kernel\linalg_eigh.cpp` 原 L4379-4383）是：

```cpp
for (i = 1; i < n; ++i) {
    Adds(PM + i*64, NMD, cs[i], 64);              // A_i = (-x) + d_i
    Div (WD,       E2 + i*64, PM + (i-1)*64, 64); // quot = e²_i / piv_{i-1}
    Sub (PM + i*64, PM + i*64, WD, 64);           // piv_i = A_i - quot
}
```

`vS` 的注释当时写的是「**只有 `Div`->`Sub` 在关键路径上** ==> 链长 2n + 常数」。
这个论断被我这一轮**实测证否**：

* `Adds` 的源操作数 `NMD` 是循环不变量、`cs[i]` 是标量，所以它**数据上**不依赖 `piv_{i-1}`；
* 但它**写** `PM[i]`，而 `Sub[i]` 也**写** `PM[i]` ==> 与链上的 `Sub[i-1]` 构成 **WAW**；
* in-order 发射下这条 `Adds[i]` 无法被提到 `Div[i]` 之前（`Div[i]` 要等 `Sub[i-1]`）。

算术反推也吻合：`vS` 的 lambda 块实测 **82 ns/行/遍**，而链上向量 op 单价 **27 ns**
（ab20/ab22 定案），82 / 27 = **3.04** —— 确实是 3 条链上 op，不是 2 条。

### 改法（4 处，算术逐位不变）
1. `M1DSturmNeed` 加 `8*n`（铺开表 D8 的预算）。
2. `M1DSturmScan` 签名 `const float* cs` -> `int64_t D8`；开头一条 **Level-0 `Add`
   的 repeat 形式**把全部 n 行一次铺完：
   ```
   Add(PM, NMD, D8, mask=64, repeat=n, {dstBlk=1, src0Blk=1, src1Blk=0, dstRep=8, src0Rep=0, src1Rep=1})
   ```
3. 行循环删掉逐行 `Adds`，只剩 `Div` + `Sub`。
4. `M1DSturmMultiSec` 分配 `D8 = MK + 8`，并**一次**填好
   （`Duplicate(Sm[D8 + i*8], cs[i], 8)`，每行一个 32B 块内 8 份 `cs[i]`）。
   `cs[i] = -(d_i + bias)` 跨二分遍不变 ==> 整次求解只填一次，**每遍零成本**。

D8 的地址数学：块 i 内 8 个元素都是 `cs[i]`；`src1BlkStride = 0` 让一个 repeat 内
8 个 DataBlock 全读同一块，`src1RepStride = 1` 让每个 repeat 前进一块 = 下一行的 `cs`；
`src0RepStride = 0` 让每个 repeat 重读同一段 64-lane 探针行 `NMD`。
**这个 stride 形状不是新语义** —— 同文件 L3959 的 `MulAddDst` 用的就是
`src0RepStride=0` + `src1BlkStride=0` + `src1RepStride=1`，而且已经真机 12/12 跑过
（历史上 v1/v2 靠 `src0RepStride=0` 拿到 n=64 −11.8% / n=50 −9.8%）。

UB：`need = 2n·64 + 264 + 8n` = n=64 时 **8 968 <= 12 800**
（借自 `M1DALineInvitFloats(n) = 3·n·vst + 8·pad`），**零新增 UB**，
不改 `M1DALineFloats` 的任何一个加数。

### 正确性
* hostsim `--suite`：**12/12 PASS**，且 n=64 `1.87e-06 / 4.71e-06 / 7.32e-07`、
  n=50 `2.16e-06 / 3.63e-06 / 6.92e-07` —— 与 `vS` **末位相同**。
* `suite_cmp` vs vS：**12/12 BITWISE-SAME**（payload md5 全部相等）。
* 真机 ab24：四个形状的 `max|AV-VL|` 与 vS **完全相同**
  （1.150e-06 / 1.151e-06 / 1.258e-06 / 2.041e-06）。
  ⇒ 这是「只改执行形态、不改算术」的变体，逐位等价是设计出来的，不是碰巧。

### 风险
唯一的真机不确定性是那组 stride 组合（`src1BlkStride=0` + `src1RepStride=1` +
`src0RepStride=0`）的接受度。ab24 已经在 n=15/16/50/64 上 build+run 通过且残差不变；
n=200/256 根本不进 `M1DALineSolve`（Sturm 门是 `n >= kSturmMinN = 49` 且只在 aLine 路径），
hostsim 对这两格也是 BITWISE-SAME。

### 实测（真机 ab24，5 样本中位，同窗口重测 vS 对照）

| n | vS 中位 (ms) | vT 中位 (ms) | Δ |
|---|---|---|---|
| 15 | 0.0633 | 0.0623 | −1.6 % |
| 16 | 0.0645 | 0.0644 | −0.2 % |
| **50** | 0.1926 | **0.1823** | **−5.35 %** |
| **64** | 0.2462 | **0.2351** | **−4.51 %** |

（MIN 口径：n=50 0.1921 -> 0.1760 = −8.4 %；n=64 0.2460 -> 0.2336 = −5.0 %。）
n<=16 是逐位等价的格子，**+1 792 B 的源码增量没有惩罚**（对应「4 % 步进价」这次没被触发）。

### 平台
SID `6ae9416d1dac5d235bb962fd`，**12/12 Pass**，**Σ 5.1470**（vS 5.0539），
榜面 **34.34**（vS 33.76，**+0.58**，名次仍第 4）。
四格 n=50/64 平台实测 −5.0 %～−5.4 %，与真机测量一一对应。
n<=16 四格平台反了 −1.1 %～−1.7 %（真机小 n 只有 −0.2 %～−1.6 % 的抖动区间，
平台这次落在坏的一侧），但被 n=50/64 的收益盖过。

### 还剩下的（没做，留档）
理论上这条递推的链长下界就是 **2 条 op/行**（除法 + 减法），本轮已经打到下界。
想再降只能换数学（把 `piv_i = A_i - e²/piv_{i-1}` 变成不需要逐行除法的形式），
或者减少遍数 `kSturmRound`（`vS_r15` 用 16 遍只值 +0.05 Σ，且 lambda 余量从 39× 掉到 3×）。
