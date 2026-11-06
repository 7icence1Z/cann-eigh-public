# w492-pkg3 — 让 MIX 活下来，并量出真机 AIV 块数（NOTE）

> 仓库内记录。源码 `work\w492\pkg3\`，生成器 `work\w492\gen_p3.py`（带 base md5 反向断言 + 单点锚点断言）。

## 问题（pkg2 = `6ae4155c1dac5d235b2d1097` Wrong Answer 复盘）

```
tc01 n=15  Pass   68.20 µs
tc02 n=64  Wrong Answer  78.75 µs   （s5g 771.34 µs ⇒ 1/9.8，"几乎什么都没干"）
tc03..tc12 Skipped
```

| 变量 | s5g (12/12, 32.26) | pkg1 | pkg2 |
|---|---|---|---|
| `SetBlockDim` | 20 | 20 | 20 |
| `needGmWs` | `n>64` | `n>50` | `n>64` |
| MIX | 无 | 有 | 有 |
| 首个 WA | — | n=50 | n=64 |

⇒ **`SetBlockDim(20)` 单独干净（s5g 12/12）**，pkg1 与 pkg2 唯一共同新增变量是 **MIX**。
⇒ **MIX 一旦翻开，n>16 的向量路径就废。这是硬门。**

**归因**：本 kernel 的 AIV 主体 3 500 行**没有任何 `ASCEND_IS_AIV` 守卫**。MIX 一开，AIC 会去执行整段
向量代码。小 n 侥幸活下来是因为 UB 占用只有几百 float（n=15 的 `aLine` 极小）；n=64 的 `aLine` 是
`M1DALineFloats(64)` = 2·64·64+8+…+12·64+… ≈ 12 672 float ≈ 50 KB，被破坏就出垃圾。
`w480-mixmap-*` 能过是因为那是**从零写的探针工程**，AIV 侧只有几句 —— 不能拿它类推 3 500 行存量代码。

## pkg3 只改三处（全在 kernel；host/tiling 从 s5g **逐字节**复制）

1. `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` → `KERNEL_TYPE_MIX_AIC_1_2`，**位置不动**（`Process()` 内）；
2. 在 AIV 主体最开头（`const int64_t blkIdx = GetBlockIdx();` 之前）加
   `if (!ASCEND_IS_AIV) { return; }` ⇒ **AIC 什么都不做直接退出**。
   **pkg3 里没有任何 cube 代码**：无 `MatmulImpl`、无 `SetHF32`/`SetMadType`、无 `GetSubBlock*`
   （生成器里对这四个字串做了**硬断言**，出现即 GEN FAIL）；
3. 在 n==15 加纯标量计时探针，量真机 `GetBlockNum()`：
   ```
   for (k < blkNum * 2000) { acc += (k & 1); tI(0) = acc; }   // 每次迭代一次 UB 写，不可优化掉
   ```
   `blkNum=20 → +40~80 µs`，`blkNum=40 → +80~160 µs`，tc01 基线 66.64 µs ⇒ 两者一目了然。

## 探针**为什么**不可能污染结果（五重保险，且已逐字节验证）

1. 只写 `tI` 的第 0 个 slot。`tI` 大小 `iFloats = 6*(n+8)`（`:7466`）= **138 个 int32** @ n=15，`InitBuffer` 在 `:7554`；
2. **整个 `tI` 在 `:7676` 被清零**（`for j < 6*(n+8) it.SetValue(j, 0)`），而探针插在 `:7559`（最后一个
   `InitBuffer`）之后 ⇒ **在清零之前**，留下的任何值都会被覆盖；
3. 探针**自己把 `tI(0)` 还原成 0**，所以缓冲区状态两种情况下完全相同；
4. `tI` 本来就不进 dump（hostsim 只写 `hdr + A + W + V`）；
5. 门控 `n == 15` ⇒ n=16/50/64/200/256 根本不执行。

**逐字节实测**（探针在 n=15 **真实执行**，不是被编译掉）：

```
n=15  b=1   1868 B   IDENTICAL  ff357243e62c74aeee906980c1315002
n=16  b=1   2120 B   IDENTICAL  0da7a22b7a0c088bafa764560f7df2cd
n=50  b=3  60608 B   IDENTICAL  cdc84c30da53de731a87ed1991b93d3b
n=64  b=1  33032 B   IDENTICAL  c8183b83255fe66d757b0ff38bae3b7f
n=200 b=2 641608 B   IDENTICAL  eb8cc850f584f0bd0bf239717396b765
n=256 b=4 2101256 B  IDENTICAL  d118afe48dca3a064b59e9842468b9f4
failures = 0 / 6
```

## md5（`work\w492\pkg3\`）

base 断言：`variants\w486-s5g\linalg_eigh.cpp` = `2c814ddec12691d070da630aa84f8afc` ✅
host 与 tiling 头**与 s5g 逐字节相同**：`31efbff6b7c203eee4d967f6168d8fe2` / `5889a5f8231b7f5810d830554ba2cb27`

```
4b962bf68579a72538511404c5ee7ebf  CMakeLists.txt                       390 B
8fe847f485347a13c04f6faca721c014  op_host/CMakeLists.txt                599 B
31efbff6b7c203eee4d967f6168d8fe2  op_host/linalg_eigh.cpp              4764 B   (= s5g)
a24f638f4d4a7bcc75a0c6b287d9dc67  op_kernel/CMakeLists.txt              293 B
8aa2ea88c01a155eb75ab86236a85ec3  op_kernel/linalg_eigh.cpp          352453 B   (base+1123 B)
5889a5f8231b7f5810d830554ba2cb27  op_kernel/linalg_eigh_tiling.h      1673 B   (= s5g)
c6c571dd0ab2d307eeca93a2df4fa32b  op_kernel/tiling_key_linalg_eigh.h   320 B   (= s5g)
```

本地 **8/8 PASS**，指标与 s5g 逐位相同。

## 判据（一枪三读）

| tc01 | 其余 | 结论 |
|---|---|---|
| +40~80 µs | 全 Pass | **MIX 安全，AIV 数 = 20** ⇒ pkg4 以 20 为并行度上 cube |
| +80~160 µs | 全 Pass | **MIX 安全，AIV 数 = 40** ⇒ pkg4 以 40 上 cube |
| ±2 µs 不动 | 任意 | 循环被优化掉 / `ASCEND_IS_AIV` 在真机不成立 ⇒ 换写法重发 |
| 任意 | 仍有 WA | 守卫不够 ⇒ 真机 UB 是 AIC/AIV 共享，pkg4 须先把 UB 预算砍半 |

## ⚠️ 代价：探针不是免费的，而且**命中两个 case 不是两个**

- 12 个用例 = **6 个 n × 2**（n=15/16/50/64/200/256 各两个，来自 73.48/64.97/498.14/786.97/19 426/214 921 六个时间对 12 格）。
  **`n == 15` 会同时命中那两个 n=15 的用例**，不是只有 tc01。
- tc01 tbest = 44.44 µs，s5g 实测 66.64 µs ⇒ ratio 0.667 ⇒ **5.56 分**。加 +40~80 µs 后 ratio 0.416~0.302
  ⇒ 2.52~3.47 分；加 +80~160 µs 后 ⇒ 1.63~2.52 分。
  ⇒ **单个 n=15 用例损失 2.1~3.9 分，两个合起来 4.2~7.8 分。**
- 若不想付这么多：把 `PER_BLK` 从 2000 改成 **500**，Δ 变成 20 µs vs 40 µs（仍 ≫ 2 µs 噪声），
  总损失降到约 1.0~1.9 分。

## 依赖 `EIGH_UB_USABLE` 的 gate 全表（`EIGH_UB_USABLE = 188416`，tiling 头 `:7`）

| # | 位置 | 判据 | 作用 |
|---|---|---|---|
| 1 | `:7499` | `secRoomB = EIGH_UB_USABLE - secBaseB` | 镜像/切块空间的余量 |
| 2 | `:7504` | `secFits = (secBaseB + secWant*4 <= EIGH_UB_USABLE) && (4*secAddB <= secRoomB)` | 不够则 `secFloats = 8`（镜像关，退标量） |
| 3 | `:7509` | `if (n > 256 \|\| (sum_floats*4 + iFloats*4) > EIGH_UB_USABLE) return;` | **总预算早退**（pkg1 的 n=50 WA 嫌疑点） |
| 4 | `:7550`–`:7559` | `InitBuffer` ×10（tA/tQ/tw/tM1/tI/tQb/tSz/tSv/tSec/tSm） | 真正的预算消费者 |
| 5 | `:7570` | `smUb && (Sm.GetSize() < M1DSmFloats(n) \|\| Q.GetSize() < n*n \|\| W.GetSize() < n)` | 运行期自检 |
| 6 | `:7574` | 同上，`aLine` + `M1DALineFloats(n)` | 运行期自检 |
| 7 | `:7578` | 同上，`n2Ub` + `M1DN2Floats(n)` | 运行期自检 |

参与 `:7509` 求和的分量：`aUbFloats`(:7464)、`qUbFloats`(:7465)、`n`、`m1Floats`(:7461)、`qbFloats`(:7478)、
`szFloats`(:7485)、`svFloats`(:7486)、`secFloats`(:7505)、`smFloats`(:7507-7508)、`iFloats`(:7466)。

三个 helper（砍半时必须一起收的公式）：

| helper | 位置 | 公式 |
|---|---|---|
| `M1DSmPad` | `:3354` | `((n + 7) / 8) * 8` |
| `M1DSmFloats` | `:3372` | `3*n*pad + 7*pad` |
| `M1DALineFloats` | `:3668` | `2*n*pad + 8 + M1DALineVpFloats(n) + 12*pad + M1DALineS6Floats(n)` |
| `M1DN2Floats` | `:4152` | `7 * M1DSmPad(n)` |

注：`M1DALineFloats` 还依赖 `M1DALineVpFloats` / `M1DALineS6Floats` 两个未展开的公式；
整个文件**没有**任何 `static_assert` 涉及 UB 预算（唯一的 `static_assert` 在 tiling 头，管 `EighGmSliceFloats(256)*4 < 4 MB`）。
⇒ 若 UB 必须砍半，需要改的是上表 7 个 gate + 4 个 helper，**`smFloats` 那一行（`:7507-7508`）是总开关**。

## 风险

1. `!ASCEND_IS_AIV` 取反写法：shim 里宏自带括号（`kernel_operator.h:63` `#define ASCEND_IS_AIV (true)`），本地编译通过；
   真机若宏不是可取反的表达式则 CE —— 备选写法 `if (!defined(...))` 不可用，应改 `#if !ASCEND_IS_AIC` 的块写法。
2. 探针耗时按每次迭代 ~2 ns 估；若真机 `SetValue` 更慢，Δ 会更大（方向无害，只会更容易与 0 区分）。
3. 探针插在 `:7559` 之后，`blkNum` 已在 `:7437` 定义 ⇒ 作用域没问题。
