# W571y — 910B/AscendC：归约结果能否留在矢量域直接喂给下一个矢量操作（DDOT 类）

> **任务**：只回答一个问题——**910B / AscendC 能不能让一个归约（`ReduceSum` / `DDOT` 类）的结果留在矢量域，直接当另一个矢量操作的输入，而不落回标量？**
> **取证对象**：`D:\cann2026\work\w646\pkgB1\op_kernel\linalg_eigh.cpp`（272 575 B / 6 519 行 / md5 `b86cd8ebb3b0f99c0c34ebd1340d87e1`，只读）。文中所有 `:NNNN` 行号仅对该 md5 有效。
> **替身**：`D:\cann2026\tools\hostsim\kernel_operator.h`（108 218 B / 1 999 行 / md5 `b026e2779d904251f75f26cdb240b0d5`）。**注意：任务书给的 `work\w646\tools\hostsim\` 不存在，真路径在仓库根 `tools\hostsim\`。**
> **纪律**：每个结论带 `[实测]`/`[推算]`/`[模型]`/`[查不到]`。查不到就写查不到，不用类比填坑。**本文件只读源码、只新增本文档；未修改 `work\`，未提交，未上板。**

---

## §0 一句话判决

**有条件可行（置信度：中高）。**

精确表述分两半，两半都必须说，否则会误导：

1. **"不落回标量"——做得到。** 归约结果本来就落在 UB 里一个 1 元张量（`ReduceSum` 官方输出长度就是 `1 element`），代码随后用 `Sm.GetValue(R0)` 把它取回标量是**代码自己的选择，不是 API 强制**。只要不改用 `GetValue`，这个值始终在矢量域（UB）里，后续矢量指令可以直接读它。`[实测]`（源码 `:3906`→`:3911`）+ `[官方文档]`
2. **"直接当标量用"——做不到。** 910B 上**不存在**"矢量域标量乘"原语。`Muls` / `Adds` / `Axpy` 的标量形参是 `const T&` / `T`（GPR 里的值），**必须**先落标量。唯一能把 `LocalTensor` 单点元素当标量吃的接口族（`Adds/Muls/Maxs/Mins/Subs/Divs（灵活标量位置）`）在官方支持矩阵里明确写 **`Atlas A2系列产品：不支持`**。`[官方文档，两页交叉验证]`

⇒ **可行的形态不是"归约结果当标量"，而是"归约结果当张量"**：把 1 元张量**广播成 n 元张量**（`Gather` 全零偏移表 / `Brcb` / `*RepStride=0`），然后用 `Mul` / `MulAddDst`（张量×张量）替掉 `Muls` / `Axpy`（标量）。全程 V 管道内部、同管道保序，**不需要 `V_S` 排空**。

⇒ **同步对从 `197` 降到 `64`（任务书乐观）/ `73`（保守）是可达的**，但**地板由 `:3913` 的数据相关早退钉死，不是由 API 钉死**：那条 `if (xn == 0.0f) { … continue; }` 在矢量化后要么每列取一次标量（留 1 对/列），要么改成 `Select` 无分支——**而后者数值不等价，会动一个 12/12 Pass 的包**。这是本报告最重要的一条边界。

**置信度拆解**：`ReduceSum` 输出在 UB、`Muls/Axpy` 吃标量、灵活标量位置 A2 不支持、`Gather` 伪代码无"偏移互异"约束——**四条都是官方文档原文，高置信**。`Gather` 全零偏移表在 910B 上真能被接受——**只有 8 个零的先例，[查不到]，这是唯一需要一次上板才能定生死的地方**（见 §3/§6）。

---

## §1 `ReduceSum` 的输出形态：落在哪、怎么用

### 1.1 官方定性：输出长度 `1 element`，`dst` 是 `LocalTensor`（不是返回值）

官方《归约计算概述》表 1 明确列 `ReduceSum` 的**输出长度 = `1 element`**，与 `ReduceDataBlock`（1 element/DataBlock）、`ReduceRepeat`（1 element/repeat）并列。`[官方文档]`

《ReduceSum》页给的三个原型（Level-2 连续 + Level-0 两式）：

```cpp
// tensor 前 n 个数据计算（Level-2）
template <typename T, bool isSetMask = true>
__aicore__ inline void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                                const LocalTensor<T>& sharedTmpBuffer, const int32_t count);
```

- `dst`：输出，类型 `LocalTensor`，**支持的 TPosition 为 VECIN / VECCALC / VECOUT**（即普通 UB，没有"必须落到特定位置"的要求）。
- `sharedTmpBuffer`：`LocalTensor`，"指令执行期间存储中间结果"——**不是输出**。
- 官方示例的输出是 `dst_gm: [288. 0. 0. …]`：**只有第 0 个元素有值**。`[官方文档]`

⇒ **结论 1**：`ReduceSum` 的产物是"UB 里一个 1 元张量"，天然就在矢量域。没有"归约输出必须落标量"这回事。

### 1.2 官方还有一条旁证：结果同时在特殊寄存器里

《GetReduceRepeatSumSpr(ISASI)》——"获取 `ReduceSum` 接口的计算结果"，原型 `template <typename T> __aicore__ inline T GetReduceRepeatSumSpr()`，**返回标量 `T`**，正文写"计算结果以**全局变量形式存储**，可以随时调用获取"。`[官方文档]`

- 产品支持：Ascend 950 / A3 / **A2 支持**；Atlas 训练系列 / 推理系列 / 200I/500 A2 **不支持**。
- 约束："仅支持配合 `ReduceSum` 的 tensor 前 n 个数据连续计算接口使用"。

⇒ 这条说明**归约的天然落点是特殊寄存器（SPR），UB 里的 `dst[0]` 是第二次搬运**。`[推算]`
⚠️ 但 `GetReduceRepeatSumSpr` 返回的是 `float`，**仍然是标量**，救不了本问题；它只是 `Sm.GetValue(R0)` 的一个替代取法。它是否比 UB 取数便宜，`[查不到]`（见 §7）。

### 1.3 源码里 `:3906` 的实际形态

```cpp
:3840   const int64_t R0 = CD + pad;                        // R0 是 8 float = 32 B 对齐
:3904   AscendC::Mul(Sm[T1], Sm[tA + k*pad], Sm[tA + k*pad], np);
:3905   AscendC::Duplicate(Sm[T1], 0.0f, k + 2);            // 只留 [0, k+1] 参与
:3906   AscendC::ReduceSum(Sm[R0], Sm[T1], Sm[P3], static_cast<int32_t>(np));
:3907   SetFlag<HardEvent::V_S>(evS);                        // ← 排空 #1
:3908   WaitFlag<HardEvent::V_S>(evS);
:3909   dk = Sm.GetValue(tA + k*pad + k);
:3910   x0 = Sm.GetValue(tA + k*pad + k + 1);
:3911   xn = SqrtScalar(Sm.GetValue(R0));                    // ← 值在 UB 里，被取回标量
```

- 用法形态：**Level-2 `count` 形式**，`count = np = 64`；`dst = Sm[R0]`（UB 中 1 个 float），`sharedTmpBuffer = Sm[P3]`。
- 对齐：`pad = M1DSmPad(n) = ⌈n/8⌉·8`（`:2783`），故 `R0 = CD + pad` 是 8 float 的整数倍 = **32 B 对齐**，满足 `Gather` 对 `src` 的 32 B 对齐要求。`[推算]`
- `:4021` 的第二处同形：`AscendC::ReduceSum(Sm[R0], Sm[T3], Sm[P1], np)`，`:4022-4024` 同样是 `V_S` + `GetValue`。

⇒ **结论 2（本报告最硬的一条实证）**：**值在 `:3906` 执行完之后就已经躺在矢量域（UB 的 `Sm[R0]`）里了。`V_S` 排空 + `GetValue` 是为了把它搬进标量寄存器去做 `SqrtScalar`/`Div`/符号判断，是主动放弃矢量域，不是被迫。** `[实测]`

### 1.4 ⚠️ 一条必须记账的官方警告

官方《归约计算概述》对 A2/A3 明写：

> `ReduceSum`——**该接口内部通过软件仿真实现**，性能可能不及硬件指令实现的 `ReduceDataBlock` 和 `ReduceRepeat` 接口，**不推荐对性能敏感的场景使用**。该接口能通过一次调用得到归约结果，且支持更长的输入数据，适合用于**需要快速验证实现**的场景。

`[官方文档原文]` 这条直接压制 §4 的净收益估计：`ReduceSum` 本身可能就不便宜，**用 `Gather`（≈17 拍）换一次 `V_S`（55~162 拍）纸面上赚，但"软件仿真"的实现代价未知**。这一条与 §1.2 的 SPR 设计互相印证——`ReduceSum` 很可能是"硬件归约 + 软件收尾"的组合。

---

## §2 三条候选"矢量域标量广播"机制

先钉死一件事：**任务书假设的那条路（`Muls` 直接吃归约结果）在 910B 上是死的。**

### M0 — "矢量域标量乘"原语：**不存在**（唯一存在的那个 A2 不支持）

`Muls` 官方原型：`Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src, const T& scalarValue, const int32_t& count)`，第三个参数是 **`const T&`（标量值）**。`Adds` 同构；`Axpy(dst, src, T scalar, count)`（替身 `:555-560`）同构。⇒ 双目标量类接口**天然要求 GPR 里有值**。`[官方文档 + 替身源码]`

唯一能破局的是"**灵活标量位置**"族——官方原文："标量输入**支持配置 LocalTensor 单点元素**"，原型把标量参数泛化成 `const V&`（`LocalTensor` 或标量），示例直接写：

```cpp
AscendC::Muls(dstLocal, src0Local, src1Local[0], 512);   // src1Local[0] 当标量！
```

**但支持矩阵是**：

| 接口 | Ascend 950PR&950DT | Atlas A3 | **Atlas A2** | 训练系列 |
|---|---|---|---|---|
| `Muls（灵活标量位置）` | 支持 | **不支持** | **不支持** | 不支持 |
| `Adds（灵活标量位置）` | 支持 | **不支持** | **不支持** | 不支持 |

`[官方文档，两页均逐字核对]` ⇒ **这条路在 910B 上直接关闭。** 这是 §5 的"死在哪个 API"。

> 顺带否掉一个候选：官方《基础算术》目录里**没有 `Dot` 接口**（tensor×tensor 只有 `Add/Sub/Mul/Div/Max/Min`，标量类只有 `Adds/Muls/Maxs/Mins/Subs/Divs`）。点积只能"`Mul` + `ReduceSum`"自己拼，正是本文件的做法。`[官方文档：基础算术索引页]`

### M1 — `Gather` + 全零偏移表（**推荐主路**）

官方《Gather》伪代码（原文）：

```python
dst[i] = src[(srcBaseOffset + srcOffset[i]) // inputType.itemsize]
```

- **没有**"偏移必须互异""偏移必须递增""必须是置换"之类约束。`srcOffset` 单位是**字节**，`srcBaseOffset` 单位也是字节且须按元素位宽对齐。
- A2 每次迭代收集 **8 个 DataBlock**，fp32 下 = 64 元素/迭代 ⇒ **`count = n = 64` 恰好 1 个 repeat**（不需要 `repeatTime` 形式）。
- 约束：`dst` / `src` / `srcOffset` **起始地址 32 B 对齐**；**不支持源操作数与目的操作数使用同一块内存地址**；`repeatTime ∈ [0, 255]`；**Atlas 训练系列不支持 Gather，A2 支持**。

`[官方文档]`

于是：

```cpp
// 一次性建好（循环不变，摊销 ~0）：
AscendC::Duplicate(SmU[ZTAB], 0u, 64);                       // 64 个零偏移，256 B
// 每列：
AscendC::ReduceSum(Sm[R0], Sm[T1], Sm[P3], np);              // 值进 Sm[R0]
AscendC::Gather(Sm[BC], Sm[R0], SmU[ZTAB], 0u, np);          // 广播成 np 份，无标量
AscendC::Mul(Sm[T], Sm[src], Sm[BC], np);                    // 张量×张量，替掉 Muls
```

- 成本：`Gather = 4.97 + 12.0×repeat`（官方成本表 `cce_cycle_profiles.csv`）⇒ **1 repeat ≈ 17 拍**，对比一次 `V_S` 排空 **55~162 拍**。`[模型]`
- 对齐可行性：`Sm[R0]` 已 32 B 对齐（§1.3）；`ZTAB` 用 `Duplicate` 建，可按 32 B 对齐分配；`BC` 与 `R0` 不同地址（满足"不同址"约束）。
- 表建一次的开销：`Duplicate` 对 `uint32_t` 本文件已有先例（`:3191` `:3199` `:3200`），无新增风险。`[实测]`

### M2 — `Brcb`（可作备路，但要多一步）

官方伪代码：每次迭代取 `src` 的 8 个元素，**每个元素铺满一个 DataBlock（32 B）**；fp32 下 8 元素 → 64 元素。

- **硬约束**：`src` 元素个数**不小于 `8 × repeatTime`** ⇒ **单点广播不能直接用 `Brcb`**（它至少要 8 个源元素）。
- 硬约束：`BrcbRepeatParams.dstBlkStride` **不支持设为 0**（"可能产生未定义行为"）。
- A2 支持 `Brcb`（`int16/uint16/half/bfloat16/int32/uint32/float`）。

⇒ 要用 `Brcb` 得先 `Gather(count=8)` 造出 8 个相同值，再 `Brcb` 铺到 64 —— **两步，不如 M1 一步**。仅在 M1 的"64 个偏移全同"被硬件拒绝时才启用（此时 `count=8` 的 `Gather` 正好是本文件已验证的先例，见 §3）。

### M3 — `srcXBlkStride=0` + `srcXRepStride=0`（可与 M1 组合）

本文件已在用这个形态，且**替身注释记录真机 12/12 通过**：

```
:3973-3979  rc.src1BlkStride = 0;  rc.src1RepStride = 1;   // n>16 臂，A[k] 行按重复广播
:3992/:3998 AscendC::MulAddDst(sP0, Sm[aRow], Sm[rbo], np, yw, rc);
替身 :633-639 注释："src0RepStride=0 / src1BlkStride=0 / src1RepStride=1 已过真机 12/12（kernel L3959）"
```

`[实测：源码]` + `[实测：替身注释]`

- 它广播的是"一个 block 的 8 个 lane"，所以**要求那 8 个 lane 装的是同一个值**。
- ⚠️ 不能指望 `ReduceSum` 帮你把 `Sm[R0][1..7]` 填成同一个值：官方示例输出是 `[288. 0. 0. …]`，`[1..7]` 是 **0**。若用 `srcRepStride=0` 直接读 block0，会广播出 `[s, 0, 0, 0, 0, 0, 0, 0]` —— **错**。`[推算]`
- ⇒ 必须先用 `Gather(count=8)`（本文件已验证先例）把 8 lane 填成同一个值，再走 stride 形式。即 **M1 与 M3 组合**。

### 机制小结

| 机制 | 是否需要落标量 | A2 支持 | 每列成本 | 先例强度 |
|---|---|---|---|---|
| M0 `Muls/Adds（灵活标量位置）` | **否** | **不支持** | — | — |
| **M1 `Gather` 全零表** | **否** | 支持 | ~17 拍/repeat | 中（count 已验到 256/384；"64 偏移全同"未验） |
| M2 `Brcb` | 否 | 支持 | Gather(8)+Brcb ≈ 34 拍 | 中 |
| M3 `*Stride=0` | 否 | 支持（真机 12/12） | 极低（0 额外指令） | **高**，但需先有 8-lane 同值 |

**推荐**：M1 为主；若 M1 的退化内容被硬件拒绝，退 M2（`Gather(8)`+`Brcb`）或 M1+M3 组合。

---

## §3 把 `Gather` 广播从 `count=8` 推到 `count=n` 的风险评估

### 3.1 先更正任务书的一个前提

任务书说"文件里只有 `count=8` 的先例，没有 `count=n` 的先例"。**这个前提不成立。** 本文件 `Gather` 的 `count` 早就远超 8：`[实测]`

| 调用点 | 表 | 表项数（n=64） | `count` | 状态 |
|---|---|---|---|---|
| `:3257` | `tCoef8` | `mr*8` = **384** | `mc*8` ≤ 384 | 真机 12/12 |
| `:3983` / `:4207` | `RB8` | — | `cg*8` ≤ 384 | 真机 12/12 |
| `:3219` / `:3228` | `tRep` | `mr*span` = **3 072** | `m2*span` ≤ 2 048 | n≤16 臂真机 12/12 |
| `:3517` / `:3550` | `tRep` | 256（n≤16） | `rl*vst` ≤ **256** | 真机 12/12 |

⇒ **`count` 轴已经被真机验到 256（`tRep`）和 384（`tCoef8`）。`count = 64` 比它们都小。**

### 3.2 关键更正：`tRep` 表是**完整铺满**的

`:3183-3187` 只写了 `span` 项（`SmU.SetValue(tRep+q, 4*q)`）。但 `:3214-3221` 有一段倍增循环：

```cpp
:3214  if (span <= 16) {
:3216    for (int64_t d = 1; d < mr; d <<= 1) {
:3217      int64_t m2 = mr - d;  if (m2 > d) m2 = d;
:3219      AscendC::Gather(Sm[tRep + d*span], Sm[tRep], SmU[tRep], 0u, m2*span);
:3220    }
```

看起来 `Gather` 在读 `m2*span > span` 个表项（越界读未初始化表）。**但它不是 bug**：`:6236` 是

```cpp
LocalTensor<uint32_t> SmU = tSm.Get<uint32_t>();     // 与 Sm 同一块 UB 的另一种视图
```

**`Sm` 与 `SmU` 别名同一块 UB 内存。** 于是 `Gather(dst=Sm[tRep+d·span], src=Sm[tRep], tab=SmU[tRep], 0, m2·span)` 的行为是
`Sm[tRep+d·span+i] = Sm[tRep + i]`（因为表前 `span` 项是恒等 `4q`），即**把前 `span` 项按 float 逐字节复制到第 `d` 行**——而按 uint32 看，这**恰好就是把表项复制过去**。`d = 1,2,4,8` 走完，表被扩到 `mr*span` 项，周期 = `span`。`[实测源码 + 推算]`

- 无重叠：`dst` 从 `tRep+d·span` 起、`src` 读 `[tRep, tRep+m2·span)`，因 `m2 ≤ d` 两区间不相交 ⇒ 满足 Gather"不同址"约束。`[推算]`
- n=15/16 时 `span = pad = vst = 16 ≤ 16`，**这个分支无条件执行**（`:3214` 只看 `span`，不看 `needRep`），表被铺到 `16×16 = 256` 项，随后 `:3517` 用 `count = rl*vst ≤ 256` 读它 —— **并且这些格子真机 12/12 通过**。`[实测：榜面数据 + 源码]`

⇒ **"表完整铺满 + `count` 远大于 8"这个机制本身，在 910B 上是真机验证过的。**

### 3.3 那么真正的残余风险是什么

**只剩"内容"这一维**：`count=64` 且 **64 个偏移全相同（全 0）**。

- 最接近的先例是 `tCoef8`：表 = `[4·0 ×8, 4·1 ×8, …, 4·(mr-1) ×8]` —— **每个 DataBlock 内 8 个偏移相同**，`j = 0` 那一段**正是 8 个零**。这是真机 12/12 通过的。
- 提议的形态 = "每个 DataBlock 内 8 个偏移相同"**再沿 repeat 复制 8 次**。官方语义（`dst[i] = src[offset[i]//4]`）对 `i` 没有任何逐迭代约束，A2 每次迭代独立收 8 个 DataBlock ⇒ **语义上没有理由区分这 8 个 DataBlock 的偏移是否相同**。`[官方文档 + 推算]`

**风险量化**：从"8 个零、1 个 DataBlock"到"64 个零、8 个 DataBlock"，跨度是 8 倍宽度、同一内容。`[推算]` 我认为**被拒绝的概率低**，但这是唯一一条**无法用文档闭合**的点 ⇒ `[查不到]`，必须一次上板（§6 实验 B）。

### 3.4 必须同时满足的 `Gather` 约束清单（官方）

1. `dst` / `src` / `srcOffset` **起始地址 32 B 对齐** —— `Sm[R0]` 已满足（§1.3），零表需按 32 B 分配。
2. **不支持 `src` 与 `dst` 同一块内存地址** —— 广播缓冲 `BC` 与 `R0` 必须不同址（同 buffer 不同区间是允许的，`:3219` 就是，真机 12/12）。
3. `srcBaseOffset` 须按元素位宽对齐 —— 传 `0u`，天然满足。
4. `srcOffset` 值须位宽对齐（4 的倍数）且不得越出 UB —— 全 0，满足。
5. `repeatTime ∈ [0, 255]` —— `count=64` 走连续形式，只占 1 个 repeat。
6. **Atlas 训练系列不支持 `Gather`；A2 支持** —— 910B 属 A2，OK。

---

## §4 若可行：`197 → 64` 的推导与分数收益

### 4.1 现状普查（静态，`M1DALineSolve` `:3818-4407`）

前向 k 循环 `:3902 for (k = 0; k + 2 < n; ++k)`，n=64 时 **62 列**，每列：

| 同步 | 行号 | 方向 | 用途 |
|---|---|---|---|
| #1 | `:3907-3908` | `V_S` | `ReduceSum`(:3906) → `GetValue` 取 `xn` |
| #2 | `:3925-3926` | `S_V` | `SetValue(lead)`(:3924) → `Muls`/`MulAddDst` 读它 |
| #3 | `:4022-4023` | `V_S` | `ReduceSum`(:4021) → `GetValue` 取 `cf` |

循环外另有 `:4135-4136`(`V_S`) / `:4137-4138`(`S_V`) / `:4251-4252`(`S_V`)。

⇒ 前向 = `62 × 3 = 186`，加循环外 11 ⇒ **197**。与 `W571y_PINGPONG_BATCH.md:46-51` 的 n=64 实测 **197**（`V_S` 128 = 124 扫描 + 4 其他；`S_V` 69 = 62 扫描 + 7 其他）**逐位对上**。`[实测 + 推算]`

### 4.2 能砍掉哪些

- **#3（`:4022-4023`）可以完全砍掉，且比特等价。**
  `:4024 cf = -0.5f * tauU * tauU * Sm.GetValue(R0)`，而 `tauU` 在 `:3921` 就已经是标量寄存器里的值。所以只需把 `r0` 广播出来：

  ```cpp
  // 原
  AscendC::ReduceSum(Sm[R0], Sm[T3], Sm[P1], np);
  SetFlag/WaitFlag<HardEvent::V_S>(evS);              // ← 删掉
  cf = -0.5f*tauU*tauU*Sm.GetValue(R0);               // ← 删掉
  AscendC::Muls(Sm[T3], Sm[P0], tauS, np);            // 不变
  AscendC::Axpy(Sm[T3], Sm[tA+k*pad], cfS, np);       // ← 换成 MulAddDst
  // 新
  AscendC::ReduceSum(Sm[R0], Sm[T3], Sm[P1], np);
  AscendC::Gather(Sm[BC], Sm[R0], SmU[ZTAB], 0u, np); // r0 广播
  AscendC::Muls(Sm[CFB], Sm[BC], s, np);              // s = (-0.5f*tauU)*tauU
  AscendC::Muls(Sm[T3], Sm[P0], tauS, np);
  AscendC::MulAddDst(Sm[T3], Sm[tA+k*pad], Sm[CFB], np);
  ```

  比特等价性：源码 `-0.5f*tauU*tauU*r0` 左结合 = `fl(fl(fl(-0.5*tauU)*tauU)*r0)`；新版 `s = fl(fl(-0.5*tauU)*tauU)`、`CFB[i] = fl(s*r0)` ⇒ **同序、同舍入**。`[推算]`
  ⇒ **每列 −1 对，62 列 −62 对。**

- **#1（`:3907-3908`）不能无损砍掉。** 它后面是 `:3913 if (xn == 0.0f) { eS[k]=x0; tS[k]=0.0f; continue; }` 这个**数据相关早退**，再跟 `:3914-3921` 的 `sg / M1DAHyp / beta / lead / tauU` 标量链。要全留矢量域，必须：
  - 把整条链矢量化（`Sqrt/Mul/Add/Div/Compares/Select/Abs` 替身与官方都有，`:1158/:528/:511/:521/:1070/:1091/:1167`，可行），**且**
  - 把早退变成**每列取一次 `xn` 的零判定**（留 1 对/列），**或**改成 `Select` 无分支门控 tau —— 但 `xn == 0` 时原语义是"跳过反射"（`eS[k]=x0, tS[k]=0`），无分支化后 `beta = -sg·|x0|`、`lead = x0 - beta` 会退化成 `2x0` 或 `0` 并**真的施加一个非恒等反射** ⇒ **数值不等价**，会动一个 12/12 Pass 的包。`[推算]`

⇒ **地板 = 每列 1 对。** n=64：`62 + 11 = 73`。任务书的 `64` 相当于把循环外 11 也砍到 2，属**乐观情形**。两档都报：

| 格 | n | 现有对 | 保守目标 | 乐观目标（任务书） |
|---|---|---|---|---|
| 1, 7 | 16 | 48 | 20 | 16 |
| 2, 8 | 64 | **197** | **73**（−63%） | **64**（−67%） |
| 4, 10 | 15 | 45 | 19 | 15 |
| 5, 11 | 50 | 155 | 59 | 50 |

### 4.3 分数收益（官方公式，非我自造）

`score = (1/12)·Σᵢ 100/(1 + log₁.₅(tᵢ/tbestᵢ))`（`W571y_CELL_TIMES.md:7`），`tᵢ`/`tbestᵢ` 取 `W571y_CELL_TIMES.md:133-144`。每对价格用 `W571y_PINGPONG_BATCH.md` 的区间 **0.067 ~ 0.196 榜面单位/对**。`[模型]`

| `i` | n | 对 | `t` | 保守 ΔP | 乐观 ΔP | 保守 gain | 乐观 gain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 48 | 51.87 | 28 | 32 | +6.02 | +7.08 |
| 2 | 64 | 197 | 185.56 | 124 | 133 | **+17.45** | **+19.24** |
| 4 | 15 | 45 | 49.71 | 26 | 30 | +5.86 | +6.98 |
| 5 | 50 | 155 | 153.78 | 96 | 105 | +11.12 | +12.51 |
| 7 | 16 | 48 | 53.13 | 28 | 32 | +5.49 | +6.45 |
| 8 | 64 | 197 | 199.17 | 124 | 133 | +11.55 | +12.66 |
| 10 | 15 | 45 | 48.77 | 26 | 30 | +6.30 | +7.50 |
| 11 | 50 | 155 | 153.33 | 96 | 105 | +11.33 | +12.74 |

（gain 列为**单格分**变化；Σ 单格分 400.03 与 `CELL_TIMES.md:157` 的 `400.03` 精确吻合，公式实现已自校验 `[实测]`）

**总分变化**（`Δscore = ΔΣ单格分 / 12`）：

| | 斜率 0.067/对 | 斜率 0.196/对 |
|---|---|---|
| **保守（197→73）** | **+1.81** | **+6.26** |
| **乐观（197→64）** | **+2.01** | **+7.10** |

⇒ **中心估计 `+3 ~ +4.5 分`，区间 `+1.8 ~ +7.1`。** 主要贡献来自 `n=64` 两格（占 40~50%）。

### 4.4 ⚠️ 两条会吃掉收益的事实（不许藏）

1. **`D ≈ 0.196×同步对数 + 11` 是拟合，不是物理分解。** 它把"排空"与"标量语句行数"共线了（`PINGPONG_BATCH` §2.1 已指出两者无法分离）。**只砍排空、不砍标量行，实际收益会显著低于模型。** 本报告的 §4.2 只砍了 #3 一处（保留 #1 及其后的标量链），所以**真实的 `Δt` 会落在 0.067 侧而非 0.196 侧**。
2. **官方说 A2 上 `ReduceSum` 是"软件仿真实现，性能可能不及硬件指令"**（§1.4）。一列若需 2 次广播（`r0` + `xn` 相关量）≈ 34 拍 + 若干 1~8 元矢量微指令，与一次 `V_S` 的 55~162 拍**同量级**。**净赚要真机测，纸面不成立。** `[模型]`

---

## §5 若不可行：死在哪个 API、哪条约束

**主路（"让 `Muls`/`Axpy` 直接吃归约结果"）死在这里：**

> `Muls（灵活标量位置）` / `Adds（灵活标量位置）` 官方支持矩阵 —— **`Atlas A2系列产品：不支持`**（仅 `Ascend 950PR&950DT` 支持）。
> 这是整个 AscendC 里**唯一**能把 `LocalTensor` 单点元素当标量用的接口族。

⇒ **910B 上"矢量域标量乘"不存在。** 要留在矢量域，必须改写成"广播成张量 + `Mul`/`MulAddDst`"。`[官方文档，逐字]`

**备路（`Gather` 广播）不死在 API，只死在三处：**

| # | 杀死点 | 性质 | 可否绕过 |
|---|---|---|---|
| 1 | `:3913 if (xn == 0.0f) … continue;` 数据相关早退 | **数值等价性** | 只能"每列取一次标量"⇒ 地板 1 对/列 |
| 2 | 官方"A2 上 `ReduceSum` 软件仿真、不推荐性能敏感场景" | **经济性** | 无法绕过，只能实测确认是否仍净赚 |
| 3 | "64 个偏移全同"的退化 `Gather` 无真机先例（只有 8 个零） | **可行性** | §6 实验 B 一次定生死 |

**明确不存在这些约束**（排除掉，免得白找）：

- ❌ 没有"归约输出必须落到 UB 的特定位置"——官方只说 `dst` 的 TPosition 可为 VECIN/VECCALC/VECOUT，约束仅**地址对齐**（本文件 `R0 = CD + pad` 已 32 B 对齐）。
- ❌ 没有"归约 `dst` 只能被标量读"的限制。
- ❌ `repeatTime` 不必 ≤ 255（Level-2 `count` 形式内部自己循环，官方写"取值范围 int32"）。

---

## §6 一个能定生死的最小实验

### 实验 A（**首选**：比特等价、改动最小、顺带测出排空价格）

**只改 `:4021-4029` 一处**（`cf` 那一段），把 `V_S` 换成 `Gather` 广播 + `Muls` + `MulAddDst`（代码见 §4.2）。

- 预期：`n=64` 减 62 对（**197 → 135**），其余格按列数等比减少；数值应**逐位相同**。
- 价值：**这一个实验同时测出"一次 `V_S` 排空到底值多少拍"**——正是 `W571y_PINGPONG_BATCH.md` §7 列的头号未证实项。`197→135` 的实测提速 ÷ 62 = 单对价格，直接校准 §4 的整个模型。
- **本地可做**：用 `eigh-hostsim` skill 编译 + 与 scipy 对拍，验数值正确性与比特等价。
  ⚠️ **但 hostsim 的 `SetFlag`/`WaitFlag` 是空实现**（`tools\hostsim\kernel_operator.h:505` `:507` 函数体为 `{}`），所以**同步消不掉、也测不出**——本地只能验数值，**计时必须上板**。
- **必须上板**：计时差 + 12/12 精度。

### 实验 B（定 M1 生死：退化 `Gather` 是否被硬件接受）

微型 kernel，64 元素、循环 2000 次，三路对照：

| 路 | 形态 |
|---|---|
| (i) 基线 | `ReduceSum` → `V_S` → `GetValue` → `Muls` |
| (ii) **待判** | `ReduceSum` → `Gather`(64 个全零偏移表) → `Mul` |
| (iii) 退路 | `ReduceSum` → `Gather`(count=8，已验证先例) → `Brcb` → `Mul` |

- 判定线：**(ii) 必须显著快于 (i)**，否则整条路放弃。
- 同时验：(ii) 是否被硬件接受（不接受则直接 `[实测]` 死，转 (iii)）。
- 附带产出：`(iii) - (ii)` 就是 `Brcb` 的额外代价，给 §2 的 M2 定档。

### 实验 C（可选：`count` 轴连续性）

把实验 B 的 (ii) 表长依次取 8 / 16 / 32 / 64，看是否线性、有无"超过 1 个 DataBlock 就变慢/出错"的断崖。

### ⛔ 不要做的事

**不要试图批处理三对角化。** 本文件 `:4491-4499`（`M1DN2Seg5Vector`）已经示范了"n 次 `ReduceSum` 共用 1 对同步"的批处理：

```cpp
:4491  for (c = 0; c < n; ++c) { Mul(...); ReduceSum(Sm[RN + c], ...); }   // n 次归约
:4495  SetFlag/WaitFlag<HardEvent::V_S>(evS);                              // 只排空 1 次
:4496  for (c = 0; c < n; ++c) { nrm = SqrtScalar(Sm.GetValue(RN + c)); ... }
```

这是"批处理降排空"的**现成范例**，但它只适用于**各列互相独立**的场景（如按列求范数）。三对角化是 `k+1` 列依赖 `k` 列的**串行递推**，批不了 —— **这正是它必须走"矢量域广播"这条路的根本原因**，也是本问题值得单独成文的原因。`[实测 + 推算]`

---

## §7 未证实项（诚实清单）

| # | 未证实项 | 标签 | 影响 |
|---|---|---|---|
| 1 | 64 个**相同**偏移的 `Gather` 在 910B 上是否被接受 | **`[查不到]`** | 决定 M1 生死（只有 8 个零的先例） |
| 2 | `ReduceSum` 的 `dst[0]` 由哪条管道写入 UB（V 还是 S） | **`[查不到]`** | 决定 `ReduceSum → Gather` 之间要不要插 `S_V`。若由 S 管道写，则需一次（廉价的）`S_V`，仍远优于 `V_S` |
| 3 | V→V 同管道保序是否覆盖"`Gather` 读刚被 `ReduceSum` 写的 `dst[0]`" | **`[查不到]`** | 保守做法：插 `PipeBarrier<PIPE_V>()`（同管道、无跨管道排空，代价远低于 `V_S`） |
| 4 | `GetReduceRepeatSumSpr`（读 SPR）是否比 UB `GetValue` 便宜 | **`[查不到]`** | 若便宜，是 §4.2 #1 的另一条出路 |
| 5 | 0.067 / 0.196 榜面单位/对的真机价格 | **`[模型]`** | §4.3 的 `+1.8 ~ +7.1` 区间即由此展开；实验 A 可一次校准 |
| 6 | `Axpy` 与 `MulAddDst` 是否走同样的 FMA ⇒ 实验 A 是否**严格**比特等价 | **`[推算]`** | 替身 `:567-569` 自注"真机是否融合未验证"；hostsim 无法证 |
| 7 | 官方"A2 上 `ReduceSum` 软件仿真"的实际代价 | **`[查不到]`** | 决定净收益正负 |
| 8 | UB 余量是否容得下 256 B 零表 + `np` 个 float 广播缓冲 | **`[推算]`** | n=64 时 `mr=48`、UB 已按 `EIGH_UB_USABLE` 精算（`:3079-3083`），需核余量 |
| 9 | `n=15` 时 `pad == vst == 16` 是否恒成立（决定它走 `tRep` 还是 `tCoef8` 路径） | `[推算]` | `M1DSmPad(15)=16`、`M1DALineRows(15)=16` ⇒ 成立 |

---

## §8 参考文献

### 官方文档（全部 HTTP 200，正文可取；`hiascend.com` 是 JS 渲染，`web_fetch` 取不到正文，未使用）

1. `ReduceSum` — <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/reduction_compute/ReduceSum.html>
2. `ReduceRepeat` — <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/reduction_compute/ReduceRepeat.html>
3. 归约计算概述（`ReduceSum` 输出长度 `1 element`；A2"软件仿真"原文） — <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/reduction_compute/Introduction.html>
4. `GetReduceRepeatSumSpr(ISASI)` — <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/reduction_compute_aux_config/GetReduceRepeatSumSpr_ISASI.html>
5. `Gather`（伪代码、32 B 对齐、不同址、A2 支持/训练系列不支持） — <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/scatter_gather/Gather.html>
6. `Brcb`（伪代码、`src ≥ 8·repeatTime`、`dstBlkStride ≠ 0`） — <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/data_padding/Brcb.html>
7. `Muls`（标量形参 `const T&`） — <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/basic_arithmetic/Muls.html>
8. `Muls（灵活标量位置）`（**A2 不支持**；支持 `LocalTensor` 单点当标量） — <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/basic_arithmetic/Muls_flexible_scalar.html>
9. `Adds（灵活标量位置）`（**A2 不支持**） — <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/basic_arithmetic/Adds_flexible_scalar.html>
10. 基础算术索引（**无 `Dot` 接口**） — <https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/basic_arithmetic/basic_arithmetic.html>

### 本仓既有研究（只读引用）

11. `D:\cann2026\ref\research\W571y_PINGPONG_BATCH.md` — `197` 的出处（`:46-51`）；`D ≈ 0.196×对 + 11.0`（`:79`）；对价 0.067~0.196（`:111-131`）；§7 未证实项 #1（排空价格）。
12. `D:\cann2026\ref\research\W571y_CELL_TIMES.md` — 比分公式（`:7`）；12 格 `t`/`tbest`（`:133-144`）；八小格 `Σ=400.03`（`:157`）。
13. `D:\cann2026\ref\research\W571y_SYNC_VEC_IMPL.md` — 8 标量站 + 4 广播消费点 + 3 基础设施；A/B/C 阶段收益（其"分"实为榜面时间单位，与 §4.3 的分数不同量纲，勿混用）。
14. `D:\cann2026\ref\research\W571y_NEEDREP_BUILDTAB8.md` — `needRep`/`buildTab8`/`fastCoef` 语义；n=64 `mr=48`。
15. `D:\cann2026\ref\research\W571y_TRIDIAG_VEC_LIT.md` — 每步 3 对强制同步的独立表述。
16. `D:\cann2026\ref\research\_ptoisatmpx\cce_cycle_profiles.csv` — `Gather = 4.97 + 12.0×repeat`、`vreducev2 = −2 + 14×repeat`、`vcadd = 20 + 7×repeat`。

### 源码

17. `D:\cann2026\work\w646\pkgB1\op_kernel\linalg_eigh.cpp`（md5 `b86cd8ebb3b0f99c0c34ebd1340d87e1`）— `:2783` `M1DSmPad`；`:3177-3233` `M1DRowBatchInit`；`:3235-3273` `M1DRowUpd`；`:3818-4407` `M1DALineSolve`；`:3902-4034` 前向扫描；`:3959-4003` n>16 广播臂；`:4485-4499` `M1DN2Seg5Vector` 批处理范例；`:6236` `SmU = tSm.Get<uint32_t>()`（别名）；`:6276` aLine 派发。
18. `D:\cann2026\tools\hostsim\kernel_operator.h`（md5 `b026e2779d904251f75f26cdb240b0d5`）— `:505/:507` `SetFlag`/`WaitFlag` 空实现；`:555-560` `Axpy`；`:571-577`/`:610-627` `MulAddDst`；`:1477-1511` `Gather`；`:1446-1461` `Brcb`；`:971-1000` `ReduceSum` Level-2。

---

*本文件只读源码，未修改 `work\`，未提交，未上板。所有 `[实测]` 指"源码/替身源码/既有榜面数据的静态核对"，所有板级结论均为 `[推算]`/`[模型]`/`[查不到]`。*
