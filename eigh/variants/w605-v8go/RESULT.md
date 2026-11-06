# w605-v8go — RESULT：机制成立、方向正确，但**包级增量吃掉全部收益且母本已判死** ⇒ DO NOT SUBMIT

**判决：不提交。** 这是三个 `w605` 变体里**唯一押对了机制**的一个，仍然输在包级成本与母本。

## 一、它做对了什么（机制上是对的）

把 Sturm 的 **65 桶定位**从「64 次串行标量 UB 读」改成**向量计数**：
`Compares(mask, PV, k+1, LT, 64)` → `Select(1.0f/0.0f)` → `WholeReduceSum`（1 repeat = 1 条 `vcadd`），
计数落在 `BK` 的第 k 个 32B 块首，再 `Gather` 压成 64 lane。
**收益前提是实测钉死的**：那 4.4 µs 由 `v8n` 臂直接量出（64 × 68.75 ns ≈ 4.4 µs），
而依赖型向量 op 约 28.6 ns ⇒ 把 64 次串行标量往返换成一波互不依赖的向量语句，理论账单约 **1.4 µs**。

**它还是本仓唯一正确处理了「不要用 Level-2 `ReduceSum`」的地方**：A2 上 Level-2 `ReduceSum`
每次都 `vcadd` + `V_S` 排空 + `get_acc_val()` 标量读 + 标量写 UB + `S_V`/`S_MTE3` 排空
（`ref_impl__basic_api__kernel_operator_vec_reduce_impl.h:167-191`），发 16 次等于把刚删掉的标量往返又装回去。
**该实现曾按 16×`ReduceSum` 建过一次并 12/12 逐位相同，读真机 impl 后判定必然更慢，主动废弃重写** ——
这一步是正确的方法论。

## 二、为什么仍然输

1. **包级成本**：代码 **+6 658 B（+1.85 %）** + UB 尾部多开 **1 664 float**
   ⇒ 触碰纪律 15（UB 布局移位惩罚没碰的形状）与纪律 19（+2 KB 以上要 n=15 省 >1 µs）。
   n≤16 的既有包级惩罚约 4 %（≈2 µs）**会吃掉一半收益**。
2. **收益本来就薄**：理论 −3.0 µs（4.4 → 1.4），扣掉包级 ≈2 µs ⇒ 净 **−1 µs 量级**，
   落在纪律 20 的禁区（**预测 Δ < 2 % 的包不要发**；v3 的 n=15 是 62 µs 本机 / 45.8 µs 平台，
   1 µs ≈ 1.6 % / 2.2 %）。
3. **母本 `v8` 已判死**：v8 在 n=15/16 上是 **+11.7 % / +14.2 %**。
   算术：v8 中位 .0696、v3 .0623 ⇒ 需 **−10.5 %**（≈ −6.5 µs）才打平；本包净 −1 µs ⇒ **仍慢约 9 %**。

## 三、留下的两条可复用资产

1. **`WholeReduceSum` 的替代写法（真机未验证，但代码已备）**：若真机编译报这个符号，
   机械改名 `ReduceRepeat<ReduceType::SUM>(dst, src, mask, repeatTime, dstRepStride, srcBlkStride, srcRepStride)`
   即可（同参数，第 8 个 `order` 形参有默认值）。见 `work\w473\NOTE.md:31`、
   `..._vec_reduce_impl.h:283-289`（每 repeat 一个部分和 = `SetMask` + 一条 `vcadd`，**无标量回读**）。
2. **本仓首次使用 `WholeReduceSum`**，用法本身是对的（1 repeat = 1 条 `vcadd`）。

## 四、本地证据

- `suite_cmp.py` v8 vs v8go：**12/12 BITWISE-SAME**。
- `run.py --suite`：**12/12 PASS**，精度与 v8 逐位相同（n=15 `2.11e-07 / 3.16e-06 / 4.70e-07`）。
- `_fnprof`（权威口径）：n=15 **1 599**（Sturm 669），n=16 **1 678**（Sturm 701）—— 比 v8 **+24**；
  **n=50/64 的 3 669 / 4 225 一位不变**。
  +24 已逐条对平：新增被计数的 30 条（3 `Adds` 表复制 + 1 `Sub`(gw) + 16 `WholeReduceSum`
  + 1 `Gather` + 9 条算术）− 删掉的 6 条 `Adds`。
  **18 条 `Select` 与 18 条 `Compares` 不在 profiler 的 20 个具名 op 里，对它不可见**（纪律 21 的盲区）。
- 内核 md5 `c125e5fe737c1fdf3294f8ad0a053b05`，**366 701 B**，7 639 行；两个 tiling 头与 v8 同。
- 生成器 `work\w605\pvo.py` → `work\w605\mk_o.py`（正向锚定 4 处、反向回环逐字节回到 v8）。

## 五、产物身份 — 不提交，故不复制内核/host 文件

| 项 | 值 |
|---|---|
| kernel md5 | `c125e5fe737c1fdf3294f8ad0a053b05` |
| 字节 | 366 701 |
| 位置 | `D:\cann2026\work\w605\v8go\op_kernel\linalg_eigh.cpp` |
