# w605-v8g — RESULT：**动机被 `v8t` 证伪，母本 `v8` 也已判死** ⇒ DO NOT SUBMIT

**判决：不提交。两个独立理由，任一条都足够。**

## 一、理由 1（决定性）：它押的那笔钱不存在

`v8g` 的全部动机是「那 2n 条 `Duplicate` 是全 kernel 唯一『操作数是运行期标量』的向量指令，
**真机上这条路径疑似最贵**」，于是用两级 `Brcb` 纯搬运把它整条去掉，同时降 26~28 条语句。

**`w605-v8t` 直接测了这一条**：把 29 条 `Duplicate` 的操作数从栈数组运行期标量换成字面量 `1.0f`，
**语句数逐点相同、地址逐位相同 ⇒ 真机时间一点没变**。
⇒ **运行期标量操作数是免费的**，`v8g` 用 `Brcb` 换掉它换不到任何时间。

## 二、理由 2：母本 `v8` 本身已判死

`v8`（plan C：n≤16 的向量 Sturm 多重二分）在 n=15/16 上 **+11.7 % / +14.2 %**（相对 v3）。
`v8g` 只去掉 26/28 条语句（n=15 1575→1549，约 **−1.7 %**），连 `v8` 的 +11.7 % 的零头都补不回来。

算术：v8 中位 .0696、v3 .0623 ⇒ 需 **−10.5 %** 才能打平；`v8g` 提供约 −1.7 % ⇒ **仍慢约 9 %**。

## 三、本地证据（全部为真，但不足以救活它）

- `suite_cmp.py` v8 vs v8g：**12/12 BITWISE-SAME**。
- `run.py --suite`：**12/12 PASS**，精度与 v8 逐位相同
  （n=15 `2.11e-07 / 3.16e-06 / 4.70e-07`，n=16 `4.31e-07 / 1.24e-06 / 4.02e-07`）。
- `_fnprof`：n=15 **1549**（Sturm 619），n=16 **1626**（Sturm 649）；**n=50/64 3669 / 4225 一位不变**。
- 内核 md5 `1f8e7525bb361f6b9c5b5e9a90b55918`，**361 919 B**。

## 四、唯一值得留下的资产：`Brcb` 的正确用法

本包是本仓 kernel 里**第一次使用 `Brcb`**，踩出的三条规则仍然有效（任何以后用 `Brcb` 的人都要读）：

1. `BrcbRepeatParams(1, 8)` 是**两参构造函数**（`blkStride=1` / `repStride=8`），
   写成 `{1, 8}` 会撞 `blockNumber` 形参 ⇒ 见 `work\w490\ref\ref_include__basic_api__kernel_struct_brcb.h:40-46`。
2. 真机要求 `src0.GetSize() >= 8 * repeatTime` **且** `src0 != dst`
   ⇒ 见 `ref_impl__basic_api__kernel_operator_vec_brcb_intf_impl.h:56-68`；本包已按此布局。
3. 两级 `Brcb` 的正确形态：一级 `rep=ceil(n/8), {blk=1, rep=8}` ⇒ `d8[8i+j] = dRow[i]`；
   二级 `rep=n, {blk=1, rep=8}` ⇒ `DB[i*64+l] = dRow[i]`（整行同值）。

## 五、产物身份 — 不提交，故不复制内核/host 文件

| 项 | 值 |
|---|---|
| kernel md5 | `1f8e7525bb361f6b9c5b5e9a90b55918` |
| 字节 | 361 919 |
| 母本 | `work\w602\v8`（`36b14dfa09c82b582be14eb1a4b31af0`） |
| 生成器 | `work\w605\pvg.py` → `work\w605\mk_g.py`（原实现逐字保留在 `P*_OLD` 里，可回退） |
| 位置 | `D:\cann2026\work\w605\v8g\op_kernel\linalg_eigh.cpp` |
