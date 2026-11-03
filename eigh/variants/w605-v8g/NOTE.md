# w605-v8g — Sturm 行铺开从 2n 条 Duplicate 改成两级 Brcb（逐位同解）

**作者当场写的意图段（不可事后补）**

* **底座**：`work\w602\v8`（md5 `36b14dfa09c82b582be14eb1a4b31af0`，360 043 B）。
* **改了什么（只有 `M1DSmallSturm` 里的行铺开，纯数据搬运）**：
  1. 标量把 `dS[0..n)` 与 `eS[..]^2` 写进两条 16 lane 的**行**（`SetValue`，吃既有那对 `S_V` 的顺风车，
     **不新增同步**）；
  2. 一级 `Brcb(rep=ceil(n/8), {blk=1, rep=8})`：8 个数各填满一个 32B datablock ⇒ `d8[8i+j] = dRow[i]`；
  3. 二级 `Brcb(rep=n, {blk=1, rep=8})`：每次迭代写满 64 lane ⇒ `DB[i*64+l] = dRow[i]`（整行同值）。

  ⇒ 2n 条 `Duplicate` 变成 4 条 `vbrcb`。`n >= 17` 的代码一个字符不动；UB 只在 Sturm 区**尾部**多开
  160 个 float（`M1DSmallSturmFloats` 的 +160），既有缓冲基址全部不动。
* **为什么**：那 2n 条 `Duplicate` 是全 kernel 里唯一「操作数是**运行期标量**」的向量指令（n=15 时 29 条），
  真机上「运行期标量 → 向量指令」疑似最贵的一条路径。改用纯搬运把这条路径整个去掉，同时降语句数。
* **预期效果**：语句数 n=15 1575 → 1549（−26），n=16 1654 → 1626（−28）；n ≥ 50 一位不变
  （`_fnprof` 也是 3669 / 4225 不变）。真机时间降幅取决于 w605-v8t 探针的结论。
* **数值预期：逐位不变**（纯搬运、无算术）。已由 `suite_cmp` 12/12 BITWISE-SAME 证明。

## 已知风险（必须随包携带）

1. `Brcb` 在本仓 kernel 里**没有先例**（第一次用）。若真机报 dtype / 对齐错误，回退办法是把两条
   `Brcb` 换回 `Duplicate` 循环 —— 原实现逐字保留在 `work\w605\pvg.py` 的 `P*_OLD` 里。
2. `BrcbRepeatParams(1, 8)` 是**两参构造函数**（blkStride=1 / repStride=8），不是聚合初始化；
   写成 `{1, 8}` 会撞 blockNumber 形参（见 `work\w490\ref\ref_include__basic_api__kernel_struct_brcb.h:40-46`）。
3. 真机要求 `src0.GetSize() >= 8 * repeatTime` 且 `src0 != dst`（`ref_impl__basic_api__kernel_operator_vec_brcb_intf_impl.h:56-68`），本包已按此布局。
4. 只在 hostsim 上验证，**真机时间未测**。

## 本地证据（v8 对拍）

* `suite_cmp.py` v8 vs v8g：**12/12 BITWISE-SAME**。
* `run.py --suite`：**12/12 PASS**，精度与 v8 逐位相同（n=15 `2.11e-07 / 3.16e-06 / 4.70e-07`，
  n=16 `4.31e-07 / 1.24e-06 / 4.02e-07`）。
* `_fnprof`：n=15 1549（Sturm 619），n=16 1626（Sturm 649），n=50/64 3669/4225 不变。
* 内核 md5 `1f8e7525bb361f6b9c5b5e9a90b55918`，361 919 B。
