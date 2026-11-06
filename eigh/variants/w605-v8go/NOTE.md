# w605-v8go — Sturm 里 65 桶定位从「64 次标量 UB 读」改成向量计数（逐位同解）

**作者当场写的意图段（不可事后补）**

* **底座**：`work\w602\v8`（md5 `36b14dfa09c82b582be14eb1a4b31af0`，360 043 B）。
  与 w605-v8g / w605-v8t **同母本、互不依赖**（三个补丁各自可直接打在 v8 上）。
* **改了什么（只有 `M1DSmallSturm` 里那段 65 桶定位）**：原实现是
  `for (i<64) c[i] = (int32_t)Sm.GetValue(PV + i);` + 标量 `while (r < 64 && c[r] < k+1) ++r;` +
  `SetValue(LO+k)` / `SetValue(HI+k)` + 6 条 `Adds` 行铺开，外加**两对** `SetFlag/WaitFlag`。
  换成 `bucket(k) = #{j < 64 : c[j] < k+1}` 的向量计数：对 k=0..15 各发
  `Compares(mask, PV, k+1, LT, 64)` → `Select(1.0f/0.0f)` → `WholeReduceSum`（1 个 repeat = 1 条 `vcadd`），
  计数落在 `BK` 的第 k 个 32B 块首；再 `Gather`（表项 = `32*(i%16)` 字节）压成 64 lane（4 份）；
  之后按**原运算顺序**算 `t0/t1`（先乘 `kSturmInv65` 再乘 `gw`），边界 `r==0` / `r==64` 用 `Compares+Select` 兜住。
  ⇒ **64 次标量 UB 读、2 对 flag、6 条 `Adds` 全部消失**，整个 Sturm 函数只剩 **2 对** flag。
* **为什么**：那 4.4 µs 是实测钉死的（64 × 68.75 ns），而依赖型向量 op 约 28.6 ns ⇒ 把 64 次串行标量往返
  换成一次性 48 条互不依赖的向量语句，理论账单约 1.4 µs。**这笔钱不在「减少语句数」上，而在「把标量读换成向量」上。**
* **为什么不用 `ReduceSum`（Level 2）**：A2 上它每次都会 `vcadd` + `V_S` 排空 + `get_acc_val()` 标量读 +
  标量写 UB + `S_V`/`S_MTE3` 排空（`ref_impl__basic_api__kernel_operator_vec_reduce_impl.h:167-191`），
  发 16 次就是把刚删掉的标量往返又装回去。**这一版曾按 16×`ReduceSum` 建过一次并 12/12 逐位相同，
  但读真机 impl 后判定必然更慢，已废弃重写。**
* **数值预期：逐位不变。** `c[]` 是精确整数、`k+1` 是精确浮点 ⇒ float 比较等价；0/1 的树形求和 ≤64 无舍入。

## 已知风险（必须随包携带）

1. **`WholeReduceSum` 在本仓 kernel 里没有先例**。本机捕获的 intf 头里公开名是
   `ReduceRepeat<ReduceType::SUM>`（`work\w473\ref_include__basic_api__kernel_operator_vec_reduce_intf.h:69-83`），
   而「每个 repeat 出一个部分和」的实现在 `..._vec_reduce_impl.h:283-289`（`SetMask` + 一条 `vcadd`，无标量回读）；
   `work\w473\NOTE.md:31` 明确写「想要每个 repeat 一个部分和用 `WholeReduceSum`」。
   **若真机编译报这个符号，机械改名 `ReduceRepeat<ReduceType::SUM>(dst, src, mask, repeatTime, dstRepStride, srcBlkStride, srcRepStride)` 即可**
   （同参数，第 8 个 `order` 形参有默认值）。
2. **代码 +6 658 B（+1.85 %）+ UB 尾部多开 1 664 float** ⇒ 触碰纪律 15（UB 布局移位会惩罚没碰的形状）
   与纪律 19（+2 KB 以上要 n=15 省 >1 µs）。n≤16 的既有包级惩罚约 4 %（≈2 µs）会吃掉相当一部分收益
   ⇒ **本包的现实预期是「小赢或打平」，不是稳赚**；决定性的实验是 w605-v8t。
3. `Compare/Compares` 的 count 必须 256B 对齐（f32 ⇒ 64 的倍数），本包一律传 64。
4. 真机时间未测。

## 本地证据（v8 对拍）

* `suite_cmp.py` v8 vs v8go：**12/12 BITWISE-SAME**。
* `run.py --suite`：**12/12 PASS**，精度与 v8 逐位相同（n=15 `2.11e-07 / 3.16e-06 / 4.70e-07`，n=16 `4.31e-07 / 1.24e-06 / 4.02e-07`）。
* `_fnprof`（权威口径）：n=15 1 599（Sturm 669），n=16 1 678（Sturm 701）—— 比 v8 **+24**；
  n=50/64 **3 669 / 4 225 一位不变**。+24 已逐条对平：新增被计数的 30 条（3 `Adds` 表复制 + 1 `Sub`(gw)
  + 16 `WholeReduceSum` + 1 `Gather` + 9 条算术）− 删掉的 6 条 `Adds`；**18 条 `Select` 与 18 条 `Compares` 不在
  profiler 的 20 个具名 op 里，对它不可见**（纪律 21 的盲区）。
* 内核 md5 `c125e5fe737c1fdf3294f8ad0a053b05`，366 701 B，7 639 行；两个 tiling 头与 v8 同。
* 生成器 `work\w605\pvo.py` → `work\w605\mk_o.py`（正向锚定 4 处、反向回环逐字节回到 v8）。
