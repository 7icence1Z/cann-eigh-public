# W389 · w388 + 余量规则：`tSec` 只在守卫总量仍留 ≥ 25 % 预算时启用

**一句话**：基座 `w388-stack`，**只改入口守卫**——`tSec`（laed4 镜像瓦片）在
`总 UB ≤ 75 % × EIGH_UB_USABLE` 时才申请；否则 `secFits=false`，`gsec=nullptr`，
laed4 走 w386 的**完整标量**路径。代码其余部分、`GetSize()` 运行期检查、
标量回退全部不动。

## 一、改动（唯一一处，10 加 4 删，全在 `secFloats`/`secFits` 入口）

```cpp
constexpr int64_t kSecReservePct = 25;
const int64_t secReserve = (((int64_t)EIGH_UB_USABLE * kSecReservePct + 399) / 400);
const bool    secFits    = (n <= 256) &&
    (((aUbFloats + qUbFloats + n + m1Floats + qbFloats + szFloats + svFloats
       + secWant + secReserve) * 4 + iFloats * 4) <= (int64_t)EIGH_UB_USABLE);
```

`reserve` 以 float 计：`188 416 B / 16 = 11 776 float`，故 `4*reserve = 47 104 B`
**恰好 = 25 % × 188 416 B**。于是判据等价于
**`总 UB ≤ 141 312 B`（= 75 % 预算）**，即余量 ≥ 25.0 %。

阈值：**保留瓦片 ⟺ 守卫总量 ≤ 141 312 B ⟺ 余量 ≥ 47 104 B（25.0 %）**。

## 二、各 n 的 UB 总量 / 余量（EIGH_UB_USABLE = 188 416 B）

| n | 无瓦片 base | 瓦片 | 总量 | 余量 | 余量% | secFits |
|---|------------|------|------|------|-------|---------|
| 64 | 127 200 B | 4 736 B | **131 936 B** | 56 480 B | 30.0 % | 保留 |
| 128 | 71 904 B | 5 760 B | **77 664 B** | 110 752 B | 58.8 % | 保留 |
| 200 | 111 936 B | 6 912 B | **118 848 B** | 69 568 B | 36.9 % | 保留 |
| 256 | 143 072 B | 7 808 B | 150 880 B | 37 536 B | 19.9 % | 回退 |

回退后 n=256 实际总量 = 143 072 + 8 float = **143 104 B**（余量 45 312 B = 24.05 %，
即 w386 的用量 + 32 B 地板）。

**距阈值的余裕**（注意：离阈值最近的是 **n=64**，不是 n=200）：
n=64 +9 376 B（+4.98 pt）、n=200 +22 464 B（+11.92 pt）、n=128 +63 648 B（+33.8 pt）；
n=256 超线 5 176 B（−5.08 pt）。n≤50 时 `secWant` 本来就是 8 float，规则不影响。

## 三、路径确实切换了（bitcmp 无法证明，因为 w388 本就逐位等于 w386）

插桩副本（`work/w389/probe_switch.py`，不改提交文件）实测：

| n | secFits | secFloats | 守卫总量 | mirrorOn / dlaed2 调用 |
|---|---------|-----------|----------|------------------------|
| 64 | 1 | 1184 | 131 936 | 3 / 3（全部批处理） |
| 128 | 1 | 1440 | 77 664 | 7 / 7 |
| 200 | 1 | 1728 | 118 848 | 7 / 7 |
| 256 | **0** | **8** | 143 104 | **0 / 15**（全标量） |
| 50 | 0 | 8 | 147 720 | 0 / 0（n≤50 本就不走缓存路径） |

## 四、逐位证据

- `work/w383/harness.py --bitcmp` 27 config：对 **w386 27/27**、对 **w388 27/27**，
  `maxdV=maxdW=0`、`#Vdiff=#Wdiff=0`、`run-fails=0`。
- 17 config（8 必需 + n=64 b=1 u0/u1、b=2 u1、b=4、seed 1/7/999/12345、n=128、blocks=40）：
  对 w386 与 w388 **17/17 EXACT**；strip 后 4 文件包重跑同样 **17/17**。
- 逻辑上：n=256 时 `gsec=nullptr` ⇒ `M1DDlaed2` 里 `dv.ub` 保持 `nullptr` ⇒ 与 w386 同一份
  标量代码；n=64/128/200 时 `secFits=1` ⇒ 与 w388 逐字节相同的批处理代码。

## 五、自查 / 包

- `presubmit.py w389-stack-safe --expect=12 --expect-plat=8`：**12/12 + 代理 8/12 PASS**；
  strip 后包重跑结果相同（12/12 + 8/12）。
- 包：`work/w389/w389-stack-safe.zip`，36 930 B，
  SHA256 `286E220A68635E422E170D7622467E6BF823D60F96193DF65893CFDFDB140204`；
  kernel SHA256 `9D160A5D7A6D85BA2F88419DC6E42139066E9A2FDB3AF3C60F24C15AC941352B`
  （= strip 后 `linalg_eigh.cpp` 的 SHA256）。

## 六、待真机

1. 规则只解决"瓦片把 UB 压到 1.5 %"这一类崩溃；w383 的 n=64 Runtime Error 另有真因时，
   w389 仍可能与 w388 同样失败。n=256 现在等价 w386（余量 24.05 %），风险回到 w386 水平。
2. 真机收益：n=64/128/200 保持 w388 的 −46…−48 % 标量计数；n=256 退回 w386，无批处理收益。
