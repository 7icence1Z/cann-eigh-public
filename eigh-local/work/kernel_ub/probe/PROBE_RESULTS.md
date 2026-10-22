# PROBE_RESULTS.md —— Ascend C Vector API 在 CPU 孪生（tikicpulib）里的实测结论

探针文件：`probe_kernel.cpp`（kernel）+ `probe_main.cpp`（host）+ `build.sh`
原始日志：`logs/FULL.log`（一次性跑完全部 test）、`logs/sizer.log`、`logs/api_header_lines.txt`

## 0. 复现命令（逐字）

```bash
cd /home/wzh/go/cannjudge/eigh
bash work/kernel_ub/probe/build.sh /tmp/w1_probe_build            # 跑全部 test
bash work/kernel_ub/probe/build.sh /tmp/w1_probe_build 20 21 22   # 只跑指定 test
```

`build.sh` 的 INC/DEF/LIBDIRS/RP/LIBS 逐字复用了项目已验证的
`src/scripts/cpu_twin_debug.sh`；编译宏为
`-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0`。
二进制在 `$OUT`（/tmp）里运行，`cceprint/ npuchk/ stub_reg.log` 全部落在 /tmp，项目树零污染。

> 环境坑（已绕过，供后续复现者注意）：
> 1) 本会话每个 bash 调用拿到的是**全新的 /tmp tmpfs**，`/tmp` 里的产物不跨调用存活 →
>    build 与 run 必须在**同一次** bash 调用里完成（`build.sh` 已内建）。
> 2) `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` 在 CPU 域**不生效**：CPU 孪生照样
>    fork 出 `AIC_0` 进程，该进程里所有 Vector 指令是空操作，但用户代码的 GM 写**照写**
>    → 它会用全 0 覆盖 AIV 的正确结果。探针里用 `if ASCEND_IS_AIV { ... }` 显式门控后消失。
>    原始症状（未门控时）：`[kernel] Max(a,b) n=4 : 4.0000 5.0000 3.0000 7.0000`（AIV）
>    与 `[probe] test=8 ... n=4 vals=0 0 0 0`（AIC 后写）。

---

## Q1 —— 哪些 Vector API 在 CPU 孪生里编译+链接+跑出正确的值

全部 **编译/链接通过**（`grep -c "error:" logs/FULL.log` → `0`），全部 **值正确**。
下表 verdict 均由 `[probe] test=N ...` 行（GM 回读）判定，`attempt=1` 表示一次就成功。

| # | API（Level-2 count 形式） | 实测输出（GM 回读，逐字） | 期望 | verdict |
|---|---|---|---|---|
| 0 | `Adds(d, x, 2.5f, 8)` | `vals=3.5 4.5 5.5 6.5 7.5 8.5 9.5 10.5` | 3.5…10.5 | ✅ 正确 |
| 1 | `Muls(d, x, -2.0f, 8)` | `vals=-2 -4 -6 -8 -10 -12 -14 -16` | -2…-16 | ✅ 正确 |
| 2 | `Add(d, x, y, 8)` | `vals=1 12 23 34 45 56 67 78` | x+y | ✅ 正确 |
| 3 | `Sub(d, y, x, 8)` | `vals=-1 8 17 26 35 44 53 62` | y-x | ✅ 正确 |
| 4 | `Mul(d, x, y, 8)` | `vals=0 20 60 120 200 300 420 560` | x*y | ✅ 正确 |
| 5 | `Duplicate(d, 7.5f, 8)` | `vals=7.5 7.5 7.5 7.5 7.5 7.5 7.5 7.5` | 全 7.5 | ✅ 正确 |
| 6 | `Sqrt(d, {0,1,4,…,49}, 8)` | `vals=0 1 2 3 4 5 6 7` | 0..7 | ✅ 正确 |
| 7 | `Abs(d, {-3,2,-1,0,4.5,-4.5,7,-8}, 8)` | `vals=3 2 1 0 4.5 4.5 7 8` | 3,2,1,0,4.5,4.5,7,8 | ✅ 正确 |
| 8 | `Max(d, a, b, 4)` | `vals=4 5 3 7` | 4,5,3,7 | ✅ 正确 |
| 9 | `Min(d, a, b, 4)` | `vals=1 2 3 0` | 1,2,3,0 | ✅ 正确 |
| 10 | `WholeReduceSum(d, x, /*mask=count*/8, 1, 1, 1, 8)` | `n=1 vals=36` | 1+…+8=36 | ✅ 正确 |
| 11 | `ReduceSum(d, x, tmp256f, 8)` | `n=1 vals=36` | 36 | ✅ 正确 |
| 12 | `ReduceSum(d, x, tmp**1 float**, 8)` | `n=1 vals=36` | 36 | ✅ 正确（见下） |
| 13 | `ReduceSum(d, x, tmp, 1000)` | `n=1 vals=1000` | 1000 | ✅ 正确 |

原始 stdout 片段（`logs/FULL.log`）：
```
[probe] test=0 attempt=1 n=8 vals=3.5 4.5 5.5 6.5 7.5 8.5 9.5 10.5
[probe] test=1 attempt=1 n=8 vals=-2 -4 -6 -8 -10 -12 -14 -16
[probe] test=2 attempt=1 n=8 vals=1 12 23 34 45 56 67 78
[probe] test=3 attempt=1 n=8 vals=-1 8 17 26 35 44 53 62
[probe] test=4 attempt=1 n=8 vals=0 20 60 120 200 300 420 560
[probe] test=5 attempt=1 n=8 vals=7.5 7.5 7.5 7.5 7.5 7.5 7.5 7.5
[probe] test=6 attempt=1 n=8 vals=0 1 2 3 4 5 6 7
[probe] test=7 attempt=1 n=8 vals=3 2 1 0 4.5 4.5 7 8
[probe] test=8 attempt=1 n=4 vals=4 5 3 7
[probe] test=9 attempt=1 n=4 vals=1 2 3 0
[probe] test=10 attempt=1 n=1 vals=36
[probe] test=11 attempt=1 n=1 vals=36
[probe] test=12 attempt=1 n=1 vals=36
[probe] test=13 attempt=1 n=1 vals=1000
```

### `ReduceSum`(Level-2, `count` 形式) 的 `sharedTmpBuffer` 真实要求

* 代码路径（**PROVEN by 源码**）：`impl/basic_api/kernel_operator_vec_reduce_intf_impl.h:949`
  `#if __NPU_ARCH__ == 2201` 分支 → 第 960 行
  `ReduceSumImpl<PrimType,isSetMask>((__ubuf__ PrimType*)dst.GetPhyAddr(), (__ubuf__ PrimType*)src.GetPhyAddr(), count);`
  —— 三参重载（`impl/basic_api/dav_c220/kernel_operator_vec_reduce_impl.h:153`）**根本不接收
  sharedTmpBuffer**，只做 `set_mask_count(); set_vector_mask(0,count); vcadd(...); get_acc_val()`。
* **PROVEN by 执行**：test 12 传了一个 **1 个 float（4 字节）** 的 tmp buffer，输出仍为 36。
  ⇒ 在 `__NPU_ARCH__=2201` 上 `sharedTmpBuffer` **只要求"传一个 tensor"，内容/大小完全不被读**；
  真正需要 tmp 的是别的 arch 分支（`#else` 里的 `elementNumPerRep` 拆分路径）。
* 形式上界由 `ASCENDC_CHECK_VALUE_RANGE(count, 1, TOTAL_UB_SIZE / sizeof(PrimType), ...)`
  （intf_impl.h:948）约束，fp32 下 = 192K/4 = **49152**。

---

## Q2 —— ★ `Gather` 的 `srcOffset` / `srcBaseAddr` 单位：**BYTE**（字节），不是元素

**判别实验设计**：`src[i] = i`（值 == 元素下标），于是 `dst[j]` 的数值**直接就是被读到的元素下标**，
元素假设与字节假设给出的数值不同，一眼可判。

| # | 调用 | 实测 `vals`（逐字） | 元素假设应为 | 字节假设应为 | 结论 |
|---|---|---|---|---|---|
| 20 | `Gather(d,s,off{0,8,16,24}, 0, 4)` | `0 2 4 6` | 0,8,16,24 | **0,2,4,6** | **字节** |
| 21 | `Gather(d,s,off{0,32,64,96}, 0, 4)` | `0 8 16 24` | 0,32,64,96 | **0,8,16,24** | **字节** |
| 23 | `Gather(d,s,off{0,4,8,12}, base=0, 4)` | `0 1 2 3` | 0,4,8,12 | **0,1,2,3** | **字节** |
| 24 | `Gather(d,s,off{8,0,16,4}, 0, 4)` | `2 0 4 1` | 8,0,16,4 | **2,0,4,1** | **字节 + 顺序无关** |
| 25 | `Gather(d,s,off{12,12,12,12}, 0, 4)` | `3 3 3 3` | 12,12,12,12 | **3,3,3,3** | **字节 + 允许重复** |
| 26 | `Gather(d,s,off{0,128,256,384}, 0, 4)` | `0 32 64 96` | 0,128,256,384 | **0,32,64,96** | **字节** |
| 22 | `Gather(d,s,off{0,4,8,12}, **base=32**, 4)` | `8 9 10 11` | 32,33,34,35 | **8,9,10,11** | **base 也是字节** |
| 29 | `Gather(d,s,off{1020,1024,2044,**2047**}, 0, 4)` | `255 256 511 9.3887e-44` | — | 255,256,511,**未对齐→乱码** | **字节 + 无对齐检查** |

原始 stdout（`logs/FULL.log`）：
```
[probe] test=20 attempt=1 n=4 vals=0 2 4 6
[probe] test=21 attempt=1 n=4 vals=0 8 16 24
[probe] test=22 attempt=1 n=4 vals=8 9 10 11
[probe] test=23 attempt=1 n=4 vals=0 1 2 3
[probe] test=24 attempt=1 n=4 vals=2 0 4 1
[probe] test=25 attempt=1 n=4 vals=3 3 3 3
[probe] test=26 attempt=1 n=4 vals=0 32 64 96
[probe] test=29 attempt=1 n=4 vals=255 256 511 9.3887e-44
```

**判定规则（可直接用于 kernel 设计）**：
```
dst[j] = src[ (srcBaseAddr + srcOffset[j]) / sizeof(float) ]      // 两种偏移都按 BYTE 累加
```
* test 29 是最强证据：offset=2047 不是 4 的倍数，模型**不做任何对齐检查**，直接按字节切片，
  返回值 `9.3887e-44` 正是位模式 `0x000001FF`（= 字节 FF 01 00 00）解成 float 的结果。
* test 22 vs 23 只差 `srcBaseAddr`（32 vs 0），输出整体平移 8 个元素 = 32 字节
  ⇒ **`srcBaseAddr` 同样是字节偏移**，且 `srcBaseAddr % sizeof(T) == 0` 有 assert 检查
  （`impl/basic_api/kernel_operator_vec_gather_intf_impl.h:103-105`）。

### 跨步取列（我们真正需要的形态）—— 用字节偏移写，全部正确

| # | 场景 | 字节偏移 | 实测 `vals`（逐字） | 结论 |
|---|---|---|---|---|
| 30 | 16×16 取第 3 列 | `(i*16+3)*4` | `3 19 35 51 67 83 99 115 131 147 163 179 195 211 227 243` | ✅ 非连续任意跨步 OK |
| 31 | 32×32 取第 5 列 | `(i*32+5)*4` | `5 37 69 101 133 … 901 933 965 997` | ✅ |
| 32 | 64×64 取第 7 列 | `(i*64+7)*4` | `7 71 135 199 263 … 1927 1991` | ✅ |
| 33 | 16×16 取第 9 行（连续） | `(9*16+j)*4` | `144 145 … 159` | ✅ |

**★ 反向验证（证明偏移"必须"是字节）**：test 27/28 是我按**元素**假设写的版本
（16×16 第 3 列，offset = `i*16+3`），在同一份 src 上跑出的是彻底乱码：
```
[probe] test=27 attempt=1 n=16 vals=-0 -1.08421e-19 2.52437e-29 8.59e+09 -3.85189e-34 -7.10548e-15 -131073 -2.41787e+24 1.50464e-36 6.4624e-27 2.77558e-17 1.1921e-07 512.004 2.19904e+12 9.44481e+21 4.05651e+31
```
把同一批偏移乘 4（test 30）就得到教科书式的 `3 19 35 … 243`。**这就是字节 vs 元素的判决性对照。**

---

## Q3 —— 实际 count 上限

### 3.1 逐元素 API（`Muls` / `Add`）：没有 uint8 限制，上限只由 UB 容量决定

| # | 调用 | 实测采样 `idx:val`（逐字 kernel 输出） | verdict |
|---|---|---|---|
| 40 | `Muls(d,x,2,1024)` | `0:0 1:2 512:1024 513:1026 1022:2044 1023:2046` | ✅ |
| 41 | `Muls(d,x,2,4096)` | `0:0 1:2 2048:4096 2049:4098 4094:8188 4095:8190` | ✅ |
| 42 | `Muls(d,x,2,16320)` | `0:0 1:2 8160:16320 8161:16322 16318:32636 16319:32638` | ✅ |
| 43 | `Muls(d,x,2,16384)` | `0:0 1:2 8192:16384 8193:16386 16382:32764 16383:32766` | ✅ |
| 44 | `Add(d,x,1,16320)` | `0:1 1:2 8160:8161 8161:8162 16318:16319 16319:16320` | ✅ |
| 45 | `Add(d,x,1,16384)` | `0:1 1:2 8192:8193 8193:8194 16382:16383 16383:16384` | ✅ |
| 46 | `Muls(d,x,2,**24576**)` | `0:0 1:2 12288:24576 12289:24578 24574:49148 24575:49150` | ✅（= UB 容量上限 2×24576×4=196608） |

⇒ `Muls`/`Add` 在 24576 之前**没有** 255×64 那类限制。

### 3.2 `Gather`(Level-2, fp32) —— **硬上限 16320**，超过后**静默出错**

| # | count | 实测 | verdict |
|---|---|---|---|
| 54 | 64 | `0:63 1:62 32:31 33:30 62:1 63:0` | ✅ |
| 55 | 65 (=64+1) | `0:64 1:63 32:32 33:31 63:1 64:0` | ✅ |
| 47 | 1024 | `0:1023 1:1022 512:511 513:510 1022:1 1023:0` | ✅ |
| 48 | 4096 | `0:4095 1:4094 2048:2047 2049:2046 4094:1 4095:0` | ✅ |
| 49/60 | **16320** (=255×64) | `0:16319 1:16318 8160:8159 8161:8158 16318:1 16319:0` | ✅ **上限** |
| 52 | 16321 | `n=0` + `SIGSEGV … PV_MEM::read_in_page ← GatherCompute ← vgather` | ❌ 模型段错误 |
| 53 | 16336 | 同上 SIGSEGV | ❌ 模型段错误 |
| 61 | **16384** (=128×128, tail=0) | `n=8 vals=16384 16384 0 16383 …`，kernel: `nmis=16384 first=0 last=16383` | ❌ **一个都没写** |
| 62 | 16385 | `nmis=16384 first=0 last=16383`；只有 `d[16384]` 被写 | ❌ 只写 tail |
| 63 | 16386 | 只有 `d[16384..16385]` 被写 | ❌ 只写 tail |
| **66** | **16448** (=257×64, tail=0) | `nmis=16384 first=64 last=16447` | ❌ **只写前 64 个** |

原始 stdout（`logs/FULL.log`）：
```
[probe] test=49 attempt=1 n=6 vals=16319 16318 8159 8158 1 0
[probe] test=52 attempt=5 n=0 -> KERNEL-DIED-OR-NO-OUTPUT
[probe] test=61 attempt=1 n=8 vals=16384 16384 0 16383 1.81685e+28 2.23096e-15 3.34626e+14 379.763
[probe] test=62 attempt=1 n=8 vals=16385 16384 0 16383 2.08159e-07 6.65572e+25 6.18734e+07 0
[probe] test=63 attempt=1 n=8 vals=16386 16384 0 16383 2.08159e-07 6.65572e+25 6.18734e+07 1
[probe] test=66 attempt=1 n=8 vals=16448 16384 64 16447 6.89763e-18 6.93589e+29 3.72396e+09 2.38116e+14
```
（`n,cnt,first_mismatch,last_mismatch` 依次为 `vals` 的前 4 个）

**机理（源码 + 实测吻合）**：`impl/basic_api/kernel_operator_vec_gather_intf_impl.h:197-198`
```cpp
const uint32_t elementCountTail = count % elementCountSingleRepeat;   // fp32: % 64
const uint8_t  repeatTime      = count / elementCountSingleRepeat;    // ★ 截断到 uint8
...
if (repeatTime > 0)       Gather(dst, src, srcOffset, base, 64, repeatTime, DEFAULT_REPEAT_STRIDE);
if (elementCountTail > 0) Gather(dst[count-tail], src, srcOffset[count-tail], base, tail, 1, DEFAULT_REPEAT_STRIDE);
```
* `count = 16448 = 257×64` → `repeatTime = 257 & 0xFF = 1`，`tail = 0`
  → 只执行 1 个 64 元素的 repeat ⇒ **只写 dst[0..63]**，与 test 66 实测 `first=64` **完全一致**。
* `count = 16384 = 256×64` → `repeatTime = 256 & 0xFF = 0`，`tail = 0`
  → **两次调用都不执行** ⇒ dst 一个都没写（test 61 `nmis=16384`）。
* `count = 16321` → `repeatTime = 255` + `tail = 1`：**CPU 模型在 repeatTime=255 且带 tail 时
  SIGSEGV**（`PV_MEM::read_in_page`，test 52/53），这是**仿真器缺陷**，不是 API 语义问题；
  真机上 16321..16383 按代码逻辑应当正确，但**本轮无法在 CPU 孪生上证明** → 归入 UNKNOWN。

### 3.3 附带测出的 UB 容量上限（raw assert）

`__NPU_ARCH__=2201` 的 UB 上限是 `TOTAL_UB_SIZE = 192*1024 = 196608`
（`impl/basic_api/utils/kernel_utils_constants.h:123-124`）。超了直接 abort：
```
[ERROR][Block_0][AIV_0][.../impl/basic_api/kernel_tpipe_impl.h:350][InitBuffer][203] curPoolAddr is 196704, exceeds the limit 196608
```
（test 51：count=16385，3 个 buffer；test 64：count=24512，3 个 buffer → `curPoolAddr is 200384, exceeds the limit 196608`）
⇒ 3 张 fp32 tensor 同时存在的 `Gather`，count 实际被 UB 卡在 **≈16374** 以下。

---

## 4. 额外发现（不是题面要求，但会直接影响 kernel 设计）

### 4.1 `Gather` 另有一条"src 必须够大"的运行期检查（会 abort）

用 src 只有 2 个 float（32 字节）的探针，故意触发检查，从 assert 文本读出**最低要求**：

| count | assert 文本（逐字，`logs/sizer.log`） | 要求的 src 字节数 |
|---|---|---|
| 64 | `needs to be at least 256 bytes, while current tensor size is only 32 bytes` | 256 |
| 128 | `needs to be at least 288 bytes, …` | 288 |
| 256 | `needs to be at least 352 bytes, …` | 352 |
| 1024 | `needs to be at least 736 bytes, …` | 736 |
| 4096 | `needs to be at least 2272 bytes, …` | 2272 |
| 8192 | `needs to be at least 4320 bytes, …` | 4320 |
| 16320 | `needs to be at least 8384 bytes, …` | 8384 |

**7 个点全部精确落在同一条式子上**：
```
required_src_bytes = repeatTime * 32 + 224 = (count / 64) * 32 + 224
```
（等价写法：`count/2 + 224`；`count=16320 → 255*32+224 = 8384` ✅）
不满足时的**完整原始报错**：
```
[ERROR]Failed to check srcOffsetLocal size in Gather when in normal mode, tensor size needs to be at least 8384 bytes, while current tensor size is only 1024 bytes.
[ERROR][Block_0][AIV_0][.../impl/basic_api/kernel_operator_vec_gather_intf_impl.h:109][Gather][144] Failed to pass Gather mask count mode check.
```
**对我们的实际影响 = 无**：我们取列时 `src` 是整块矩阵 tile（远大于 `count/2+224`）。
（注：test 78 用 183 float = 732 B < 736 B 却**没有** abort，推测 `src.GetSize()` 是拿
TBuf 32 字节对齐后的 736 B 去比较 —— **这是推断，未单独验证**。）

### 4.2 `srcOffset` 本身**不做越界检查**

test 47 早期版本用元素量级偏移（最大 16319 字节）指向只有 4096 字节的 src，**没有报错**，
只是读回别的 UB 内容的位模式（`-9.3887e-44` 等）。检查只针对 `srcBaseAddr`
（`CheckValueRange<uint32_t>(srcBaseAddr, 0, src.GetSize()*sizeof(T)-1, ...)`，intf_impl.h:101）。

---

## 5. 用到的声明位置（`grep -n` 原文，`A=/home/wzh/go/ascend/cann-9.0.0`）

```
### include/basic_api/kernel_operator_vec_binary_scalar_intf.h        （Level-2 Adds / Muls）
 92:__aicore__ inline void Adds(const LocalTensor<T>& dst, const LocalTensor<T>& src, const T& scalarValue,
 93-    const int32_t& count);
163:__aicore__ inline void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src, const T& scalarValue,
164-    const int32_t& count);
### include/basic_api/kernel_operator_vec_binary_intf.h               （Add/Sub/Mul/Max/Min，第 3 个重载=count 形式）
 75: Add(...)      115: Sub(...)      155: Mul(...)      294: Max(...)      334: Min(...)
### include/basic_api/kernel_operator_vec_duplicate_intf.h
 62:__aicore__ inline void Duplicate(const LocalTensor<T>& dst, const T& scalarValue, const int32_t& count);
### include/basic_api/kernel_operator_vec_unary_intf.h
188:__aicore__ inline void Abs(const LocalTensor<T>& dst, const LocalTensor<T>& src, const int32_t& count);
330:__aicore__ inline void Sqrt(const LocalTensor<T>& dst, const LocalTensor<T>& src, const int32_t& count);
### include/basic_api/kernel_operator_vec_reduce_intf.h
150:__aicore__ inline void WholeReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
        (uint64_t mask[], ...)   ← 数组 mask（bit）形式
194:__aicore__ inline void WholeReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
        (int32_t mask, ...)      ← ★ 本探针用的 count-mask 形式
302:__aicore__ inline void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
        (const LocalTensor<T>& sharedTmpBuffer, const int32_t count);   ← ★ Level-2
### include/basic_api/kernel_operator_vec_gather_intf.h
 92:__aicore__ inline void Gather(const LocalTensor<T>& dst, const LocalTensor<T>& src,
        (const LocalTensor<uint32_t>& srcOffset, const uint32_t srcBaseAddr, const uint32_t count); ← ★ Level-2
### impl/basic_api/kernel_operator_vec_gather_intf_impl.h
101:    CheckValueRange<uint32_t>(srcBaseAddr, 0, src.GetSize() * sizeof(PrimType) - 1, "srcBaseAddr", "Gather");
103:    ASCENDC_DEBUG_ASSERT((srcBaseAddr % sizeof(PrimType) == 0), ...);
163:template <typename T>  … Level-2 Gather 定义
190:        elementCountSingleRepeat = 64;                 // fp32
197:    const uint32_t elementCountTail = count % elementCountSingleRepeat;
198:    const uint8_t repeatTime = count / elementCountSingleRepeat;   // ★ uint8 截断
201:    if (repeatTime > 0) { Gather(dst, src, srcOffset, srcBaseAddr, 64, repeatTime, DEFAULT_REPEAT_STRIDE); }
205:    if (elementCountTail > 0) { Gather(dst[offset], src, srcOffset[offset], srcBaseAddr, tail, 1, DEFAULT_REPEAT_STRIDE); }
### impl/basic_api/dav_c220/kernel_operator_vec_gather_impl.h
 48:__aicore__ inline void GatherImpl(__ubuf__ T* dstLocal, __ubuf__ T* srcLocal, __ubuf__ uint32_t* srcOffsetLocal,
 56:        uint32_t offsetAddr = (uint64_t)srcLocal + srcBaseAddr;     // ← 指针 + 字节偏移
 65:            vgather((__ubuf__ uint32_t *)dstLocal, srcOffsetLocal, offsetAddr, dstRepStride, repeatTime);
### impl/basic_api/kernel_operator_vec_reduce_intf_impl.h      （ReduceSum Level-2）
948:    ASCENDC_CHECK_VALUE_RANGE(count, 1, TOTAL_UB_SIZE / sizeof(PrimType), "count", "ReduceSum");
949:#if __NPU_ARCH__ == 2201
960:    ReduceSumImpl<PrimType, isSetMask>(dst.GetPhyAddr(), src.GetPhyAddr(), count);   // sharedTmpBuffer 未使用
### impl/basic_api/dav_c220/kernel_operator_vec_reduce_impl.h
153:__aicore__ inline void ReduceSumImpl(__ubuf__ T* dst, __ubuf__ T* src, uint32_t count)
### impl/basic_api/utils/kernel_utils_constants.h
123:const int32_t TOTAL_VEC_LOCAL_SIZE = 184 * 1024;      // for __NPU_ARCH__ == 2201
124:const uint32_t TOTAL_UB_SIZE = 192 * 1024;            // = 196608，与运行期 assert 完全一致
### impl/basic_api/utils/kernel_utils_macros.h
383:#define KERNEL_TASK_TYPE(key, value)  ENABLE_FEATURE_FOR_COMPILE(key, value)
386:#define KERNEL_TASK_TYPE_DEFAULT(value)  ENABLE_FEATURE_FOR_COMPILE(default, value)
```
（完整版另存 `logs/api_header_lines.txt`）

---

## 6. PROVEN by execution vs UNKNOWN

### 已被执行证明（PROVEN，均在 `logs/FULL.log` 有原始行）
1. `Adds / Muls / Add / Sub / Mul / Duplicate / Sqrt / Abs / Max / Min` 的 Level-2 count 形式：
   编译、链接、运行、数值全对。
2. `WholeReduceSum` 的 **count-mask**（`int32_t mask`）Level-0 形式可用，1..8 求和 = 36。
3. `ReduceSum` Level-2 count 形式可用；在 `__NPU_ARCH__=2201` 上 **`sharedTmpBuffer` 的内容/大小完全不被使用**
   （4 字节 tmp 也给出 36）。形式上界 `count ≤ TOTAL_UB_SIZE/sizeof(T)`。
4. **`Gather` Level-2 在 CPU 孪生里可用**，且 **`srcOffset` 与 `srcBaseAddr` 的单位都是 BYTE**。
5. `Gather` 的偏移**可以任意**（非单调、重复、超大跨步均可），**不做对齐检查**，也不检查越界。
6. 跨步取列（16×16 / 32×32 / 64×64 的列、行）在字节偏移下结果**完全正确**。
7. `Gather` fp32 上限：**count ≤ 16320 正确**；`count ≥ 16384` 且 `count % 64 == 0` → **静默不写**；
   `count = 16384+k` (k=1..63) → **只写最后 k 个**；`count = 16448` → **只写前 64 个**
   （直接印证 `repeatTime` 的 `uint8` 截断）。
8. `Muls`/`Add` 没有该限制，count=24576 仍正确（UB 容量所限）。
9. UB 上限 = 196608 字节；超限 abort，原文
   `curPoolAddr is 196704, exceeds the limit 196608`。
10. `Gather` 有一条 `required_src_bytes = (count/64)*32 + 224` 的 src 尺寸检查（7 点精确拟合）。
11. CPU 孪生即使声明 `KERNEL_TASK_TYPE_AIV_ONLY` 也会跑 AIC 进程，且 AIC 会写 GM 覆盖 AIV 结果。

### 仍未确定（UNKNOWN，不猜）
1. **`count = 16321..16383`（repeatTime=255 且 tail>0）在真机上是否完全正确**：
   代码逻辑推断应当正确，但 CPU 模型在这条路径上 **SIGSEGV**
   （`PV_MEM::read_in_page ← GatherCompute ← vgather`，见 test 52/53），故无执行证据。
2. **`count/64 ≥ 256` 时真机是否也是 uint8 截断**：CPU 模型如此（test 66 铁证），
   但这是**仿真器行为**；真机 ISA 是否相同未证。
3. **`src` 尺寸只比检查阈值略大时，为什么正确产出的元素数会明显少于 count**：
   实测 `first_mismatch ≈ src.GetSize()`（src=600→600，src=96→96，src=300→304，src=184→184），
   机理未查明；只要 `src` 是整块矩阵 tile（远大于阈值）就不会遇到。
4. 其它 dtype（half / int32）、其它 arch（3510/3113 走的是完全不同的实现分支）未测。
5. `Sqrt` 对负输入、`Abs` 对 `-0.0`、`Max/Min` 对 NaN 的行为未测。
6. `Gather` Level-0 的 bit-mask（`uint64_t mask[]`）形式未测（本探针只用 Level-2 与 count-mask）。
