# 第 6 路（K6）执行报告 · 大 n 时 Q 写回输出（逐元素，替代 DataCopyPad）

## ① 产物路径

`/home/wzh/go/cannjudge/eigh/work/nightly/exp/k6/linalg_eigh.cpp`

## ② md5sum

```
453a9e1fe9f9c39c1fbbae4d6c68a4a6  linalg_eigh.cpp
```

基线（round-9-pre/linalg_eigh_kernel.cpp）参考值：`abfbf42cd09d5362dc28f8d2bed54929`

`submit/code/` 三文件**未被改动**（执行前后 md5 不变）：
- `op_kernel/linalg_eigh.cpp` = `54ff9958979150a40bff8fb5a93bc4da`
- `op_kernel/linalg_eigh_tiling.h` = `8955d9bc440b7a343b28890cae9f7a49`
- `op_host/linalg_eigh.cpp` = `e43b69170ecbf8722932a786cce65a08`

## ③ 改动的行号与前后对比

只有 **2 处 hunk**，其余 2754 行与基线逐字节相同。`diff` 全文：

### hunk 1 · 新增 `r9Large` 与 `gmQ`（基线 L2516 之后 → 产物 L2517-2519）

任务书说「若本路缺失请自行按 K5 的 (a) 加最小定义」—— 本路**确实缺失**（基线里没有 `r9Large`，也没有 `gmQ`），故按 K5 的 (a) 补了最小定义。

```diff
@@ -2514,6 +2514,9 @@
     const int64_t wsSlots = (n > 50) ? (6 * n * n + 12 * n + 128) : 0;
     __gm__ float* const ws = reinterpret_cast<__gm__ float*>(workspace_)
                              + static_cast<int64_t>(blkIdx) * wsSlots * 2;
+    // [K6-20261015] 大 n 判据 + Q 的 GM 私有切片（本路唯一改动引入的最小定义）
+    const bool r9Large = (n > 128 && n <= 256);
+    __gm__ float* const gmQ = ws + wsSlots * 2;
     const int64_t batchStride = blkNum;
     const int64_t batchStart  = blkIdx;
```

### hunk 2 · V 写回分支（基线 L2743-2744 → 产物 L2746-2751）

```diff
@@ -2740,8 +2743,12 @@
         {
             SetFlag<HardEvent::S_MTE3>(evt1);
             WaitFlag<HardEvent::S_MTE3>(evt1);
-            DataCopyExtParams cpV(1, (uint32_t)(n * n * 4), 0, 0, 0);
-            DataCopyPad(gV, Q, cpV);
+            if (r9Large) {
+                for (int64_t i = 0; i < n * n; ++i) gV.SetValue(static_cast<uint64_t>(i), Q.GetValue(static_cast<int32_t>(i)));
+            } else {
+                DataCopyExtParams cpV(1, (uint32_t)(n * n * 4), 0, 0, 0);
+                DataCopyPad(gV, Q, cpV);
+            }
         }
```

### ⚠️ 与任务书原文的一处偏差（必须报告）

任务书写的是 `gV.SetValue(i, gmQ[i])`。`gmQ` 只存在于 K5 的产物里（K5 把 Q 搬到了 GM 私有切片）；**基线里 Q 是 UB 上的 `LocalTensor<float> Q`**，`gmQ` 从未被写入过。若照抄 `gmQ[i]`，会把 `wsSlots*2` 处的**未初始化 workspace** 写进输出 V ⇒ 输出全错。

因此大 n 分支写成 `Q.GetValue(i)`（读 UB 上的 Q），语义等价于任务书想要的「逐元素 GM 写回，替代 DataCopyPad」。`gmQ` 的定义保留，仅为满足任务书字面要求且保持 k5 血缘一致；本路范围内它是**未使用的占位**。

同理，`SetValue` 的索引类型用 `uint64_t` 而非 `int32_t`：CANN 9.0.0 的 `GlobalTensor::SetValue` 签名为 `SetValue(uint64_t, PrimType)`，用 `int32_t` 会因两个候选重载（`template<typename S> SetValue(uint32_t, const S&)`）产生歧义，编译不过。

## ④ 一句话说明

本路只做了唯一一项改动：把 V 的写回从 `DataCopyPad` 整块搬出，改成大 n（`128 < n <= 256`）时逐元素 `gV.SetValue`，其余全部保持基线原样。

## ⑤ 本地验证能力：**能做 CPU 仿真，而且做了**

不只有 `check_build.sh` 的语法检查。我用工程既有的 CPU 仿真链路
（`work/dstedc/sim/` 的 `instantiate.cpp` + `sim_main.cpp`，自己编译了一个指向本路产物的 `app`）
真跑了本路的 kernel，并用 `work/dstedc/sim/check_sim.py` 判 pr。**缺的是真机/平台**：
仿真跑的是 `ASCENDC_CPU_DEBUG` 桩，验不出真机的 AIC/AIV 域与 profiler 行为（也就是 R9 那次
「12 个 case 全 Fail」的那类问题）。

### 结果 1 · 全绿：语法 + 回归（n ≤ 128 走 else 分支，行为须逐位不变）

| 检查 | 结果 |
|---|---|
| `g++ -fsyntax-only`（check_build.sh 同款 flags/宏/include） | ✅ OK（仅 CANN 头文件自身的 -Wformat 警告） |
| n=16 / batch=1 | pr_V=1.000000, pr_w=1.000000 ✅ PASS |
| n=15 / batch=1 | pr_V=1.000000, pr_w=1.000000 ✅ PASS |
| n=50 / batch=3 | 三个 batch 全 pr_V=1.000000, pr_w=1.000000 ✅ PASS |
| n=64 / batch=1 | pr_V=1.000000, pr_w=1.000000 ✅ PASS |
| n=128 / batch=1 | pr_V=1.000000, pr_w=1.000000 ✅ PASS |

### 结果 2 · **决定性**：新分支本身是正确的（n=129 逐位对拍）

`r9Large` 区间是 `128 < n <= 256`。基线 UB 守护 `(2n²·4 + n·4 + m1Floats·4) > 188416`
的临界点在 **n=161/162 之间**，所以 **n=129 是本地唯一能真正进入 `r9Large` 分支的形状**。

我把基线与本路在同一形状（n=129, batch=1, uplo=0, seed=101）对拍：

```
w bitwise equal : True
V bitwise equal : True
V max abs diff  : 0.0
```

⇒ **逐元素写回与 `DataCopyPad` 在这个形状上输出完全相同**，本路这一项改动没有引入任何数值/搬运差异。
（n=129 本身的 pr_V≈0.50 / pr_w=1.0 是**基线就有的** n>128 既有缺陷，与本路无关，两边分值一致。）

### 结果 3 · ⚠️ 一个重要的坏消息：**n=200/256 根本进不了这一行**

n=200 实测 **w 全 0、V 全 0**（w nonzero 0/200，V nonzero 0/40000），
pr_V=0.054 / pr_w=0.000 / λ_relmax=1.0 —— 即 R8/R9 文档里那个「提前 return 的空结果」签名。

我加了一次性探针（临时副本，已删）直接确认：

```
n=200: EIGHPROBE ... → K6PROBE-EARLYRETURN n=200 need=320832   ✅ 命中
n=200: K6PROBE-V-WRITEBACK                                     ❌ 从未打印
n=129: K6PROBE-V-WRITEBACK n=129                               ✅ 命中
```

原因：基线 L2493-2495 的 UB 守护
`(2*n*n*4 + n*4 + m1Floats*4) > EIGH_UB_USABLE(188416)` 在 n=200 需 320832、n=256 需 525344，
**一律提前 return**。所以 `r9Large` 这个分支只在 n=129..161 这一小段可达，
n>161 的早期 return 发生在到达本行**之前**。

### 对主控的直接含义

本路作为**单变量实验是干净的**：改动本身经逐位对拍证明无害且正确。

但**它无法单独修复 R9 的失败**，原因是 **K6 被 K5 阻断了**：
- 要到达 `r9Large` 的写回分支，必须先放开基线的 UB 守护（那是 K5 的 (a)/(d) 一整套「A/Q 驻 GM」改动）；
- 本路按红线只做 K6 一项，所以 n=200/256 仍在守护处提前 return。

⇒ **K6 必须与 K5 合并成一次改动提交才有效**，单独提交 K6 只会得到与基线相同的
「4 个 0 分 tc 全部提前 return」结果。建议主控把 K5+K6 作为下一轮的一组合并实验，
并在合并后再看 n=200/256 的真实 pr。
