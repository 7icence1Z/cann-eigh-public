# w479 向量调用代价微基准（per-call / per-repeat）NOTE

> ⚠ **说明段与 `w479-vmb-a, w479-vmb-c, w479-vmb-off` 完全相同** —— 高度疑似从底座复制、未按本变体更新。
> 说明段只作线索，**不要当作本变体的权威描述**；下面 `VREC:AUTO` 段里的 md5 / 底座 diff / 真机提交才是可信事实。

> 目的：把「我们每次向量调用到底花多少钱」一次读准，用来决定后面是**压调用次数**还是**全押 AIC(cube)**。
> 交付三个包（A/B/C），一次只测一组；包体只在 `n == 256` 分支里多一段纯 UB 循环，**其它 n 一行未动**。

---

## 0. 一句话结论（怎么用）

真机上跑 `w479-vmb-a`，量出 `Δtc03` 与 `Δtc02`，然后：

```
bloat%      = Δtc02 / tc02_基线                  # n=64 只付代码膨胀（探针不在 n=64 跑）
探针代价     = Δtc03 − bloat% × tc03_基线         # 扣掉 icache/代码膨胀后的净探针时间
per-call(ns) = 探针代价(µs) / 200                 # = Δt_A / 200 000，换 ns 就是 /200
```

判读（写死在 §5）：
* per-call ≈ 10–20 ns ⇒ 差在**调用次数**，A 线把 317 K 压到 65 K 这条路走得通；
* per-call ≈ 50 ns 且与 repeat 数几乎无关 ⇒ **固定开销是硬墙**，cube 是唯一出路；
* per-call 随 repeat 数线性上升 ⇒ **元素量受限**（带宽/算力），要减总元素量。

---

## 1. 包与 md5

基线 = `work\w476\recover_6b0ab79c\`（**真机 12/12 的 devpass 版本**，kernel md5 `6b0ab79c0c36fe41af8ed850d64c01e7`）。

| 包 | 组 | kCount | kIters | linalg_eigh.cpp | 其余三文件 |
|---|---|---|---|---|---|
| `w479-vmb-a` | A（1 repeat，纯 per-call 底噪） | 64 | 200 000 | `ec92faee76c5b7fef823e3104aa9353a` | == 基线 |
| `w479-vmb-b` | B（4 repeat，实际形态） | 256 | 200 000 | `dcf95c094c0618e4d6f7f48cb3c8b112` | == 基线 |
| `w479-vmb-c` | C（64 repeat，看能否摊薄） | 4096 | 20 000 | `6d39dbf358caa281932bfe9f7acab063` | == 基线 |
| `w479-vmb-off` | 对照（= 基线，探针全关） | - | - | `6b0ab79c0c36fe41af8ed850d64c01e7` | == 基线 |

其余三文件在三个包里都是：
`linalg_eigh_tiling.h` = `5889a5f8231b7f5810d830554ba2cb27`（1 673 B）、
`op_host_linalg_eigh.cpp` = `0fac30dec845f8ba05ff19014178f54f`（4 182 B）、
`tiling_key_linalg_eigh.h` = `c6c571dd0ab2d307eeca93a2df4fa32b`（320 B）。

包总字节：基线 339 262 B → 探针包 A 342 456 B / B、C 342 457 B。

---

## 2. 改了什么（只有 4 处纯插入，全在 kernel 里）

| hunk | 位置 | 内容 |
|---|---|---|
| 1 | `#include "tiling_key_linalg_eigh.h"` 之后 | `#define kVecProbe 1` 开关 |
| 2 | `class KernelLinalgEigh` 之前 | `namespace eigh_vec_bench`：`kCount` / `kIters` / `Run()`（`Duplicate` + `kIters` 次 `Muls(buf, buf, alpha, kCount)` + 4 KB 落地） |
| 3 | `pipe.InitBuffer(tSm, ...)` | 探针 UB 预算 + `TBuf tP` + 「申报量够不够」运行时断言（不成立只关探针，**绝不 return**） |
| 4 | `bool firstIter = true;` 之前 | 调用点 `if (probeUbOk && (blkIdx == 0)) eigh_vec_bench::Run(tP.Get<float>(), workspace_, n);` |

**没做的事**（和上次 n=50 Wrong Answer 直接相关的都避开了）：
* 任务类型 **仍是 `KERNEL_TASK_TYPE_AIV_ONLY`**：不用 MIX、不用 AIC、不用 cube、不用 `CrossCoreSetFlag`；
* **`context->SetBlockDim()` 一个字没改**（上次的 WA 就出在这个全局减半上）；
* host 侧 0 改动 ⇒ tiling 结构的字段集合/偏移/取值与基线逐字节一致；
* 探针唯一副作用是往 **workspace**（`+32768 float`，16 MB pad 区内）写 4 KB，**不碰 eigenvalues / eigenvectors**。

守卫链（四道，缺一不跑）：
`probeUbWant = (n == 256)` → `probeUbFit`（UB 预算）→ `probeUbOk`（`tP` 申报量断言）→ `blkIdx == 0`。

---

## 3. 字段级 diff 断言（`py -3 work\w479\fielddiff.py --pkg <包>`）

```
L1 文件级   : tiling.h / host / tiling_key 三文件与基线 md5 相同        -> tiling 字段不可能变
L2 host 赋值: 11 条 tiling->X = ... 逐行相同（length/uplo/maxSweeps/tol/reorthEps/
              n/batch/strideN/numBlocks/wsPadBytes×2）
L3 kernel 读: 6 个字段（n/batch/strideN/uplo/maxSweeps/tol）读取次数与基线相同
L4 补丁面   : kernel diff = 4 个 hunk、全部纯插入、触碰 tiling 的 hunk 数 = 0
L4b 守卫链  : n==256 -> 预算 -> 申报断言 -> blkIdx==0 五条字符串全部命中
```
运行结果：`[OK] 字段级 diff 断言全过`（三包相同）。

---

## 4. 本地验证（`py -3 work\w479\check2.py`）

* 逐位对比：**3 包 × 6 case = 18/18 输出 md5 与基线完全相同**（15/16/50/64/200/256）；
* 单块 UB 峰值（hostsim `EIGH_LOG_UBUF`，按 base 去重）：

| n | 基线 | A/B/C | Δ |
|---|---|---|---|
| 15 | 4 916 B | 4 916 B | 0 |
| 16 | 5 248 B | 5 248 B | 0 |
| 50 | 47 216 B | 47 216 B | 0 |
| 64 | 69 984 B | 69 984 B | 0 |
| 200 | 176 608 B | 176 608 B | 0 |
| **256** | **160 160 B** | **177 056 B** | **+16 896**（= 4 224 float 探针缓冲，余量 11 360 B） |

* 套件：12/12（`work\w95\presubmit.py`，见 §7）；
* 举证：三个包的 exe 签名互不相同（`hostsim_2391cd8a9e` / `0ed1879d39` / `6e6da54064`），
  且 n=256 的 UB 只在探针包里 +16 896 ⇒ **确实跑的是各自的包**，不是缓存串味。

---

## 5. 判读口径（把这三个数当唯一输入）

先把**净探针代价**算出来（见 §0 的 bloat 扣除），记作 `T_A / T_B / T_C`（µs）：

```
per-call(A 组, 1 repeat)      = T_A / 200 000        （µs/次；×1000 得 ns）
per-call(B 组, 4 repeat)      = T_B / 200 000
per-call(C 组, 64 repeat)     = T_C / 20 000
每 repeat 的边际代价            = (T_C − 20 000 × per-call(A)) / (20 000 × 64)
```

| 观测 | 结论 | 下一步 |
|---|---|---|
| per-call(A) ≈ 10–20 ns | 与榜首同代硬件，差距在**调用次数** | A 线 317 K → 65 K（WY 块化 + GEMM 形态）走得通 |
| per-call(A) ≈ 50 ns 且 per-call(B)≈per-call(C)≈per-call(A) | **固定开销是硬墙**（每次调用都要付同样钱，与元素数无关） | 纯向量永远到不了 1.8 ms，**cube/AIC 是唯一出路**，资源全压 AIC |
| per-call 随 repeat 数线性上升（per-element 恒定） | **元素量受限**（带宽/算力） | 与上一条相反：要减总元素量（分块带状化等换算法） |

参考量级（若 per-call = 50 ns）：T_A ≈ 10 ms；若 per-call = 15 ns：T_A ≈ 3 ms。
**bloat 必须扣**：上次 w477 的经验是代码膨胀让各 case 慢 4.3–7%（n=256 上约 +9 ms），
和 A 组的信号同量级，所以一定要用 `tc02(n=64)` 当膨胀尺子再相减（§0 那两行公式）。

---

## 6. 提交方式（parent 执行，我不提交）

```
py -3 "CANNJudge-总库\01-核心资产\eigh工程\tools\cannjudge-submit\cannjudge_cli.py" submit ^
   --problem-url "https://cannjudge.cn/public/2026_electronic/eigh__v2" ^
   --project-dir "cann-eigh-w27\eigh\variants\w479-vmb-a" --no-wait
```
一次只交一组；想省提交就先交 A（它能单独回答「15–20 ns 还是 50 ns」这个最值钱的问题）。

## 7. 复现命令

```
py -3 work\w479\gen479.py --group A            # 生成（幂等，锚点单次命中 + 逆向自检）
py -3 work\w479\gen479.py --group A --iters 400000   # 信号不够时放大
py -3 work\w479\gen479.py --off --dst cann-eigh-w27\eigh\variants\w479-vmb-off
py -3 work\w479\check2.py                      # 逐位 + UB
py -3 work\w479\fielddiff.py --pkg <包>         # 字段级 diff 断言
py -3 work\w95\presubmit.py "cann-eigh-w27\eigh\variants\w479-vmb-a" --expect=12 --expect-plat=8
```
