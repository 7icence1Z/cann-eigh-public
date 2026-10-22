# w86-g256 — w80 的全部提速门控到 `n > 200`（n≤200 逐位等于 w77，n=256 走快路）

基线：`w80-fast`（含合并 GEMM `n>=8`、u/v UB 缓存、matvec f32+Kahan、rank-2 f32）。
目标：**n ≤ 200 的代码路径与 w77-safe-v2 逐位一致；n = 256 走 w80 快速路径；n > 256 秒退。**
（平台 tc3/tc9 是 n=256，现在被护栏秒退得 0；本变体让它们真算，每个值 8.33 pp。）

---

## 0. 结论

| 项目 | 结果 |
|---|---|
| n≤200 与 w77 逐位一致 | **是**：150 个组合（n∈{50,64,100,128,200} × b∈{1,2,4} × uplo{0,1} × 5 族），**λ 不同项 0，V 不同项 0** |
| n=256 与 w80-fast 逐位一致 | **是**：10 个组合（5 族 × 2 uplo，b=4），不同项 **0** |
| n=256 b=4 / b=1 judge | **10/10 PASS**（λ 坏 0，orth 1.45e-05~1.55e-05，rec 9.13e-07~9.65e-07） |
| 12-tc 全套（含 tc3/tc9 = n256） | **0 失败** |
| refcases --maxn 256 | **0 失败** |
| n=256 b=1 耗时 | **139 ms**（w80-fast 142 ms；目标 ≈166 ms ✓） |
| n=256 b=4 耗时 | **492 ms**（w80-fast 487 ms） |
| n=200 b=2 耗时 | **318 ms**（w77 319 ms；w80-fast 177 ms ⇒ 按设计回到 w77 速度） |
| n=256 UB | **147168 B / 196608 B**（可用 188416，余量 41 KB） |

---

## 1. 改了什么（只动 `linalg_eigh.cpp`，其余 3 个文件与 w80-fast 相同）

全部改动都是「加一个 `rootN`/`n > 200` 的门」，n≤200 时执行 w77 的原表达式：

| # | 位置 | w80-fast | w86-g256 |
|---|---|---|---|
| ① | `M1DDlaed3` 两处向量化 GEMM 门 | `n >= 8` | `(rootN > 200) ? (n >= 8) : (n == rootN)` |
| ② | `M1DTridiagPar` 的 `cacheUV` | `… && (nSub == 1)` | `… && (nSub == 1) && (n > 200)` |
| ③ | matvec 累加 | f32 乘积 + Kahan | `if (n > 200)` Kahan，`else` w77 两-float `acc = tf_add(acc, tf_mul(...))` |
| ④ | rank-2 增量 | f32 `dh` | `if (n > 200)` f32，`else` w77 `tf_add(tf_mul(ui,vj), tf_mul(vi,uj))` |
| ⑤ | `tCv/tCu` 的 InitBuffer + UB 预算 | `2n`/`+4n` | `uvCap = (n > 200) ? 2n : 8`；预算里 `uvFloats = (n > 200) ? 4n : 0` |

护栏保持 w80 的 `n > 256`（**n=256 真算**，n>256 秒退）。

### ⚠ 最容易踩的坑：① 的门必须看 `rootN`，不是 `n`

`M1DDlaed3(k, n, n1, …)` 里的 `n` 是**合并子块的大小**（256 的合并树里有 128/64/32… 的子块），
不是矩阵规模。第一版写成 `(n > 200) ? (n >= 8) : (n == rootN)` 时，n=256 的所有子块
（n=128,64,… 都 ≤200）掉回标量 GEMM ⇒ n=256 实测慢 25%（169 ms vs 137 ms，b=4 是 625 vs 485）。
改成 `rootN > 200` 后立刻回到 w80 的 139/492 ms。**谁再改这里，务必用 rootN。**

另外 ③④ 第一版把 `if (kahan)` 放在内层 j 循环里（每次迭代一个分支），实测没有额外损失，
但已改为把整个循环提到分支里（两段循环体），既去掉每迭代分支，也保证 n≤200 的循环体与 w77 逐字相同。

---

## 2. 逐位一致性证据

### 2.1 n ≤ 200 vs `w77-safe-v2`（核心保证）

对每个组合：同一份输入矩阵（judge 的 `make_A`，5 族 × 2 uplo × seed=12345）× b ∈ {1,2,4}，
两个变体各跑一次，输出按 **uint32 位模式**逐元素比较（NaN 也能正确判等）：

| n | 组合数 | λ 不同项 | V 不同项 |
|---|---|---|---|
| 50 | 30 | 0 | 0 |
| 64 | 30 | 0 | 0 |
| 100 | 30 | 0 | 0 |
| 128 | 30 | 0 | 0 |
| 200 | 30 | 0 | 0 |
| **合计** | **150** | **0** | **0** |

### 2.2 n = 256 vs `w80-fast`

5 族 × 2 uplo × b=4：λ 不同项 **0**，V 不同项 **0**（n=256 走的就是 w80 的全速路径）。

---

## 3. n=256 三项指标（judge，b=1 与 b=4 数值完全相同）

| 家族 | λ 坏 | max\|Δλ\| | ‖QᵀQ−I‖ | 重构 |
|---|---|---|---|---|
| random | 0 | 2.25e-06 | 1.47e-05 | 9.18e-07 |
| cluster | 0 | 2.19e-07 | 1.48e-05 | 9.15e-07 |
| tight | 0 | 3.22e-07 | 1.47e-05 | 9.13e-07 |
| laplacian | 0 | 1.78e-05 | 1.46e-05 | 9.26e-07 |
| scaled | 0 | 2.08e-03 | 1.55e-05 | 9.65e-07 |

（scaled 的 2.08e-03 是绝对值、该族 \|λ\|~3e4，相对 7e-8，容差 1e-4·\|λ\| ≈ 3，PASS。）

---

## 4. 耗时三方对比（本机 hostsim，bench.py 中位数×5）

| 场景 | w77-safe-v2 | w80-fast | **w86-g256** |
|---|---|---|---|
| n=200 b=2 | 319 ms | 177 ms | **318 ms**（= w77，按设计） |
| n=256 b=1 | 19 ms（护栏秒退） | 142 ms | **139 ms** ✓ |
| n=256 b=4 | 24 ms（护栏秒退） | 487 ms | **492 ms** ✓ |

n=256 回到 w80 的 166 ms 档（实测 139 ms，机器上还有其他 agent 并发）。
按团队 7.77× 标定推真机：n=256 b=1 ≈ **1.1 s**（墙 2.12 s，勉强在墙内）；b=4 ≈ 3.8 s（平台 tc3/tc9 的 batch 未知，若是 b=4 会破墙）。

---

## 5. 真机风险自述（重要）

1. **n=256 这条路径真机从未验证**。它只是把 w80-fast 的 n=256 路径原样搬过来（w80-fast 平台实测
   n=256 是 RE，见 attempts/w76-n256-re）。如果 RE 的根因是 w80 的 f32 提速（rank-2/matvec），
   那本变体在 n=256 上**也会 RE**；一旦 RE，按平台规则可能把后续 case 连坐成 Skipped（最坏从 7/12 掉到 4/12）。
2. 回退开关极简单：把 `Process()` 里两处 `n > 256` 改回 `n > 200`，就退回 w77 的 7/12 行为
   （n≤200 逐位不变这条保证不受影响）。
3. n=256 的 UB 用量 147168 B（<188416），余量 41 KB；workspace b=1 19.3 MB / b=4 30.5 MB。
4. 无新增 API、无命名空间级全局变量；新增的 `uvCap/uvFloats` 都是函数内 const。

---

## 6. 复验

```powershell
cd D:\cann2026\tools\hostsim_w82   # 私有副本（共享 tools/hostsim 的 shim 被别的 agent 改坏过）

# n=256 三项指标
python judge.py D:\cann2026\cann-eigh-w27\eigh\variants\w86-g256 --n 256 --b 4
python judge.py D:\cann2026\cann-eigh-w27\eigh\variants\w86-g256 --n 256 --b 1
# 12-tc + 真用例
python judge.py D:\cann2026\cann-eigh-w27\eigh\variants\w86-g256
python refcases.py D:\cann2026\cann-eigh-w27\eigh\variants\w86-g256 --maxn 256
# 逐位一致性（150 组合，期望 λ/V 不同项都为 0）
python _id86.py
# 耗时
python bench.py D:\cann2026\cann-eigh-w27\eigh\variants\w86-g256 256 1 0 5
```

注意：**不要并行跑不同变体**（共享 `_kernel_under_test.cpp` 与 `.cache` 会互相踩）。

---

## 7. 文件清单

| 文件 | 改动 |
|---|---|
| `linalg_eigh.cpp` | ①~⑤ 五处门控（+约 40 行，含注释） |
| `linalg_eigh_tiling.h` / `tiling_key_linalg_eigh.h` / `op_host_linalg_eigh.cpp` | 与 w80-fast 完全相同（host 的 `needGmWs` 本来就是 `n<=256`，n=256 的 workspace 已申请） |
