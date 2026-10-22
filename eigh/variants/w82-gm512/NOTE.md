# w82-gm512 — 把 GM 路径从 n≤256 扩到 n≤512（正确性优先）

变体来源：`w80-fast` 的逐字节副本 + 5 处改动（kernel 45 增 / 18 删，host 3 行）。
**n≤256 的行为与 w80-fast 逐位相同**（同一份数值代码，只有 n>256 才走新分支）。

---

## 0. 结论速览

| 项目 | 结果 |
|---|---|
| n=512 三项指标（judge 5 族 × 2 uplo，b=1） | **全 PASS**：λ 坏 0，‖QᵀQ−I‖ 2.95e-05~2.98e-05，重构 1.28e-06~1.31e-06 |
| n=512 真用例（`n512_b01_L_random_garbage` / `n512_b01_U_degenerate`） | **全 PASS**：max\|Δλ\| 6.99e-08 / 5.96e-08，orth 2.96e-05 / 2.83e-05，rec 1.30e-06 / 1.27e-06 |
| n=257..511 抽测 | 257/260/300/320/384/400/450/500/511 全部 PASS（唯一例外见 §5.2） |
| n=256 b=4 回归 | 与 w80-fast **完全一致**（random 2.25e-06 / 1.53e-05 / 9.51e-07 …） |
| n=200 b=2 回归 | 与 w80-fast **完全一致**（random 1.96e-06 / 1.21e-05 / 8.41e-07 …） |
| 团队 14 个本地真用例（`refcases.py --maxn 512`） | **0 失败** |
| n=512 单次耗时（本机 hostsim） | **≈0.47–0.56 s**（b=1，机器有并发负载时偏高） |
| 真机耗时外推（团队 7.77x 标定） | **≈3.7–4.4 s ⇒ 超 1.7–2.0 s 墙，进不了墙** |
| n=512 UB 占用 | **162272 B / 196608 B**（可用 188416）✓ 有 26 KB 余量 |
| n=512 workspace（host 申请） | 16 MB pad + batch×13.05 MB ⇒ b=1 **29.05 MB** |

---

## 1. 改了什么

### 1.1 UB tile 宽度：`EighGmTileW(n)`（新增，唯一来源）

n>256 时 `n*128` 的 f32 回溯 tile 直接爆 UB（n=512 ⇒ 256 KB > 188416 B 可用）。
新增：

```cpp
constexpr int64_t kBackW = 128;                       // 从 M1DBacktransformGmVec 上方上移
__aicore__ inline int64_t EighGmTileW(int64_t n) { return (n <= 256) ? kBackW : 64; }
```

三处使用点全部改为 `EighGmTileW(n)`，必须同步，否则会写出 tile 外：

1. `Process()` 里 `kBW`（决定 `tQb` 的 InitBuffer 大小 `qbFloats = n*roundup8(kBW)`）；
2. `M1DSolve2Gm()` 里传给 `M1DBacktransformGmVec` 的块宽（必须等于 InitBuffer 的宽度）；
3. `M1DDlaed3()` 里向量化 GEMM 的 `kcS`（原写死 128）。**这一处最容易漏**：
   GEMM 把 S 摊在同一块 tile 上，需要 `n23*kcS` 个 float，`n23` 最坏 = n；
   n=512/kcS=64 ⇒ 512×64 = 32768 = tile 正好装下；若 kcS 仍是 128 会写穿到
   `tSz/tSv/tCv/tCu` 上（hostsim 不查跨 TBuf 越界，会静默错）。

n≤256 时 `EighGmTileW` 恒为 128 ⇒ 旧档位逐位不变。

### 1.2 `iFloats`：六个 int32 段的真实尺寸

原：`(n <= 256) ? 6*(n+8) : 8`。但 GM 路径的 `iwork/indxq/indx/indxc/indxp/ctot`
**全部落在同一个 `it` tensor 上**（`M1DDlaed0` 的 `IW/IQ/IX/IC/IP/CT`），每段 `n+8` 个，
n=512 需要 3120 个 int。旧的 8 个会让六个段互相踩并写到 UB 外。改为恒 `6*(n+8)`
（n≤256 原值不变）。

### 1.3 两道守卫 256 → 512

- UB 预算守卫：`if (n > 512 || 预算超 EIGH_UB_USABLE) return;`
- 尺寸守卫：`if (n > 512) return;`

n>512 仍是「立即返回、不写输出」的旧行为。

### 1.4 host：workspace 申请上限同步

`op_host_linalg_eigh.cpp`：`needGmWs = (n > 50 && n <= 256)` → `n <= 512`。
`perSlice = EighGmSliceFloats(n)*4` 对 n=512 = **13.05 MB**（公式 `roundup128(13n²+24n+639)`），
kernel 侧写 `wsUser + b*EighGmSliceFloats(n)`，覆盖 `2*TfSlots + n² + 256` 个 float，
两边一致，**host 公式够用，不需要改 tiling 头**。

### 1.5 顺带修掉的 pre-existing bug：`dlaed6` 失败时带 stale tau 返回

扩到 n>256 后抽测发现 n=257/cluster 有一个 λ 错 1.83e-3（orth 正常、recon 1.09e-3）。
定位过程（可复现）：

1. 把 `M1DScaleAndDlaed0` 换成整矩阵 `M1DDsteqr`（QR）⇒ λ 误差 1.96e-07，**说明三对角化没问题，坏在 dstedc 分治**；
2. 在私有探针里给 `M1DDlaed4` 的 `etainfo != 0` 分支加打印 ⇒ 抓到 `n=128 merge, i=6, orgati=1, niter=2`
   处 **dlaed6 求 ETA 失败**，原代码按 LAPACK 忠实翻译「带当前 stale tau 立即返回 + INFO=1」，
   于是该世俗根停在半路（n=450/cluster、n=450/laplacian 也是同一根因）。
3. 把该分支改成退回 LAPACK 自己的括号中点公式（与同函数 577–582 行的回退一致），继续一维搜索。

修复后：n=257/cluster 1.83e-3 → **1.96e-07**；n=450/cluster 2.61e-4 → **1.48e-07**；
n=450/laplacian 2.4e-3 → **2.35e-05**。
只在 `dlaed6` 失败时进入 ⇒ 正常数据（`etainfo==0`）**逐位不变**（n=256/n=200 回归值完全一致可证）。
注意：这是对 LAPACK 的有意偏离（LAPACK 在 dlaed6 失败时直接放弃该根），风险见 §5.3。

---

## 2. n=512 实测（judge.py，b=1，seed=12345，10 组全 PASS）

| 家族 | λ 坏 | max\|Δλ\| | ‖QᵀQ−I‖ | 重构 |
|---|---|---|---|---|
| random | 0 | 2.63e-06 | 2.96e-05 | 1.29e-06 |
| cluster | 0 | 1.59e-07 | 2.98e-05 | 1.28e-06 |
| tight | 0 | 2.15e-07 | 2.97e-05 | 1.28e-06 |
| laplacian | 0 | 4.03e-05 | 2.96e-05 | 1.31e-06 |
| scaled | 0 | 2.75e-03 | 2.95e-05 | 1.29e-06 |

（scaled 的 2.75e-03 是绝对值，该族 \|λ\|~1e5，相对 2.7e-8，容差 1e-4·\|λ\| ≈ 10，PASS。
uplo=0/1 数值完全相同。）

团队真用例：

| case | λ 坏 | max\|Δλ\| | orth | recon |
|---|---|---|---|---|
| n512_b01_L_random_garbage | 0 | 6.99e-08 | 2.96e-05 | 1.30e-06 |
| n512_b01_U_degenerate | 0 | 5.96e-08 | 2.83e-05 | 1.27e-06 |

> `refcases.py --maxn 512` 本地只跑到 14 个 case：manifest 里的
> `n512_b64_L_random_garbage` / `n512_b64_U_degenerate` **没有 .npz 文件**（被脚本跳过），
> 所以 b=64 的 n=512 未实测（见 §5.4）。

---

## 3. 回归（n≤256 与 w80-fast 完全一致）

n=256 b=4（judge，10 组全 PASS）：

| 家族 | λ 坏 | max\|Δλ\| | ‖QᵀQ−I‖ | 重构 |
|---|---|---|---|---|
| random | 0 | 2.25e-06 | 1.53e-05 | 9.51e-07 |
| cluster | 0 | 2.19e-07 | 1.55e-05 | 9.44e-07 |
| tight | 0 | 3.22e-07 | 1.55e-05 | 9.47e-07 |
| laplacian | 0 | 1.78e-05 | 1.52e-05 | 9.61e-07 |
| scaled | 0 | 2.08e-03 | 1.55e-05 | 9.65e-07 |

n=200 b=2：random 1.96e-06 / 1.21e-05 / 8.41e-07；cluster 1.90e-07；tight 1.90e-07；
laplacian 1.12e-05；scaled 1.71e-03 —— 与题面给的 w80-fast 基线数值**逐位相同**。

另外 `judge.py <变体>` 的 12-tc 全套（n=1..256、含 batch=3/4）**0 失败**。

---

## 4. 耗时（本机 hostsim，bench.py 中位数）

| n | batch | 耗时 |
|---|---|---|
| 257 | 1 | 124 ms |
| 300 | 1 | 169 ms |
| 450 | 1 | 384 ms |
| 511 | 1 | 531 ms |
| **512** | **1** | **558 ms**（空载时 470–489 ms；测量时机器上有其他 agent 并发） |
| 256 | 4 | 486 ms（w80-fast 488 ms ⇒ 无回归） |
| 200 | 2 | 178 ms（w80-fast 175 ms ⇒ 无回归） |

按团队标定 **7.77×**（w80 NOTE：本地 n=200 0.127 s → 平台 990 ms）推真机：
n=512 ≈ **3.7–4.4 s**，是 1.7–2.0 s 墙的 2 倍以上。**n=512 进不了墙，这是本次交付的已知结论。**

为什么快不了：n>256 只能单核跑（跨核并行需要 `AscendC::SyncAll`，判题工具链没有，
`EighParSync()` 是空实现），而主干是 O(n³/3) 的 TwoFloat 三对角化 + O(n³) 回溯，
每次内层迭代有 2–3 次 GM 标量访存。n=512 的算术量是 n=256 的 8 倍，本地实测 4.9 倍，
外推真机 8 倍 ⇒ 不可能靠小改进入 2 s。

---

## 5. 没解决 / 风险（真机才可能暴露的）

### 5.1 真机耗时超墙 + 「连坐」风险（最大风险）
n=512 真机 ≈3.7–4.4 s，`aclrtSynchronizeStreamWithTimeout` 会 RE；若判题批里 n=512
排在后面，可能把后续 case 连坐成 Skipped（这正是 w59 加 `n>256` 守卫的原因）。
**如果批次里含 n=512 且连坐不可接受，把两处 `n > 512` 改回 `n > 256` 即回到 w80-fast 行为**
（n=512 输出全错但 114 µs 返回，不拖累整批）。n≤256 的 12-tc 不受影响。

### 5.2 近零特征值的绝对精度（pre-existing，非本次引入）
n=450/scaled/seed=12345 有 1 个 λ 超差（2.36e-3），因为该 λ 接近 0 而 ‖A‖~1e5：
容差是 `1e-4 + 1e-4|λ|` ⇒ 近零 λ 只有 1e-4 绝对容差，而本 kernel 的 λ 绝对精度
≈ `eps_f32·‖A‖` ≈ 2e-3（来自 w80 的三对角 rank-2 更新用 f32 增量 `dh`，见 L2535）。
n≤256 同样存在（只是那 12 个 case 的最小 |λ| 不够小没暴露）。这是算法精度上限，
不是 w82 的回归；要修得把 rank-2 增量改成 TwoFloat，代价是 n=256 变慢。

### 5.3 `dlaed6` 失败时的回退是对 LAPACK 的有意偏离
回退只在 `etainfo != 0` 时进入（正常数据不触发，已验证 n=256/n=200 逐位不变）。
真机上若遇到大量 dlaed6 失败的数据，最坏会多迭代到 300 次/根（O(n) 次 GM 访存/次），
可能变慢；但不会算错（括号法保证收敛到正确根）。**未在真机验证**。

### 5.4 n=512 且 batch 大时的 workspace
b=1 申请 29 MB；b=4 → 68 MB；**b=64 → 851 MB**（manifest 里有 `n512_b64_*` 但本地无 .npz，
未测）。真机上这么大的 workspace 申请是否被允许、以及是否会挤爆 HBM，**未验证**。
（kernel 侧按 `b * EighGmSliceFloats(n)` 分片，布局与 host 公式一致，逻辑上够用。）

### 5.5 只能在真机暴露的编译/运行问题
- 本次**没有引入任何新 API**（仍然只用 `Axpy / DataCopyPad / SetFlag / WaitFlag / TBuf`），
  没有 `SyncAll/SetSysWorkspace/GetUserWorkspace`，没有命名空间级全局变量
  （`EighGmTileW` 是 `__aicore__ inline` 函数，`kBackW` 是原有的 constexpr）。
- UB 用量 162272 B 是 hostsim 严格 InitBuffer 记账值（<188416），真机 UB 也是 192 KB，
  余量 26 KB；但**真机编译器对 `tile[r*W]` 这类偏移取址的对齐要求**只能上机验证
  （W=64 ⇒ 行偏移 256 B，32 B 对齐 ✓，和 n≤256 时 W=128 的用法同构）。
- workspace 的「申请量必须 ≥16 MB + 用户区」这条真机约束（见 tiling 头注释）沿用了 w45/w53
  的做法，n=512 时 29 MB 满足，但未上机。

---

## 6. 怎么复验

共享的 `D:\cann2026\tools\hostsim` 在 2026-10-22 19:03 被其他 agent 改坏了
（`TBuf::Get()` 写成 `store_.size()/sizeof(T)`，元素数少算 4 倍 ⇒ 任何 SetValue 都报假
`[UB-OOB]`；还多了 `[INIT]` stderr 打印）。**用下面这份已修好的私有副本**：

```powershell
cd D:\cann2026\tools\hostsim_w82

# n=512 三项指标（10 组，期望 失败组合: 0）
python judge.py D:\cann2026\cann-eigh-w27\eigh\variants\w82-gm512 --n 512 --b 1

# 回归（必须与 w80-fast 同量级/同值）
python judge.py D:\cann2026\cann-eigh-w27\eigh\variants\w82-gm512 --n 256 --b 4
python judge.py D:\cann2026\cann-eigh-w27\eigh\variants\w82-gm512 --n 200 --b 2

# 12-tc 全套 + 团队真用例
python judge.py D:\cann2026\cann-eigh-w27\eigh\variants\w82-gm512
python refcases.py D:\cann2026\cann-eigh-w27\eigh\variants\w82-gm512 --maxn 512

# 计时
python bench.py D:\cann2026\cann-eigh-w27\eigh\variants\w82-gm512 512 1 0 3
```

注意：**不要并行跑不同变体**的 `run.py/judge.py` —— `_kernel_under_test.cpp` 和 `.cache`
是共享的，签名相同但源码被换掉会拿到别人的 exe（我这次就被坑过，表现为假的 UB-OOB/乱码错误）。

---

## 7. 文件清单

| 文件 | 改动 |
|---|---|
| `linalg_eigh.cpp` | §1.1/1.2/1.3/1.5（45 增 18 删） |
| `op_host_linalg_eigh.cpp` | §1.4（3 行） |
| `linalg_eigh_tiling.h` | 未改（`EighGmSliceFloats` 公式对 n=512 够用；`static_assert` 只查 256，不影响） |
| `tiling_key_linalg_eigh.h` | 未改 |
| `NOTE.md` | 本文件 |
