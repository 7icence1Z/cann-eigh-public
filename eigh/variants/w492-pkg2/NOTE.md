# w492-pkg2 — Phase-1 cube 管线合并验证包（NOTE）

> 本文件在仓库内（`cann-eigh-w27\eigh\variants\w492-pkg2\`）。源码在 `work\w492\pkg2\`，
> 生成器 `work\w492\gen_p2.py`（带硬锚点断言，锚点不唯一即退出）。

## 意图

一枪同时回答五件事，**不以「单独隔离某个变量」为目的**（用户要求减少提交次数，合并改动一起测）：

| # | 合并的改动 | 能读出什么 |
|---|---|---|
| 1 | 底座换成 `w486-s5f`（kernel `2c814ddec12691d070da630aa84f8afc` + **它自己的 host**） | 修掉 pkg1 的 tc02 4 倍回归 |
| 2 | `KERNEL_TASK_TYPE_DEFAULT` → `KERNEL_TYPE_MIX_AIC_1_2` | MIX 能否编过、是否伤 n≤64 |
| 3 | host `SetBlockDim(num_cores_aiv / 2)` (=20) | 少开核收益（tc01/tc04 应再快 5~7%）+ 是否撞平台约束 |
| 4 | 探针谓词 `n == 15 && blkIdx == 0`，探针自带 workspace 申请 | AIC 管线 GO/NO-GO |
| 5 | `blkNum` 退回 `GetBlockNum()`；tiling 只末尾追加；不新增 `GetSubBlock*` | 与 s5f 逐字节对齐的部分保持 |

## 为什么 `n == 15`（tc01）而不是 n=200

**判题机在一个 case 失败后会把后面所有 case 标成 `Skipped`。** pkg1 把探针挂在 n=200（tc06），
结果 tc05（n=50）先 WA ⇒ tc06~tc12 全部 Skipped ⇒ **对 AIC 管线一个字的信息都没拿到**。
探针验证的是与 n 无关的**管线**，挂哪个 n 等价 ⇒ 必须挂第一个 case。

## pkg1（`6ae411791dac5d235b2933ab`）WA 复盘：五条里四条归因于我自己

| 症状 | 归因 | 状态 |
|---|---|---|
| tc02 n=64 3 164.94（基线 785.51，**4.0×**）| **底座选错**：`best-submit-12of12-v2` 的 host 是 `needGmWs = (n > 50 && …)`，而现行基线 s5f 是`(n > 64 && …)`（注释：n≤64 是纯 UB 路线，从不碰 workspace）。两 host 全文只差 2 行。n=64 因此白申请 32 MB + 每 slice ⇒ 吃清零税 | ✅ 已定位并修复 |
| tc06~12 Skipped | 探针挂错 case（见上） | ✅ 已改 tc01 |
| 探针 sink 写空指针 | n≤50 时 `currentWorkspace[0]=0` ⇒ `workspace_` 是空指针，往 `workspace_+0` 写 64 KB 必踩内存 | ✅ 探针自带 workspace，且 A/B/C 全在自己的 pad 内 |
| 「门控 n==200 ⇒ n≤64 冻结」这个前提 | **假前提**：`KERNEL_TASK_TYPE_DEFAULT` 是编译期、`SetBlockDim` 是发射期，二者都不可能按 n 分支 ⇒ MIX 对 n≤64 一样生效。这是我自己 hazard 分析里的错：我明明把 `GetBlockNum()==20` 列为隐患，却仍然全局翻了 MIX | ✅ 已记入教训 |
| **tc05 n=50 WA 58.29 µs（基线 498.77）** | **未归因**。n=50 在两种谓词下 `needGmWs` 都是 false，症状 1 不适用；`blkNum` 只进 `batchStride` 和 `b % blkNum`，且 20/40 都 > batch=3，改值对这批 case 是 no-op。58.29 = 基线的 1/8.5，读作「几乎没干活」= 退化分支，不是算错。嫌疑：`:7509` 的 UB 预算守卫被触发 | ⏳ 未解决，本包**不去猜**，靠读数区分 |

## 改动逐行（生成器里每条都有「锚点必须恰好出现 1 次」的断言）

1. kernel 首行前注入 `#define EIGH_CUBE_SMOKE 1`（**op_host 与 op_kernel 是两个独立 TU**，host 里的
   `#define` 传不到 kernel —— 这是 pkg1 生成器第一版就踩过的坑）；
2. `lib/matmul_intf.h` / `kernel_tiling/kernel_tiling.h` 用 `__has_include` 双路径兜底；
3. 文件作用域（`using namespace AscendC;` 之后，**不能写在函数体内**）加 `kSmokeCalls=400`、
   `128×128×200`、`EighSmokeMm`、`EighSmokeOn(n,blk) = (n==15 && blk==0)`；
4. `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)`；
5. `blkIdx/blkNum` 之后插 AIC 分支：`mm.SetHF32(false,0)`、`SetSingleShape(128,128,200)`、
   `SetOrgShape(128,128,200,128)`、A/B/C 全部落在 `workspace_ + [0, 270 336 B)`、
   `IterateAll` × 400、`PipeBarrier<PIPE_ALL>()`、`CrossCoreSetFlag<0x2,PIPE_FIX>(0x6)`、
   `return;`（AIC 不做别的）；
6. AIV 侧 `if (EighSmokeOn(n, blkIdx)) CrossCoreWaitFlag(0x6);` —— **无 `GetSubBlock*`**；
7. tiling 头：`cubeTiling` 追加在**最后一个已有字段之后**（`wsPadBytes`），已有字段偏移一个不动；
8. host：`needGmWs` **一字未动**（保持 `n > 64`），另加 `kProbeWs = (n == 15)`；workspace 只在
   GM 分支和**探针 case** 上申请；`SetBlockDim(num_cores_aiv / 2)`；`MatmulApiTiling` 只在
   `kProbeWs` 时计算，`GetTiling` 返回 -1 就 memset 0（探针跳过但仍发 flag ⇒ 不死锁）。

## 死锁不变式

两侧求值**同一个谓词**，AIC 的 `CrossCoreSetFlag` 放在 `if (tiling 可用)` **之外**无条件发出
⇒「AIV 等待 ⇒ AIC 已置位」恒成立。守卫不需要：`EIGH_CUBE_SMOKE` 在**编译期**就定死 MIX，
不存在「有 AIV 无 AIC」的状态。

## 为什么不用 `GetSubBlockIdx()` / `GetSubBlockNum()`

全仓所有变体里这两个符号只出现在 `#if defined(ASCENDC_CPU_DEBUG)` 分支内 ⇒ **真机不参与编译**；
`GetSubBlockIdx()` 更是只在两个 hostsim shim 里存在。引用它们等于 CE 赌博。
本包唯一一处 `GetSubBlockNum()` 在 `:7604`，**从 s5f 原样继承**（s5f 是 12/12 已上机基线），新增引用为 0。

## 本地证据（pkg2 真实编译产物，非推演）

* **8/8 PASS**，指标与 s5f 基线逐位相同；
* **6/6 逐字节相同**（缺文件即硬失败，不是「两个不存在的文件比出相等」）：

```
n=15  b=1   1868 B   IDENTICAL  ff357243e62c74aeee906980c1315002
n=16  b=1   2120 B   IDENTICAL  0da7a22b7a0c088bafa764560f7df2cd
n=50  b=3  60608 B   IDENTICAL  cdc84c30da53de731a87ed1991b93d3b
n=64  b=1  33032 B   IDENTICAL  c8183b83255fe66d757b0ff38bae3b7f
n=200 b=2 641608 B   IDENTICAL  eb8cc850f584f0bd0bf239717396b765
n=256 b=4 2101256 B  IDENTICAL  d118afe48dca3a064b59e9842468b9f4
```

## 逐格 host 对照（12 个评分用例全 batch=1，`numSlices = min(batch,40) = 1`）

| n | batch | numSlices | SetBlockDim s5f→pkg2 | `ws[0]` s5f | `ws[0]` pkg2 |
|---|---|---|---|---|---|
| 15 | 1 | 1 | 40→**20** | 0 | 2×16 MB + lib（探针，故意）|
| 16 | 1 | 1 | 40→**20** | 0 | **0** ✅ |
| 50 | 1 | 1 | 40→**20** | 0 | **0** ✅ |
| 64 | 1 | 1 | 40→**20** | 0 | **0** ✅ |
| 200 | 1 | 1 | 40→**20** | 2×16 MB + 2 101 760 B | + lib |
| 256 | 1 | 1 | 40→**20** | 2×16 MB + 3 433 984 B | + lib |

**n=16/50/64 的 workspace 仍为 0 ⇒ tc02 的四倍清零税在结构上不可能复发。**

## 预期读数（判据）

| 读数 | 结论 |
|---|---|
| tc01 变慢 **≥1 ms** 且 12/12 | **AIC 管线通、MIX 无回归** ⇒ 直接上 pkg3（真 n=200 路径）|
| tc01 纹丝不动 | AIC 没跑（`GetTiling` 返回 -1 或分支没进）⇒ 查 host 侧，不烧下一枪 |
| **tc05 仍 WA** | **MIX 本身伤 n=50**，与块数无关 ⇒ 走「只对 n≥200 启用 cube」的解耦 |
| tc05 Pass 但 tc02 仍慢 | `SetBlockDim(20)` 有额外开销 ⇒ 保留 `/2` 并记录 |
| CE | `__has_include` 包住的 `MatmulApiTiling` 或 MIX 宏 ⇒ 换写法再来一枪 |

**关键预期（避免误读）**：tc01 的 Δ **不等于** 400×τ。n=15 从 0 workspace 变成 32 MB + lib，
在 24.7 GB/s 口径下清零税就 **~1.3 ms**，而 tc01 基线只有 67.67 µs ⇒ Δ ≈ 税 + 400τ 两个未知数。
**本包只能做 GO/NO-GO，不能解 τ**；τ 从 pkg3 读（那里本来就是必须知道的数）。

## 风险

1. `kernel_tiling/kernel_tiling.h` 与 `tiling/tiling_api.h` 用 `__has_include` 包裹，**host TU 本地无法编译**
   （hostsim 没有 `MatmulApiTiling`）⇒ 路径不同就是 CE。这是本包唯一不能本地验证的环节；
2. `GetTiling` 返回 -1 时 cube 静默跳过，但 flag 照发 ⇒ 不会死锁，只会读到 Δ=0；
3. 探针 A/B 是未初始化的 pad 内容（可能含 NaN），结果写进 sink 且**永不读回**，数值无风险。
