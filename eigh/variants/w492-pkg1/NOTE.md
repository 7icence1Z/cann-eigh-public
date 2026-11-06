# `w492-pkg1` —— cube 管线冒烟包（MIX + 20 核 + `GetLibApiWorkSpaceSize()`）

> 本目录**只有记录**，源码不在这里。包体在 `work\w492\pkg1\`（`op_host/` + `op_kernel/` 的提交目录形态），
> 由 `py -3 work\w492\gen_p1.py` 生成；真机结果见同目录 `RESULT.md`（`work\w480\recorder.py` 自动生成）。

## 意图（作者当场写，不可事后补）

**目的：只验证「AIC 能不能在我们的 kernel 里真的跑起来」，一个字节的数值工作都不替换。**

这是整个 cube 主线的第一次上机。在此之前，cube 只在一个**独立探针工程**（`w480-cube-thr` / `w480-cube-num`，真机 12/12）里证明过可用，
从没进过我们这套 3 500 行的 kernel。中间有五道已知的坎（`work\w490\CUBE_AIV.md`）：

1. host `SetBlockDim(num_cores_aiv)`=40 在 MIX 下变成 80 个 AIV ⇒ 必须 `/2`=20，`tiling->numBlocks` 保持 40；
2. kernel 是裸 AIV 代码、`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`、零处 `ASCEND_IS_AIV/AIC` ⇒ 直接翻 MIX 会崩；
3. MIX 下 `GetBlockNum()` 可能返回 20 而不是 40（`w490` 实测），切片数不能用它；
4. 原来的 host 没有 `GetLibApiWorkSpaceSize()`；
5. HF32 必须显式关（实测 6.9e-4 > 1e-4 判据）。

**探针设计**：AIC 做 400 次 `128×128×200` GEMM，结果写进 16 MB pad，**永不读回**。
所以「AIC 跑了」只能靠**变慢**来证明（Δ ≈ 1.25 ms 计算 + 400τ），而不是靠变快 ——
变慢不可能是噪声，「快 3%」却正好落在判题平台 3~5% 的小 n 噪声里。

## 改了什么

- **底座**：kernel 取自 `variants\w486-s4`；**host 取自 `best-submit-12of12-v2`** ← **这一步是错的**（见下）。
- kernel：顶部加 `if ASCEND_IS_AIC { …probe…; return; }`，原有代码原样 fall-through（diff 最小）；
  `KERNEL_TASK_TYPE_DEFAULT` → `KERNEL_TYPE_MIX_AIC_1_2`；`blkNum` 改为 `td_.numBlocks > 0 ? td_.numBlocks : GetBlockNum()`；
  `SetHF32(false, 0)`。
- host：`SetBlockDim(num_cores_aiv / 2)`；`currentWorkspace[0]` 加 `GetLibApiWorkSpaceSize()`（只在 `needGmWs` 分支内）；
  `SetMadType(MATMUL_NORMAL)`；tiling 结构体**末尾追加** `cubeTiling`（不动任何既有字段偏移）。

## 真机结果：**Wrong Answer（未计分）**

| case | n | 结果 | 时间 µs | 基线 s5 µs |
|---|---|---|---|---|
| tc01 | 15 | Pass | **67.67** | 72.36 ← −6.5% |
| tc02 | 64 | Pass | **3 164.94** | 785.51 ← +303% ✗ |
| tc03 | 256 | Pass | 213 462.82 | 213 218.78 |
| tc04 | 16 | Pass | **59.43** | 64.28 ← −7.5% |
| tc05 | 50 | **Wrong Answer** | 58.29（ratio 3.03，物理不可能） | 498.77 ✗ |
| tc06..tc12 | — | Skipped | — | — |

## 三条教训（比结果本身有用）

1. **探针必须挂在 tc01。** 判题机在任一 case 失败后把后面全部标 `Skipped`。探针挂在 `n==200`（**tc06**）上 ⇒
   tc05 一 WA，tc06–12 全跳过 ⇒ **这一枪对 AIC 管线一个字的信息都没给**。
   要验的是与 n 无关的**管线**，挂哪个 n 都一样，那就挂第一个 case。
2. **host 底座选错，把一条决定性修复退回了。** 与 `w486-s5f` 的 host 相比，`best-submit-12of12-v2` 的 host
   全文只差一行：`needGmWs = (n > 50)` vs `(n > 64)`。在 `n > 50` 下 n=64 会白申请 32 MB workspace ⇒
   吃清零税 ⇒ **正好 4.0 倍慢**（785 → 3 165）。**任何新包必须从 `w486-s5f` 起重做，不能从旧 best-submit 取 host。**
3. **探针必须自带 workspace 申请。** n=15 的 `needGmWs` 为 false ⇒ `currentWorkspace[0] = 0` ⇒ `workspace_` 是空指针，
   而探针往 `workspace_ + 0` 写 64 KB ⇒ **必然踩内存**。这一颗雷这次没炸（探针在 n=200 才生效，那里有 workspace）。

## 顺带读到的真收益

tc01/tc04 是 UB 路径、不碰 cube、`SetMadType`/`SetHF32` 对它们无效、探针又不在这两个 n 上生效
⇒ **这一枪里唯一能作用于它们的变量是 `SetBlockDim(40 → 20)`**。两个 case 同时快 6.5% / 7.5%
⇒ 「`numSlices = 1` 时只有 block 0 干活，多开的核只在唤醒/收尾上白花时间」。
按 ratio 折算约 **+1.7 分**。已单独做纯对照 `variants\w486-s5g`（只改这一个数字、kernel 一字不动）去量。

## 未解决

- **tc05（n=50）WA 至今无归因**。已排除：host（两种谓词在 n=50 都是 false）、`blkNum`（`td_.numBlocks` 与
  `GetBlockNum()` 在 AIV_ONLY 下都是 40，改动是 no-op）。剩余嫌疑：MIX 本身、`ASCEND_IS_AIC` 分支、
  `SetBlockDim(20)`。由 `w486-s5g` 把「块数」这一个变量单独拆出来判定。
- **`GetSubBlockNum()`/`GetSubBlockIdx()` 在真机上从未被编译过** —— 全仓 7 个变体里出现的地方
  **全在 `ASCENDC_CPU_DEBUG` 分支内**，上机时根本不参与编译。**任何包都不得引用这两个 API**（CE 赌博）。
