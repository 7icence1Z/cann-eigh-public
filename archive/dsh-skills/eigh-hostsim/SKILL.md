---
name: eigh-hostsim
description: 在 PC 上用 g++ 直接编译运行 AscendC eigh kernel 源码并与 scipy 对拍，本地复现正确性、扫描失效 n、定位缺陷，替代上云提交做排查；用于 cann-eigh 的 linalg_eigh.cpp 变体验证。
---

# eigh kernel 主机侧仿真对拍

把变体的 `linalg_eigh.cpp` **原样**用 g++ 编译到 PC 上执行，与 `scipy.linalg.eigh` 对拍。
正确性验证、变体对比、失效尺寸扫描全部本地秒级完成，**不消耗 CANNJudge 提交配额**。

原理：kernel 里真正的物理内存访问只有 `tf_get/tf_set` 两个函数，其余是普通 C++ 标量运算；
`tools/hostsim/kernel_operator.h` 提供 AscendC 替身（`LocalTensor`/`GlobalTensor`/`DataCopyPad`/
`TBuf`/`SetFlag`/`Axpy`），`DataCopyPad` 按 memcpy 实现，同步原语为空操作。

## 前置

- `C:\mingw64\bin\g++.exe`（已装）、`numpy`、`scipy`
- 变体目录需含 `linalg_eigh.cpp` + `linalg_eigh_tiling.h` + `tiling_key_linalg_eigh.h`
  （提交骨架的在 `op_kernel/` 子目录下）

## 三条命令

```powershell
cd D:\cann2026\tools\hostsim

# 1) 12 个 case 本地记分表
python run.py --variant <变体目录> --suite

# 2) 拆解某个 n 到底错在哪（特征值/正交性/列错位/垃圾）
python diag.py <n> <uplo> <mode> <seed>

# 3) 扫一段 n 找失效边界
python sweep.py --variant <变体目录> --from 51 --to 80 --seeds 1,7,12345
```

`run.py` 单点：`--n 64 --batch 1 --uplo 0 --mode 0`；多变体并排：重复 `--variant`。
`mode`：0 一般随机对称，1 强聚集谱（压 deflation），2 病态。

## 输出怎么读

| 指标 | 含义 |
|---|---|
| `pr_sign` | 逐列符号归一后的 isclose 比例（=1.0 才算 PASS） |
| `pr_raw` | 不减符号的比例；远低于 `pr_sign` 说明符号约定不同，不是缺陷 |
| `lam_err` | 特征值最大相对误差；大了说明三对角化/dstedc 数值链有问题 |

`diag.py` 的判据：
- `[1]` 大 → 特征值链坏
- `[2]` 正交性 `‖VᵀV−I‖` 大但列范数正常 → **回溯或 dstedc 的特征向量坏**（正交变换应保正交性，故可由 Q 非正交反推 Z 非正交）
- `[3]` 残差大 + `[4]` 能找到列置换 → 排序/对应问题
- `[4]` 连置换都配不上 → 向量本身是垃圾

## 用外部矩阵复现平台的某个数据家族（mode 9）

平台 case 的数据家族未知时，把猜的家族造出来喂给 kernel：

```python
import os, numpy as np
A = ((A + A.T) / 2).astype(np.float32)          # n*batch*n 个 float32，行主序
A.tofile(r"C:\temp\mat.f32")
os.environ["EIGH_MATRIX_FILE"] = r"C:\temp\mat.f32"
ok, msg = R.build_and_run(variant, n, 1, 0, 9, 12345, out)   # mode=9 ⇒ 读文件
```

**判分口径（务必按它自查）**：逐元素 `isclose` 匹配率，Pass 门槛 `error_ratio ≤ 1e-4`
（≥99.99% 元素一致），**列符号算分** ⇒ 本地必须同时看 `pr_sign` 与 **`pr_raw`（不对齐符号）**，
只看 `pr_sign` 会漏掉整列符号反的缺陷。

已用本方法定位的家族（n=64，见 `docs/W51-…-20261022.md §4quater`）：
`8重簇 / 全1矩阵 / 块对角` ⇒ 我们输出 **NaN**；`循环矩阵 / tridiag Toeplitz` ⇒ λ 对但符号错。

## 多核模拟（2026-10-22 新增，跨核并行变体必测）

`blocks>1` 时用 N 个 `std::thread` 模拟 N 个 AIV 核：`GetBlockIdx/GetBlockNum` 是
`thread_local`，`SyncAll` 走真屏障（`McBarrier`，sense-reversing），UB 是 `Process` 内的
局部 `TBuf` ⇒ 天然按线程隔离，GM（A/W/V/workspace）共享 ⇒ **并行映射/屏障/竞态都能测出来**。

```powershell
cd D:\cann2026\tools\hostsim
python suite_dual.py     # 1 核 与 40 核 各跑一遍 12-tc（真机 blockDim=40）
python mc_stress.py      # 40 核随机压力：mode 0/1/2 × seeds × uplo，找竞态
python stress_cmp.py     # 两个变体宽谱对照（判"改了数值有没有变坏"）

# 单点用法（blocks 是第 8 个参数）
python -c "import run as R, pathlib as P; R.build_and_run(P.Path(r'<变体>'),200,2,1,0,12345,P.Path('o.bin'),blocks=40)"
```

`EIGH_MC_VERBOSE=1` 会让每个线程打印自己的 `syncs`（屏障次数）和 `ub`：
**所有核的 `syncs` 必须相同**，否则真机上就是死锁。

要点：
- 回退路径（`nSub==1`，例如 `blkNum < batch`）必须**一次屏障都不调用**，
  否则各核迭代次数不同就会死锁；本次就把所有屏障写成 `if (nSub > 1) EighParSync();`。
- `AscendC::SyncAll()` 在 PC 上是替身，**真机能否编过/行为如何，仍需一次真机冒烟**。

## 重要局限

- **本地 pr 绝对值 ≠ 平台 pr**：数据是自己造的随机矩阵，同一缺陷在不同数据上严重程度不同
  （实测平台 n=64 约 6.6% 错，本地同类矩阵可到 95%）。**只用"结构对/错"下结论**，
  不要拿本地 pr 数字去逼近平台分数。
- UB 上限仍强制 196608 B，越界会立即 abort —— 这是特性，用于复现真机越界。
- `DataCopyPad` 只支持 `blockCount == 1`（当前 kernel 全部如此）。
- 屏障代价不模拟：PC 上线程同步 ~µs 级，真机 AIV 屏障可能更贵，
  **屏障次数多时（如并行三对角化 2n 次）真机耗时仍可能高于本地比例外推**。
- 不模拟按时序的流水线冲突；`SetFlag/WaitFlag` 仍是空转。

## 已知缺陷（2026-10-21 由本工具定位）

GM 路径（`n > 50`）在 **`n % 8 == 0`** 时特征向量全错，其余 n 全部精确；
UB 路径（`n ≤ 50`）在任何 n 都正确。该缺陷存在于平台 6/12 基线中，非新引入。
平台失败形状 64 / 200 / 256 恰好都是 8 的倍数，通过的 15 / 50 不是（16 是 8 的倍数但走 UB 路径）。

## 本地测不出、必须上真机的一类坑（2026-10-22）

`workspace` 的**申请量**决定它能不能被 AIV 标量访问：

- 只按"用户大小"申请（n=64 时 220160 B）→ kernel 里任何对 workspace 的写
  （标量 `p[0]=1.0f`、`GlobalTensor::SetValue`、`DataCopyPad` 三种都一样）都报
  `rtStreamSynchronize ErrCode=507035 [vector core exception]`，plog 里是
  “D-cache reads and writes data to the UB / subErrType:4”。
- 同一份代码，host 把申请量放大到 `16MB + 用户区`（kernel 起步地址不变，**不做偏移**）
  → 全部 shape 正常，n=64/200/256 残差 1e-7 级。
- 反例：按 AscendC `RESERVED_WORKSPACE` 约定把用户区挪到 `workspace + 16MB` → 该地址反而不可写。

本仿真器只按 `userSize` 开 `std::vector`，**完全不模拟这个分配量问题**，所以这类 bug 本地永远绿。
判断依据：本地 12/12 PASS 但真机 `vector core exception` → 优先查 workspace/tiling/传参，
而不是算法。变体如果定义了 `EIGH_WS_SYS_BYTES` 宏，`host_main.cpp` 会额外开 16MB 前缀做保真。

## 换变体测试

`run.py` 会自动生成 `_kernel_under_test.cpp`（内容是 `#include "<变体>/linalg_eigh.cpp"`），
无需手工改动；源文件比 exe 新时自动重编。加新的 AscendC 原语时改 `kernel_operator.h`。

## 变体记录纪律（2026-10-30 起强制，缺一不可）

> **位置是硬要求：`NOTE.md` / `RESULT.md` 一律写在 `D:\cann2026\cann-eigh-w27\eigh\variants\<name>\` 下。**
> `work\` 不在仓库里，写在那里等于没写。**提交目录形态的包**（`work\wNNN\pkgN\`）没有变体目录的，
> 也要在 `variants\<wNNN>-<pkgN>\` 建一个只有记录、没有源码的目录。

每个 `variants\<name>\` 目录必须有**两份**记录文件：

| 文件 | 谁写 | 内容 |
|---|---|---|
| `NOTE.md` | **生成变体的那一刻由作者当场写** | 底座是哪一版、改了哪些函数/行、为什么改、预期效果、已知风险 |
| `RESULT.md` | `work\w480\recorder.py` 自动从判题 API 生成 | 该变体**每一次**提交：sid、时间、status、四个文件 md5、分数、12 行逐 case（n / time / tbest / ratio）|

**硬规则**

1. **结果一律如实记，不管是否 12/12**：`Compile Error` / `Runtime Error` / `Wrong Answer` / `Time Limit Exceeded`
   全部要写满 12 行。失败的结果比成功的结果更有信息量。
2. **`NOTE.md` 的「意图」只能作者当场写，事后补不出来**。补出来的骨架只含可证事实
   （md5 / 与底座的 diff / 提交记录），正文会标 `TODO`，等于没写。
3. `NOTE.md` 里被 `<!-- VREC:AUTO -->` 包住的段落由 `work\w480\note.py` 维护，**手写正文永远在段外**，不要覆盖。
4. 从底座复制 `NOTE.md` 而不改内容 = 记录错误。历史上 110 份这样复制出来的文件已被打上
   「⚠ 说明段与 `X` 完全相同」警告；再复制会继续累积垃圾。

**工具**

```
py -3 work\w480\recorder.py --write        # 重建所有 RESULT.md + 主台账 work\w480\SUBMISSIONS.md
py -3 work\w480\note.py <variant> --base <parent> --title "一句话"   # 建/更新 NOTE.md（只改 AUTO 段）
py -3 work\w480\note.py --sweep            # 给缺 NOTE.md 的变体建可证事实骨架
py -3 work\w480\note.py --audit            # 只报告覆盖率
py -3 work\w480\note.py --flag-dups        # 标记「说明段与别的变体完全相同」的疑似复制文件
```

`recorder.py` 按**内核 md5 反查磁盘**来确定提交属于哪个变体（判题记录里存着完整源码），
不依赖人工记忆——这一点很重要，手记会记错。提交过但变体已从磁盘删除的，台账里显示 `?`。
