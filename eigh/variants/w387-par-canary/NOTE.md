# w387-par-canary — 跨核 GM 屏障的硬件金丝雀（只问一件事，不改数值）

在 w372 上**只加**一个"40 个核都跑、计数完全一致、有界、可放弃"的 GM epoch 屏障：
数值路径一字不动 ⇒ 本地必须与 w372 逐位一致；真机若不收敛，就在 W 上留下 3.4e38 的
**可识别干净失败**，而不是 W80 那种 host `[FAIL] synchronize` + 脏上下文连坐。

## 每个核做什么

* 计算坐标保持 w372：`parOk=false` ⇒ `nSub=1, sub=0, batchStart=blkIdx, batchStride=40`
  ⇒ `blkIdx<batch` 的核各算一个矩阵，其余 `40-batch` 个核**不写任何数据**。
* 屏障坐标另立一套：`barSub=blkIdx, barNum=blkNum=40` ⇒ **40 个核全部参与**。
* 属主核在 A 装载之后、`M1DSolve2Gm` 之前：先 `EighParDrift(blkIdx*1024)` 造阶梯到达，
  再 `EighParBurst(barTotal)`；非属主核在批循环之后跑**同一个 burst**（同一点、同计数）。
* 为什么不开 `parOk=true`：会把 n≥128 的三对角化从 `M1DTridiagBulkF32` 切到
  `M1DTriadiagPar`（REPORT2 §4 已证回归），并让 `sub!=0` 的核跑 A 装载
  `for (i=sub;i<n;i+=nSub)` 往别人的矩阵切片里写行 ⇒ 违反"逐位一致 + 非零核不写数据"。

## 屏障计数（每核、每矩阵，只由 n 决定，与 sub 无关）

| n | 计数 | 公式 |
|---|---:|---|
| 64 | 314 | 5*(64-2)+4 |
| 200 | 994 | 5*(200-2)+4 |
| 256 | 1274 | 5*(256-2)+4 |

`5*(n-2)+4` = 真并行版三对角化每 Householder 步 5 个 + 入口/三对角化后/回溯后/收尾 4 个
（REPORT2 §4 / w80-par:2514-2559）。所有核走完全相同的调用序列，无数据相关分支绕过屏障。

## 有界与放弃（关键：不挂死）

* `EIGH_PAR_EPOCH_CAP = 200000`（runaway 守卫，正常 ≤ 1274）。
* 每次屏障自旋上限 `EIGH_PAR_SPIN_MAX = 30000`：按真机实测 36.3 ns/GM 标量访问
  （REPORT2 §4）≈ 45 ms。真机上合法等待只有 launch 偏斜（µs）+ drift（~40 µs）。
* 每次自旋入口先读放弃槽 `bar[64]`；自己超时就写 `caseToken` 进去 ⇒ 其余核立刻一起退。
* `caseToken = 1+(n*16+batch*4+uplo)`，12 个测试点两两不同 ⇒ 上一条用例的放弃不会污染
  下一条（workspace 可能被复用）。
* 放弃后属主核在自己 `if (sub==0)` 的 W 写出前把 `W[0..n-1]` 全写 `3.402823466e38`
  ⇒ 误差比 ≥ n/(n+n²) ≥ 1/257 > 1e-4 ⇒ 判 FAIL，但**不挂死、不脏上下文**。

## 屏障区在哪、多大（W80 的 page fault 就是这块没落进映射窗口）

* 切片 0 的尾部：`bar[0..39]` epoch、`bar[64]` 放弃/令牌、`bar[65..104]` cookie，
  共 `EIGH_PAR_BAR_FLOATS=192` float = **768 B**。
* 由 `EighGmSliceFloats` 统一算进 perSlice ⇒ host 申请量（`2*16MB + numSlices*perSlice`）
  与 kernel 寻址用**同一个宏**，不可能错位。切片 0 一定存在（`numSlices=min(batch,40)≥1`）。
* 实测（`work/w387/wslayout.py`）：n=256 b=4 时 bar 起于 user+3,434,752、止于
  user+3,435,520 = 切片 0 末尾；数据区止于 user+3,434,496（留 256 B 间隔）；
  总申请 47.3 MB，bar 之后仍有 27 MB 余量。n=64/128/200 同构。

## 本地证据（只证明"没改逻辑"，**不证明**"屏障在真机成立"）

* `blocks=1`：10/10 配置与 w372 逐位一致（W/V uint32 视图 0 处差异），canary=ON 的
  n=64/128/200/256 全在其中。
* `presubmit.py w387-par-canary --expect=12 --expect-plat=8`：devcheck PASS、
  suite 题面 12/12 + 平台代理 8/12、guard PASS ⇒ 全部 PASS。
  （注意：必须 `EIGH_HOSTSIM=D:\cann2026\tools\hostsim`；share 包里那份冻结的 hostsim
  在本机连 w372 都跑不起来，`fopen: Permission denied`，与本变体无关。）
* `blocks=8`（canary ON，无 CPU 过订）：10/10 逐位一致。
* `blocks=40`：40 个核的 epoch 槽**全部等于** 314 / 994 / 1274，放弃槽 0；同一构建与
  w372 逐位一致（10/10，`work/w387/verify40.log`）。
  但 hostsim 用 40 个 std::thread 模拟 40 个 AIV，16 逻辑核过订后第一个 rendezvous
  会偶尔超时（本机需重试 1–8 次），这是**仿真器属性**：真机 40 个 AIV 是同一次 launch，
  偏斜 µs 级。重试用的探针只把 `EIGH_PAR_SPIN_MAX` 30000→4e7（外加把 bar[] dump 进 W），
  其余逐字节相同（`work/w387/mkprobes.py`、`_probe387`、`_probe387_dump`）。
  本地 blocks=40 的墙钟（14–70 s）不可用于外推，全是 OS 换出。

## 真机预期与判定

* 屏障成立 ⇒ 12/12 照旧 PASS；t_case 增加 ~2 ms 量级（1274 次 × ~41 次 GM 标量访问）。
* 出现 `3.402823466e38` 或 `[FAIL] synchronize` ⇒ 跨核 GM 屏障这条路关闭，
  n=200/256 的并行目标封顶在 ~170–190 ms（REPORT2 §4 的串行地板）。
* 回退：w372 与 w386-qv-2col 仍是安全提交。
