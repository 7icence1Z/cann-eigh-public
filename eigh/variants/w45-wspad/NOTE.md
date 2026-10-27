# W44/W45：n>50 全 shape 真机跑通的根因与修复（2026-10-22）

> 一句话：**不是算法错，是 workspace 申请量太小**。只申请用户大小时，AIV 对 workspace 的
> 任何访问都被硬件拒绝（`[vector core exception]`）；host 把申请量放大到 `16MB + 用户区`
> （kernel 起步地址不变、**不做偏移**）后，n=64/200/256 全部正确，残差 1e-7 级。

## 1. 症状（提交面）

W38 变体上平台：tc1(n=16) Pass 2.43 ms，**tc2(n=64) Runtime Error 100%**，tc3–12 全部 Skipped（连坐）。
本地 hostsim 同一份代码 12/12 PASS ⇒ 差异只在真机执行环境。

真机复现（`/mnt/workspace/w34/test_aclnn`，n=64 b=1 seed=12345）：

```
rtStreamSynchronize:ErrCode=507035, desc=[vector core exception], InnerCode=0x715005e
plog: errorStr "When the D-cache reads and writes data to the UB, the response value
      returned by the bus is a non-zero value."  subErrType:4
      [AIC_INFO] args: A=0x12c0c0015000 w=..1a000 V=..1b000 workspace=..20000 tiling=0x12c100000038
```

`dWs=0x12c0c0020000`（harness `aclrtMalloc` 的返回值）与 kernel 收到的 arg3 **完全一致**，
所以不是传参错，也不是空指针。

## 2. 二分过程（一次编译 + 多个停点，`EIGH_STOP` 经 `tiling.reserve0` 注入）

| 停点 | 动作 | 结果 |
|---|---|---|
| -1/-2 | 进程入口 / 所有 `pipe.InitBuffer` 之后 | rc=0 |
| -3 | 只从 GM **读** A 累加 | rc=0 |
| -7 | 往输出张量 **V** 写 1 个 float | rc=0 |
| -13 | 往输入张量 **A** 写 1 个 float | rc=0 |
| **-6** | 往 **workspace** 写 1 个 float（标量） | 崩 |
| **-12** | 往 workspace 写 1 个 float（`GlobalTensor::SetValue`） | 崩 |
| **-11** | 往 workspace 写 64 个 float（**MTE3 DataCopyPad**） | 崩 |
| -8 / -4 | `tf_set` 16 槽 / n² 槽 | 崩 |

⇒ 三种写入机制全崩、而写张量正常 ⇒ 不是"标量写"的问题，是**这块内存本身不可写**。

## 3. 根因与修复

`op_host` 只申请了"用户区"（n=64 时 220160 B）。真机上这种小 workspace 分配不可被 AIV 访问。

修复（`eigh/variants/w45-wspad`）：

```cpp
// linalg_eigh_tiling.h
constexpr int64_t EIGH_WS_PAD_BYTES = 16LL * 1024 * 1024;
struct LinalgEighTilingData { ... float reserve0; uint32_t wsPadBytes; };

// op_host：申请量 = 16MB + 用户区
if (needGmWs) {
    tiling->wsPadBytes = EIGH_WS_PAD_BYTES;
    currentWorkspace[0] = EIGH_WS_PAD_BYTES + numSlices * perSlice;
}

// kernel：不做任何偏移，切片起点仍是 workspace 基址 + b*slice
__gm__ float* const wsB = reinterpret_cast<__gm__ float*>(workspace_) + b * EighGmSliceFloats(n);
```

### 走过的岔路（都要记住，别再踩）

1. 先按 AscendC 文档的 `RESERVED_WORKSPACE` 约定，把用户区挪到 `workspace + 16MB`
   ⇒ **反而更糟**：`+16MB` 处不可写（申请量已 17MB 依然崩）。`RESERVED_WORKSPACE=16MB`
   这个常量在 `dav_c220` 下是对的，但**自定义算子从 aclnn 拿到的 workspace 不需要自己跳过**。
2. 一度怀疑"GM 标量写必须 8 字节对齐"，用 `-18/-19/-20`（下标 1/2/3）验证：都崩，
   与奇偶无关，**排除**。
3. `-21/-22`（volatile uint64 / double 单笔 8 字节写）也崩 —— 编译器会拆成两笔 32 位 store，
   这类探针不能用来验证对齐假设。
4. `-23`（真实 A 载入写模式：runtime 循环 + 从 GM 读的值）在偏移 0 处**正常**，
   `-24`（同一模式、偏移 +16MB）崩 ⇒ 一句话区分了"地址错"和"分配量错"。
5. `-8`（16 次常量值的 `tf_set`）即使在偏移 0 也崩：常量折叠 + 定长循环会触发编译器另一条
   坏代码路径。真机探针**不要用常量值 + 定长循环**。

## 4. 修复后真机结果（`w45-wspad`，干净件，无任何探针/环境变量）

| tc | shape | 时间 | max\|AV−VL\| | max\|VᵀV−I\| |
|---|---|---|---|---|
| tc4/tc10 | n=15 b=1 | 3.16 ms | 8.92e-08 | 5.73e-08 |
| tc1/tc7 | n=16 b=1 | 3.66 ms | 1.25e-07 | 4.09e-08 |
| tc5/tc11 | n=50 b=3 | 62.4 ms | 1.55e-07 | 3.76e-08 |
| tc2/tc8 | n=64 b=1 | 103.8 ms | 2.30e-07 | 2.66e-08 |
| tc6/tc12 | n=200 b=2 | 2487 ms | 2.51e-07 | 1.81e-08 |
| tc3/tc9 | n=256 b=4 | 5729 ms | 2.58e-07 | 1.64e-08 |

同一份源：hostsim 12/12 PASS。提交件 md5 见 `NOTE.md`。

## 5. 耗时分解（n=200 b=2，总计 2489 ms）

| 阶段 | 累计 | 段耗时 |
|---|---|---|
| A 载入（GM 标量读 + `tf_set` 写 GM） | 2.27 ms | 2.3 ms |
| 三对角化 | 766 ms | ~764 ms |
| dstedc + 回溯 + MGS + 写回 | 2489 ms | ~1723 ms |

n=256 b=4 → 5737 ms，同构。

## 6. 性能差距与下一步

- 现状是**全标量实现**：所有算术都在 AIV 标量单元上逐个 float 做，GM 路径还有 O(n³) 次
  标量 GM 往返。榜单成功件是 ms/µs 级 ⇒ 差距 100–1000×，属架构级，不是常数优化能补。
- 但 GM 路径下 **UB 几乎全空**（`aUbFloats=n, m1Floats=8`，占用约 1.6 KB / 188416 B）。
  下一步最划算的优化：把热循环的工作集做成 **UB 分块缓存**（64×64 tile = 16 KB，
  188 KB 可放多块），块内标量算、块间 `DataCopyPad` 搬运，可望 10–50×。
- 另一处：`b = blkIdx; b += blkNum` ⇒ 只有 `batch` 个核在干活（n=64 b=1 时 1/40 核）。
  同一矩阵内部的并行（D&C 子树）是更大的改造。

## 7. 工具（都在 `D:\cann2026\upload\` 与 `D:\cann2026\tools\`）

- `w44-stop/patch_stop.py`：给任意变体注入 `EIGH_STOP` 停点探针（幂等，带锚点断言）。
- `w44-stop/patch_ws.py`：注入 workspace 加大申请量的修复。
- `w44-stop/remote_run.sh` / `w45clean/remote_run.sh`：真机编译 + 刷 so + 跑 shape 一条龙。
- `tools/cannlab-auto/dev-sh.ps1`：把 bash 脚本以 base64 分块送进 WebIDE 终端执行
  （**必须**用 `/mnt/workspace/**` 做临时目录，WebIDE 资源 API 读不到 `/tmp`）。
- `tools/hostsim`：本地对拍（**不模拟** workspace 分配量问题，见 SKILL.md 的坑）。
