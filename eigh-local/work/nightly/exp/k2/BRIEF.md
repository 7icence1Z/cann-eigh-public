# 并行单变量实验 · 第 2 路

## 背景（自包含，你无需其它上下文）
CANN 算子 `eigh`（对称矩阵特征值分解），平台 12 个 testcase。
- **基线版本**（/home/wzh/go/cannjudge/eigh/work/nightly/rounds/round-9-pre/linalg_eigh_kernel.cpp）在平台正常评测（status=Wrong Answer，有 pr 分数）。
- **R9 版本**（在基线之上做了 6 项 kernel 改动）在平台**全部 12 个 case 报 Fail**
  （判题机报 profiler 文件缺失 ⇒ 算子根本没跑起来），**包括 n=16 这类小 n**
  （小 n 走 UB 路径，理论上不碰 R9 的大 n 分支）。
- 已用对照实验确认：**host 侧与 tiling.h 侧的 R9 改动安全**（kernel 用基线 + host/tiling 用 R9 → 平台正常 Wrong Answer）。
  ⇒ **元凶在 kernel 侧改动**。
- 本地 `bash /home/wzh/go/cannjudge/eigh/submit/check_build.sh` 全绿（它只做 g++ 语法检查，查不出 AscendC 域/真机兼容问题）。

## 你的任务
从**基线 kernel**（上一条路径）出发，**只加入下面指定的唯一一项改动**，其余保持基线原样。
产物写到：`/home/wzh/go/cannjudge/eigh/work/nightly/exp/k2/linalg_eigh.cpp`
**禁止**修改 `/home/wzh/go/cannjudge/eigh/submit/code/` 下的任何文件（那是线上提交区，会被主控抢占使用）。
只允许读它、以及读 `submit/check_build.sh` 了解检查方式。

## 本路要加入的改动（唯一一项）
### K2 · workspace 每核步长公式

基线里 workspace 指针用的是「槽数步长」：
```cpp
    __gm__ float* const ws = reinterpret_cast<__gm__ float*>(workspace_)
                             + static_cast<int64_t>(blkIdx) * wsSlots * 2;
```
改成 R9 的「字节对齐步长」形式（**保持数值语义等价，仅换算法**）：
```cpp
    const int64_t wsSliceFloats = (n > 50)
        ? ((((int64_t)2 * (6 * (int64_t)n * (int64_t)n + 12 * (int64_t)n + 128)) * 4 + 511) / 512 * 512
           / static_cast<int64_t>(sizeof(float)))
        : 0;
    __gm__ float* const ws = reinterpret_cast<__gm__ float*>(workspace_)
                             + static_cast<int64_t>(blkIdx) * wsSliceFloats;
```
（即：把 `wsSlots*2` 替换为 512B 对齐后的 float 数。不要引入任何宏。）

## 交付
① 产物路径 ② `md5sum` ③ 你改动的行号与前后对比 ④ 一句话说明 ⑤ 你能否在本地验证它（如不能，说明缺什么）
