# 并行单变量实验 · 第 3 路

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
产物写到：`/home/wzh/go/cannjudge/eigh/work/nightly/exp/k3/linalg_eigh.cpp`
**禁止**修改 `/home/wzh/go/cannjudge/eigh/submit/code/` 下的任何文件（那是线上提交区，会被主控抢占使用）。
只允许读它、以及读 `submit/check_build.sh` 了解检查方式。

## 本路要加入的改动（唯一一项）
### K3 · tA/tQ 的 UB 分配大小改为条件式

基线：
```cpp
    pipe.InitBuffer(tA, n * n * sizeof(float));
    pipe.InitBuffer(tQ, n * n * sizeof(float));
```
改成 R9 的形式：
```cpp
    const bool r9Large = (n > 128 && n <= 256);
    const int64_t aqFloats = r9Large ? 1 : (n * n);
    pipe.InitBuffer(tA, aqFloats * sizeof(float));
    pipe.InitBuffer(tQ, aqFloats * sizeof(float));
```
（注意：`r9Large` 是本路新增的局部变量；不要改别处。）

## 交付
① 产物路径 ② `md5sum` ③ 你改动的行号与前后对比 ④ 一句话说明 ⑤ 你能否在本地验证它（如不能，说明缺什么）
