# 并行单变量实验 · 第 1 路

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
产物写到：`/home/wzh/go/cannjudge/eigh/work/nightly/exp/k1/linalg_eigh.cpp`
**禁止**修改 `/home/wzh/go/cannjudge/eigh/submit/code/` 下的任何文件（那是线上提交区，会被主控抢占使用）。
只允许读它、以及读 `submit/check_build.sh` 了解检查方式。

## 本路要加入的改动（唯一一项）
### K1 · 规模守卫分档

把基线里**唯一那条** UB 守卫：
```cpp
    if ((2 * n * n * 4 + n * 4 + m1Floats * 4) > (int64_t)EIGH_UB_USABLE) {
        return;
    }
```
替换为 R9 的分档形式（行为：n<=50 判据不变；n>50 改判 workspace 预算）：
```cpp
    const bool r9Large = (n > 128 && n <= 256);
    if (n <= 50) {
        if ((2 * n * n * 4 + n * 4 + m1Floats * 4) > (int64_t)EIGH_UB_USABLE) {
            return;
        }
    } else {
        const int64_t kGmBudget = 64LL * 1024 * 1024;
        const int64_t kSlice = ((int64_t)2 * (6 * (int64_t)n * (int64_t)n + 12 * (int64_t)n + 128)
                                * 4 + 511) / 512 * 512;
        const int64_t totalBytes = (int64_t)batch * kSlice;
        if (n > 256 || totalBytes > kGmBudget) {
            return;
        }
    }
```
注意：这里**故意用局部常量**而不是头文件宏（本路只测这一段逻辑本身，不引入宏/头文件改动）。

## 交付
① 产物路径 ② `md5sum` ③ 你改动的行号与前后对比 ④ 一句话说明 ⑤ 你能否在本地验证它（如不能，说明缺什么）
