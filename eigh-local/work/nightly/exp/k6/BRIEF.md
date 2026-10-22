# 并行单变量实验 · 第 6 路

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
产物写到：`/home/wzh/go/cannjudge/eigh/work/nightly/exp/k6/linalg_eigh.cpp`
**禁止**修改 `/home/wzh/go/cannjudge/eigh/submit/code/` 下的任何文件（那是线上提交区，会被主控抢占使用）。
只允许读它、以及读 `submit/check_build.sh` 了解检查方式。

## 本路要加入的改动（唯一一项）
### K6 · 大 n 时 Q 写回输出（逐元素，替代 DataCopyPad）

基线里写回 V 的分支：
```cpp
        {
            SetFlag<HardEvent::S_MTE3>(evt1);
            WaitFlag<HardEvent::S_MTE3>(evt1);
            DataCopyExtParams cpV(1, (uint32_t)(n * n * 4), 0, 0, 0);
            DataCopyPad(gV, Q, cpV);
        }
```
改成（大 n 走逐元素 GM 写回）：
```cpp
        {
            SetFlag<HardEvent::S_MTE3>(evt1);
            WaitFlag<HardEvent::S_MTE3>(evt1);
            if (r9Large) {
                for (int64_t i = 0; i < n * n; ++i) gV.SetValue(static_cast<int32_t>(i), gmQ[i]);
            } else {
                DataCopyExtParams cpV(1, (uint32_t)(n * n * 4), 0, 0, 0);
                DataCopyPad(gV, Q, cpV);
            }
        }
```
（需先定义 `const bool r9Large = (n > 128 && n <= 256);` 和 `gmQ`，若本路缺失请自行按 K5 的 (a) 加最小定义并在报告说明。）

## 交付
① 产物路径 ② `md5sum` ③ 你改动的行号与前后对比 ④ 一句话说明 ⑤ 你能否在本地验证它（如不能，说明缺什么）
