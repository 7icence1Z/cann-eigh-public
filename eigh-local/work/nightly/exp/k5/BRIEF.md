# 并行单变量实验 · 第 5 路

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
产物写到：`/home/wzh/go/cannjudge/eigh/work/nightly/exp/k5/linalg_eigh.cpp`
**禁止**修改 `/home/wzh/go/cannjudge/eigh/submit/code/` 下的任何文件（那是线上提交区，会被主控抢占使用）。
只允许读它、以及读 `submit/check_build.sh` 了解检查方式。

## 本路要加入的改动（唯一一项）
### K5 · A/Q 的 GM 私有切片 + 宏访问器 + A 载入分支

在基线的基础上加入「大 n 时 A/Q 驻 GM」的一整套（互相依赖，作为一项）：
(a) 在 workspace 指针定义之后，加两个 GM 切片指针：
```cpp
    __gm__ float* const gmAQ = ws + wsSlots * 2;
    __gm__ float* const gmQ  = gmAQ + (r9Large ? (n * n) : 0);
```
（`r9Large` 需在本处之前定义：`const bool r9Large = (n > 128 && n <= 256);`）
(b) 紧接着定义 4 个宏（替代原来的 lambda，因为 AscendC 的 lambda 不继承 __aicore__）：
```cpp
#define R9_AGET(i)   (r9Large ? gmAQ[(i)] : A.GetValue(static_cast<int32_t>(i)))
#define R9_ASET(i, v) do { if (r9Large) { gmAQ[(i)] = (v); } else { A.SetValue(static_cast<int32_t>(i), (v)); } } while (0)
#define R9_QGET(i)   (r9Large ? gmQ[(i)] : Q.GetValue(static_cast<int32_t>(i)))
#define R9_QSET(i, v) do { if (r9Large) { gmQ[(i)] = (v); } else { Q.SetValue(static_cast<int32_t>(i), (v)); } } while (0)
```
(c) 把基线里这些调用点替换成宏版本：
- `ASet(i * n + j, AGet(j * n + i));`（出现 2 次）→ `R9_ASET(i * n + j, R9_AGET(j * n + i));`
- `QSet(i * n + j, (i == j) ? 1.0f : 0.0f);` → `R9_QSET(i * n + j, (i == j) ? 1.0f : 0.0f);`
- `tf_mk(AGet(i * n + j))` → `tf_mk(R9_AGET(i * n + j))`
（基线里这些是 lambda `AGet/ASet/QGet/QSet`；若基线里不存在 lambda 而是直接调用，请如实报告你看到的形式，不要臆造。）
(d) A 的载入分支：把基线里
```cpp
        {
            DataCopyExtParams cpIn(1, (uint32_t)(n * n * 4), 0, 0, 0);
            DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);
            DataCopyPad(A, gA, cpIn, pad);
            SetFlag<HardEvent::MTE2_S>(evt0);
            WaitFlag<HardEvent::MTE2_S>(evt0);
        }
```
改成
```cpp
        if (r9Large) {
            for (int64_t i = 0; i < n * n; ++i) gmAQ[i] = gA.GetValue(static_cast<int32_t>(i));
        } else {
            DataCopyExtParams cpIn(1, (uint32_t)(n * n * 4), 0, 0, 0);
            DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);
            DataCopyPad(A, gA, cpIn, pad);
            SetFlag<HardEvent::MTE2_S>(evt0);
            WaitFlag<HardEvent::MTE2_S>(evt0);
        }
```
**重要**：如果你在基线的 `Process()` 里找不到上面 (c) 里的 lambda（AGet/ASet 等），说明基线用的是直接调用，请以你实际读到的代码为准，并**在报告里明确列出你实际改的位置**。

## 交付
① 产物路径 ② `md5sum` ③ 你改动的行号与前后对比 ④ 一句话说明 ⑤ 你能否在本地验证它（如不能，说明缺什么）
