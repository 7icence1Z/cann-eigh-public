# w471-smallub — v2 12/12 PASS，合计 639 071 µs（榜上第三）

> **当前唯一提交包**（2026-10-29）。判题机 `eigh__v2`，problem `6ae1a7d01dac5d235b315a19`。
> 源码：[`variants/w471-smallub/`](../variants/w471-smallub/NOTE.md)；
> 现状：[W480](../../docs/W480-状态总览与变体台账-20261029.md)；
> 争第一路线：[W470](../../docs/W470-提速十倍方案调研.md)。
> ⚠️ 本目录受 `.gitattributes` 的 `-text -whitespace` 保护（保持 LF 原始字节），改文件时勿转 CRLF。

**提交 ID 1005601**（sid `6ae3093b1dac5d235b56407a`），12/12 `Pass`，`precision_ratio = 1`，
合计 **639 071 µs**。`op_kernel/linalg_eigh.cpp` md5 `7e789b893f48cf995e173fa2c1a4991c`（302 244 B）。

## 逐点（真机 µs）

| tc | 形状 | 用时 | 占比 |
|---|---|---:|---:|
| tc01 | n=15 | 132.39 | |
| tc02 | n=64 | 3 202.37 | |
| tc03 | n=256 | 212 206.79 | 33.2 % |
| tc04 | n=16 | 116.37 | |
| tc05 | n=50 | 1 063.12 | |
| tc06 | n=200 | 101 177.95 | 15.8 % |
| tc07 | n=15 | 141.44 | |
| tc08 | n=64 | 3 474.42 | |
| tc09 | n=256 | 214 534.60 | 33.6 % |
| tc10 | n=16 | 123.67 | |
| tc11 | n=50 | 1 065.80 | |
| tc12 | n=200 | 101 832.36 | 15.9 % |

**n=256（67 %）+ n=200（32 %）= 98.5 %**，其余十例合计 9.4 ms。

## 累计改动（相对上一版 w428 的 2 068 859 µs，共 3.24×）

| 波次 | 改动 | 幅度 |
|---|---|---|
| W437 | 世俗极点降补偿：补偿 296→28 条向量指令，`kSecF32Tol=4.5e-9`、迭代 300→64；连带发现残差判据在 f32 精度下限永不触发（牛顿步 41 328→7 699） | −38 % |
| W440 | n≤50 向量化（`M1DTriagUbF32` + UB 回代 + GEMM tile） | −7 % |
| W444 | wnorm 向量化（dlaed3 段 −49.4 %） | −11 % |
| W446 | 世俗快路门槛 128→64（n=64 段 −50.2 %） | −4.7 % |
| W445 | 叶子 QR 向量化（Z 转置 + pad32，一次 Givens 旋转 5 条向量指令，段 −83 %） | −12.9 % |
| W471 | **n≤64 全 UB 单 tile 直算**（f32 Householder + 隐式 QR；n=64 38.85→3.2 ms） | −19.3 % |

## 精度

λ 谱归一化中位 **7.6e-7**、`orth` ≤ **9.8e-6**、`recon` ≤ **1.8e-6**、`pr_sign` = 1.0；
`max|ΔV|` 中位 7.4e-6 / 最差 7.3e-5（f32 结构下限 ≈ 残差/间隙，题面容差 5e-3 仍有 68 倍余量）。
聚集谱压测（间距 1e-4~1e-6）与全退化族（ones n=64）均通过。

## 编译

CANN Toolkit **9.0.0** + CMake：

```bash
source /path/to/cann/set_env.sh
cmake -S . -B build -DCANNJUDGE_COMPILE_JOBS=4
cmake --build build --parallel 4 --target binary package
```

## 回滚 / 复现

- 关键开关：`kSmallUb`（n≤64 全 UB 直算，默认 **true**）；置 `false` 即回到 `w445-steqrvec`（791 679 µs）
- 打包：`D:\cann2026\work\w443\pack.py w471-smallub <子目录>`；生成器：`D:\cann2026\work\w471\make_w471.py`
- 对拍：`D:\cann2026\work\w446\verify.py`；簇谱压测见 `work\w471\REPORT.md`

## 口径提醒

- 平台时间单位是**微秒**。
- **batch 已按核并行**（每核一个矩阵），所以逐点是单矩阵耗时。
- 平台按 **latest** 计榜：未验证的改动一旦提交就覆盖本成绩。
