# [w80-par] 跨核并行实验（真机：**结论未定，默认关闭**）

## 真机实测记录（2026-10-22，CANNLab 910B3 NPU 7）

| 轮次 | 版本 | 结果 |
|---|---|---|
| 1 | 命名空间级全局变量版 | **编译失败**：`error: global variable 'g_parSub' is not allowed in aicore function` |
| 2 | 改纯参数传递（redGm/sub/nSub 走参数） | 编译通过（errors=0），n=64 / n=200 全部 `[FAIL] synchronize` |
| 3 | 探测降为 200 轮自旋 | 仍 `[FAIL] synchronize` |
| 4 | **对照组**：w77-safe-v2（平台 7/12，零屏障代码） | **也** `[FAIL] synchronize` |

对照组也挂 ⇒ 第 4 轮之后环境已不可信。`dmesg` 给出直接证据：

```
[ascend][devmm] [ERROR] Va error don't allow fault by device.
  va=0x12c043200000  start_va=0x12c043400000  end_va=0x12c0435fffff  ret=-22
```

即 aicore 访问了未映射的设备虚拟地址 ⇒ 设备页错误 ⇒ 核卡死 ⇒ host synchronize 超时。
`npu-smi info` 显示 `No running processes found`，但 HBM 仍占用 3408 MB ⇒ 设备上下文已脏。

**注意：此前「GM 写跨核不可见」的说法是错的，已删除。** 现有证据只能说明
「某些写入落到了未映射区间」，无法区分是探测地址越界、kernel 与 tiling so 版本不一致、
还是设备已脏。要区分必须重启实例后做干净重建 + 对照组复测。

## 恢复后的复测顺序（必做）

1. 重启 WebIDE 实例，`npu-smi info` 确认 HBM 占用归零、无残留进程；
2. `rm -rf build-brgvec` 全新构建（不要复用被污染的 build 树），编译 w77 → 跑 n=64/n=200，
   **必须复现 103 ms / 2476 ms 才算环境健康**；
3. 环境健康后再把 `kParEnable=true` 编译 w80-par 跑同样 shape：
   - 明显变快且结果一致 ⇒ 屏障可用，继续；
   - 仍 synchronize 超时 ⇒ 才轮到「同步原语缺失」这个结论。

## 本变体当前状态

`kParEnable = false`（编译期常量）⇒ 探测与并行路径全部不进，行为与 w77-safe-v2 逐位一致
（hostsim：λ 1.86e-06 相同）。屏障实现保留，等环境恢复后复测。

## 真机串行基线（健康时段测得，可作参照）

| shape | 耗时 | max\|AV-VL\| | max\|VtV-I\| |
|---|---|---|---|
| n=64  b=1 | 102.7 ms | 2.30e-07 | 2.66e-08 |
| n=200 b=2 | 2476 ms | 2.51e-07 | 1.81e-08 |
| n=256 b=4 | 5712 ms | 2.58e-07 | 1.64e-08 |

这台机器的绝对耗时约为判题环境的 2.3×（判题 n=200 b=2 = 1043 ms）。
注：n=256 的 5712 ms 是 w77 时代（护栏 200、真算走满）；w80-fast 已把它降到本地 112 ms。