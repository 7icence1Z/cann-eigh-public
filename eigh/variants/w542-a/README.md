# 算子编译

安装 CANN Toolkit 9.0 或兼容版本及 CMake，然后执行：

```bash
source /path/to/cann/set_env.sh
cmake -S . -B build -DCANNJUDGE_COMPILE_JOBS=4
cmake --build build --parallel 4 --target binary package
```

编辑 op_host 和 op_kernel 下的源码。安装包生成在 build 目录中。
工程使用生成时指定的芯片型号；本工程提供编译流程。

## [W525] 本变体：n=200 多核并行

默认形态（不改任何参数）就是出货形态：n = 65..200 时 host 下发
`SetBlockDim(GetCoreNumAiv())` = 40 满核 + `SetScheduleMode(1)`，kernel 在
`M1DN2Solve()` 内按分量段做 QL、按列段做回代，中间只有 **1 次** `AscendC::SyncAll()`。
输出与串行底座**逐位相同**（本地 hostsim 对拍 0/80000 字节差异）。

替代形态（20 块、无屏障）——仅用于对照测量，不要当出货配置：

```bash
cmake -S . -B build -DCANNJUDGE_COMPILE_JOBS=4 -DEIGH_N200_BLOCKDIM20=ON
cmake --build build --parallel 4 --target binary package
```

注意 `-DEIGH_N200_BLOCKDIM20=ON` 时 blockDim 20 != `GetCoreNumAiv()`，违反前置 P1，
所以同宏会强制关掉核间屏障（`parOk = false`）。详见 `NOTE.md`。
