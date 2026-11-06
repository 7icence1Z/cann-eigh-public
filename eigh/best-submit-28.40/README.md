# best-submit-28.40 · 算子编译

> ⛔ **已被 [`../best-submit-38.43/`](../best-submit-38.43/NOTE.md) 取代（2026-11-06；链路 28.40 → 34.34 → 37.96 → 38.43）。本目录仅作回退点保留。**
> **状态（当时）**：平台 **28.40 分 / rank 3**，12/12 PASS，SID `6ae7af8b1dac5d235be6c6d5`（2026-11-01）。
> 它当年取代 `../best-submit-12of12-v2/`（26.68）。
> 逐点用时、身份核对、血缘与回退链全在 [`NOTE.md`](NOTE.md)。
> ⚠️ 本目录受 `.gitattributes` 的 `-text -whitespace` 保护，勿转 CRLF。

安装 CANN Toolkit 9.0 或兼容版本及 CMake，然后执行：

```bash
source /path/to/cann/set_env.sh
cmake -S . -B build -DCANNJUDGE_COMPILE_JOBS=4
cmake --build build --parallel 4 --target binary package
```

编辑 op_host 和 op_kernel 下的源码。安装包生成在 build 目录中。
工程使用生成时指定的芯片型号；本工程提供编译流程。
