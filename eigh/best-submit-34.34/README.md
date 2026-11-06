# best-submit-34.34 · 算子编译

> **状态（当时）**：平台 **34.34 分 / rank 4**，**12/12 PASS**，SID **`6ae9416d1dac5d235bb962fd`**（2026-11-03）。
> ⛔ **已被 [`../best-submit-38.43/`](../best-submit-38.43/NOTE.md) 取代（2026-11-06，榜面 34.34 → 37.96 → 38.43）。本目录仅作回退点保留。**
> 它当年取代 [`../best-submit-28.40/`](../best-submit-28.40/NOTE.md)（11-02，28.40）。
> 身份核对、12 格逐点、分数口径、血缘与回退链全在 [`NOTE.md`](NOTE.md)。
> kernel md5 **`58dcfc508c1def90dc5311b3d8998aef`**（367 396 B）；仓外同源包 `work\w607\pkg_vT`。
> ⚠️ 本目录受 `.gitattributes` 的 `-text -whitespace` 保护，勿转 CRLF。

安装 CANN Toolkit 9.0 或兼容版本及 CMake，然后执行：

```bash
source /path/to/cann/set_env.sh
cmake -S . -B build -DCANNJUDGE_COMPILE_JOBS=4
cmake --build build --parallel 4 --target binary package
```

编辑 op_host 和 op_kernel 下的源码。安装包生成在 build 目录中。
工程使用生成时指定的芯片型号；本工程提供编译流程。
