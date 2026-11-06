# best-submit-37.96 · 算子编译

> ⚠️ **已被 [`../best-submit-38.43/`](../best-submit-38.43/NOTE.md) 取代**（2026-11-06，平台 38.43 / rank 5）。本包仍是**已知 Pass 的回退目标**，可随时重交恢复。

> **状态（当时）**：平台 **37.96 分 / rank 3**，**12/12 PASS**，SID **`6aec467e1dac5d235bb15d8a`**（2026-11-05 17:03:57 +08）。
> 它当年取代 [`../best-submit-34.34/`](../best-submit-34.34/NOTE.md)（11-03，34.34）；**现已再被 [`../best-submit-38.43/`](../best-submit-38.43/NOTE.md) 取代**（11-06，38.36）。
> 身份核对、12 格逐点、**已验证的分数公式**、梦魇记录、回退链全在 [`NOTE.md`](NOTE.md)。
> kernel md5 **`bb31f85cb52ff0e481fb941eef96e241`**（307 513 B，7 152 行）；仓外同源包 `work\w770\pkgB`。
> ⚠️ 本目录受 `.gitattributes` 的 `-text -whitespace` 保护，勿转 CRLF。
>
> ⚠️⚠️ **不要改 `op_kernel/linalg_eigh.cpp` 里的「每列绝对值最大元素归一化为正」那一段**。
> 2026-11-05 有一版把它删了（`w778\pkgC`，SID `6aec43c91dac5d235baaef25`）：本地六道闸门全绿、真机数值逐位不变、
> 还快 2~7 %，**平台判 Wrong Answer，整份成绩清零**。那一段是判据的一部分。

安装 CANN Toolkit 9.0 或兼容版本及 CMake，然后执行：

```bash
source /path/to/cann/set_env.sh
cmake -S . -B build -DCANNJUDGE_COMPILE_JOBS=4
cmake --build build --parallel 4 --target binary package
```

编辑 op_host 和 op_kernel 下的源码。安装包生成在 build 目录中。
工程使用生成时指定的芯片型号；本工程提供编译流程。
