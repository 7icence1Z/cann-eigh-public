# best-submit-38.43 · 算子编译

> **状态**：平台 **38.43 分 / rank 5**，**12/12 PASS**，
> SID **`6aed2eeda5348dcef5981e9b`**（2026-11-06 09:35:41 +08）；同包复测 38.36。
> 这是仓内**当前唯一**在平台验证过的提交包，取自 [`../best-submit-37.96/`](../best-submit-37.96/NOTE.md)（37.96）之上的一代。
> 身份核对、12 格逐点真值、**已验证的分数公式**、禁改区、回退链全在 [`NOTE.md`](NOTE.md)。
> kernel md5 **`d6f25e369ab4747bc1b5b8c3ad5f1ae3`**（310 474 B）；仓外同源包 `rw\B3_sub`。
> 本目录受 `.gitattributes` 的 `-text -whitespace` 保护，勿转 CRLF。
>
> ⚠️ **不要删 `op_kernel/linalg_eigh.cpp` 里「每列绝对值最大元素归一化为正」那一段。**
> 2026-11-05 有一版把它删了（`w778\pkgC`）：本地六道闸门全绿、真机数值逐位不变、还快 2~7%，
> **平台判 Wrong Answer，整份成绩清零**。那一段是判据的一部分。
>
> ⚠️ **不要把 Sturm 扫描里的 `Div` 换成 `Reciprocal`**：2026-11-06 平台实测判 WA（RC2）。
> hostsim 的 `Reciprocal` 是 CPU 精确倒数，**验证不了真机 `vrec`**。

安装 CANN Toolkit 9.0 或兼容版本及 CMake，然后执行：

```bash
source /path/to/cann/set_env.sh
cmake -S . -B build -DCANNJUDGE_COMPILE_JOBS=4
cmake --build build --parallel 4 --target binary package
```

编辑 op_host 和 op_kernel 下的源码。安装包生成在 build 目录中。
工程使用生成时指定的芯片型号；本工程提供编译流程。
