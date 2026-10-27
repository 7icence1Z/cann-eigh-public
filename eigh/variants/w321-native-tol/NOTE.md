# W321：对齐实际 NumPy LAPACK 的收缩阈值，待平台验证

基于 W310，仅修改 DLAED2 两行：`eps=2^-53`、`tol=64*eps*max(|D|,|z|)`。相对原来的 `8*2^-52`，有效阈值为四倍；保留 W310 子合并边界行 TwoFloat 修复。没有 host 求解、dump、额外 workspace 或符号强制翻转。

本地 `presubmit.py --expect=12 --expect-plat=8`：devcheck、suite、guard 全通过，题面 **12/12**、带符号平台代理 **12/12**。8 组严格反号检查全部 flips=bad=lambda_bad=0；W310 的 seed7 三列、n200/b3 两列反号均消失。平台结果未知，不能记作平台12/12。

提交包：`D:/cann2026/work/w321/w321-native-tol.zip`，7/7 文件回读校验通过。
SHA256：`3065e90a0b9489ceb1d574f0d9dc066150eeead27d9cd3203149a80a9b2aba7d`。

完整证据及限制：[W321 记录](../../../docs/W321-实际LAPACK收缩阈值与12of12本地候选-20261026.md)。当前平台最优仍是 `../../best-submit-11of12/`（W310）；未自动提交、未 commit/push 本轮候选。没有真机性能数据，每点<100ms目标尚未解决。
