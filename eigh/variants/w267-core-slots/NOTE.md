> 最新补充：后一次W267复测tc1通过，tc2/8仍WA，tc3 WA0.10%，tc9 RE、tc10–12跳过。此前两次tc1 RE并非稳定复现；详见docs/W271-精度修复与workspace严格验收-20261025.md。

> **2026-10-25平台更新：W267连续两次tc1 RE，后续11点Skipped，停止重投。**
> 真机n15/16补测通过但未复现平台故障，不能确定是判题机问题。
> 精简对照及完整核验见 `docs/W268-w267两次tc1RE与精简对照-20261025.md`。

# W267：UB行距对齐修复 + 恢复active-core批并发

基于W266，内核逐字节相同；只把host的16MiB slot预算恢复为active cores对应的容量。
保留slots=min(batch,core数)和原有slot复用映射。

真实NPU：n128同步失败已修；n51/63/65/100/127/128/129的边界形状验收见W266。
n256/b8从4475.253ms降至2244.904ms，workspace从30515200B增至44253184B。
n128/b1、n256/b4、n256/b8的λ/正交/重构均通过；四组控制的A/λ/V与旧版逐字节一致。
80组host数值对照逐位不变；devcheck/bloat_guard/presubmit通过。
本地题面12/12、平台代理8/12均不是平台成绩。

下一次平台候选包：D:/cann2026/work/w267/w267-core-slots.zip（55703B，7/7文件校验）。
只修复真实设备UB未对齐错误与批并发回退，不修λ算法；合法cube4仍有1/1024个λ超差。
未证明平台tc9与该对齐错误同因；best-submit保持W245平台8/12。

完整证据：docs/W266-真机UB行距对齐修复-20261025.md。
设备原始结果：upload/w267-slots/result.tar.gz。
