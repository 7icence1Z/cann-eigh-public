> 平台最新：三次12个Fail、无用时，停止重复提交。真机通过不代表平台通过；详见docs/W275-w272全Fail与n256混合精度真机-20261025.md。

# W272：精度 + 完整workspace申报 + 活跃核槽复用

基于W270，两条精度路径保持不变；修复严格workspace分配下的容量不足，并恢复W267的按活跃核复用原则。

host申请32MiB+min(batch,core数)×slice；kernel按b%GetBlockNum()选择slot。小矩阵路径保持W245向量化，n>128不启用四浮点。n>256仍早退。

本地devcheck、bloat_guard、presubmit、static_check通过。七组设备严格分配回归通过，ZIP与设备工程7/7文件逐字节一致；完整证据见docs/W271-精度修复与workspace严格验收-20261025.md。

尚无平台结果；不能保证tc2/8全部通过或tc9不超时。best-submit保持W245已验8/12。
