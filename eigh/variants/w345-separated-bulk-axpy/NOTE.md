# W345：固定n256三对角化的乘加舍入，待平台验证

基于W329。仅将M1DTridiagBulkF32中的9处Axpy调用改为显式Muls、Add，并在两步和临时槽复用之间同步。复用已有uSv的128-float缓冲，按128项切分，无新增UB或workspace。保留D&C阈值、V相位规则、其他尺寸路径及host入口；不包含W336/W342额外修复。

动机来自[官方精度说明](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/82RC1/opdevg/ascendcbestP/atlas_ascendc_best_practices_10_0005.html)：复合Axpy和分开乘加可能有不同舍入。950的精度表不能直接当作910B的FMA保证，因此本版是平台受控对照，尚未证明tc3根因。

本地隔离两种Axpy模型：原分开舍入、显式IEEE FMA。W329的n256三对角状态随模型变化；W345在两模型下的D/E、反射子及系数逐位相同，并等于W329原分开模型。3组n256样例、n200/n64对照均有限、λ超差0、无非同向坏列，正交与重构通过；分开模型下W/V与W329逐位相同。其余Axpy不在本版改动范围，最终V不保证跨模型逐位一致。

devcheck/suite/guard均PASS，本地题面12/12、带符号代理8/12。验证脚本及结果：`D:/cann2026/work/w95/mk_w345_separated_axpy.py`、`w345-separated-axpy-results.json`、`w345-presubmit.log`。

提交包：[w345-separated-bulk-axpy.zip](D:/cann2026/work/w345/w345-separated-bulk-axpy.zip)，7文件回读校验通过，其他6个文件与W329 best相同。

- ZIP SHA256：`eab0b0767442196a0eb9384f87483864233736fa8031c8773e86d7135a938c4f`
- kernel SHA256：`78996fa0b8cacb093ff69e41107f562f35d84a1ba7201ac96a945deaf1545433`

详见[W343–W345记录](../../../docs/W343-W345-舍入模型搜索与n256受控对照-20261026.md)。当前尚无独立真机验证；增加向量操作和同步可能增加用时。不宣称已达12/12或每点<100ms，best仍为W329。未自动提交、未commit/push。
