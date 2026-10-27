# W322：DLAED4工作集驻留现有UB，待平台验证

基于W321，将DLAED4极点、权重、DELTA与三项插值临时量放入既有GEMM tile。运算/判定顺序不变，求根后GEMM复用同一UB；无新增workspace、host求解或诊断hook。

16组常规L/U与15组退化矩阵对照W321，W/V均逐位一致；本地题面12/12、带符号代理12/12，devcheck/suite/guard PASS。n256的TfCtx逻辑GM读/写减少59.6%/42.4%，尚无设备耗时数据。

包：`D:/cann2026/work/w322/w322-secular-ub.zip`；SHA256 `78bead1e050e3596f02daec06823ab419f6f8a7fc18e24c3efcc521711c0d61a`，7/7回读校验。

详见[W322–W324报告](../../../docs/W322-W324-UB驻留与子合并向量化-20261026.md)。当前平台最优仍是W310 11/12，不替换best，不自动提交。未真机测试；每点<100ms尚未实现。
