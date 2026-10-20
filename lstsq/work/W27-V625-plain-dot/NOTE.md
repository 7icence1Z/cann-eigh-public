# W27-V625 — local QR dot-order candidate

基线是 V603/Axpy 的数值路径。这里只改两处 QR 点积累加顺序，保留 Axpy 和其余算法。

改动：`tsum_add` 补偿累加改为普通 `float` 顺序累加。

理由：交接记录显示平台结果更接近纯 float 顺序；整段 `Mul+ReduceSum` 已有精度变差记录，所以这里只改一个变量。

这是本地候选，不能直接提交。Windows 工作区没有 Ascend C/CANN CPU 仿真器；需要在带 CANN 的环境运行原有构建/仿真入口后再决定是否继续。
