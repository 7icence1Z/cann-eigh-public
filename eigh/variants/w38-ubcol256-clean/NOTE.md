# W38 ubcol256 clean

基于仓库已有 `w36-full-256`，针对 W37 真机 tc2（n=64、UPLO=U）Runtime Error 保留三项既有设计：

- n>50 的回溯工作列使用真实 `LocalTensor`，不再把工作列交给 `SC3` 的 GM/UB 抽象路径；
- n<=256 放行，工作列申请 `2*n` 个 float；
- n>50 统一走标量回溯，绕开 n%8==0 的向量回溯路径。

本变体只删除 `EIGHPROBE` 并修正尺寸注释。历史结果以 `docs/` 记录为准，本轮不重复执行测试。
