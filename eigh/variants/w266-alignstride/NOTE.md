# W266：真实NPU两处UB行距对齐错误修复

基于W263，修根层GEMM的两处kcS、回溯tile的物理行距；不改λ算法或逻辑计算个数。
80组host尺寸/数据族/UPLO对照的λ/V全部逐位不变。
真实NPU n51/63/65/100/127/128/129及n64/n256随机控制均通过独立数值验收；
原n128和n100的vector core exception（UB地址未对齐）已消除。
合法解析谱输入仍有1/1024个λ失败，未修复数值缺陷；平台tc9是否同因仍待验证。
内存槽位仍继承W262的16MiB上限；W267单独恢复批并发，kernel与本版完全相同。

源码设计及设备结果：docs/W266-真机UB行距对齐修复-20261025.md。
包：D:/cann2026/work/w266/w266-alignstride.zip。
原始设备证据：upload/w266-align/result.tar.gz。
best-submit保持W245平台8/12，不以本地通过替代平台成绩。
