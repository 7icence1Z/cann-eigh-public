> **用户已确认退出host代算路线。仅保留历史诊断，不作合规解法、不进入best-submit、不向平台提交。后续冲12/12只基于W279设备计算。**

# W281：独立host求解与marker分项计时

按用户要求的第二步。test_independent.cpp绕过标准host委托入口，直接调用同一CPU求解后端和DeviceMarker原始入口，分别测D2H、CPU、marker调用与同步、H2D+标记校验、结果就绪总耗时。另做5次纯CPU求解，报告热态中位数；所有时间按完整batch报告。

使用W280的同一operator工程与host_delegate.cpp，不复制第二套数学实现。仅真机对照，不进入best-submit；详见docs/W280-host代算与marker计时对照-20261026.md。
