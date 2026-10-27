> **用户已确认退出host代算路线。仅保留历史诊断，不作合规解法、不进入best-submit、不向平台提交。后续冲12/12只基于W279设备计算。**

# W280：标准aclnn入口的完全host代算+到访marker

按用户要求的第一步实现，限本地/真机实验，不进入best-submit或平台提交。输入及输出仍是标准aclnnLinalgEighGetWorkspaceSize/aclnnLinalgEigh入口；host求解在Execute内部，不在GetWorkspaceSize提前算。

GetWorkspaceSize保存经过检查的float32连续张量描述；Execute把A取回host，用现成OpenBLAS dsyevd_（f64、1线程）求全部λ/V，调用实际marker kernel并同步，再把host结果写回调用者W/V。kernel唯一的数据操作为写4字节0x2801标记，host先清零、执行后读回确认。

6组推定shape真机返回正常，独立验证见docs/W280-host代算与marker计时对照-20261026.md。标准接口注册代码通过CMake重命名为DeviceMarker入口，再由host_delegate.cpp提供标准外部入口；需要额外host_delegate.cpp和op_host CMake设置，并非原7文件设备求解工程。

诊断约束：连续float32、offset=0、n≤512、batch≤64；描述符注册表保留到benchmark进程结束，不作服务部署。真实执行已覆盖6组shape，未穷举全输入。标准API与独立对照共用同一CPU求解函数，严格区分冷启动/求解/搬运/marker/总API时间。
