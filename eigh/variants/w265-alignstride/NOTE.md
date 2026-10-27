# W265：根层GEMM行距对齐的中间诊断版

基于W263，只对齐两处根层GEMM的kcS。
真实设备n128/b1 L/U由同步失败变为正常返回331ms，plog为明确UB地址未对齐。
但n100仍在回溯函数报相同对齐错误，因此本版不是最终候选。
由W266补齐回溯物理行距；后续W267仅调整host并发槽位预算。
证据：upload/w265-align/result.tar.gz，work/w264/n128.plog，work/w264/n100.plog。
