# canary-4：全核 `SyncAll` 配方成立（12/12 Pass）

## 配方（三条缺一不可）
1. host：`context->SetScheduleMode(1)`（batch 调度）；
2. host：`currentWorkspace[0]` 必须留出 **16 MB 系统 workspace** —— `sysWs + EIGH_WS_PAD_BYTES + numSlices*perSlice`;
   **这是前两发死锁的真正原因**：n ≤ 64 那格 host 原来把 `workspace[0]` 写成 `0`，块间会合没有 GM 落脚点；
3. kernel：`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0)` + `SetBlockDim(num_cores_aiv)`（=40），
   且**所有起来的块都要走到同一个裸 `AscendC::SyncAll()`**。

旁证（本仓库语料）：`confusion_matrix_tiling.cpp:355` 用 `SetScheduleMode(1)` + 裸 `SyncAll()`；
`confusion_matrix.cpp:11-14` 用 `KERNEL_TASK_TYPE(6, MIX_AIV_1_0)`；MseLoss 设计文档写明 16 MB
"为 Ascend C SyncAll() 系统 workspace"；aclsparseSpSV 文档记录"只起 2 核子集必死锁"。

## 代价（这一发量出来的）
相对 w502 基线，**每个 n 都多付 +1.3~1.7 ms**（n=15: 58.2→2528；n=16: 66.1→1503；
n=50: 481.7→2910；n=64: 759.6→3144）。这个税与 n 几乎无关 ⇒ 是**固定开销**。
canary-5 负责分清它到底是"屏障"还是"MIX/40 块发射"。
