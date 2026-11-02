# canary-2：`SetBlockDim(40)` + 裸 `SyncAll()` ⇒ 死锁

## 做了什么
把 blockDim 从 20 改成 40，并在 `Process()` 里加一次裸 `AscendC::SyncAll()`。
**缺了 `SetScheduleMode(1)` 和 16 MB 系统 workspace。**

## 结果
tc01 直接 TLE ⇒ 40 个块都起来了，但 `SyncAll` 等不到"所有块都到达"，因为调度模式还是默认的
（默认模式下运行时会按批发射，后一批的块在前一批结束后才起来 ⇒ 先到的块永远等不齐）。

## 结论
`SetBlockDim(40)` 单独加不行；`SyncAll` 要求**调度模式与 workspace 同时配好**。见 canary-4。
