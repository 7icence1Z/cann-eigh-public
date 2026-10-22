```yaml
node_id: g12-sync-audit
parent: root
假设: lstsq kernel 的 nk-1 异常是否来自 DMA/同步缺陷（SetFlag/WaitFlag 配对、事件槽复用、UB 占用、写回与 residuals 竞态）
结果: 同步边完整无竞态——25 组 SetFlag/WaitFlag 全配对（evR=MTE2_S / evW=S_MTE3 / evD=MTE3_S）、3 事件槽串行复用、UB 仅用 8704/196608 B；四类高风险点（写回 vs residuals、ubSol 读、ubC/ubV 复用、cpS 非对齐）全部排除且实验证伪
死因: nk-1 异常不是 DMA/同步缺陷，而是 f32 相对误差恰落在 RTOL=1e-4 边界（本地 nouzero worst_rel=1.026e-4、margin=0.042）
证据指针: verimode3/instances/VP-512/evidence/sync_matrix.md
```
