```yaml
node_id: g13-flat-port
parent: root
假设: safetybelt 的结构手法（扁平函数 + 单次 InitBuffer + 静态 Tensor）可在数值逐位不变的前提下移植
结果: safetybelt 结构技术（扁平函数 + 单次 InitBuffer/静态 Tensor）已完整移植且数值逐位不变（solution+residuals 全部 %a 位级相等），但**真机零收益**：pr 与 V228 逐位相同、时间 +1%（c2 327.3s vs 323.9s）
死因: 本地 cpu_sim 的 -30% 是仿真器开销假象；真机瓶颈是逐列 DMA × 标量循环（VP-506 已指出）
证据指针: verimode3/instances/VP-513/{result.json,evidence/dump-cmp-*.txt,evidence/wall_ms.md}；sid 6ad6c2f2
```
