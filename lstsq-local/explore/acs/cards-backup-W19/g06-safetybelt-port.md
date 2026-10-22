```yaml
node_id: g06-safetybelt-port
parent: root
结论: safetybelt 9 条中 5 条可无风险移植（扁平函数/静态 Tensor/单次 InitBuffer/S_CODE 特化/账本）；扁平函数预期 -25~-45%（QR 标量操作占 70-79%），单次 InitBuffer 实测 -0.9~-3.4% 且数值逐位不变
死因: —
证据指针: notes/W23-VP506-safetybelt-port.md；verimode3/instances/VP-506/evidence/04-c06-vs-baseline.txt
备注: 性能只在 Pass 后计分，优先级排在 Pass 之后
```
