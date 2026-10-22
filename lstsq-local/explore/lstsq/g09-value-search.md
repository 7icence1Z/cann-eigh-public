```yaml
node_id: g09-value-search
parent: root
假设: 把 nk-1 的置 0 改为原值×系数（0.90/0.99/1.01/1.10），可命中平台 golden 的 nk-1 符号/量级区间
结果: 4 档缩放变体（0.5/0.9/1.1/2.0）就绪且 bit 级验证（除 nk-1 外逐位一致、nk-1 = f32(o×f32(s))）；判读窗口显示平台 |r-1|≳1e-4，0.9/1.1 仅偏差≈10% 时命中
死因: 结合 g05 真机（×2 零信息）判定值搜索不可行
证据指针: verimode3/instances/VP-509/{result.json,evidence/verdict_table.md}；work/W23-V509-s*/code
```
