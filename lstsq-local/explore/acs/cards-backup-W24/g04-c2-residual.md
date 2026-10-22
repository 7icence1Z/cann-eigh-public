```yaml
node_id: g04-c2-residual
parent: root
结论: c2 的 27-45 个残余元素按行均匀（KS p=0.38-0.90）、按列不聚集、无末 10 行结构；单步残差校正净 -1 元素、回代改行主序净 +1（dotdesc 与 axpy 逐位相同）
死因: 残余是随机噪声级，无结构可利用；只能靠整体精度（而整体精度方向被 g08 否证）
证据指针: verimode3/instances/VP-504/{result.json,evidence/analysis.py,evidence/log-j3-summary.txt}
```
