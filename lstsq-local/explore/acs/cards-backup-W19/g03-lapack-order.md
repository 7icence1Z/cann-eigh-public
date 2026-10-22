```yaml
node_id: g03-lapack-order
parent: root
结论: 去掉 tsum_add 补偿的朴素 LAPACK 顺序（K1）使 nk-1 误差 x2.6~4.6 变差、失配元素 x2.9~7（对 f64 golden）
死因: 当前 kernel 的 TwoSum 补偿是有效精度来源，朴素顺序更差；但该判定同样建立在 f64 参照系上，需用 f32 sgels 重判（VP-510）
证据指针: verimode3/instances/VP-503/{result.json,evidence/lapack_order.cpp}
```
