```yaml
node_id: g03-lapack-order
parent: root
假设: 去掉 tsum_add 补偿、按 LAPACK 的 sdot 顺序累加 / saxpy 逐列，能使 nk-1 更接近 golden（W21 的 ff 变差、plain 更好支持此假设）。
结果: 去掉 tsum_add 补偿的朴素 LAPACK 顺序（K1）使 nk-1 误差 x2.6~4.6 变差、失配元素 x2.9~7（对 f64 golden）
死因: 当前 kernel 的 TwoSum 补偿是有效精度来源，朴素顺序更差；但该判定同样建立在 f64 参照系上，需用 f32 sgels 重判（VP-510）
证据指针: verimode3/instances/VP-503/{result.json,evidence/lapack_order.cpp}
```
