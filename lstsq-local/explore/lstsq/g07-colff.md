```yaml
node_id: g07-colff
parent: root
假设: 把 A 列更新里单次乘积 c -= v*w 改成 two-float 补偿，可让 nk-1 误差系统性下降
结果: 只对 A 列更新的单次乘积做 two-float 补偿无效——两个规定 shape 上 nk-1 margin 一降一升（0.0043→0.0014、0.0036→0.0053），且每 case 有 100-150 个非 nk-1 元素变差；cond=1e4 上 PASS→FAIL
死因: 补偿只在单次 `c-=v*w` 内有效，跨列仍以 f32 写回 GM 再读回，误差被重新量化；反射器 v 本身仍 f32
证据指针: verimode3/instances/VP-507/{result.json,evidence/margin_table.txt}
```
