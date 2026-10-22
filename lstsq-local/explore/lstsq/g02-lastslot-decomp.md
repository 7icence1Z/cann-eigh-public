```yaml
node_id: g02-lastslot-decomp
parent: root
假设: nk-1 的误差主要由最后 pivot R[n-1][n-1] 的 f32 表示误差放大，而非 C 或除法；若把 R 对角单独用 f64 算，nk-1 误差应下降 1~2 个数量级。
结果: nk-1 误差预算 = C 分子 96.0% / R 对角算术 2.15% / R 对角残差 1.83% / 除法 0%；C 的误差继承自 f32 反射器（A 列更新）路径（只改 C 累加仅 6.2%，整条 R 侧 f64 96.6%）
死因: —
证据指针: verimode3/instances/VP-502/{result.json,evidence/sim_qr.cpp,evidence/decomp_table.json}
备注: 该结论在 f64 golden 下成立；平台 golden 是 f32（见 g08），故「提升精度」方向被真机否证
```
