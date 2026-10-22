```yaml
node_id: g05-probe-design
parent: root
假设: pr 的分子=匹配元素数，可作为逐元素计数器；把 nk-1 设为 k×我们的原值（k=0.5/2），观察分子变化即可反推 golden[nk-1]/our 的比值区间。
结果: 真机探针 V505-double（solution[nk-1]×2.0）与 V228 置 0 的 12 case pr 逐位相同（c2=3042、c11=2399、c1=511、其余 total-1）⇒ 缩放探针零信息；golden[nk-1] 与 0、2×our 均超容差
死因: 值搜索窗口极窄（VP-509 估算 |r-1|≳1e-4），0.9/1.1 只在偏差≈10% 时命中；4 档全不命中先验高
证据指针: verimode3/instances/VP-505/evidence/verdict_table.md；trial-ledger L116；facts f-034
```
