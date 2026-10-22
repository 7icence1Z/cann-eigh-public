```yaml
node_id: g01-golden-family
parent: root
结论: 用 f64 golden 作参照无法解释平台读数；本地 cond<=1e3 随机数据下 nk-1 无特殊性（失配按行均匀，i>=n-10 占 4.3% vs 期望 3.9%），c2 的「无均衡 2306→列均衡 3042」签名 CPU 复刻失败
死因: 参照系错误——平台 golden 经 W23 真机反证为纯 f32（V508z 让非 nk-1 元素全变差）；f64 对比法只能得出 H-A/H-B 之外的无结论
证据指针: verimode3/instances/VP-501/{result.json,work/match_table.json,work/analyze.py}
```
