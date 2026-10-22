```yaml
node_id: g08-fullff
parent: root
假设: 整链 two-float（lo 常驻、反射器 48bit）能把 nk-1 的 err/lim 降 1-2 个数量级
结果: 全链 two-float（AT/BT hi/lo 双路 + 反射器 + 回代）本地对 f64 golden 把 nk-1 margin 降 125x/15x 且无元素翻转，但**真机反证**：V508 不置 0 时 11 个 case 全 0；V508+置 0 时 c0 60/64（V228 63/64）、c2 2304/3072（V228 3042）⇒ two-float 让所有非 nk-1 元素变差
死因: 平台 golden 是纯 f32 结果；two-float 偏离 golden（真机实测，置信 0.95）
证据指针: verimode3/instances/VP-508/{result.json,evidence/margin_table.txt}；trial-ledger L117/L118；sid 6ad6b886/6ad6b948
```
