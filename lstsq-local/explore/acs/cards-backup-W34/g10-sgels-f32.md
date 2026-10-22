```yaml
node_id: g10-sgels-f32
parent: root
假设: 平台 golden 由 LAPACK sgels（f32）产生；把我们的链改成 LAPACK 朴素顺序应更接近平台签名
结果: golden==LAPACK sgels 假设否证：cond=1e2 失配 K0 143 < K2 305 < K1c 465 < K1 493 < K1b 500，逐 shape 赢家 K0 6/6、K1<K0 的 shape 0/6；K1 与 sgels 差异 100% 来自 QR 段（回代换 strtrs 几乎无变化，snrm2 只解释 6%）；K0 对 f64 dgels median 偏差 1.06e-4 vs K1 2.78e-4 ⇒ 『更接近』只是精度效应。且 K0 vs sgels 本地已有 0.75%(1e2)/16%(1e3) 超差，与平台『只剩 nk-1』不相容。
死因: 假设被否证（详见结论中的数值判据）
证据指针: verimode3/instances/VP-510/result.json
```
