```yaml
node_id: g11-svd-hypothesis
parent: root
假设: 平台签名的 non-nk1 通道（S3=29/3072，其余 0）可由某个 SVD 或 QR golden 家族解释
结果: SVD/QR 家族签名区分力否证：nk-1 那一格对任何 golden 必失配（V228 写 0，真值 3.1–224，容差 ~1e-4|g|）⇒ 零区分力。non-nk1 通道（90 case/95895 元素）：sgelsd 要 S3 达 30/case 需 cond≈68-70，那时 S1=1.7、S6=1.3/case（平台 0）不能共存；cond≤42 时 S3≤16/case；sgesdd 全程 S3≤8/case；cond=1e3 时 S3=955.7/case（平台 32 倍）。SVD 实现间离散度比平台签名大 2-3 个数量级。rcond 自由度已排除（0/95895）。
死因: 假设被否证（详见结论中的数值判据）
证据指针: verimode3/instances/VP-511/result.json
```
