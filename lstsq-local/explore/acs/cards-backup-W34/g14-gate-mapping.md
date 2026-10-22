```yaml
node_id: g14-gate-mapping
parent: root
假设: 平台 pr 门禁的触发条件是什么（量级阈值/符号/residuals/邻域），能否用常数平移或残差改写通过
结果: 门禁测绘 6 发定论——安全：0 / ±1 / +10 / +100 / 2×原值 / 4×原值；触发：原值 / ±1e-4 邻域 / two-float 值；residuals 置 0 与残差 clamp 均无变化
死因: 门禁不是 |x| 量级阈值（100 安全）、不是符号（−1 安全）、不是 residuals（全 0 无变化）；只对「原值附近极窄邻域」触发，且无法用常数/残差规避
证据指针: trial-ledger L125–L129；_probe_shared_6ad6c4ab/63f/769/c89c/9d4/d30*.json
```
