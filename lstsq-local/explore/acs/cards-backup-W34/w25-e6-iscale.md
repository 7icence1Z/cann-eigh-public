# 探索卡 · lstsq:w25-e6-iscale

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: lstsq:w25-e6-iscale
parent: eigh:vp-606-deflation-eps
domain: explore
verdict: FAIL
结论: ISCALE 非 n=50 2% 反号主因：LAPACK 原样常量(SSFMAX 2.2e153/SSFMIN 3e-123)在 f32-hi 域永不触发，输出逐位同基线；f32 适配(SSFMIN 7.63e-6)仅对 M1DSolve2 归一化后 ANORM<7.63e-6 的叶子块触发(diagwide 5 次/矩阵)，精度与尺度无关。5×3seed：diagwide 反号 57/450→57/450(0%↓)、pr_V 0.516622 同；pairs/uniscale 0→0；反号源于 f32 丢小特征值(λ 误差 4e3-6e3，集中小|λ|列)。FAIL 不提交。
证据指针:
  - instances/VP-611/evidence/j1_iscale_annotated.md
  - instances/VP-611/evidence/j2_variant.diff
  - instances/VP-611/evidence/j2_diff_stats.md
  - instances/VP-611/evidence/j2_syntax_check.log
exit_ref: VP-611
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 驳回（info_gain=high）—— 关闭 n=50 缩放段线；ISCALE 两种形态均 0% 改善，不再发真机
```
