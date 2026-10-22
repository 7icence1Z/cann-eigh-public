# 探索卡 · eigh:vp-606-deflation-eps

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: eigh:vp-606-deflation-eps
parent: root
domain: explore
verdict: FAIL（假设否证）
结论: n=50,b=3 的 2% 反号与 deflation 阈值无关。审计 submit/code kernel（md5 936c99bc）：仅 dsteqr EPS_F=2^-53/EPS2F=2^-106 偏离 LAPACK（2^-52/2^-104，严格 2×/4×）；dlaed2/4/6、dlaev2 均已是 2^-52；无 dlasq/Dstedc 链，路径为 dlaed0→dsteqr；dsteqr ISCALE/DLASCL 缩放块缺失。
本地: n=50 b=3 多分布多 seed pr_V=1.000000、反号 0/50（真机 2% 本地不可复现，CPU two-float ≠ 真机 f32）。
变体: EPS_F→2^-52 / →2^-48 / →1e-6（跨 10 个量级）反号率均 0.000%，下降 0% < 50% ⇒ 判据在 two-float 下永不触发。
旁证: 平台 6acf58cb（DLAMCH_E 2.22e-16→1e-8）pr 逐位不变。
证据指针:
  - verimode3/instances/VP-606/result.json
  - fact:auto-W24-VP-606
  - instances/VP-606/evidence/J1_const_audit.md
  - instances/VP-606/evidence/J3_变体汇总.txt
exit_ref: VP-606
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信 —— 仅 dsteqr EPS 2×/4× 偏离且 two-float 下永不触发，放宽 1e-6 仍 0/50；下一步：转入 ISCALE/DLASCL 排查（e7）。
```
