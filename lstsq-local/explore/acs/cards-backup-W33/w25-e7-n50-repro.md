# 探索卡 · lstsq:w25-e7-n50-repro

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: lstsq:w25-e7-n50-repro
parent: eigh:vp-606-deflation-eps
domain: explore
verdict: FAIL
结论: n=50 b=3 uplo=0 本地 117 次 sim（12 族×3seed+22 配置+36 次 log 谱 seed）：真整列反号最多 1/150=0.67%（8 次，均伴 8~17 列 NaN、pr_V 0.88~0.94），从未达平台 2%（3 列）；无 NaN 的 6 族反号恒 0/150 ⇒「f32+大动态/近简并」不能复现 tc4 反号，输入侧假设否证。uplo=1 同输入反号 16.7%~28%（|dot|=1.000、VᵀV-I≤3.3e-8）为纯符号约定差，平台若 upper 则 pr≈0.5 与实测 0.980 矛盾，排除。
证据指针:
  - verimode3/instances/VP-612/result.json
  - verimode3/instances/VP-612/notes.md
  - verimode3/instances/VP-612/evidence/env_probe.txt
  - verimode3/instances/VP-612/evidence/sweep_stdout.txt
exit_ref: VP-612
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 驳回（info_gain=high）—— 关闭 n=50 输入侧复现线；无 NaN 族反号恒 0，平台 tc4 不可本地复现
```
