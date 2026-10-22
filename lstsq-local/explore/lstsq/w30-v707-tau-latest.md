# 探索卡 · w30-v707-tau-latest

## ① 结构化事实段（≤500 字）

```yaml
node_id: w30-v707-tau-latest
parent: lstsq:w29-l1-precision-reach
domain: explore
verdict: PARTIAL
结论: V707（tau/dlarfg 形式 + 内积 + 末槽置0）提交后 avg pr 0.992130、c2 3054/3072、c11 2398/2400，优于 V634(0.991727) 成为新 latest；12 个检定点仅 c0 命中 1 Pass。三次回滚已验证可稳定恢复（sid 6ad839f6 / 6ad8481a）。tau 形式相对旧单位化形式净收益 +12(c2)/+4(c11)。
证据指针:
  - verimode3/reports/W29-LSTSQ-12OF12-20261021.md
  - probe/_probe_6ad8481a193e507d8e47c68e.json
  - work/W29-V707-tau/code
exit_ref: VP-666
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=high）—— tau 形式 = 逼近 golden 的正确方向；剩余失配卡在 BLAS 1ulp（见 w30-vp667-blendiff）。
```
