# 探索卡 · n02-c-zero-predict

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: n02-c-zero-predict
parent: n-k3-c-last
domain: explore
假设: 置 0 C[n-1][k-1] 后，12 个 case 的 pr 按「匹配元素/总元素」精确变化；离线可算预测表，用于判定 VP-301/303。
已试动作:
  - 复用 VP-206/209 f32 逐位复刻（复制到 /tmp，算术序同 kernel L175-282）→ c0/c1/c6 复刻解与 harness sol.f32 逐位一致（sim_mismatch_elems=0）；c0 b3 bits 0xc2996571
  - c0/c1/c6/c8（batch=4）各跑 before/after 回代（C[n-1][k-1]=0），与 f64 gold 按 1e-4+1e-4|gold| 比对 → 每 batch 变化元素 1~142；每 case 匹配数只减 4：c0 1→0.984375、c1 1→0.997396、c6 1→0.984375、c8 1→0.999349
  - 以台账 baseline（L101 W16-V70）为锚做 Δ 口径 + 12 case 表；对照 L92 W15-V61（ubSol 最后元素写 0）实测
结果: 成功
证据指针:
  - instances/VP-302/evidence/pred_table.json（含 12 case 表 + j5_decision）
  - instances/VP-302/evidence/c{0,1,6,8}.json（per-batch C bits / x before-after / 匹配数）
  - instances/VP-302/evidence/c_zero.cpp、gen_gold.py、build_pred_table.py
  - cannjudge/lstsq/trial-ledger.jsonl L101（baseline）、L92（V61 实测）
候选子女方向:
  - n02a: 「C 置 0 + ubSol scalar touch」与「只 touch 不置 C」对照，分离 K3 数值 vs 写回修复
  - n02b: 补采 c2/c5/c11 等未知形状的输入数据，把 12 case 表的 UNKNOWN 补成数值
exit_ref: 待主控登记
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 待定 —— 数值侧 P(≥0.98)≈0（纯 C 置 0 只减 4 个匹配），V61 的 0→0.98 来自 scalar touch/写回修复；须加对照才能归因 K3。
```
