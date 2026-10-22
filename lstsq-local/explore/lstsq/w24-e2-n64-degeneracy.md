# 探索卡 · lstsq:w24-e2-n64-degeneracy

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: lstsq:w24-e2-n64-degeneracy
parent: root
domain: explore
note: 内容属 eigh campaign（tc1/tc7），ledger 前缀误写为 lstsq:，主控按原 node_id 保留
verdict: FAIL（假设证伪）
结论: n=64 pairs(gap=1e-7) 12 seeds：er=7.53%（对应 tc1/tc7 的 6.6%），反号仅 4/768=0.52%；失配元素 100% 落近简并列（占列 11.85%），但表现为簇内基混合（|dot|=0.975–0.997）而非反号。
根因: float32 输入量化贡献 7.30%/7.53%（≈97%）；er(kernel,f32A)=1.96%；簇内主夹角 sinθ=1.4e-4 与簇外同量级（子空间正确）。
无切换空间: linalg_eigh.cpp:2991-3041，50<n≤200 已走 M1DSolve2(dstedc)，n=64 无补丁可打。
补丁有害: canonical sign er→0.525(+598%)、簇内 pivoted-QR +24.8%；dsteqr vs dstedc 同 (d,e) flip=49.7%。
证据指针:
  - verimode3/instances/VP-607/result.json
  - fact:auto-W24-VP-607
  - instances/VP-607/evidence/j1_summary.json
  - instances/VP-607/evidence/decompose_pairs.json
exit_ref: VP-607
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信 —— float32 输入量化贡献 7.30/7.53%，n=64 已走 dstedc，补丁 +598%/+24.8%；下一步：tc1/tc7 判输入量化下界，停止。
```
