# 探索卡 · lstsq:w24-l1-sgeqp3

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: lstsq:w24-l1-sgeqp3
parent: g01-golden-family
domain: explore
verdict: FAIL
结论: sgeqp3 列主元 QR 家族否证（f32 复刻，36 组=6 shape×3 seed×两序，cond=1e3）。K0=V228 已与真机 kernel 逐位对拍。
关键数: nswap 原序 18/18=0、乱序 10~764；nk-1 相对差 median 1.06e-6 / max 2.04e-3；35/36 组 <1e-4 仍落门禁窗；improved_cases=0；K1s 大档仍失 1~9 个非 nk-1 元素。
门禁量化: nk-1 置 0 后 sol_worst_rel=1.0/margin=9897.3 ⇒ |golden[nk-1]|≈96.3，V228 原值相对误差仅 3.3e-6 仍触发。
证据指针:
  - verimode3/instances/VP-601/result.json
  - fact:auto-W24-VP-601
  - instances/VP-601/evidence/match_table.json
  - instances/VP-601/evidence/k0_vs_kernel_parity.log
exit_ref: VP-601
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信 —— 36 组 sgeqp3 复刻 improved_cases=0，35/36 组 nk-1 仍落 ±1e-4 门禁窗；下一步：停止算法族分支，lstsq 精度路线关闭。
```
