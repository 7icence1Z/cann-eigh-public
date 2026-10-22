# 探索卡 · n09-cross-case（VP-309 · W19）

## ① 结构化事实段（探索 agent 写，≤500 字硬限）

```yaml
node_id: n09-cross-case
parent: n-k3-c-last
domain: explore
假设: 若毒值 = C[n-1][k-1]，则各 case 的 |C|/|C/R| 量级应与 pr 失配程度单调相关（c0/c1/c6/c8）。
已试动作:
  - 只读 ledger L101/L104（V70 与 baseline，4 case pr 相同）+ L92/L93（单槽置0/置1）→ pr 指纹与分母
  - 复用 VP-209 dumps，新写 cross_case.cpp（VP-206 逐位 replica + C→0 分支 + 平台容差 1e-4+1e-4|gold| 逐元素计数）→ 4 case 复算
  - |C/R| vs pr 秩相关 + 精确置换检验（n=4，并列秩）
结果: 死路（假设被否）
证据指针:
  - verimode3/instances/VP-309/evidence/{cross_case.json,summary.txt,c0..c8.json,cross_case.cpp}
  - trial-ledger.jsonl:L92/L93/L101/L104；VP-209/evidence/c{0,1,6,8}.json（C 值来源）
  - |C/R|={76.70,53.55,85.19,27.20} vs pr={1,0,0,0}：rho=+0.258、精确置换 p=1.000、且为 24 排列中 |rho| 最小
  - 单槽上界 |dpr|<=1/(n*k)<=0.015625，跨不过 1.0 落差；c0(76.70)pr=1 而 c1(53.55)pr=0 反向
候选子女方向:
  - n-vec-corrupt：pr=0 要求整向量级腐化（设备侧），改查 UB/DataCopy/多核 batch 归属而非值级毒化
  - n-c0-sensitivity：c0 作灵敏度标杆——置 0 必须精确出现 252/256=0.984375，c6 同形状必须跳 ≥0.98
exit_ref: exit-none（零额度只读节点，无出口组合）
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 待指挥官裁决 —— 量级-单调支路已否（rho 为最小值，p=1.0）；K3 的身份判定须改走 pr 指纹（c0 跌 0.015625 / c6 跳 ≥0.98），c8 信号过小应弃。
```
