# 探索卡 · eigh:vp-610-rowdma

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: eigh:vp-610-rowdma
parent: root
domain: explore
verdict: PASS（J1-J4 判据闭合）/ 假设证伪
结论: safe128（无 gm-ub-cache）基底重建行块 DMA（VB 行整行 DataCopyPad + out 常驻 UB，54 行 diff）：编译 rc=0，CPU 域 4 shape（n=52/64/100、64b2 uplo=U）dump 与基底 bit 级一致（diff=0，另做变异对照证明有鉴别力）。
上限不足: safe128 守护 n>128→return ⇒ tc2/5/8/11 恒 95us 无可比 time；唯一真算 n=64 的 backtransform 仅占≈5%，内层 6 次 GM 标量全清零也只≈−4.3%（131.7→126.1ms），达不到 ≥10%。
旁证: 放宽守护即重走已否证的 safe200（12/12 Fail、整批 331s）。未做向量化 rank-1：TwoFloat 逐元素串行补偿无法向量化并保持 bit 等价。
证据指针:
  - verimode3/instances/VP-610/result.json
  - fact:auto-W24-VP-610
  - instances/VP-610/evidence/j2_dump_compare.log
  - instances/VP-610/evidence/j4_judge_table.md
exit_ref: VP-610
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信 —— 4 shape bit 级一致但上限 4.3%<10%，n>128 被守卫 return 95µs；下一步：关闭行块 DMA/rank-1，不再真机。
```
